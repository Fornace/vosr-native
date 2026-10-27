#!/usr/bin/env python3
"""VOSR 2.0 quantization quality + reference parity dump.

Runs the PyTorch FP32 reference pipeline once on a real 512x512 image and dumps every
intermediate tap as raw float32 binary for bit-level Metal kernel parity checks, then
re-runs the same pipeline under the shipped precisions and measures the deviation.

Variants (each applied to exactly the tensors that scripts/export_vosr_weights.py ships):

    fp32  original checkpoint precision (the reference; also re-run for a determinism check)
    bf16  heavy GEMM/conv weights + GEMM activations bfloat16, FP32 accumulation
    fp16  heavy GEMM/conv weights + GEMM activations float16,  FP32 accumulation
    w8a8  ConvRot H256 INT8 weights (per-row absmax/127) + dynamic H256 INT8 activations
    w4a8  ConvRot H256 INT4 weights (group-64 absmax/7)   + dynamic H256 INT8 activations

"heavy" = the tensors written as F16 / I8 by the exporter: the 9 DiT linears
(attn.qkv, attn.proj, cross_attn.{q_linear,kv_linear,proj}, mlp.{w12,w3}, mlp_ca.{fc1,fc2}),
the 4 DINOv2 linears per block in 0..17 (attn.qkv, attn.proj, mlp.fc1, mlp.fc2) and every
VAE conv. Everything else (norms, biases, RoPE tables, attention softmax, patch embed,
final_layer.linear, t_embedder/t_block) stays FP32 in every variant, which is what the
exported files contain.

Also re-derives the INT8/F16 codes from the source checkpoints and compares them byte for
byte against the two exported files, so the measured metrics are bound to the artifact.

Usage:
    vosr-venv/bin/python scripts/eval_quant_quality.py
"""

import argparse
import gc
import hashlib
import json
import math
import os
import struct
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_vosr_weights import (  # noqa: E402  shared recipe, single source of truth
    DIT_CKPT, DIT_ARGS, DINO_CKPT, DINO_HUB, HOME, VAE_DIR, VOSR_REPO,
    build_dino, build_dit, build_vae, hadamard_256, prepare_imports,
    quantize_convrot_i4_g64, quantize_convrot_i8,
)

REPO = os.path.join(HOME, "works/repos/vosr-native")
OUT_DIR = os.path.join(REPO, "build/test_ref")
MODELS = os.path.join(HOME, "Models")
W8A8_PATH = os.path.join(MODELS, "vosr2-w8a8/vosr2_w8a8_convrot.safetensors")
F16_PATH = os.path.join(MODELS, "vosr2-fp16/vosr2_fp16.safetensors")
CURRENT_LINK = os.path.join(MODELS, "vosr2-current")

TEST_IMAGE = os.path.join(
    HOME, "works/artifacts/imagineer/moss-baseline-20261020/runs/opus-10x-delivery/r18/in/flyer.png")
IMG_SIZE = 512
SEED = 42
VAE_GROUP = 64


# ===========================================================================
# Metrics
# ===========================================================================
def rel_l2(a, b):
    d = (a - b).ravel()
    return float(d.norm()) / float(b.ravel().norm()) if b.numel() else 0.0


def _as_np01(t):
    """[1,3,H,W] float in [-1,1] -> [3,H,W] float64 in [0,1]."""
    return ((t[0].float().cpu().double() * 0.5 + 0.5).clamp(0, 1)).numpy()


def psnr_db(a, b):
    """PSNR for images in [0,1]; peak = 1.0."""
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10.0 * math.log10(1.0 / mse)


def _gaussian_kernel(size=11, sigma=1.5):
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def ssim(a, b, size=11, sigma=1.5):
    """Mean SSIM per colour channel (Wang et al. 2004, Gaussian window 11x11 sigma 1.5)."""
    from numpy.lib.stride_tricks import sliding_window_view
    k = _gaussian_kernel(size, sigma)
    pad = size // 2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    out = []
    for c in range(a.shape[0]):
        x, y = a[c], b[c]
        xp = np.pad(x, pad, mode="reflect")
        yp = np.pad(y, pad, mode="reflect")
        wx = sliding_window_view(xp, (size, size))
        wy = sliding_window_view(yp, (size, size))
        mu_x = np.einsum("ijkl,kl->ij", wx, k)
        mu_y = np.einsum("ijkl,kl->ij", wy, k)
        sxx = np.einsum("ijkl,kl->ij", wx * wx, k) - mu_x ** 2
        syy = np.einsum("ijkl,kl->ij", wy * wy, k) - mu_y ** 2
        sxy = np.einsum("ijkl,kl->ij", wx * wy, k) - mu_x * mu_y
        num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2)
        out.append(float(np.mean(num / den)))
    return float(np.mean(out))


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def srgb_to_lab(img01):
    """[3,H,W] sRGB in [0,1] -> [H,W,3] CIELAB (D65, 2 deg)."""
    c = np.moveaxis(img01, 0, -1).astype(np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M_RGB2XYZ.T / _WHITE_D65
    eps = (6.0 / 29.0) ** 3
    f = np.where(xyz > eps, np.cbrt(xyz), xyz / (3 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    bb = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, bb], axis=-1)


def delta_e76(lab1, lab2):
    d = np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))
    return float(np.mean(d)), float(np.max(d))


def delta_e2000(lab1, lab2):
    """CIEDE2000 (Sharma, Wu & Dalal 2005), kL=kC=kH=1."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(C1p * C2p == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hbp = np.where(np.abs(h1p - h2p) > 180.0,
                   np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0),
                   hsum / 2.0)
    hbp = np.where(C1p * C2p == 0.0, hsum, hbp)
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0))
         + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6.0))
         - 0.20 * np.cos(np.radians(4 * hbp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Rc = 2.0 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cbp
    Sh = 1.0 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc
    de = np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                 + Rt * (dCp / Sc) * (dHp / Sh))
    return float(np.mean(de)), float(np.max(de))


def image_metrics(a01, b01):
    la, lb = srgb_to_lab(a01), srgb_to_lab(b01)
    e76 = delta_e76(la, lb)
    e00 = delta_e2000(la, lb)
    return {
        "psnr_db": psnr_db(a01, b01),
        "ssim": ssim(a01, b01),
        "delta_e2000_mean": e00[0], "delta_e2000_max": e00[1],
        "delta_e76_mean": e76[0], "delta_e76_max": e76[1],
        "mse": float(np.mean((a01 - b01) ** 2)),
        "max_abs": float(np.max(np.abs(a01 - b01))),
    }


# ===========================================================================
# Precision variants
# ===========================================================================
class PrecLinear(nn.Module):
    """Drop-in replacement for a heavy nn.Linear under one precision variant."""

    def __init__(self, base, mode, h256):
        super().__init__()
        self.mode = mode
        self.in_f = base.weight.shape[1]
        self._h = h256
        self.bias = None if base.bias is None else base.bias.detach().clone().float()
        w = base.weight.detach().float()
        if mode == "fp32":
            self.w = w.clone()
        elif mode == "fp16":
            self.w = w.half()
        elif mode == "bf16":
            self.w = w.bfloat16()
        elif mode == "w8a8":
            q, s = quantize_convrot_i8(w, h256)
            self.w = (q.float() * s[:, None]).contiguous()   # rotated domain, dequantized
        elif mode == "w4a8":
            q, s = quantize_convrot_i4_g64(w, h256, VAE_GROUP)
            self.w = (q.float().reshape(q.shape[0], -1) * s.repeat_interleave(VAE_GROUP, dim=1))
            self.w = self.w.contiguous()
        else:
            raise ValueError(mode)

    def forward(self, x):
        if self.mode == "fp32":
            return F.linear(x, self.w, self.bias)
        if self.mode in ("fp16", "bf16"):
            y = F.linear(x.to(self.w.dtype), self.w, None)
            return y.float() + self.bias
        # int8 activations, H256 rotated basis (ConvRot)
        lead = x.shape[:-1]
        k = self.in_f
        xr = x.reshape(-1, k).float()
        r = (xr.reshape(-1, k // 256, 256) @ self._h.T).reshape(-1, k)
        scale = r.abs().amax(dim=1).clamp(min=1e-30) / 127.0
        q = (r / scale[:, None]).round().clamp(-127, 127)
        xq = (q * scale[:, None]).reshape(*lead, k)
        return F.linear(xq, self.w, self.bias)


class PrecConv2d(nn.Module):
    """VAE conv under one precision variant (weight dtype only; FP32 accumulation)."""

    def __init__(self, base, mode):
        super().__init__()
        self.mode = mode
        self.stride = base.stride
        self.padding = base.padding
        self.dilation = base.dilation
        self.groups = base.groups
        self.bias = None if base.bias is None else base.bias.detach().clone().float()
        w = base.weight.detach().float()
        if mode == "fp32":
            self.w = w.clone()
        elif mode == "fp16":
            self.w = w.half()
        elif mode == "bf16":
            self.w = w.bfloat16()
        else:  # VAE stays F16 in the int8 variants (that is what the export ships)
            self.w = w.half()
            self.mode = "fp16"

    def forward(self, x):
        if self.mode == "fp32":
            return F.conv2d(x, self.w, self.bias, self.stride, self.padding,
                            self.dilation, self.groups)
        y = F.conv2d(x.to(self.w.dtype), self.w, None, self.stride, self.padding,
                     self.dilation, self.groups)
        return y.float() + self.bias.reshape(1, -1, 1, 1)


class Swapper:
    """Replace / restore modules by dotted path."""

    def __init__(self, root):
        self.root = root

    def module(self, path):
        m = self.root
        for p in path.split("."):
            m = getattr(m, p)
        return m

    def set(self, path, new):
        parent, _, name = path.rpartition(".")
        setattr(self.module(parent) if parent else self.root, name, new)


def dit_heavy_paths(depth=36):
    paths = []
    for b in range(depth):
        p = f"blocks.{b}."
        paths += [p + "attn.qkv", p + "attn.proj", p + "cross_attn.q_linear",
                  p + "cross_attn.k_linear", p + "cross_attn.v_linear",
                  p + "cross_attn.proj", p + "mlp.w12", p + "mlp.w3"]
    return paths + ["mlp_ca.fc1", "mlp_ca.fc2"]


def dino_heavy_paths(n_blocks=18):
    paths = []
    for b in range(n_blocks):
        p = f"blocks.{b}."
        paths += [p + "attn.qkv", p + "attn.proj", p + "mlp.fc1", p + "mlp.fc2"]
    return paths


def vae_conv_paths(vae):
    return [n for n, m in vae.named_modules() if isinstance(m, nn.Conv2d)]


def apply_variant(models, mode, h256):
    """Wrap the shipped tensors in `mode`; returns an undo list."""
    vae, venc, model = models
    undo = []
    if mode == "fp32":
        return undo
    for p in dit_heavy_paths():
        s = Swapper(model)
        base = s.module(p)
        w = PrecLinear(base, mode, h256)
        undo.append((s, p, base))
        s.set(p, w)
    for p in dino_heavy_paths():
        s = Swapper(venc)
        base = s.module(p)
        w = PrecLinear(base, mode, h256)
        undo.append((s, p, base))
        s.set(p, w)
    for p in vae_conv_paths(vae):
        s = Swapper(vae)
        base = s.module(p)
        undo.append((s, p, base))
        s.set(p, PrecConv2d(base, mode))
    return undo


def undo_variant(undo):
    for s, p, base in reversed(undo):
        s.set(p, base)


# ===========================================================================
# Pipeline (mirrors inference_vosr_onestep.tiled_latent_inference fast path)
# ===========================================================================
def dino_forward_taps(venc, x, n_blocks=18):
    """prepare_tokens_with_masks + blocks 0..17 (>=18 does not affect layer 17)."""
    h = venc.prepare_tokens_with_masks(x)
    for i in range(n_blocks):
        h = venc.blocks[i](h)
    return h[:, 1:]


def run_pipeline(models, args, lq, z_noise):
    """FP32-structure reference pipeline with the current module precisions applied."""
    vae, venc, model = models
    from tiled_vae import encode_latent
    up = up_mod

    mean = torch.tensor(venc_cfg["latents_mean"], device=lq.device).view(1, -1, 1, 1)
    istd = 1.0 / torch.tensor(venc_cfg["latents_std"], device=lq.device).view(1, -1, 1, 1)

    taps = {}
    with torch.no_grad():
        taps["lq_rgb"] = lq
        # --- VAE encode: normalized latent ---
        lq_latent = encode_latent(vae, lq, args, lq.device)[0]
        taps["vae_enc_latent"] = lq_latent
        # --- DINOv2 448 ---
        raw_image = (0.5 * lq + 0.5) * 255
        dino_in = up.preprocess_raw_image(raw_image, args)
        taps["dino_input_448"] = dino_in
        layer17 = dino_forward_taps(venc, dino_in)
        taps["dino_layer17"] = layer17
        z_ca = model.mlp_ca(model.layer_norm(layer17))
        taps["dino_z_ca"] = z_ca
        # --- one-step flow matching (t: 1 -> 0) ---
        taps["noise_z"] = z_noise
        u = model.forward_flexible(torch.cat([lq_latent, z_noise], 1),
                                   torch.tensor([1.0], device=lq.device),
                                   torch.tensor([0.0], device=lq.device),
                                   [layer17])
        taps["dit_u_out"] = u
        sr = z_noise - u
        taps["sr_latent"] = sr
        # --- VAE decode ---
        sr_u = sr / istd + mean
        taps["vae_dec_rgb"] = vae.decode(sr_u, return_dict=False)[0].clamp(-1, 1)
    return taps


venc_cfg = None
up_mod = None
TAP_ORDER = ["lq_rgb", "vae_enc_latent", "dino_input_448", "dino_layer17", "dino_z_ca",
             "noise_z", "dit_u_out", "sr_latent", "vae_dec_rgb"]
IMAGE_TAPS = {"lq_rgb", "vae_dec_rgb"}


# ===========================================================================
# Exported-file consistency
# ===========================================================================
def read_aligned_header(path):
    with open(path, "rb") as f:
        head = f.read(8)
        hl = struct.unpack("<Q", head)[0]
        hdr = json.loads(f.read(hl))
    return hdr, 8 + hl, os.path.getsize(path)


def read_tensor(path, hdr_entry, data_start):
    b, e = hdr_entry["data_offsets"]
    np_dtype = {"F32": np.float32, "F16": np.float16, "I8": np.int8,
                "BF16": np.uint16, "U8": np.uint8}[hdr_entry["dtype"]]
    with open(path, "rb") as f:
        f.seek(data_start + b)
        buf = f.read(e - b)
    return torch.from_numpy(np.frombuffer(buf, dtype=np_dtype).copy()).reshape(hdr_entry["shape"])


def blake3_file(path):
    """b3sum CLI (the vosr venv has no blake3 module)."""
    import subprocess
    try:
        out = subprocess.run(["b3sum", "-l", "32", path], capture_output=True, check=True)
        return out.stdout.decode().split()[0]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_export(models, h256):
    """Recompute every shipped code from the source checkpoints and compare to the files.

    All folding math runs on CPU in FP64 (MPS has no float64), exactly like the exporter.
    """
    vae, venc, model = models
    # Bitwise comparability with the exporter: it folds on CPU, so recompute on CPU.
    vae.cpu(); venc.cpu(); model.cpu()
    h256c = h256.float().cpu()

    def D(t):      # fp64 reference for the fold
        return t.detach().float().cpu().double()

    def C(t):      # fp32 cpu for comparison / fp16 rounding
        return t.detach().float().cpu().float()

    mean = torch.tensor(venc_cfg["latents_mean"], dtype=torch.float64)
    std = torch.tensor(venc_cfg["latents_std"], dtype=torch.float64)
    inv_std = 1.0 / std

    sd_vae = {k: v for k, v in vae.state_dict().items()}
    W_co = D(sd_vae["encoder.conv_out.weight"])
    b_co = D(sd_vae["encoder.conv_out.bias"])
    W_qc = D(sd_vae["quant_conv.weight"])[:16, :, 0, 0]
    b_qc = D(sd_vae["quant_conv.bias"])[:16]
    W_enc = torch.einsum("oi,icxy->ocxy", W_qc * inv_std[:, None], W_co)
    b_enc = ((W_qc @ b_co + b_qc) - mean) * inv_std
    W_pqc = D(sd_vae["post_quant_conv.weight"])[:, :, 0, 0]
    b_pqc = D(sd_vae["post_quant_conv.bias"])
    W_p = W_pqc * std[None, :]
    b_p = W_pqc @ mean + b_pqc

    expected = {}   # name -> (tensor_on_cpu, kind)

    def add(name, t, kind):
        assert name not in expected, name
        expected[name] = (t, kind)

    # ---- VAE ----
    for name, t in sd_vae.items():
        if name.startswith(("quant_conv.", "encoder.conv_out.", "post_quant_conv.")):
            continue
        key = "vae." + name
        if name.endswith(".gamma"):
            add(key, C(t).reshape(t.shape[0]).contiguous(), "f32")
        elif name.endswith(".bias"):
            add(key, C(t).contiguous(), "f32")
        elif t.dim() == 4 and tuple(t.shape[2:]) == (3, 3):
            add(key, C(t).reshape(t.shape[0], t.shape[1], 9).permute(2, 0, 1).contiguous(), "f16")
        elif t.dim() == 4 and tuple(t.shape[2:]) == (1, 1):
            add(key, C(t).reshape(t.shape[0], t.shape[1]).contiguous(), "f16")
    add("vae.encoder.conv_out.weight",
        W_enc.float().reshape(16, W_co.shape[1], 9).permute(2, 0, 1).contiguous(), "f16")
    add("vae.encoder.conv_out.bias", b_enc.float().contiguous(), "f32")
    add("vae.post_quant_conv.weight", W_p.float().contiguous(), "f16")
    add("vae.post_quant_conv.bias", b_p.float().contiguous(), "f32")

    # ---- DINOv2 ----
    sd_dino = {k: v for k, v in venc.state_dict().items()}
    pos = venc.interpolate_pos_encoding(torch.zeros(1, 1025, 1024), 448, 448).clone()
    pos[:, 0:1, :] += venc.cls_token.detach().float()
    add("dino.pos_embed_448", pos[0].contiguous(), "f32")
    add("dino.patch_embed.weight", C(sd_dino["patch_embed.proj.weight"]).reshape(1024, 588).contiguous(), "f32")
    add("dino.patch_embed.bias", C(sd_dino["patch_embed.proj.bias"]).contiguous(), "f32")
    for b in range(18):
        p, q = f"blocks.{b}.", f"dino.blocks.{b}."
        add(q + "norm1.weight", C(sd_dino[p + "norm1.weight"]).contiguous(), "f32")
        add(q + "norm2.weight", C(sd_dino[p + "norm2.weight"]).contiguous(), "f32")
        W_qkv = C(sd_dino[p + "attn.qkv.weight"])
        add(q + "attn.qkv.bias", (D(sd_dino[p + "attn.qkv.bias"])
                                  + W_qkv.double() @ D(sd_dino[p + "norm1.bias"])).float().contiguous(), "f32")
        add(q + "attn.qkv.weight", W_qkv, "heavy")
        ls1 = D(sd_dino[p + "ls1.gamma"])
        add(q + "attn.proj.bias", (ls1 * D(sd_dino[p + "attn.proj.bias"])).float().contiguous(), "f32")
        add(q + "attn.proj.weight", (ls1[:, None] * D(sd_dino[p + "attn.proj.weight"])).float().contiguous(), "heavy")
        W_fc1 = C(sd_dino[p + "mlp.fc1.weight"])
        add(q + "mlp.fc1.bias", (D(sd_dino[p + "mlp.fc1.bias"])
                                 + W_fc1.double() @ D(sd_dino[p + "norm2.bias"])).float().contiguous(), "f32")
        add(q + "mlp.fc1.weight", W_fc1, "heavy")
        ls2 = D(sd_dino[p + "ls2.gamma"])
        add(q + "mlp.fc2.bias", (ls2 * D(sd_dino[p + "mlp.fc2.bias"])).float().contiguous(), "f32")
        add(q + "mlp.fc2.weight", (ls2[:, None] * D(sd_dino[p + "mlp.fc2.weight"])).float().contiguous(), "heavy")

    # ---- LightningDiT ----
    sd_dit = {k: v for k, v in model.state_dict().items()}
    add("dit.x_embedder.weight", C(sd_dit["x_embedder.proj.weight"]).reshape(1536, 128).contiguous(), "f32")
    add("dit.x_embedder.bias", C(sd_dit["x_embedder.proj.bias"]).contiguous(), "f32")
    for k in ("t_embedder.mlp.0", "t_embedder.mlp.2", "t_block.1"):
        add(f"dit.{k}.weight", C(sd_dit[f"{k}.weight"]).contiguous(), "f32")
        add(f"dit.{k}.bias", C(sd_dit[f"{k}.bias"]).contiguous(), "f32")
    add("dit.feat_rope.cos", C(sd_dit["feat_rope.freqs_cos"]).contiguous(), "f32")
    add("dit.feat_rope.sin", C(sd_dit["feat_rope.freqs_sin"]).contiguous(), "f32")
    W_ca1 = C(sd_dit["mlp_ca.fc1.weight"])
    add("dit.layer_norm.weight", C(sd_dit["layer_norm.weight"]).contiguous(), "f32")
    add("dit.mlp_ca.fc1.bias", (D(sd_dit["mlp_ca.fc1.bias"])
                                + W_ca1.double() @ D(sd_dit["layer_norm.bias"])).float().contiguous(), "f32")
    add("dit.mlp_ca.fc1.weight", W_ca1, "heavy")
    add("dit.mlp_ca.fc2.bias", C(sd_dit["mlp_ca.fc2.bias"]).contiguous(), "f32")
    add("dit.mlp_ca.fc2.weight", C(sd_dit["mlp_ca.fc2.weight"]), "heavy")

    with torch.no_grad():
        c_t1 = model.t_embedder(torch.tensor([1.0]))
        c0_t1 = model.t_block(c_t1)
        shift_fin, scale_fin = model.final_layer.adaLN_modulation(c_t1).chunk(2, dim=1)
    add("dit.final_layer.t1_f0",
        (C(sd_dit["final_layer.norm_final.weight"]) * (1.0 + scale_fin[0])).contiguous(), "f32")
    add("dit.final_layer.t1_f1", shift_fin[0].contiguous(), "f32")
    add("dit.final_layer.norm_final.weight", C(sd_dit["final_layer.norm_final.weight"]).contiguous(), "f32")
    add("dit.final_layer.adaLN_modulation.1.weight", C(sd_dit["final_layer.adaLN_modulation.1.weight"]).contiguous(), "f32")
    add("dit.final_layer.adaLN_modulation.1.bias", C(sd_dit["final_layer.adaLN_modulation.1.bias"]).contiguous(), "f32")
    add("dit.final_layer.linear.weight", C(sd_dit["final_layer.linear.weight"]).contiguous(), "f32")
    add("dit.final_layer.linear.bias", C(sd_dit["final_layer.linear.bias"]).contiguous(), "f32")
    for b in range(36):
        p, q = f"blocks.{b}.", f"dit.blocks.{b}."
        add(q + "scale_shift_table", C(sd_dit[p + "scale_shift_table"]).contiguous(), "f32")
        add(q + "norm1.weight", C(sd_dit[p + "norm1.weight"]).contiguous(), "f32")
        add(q + "norm2.weight", C(sd_dit[p + "norm2.weight"]).contiguous(), "f32")
        add(q + "attn.q_norm.weight", C(sd_dit[p + "attn.q_norm.weight"]).contiguous(), "f32")
        add(q + "attn.k_norm.weight", C(sd_dit[p + "attn.k_norm.weight"]).contiguous(), "f32")
        add(q + "cross_attn.q_norm.weight", C(sd_dit[p + "cross_attn.q_norm.weight"]).contiguous(), "f32")
        add(q + "cross_attn.k_norm.weight", C(sd_dit[p + "cross_attn.k_norm.weight"]).contiguous(), "f32")
        sst = C(sd_dit[p + "scale_shift_table"]).unsqueeze(0).double()
        sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = (
            sst + c0_t1.reshape(1, 6, 1536).double()).chunk(6, dim=1)
        add(q + "t1_f0_msa", (C(sd_dit[p + "norm1.weight"]).double() * (1.0 + sc_msa.reshape(1536))).float().contiguous(), "f32")
        add(q + "t1_f1_msa", sh_msa.reshape(1536).float().contiguous(), "f32")
        add(q + "t1_gate_msa", g_msa.reshape(1536).float().contiguous(), "f32")
        add(q + "t1_f0_mlp", (C(sd_dit[p + "norm2.weight"]).double() * (1.0 + sc_mlp.reshape(1536))).float().contiguous(), "f32")
        add(q + "t1_f1_mlp", sh_mlp.reshape(1536).float().contiguous(), "f32")
        add(q + "t1_gate_mlp", g_mlp.reshape(1536).float().contiguous(), "f32")
        for src in ("attn.qkv", "attn.proj", "cross_attn.q_linear", "cross_attn.proj",
                    "mlp.w12", "mlp.w3"):
            add(q + src + ".bias", C(sd_dit[p + src + ".bias"]).contiguous(), "f32")
        add(q + "cross_attn.kv_linear.weight",
            torch.cat([C(sd_dit[p + "cross_attn.k_linear.weight"]),
                       C(sd_dit[p + "cross_attn.v_linear.weight"])], 0).contiguous(), "heavy")
        add(q + "cross_attn.kv_linear.bias",
            torch.cat([C(sd_dit[p + "cross_attn.k_linear.bias"]),
                       C(sd_dit[p + "cross_attn.v_linear.bias"])], 0).contiguous(), "f32")
        for src in ("attn.qkv", "attn.proj", "cross_attn.q_linear", "cross_attn.proj",
                    "mlp.w12", "mlp.w3"):
            add(q + src + ".weight", C(sd_dit[p + src + ".weight"]), "heavy")

    report = {}
    for tag, path in (("w8a8", W8A8_PATH), ("fp16", F16_PATH)):
        hdr, data_start, fbytes = read_aligned_header(path)
        names = [k for k in hdr if k != "__metadata__"]
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected) - {n + "_scale" for n in expected})
        exact, checked, worst, worst_name = 0, 0, 0.0, ""
        heavy_checked = 0
        for name, (want, kind) in expected.items():
            got = read_tensor(path, hdr[name], data_start)
            checked += 1
            if kind == "f32":
                d = (got.float() - want).abs().max().item()
            elif kind == "f16":
                d = (got.float() - want.half().float()).abs().max().item()
            else:
                heavy_checked += 1
                if tag == "fp16":
                    d = (got.float() - want.half().float()).abs().max().item()
                else:
                    q, s = quantize_convrot_i8(want, h256c)
                    se = read_tensor(path, hdr[name + "_scale"], data_start)
                    bad = (got.to(torch.int8) != q).sum().item()
                    d = max(float(bad), (se - s).abs().max().item())
            if d == 0.0:
                exact += 1
            if d > worst:
                worst, worst_name = d, name
        report[tag] = {
            "path": path, "file_bytes": fbytes, "sha256": sha256_file(path),
            "n_tensors_in_file": len(names), "n_expected": len(expected),
            "n_heavy": heavy_checked, "n_checked": checked, "n_exact": exact,
            "all_exact": exact == checked and not missing and not extra,
            "missing": missing, "extra": extra,
            "worst_abs_diff": worst, "worst_tensor": worst_name,
        }
    return report


# ===========================================================================
# main
# ===========================================================================
def main():
    global venc_cfg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=TEST_IMAGE)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--variants", default="fp32,bf16,fp16,w8a8,w4a8")
    ap.add_argument("--skip-export-check", action="store_true")
    ap.add_argument("--no-determinism", action="store_true")
    ap.add_argument("--manifest-only", action="store_true",
                    help="regenerate MANIFEST.json/generation.json and the symlink from an "
                         "existing quant_eval.json, without running the pipeline")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count())
    global up_mod
    prepare_imports()
    import inference_vosr_onestep as _up        # sets torch.hub dir to a relative path...
    up_mod = _up
    prepare_imports()                            # ...so restore the real hub dir afterwards
    torch._dynamo.config.disable = True          # eager fp32 reference (predictable numerics)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device(a.device)

    args = json.load(open(DIT_ARGS))
    for k in ("tile_size", "tile_overlap"):
        args.setdefault(k, 512 if k == "tile_size" else 32)
    args["tile_size"], args["tile_overlap"] = 512, 32
    args["vae_tile_size"], args["vae_tile_overlap"] = 0, None   # full-image VAE
    args["posterior_mode"] = True
    args["infer_steps"] = 1
    ns_args = types.SimpleNamespace(**args)

    vcfg = json.load(open(os.path.join(VAE_DIR, "config.json")))
    venc_cfg = {"latents_mean": list(vcfg["latents_mean"]),
                "latents_std": list(vcfg["latents_std"])}

    if a.manifest_only:
        qjson = os.path.join(a.out_dir, "quant_eval.json")
        out = json.load(open(qjson))
        write_manifest(a.models, out, qjson, hadamard_256())
        print(f"[write] {CURRENT_LINK} -> vosr2-w8a8", flush=True)
        return

    # ---- real image -> LQ tensor ----
    from PIL import Image
    from torchvision import transforms
    img = Image.open(a.image).convert("RGB")
    print(f"[image] {a.image} {img.size}", flush=True)
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)   # upscale=1, fixed 512
    lq = (transforms.ToTensor()(img).unsqueeze(0).to(dev) * 2.0 - 1.0)

    # ---- models ----
    t0 = time.time()
    print("[models] building (fp32)", flush=True)
    vae = build_vae(dev)
    venc = build_dino(dev)
    model = build_dit(args, dev)
    from safetensors.torch import load_file
    res = model.load_state_dict(load_file(DIT_CKPT), strict=False)
    assert not res.missing_keys and not res.unexpected_keys, res
    models = (vae, venc, model)
    h256 = hadamard_256().to(dev)
    print(f"[models] ready in {time.time() - t0:.1f}s", flush=True)

    # ---- fixed noise, generated once on CPU so every variant sees the same z ----
    g = torch.Generator(device="cpu").manual_seed(SEED)
    z_noise = torch.randn(1, 16, IMG_SIZE // 8, IMG_SIZE // 8, generator=g).to(dev)

    # ---- reference run ----
    torch.manual_seed(SEED)
    t0 = time.time()
    ref = run_pipeline(models, ns_args, lq, z_noise)
    t_ref = time.time() - t0
    print(f"[ref] fp32 pipeline {t_ref:.1f}s", flush=True)

    det = None
    if not a.no_determinism:
        t0 = time.time()
        ref2 = run_pipeline(models, ns_args, lq, z_noise)
        det = {k: {"rel_l2": rel_l2(ref2[k].float().cpu(), ref[k].float().cpu()),
                   "max_abs": float((ref2[k].float() - ref[k].float()).abs().max())}
               for k in TAP_ORDER}
        print(f"[ref] determinism re-run {time.time() - t0:.1f}s: "
              f"max over taps {max(v['max_abs'] for v in det.values()):.3e}", flush=True)
        del ref2
        gc.collect()

    # ---- dump reference taps ----
    dumps = {}
    for k in TAP_ORDER:
        t = ref[k].float().cpu().contiguous()
        path = os.path.join(a.out_dir, f"{k}.bin")
        t.numpy().tofile(path)
        dumps[k] = {"path": path, "shape": list(t.shape), "dtype": "float32",
                    "bytes": os.path.getsize(path),
                    "absmax": float(t.abs().max()), "mean": float(t.mean()),
                    "rms": float(t.pow(2).mean().sqrt())}
    print(f"[dump] {len(dumps)} taps -> {a.out_dir}", flush=True)

    # ---- variants ----
    variants = [v for v in a.variants.split(",") if v]
    results = {}
    for mode in variants:
        if mode == "fp32":
            results["fp32"] = {
                "definition": "original FP32 checkpoint precision (this is the reference)",
                "rel_l2": {k: 0.0 for k in TAP_ORDER},
                "max_abs": {k: 0.0 for k in TAP_ORDER},
                "dit_u_out": {"rel_l2": 0.0}, "sr_latent": {"rel_l2": 0.0},
                "vae_enc_latent": {"rel_l2": 0.0}, "dino_layer17": {"rel_l2": 0.0},
                "dino_z_ca": {"rel_l2": 0.0},
                "vae_dec_rgb": {"rel_l2": 0.0, "psnr_db": 99.0, "ssim": 1.0,
                                "delta_e2000_mean": 0.0, "delta_e2000_max": 0.0,
                                "delta_e76_mean": 0.0, "delta_e76_max": 0.0,
                                "mse": 0.0, "max_abs": 0.0},
            }
            continue
        t0 = time.time()
        undo = apply_variant(models, mode, h256)
        try:
            taps = run_pipeline(models, ns_args, lq, z_noise)
        finally:
            undo_variant(undo)
            gc.collect()
        dt = time.time() - t0
        r = {"definition": VARIANT_DEF[mode], "seconds": round(dt, 1)}
        r["rel_l2"] = {k: rel_l2(taps[k].float().cpu(), ref[k].float().cpu()) for k in TAP_ORDER}
        r["max_abs"] = {k: float((taps[k].float() - ref[k].float()).abs().max()) for k in TAP_ORDER}
        r["dit_u_out"] = {"rel_l2": r["rel_l2"]["dit_u_out"]}
        r["vae_dec_rgb"] = {"rel_l2": r["rel_l2"]["vae_dec_rgb"]}
        r["vae_dec_rgb"].update(image_metrics(_as_np01(taps["vae_dec_rgb"]),
                                              _as_np01(ref["vae_dec_rgb"])))
        r["sr_latent"] = {"rel_l2": r["rel_l2"]["sr_latent"]}
        r["vae_enc_latent"] = {"rel_l2": r["rel_l2"]["vae_enc_latent"]}
        r["dino_layer17"] = {"rel_l2": r["rel_l2"]["dino_layer17"]}
        r["dino_z_ca"] = {"rel_l2": r["rel_l2"]["dino_z_ca"]}
        results[mode] = r
        print(f"[{mode}] {dt:.1f}s  u rel-L2 {r['rel_l2']['dit_u_out']:.4e}  "
              f"rgb PSNR {r['vae_dec_rgb']['psnr_db']:.2f} dB  SSIM {r['vae_dec_rgb']['ssim']:.5f}  "
              f"dE2000 {r['vae_dec_rgb']['delta_e2000_mean']:.3f}/{r['vae_dec_rgb']['delta_e2000_max']:.2f}",
              flush=True)
        del taps
        gc.collect()

    # ---- exported artifact consistency ----
    export_check = None
    if not a.skip_export_check:
        t0 = time.time()
        print("[export-check] verifying shipped codes against the source checkpoints", flush=True)
        export_check = check_export(models, h256)
        for tag, v in export_check.items():
            print(f"[export-check] {tag}: {v['n_exact']}/{v['n_checked']} exact, "
                  f"heavy={v['n_heavy']}, worst={v['worst_abs_diff']:.3e}, "
                  f"all_exact={v['all_exact']} ({time.time() - t0:.1f}s)", flush=True)

    # ---- json ----
    out = {
        "reference": {
            "image": a.image,
            "image_size": [IMG_SIZE, IMG_SIZE],
            "device": str(dev),
            "seed": SEED,
            "noise_generator": "torch.Generator(device='cpu').manual_seed(42) -> randn(1,16,64,64)",
            "infer_steps": 1,
            "t_schedule": "linear 1.0 -> 0.0",
            "tile_size": 512, "tile_overlap": 32, "vae_tile_size": 0,
            "pipeline": "VAE encode -> DINOv2 blocks 0..17 -> layer_norm+mlp_ca -> "
                        "DiT(t=1,r=0) -> z-u -> VAE decode",
            "seconds_fp32": round(t_ref, 1),
            "sanity_sr_vs_lq": {
                "psnr_db": psnr_db(_as_np01(ref["vae_dec_rgb"]), _as_np01(ref["lq_rgb"])),
                "ssim": ssim(_as_np01(ref["vae_dec_rgb"]), _as_np01(ref["lq_rgb"])),
                "note": "1x refinement: the SR output must stay close to the LQ input",
            },
            "torch": torch.__version__,
        },
        "metric_definitions": {
            "rel_l2": "||a-b||_2 / ||b||_2 over the whole tensor",
            "psnr_db": "10*log10(1/MSE), RGB in [0,1], peak 1.0",
            "ssim": "per-channel SSIM averaged; 11x11 Gaussian sigma=1.5, C1=0.01^2, C2=0.03^2",
            "delta_e2000": "CIEDE2000 (Sharma 2005) on sRGB->D65 CIELAB, kL=kC=kH=1, mean/max per pixel",
            "delta_e76": "CIE76 Euclidean distance in CIELAB, mean/max per pixel",
        },
        "variant_definitions": VARIANT_DEF,
        "dumps": dumps,
        "fp32_determinism": det,
        "variants": results,
        "export_check": export_check,
        "tensor_layout": {
            "3x3_conv": "[9, OC, IC] tap-major (ky*3+kx)",
            "1x1_conv": "[OC, IC]",
            "rmsnorm2d_gamma": "[C] (was [C,1,1])",
            "int8_weight": "[OC, IC] I8 + <name>_scale [OC] F32 in the H256-rotated basis",
            "alignment": "data section starts on a 16384-byte boundary, every tensor 256-byte aligned",
        },
    }
    qpath = os.path.join(a.out_dir, "quant_eval.json")
    with open(qpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[write] {qpath}", flush=True)

    # ---- MANIFEST.json + generation.json + vosr2-current ----
    write_manifest(a.models, out, qpath, h256)
    print(f"[write] {CURRENT_LINK} -> vosr2-w8a8", flush=True)


VARIANT_DEF = {
    "fp32": "original FP32 checkpoints",
    "bf16": "shipped heavy weights + GEMM activations bfloat16, FP32 accumulate; VAE conv bf16 weights",
    "fp16": "shipped heavy weights + GEMM activations float16, FP32 accumulate; VAE conv F16 weights",
    "w8a8": "ConvRot H256 INT8 weights (per-row absmax/127) + dynamic H256 INT8 activations "
            "(per-token absmax/127); VAE conv F16 as shipped",
    "w4a8": "ConvRot H256 INT4 weights (group-64 along IC, absmax/7) + dynamic H256 INT8 "
            "activations; VAE conv F16 as shipped",
}


def write_manifest(models_root, quant, qpath, h256):
    import datetime
    w8_dir = os.path.join(models_root, "vosr2-w8a8")
    f16_dir = os.path.join(models_root, "vosr2-fp16")
    w8 = os.path.join(w8_dir, "vosr2_w8a8_convrot.safetensors")
    f16 = os.path.join(f16_dir, "vosr2_fp16.safetensors")
    export_report = {}
    rp = os.path.join(OUT_DIR, "export_report.json")
    if os.path.isfile(rp):
        export_report = json.load(open(rp))

    known = {v["path"]: v["sha256"] for v in (quant.get("export_check") or {}).values()}

    def digest(p):
        hdr, data_start, nbytes = read_aligned_header(p)
        return {
            "path": p,
            "bytes": nbytes,
            "sha256": known.get(p) or sha256_file(p),
            "blake3": blake3_file(p),
            "n_tensors": len([k for k in hdr if k != "__metadata__"]),
            "data_section_start": data_start,
            "page_aligned_16k": data_start % 16384 == 0,
            "metadata": hdr.get("__metadata__"),
        }

    qv = quant["variants"]
    manifest = {
        "model": "vosr2",
        "name": "VOSR 2.0 1.4B one-step super-resolution",
        "variant": "w8a8_convrot (current)",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "producer": "scripts/export_vosr_weights.py",
        "evaluator": "scripts/eval_quant_quality.py",
        "source_checkpoints": {
            "dit": {"path": DIT_CKPT, "sha256": sha256_file(DIT_CKPT),
                    "blake3": blake3_file(DIT_CKPT), "dtype": "F32",
                    "params": "LightningDiT 1.4B, depth 36, hidden 1536, heads 24"},
            "dino": {"path": DINO_CKPT, "sha256": sha256_file(DINO_CKPT),
                     "blake3": blake3_file(DINO_CKPT),
                     "dtype": "F32", "blocks_used": [0, 17], "blocks_dropped": [18, 23]},
            "vae": {"path": os.path.join(VAE_DIR, "diffusion_pytorch_model.safetensors"),
                    "dtype": "F32",
                    "sha256": sha256_file(os.path.join(VAE_DIR, "diffusion_pytorch_model.safetensors")),
                    "blake3": blake3_file(os.path.join(VAE_DIR, "diffusion_pytorch_model.safetensors"))},
        },
        "files": {
            "w8a8": digest(w8),
            "fp16": digest(f16),
        },
        "layout": {
            "3x3_conv": "[9, OC, IC] tap-major",
            "1x1_conv": "[OC, IC]",
            "rmsnorm2d_gamma": "[C]",
            "convrot_weight": "[OC, IC] I8 in the H256 basis, plus <name>_scale [OC] F32",
            "convrot_activation": "per token, H256 rotation, dynamic absmax/127",
            "alignment": "16384-byte data section start, 256-byte tensor alignment",
            "note": "padded between tensors, so stricter safetensors readers (the reference "
                    "python/rust library rejects non-contiguous offsets) will refuse the file; "
                    "src/safetensors.cpp reads data_offsets directly",
        },
        "prefolding": {
            "vae": "encoder.conv_out <- quant_conv[:16] + (z-mean)/std ; "
                   "post_quant_conv <- (z*std+mean) ; F16 weights, F32 bias",
            "dino": "norm1.bias->qkv.bias, ls1.gamma->proj rows, norm2.bias->fc1.bias, "
                    "ls2.gamma->fc2 rows, pos_embed_448 = interpolated pos + cls_token at row 0",
            "dit": "layer_norm.bias->mlp_ca.fc1.bias, k_linear+v_linear->kv_linear, "
                   "t=1 AdaLN vectors precomputed (t1_f0/t1_f1/t1_gate per block and final)",
            "verified": {
                "vae": export_report.get("vae", {}).get("verify"),
                "dino": export_report.get("dino", {}).get("verify_fold"),
                "dit": export_report.get("dit", {}).get("verify_fold"),
            },
        },
        "quality": {
            "reference_dump": os.path.join(OUT_DIR, "quant_eval.json"),
            "relative_to": "FP32 reference on the same 512x512 image, seed 42",
            "variants": {k: {
                "dit_u_out_rel_l2": v.get("dit_u_out", {}).get("rel_l2"),
                "sr_latent_rel_l2": v.get("sr_latent", {}).get("rel_l2"),
                "vae_dec_rgb_rel_l2": v.get("vae_dec_rgb", {}).get("rel_l2"),
                "vae_dec_rgb_psnr_db": v.get("vae_dec_rgb", {}).get("psnr_db"),
                "vae_dec_rgb_ssim": v.get("vae_dec_rgb", {}).get("ssim"),
                "vae_dec_rgb_delta_e2000_mean": v.get("vae_dec_rgb", {}).get("delta_e2000_mean"),
                "vae_dec_rgb_delta_e2000_max": v.get("vae_dec_rgb", {}).get("delta_e2000_max"),
            } for k, v in qv.items()},
            "export_consistency": {k: {"n_exact": v["n_exact"], "n_checked": v["n_checked"],
                                       "all_exact": v["all_exact"]}
                                   for k, v in (quant["export_check"] or {}).items()},
        },
        "reference_binaries": {k: {"path": v["path"], "shape": v["shape"]}
                               for k, v in quant["dumps"].items()},
        "consumer_contract": {
            "dit_t_embedding": "t_embedder(1.0) -> t_block -> per-block scale_shift_table add "
                               "(t is fixed at 1.0 for the one-step model)",
            "dit_attention": "24 heads x 64, RMSNorm q/k (eps 1e-6), RoPE theta=10000 applied "
                             "to q and k before SDPA, scale 1/sqrt(64)",
            "dit_mlp": "SwiGLU: w12 -> chunk(2) -> silu(x1)*x2 -> w3",
            "dit_mlp_ca": "GELU with tanh approximation (timm Mlp), LayerNorm eps 1e-5",
            "dino_layernorm_eps": 1e-6,
            "dino_mlp_gelu": "exact erf GELU",
            "vae_rmsnorm2d": "x * rsqrt(mean_c(x^2)+1e-12) * gamma",
            "vae_silu": "SiLU after every RMSNorm2D",
        },
    }
    with open(os.path.join(w8_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    generation = {
        "model": "vosr2-1.4b-onestep",
        "weights_dir": w8_dir,
        "pipeline": ["vae.encode", "dinov2.blocks[0..17]", "layer_norm+mlp_ca",
                     "lightningdit(1 step)", "vae.decode"],
        "sampling": {
            "infer_steps": 1,
            "schedule": "linear",
            "t": [1.0, 0.0],
            "t_embedding_value": 1.0,
            "auxiliary_time_cond": False,
            "cfg": "none (distilled one-step)",
            "seed": 42,
            "update": "z <- z - (t_cur - t_next) * u  =>  z - u",
        },
        "preprocess": {
            "lq_range": "[-1, 1] after /255*2-1",
            "dino_size": 448,
            "dino_resize": "bicubic, clip to [0,1]",
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
            "dino_normalized_input": "(lq*0.5+0.5) -> bicubic 448 -> clip -> (x-mean)/std",
        },
        "vae": {
            "scale_factor": 8,
            "latents_mean": venc_cfg["latents_mean"],
            "latents_std": venc_cfg["latents_std"],
            "encode": "(z - mean) / std   (folded into encoder.conv_out)",
            "decode": "z * std + mean     (folded into post_quant_conv)",
            "posterior": "latent_dist.mode()",
        },
        "dit": {
            "in_channels": 32, "out_channels": 16, "patch_size": 2,
            "hidden_size": 1536, "depth": 36, "num_heads": 24, "head_dim": 64,
            "mlp_ratio": 4, "swiglu": True, "qk_norm": "rmsnorm", "rope_theta": 10000,
            "rope_seq_len": 32, "norm": "rmsnorm", "norm_eps": 1e-6,
            "tokens": 1024, "latent": "64x64 for a 512x512 input",
        },
        "dino": {"arch": "vit_large patch14", "input": 448, "tokens": 1025,
                 "blocks": [0, 17], "hidden": 1024, "heads": 16, "head_dim": 64,
                 "layer_norm_eps": 1e-6},
        "tiling": {"tile_size": 512, "tile_overlap": 64,
                   "vae_tile_size": 512, "vae_tile_overlap": 64,
                   "batch_tiles": 8,
                   "fast_4k_preset": {"tile_overlap": 32, "vae_tile_overlap": 32},
                   "note": "512x512 keeps VAE channel-last F16 planes inside M5 Max SLC; a 512x512 input fits in one tile"},
        "postprocess": {"color_fix": "wavelet (5-level Haar dual-tree lifting low-frequency swap)",
                        "clamp": "[-1, 1] after VAE decode, then *0.5+0.5 to [0,1]"},
        "quantization": {
            "w8a8": "ConvRot H256 INT8 weights + dynamic H256 INT8 activations",
            "fp16": "F16 weights, FP32 bias and accumulation",
        },
    }
    with open(os.path.join(w8_dir, "generation.json"), "w") as f:
        json.dump(generation, f, indent=2)

    # vosr2-current -> vosr2-w8a8
    if os.path.islink(CURRENT_LINK) or os.path.exists(CURRENT_LINK):
        os.unlink(CURRENT_LINK)
    os.symlink(w8_dir, CURRENT_LINK)


if __name__ == "__main__":
    main()
