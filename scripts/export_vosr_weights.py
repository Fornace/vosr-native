#!/usr/bin/env python3
"""VOSR 2.0 (1.4B one-step) weight exporter.

Produces two pre-folded, pre-rotated checkpoints consumed directly by `src/*.mm`:

  ~/Models/vosr2-w8a8/vosr2_w8a8_convrot.safetensors   (H256 ConvRot INT8 weights)
  ~/Models/vosr2-fp16/vosr2_fp16.safetensors           (F16 weights)

What is folded here (FP64 arithmetic, then cast):

  VAE (Qwen-Image 2D, AutoencoderKLQwenImage2D)
    * encoder.conv_out  +  quant_conv[:16]  +  (z - mean)/std  ->  vae.encoder.conv_out
      The 1x1 quant_conv sits AFTER the 3x3 encoder.conv_out, so folding it is exact
      everywhere, borders included.
    * (z * std + mean) + post_quant_conv -> vae.post_quant_conv (1x1, no padding).
      decoder.conv_in stays separate on purpose: a nonzero bias pushed through a 3x3
      zero-padded conv would change the 1-pixel border.

  DINOv2-L (blocks 0..17 only; args.json layer_dinov2b_list = [17])
    * 448x448 interpolated position embedding + cls_token -> dino.pos_embed_448
    * norm1.bias  -> attn.qkv.bias          (LayerNorm bias fold)
    * ls1.gamma   -> attn.proj rows + bias  (LayerScale fold)
    * norm2.bias  -> mlp.fc1.bias
    * ls2.gamma   -> mlp.fc2 rows + bias
    * heavy linears get H256 ConvRot INT8 (w8a8 file) or F16 (fp16 file)

  LightningDiT 1.4B (36 blocks)
    * layer_norm.bias -> mlp_ca.fc1.bias
    * cross_attn.k_linear + cross_attn.v_linear -> cross_attn.kv_linear
    * the t = 1.0 AdaLN modulation vectors are precomputed (one-step model: t is always 1)

Rotation identity used by the ConvRot path:
    H4 is symmetric with H4 @ H4 = 4 I, so for H256 = kron^4(H4)/16:
    H256.T == H256  and  H256 @ H256 == I256.
    Therefore (x @ H256.T) @ (W @ H256.T).T  ==  x @ W.T, exactly.

Layouts written (all tensors 256-byte aligned; data section starts on a 16 KiB page):
    3x3 conv  -> [9, OC, IC]   (tap-major: ky*3+kx)
    1x1 conv  -> [OC, IC]
    RMSNorm2D gamma (was [C,1,1]) -> [C]
    INT8 weights -> [OC, IC] I8 + <name>_scale [OC] F32
    INT4 group-64 -> not exported (evaluated only, see scripts/eval_quant_quality.py)

The LightTAE VAE (taew2_1_v2) variants are not produced here: `scripts/pack_lighttae_into_vosr.py`
takes one of these full-VAE checkpoints and replaces the encoder, the decoder or both with the
`lighttae.*` tensors the same host code reads (see src/kernel_abi.md, "LightTAE VAE").

Usage:
    vosr-venv/bin/python scripts/export_vosr_weights.py [--out-root ~/Models]
"""

import argparse
import gc
import hashlib
import json
import os
import struct
import sys
import time
import types
from unittest.mock import MagicMock

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HOME = os.path.expanduser("~")
VOSR_REPO = os.path.join(HOME, "works/reference/VOSR")
SRC_ROOT = os.path.join(HOME, "works/artifacts/imagineer/moss-baseline-20261020/models/hf/vosr2")
DIT_CKPT = os.path.join(SRC_ROOT, "VOSR2/checkpoints/ema_model.safetensors")
DIT_ARGS = os.path.join(SRC_ROOT, "VOSR2/args.json")
DINO_CKPT = os.path.join(SRC_ROOT, "torch_cache/checkpoints/dinov2_vitl14_pretrain.pth")
DINO_HUB = os.path.join(SRC_ROOT, "torch_cache/facebookresearch_dinov2_main")
VAE_DIR = os.path.join(SRC_ROOT, "Qwen-Image-vae-2d")

H256_DIM = 256
ALIGN_BYTES = 256
PAGE_BYTES = 16384

# ---------------------------------------------------------------------------
# H256 Hadamard / ConvRot quantization (shared with eval_quant_quality.py)
# ---------------------------------------------------------------------------
H4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))


def hadamard_256():
    """256x256 orthonormal Hadamard: H.T == H and H @ H == I."""
    h4 = torch.tensor(H4, dtype=torch.float64)
    h = h4
    while h.shape[0] < H256_DIM:
        h = torch.kron(h, h4)
    return (h / 16.0).to(torch.float32)


def rotate_h256(w_f32, h256):
    """Rotate each 256-wide input block of a [OC, IC] matrix into the Hadamard basis."""
    out_f, in_f = w_f32.shape
    assert in_f % H256_DIM == 0, f"in_features {in_f} not a multiple of {H256_DIM}"
    return (w_f32.reshape(out_f, in_f // H256_DIM, H256_DIM) @ h256.T).reshape(out_f, in_f)


def quantize_convrot_i8(w_f32, h256):
    """ConvRot W8A8 weight quantization: H256 rotation, per-row absmax/127, RNE to int8."""
    out_f, in_f = w_f32.shape
    assert in_f % H256_DIM == 0
    r = (w_f32.reshape(out_f, in_f // H256_DIM, H256_DIM) @ h256.T).reshape(out_f, in_f)
    scale = r.abs().amax(dim=1).clamp(min=1e-30) / 127.0
    q = (r / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def dequantize_convrot_i8(q_i8, scale):
    """Rotated-domain dequantization (no un-rotation: the consumer rotates activations)."""
    return q_i8.to(torch.float32) * scale[:, None]


def quantize_convrot_i4_g64(w_f32, h256, group=64):
    """ConvRot W4A8 weight quantization (evaluated only, not exported).

    H256 rotation, then symmetric INT4 per group of `group` inputs along IC.
    """
    out_f, in_f = w_f32.shape
    assert in_f % H256_DIM == 0
    assert in_f % group == 0
    r = rotate_h256(w_f32, h256)
    g = r.reshape(out_f, in_f // group, group)
    scale = g.abs().amax(dim=2).clamp(min=1e-30) / 7.0
    q = (g / scale[:, :, None]).round().clamp(-7, 7).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def dequantize_convrot_i4_g64(q_i8, scale, group=64):
    out_f, ngroups, _ = q_i8.shape
    return (q_i8.to(torch.float32) * scale[:, :, None]).reshape(out_f, ngroups * group)


def quantize_act_i8(x_f32, h256):
    """Dynamic per-token INT8 activation quantization in the H256 basis."""
    in_f = x_f32.shape[-1]
    assert in_f % H256_DIM == 0
    lead = x_f32.shape[:-1]
    r = (x_f32.reshape(-1, in_f // H256_DIM, H256_DIM) @ h256.T).reshape(-1, in_f)
    scale = r.abs().amax(dim=1).clamp(min=1e-30) / 127.0
    q = (r / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_act_i8(q_i8, scale):
    return q_i8.to(torch.float32) * scale[:, None]


# ---------------------------------------------------------------------------
# 16 KiB page aligned safetensors writer
# ---------------------------------------------------------------------------
ST_DTYPE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int32: "I32",
    torch.int64: "I64",
}


def save_aligned_safetensors(tensors, out_path, metadata=None,
                             align=ALIGN_BYTES, page=PAGE_BYTES):
    """Write a safetensors file whose data section starts on an exact `page` boundary
    and whose every tensor starts on an `align`-byte boundary inside that section.

    Apple Silicon: page=16384 lets the whole weight region be mmap'd straight into a
    single MTLBuffer with no copy; align=256 keeps every tensor row block aligned.
    """
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    blobs = []
    offset = 0
    # Aligned tensors first so padding gaps stay rare (this layout is not strictly
    # packed: the Apple Silicon zero-copy requirement takes precedence, and
    # src/safetensors.cpp reads data_offsets directly).
    names = sorted(tensors)
    names.sort(key=lambda n: (-(tensors[n].numel() * tensors[n].element_size()) % align, n))
    for name in names:
        t = tensors[name]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name}: not a tensor ({type(t)})")
        t = t.detach().to("cpu").contiguous()
        if t.dtype not in ST_DTYPE:
            raise TypeError(f"{name}: unsupported dtype {t.dtype}")
        raw = t.numpy().tobytes()
        pad = (-offset) % align
        if pad:
            blobs.append(b"\0" * pad)
            offset += pad
        header[name] = {
            "dtype": ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-(8 + len(header_bytes))) % page
    header_bytes += b" " * pad
    assert (8 + len(header_bytes)) % page == 0

    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)
    os.replace(tmp, out_path)
    return {"header_bytes": len(header_bytes), "data_bytes": offset,
            "file_bytes": 8 + len(header_bytes) + offset, "n_tensors": len(tensors)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Model construction (reference implementations)
# ---------------------------------------------------------------------------
def prepare_imports():
    """fairscale is only needed by unused Llama layers inside models/rmsnorm.py."""
    for m in ("fairscale", "fairscale.nn", "fairscale.nn.model_parallel",
              "fairscale.nn.model_parallel.initialize", "fairscale.nn.model_parallel.layers"):
        sys.modules[m] = MagicMock()
    sys.path.insert(0, VOSR_REPO)
    torch.hub.set_dir(os.path.dirname(os.path.dirname(DINO_CKPT)))  # .../torch_cache


def build_dit(args, device="cpu"):
    from models.lightningdit import LightningDiT
    model = LightningDiT(
        input_size=args["resolution"] // 8,
        patch_size=args["patch_size"],
        in_channels=2 * 16,
        out_channels=16,
        hidden_size=args["dim"],
        depth=args["depth"],
        num_heads=args["num_heads"],
        mlp_ratio=args["mlp_ratio"],
        z_dims=args["enc_dim"],
        encdim_ratio=args["encdim_ratio"],
        auxiliary_time_cond=bool(args["auxiliary_time_cond"]),
        use_qknorm=args["use_qknorm"],
        use_swiglu=args["use_swiglu"],
        use_rope=args["use_rope"],
        use_rmsnorm=args["use_rmsnorm"],
        wo_shift=args["wo_shift"],
        num_fused_layers=len(args["layer_dinov2b_list"]),
    )
    return model.to(device).eval()


def build_dino(device="cpu"):
    # The hub dir must point at torch_cache/ (the pretrained .pth lives in checkpoints/)
    torch.hub.set_dir(os.path.dirname(os.path.dirname(DINO_CKPT)))
    enc = torch.hub.load(DINO_HUB, "dinov2_vitl14", source="local")
    del enc.head
    enc.head = torch.nn.Identity()
    return enc.to(device).eval()


def build_vae(device="cpu"):
    from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
    return AutoencoderKLQwenImage2D.from_pretrained(VAE_DIR).to(device).eval()


# ---------------------------------------------------------------------------
# VAE export
# ---------------------------------------------------------------------------
def _conv_parts(w, oc, ic):
    """Unified conv representation -> (kind, weights)."""
    if w.shape[2:] == (3, 3):
        return "3x3", w.reshape(oc, ic, 9).permute(2, 0, 1).contiguous()
    if w.shape[2:] == (1, 1):
        return "1x1", w.reshape(oc, ic).contiguous()
    raise ValueError(f"unexpected conv kernel {tuple(w.shape)}")


def fold_vae(vae, dtype_conv=torch.float16):
    """Return (tensors, report). All folding math in FP64."""
    sd = {k: v for k, v in vae.state_dict().items()}
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.float64)
    std = torch.tensor(vae.config.latents_std, dtype=torch.float64)
    inv_std = 1.0 / std

    W_co = sd["encoder.conv_out.weight"].double()                 # [32, 384, 3, 3]
    b_co = sd["encoder.conv_out.bias"].double()                   # [32]
    W_qc = sd["quant_conv.weight"].double()[:16, :, 0, 0]         # [16, 32] rows 0..15
    b_qc = sd["quant_conv.bias"].double()[:16]                    # [16]

    W_enc = torch.einsum("oi,icxy->ocxy", W_qc * inv_std[:, None], W_co)   # [16,384,3,3]
    b_enc = ((W_qc @ b_co + b_qc) - mean) * inv_std

    W_pqc = sd["post_quant_conv.weight"].double()[:, :, 0, 0]     # [16, 16]
    b_pqc = sd["post_quant_conv.bias"].double()                   # [16]
    W_p = W_pqc * std[None, :]
    b_p = W_pqc @ mean + b_pqc

    out = {}
    report = {
        "latents_mean": mean.tolist(),
        "latents_std": std.tolist(),
        "folded": ["encoder.conv_out<-quant_conv[:16]+(z-mean)/std",
                   "post_quant_conv<-(z*std+mean)"],
        "dropped": ["quant_conv (fully consumed by the encoder fold)",
                    "pos_embed/head/norm of DINOv2 (unused: layer_dinov2b_list=[17])"],
    }
    skipped = []
    for name, t in sd.items():
        if name.startswith("quant_conv."):
            continue
        if name.startswith("encoder.conv_out.") or name.startswith("post_quant_conv."):
            continue
        key = f"vae.{name}"
        if name.endswith(".gamma"):
            c = t.shape[0]
            out[key] = t.reshape(c).to(torch.float32).contiguous()
        elif name.endswith(".bias"):
            out[key] = t.to(torch.float32).contiguous()
        elif name.endswith(".weight"):
            if t.dim() == 4 and t.shape[2:] in ((3, 3), (1, 1)):
                _, wp = _conv_parts(t.float(), t.shape[0], t.shape[1])
                out[key] = wp.to(dtype_conv).contiguous()
            else:
                skipped.append(name)
        else:
            skipped.append(name)

    out["vae.encoder.conv_out.weight"] = _conv_parts(
        W_enc.float(), 16, W_co.shape[1])[1].to(dtype_conv).contiguous()
    out["vae.encoder.conv_out.bias"] = b_enc.float().contiguous()
    out["vae.post_quant_conv.weight"] = W_p.float().to(dtype_conv).contiguous()
    out["vae.post_quant_conv.bias"] = b_p.float().contiguous()
    report["skipped_unexpected"] = skipped
    return out, report


def verify_vae_fold(vae, x=None, z_norm=None, seed=0):
    """End-to-end check of the encoder/decoder folds on the real module.

    Rebuilds a folded VAE (16-channel conv_out, identity quant_conv, 1x1 folded
    post_quant_conv) and compares against the unmodified reference paths.
    """
    g = torch.Generator().manual_seed(seed)
    if x is None:
        x = torch.randn(1, 3, 128, 128, generator=g) * 0.5
    if z_norm is None:
        z_norm = torch.randn(1, 16, 16, 16, generator=g) * 1.5

    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
    conv_out_ref = vae.encoder.conv_out
    pqc_i = vae.post_quant_conv
    sd_qc_w = vae.quant_conv.weight
    sd_qc_b = vae.quant_conv.bias

    # ---- encoder fold ----
    with torch.no_grad():
        vae.encoder.conv_out = torch.nn.Identity()
        try:
            hid = vae.encoder(x)                    # [1, 384, H, W] pre-conv_out
        finally:
            vae.encoder.conv_out = conv_out_ref
        ref_h = F.conv2d(conv_out_ref(hid), sd_qc_w, sd_qc_b)[:, :16]
        ref_z = (ref_h - mean) / std
        sd = vae.state_dict()
        W_co = sd["encoder.conv_out.weight"].double()
        b_co = sd["encoder.conv_out.bias"].double()
        W_qc = sd["quant_conv.weight"].double()[:16, :, 0, 0]
        b_qc = sd["quant_conv.bias"].double()[:16]
        W_enc = torch.einsum("oi,icxy->ocxy", W_qc * (1.0 / std).double()[0, :, 0, 0][:, None], W_co)
        b_enc = ((W_qc @ b_co + b_qc) - mean.double()[0, :, 0, 0]) * (1.0 / std).double()[0, :, 0, 0]
        folded = F.conv2d(hid, W_enc.float(), b_enc.float(), padding=1, stride=1)
        enc_fold = {
            "max_abs": (folded - ref_z).abs().max().item(),
            "rel_l2": ((folded - ref_z).norm() / ref_z.norm()).item(),
        }

        # ---- decoder fold ----
        ref_y = vae.decoder(pqc_i(z_norm * std + mean))
        W_pqc = sd["post_quant_conv.weight"].double()[:, :, 0, 0]
        b_pqc = sd["post_quant_conv.bias"].double()
        W_p = (W_pqc * std.double()[0, :, 0, 0][None, :]).float()
        b_p = (W_pqc @ mean.double()[0, :, 0, 0] + b_pqc).float()
        y = vae.decoder(F.conv2d(z_norm, W_p[:, :, None, None], b_p))
        dec_fold = {
            "max_abs": (y - ref_y).abs().max().item(),
            "rel_l2": ((y - ref_y).norm() / ref_y.norm()).item(),
        }
    del conv_out_ref, pqc_i
    return {"encoder_fold": enc_fold, "decoder_fold": dec_fold}


# ---------------------------------------------------------------------------
# DINOv2 export
# ---------------------------------------------------------------------------
def fold_dino(enc, n_blocks=18, dtype_heavy=torch.float16, h256=None):
    """Return (tensors, report). dtype_heavy=None -> F16, else callable quantizer."""
    out = {}
    sd = {k: v for k, v in enc.state_dict().items()}

    with torch.no_grad():
        pos = enc.interpolate_pos_encoding(torch.zeros(1, 1025, 1024), 448, 448)
        pos = pos.clone()
        pos[:, 0:1, :] += enc.cls_token
    # [1025, 1024]: index 0 = interpolated class pos + cls_token (the cls token embedding
    # is absorbed here because a one-step VOSR run never needs the cls output);
    # indices 1..1024 = interpolated patch pos, added to the patch tokens.
    out["dino.pos_embed_448"] = pos[0].to(torch.float32).contiguous()

    out["dino.patch_embed.weight"] = sd["patch_embed.proj.weight"].reshape(1024, 588).float().contiguous()
    out["dino.patch_embed.bias"] = sd["patch_embed.proj.bias"].float().contiguous()

    def put_heavy(name, w_f32):
        if h256 is None:
            out[name] = w_f32.to(dtype_heavy).contiguous()
        else:
            q, s = quantize_convrot_i8(w_f32, h256)
            out[name] = q
            out[name.replace(".weight", ".weight_scale")] = s

    report = {"blocks_kept": [0, n_blocks - 1], "blocks_dropped": [n_blocks, 23], "norm_dropped": True}
    for b in range(n_blocks):
        p = f"blocks.{b}."
        q = f"dino.blocks.{b}."
        out[q + "norm1.weight"] = sd[p + "norm1.weight"].float().contiguous()
        out[q + "norm2.weight"] = sd[p + "norm2.weight"].float().contiguous()

        # norm1.bias -> qkv.bias
        W_qkv = sd[p + "attn.qkv.weight"].float()
        b1 = sd[p + "norm1.bias"].double()
        out[q + "attn.qkv.bias"] = (sd[p + "attn.qkv.bias"].double() + W_qkv.double() @ b1).float().contiguous()
        put_heavy(q + "attn.qkv.weight", W_qkv)

        # ls1.gamma -> proj
        ls1 = sd[p + "ls1.gamma"].double()
        out[q + "attn.proj.bias"] = (ls1 * sd[p + "attn.proj.bias"].double()).float().contiguous()
        put_heavy(q + "attn.proj.weight", (ls1[:, None] * sd[p + "attn.proj.weight"].double()).float())

        # norm2.bias -> fc1.bias
        W_fc1 = sd[p + "mlp.fc1.weight"].float()
        b2 = sd[p + "norm2.bias"].double()
        out[q + "mlp.fc1.bias"] = (sd[p + "mlp.fc1.bias"].double() + W_fc1.double() @ b2).float().contiguous()
        put_heavy(q + "mlp.fc1.weight", W_fc1)

        # ls2.gamma -> fc2
        ls2 = sd[p + "ls2.gamma"].double()
        out[q + "mlp.fc2.bias"] = (ls2 * sd[p + "mlp.fc2.bias"].double()).float().contiguous()
        put_heavy(q + "mlp.fc2.weight", (ls2[:, None] * sd[p + "mlp.fc2.weight"].double()).float())

    out["_meta"] = report  # popped by caller
    return out


TEST_IMAGE = os.path.join(HOME, "works/artifacts/imagineer/moss-baseline-20261020/runs/opus-10x-delivery/r18/in/flyer.png")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_test_image_448():
    """The real 512x512 evaluation image, prepared exactly like `preprocess_raw_image`."""
    from PIL import Image
    img = Image.open(TEST_IMAGE).convert("RGB")
    img = img.resize((512, 512), Image.BICUBIC)
    import numpy as np
    a = torch.from_numpy(np.asarray(img, dtype=np.float32).copy()).permute(2, 0, 1)[None] / 255.0
    a = F.interpolate(a, 448, mode="bicubic").clip(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (a - mean) / std


def verify_dino_fold(enc, x, n_blocks=18, seed=0):
    """Compare a folded-weight forward (blocks 0..17) against the reference module."""
    g = torch.Generator().manual_seed(seed)
    if x is None:
        x = torch.randn(1, 3, 448, 448, generator=g) * 0.5

    with torch.no_grad():
        # reference: prepare tokens, run blocks 0..17
        ref = enc.prepare_tokens_with_masks(x)
        for i in range(n_blocks):
            ref = enc.blocks[i](ref)
        ref_tokens = ref[:, 1:]

        # folded forward
        sd = {k: v for k, v in enc.state_dict().items()}
        pos = enc.interpolate_pos_encoding(torch.zeros(1, 1025, 1024), 448, 448).clone()
        pos[:, 0:1, :] += enc.cls_token
        w = sd["patch_embed.proj.weight"].reshape(1024, 588)
        patches = F.unfold(x, 14, stride=14).to(w.dtype)      # [1, 588, 1024] in (c, ky, kx) order
        h = (w @ patches + sd["patch_embed.proj.bias"][:, None]).transpose(1, 2)  # [1, 1024, 1024]
        # pos already carries cls_token at index 0, so the cls row is pos[0] alone
        h = torch.cat([pos[:, 0:1, :], h + pos[:, 1:, :]], dim=1)
        for b in range(n_blocks):
            p = f"blocks.{b}."
            W_qkv = sd[p + "attn.qkv.weight"].float()
            b_qkv = (sd[p + "attn.qkv.bias"].double() + W_qkv.double() @ sd[p + "norm1.bias"].double()).float()
            n1 = F.layer_norm(h, (1024,), sd[p + "norm1.weight"], None, 1e-6)
            qkv = F.linear(n1, W_qkv, b_qkv).reshape(1, 1025, 3, 16, 64).permute(2, 0, 3, 1, 4)
            qq, kk, vv = qkv.unbind(0)
            att = F.scaled_dot_product_attention(qq, kk, vv)
            att = att.transpose(1, 2).reshape(1, 1025, 1024)
            ls1 = sd[p + "ls1.gamma"].double()
            W_proj = (ls1[:, None] * sd[p + "attn.proj.weight"].double()).float()
            b_proj = (ls1 * sd[p + "attn.proj.bias"].double()).float()
            h = h + F.linear(att, W_proj, b_proj)

            W_fc1 = sd[p + "mlp.fc1.weight"].float()
            b_fc1 = (sd[p + "mlp.fc1.bias"].double() + W_fc1.double() @ sd[p + "norm2.bias"].double()).float()
            n2 = F.layer_norm(h, (1024,), sd[p + "norm2.weight"], None, 1e-6)
            m = F.gelu(F.linear(n2, W_fc1, b_fc1))
            ls2 = sd[p + "ls2.gamma"].double()
            W_fc2 = (ls2[:, None] * sd[p + "mlp.fc2.weight"].double()).float()
            b_fc2 = (ls2 * sd[p + "mlp.fc2.bias"].double()).float()
            h = h + F.linear(m, W_fc2, b_fc2)
        folded = h[:, 1:]

    return {
        "max_abs": (folded - ref_tokens).abs().max().item(),
        "rel_l2": ((folded - ref_tokens).norm() / ref_tokens.norm()).item(),
    }, folded.detach()


# ---------------------------------------------------------------------------
# LightningDiT export
# ---------------------------------------------------------------------------
DIT_BLOCK_HEAVY = (
    ("attn.qkv", "attn.qkv"),
    ("attn.proj", "attn.proj"),
    ("cross_attn.q_linear", "cross_attn.q_linear"),
    ("cross_attn.kv_linear", "cross_attn.kv_linear"),
    ("cross_attn.proj", "cross_attn.proj"),
    ("mlp.w12", "mlp.w12"),
    ("mlp.w3", "mlp.w3"),
)
DIT_GLOBAL_HEAVY = (("mlp_ca.fc1", "mlp_ca.fc1"), ("mlp_ca.fc2", "mlp_ca.fc2"))


def fold_dit(model, dtype_heavy=torch.float16, h256=None):
    out = {}
    sd = {k: v for k, v in model.state_dict().items()}

    def put_heavy(name, w_f32):
        if h256 is None:
            out[name] = w_f32.to(dtype_heavy).contiguous()
        else:
            q, s = quantize_convrot_i8(w_f32, h256)
            out[name] = q
            out[name.replace(".weight", ".weight_scale")] = s

    # ---- global tensors ----
    out["dit.x_embedder.weight"] = sd["x_embedder.proj.weight"].reshape(1536, 128).float().contiguous()
    out["dit.x_embedder.bias"] = sd["x_embedder.proj.bias"].float().contiguous()
    out["dit.t_embedder.mlp.0.weight"] = sd["t_embedder.mlp.0.weight"].float().contiguous()
    out["dit.t_embedder.mlp.0.bias"] = sd["t_embedder.mlp.0.bias"].float().contiguous()
    out["dit.t_embedder.mlp.2.weight"] = sd["t_embedder.mlp.2.weight"].float().contiguous()
    out["dit.t_embedder.mlp.2.bias"] = sd["t_embedder.mlp.2.bias"].float().contiguous()
    out["dit.t_block.1.weight"] = sd["t_block.1.weight"].float().contiguous()
    out["dit.t_block.1.bias"] = sd["t_block.1.bias"].float().contiguous()
    out["dit.feat_rope.cos"] = sd["feat_rope.freqs_cos"].float().contiguous()
    out["dit.feat_rope.sin"] = sd["feat_rope.freqs_sin"].float().contiguous()

    # layer_norm.bias -> mlp_ca.fc1.bias
    W_ca1 = sd["mlp_ca.fc1.weight"].float()
    out["dit.layer_norm.weight"] = sd["layer_norm.weight"].float().contiguous()
    out["dit.mlp_ca.fc1.bias"] = (sd["mlp_ca.fc1.bias"].double()
                                  + W_ca1.double() @ sd["layer_norm.bias"].double()).float().contiguous()
    put_heavy("dit.mlp_ca.fc1.weight", W_ca1)
    out["dit.mlp_ca.fc2.bias"] = sd["mlp_ca.fc2.bias"].float().contiguous()
    put_heavy("dit.mlp_ca.fc2.weight", sd["mlp_ca.fc2.weight"].float())

    # ---- t = 1.0 AdaLN modulation (one-step model: t is always 1) ----
    with torch.no_grad():
        c_t1 = model.t_embedder(torch.tensor([1.0]))            # [1, 1536]
        c0_t1 = model.t_block(c_t1)                             # [1, 9216]
        shift_fin, scale_fin = model.final_layer.adaLN_modulation(c_t1).chunk(2, dim=1)
        out["dit.final_layer.t1_f0"] = (
            sd["final_layer.norm_final.weight"] * (1.0 + scale_fin[0])).float().contiguous()
        out["dit.final_layer.t1_f1"] = shift_fin[0].float().contiguous()

    out["dit.final_layer.norm_final.weight"] = sd["final_layer.norm_final.weight"].float().contiguous()
    out["dit.final_layer.adaLN_modulation.1.weight"] = sd["final_layer.adaLN_modulation.1.weight"].float().contiguous()
    out["dit.final_layer.adaLN_modulation.1.bias"] = sd["final_layer.adaLN_modulation.1.bias"].float().contiguous()
    out["dit.final_layer.linear.weight"] = sd["final_layer.linear.weight"].float().contiguous()
    out["dit.final_layer.linear.bias"] = sd["final_layer.linear.bias"].float().contiguous()

    # ---- blocks ----
    for b in range(36):
        p = f"blocks.{b}."
        q = f"dit.blocks.{b}."
        out[q + "scale_shift_table"] = sd[p + "scale_shift_table"].float().contiguous()
        out[q + "norm1.weight"] = sd[p + "norm1.weight"].float().contiguous()
        out[q + "norm2.weight"] = sd[p + "norm2.weight"].float().contiguous()
        out[q + "attn.q_norm.weight"] = sd[p + "attn.q_norm.weight"].float().contiguous()
        out[q + "attn.k_norm.weight"] = sd[p + "attn.k_norm.weight"].float().contiguous()
        out[q + "cross_attn.q_norm.weight"] = sd[p + "cross_attn.q_norm.weight"].float().contiguous()
        out[q + "cross_attn.k_norm.weight"] = sd[p + "cross_attn.k_norm.weight"].float().contiguous()

        sst = sd[p + "scale_shift_table"].unsqueeze(0).double()   # [1,6,1536]
        vals = (sst + c0_t1.reshape(1, 6, 1536).double()).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = vals
        n1w = sd[p + "norm1.weight"].double()
        n2w = sd[p + "norm2.weight"].double()
        out[q + "t1_f0_msa"] = (n1w * (1.0 + scale_msa.reshape(1536))).float().contiguous()
        out[q + "t1_f1_msa"] = shift_msa.reshape(1536).float().contiguous()
        out[q + "t1_gate_msa"] = gate_msa.reshape(1536).float().contiguous()
        out[q + "t1_f0_mlp"] = (n2w * (1.0 + scale_mlp.reshape(1536))).float().contiguous()
        out[q + "t1_f1_mlp"] = shift_mlp.reshape(1536).float().contiguous()
        out[q + "t1_gate_mlp"] = gate_mlp.reshape(1536).float().contiguous()

        # biases stored raw
        for src, dst in (("attn.qkv", "attn.qkv"), ("attn.proj", "attn.proj"),
                         ("cross_attn.q_linear", "cross_attn.q_linear"),
                         ("cross_attn.proj", "cross_attn.proj"),
                         ("mlp.w12", "mlp.w12"), ("mlp.w3", "mlp.w3")):
            out[q + dst + ".bias"] = sd[p + src + ".bias"].float().contiguous()

        # fused k/v
        out[q + "cross_attn.kv_linear.weight"] = torch.cat(
            [sd[p + "cross_attn.k_linear.weight"], sd[p + "cross_attn.v_linear.weight"]], dim=0).float().contiguous()
        out[q + "cross_attn.kv_linear.bias"] = torch.cat(
            [sd[p + "cross_attn.k_linear.bias"], sd[p + "cross_attn.v_linear.bias"]], dim=0).float().contiguous()

        put_heavy(q + "attn.qkv.weight", sd[p + "attn.qkv.weight"].float())
        put_heavy(q + "attn.proj.weight", sd[p + "attn.proj.weight"].float())
        put_heavy(q + "cross_attn.q_linear.weight", sd[p + "cross_attn.q_linear.weight"].float())
        put_heavy(q + "cross_attn.kv_linear.weight", out[q + "cross_attn.kv_linear.weight"])
        put_heavy(q + "cross_attn.proj.weight", sd[p + "cross_attn.proj.weight"].float())
        put_heavy(q + "mlp.w12.weight", sd[p + "mlp.w12.weight"].float())
        put_heavy(q + "mlp.w3.weight", sd[p + "mlp.w3.weight"].float())

    return out


def verify_dit_fold(model, z_ca, lq_latent, z_noise, seed=0):
    """Reference DiT forward vs an equivalent forward driven only by folded tensors,
    using the t = 1 precomputed AdaLN vectors and the fused kv_linear."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        ref = model.forward_flexible(torch.cat([lq_latent, z_noise], 1),
                                     torch.tensor([1.0]), torch.tensor([0.0]), [z_ca])

        sd = {k: v for k, v in model.state_dict().items()}
        # z path: layer_norm (affine, eps 1e-5) with its bias folded into mlp_ca.fc1.bias
        zl = F.layer_norm(z_ca, (1024,), sd["layer_norm.weight"], None, 1e-5)
        W_ca1 = sd["mlp_ca.fc1.weight"].float()
        b_ca1 = (sd["mlp_ca.fc1.bias"].double() + W_ca1.double() @ sd["layer_norm.bias"].double()).float()
        x = F.gelu(F.linear(zl, W_ca1, b_ca1), approximate="tanh")  # timm Mlp: GELU(tanh)
        x = F.linear(x, sd["mlp_ca.fc2.weight"], sd["mlp_ca.fc2.bias"])   # [1,1024,1536]

        # patch embed
        c_t1 = model.t_embedder(torch.tensor([1.0]))
        c0_t1 = model.t_block(c_t1)
        inp = torch.cat([lq_latent, z_noise], 1)
        h = model.x_embedder(inp)                                        # [1,1024,1536]
        cos = sd["feat_rope.freqs_cos"]
        sin = sd["feat_rope.freqs_sin"]

        def rope(t):
            import einops
            def rotate_half(v):
                v = einops.rearrange(v, "... (d r) -> ... d r", r=2)
                v1, v2 = v.unbind(dim=-1)
                v = torch.stack((-v2, v1), dim=-1)
                return einops.rearrange(v, "... d r -> ... (d r)")
            return t * cos + rotate_half(t) * sin

        for b in range(36):
            p = f"blocks.{b}."
            sst = sd[p + "scale_shift_table"].unsqueeze(0).double()
            sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = (
                sst + c0_t1.reshape(1, 6, 1536).double()).chunk(6, dim=1)

            n1 = F.rms_norm(h, (1536,), sd[p + "norm1.weight"], 1e-6)
            n1 = n1 * (1.0 + sc_msa.float()) + sh_msa.float()
            qkv = F.linear(n1, sd[p + "attn.qkv.weight"], sd[p + "attn.qkv.bias"])
            qkv = qkv.reshape(1, 1024, 3, 24, 64).permute(2, 0, 3, 1, 4)
            qq, kk, vv = qkv.unbind(0)
            qq = F.rms_norm(qq, (64,), sd[p + "attn.q_norm.weight"], 1e-6)
            kk = F.rms_norm(kk, (64,), sd[p + "attn.k_norm.weight"], 1e-6)
            att = F.scaled_dot_product_attention(rope(qq), rope(kk), vv)
            att = att.transpose(1, 2).reshape(1, 1024, 1536)
            h = h + g_msa.float() * F.linear(att, sd[p + "attn.proj.weight"], sd[p + "attn.proj.bias"])

            # cross attention (fused kv)
            Wq = sd[p + "cross_attn.q_linear.weight"]
            bq = sd[p + "cross_attn.q_linear.bias"]
            Wkv = torch.cat([sd[p + "cross_attn.k_linear.weight"], sd[p + "cross_attn.v_linear.weight"]], 0)
            bkv = torch.cat([sd[p + "cross_attn.k_linear.bias"], sd[p + "cross_attn.v_linear.bias"]], 0)
            qq = F.linear(h, Wq, bq).reshape(1, 1024, 24, 64).permute(0, 2, 1, 3)
            kv = F.linear(x, Wkv, bkv).reshape(1, 1024, 2, 24, 64).permute(2, 0, 3, 1, 4)
            kk, vv = kv.unbind(0)
            qq = F.rms_norm(qq, (64,), sd[p + "cross_attn.q_norm.weight"], 1e-6)
            kk = F.rms_norm(kk, (64,), sd[p + "cross_attn.k_norm.weight"], 1e-6)
            ca = F.scaled_dot_product_attention(qq, kk, vv).transpose(1, 2).reshape(1, 1024, 1536)
            h = h + F.linear(ca, sd[p + "cross_attn.proj.weight"], sd[p + "cross_attn.proj.bias"])

            n2 = F.rms_norm(h, (1536,), sd[p + "norm2.weight"], 1e-6)
            n2 = n2 * (1.0 + sc_mlp.float()) + sh_mlp.float()
            x12 = F.linear(n2, sd[p + "mlp.w12.weight"], sd[p + "mlp.w12.bias"])
            x1, x2 = x12.chunk(2, dim=-1)
            mlp = F.linear(F.silu(x1) * x2, sd[p + "mlp.w3.weight"], sd[p + "mlp.w3.bias"])
            h = h + g_mlp.float() * mlp

        shift_fin, scale_fin = model.final_layer.adaLN_modulation(c_t1).chunk(2, dim=1)
        hf = F.rms_norm(h, (1536,), sd["final_layer.norm_final.weight"], 1e-6)
        hf = hf * (1.0 + scale_fin.unsqueeze(1)) + shift_fin.unsqueeze(1)
        hf = F.linear(hf, sd["final_layer.linear.weight"], sd["final_layer.linear.bias"])
        b_, n_, _ = hf.shape
        hf = hf.reshape(b_, 32, 32, 2, 2, 16).permute(0, 5, 1, 3, 2, 4).reshape(b_, 16, 64, 64)

    return {
        "max_abs": (hf - ref).abs().max().item(),
        "rel_l2": ((hf - ref).norm() / ref.norm()).item(),
        "ref_absmax": ref.abs().max().item(),
    }


def read_aligned_header(path):
    """Parse a padded safetensors header. Returns (header_dict, data_start, file_bytes)."""
    with open(path, "rb") as f:
        blob = f.read()
    hl = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + hl])
    return hdr, 8 + hl, len(blob)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.path.join(HOME, "Models"))
    ap.add_argument("--report", default=os.path.join(HOME, "works/repos/vosr-native/build/test_ref/export_report.json"))
    ap.add_argument("--dtype", default="fp16", choices=["fp16"], help="non-int8 weight dtype (fp16)")
    ap.add_argument("--skip-dit", action="store_true")
    ap.add_argument("--skip-dino", action="store_true")
    ap.add_argument("--skip-vae", action="store_true")
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count())
    prepare_imports()

    t_all = time.time()
    h256 = hadamard_256()
    assert torch.allclose(h256 @ h256, torch.eye(256), atol=1e-6)
    assert torch.equal(h256, h256.T)
    report = {"h256": {"orthonormal": True, "symmetric": True, "dim": 256}}

    w8_dir = os.path.join(a.out_root, "vosr2-w8a8")
    f16_dir = os.path.join(a.out_root, "vosr2-fp16")
    os.makedirs(w8_dir, exist_ok=True)
    os.makedirs(f16_dir, exist_ok=True)
    w8_path = os.path.join(w8_dir, "vosr2_w8a8_convrot.safetensors")
    f16_path = os.path.join(f16_dir, "vosr2_fp16.safetensors")

    # ---------------- VAE ----------------
    vae_tensors = None
    if not a.skip_vae:
        t0 = time.time()
        print("[vae] loading", flush=True)
        vae = build_vae()
        dtypes = {}
        vae_tensors, rep = fold_vae(vae, torch.float16)
        rep["verify"] = verify_vae_fold(vae)
        for name, t in vae_tensors.items():
            dtypes[str(t.dtype)] = dtypes.get(str(t.dtype), 0) + 1
        rep["dtypes"] = dtypes
        rep["seconds"] = round(time.time() - t0, 1)
        report["vae"] = rep
        print(f"[vae] folded {len(vae_tensors)} tensors, verify {json.dumps(rep['verify'])}", flush=True)
        del vae
        gc.collect()

    # ---------------- DINOv2 ----------------
    dino_f16 = dino_w8 = None
    real_layer17 = None
    if not a.skip_dino:
        t0 = time.time()
        print("[dino] loading", flush=True)
        enc = build_dino()
        dino_input = load_test_image_448()
        dino_verify, real_layer17 = verify_dino_fold(enc, dino_input)
        dino_f16 = fold_dino(enc, h256=None, dtype_heavy=torch.float16)
        dino_w8 = fold_dino(enc, h256=h256)
        dino_meta = dino_f16.pop("_meta")
        dino_w8.pop("_meta")
        report["dino"] = {"meta": dino_meta, "verify_fold": dino_verify,
                          "real_layer17_absmax": real_layer17.abs().max().item(),
                          "n_tensors_f16": len(dino_f16), "n_tensors_w8a8": len(dino_w8),
                          "seconds": round(time.time() - t0, 1)}
        print(f"[dino] verify {json.dumps(dino_verify)}", flush=True)
        del enc
        gc.collect()

    # ---------------- LightningDiT ----------------
    dit_f16 = dit_w8 = None
    if not a.skip_dit:
        t0 = time.time()
        args = json.load(open(DIT_ARGS))
        print("[dit] loading model + weights", flush=True)
        model = build_dit(args)
        from safetensors.torch import load_file
        res = model.load_state_dict(load_file(DIT_CKPT), strict=False)
        print(f"[dit] missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)
        report["dit"] = {"missing_keys": res.missing_keys, "unexpected_keys": res.unexpected_keys}

        g = torch.Generator().manual_seed(11)
        dit_verify = verify_dit_fold(
            model,
            z_ca=real_layer17 if real_layer17 is not None else torch.randn(1, 1024, 1024, generator=g),
            lq_latent=torch.randn(1, 16, 64, 64, generator=g),
            z_noise=torch.randn(1, 16, 64, 64, generator=g),
        )
        print(f"[dit] verify {json.dumps(dit_verify)}", flush=True)

        t1 = time.time()
        dit_w8 = fold_dit(model, h256=h256)
        t2 = time.time()
        dit_f16 = fold_dit(model, h256=None, dtype_heavy=torch.float16)
        t3 = time.time()
        report["dit"].update({
            "verify_fold": dit_verify,
            "n_tensors_w8a8": len(dit_w8), "n_tensors_f16": len(dit_f16),
            "seconds_quantize": round(t2 - t1, 1), "seconds_f16": round(t3 - t2, 1),
            "seconds": round(time.time() - t0, 1),
        })
        del model
        gc.collect()

    # ---------------- write files ----------------
    def merge(*parts):
        out = {}
        for p in parts:
            if p:
                for k, v in p.items():
                    if k in out:
                        raise KeyError(f"duplicate tensor {k}")
                    out[k] = v
        return out

    outputs = {}
    for tag, path, dino, dit in (
        ("w8a8", w8_path, dino_w8, dit_w8),
        ("fp16", f16_path, dino_f16, dit_f16),
    ):
        tensors = merge(vae_tensors, dino, dit)
        meta = {"format": "vosr2", "variant": tag,
                "convrot": "h256" if tag == "w8a8" else "none",
                "conv_3x3_layout": "tap_major_9_oc_ic",
                "page_align_bytes": str(PAGE_BYTES), "tensor_align_bytes": str(ALIGN_BYTES)}
        info = save_aligned_safetensors(tensors, path, metadata=meta)
        info["sha256"] = sha256_file(path)
        info["path"] = path
        # format check: the whole data section must start on a page boundary
        info["data_section_start"] = 8 + info["header_bytes"]
        assert info["data_section_start"] % PAGE_BYTES == 0
        outputs[tag] = info
        print(f"[write] {path} {info['file_bytes']/1e9:.2f} GB "
              f"({info['n_tensors']} tensors, data@{info['data_section_start']})", flush=True)
        report[tag] = {"file": info, "bytes_per_dtype": {
            "F16": sum(v.numel() * 2 for v in tensors.values() if v.dtype == torch.float16),
            "I8": sum(v.numel() for v in tensors.values() if v.dtype == torch.int8),
            "F32": sum(v.numel() * 4 for v in tensors.values() if v.dtype == torch.float32),
        }}
        del tensors
        if tag == "w8a8":
            del dit_w8, dino_w8
        else:
            del dit_f16, dino_f16
        gc.collect()

    # ---------------- round-trip read-back (own header parser: layout is padded) ----
    rt = {}
    for tag, path in (("w8a8", w8_path), ("fp16", f16_path)):
        hdr, data_start, file_bytes = read_aligned_header(path)
        worst_align = max(hdr[k]["data_offsets"][0] % ALIGN_BYTES
                          for k in hdr if k != "__metadata__")
        ends = sorted(v["data_offsets"] for k, v in hdr.items() if k != "__metadata__")
        gaps = [(a[1], b[0]) for a, b in zip(ends, ends[1:]) if b[0] > a[1]]
        rt[tag] = {
            "n_tensors": len(hdr) - ("__metadata__" in hdr),
            "data_section_start": data_start,
            "data_section_start_page_aligned": data_start % PAGE_BYTES == 0,
            "max_offset_misalign": worst_align,
            "pad_gaps": len(gaps),
            "pad_bytes": sum(b - a for a, b in gaps),
            "metadata": hdr.get("__metadata__"),
            "file_bytes": file_bytes,
        }
    report["readback"] = rt

    # ---------------- human/loader readable tensor index ----------------
    idx_path = os.path.join(os.path.dirname(a.report), "tensor_index.txt")
    with open(idx_path, "w") as f:
        f.write("# VOSR 2.0 exported tensors\n")
        f.write("# columns: variant  dtype  shape  data_offsets  name\n")
        for tag, path in (("w8a8", w8_path), ("fp16", f16_path)):
            hdr, data_start, fbytes = read_aligned_header(path)
            f.write(f"\n## {tag}: {path} ({fbytes} bytes, data@{data_start})\n")
            for name in sorted(k for k in hdr if k != "__metadata__"):
                e = hdr[name]
                f.write("%-5s %-4s %-18s [%d,%d] %s\n" % (
                    tag, e["dtype"], "x".join(map(str, e["shape"])),
                    e["data_offsets"][0], e["data_offsets"][1], name))
    report["tensor_index"] = idx_path
    print(f"[write] {idx_path}", flush=True)
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    report["total_seconds"] = round(time.time() - t_all, 1)
    with open(a.report, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"outputs": outputs, "report": a.report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
