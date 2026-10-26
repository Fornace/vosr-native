#!/usr/bin/env python3
"""Benchmark and visual parity verification for the native VOSR 2.0 Metal binary.

Three independent check blocks, selectable with ``--only``:

  parity  exact 512x512 tap-by-tap comparison of ``build/vosr-native --dump-dir``
          against the PyTorch FP32 reference taps in ``build/test_ref/*.bin``
          (contract: ``build/test_ref/README.md``), for the W8A8 and F16
          checkpoints.
  2k      1024x1024 -> 2048x2048 (``-u 2``) speed / memory / visual comparison
          against the PyTorch MPS ``out/vosr2-bf16`` run of the same r18 batch.
  4k      5056x3392 -> 5056x3392 (``-u 1``) product-photo run, written to
          ``~/works/artifacts/product-photo/filetto-attempt-10-vosr2-native/``
          including the 1:1 label crop, compared against the PyTorch MPS 4K
          outputs of attempt 10.

The complete machine-readable result goes to
``build/test_ref/benchmark_report.json`` (default) and a markdown summary is
printed to stdout. Exit code is 0 only when every executed check passes.

Run with the project reference venv:

  /Users/ffrappo/works/artifacts/imagineer/moss-baseline-20261020/tools/vosr-venv/bin/python \
      scripts/bench_and_verify.py

Comparability, encoded in the report as well:

* The 512 parity run is fed a PNG rebuilt from the reference ``lq_rgb.bin`` tap.
  That tap is already on the 8-bit grid (the reference pipeline resized the
  source PNG in 8-bit), so the round trip is exact and the comparison is not
  limited by input quantisation; the round-trip error is still measured and
  reported as ``input.roundtrip_rel_l2``.
* The 2K/4K comparisons use the binary's own noise (splitmix64, seed 42); the
  PyTorch runs used torch's Philox stream, so those blocks measure visual
  similarity, speed and memory. Numerical parity is what the 512 block measures.
* Tolerances are not invented here: each tap is compared against the published
  PyTorch error of the same precision variant (``quant_eval.json``) times 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

try:  # fast separable filters; the numpy fallback below is equivalent
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ===========================================================================
# Layout
# ===========================================================================
HOME = os.path.expanduser("~")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BINARY = os.path.join(REPO, "build/vosr-native")
METALLIB = os.path.join(REPO, "build/vosr.metallib")
REF_DIR = os.path.join(REPO, "build/test_ref")
REPORT = os.path.join(REF_DIR, "benchmark_report.json")
WORK_DIR = os.path.join(REPO, "build/bench")

W8A8_WEIGHTS = os.path.join(HOME, "Models/vosr2-current/vosr2_w8a8_convrot.safetensors")
FP16_WEIGHTS = os.path.join(HOME, "Models/vosr2-fp16/vosr2_fp16.safetensors")

R18 = os.path.join(HOME, "works/artifacts/imagineer/moss-baseline-20261020/runs/opus-10x-delivery/r18")
ATT10 = os.path.join(HOME, "works/repos/product-photo/artifacts/attempts/attempt-10-nano-banana-smalltext")
ATT10_VOSR_PY = os.path.join(
    HOME, "works/artifacts/product-photo/filetto-attempt-10-nano-banana-smalltext/vosr2")
PHOTO_OUT = os.path.join(HOME, "works/artifacts/product-photo/filetto-attempt-10-vosr2-native")

# 1:1 label crop box of the attempt-10 PyTorch output (x, y, w, h). Recovered by
# exact template match: top-label-upright.png[y:y+h, x:x+w] is bit-identical to
# crop-label-nb10-vosr2.png. Verified again at run time.
LABEL_CROP = (800, 1200, 1850, 1550)

# Reference taps of the 512 parity dump: name -> (shape, kind). ``kind`` decides
# which metrics are meaningful: "rgb" is a [-1,1] colour image, everything else
# is a latent / token / normalised tensor where only rel-L2, Pearson and an
# energy SNR are defined.
PARITY_TAPS = [
    ("lq_rgb", (1, 3, 512, 512), "rgb"),
    ("vae_enc_latent", (1, 16, 64, 64), "tensor"),
    ("dino_input_448", (1, 3, 448, 448), "tensor"),
    ("dino_layer17", (1, 1024, 1024), "tensor"),
    ("dino_z_ca", (1, 1024, 1536), "tensor"),
    ("noise_z", (1, 16, 64, 64), "tensor"),
    ("dit_u_out", (1, 16, 64, 64), "tensor"),
    ("sr_latent", (1, 16, 64, 64), "tensor"),
    ("vae_dec_rgb", (1, 3, 512, 512), "rgb"),
]

# Externally measured PyTorch MPS baselines. This script does not re-measure
# them; they are quoted so the report can state a speedup with its basis.
PYTORCH_2K = {
    "precision": "bf16, MPS",
    "warm_s": 12.8,
    "cold_s": 20.6,
    "peak_mps_driver_gib": 18.1,
    "source": "r18 out/vosr2-bf16, opus-10x-delivery batch, 2026-10-20",
}
PYTORCH_4K = {
    "per_image_s": {"top-label-upright": 46.5, "top-clean-upright": 56.6},
    "precision": "bf16 + wavelet colour fix, 8x12 latent tiles, MPS",
    "source": "product-photo attempt-10 vosr2 run (SKILL.md attempt log)",
}

TOL_FACTOR = 3.0       # per-tap tolerance: TOL_FACTOR x published variant error
TOL_EXACT = 1e-6       # taps whose published error is 0 (pure preprocessing)


# ===========================================================================
# Metrics
# ===========================================================================
def rel_l2(a, b):
    d = (a - b).ravel()
    nb = float(np.linalg.norm(b.ravel()))
    return float(np.linalg.norm(d)) / nb if nb else float("nan")


def pearson(a, b):
    x = a.ravel().astype(np.float64)
    y = b.ravel().astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0.0 or ny == 0.0:
        return float("nan")
    return float(x @ y / (nx * ny))


def gaussian_1d(size=11, sigma=1.5):
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def blur2d(x, size=11, sigma=1.5):
    """Separable Gaussian blur, reflect borders.

    Identical to a 2-D convolution with the outer product of the two 1-D kernels
    under ``np.pad(mode='reflect')``, but O(size) memory instead of O(size^2)
    windows. The reflect padding is applied once up front because cv2's own
    border handling differs from numpy's at the corners (verified by
    --self-test); with the pad in place every filtered sample is interior.
    """
    k = gaussian_1d(size, sigma)
    x = np.asarray(x, dtype=np.float64)
    h, w = x.shape
    r = size // 2
    if cv2 is not None:
        xp = np.pad(x, r, mode="reflect")
        y = cv2.filter2D(xp, -1, k.reshape(-1, 1).copy(), borderType=cv2.BORDER_REPLICATE)
        y = cv2.filter2D(y, -1, k.reshape(1, -1).copy(), borderType=cv2.BORDER_REPLICATE)
        return y[r:r + h, r:r + w]
    xp = np.pad(x, ((r, r), (0, 0)), mode="reflect")
    y = np.tensordot(np.lib.stride_tricks.sliding_window_view(xp, size, axis=0), k,
                     axes=([-1], [0]))
    yp = np.pad(y, ((0, 0), (r, r)), mode="reflect")
    return np.tensordot(np.lib.stride_tricks.sliding_window_view(yp, size, axis=1), k,
                        axes=([-1], [0]))


def ssim_channel(x, y, size=11, sigma=1.5):
    """Wang et al. 2004 SSIM for one channel of a float image in [0,1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mx = blur2d(x, size, sigma)
    my = blur2d(y, size, sigma)
    sxx = blur2d(x * x, size, sigma) - mx * mx
    syy = blur2d(y * y, size, sigma) - my * my
    sxy = blur2d(x * y, size, sigma) - mx * my
    num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
    den = (mx ** 2 + my ** 2 + c1) * (sxx + syy + c2)
    return float(np.mean(num / den))


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def srgb_to_lab(img01_chw):
    """[3,H,W] sRGB in [0,1] -> [H,W,3] CIELAB (D65, 2 deg)."""
    c = np.moveaxis(img01_chw, 0, -1).astype(np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M_RGB2XYZ.T / _WHITE_D65
    eps = (6.0 / 29.0) ** 3
    f = np.where(xyz > eps, np.cbrt(xyz), xyz / (3 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1, lab2):
    """CIEDE2000 (Sharma, Wu & Dalal 2005), kL=kC=kH=1, elementwise."""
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
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                   + Rt * (dCp / Sc) * (dHp / Sh))


def _bands(h, chunk):
    for y0 in range(0, h, chunk):
        yield y0, min(h, y0 + chunk)


def error_stats(a, b, row_chunk=512):
    """Chunked mse / max|d| / sum(ref^2) / sum(err^2) for [H,W,3] float images."""
    mse_sum = 0.0
    max_abs = 0.0
    ref_energy = 0.0
    for y0, y1 in _bands(a.shape[0], row_chunk):
        x = a[y0:y1].astype(np.float64)
        y = b[y0:y1].astype(np.float64)
        d = x - y
        mse_sum += float(np.sum(d * d))
        ref_energy += float(np.sum(y * y))
        m = float(np.max(np.abs(d)))
        if m > max_abs:
            max_abs = m
    n = float(a.size)
    return mse_sum / n, max_abs, ref_energy, mse_sum


def delta_e_pixels(a, b, row_chunk=256):
    """Mean/max CIEDE2000 and CIE76 over float images [H,W,3] in [0,1]."""
    h = a.shape[0]
    n = float(h * a.shape[1])
    s00 = s76 = 0.0
    m00 = m76 = 0.0
    for y0, y1 in _bands(h, row_chunk):
        la = srgb_to_lab(np.moveaxis(a[y0:y1].astype(np.float64), -1, 0))
        lb = srgb_to_lab(np.moveaxis(b[y0:y1].astype(np.float64), -1, 0))
        d00 = ciede2000(la, lb)
        d76 = np.sqrt(np.sum((la - lb) ** 2, axis=-1))
        s00 += float(np.sum(d00))
        s76 += float(np.sum(d76))
        m00 = max(m00, float(np.max(d00)))
        m76 = max(m76, float(np.max(d76)))
    return (s00 / n, m00), (s76 / n, m76)


def image_metrics(a, b):
    """Full metric set for two float images [H,W,3] in [0,1]."""
    mse, max_abs, ref_e, err_e = error_stats(a, b)
    psnr = 99.0 if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    snr = float("inf") if err_e == 0.0 else 10.0 * math.log10(ref_e / err_e)
    ssim = float(np.mean([ssim_channel(a[..., c], b[..., c]) for c in range(a.shape[2])]))
    (de00_mean, de00_max), (de76_mean, de76_max) = delta_e_pixels(a, b)
    return {
        "psnr_db": psnr,
        "ssim": ssim,
        "delta_e2000_mean": de00_mean,
        "delta_e2000_max": de00_max,
        "delta_e76_mean": de76_mean,
        "delta_e76_max": de76_max,
        "mse": mse,
        "max_abs": max_abs,
        "energy_snr_db": snr,
    }


def load_rgb01(path):
    """RGB file -> (float32 [H,W,3] in [0,1], uint8 [H,W,3])."""
    with Image.open(path) as im:
        u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return u8.astype(np.float32) / np.float32(255.0), u8


def low_band(img01, size=13, sigma=2.0):
    out = np.empty_like(img01, dtype=np.float32)
    for c in range(img01.shape[2]):
        out[..., c] = blur2d(img01[..., c], size, sigma)
    return out


def detail_energy(img01):
    """Mean squared luma gradient (central differences), [0,1]^2 units."""
    L = (0.2126 * img01[..., 0] + 0.7152 * img01[..., 1] + 0.0722 * img01[..., 2]
         ).astype(np.float64)
    gy, gx = np.gradient(L)
    return float(np.mean(gy * gy + gx * gx))


def detail_report(img01, lanczos01):
    e = detail_energy(img01)
    el = detail_energy(lanczos01)
    ratio = e / el if el > 0 else float("nan")
    return {
        "detail_energy": e,
        "lanczos_detail_energy": el,
        "detail_vs_lanczos": ratio,
        "detail_gain_db": 10.0 * math.log10(ratio) if ratio > 0 else float("nan"),
    }


def lanczos_reference(input_path, size_wh):
    with Image.open(input_path) as im:
        src = im.convert("RGB")
        if src.size != tuple(size_wh):
            src = src.resize(tuple(size_wh), Image.Resampling.LANCZOS)
        arr = np.asarray(src, dtype=np.uint8)
    return arr.astype(np.float32) / np.float32(255.0)


# ===========================================================================
# Taps
# ===========================================================================
def load_bin(path, shape):
    raw = np.fromfile(path, dtype=np.float32)
    n = int(np.prod(shape))
    if raw.size != n:
        raise ValueError(f"{os.path.basename(path)}: {raw.size} floats, expected {n} for "
                         f"shape {list(shape)}")
    return raw.reshape(shape)


def tap_to_rgb01(tap):
    """[-1,1] colour tap ([C,H,W] or [1,C,H,W]) -> [H,W,3] float64 in [0,1]."""
    x = np.asarray(tap[0] if tap.ndim == 4 else tap, dtype=np.float64)
    x = np.moveaxis(x, 0, -1) * 0.5 + 0.5
    return np.clip(x, 0.0, 1.0)


def compare_taps(native_dir, ref_dir):
    out = {}
    for name, shape, kind in PARITY_TAPS:
        entry = {"shape": list(shape)}
        nat_path = os.path.join(native_dir, name + ".bin")
        ref_path = os.path.join(ref_dir, name + ".bin")
        entry["ref_bytes"] = os.path.getsize(ref_path) if os.path.exists(ref_path) else None
        entry["native_bytes"] = os.path.getsize(nat_path) if os.path.exists(nat_path) else None
        if not os.path.exists(ref_path):
            entry.update(status="failed", reason=f"missing reference {ref_path}")
            out[name] = entry
            continue
        if not os.path.exists(nat_path):
            entry.update(status="missing", reason=f"the binary did not dump {name}.bin")
            out[name] = entry
            continue
        try:
            ref = load_bin(ref_path, shape)
            nat = load_bin(nat_path, shape)
        except ValueError as exc:
            entry.update(status="failed", reason=str(exc))
            out[name] = entry
            continue
        refd = ref.astype(np.float64)
        natd = nat.astype(np.float64)
        err = float(np.sum((natd - refd) ** 2))
        ref_e = float(np.sum(refd ** 2))
        entry.update(
            status="ok",
            rel_l2=rel_l2(natd, refd),
            max_abs=float(np.max(np.abs(natd - refd))),
            pearson_r=pearson(nat, ref),
            ref_rms=float(np.sqrt(np.mean(refd ** 2))),
            native_rms=float(np.sqrt(np.mean(natd ** 2))),
            energy_snr_db=float("inf") if err == 0.0 else 10.0 * math.log10(ref_e / err),
            nan_native=int(np.isnan(nat).sum()),
            nan_ref=int(np.isnan(ref).sum()),
        )
        if kind == "rgb":
            entry["image"] = image_metrics(tap_to_rgb01(nat), tap_to_rgb01(ref))
        out[name] = entry
    return out


def tap_tolerance(name, published_rel_l2):
    base = published_rel_l2.get(name)
    if base is None:
        return None, "no published value for this tap"
    if base == 0.0:
        return TOL_EXACT, f"published 0 (pure preprocessing tap) -> {TOL_EXACT:g}"
    return base * TOL_FACTOR, f"{TOL_FACTOR:g} x published {base:.3e}"


# ===========================================================================
# Process control
# ===========================================================================
TIME_BIN = "/usr/bin/time"

_RE_TIMINGS = re.compile(
    r"timings \(ms\): load ([\d.]+) resize ([\d.]+) vae_encode ([\d.]+) dinov2 ([\d.]+) "
    r"dit ([\d.]+) vae_decode ([\d.]+) wavelet ([\d.]+) save ([\d.]+) "
    r"\| stage_total ([\d.]+) wall ([\d.]+)")
_RE_INPUT = re.compile(r"vosr: input (\d+)x(\d+) -> (\d+)x(\d+) \(upscale (\d+)\)")
_RE_GRID = re.compile(r"vosr: dit grid (\d+)x(\d+) \(tile (\d+), overlap (\d+)\) = (\d+) tiles, "
                      r"batch (\d+)")
_RE_DEVICE = re.compile(r"vosr: device (.+)")
_RE_WEIGHTS = re.compile(r"vosr: weights ([\d.]+) MiB")
_RE_RSS = re.compile(r"^\s*(\d+)  maximum resident set size", re.M)
_RE_FOOT = re.compile(r"^\s*(\d+)  peak memory footprint", re.M)
_RE_REAL = re.compile(r"^\s*([\d.]+) real\b", re.M)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_info(path, digest=True):
    if not os.path.exists(path):
        return {"path": path, "exists": False}
    st = os.stat(path)
    info = {"path": path, "exists": True, "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}
    if digest and os.path.isfile(path):
        info["sha256"] = sha256_file(path)
    return info


def build_signature(info):
    """Digest when available, size+mtime otherwise (--skip-digests)."""
    if not info.get("exists"):
        return None
    return info.get("sha256") or f"{info.get('bytes')}@{info.get('mtime')}"


def host_info():
    info = {"machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__, "pillow": Image.__version__,
            "cv2": getattr(cv2, "__version__", None)}
    for key, cmd in (("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                     ("hw_model", ["sysctl", "-n", "hw.model"]),
                     ("ncpu", ["sysctl", "-n", "hw.ncpu"]),
                     ("memsize_bytes", ["sysctl", "-n", "hw.memsize"]),
                     ("macos", ["sw_vers", "-productVersion"])):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            info[key] = out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            info[key] = None
    mem = info.get("memsize_bytes")
    info["memsize_bytes"] = int(mem) if mem and mem.isdigit() else None
    return info


def repo_info():
    def git(*args):
        try:
            out = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True,
                                 timeout=20)
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain") or ""
    paths = sorted(line[3:] for line in status.splitlines() if len(line) > 3)
    return {"path": REPO, "git_head": git("rev-parse", "HEAD"),
            "git_subject": git("log", "-1", "--format=%s"),
            "dirty": bool(paths), "dirty_paths": paths}


def _parse_time_l(stderr, rec):
    m = _RE_TIMINGS.search(stderr)
    if m:
        keys = ["load", "resize", "vae_encode", "dinov2", "dit", "vae_decode", "wavelet", "save"]
        rec["timings_ms"] = dict(zip(keys, (float(g) for g in m.groups()[:8])))
        rec["stage_total_ms"] = float(m.group(9))
        rec["pass_wall_s"] = float(m.group(10)) / 1000.0
    m = _RE_INPUT.search(stderr)
    if m:
        rec["input_wh"] = [int(m.group(1)), int(m.group(2))]
        rec["working_wh"] = [int(m.group(3)), int(m.group(4))]
        rec["upscale"] = int(m.group(5))
    m = _RE_GRID.search(stderr)
    if m:
        rec["dit_grid"] = [int(m.group(1)), int(m.group(2))]
        rec["dit_tile_px"] = int(m.group(3))
        rec["dit_overlap_px"] = int(m.group(4))
        rec["tiles"] = int(m.group(5))
        rec["batch_tiles"] = int(m.group(6))
    m = _RE_DEVICE.search(stderr)
    if m:
        rec["device"] = m.group(1).strip()
    m = _RE_WEIGHTS.search(stderr)
    if m:
        rec["weights_mib"] = float(m.group(1))
    m = _RE_RSS.search(stderr)
    if m:
        rec["rss_max_bytes"] = int(m.group(1))
    m = _RE_FOOT.search(stderr)
    if m:
        rec["peak_footprint_bytes"] = int(m.group(1))
    m = _RE_REAL.search(stderr)
    if m:
        rec["time_l_wall_s"] = float(m.group(1))


def run_binary(*, binary, metallib, weights, input_path, output_path, upscale,
               noise_file=None, dump_dir=None, align="wavelet", warmup=False,
               timeout=3600.0, extra_args=()):
    """One vosr-native invocation, measured with /usr/bin/time -l."""
    if dump_dir:
        shutil.rmtree(dump_dir, ignore_errors=True)   # no stale tap can survive
        os.makedirs(dump_dir, exist_ok=True)
    if os.path.exists(output_path):
        os.remove(output_path)                        # existence proves this run wrote it
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cmd = [binary, "-c", weights, "-i", input_path, "-o", output_path,
           "--metallib", metallib, "-u", str(int(upscale)), "--align", align]
    if noise_file:
        cmd += ["--noise-file", noise_file]
    if dump_dir:
        cmd += ["--dump-dir", dump_dir]
    if warmup:
        cmd += ["--warmup"]
    cmd += [str(a) for a in extra_args]

    timed = ([TIME_BIN, "-l"] + cmd) if os.path.exists(TIME_BIN) else cmd
    rec = {"cmd": shlex.join(cmd), "warmup": bool(warmup), "align": align}
    if dump_dir:
        rec["dump_env"] = {"VOSR_DUMP_DIR": dump_dir}
    env = dict(os.environ)
    if dump_dir:
        # src/dinov2.cpp gates its taps on this env var rather than on --dump-dir
        env["VOSR_DUMP_DIR"] = dump_dir
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(timed, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        rec.update(ok=False, exit_code=None, reason=f"timed out after {timeout:g} s",
                   stderr_tail="")
        return rec
    rec["process_wall_s"] = time.perf_counter() - t0
    stderr = proc.stderr or ""
    _parse_time_l(stderr + "\n" + (proc.stdout or ""), rec)

    rec["exit_code"] = proc.returncode
    rec["ok"] = proc.returncode == 0
    if rec["ok"]:
        if os.path.exists(output_path):
            rec["output_bytes"] = os.path.getsize(output_path)
            rec["output_sha256"] = sha256_file(output_path)
        else:
            rec["ok"] = False
            rec["reason"] = "binary exited 0 but wrote no output"
    if not rec["ok"]:
        rec["stderr_tail"] = "\n".join(stderr.strip().splitlines()[-30:])
    return rec


def fail_line(rec):
    tail = (rec.get("stderr_tail") or "").strip().splitlines()
    return tail[-1] if tail else rec.get("reason", "no diagnostic")


# ===========================================================================
# Parity block
# ===========================================================================
def validate_ref_taps(ref_dir):
    """The reference taps must match the shapes and sizes this script compares against.

    A truncated or regenerated dump with a different layout would otherwise show up as
    a bogus per-tap failure, so it is rejected up front.
    """
    qe_path = os.path.join(ref_dir, "quant_eval.json")
    declared = {}
    if os.path.exists(qe_path):
        with open(qe_path) as f:
            declared = json.load(f).get("dumps") or {}
    problems = []
    for name, shape, _ in PARITY_TAPS:
        path = os.path.join(ref_dir, name + ".bin")
        if not os.path.exists(path):
            problems.append(f"{name}: missing {path}")
            continue
        want = int(np.prod(shape)) * 4
        got = os.path.getsize(path)
        if got != want:
            problems.append(f"{name}: {got} bytes on disk, shape {list(shape)} needs {want}")
        dshape = tuple((declared.get(name) or {}).get("shape") or ())
        if dshape and int(np.prod(dshape)) != int(np.prod(shape)):
            problems.append(f"{name}: quant_eval.json declares shape {list(dshape)}")
    return problems


def published_variants(ref_dir):
    qe_path = os.path.join(ref_dir, "quant_eval.json")
    if not os.path.exists(qe_path):
        raise SystemExit(f"missing {qe_path}: needed for the parity tolerances")
    with open(qe_path) as f:
        return json.load(f).get("variants") or {}


def build_parity_input(ref_dir, out_path):
    lq = load_bin(os.path.join(ref_dir, "lq_rgb.bin"), (3, 512, 512))
    u8 = np.clip(np.rint((lq.astype(np.float64) * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(np.moveaxis(u8, 0, -1), "RGB").save(out_path)
    # rebuild in float32, the dtype of the reference tap, so the reported floor is
    # the input quantisation itself and not a float64/float32 storage difference
    back = u8.astype(np.float32) / np.float32(255.0) * np.float32(2.0) - np.float32(1.0)
    return {"path": out_path, "sha256": sha256_file(out_path),
            "roundtrip_rel_l2": rel_l2(back, lq),
            "roundtrip_max_abs": float(np.max(np.abs(back.astype(np.float64)
                                                     - lq.astype(np.float64))))}


def run_parity(args, published, failures):
    ref_dir = args.ref_dir
    problems = validate_ref_taps(ref_dir)
    if problems:
        raise SystemExit("reference taps are not usable:\n  " + "\n  ".join(problems))
    work = os.path.join(args.work_dir, "parity")
    os.makedirs(work, exist_ok=True)
    block = {"reference_dir": ref_dir, "checkpoints": {}}

    parity_png = os.path.join(work, "parity_input_512.png")
    block["input"] = build_parity_input(ref_dir, parity_png)
    if block["input"]["roundtrip_rel_l2"] > 0.0:
        print(f"note: the parity input round trip is not exact (rel-L2 "
              f"{block['input']['roundtrip_rel_l2']:.3e}); the tap errors include that floor",
              file=sys.stderr)

    noise = os.path.join(ref_dir, "noise_z.bin")
    checkpoints = [("w8a8", args.weights, "w8a8")]
    if args.fp16_weights and os.path.exists(args.fp16_weights):
        checkpoints.append(("fp16", args.fp16_weights, "fp16"))

    for label, weights, variant in checkpoints:
        entry = {"weights": file_info(weights, digest=not args.skip_digests), "variant": variant}
        published_rel = (published.get(variant) or {}).get("rel_l2", {})
        entry["published_rel_l2"] = published_rel
        taps = {}
        for align in ("wavelet", "nofix"):
            dump_dir = os.path.join(work, f"dump-{label}-{align}")
            out_png = os.path.join(work, f"{label}-{align}.png")
            run = run_binary(binary=args.binary, metallib=args.metallib, weights=weights,
                             input_path=parity_png, output_path=out_png, upscale=1,
                             noise_file=noise, dump_dir=dump_dir, align=align,
                             timeout=args.timeout)
            entry[f"run_{align}"] = run
            if not run["ok"]:
                failures.append(f"parity/{label}/{align}: binary failed (exit "
                                f"{run['exit_code']}): {fail_line(run)}")
                continue
            if align == "wavelet":
                taps = compare_taps(dump_dir, ref_dir)
                entry["taps"] = taps
                entry["png"] = out_png
            else:
                entry["png_nofix"] = out_png
        dump_dirs = {a: os.path.join(work, f"dump-{label}-{a}") for a in ("wavelet", "nofix")}

        tap_fail = []
        worst = (0.0, None)
        for name, _, _ in PARITY_TAPS:
            tap = taps.get(name)
            if tap is None:
                tap_fail.append(f"{name}: not compared")
                continue
            if tap.get("status") != "ok":
                tap_fail.append(f"{name}: {tap.get('reason', tap.get('status'))}")
                continue
            if tap.get("nan_native"):
                tap_fail.append(f"{name}: {tap['nan_native']} NaN values in the native tap")
                continue
            tol, basis = tap_tolerance(name, published_rel)
            tap["tolerance_rel_l2"] = tol
            tap["tolerance_basis"] = basis
            tap["pass"] = None if tol is None else tap["rel_l2"] <= tol
            if tap["pass"] is False:
                tap_fail.append(f"{name}: rel_l2 {tap['rel_l2']:.3e} > tolerance {tol:.3e}")
            if tap["rel_l2"] > worst[0]:
                worst = (tap["rel_l2"], name)
        entry["worst"] = {"rel_l2": worst[0], "tap": worst[1]}

        # the no-fix PNG must be exactly round(clip((vae_dec + 1) / 2) * 255)
        if entry.get("png_nofix") and taps.get("vae_dec_rgb", {}).get("status") == "ok":
            nat_tap = load_bin(os.path.join(work, f"dump-{label}-nofix", "vae_dec_rgb.bin"),
                               (1, 3, 512, 512))[0]
            expect = np.clip(np.rint((nat_tap.astype(np.float64) * 0.5 + 0.5) * 255.0), 0, 255)
            expect = np.moveaxis(expect, 0, -1)
            _, nat_u8 = load_rgb01(entry["png_nofix"])
            equal = bool(nat_u8.shape == expect.shape and np.array_equal(nat_u8, expect))
            ref_tap = load_bin(os.path.join(ref_dir, "vae_dec_rgb.bin"), (1, 3, 512, 512))[0]
            ref_u8 = np.moveaxis(np.clip(np.rint((ref_tap.astype(np.float64) * 0.5 + 0.5) * 255.0),
                                         0, 255), 0, -1)
            entry["png_nofix_check"] = {
                "pixels_equal_to_own_vae_dec_tap": equal,
                "mean_abs_diff_vs_ref_tap_u8": float(np.mean(np.abs(nat_u8.astype(np.float64)
                                                                    - ref_u8))),
            }
            if not equal:
                tap_fail.append("png_nofix pixels differ from round(clip((vae_dec + 1) / 2)) * 255")

        if entry.get("png") and entry.get("png_nofix"):
            wav, _ = load_rgb01(entry["png"])
            nofix, _ = load_rgb01(entry["png_nofix"])
            lq01 = tap_to_rgb01(load_bin(os.path.join(ref_dir, "lq_rgb.bin"), (3, 512, 512)))
            ref_rgb = tap_to_rgb01(load_bin(os.path.join(ref_dir, "vae_dec_rgb.bin"),
                                            (1, 3, 512, 512)))
            entry["wavelet_vs_nofix"] = image_metrics(wav, nofix)
            entry["wavelet_vs_lq"] = image_metrics(wav, lq01)
            entry["nofix_vs_lq"] = image_metrics(nofix, lq01)
            entry["png_wavelet_vs_ref_tap"] = image_metrics(wav, ref_rgb)

        entry["failed_checks"] = tap_fail
        entry["pass"] = not tap_fail
        if tap_fail:
            failures.append(f"parity/{label}: " + "; ".join(tap_fail))
        # keep the per-layer dumps only as evidence of a failure (or when asked)
        if entry["pass"] and not args.keep_dumps:
            for d in dump_dirs.values():
                shutil.rmtree(d, ignore_errors=True)
            entry["dumps_removed"] = True
        else:
            entry["dumps"] = {a: d for a, d in dump_dirs.items() if os.path.isdir(d)}
        block["checkpoints"][label] = entry
    return block


# ===========================================================================
# Benchmark blocks
# ===========================================================================
def bench_cases(work_dir, photo_out):
    return [
        {
            "block": "2k", "name": "dress", "upscale": 2,
            "input": os.path.join(R18, "in/dress.png"),
            "ref": os.path.join(R18, "out/vosr2-bf16/dress.png"),
            "ref_seconds": PYTORCH_2K["warm_s"],
            "out": os.path.join(work_dir, "2k/dress.png"),
        },
        {
            "block": "2k", "name": "flyer", "upscale": 2,
            "input": os.path.join(R18, "in/flyer.png"),
            "ref": os.path.join(R18, "out/vosr2-bf16/flyer.png"),
            "ref_seconds": PYTORCH_2K["warm_s"],
            "out": os.path.join(work_dir, "2k/flyer.png"),
        },
        {
            "block": "4k", "name": "top-label-upright", "upscale": 1,
            "input": os.path.join(ATT10, "top-label-upright.jpg"),
            "ref": os.path.join(ATT10_VOSR_PY, "top-label-upright.png"),
            "ref_seconds": PYTORCH_4K["per_image_s"]["top-label-upright"],
            "out": os.path.join(photo_out, "top-label-upright.png"),
            "crop": LABEL_CROP,
            "crop_out": os.path.join(photo_out, "crop-label-nb10-vosr2-native.png"),
            "crop_ref": os.path.join(ATT10, "crop-label-nb10-vosr2.png"),
        },
        {
            "block": "4k", "name": "top-clean-upright", "upscale": 1,
            "input": os.path.join(ATT10, "top-clean-upright.jpg"),
            "ref": os.path.join(ATT10_VOSR_PY, "top-clean-upright.png"),
            "ref_seconds": PYTORCH_4K["per_image_s"]["top-clean-upright"],
            "out": os.path.join(photo_out, "top-clean-upright.png"),
        },
    ]


def crop_box(img, box):
    x, y, w, h = box
    return img[y:y + h, x:x + w]


def private_mode(path):
    """Artifacts written outside the repo are private (0600); repo build output is not."""
    if not os.path.abspath(path).startswith(os.path.abspath(REPO) + os.sep):
        os.chmod(path, 0o600)


def compare_case_outputs(case, native_path, failures):
    res = {"native": native_path}
    native01, native_u8 = load_rgb01(native_path)
    res["shape"] = [int(native_u8.shape[1]), int(native_u8.shape[0])]
    with Image.open(case["ref"]) as im:
        res["ref_size"] = list(im.size)
    with Image.open(case["input"]) as im:
        res["input_size"] = list(im.size)
    if res["shape"] != res["ref_size"]:
        failures.append(f"{case['block']}/{case['name']}: native output {res['shape']} != the "
                        f"PyTorch reference {res['ref_size']}")
        return res

    ref01, ref_u8 = load_rgb01(case["ref"])
    res["vs_pytorch"] = image_metrics(native01, ref01)
    res["vs_pytorch_low_band"] = image_metrics(low_band(native01), low_band(ref01))

    lanc = lanczos_reference(case["input"], res["shape"])
    res["detail"] = detail_report(native01, lanc)
    res["ref_detail"] = detail_report(ref01, lanc)

    if case.get("crop"):
        x, y, w, h = case["crop"]
        crop_nat = crop_box(native_u8, case["crop"])
        if crop_nat.shape[0] != h or crop_nat.shape[1] != w:
            failures.append(f"{case['block']}/{case['name']}: crop box {list(case['crop'])} exceeds "
                            f"the output")
            return res
        Image.fromarray(crop_nat, "RGB").save(case["crop_out"])
        private_mode(case["crop_out"])
        res["crop"] = {"box": [x, y, w, h], "path": case["crop_out"],
                       "shape": [int(crop_nat.shape[1]), int(crop_nat.shape[0])],
                       "bytes": os.path.getsize(case["crop_out"]),
                       "sha256": sha256_file(case["crop_out"])}
        crop_nat01 = crop_nat.astype(np.float32) / np.float32(255.0)
        if case.get("crop_ref") and os.path.exists(case["crop_ref"]):
            stored_u8 = np.asarray(Image.open(case["crop_ref"]).convert("RGB"), dtype=np.uint8)
            ref_crop_u8 = crop_box(ref_u8, case["crop"])
            same = bool(stored_u8.shape == ref_crop_u8.shape
                        and np.array_equal(stored_u8, ref_crop_u8))
            res["crop"]["box_reproduces_pytorch_crop"] = same
            if not same:
                failures.append(f"{case['block']}/{case['name']}: crop box "
                                f"{list(case['crop'])} does not reproduce {case['crop_ref']}")
            res["crop"]["vs_pytorch"] = image_metrics(
                crop_nat01, stored_u8.astype(np.float32) / np.float32(255.0))
    return res


def summarize_runs(runs):
    out = {"runs": len(runs), "ok": all(r["ok"] for r in runs)}
    warm = [r for r in runs if r["warmup"] and r["ok"] and r.get("pass_wall_s")]
    cold = [r for r in runs if not r["warmup"] and r["ok"] and r.get("pass_wall_s")]
    if warm:
        vals = sorted(r["pass_wall_s"] for r in warm)
        out["warm_pass_s"] = {"min": vals[0], "median": vals[len(vals) // 2], "values": vals}
    if cold:
        vals = sorted(r["pass_wall_s"] for r in cold)
        out["cold_pass_s"] = {"min": vals[0], "median": vals[len(vals) // 2], "values": vals}
        tot = sorted(r["process_wall_s"] for r in cold)
        out["cold_process_s"] = {"min": tot[0], "median": tot[len(tot) // 2], "values": tot}
    rss = [r["rss_max_bytes"] for r in runs if r.get("rss_max_bytes")]
    foot = [r["peak_footprint_bytes"] for r in runs if r.get("peak_footprint_bytes")]
    if rss:
        out["rss_max_bytes"] = max(rss)
    if foot:
        out["peak_footprint_bytes"] = max(foot)
    digests = [r["output_sha256"] for r in runs if r.get("output_sha256")]
    if digests:
        out["output_deterministic"] = len(set(digests)) == 1
        out["output_sha256"] = digests[-1]
    stages = {}
    for r in runs:
        for k, v in (r.get("timings_ms") or {}).items():
            stages.setdefault(k, []).append(v)
    if stages:
        out["stage_ms_min"] = {k: min(v) for k, v in stages.items()}
        out["stage_ms_last"] = {k: v[-1] for k, v in stages.items()}
    return out


def run_bench_block(block_name, cases, args, failures):
    block = {"baseline": PYTORCH_2K if block_name == "2k" else PYTORCH_4K, "cases": {}}
    reps = args.reps_2k if block_name == "2k" else args.reps_4k
    for case in cases:
        if case["block"] != block_name:
            continue
        entry = {"input": file_info(case["input"], digest=not args.skip_digests),
                 "reference": file_info(case["ref"], digest=False),
                 "upscale": case["upscale"]}
        missing = [k for k in ("input", "ref") if not os.path.exists(case[k])]
        if missing:
            failures.append(f"{block_name}/{case['name']}: missing "
                            f"{', '.join(case[k] for k in missing)}")
            entry["skipped"] = missing
            block["cases"][case["name"]] = entry
            continue

        runs = [run_binary(binary=args.binary, metallib=args.metallib, weights=args.weights,
                           input_path=case["input"], output_path=case["out"],
                           upscale=case["upscale"], warmup=False, timeout=args.timeout)]
        for _ in range(max(1, reps)):
            runs.append(run_binary(binary=args.binary, metallib=args.metallib,
                                   weights=args.weights, input_path=case["input"],
                                   output_path=case["out"], upscale=case["upscale"],
                                   warmup=True, timeout=args.timeout))
        entry["run_details"] = runs
        entry["summary"] = summarize_runs(runs)
        if entry["summary"].get("output_deterministic") is False:
            failures.append(f"{block_name}/{case['name']}: the same seed and input produced "
                            f"different output bytes across runs")
        if not any(r["ok"] for r in runs):
            failures.append(f"{block_name}/{case['name']}: every run failed (exit "
                            f"{runs[-1]['exit_code']}): {fail_line(runs[-1])}")
            block["cases"][case["name"]] = entry
            continue
        if not all(r["ok"] for r in runs):
            bad = [i for i, r in enumerate(runs) if not r["ok"]]
            failures.append(f"{block_name}/{case['name']}: runs {bad} failed: "
                            f"{fail_line(runs[bad[0]])}")

        warm_s = entry["summary"].get("warm_pass_s", {}).get("min")
        cold_s = entry["summary"].get("cold_process_s", {}).get("min")
        entry["speed"] = {
            "pytorch_s": case["ref_seconds"],
            "warm_pass_s": warm_s,
            "cold_process_s": cold_s,
            "warm_speedup": (case["ref_seconds"] / warm_s) if warm_s else None,
            "cold_speedup": (case["ref_seconds"] / cold_s) if cold_s else None,
        }
        entry["comparison"] = compare_case_outputs(case, case["out"], failures)
        private_mode(case["out"])
        block["cases"][case["name"]] = entry
    return block


# ===========================================================================
# Markdown summary
# ===========================================================================
def fmt(x, spec="{:.3e}"):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    if isinstance(x, float) and math.isnan(x):
        return "n/a"
    return spec.format(x)


def gb(n):
    return "n/a" if n is None else f"{n / 1e9:.2f} GB"


def markdown_report(report):
    L = []
    host = report["host"]
    memgib = int(host.get("memsize_bytes") or 0) / 2 ** 30
    L.append("# vosr-native benchmark and parity report\n")
    L.append(f"Generated {report['generated_at']} on {host.get('chip')} "
             f"({host.get('ncpu')} cores, {memgib:.0f} GiB), macOS {host.get('macos')}.\n")
    prov = report["provenance"]
    L.append(f"- binary `{prov['binary']['path']}` sha256 `{prov['binary'].get('sha256')}`")
    L.append(f"- metallib sha256 `{prov['metallib'].get('sha256')}`")
    for label, info in prov["weights"].items():
        L.append(f"- weights `{label}` sha256 `{info.get('sha256')}`")
    L.append(f"- git `{prov['repo']['git_head']}` {prov['repo']['git_subject']} "
             f"(dirty tree: {prov['repo']['dirty']})")
    L.append("")
    L.append("Timings: every speed is the minimum of the warm passes recorded in "
             "`summary.warm_pass_s.values` (one cold run and the repetitions are kept per case), "
             "so it is a best-case figure. The machine was shared with other builds while "
             "measuring; the JSON keeps every individual run.")
    L.append("")

    parity = report.get("parity")
    if parity:
        L.append("## 512x512 tap parity vs the PyTorch FP32 reference\n")
        L.append(f"Input rebuilt from `{parity['input']['path']}` "
                 f"(round-trip rel-L2 {fmt(parity['input']['roundtrip_rel_l2'])}).\n")
        for label, entry in parity["checkpoints"].items():
            run = entry.get("run_wavelet") or {}
            L.append(f"**{label}**: `{entry['weights']['path']}`, pass wall "
                     f"{fmt(run.get('pass_wall_s'), '{:.2f}')} s, Peak RSS "
                     f"{gb(run.get('rss_max_bytes'))}.\n")
            L.append("| tap | rel-L2 | tolerance | Pearson r | energy SNR dB | PSNR dB | SSIM | "
                     "dE2000 mean | dE2000 max | pass |")
            L.append("|---|---|---|---|---|---|---|---|---|---|")
            for name, _, _ in PARITY_TAPS:
                tap = (entry.get("taps") or {}).get(name) or {}
                if tap.get("status") != "ok":
                    L.append(f"| {name} | {tap.get('status')} | | | | | | | | FAIL |")
                    continue
                img = tap.get("image") or {}
                snr = "exact" if tap["rel_l2"] == 0.0 else fmt(tap.get("energy_snr_db"), "{:.2f}")
                L.append("| {} | {} | {} | {:.9f} | {} | {} | {} | {} | {} | {} |".format(
                    name, fmt(tap["rel_l2"]), fmt(tap.get("tolerance_rel_l2")),
                    tap["pearson_r"], snr,
                    fmt(img.get("psnr_db"), "{:.2f}"), fmt(img.get("ssim"), "{:.6f}"),
                    fmt(img.get("delta_e2000_mean"), "{:.4f}"),
                    fmt(img.get("delta_e2000_max"), "{:.4f}"),
                    "yes" if tap.get("pass") else "FAIL"))
            if entry.get("wavelet_vs_nofix"):
                L.append("")
                L.append(f"_Wavelet colour fix vs no-fix pixels_: PSNR "
                         f"{fmt(entry['wavelet_vs_nofix']['psnr_db'], '{:.2f}')} dB, dE2000 mean "
                         f"{fmt(entry['wavelet_vs_nofix']['delta_e2000_mean'], '{:.3f}')}. "
                         f"Final image vs LQ input dE2000 mean: wavelet "
                         f"{fmt(entry['wavelet_vs_lq']['delta_e2000_mean'], '{:.3f}')}, no-fix "
                         f"{fmt(entry['nofix_vs_lq']['delta_e2000_mean'], '{:.3f}')}. "
                         f"Final PNG vs the reference vae_dec tap: PSNR "
                         f"{fmt(entry['png_wavelet_vs_ref_tap']['psnr_db'], '{:.2f}')} dB.")
            L.append("")

    for block_name, title in (("2k", "2K (1024x1024 -> 2048x2048, -u 2)"),
                              ("4k", "4K (5056x3392 -> 5056x3392, -u 1)")):
        blk = (report.get("bench") or {}).get(block_name)
        if not blk:
            continue
        L.append(f"## {title}\n")
        noisy = "" if block_name not in ("2k", "4k") else (
            "Speed is the native binary; the PyTorch column is the externally measured MPS run. "
            "The two use different noise streams, so the image metrics compare visual renderings "
            "of the same input, not bit parity.\n")
        if noisy:
            L.append(noisy)
        L.append("| image | cold total s | warm pass s | PyTorch warm s | warm speedup | Peak RSS "
                 "| PSNR dB | SSIM | dE2000 mean | dE2000 max | dE2000 mean (low band) | detail vs "
                 "Lanczos |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, case in blk["cases"].items():
            s = case.get("speed") or {}
            summ = case.get("summary") or {}
            cmp_ = (case.get("comparison") or {})
            low = cmp_.get("vs_pytorch_low_band") or {}
            det = cmp_.get("detail") or {}
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                name,
                fmt(s.get("cold_process_s"), "{:.2f}"),
                fmt(s.get("warm_pass_s"), "{:.2f}"),
                fmt(s.get("pytorch_s"), "{:.1f}"),
                fmt(s.get("warm_speedup"), "{:.2f}x"),
                gb(summ.get("rss_max_bytes")),
                fmt((cmp_.get("vs_pytorch") or {}).get("psnr_db"), "{:.2f}"),
                fmt((cmp_.get("vs_pytorch") or {}).get("ssim"), "{:.5f}"),
                fmt((cmp_.get("vs_pytorch") or {}).get("delta_e2000_mean"), "{:.3f}"),
                fmt((cmp_.get("vs_pytorch") or {}).get("delta_e2000_max"), "{:.2f}"),
                fmt(low.get("delta_e2000_mean"), "{:.3f}"),
                fmt(det.get("detail_vs_lanczos"), "{:.2f}x")))
        L.append("")
        for name, case in blk["cases"].items():
            summ = case.get("summary") or {}
            L.append(f"- `{name}` peak memory: RSS {gb(summ.get('rss_max_bytes'))}, process peak "
                     f"footprint {gb(summ.get('peak_footprint_bytes'))}; per-stage minimum "
                     f"(ms) " + ", ".join(f"{k} {v:.0f}"
                                           for k, v in (summ.get("stage_ms_min") or {}).items()))
        L.append("")
        for name, case in blk["cases"].items():
            crop = (case.get("comparison") or {}).get("crop")
            if crop:
                m = crop.get("vs_pytorch") or {}
                L.append(f"`{name}` 1:1 label crop {crop['box']} -> `{crop['path']}`; the same box "
                         f"reproduces the PyTorch crop bit-exactly: "
                         f"{crop.get('box_reproduces_pytorch_crop')}. Crop vs PyTorch crop: PSNR "
                         f"{fmt(m.get('psnr_db'), '{:.2f}')} dB, SSIM "
                         f"{fmt(m.get('ssim'), '{:.5f}')}, dE2000 mean "
                         f"{fmt(m.get('delta_e2000_mean'), '{:.3f}')}.")
        L.append("")

    verdict = report["verdict"]
    L.append("## Verdict\n")
    L.append(f"All executed checks passed: **{verdict['ok']}**")
    for f in verdict["failures"]:
        L.append(f"- FAIL {f}")
    L.append("")
    return "\n".join(L)


# ===========================================================================
# JSON safety
# ===========================================================================
def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


# ===========================================================================
# Metric self test
# ===========================================================================
SHARMA_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


def self_test():
    """Verify the metric code (not the benchmark plumbing)."""
    ok = True

    bad = 0
    for lab1, lab2, expect in SHARMA_PAIRS:
        got = float(ciede2000(np.array(lab1, dtype=np.float64),
                              np.array(lab2, dtype=np.float64)))
        if abs(got - expect) > 5e-4:
            bad += 1
            print(f"CIEDE2000 FAIL {lab1} -> {lab2}: got {got:.4f}, expected {expect:.4f}")
    print(f"CIEDE2000: {len(SHARMA_PAIRS) - bad}/{len(SHARMA_PAIRS)} Sharma 2005 pairs within 5e-4")
    ok = ok and bad == 0

    rng = np.random.default_rng(7)
    x = rng.random((64, 64))
    k = gaussian_1d(11, 1.5)
    k2 = np.outer(k, k)
    direct = np.zeros_like(x)
    xp = np.pad(x, 5, mode="reflect")
    for j in range(11):
        for i in range(11):
            direct += k2[j, i] * xp[j:j + 64, i:i + 64]
    err = float(np.max(np.abs(blur2d(x) - direct)))
    print(f"separable blur vs 2-D outer-product convolution: max |diff| {err:.3e}")
    ok = ok and err < 1e-12

    a = rng.random((96, 128, 3)).astype(np.float32)
    b = np.clip(a + 0.02 * rng.standard_normal(a.shape).astype(np.float32), 0, 1)
    from numpy.lib.stride_tricks import sliding_window_view
    vals = []
    for c in range(3):
        xp = np.pad(a[..., c].astype(np.float64), 5, mode="reflect")
        yp = np.pad(b[..., c].astype(np.float64), 5, mode="reflect")
        wx = sliding_window_view(xp, (11, 11))
        wy = sliding_window_view(yp, (11, 11))
        mx = np.einsum("ijkl,kl->ij", wx, k2)
        my = np.einsum("ijkl,kl->ij", wy, k2)
        sxx = np.einsum("ijkl,kl->ij", wx * wx, k2) - mx ** 2
        syy = np.einsum("ijkl,kl->ij", wy * wy, k2) - my ** 2
        sxy = np.einsum("ijkl,kl->ij", wx * wy, k2) - mx * my
        num = (2 * mx * my + 0.01 ** 2) * (2 * sxy + 0.03 ** 2)
        den = (mx ** 2 + my ** 2 + 0.01 ** 2) * (sxx + syy + 0.03 ** 2)
        vals.append(float(np.mean(num / den)))
    ssim_ref = float(np.mean(vals))
    ssim_got = float(np.mean([ssim_channel(a[..., c], b[..., c]) for c in range(3)]))
    print(f"SSIM separable {ssim_got:.12f} vs sliding-window {ssim_ref:.12f} "
          f"(|diff| {abs(ssim_got - ssim_ref):.3e})")
    ok = ok and abs(ssim_got - ssim_ref) < 1e-9

    m = image_metrics(a, b)
    print(f"image_metrics sanity: PSNR {m['psnr_db']:.3f} dB, SSIM {m['ssim']:.6f}, "
          f"dE2000 mean {m['delta_e2000_mean']:.4f}")
    ok = ok and all(v is not None and not math.isnan(v) for v in m.values())
    print("SELF TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ===========================================================================
# Main
# ===========================================================================
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=BINARY)
    ap.add_argument("--metallib", default=METALLIB)
    ap.add_argument("--weights", default=W8A8_WEIGHTS, help="W8A8 checkpoint for every run")
    ap.add_argument("--fp16-weights", default=FP16_WEIGHTS,
                    help="extra F16 checkpoint for the 512 parity block")
    ap.add_argument("--ref-dir", default=REF_DIR)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--work-dir", default=WORK_DIR)
    ap.add_argument("--photo-out-dir", default=PHOTO_OUT)
    ap.add_argument("--reps-2k", type=int, default=5, help="warm repetitions (2K)")
    ap.add_argument("--reps-4k", type=int, default=3, help="warm repetitions (4K)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per run timeout (s)")
    ap.add_argument("--only", action="append", choices=["parity", "2k", "4k"],
                    help="run only the named block (repeatable)")
    ap.add_argument("--no-fp16", action="store_true", help="skip the F16 parity checkpoint")
    ap.add_argument("--skip-digests", action="store_true", help="do not sha256 the weights")
    ap.add_argument("--keep-dumps", action="store_true",
                    help="keep the per-layer parity dumps even when they pass")
    ap.add_argument("--dry-run", action="store_true", help="print the planned runs and exit")
    ap.add_argument("--rerender", action="store_true",
                    help="reload --report and rebuild only its markdown (no measurements)")
    ap.add_argument("--self-test", action="store_true",
                    help="verify the metric code (CIEDE2000 pairs, SSIM equivalence) and exit")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return self_test()

    blocks = set(args.only) if args.only else {"parity", "2k", "4k"}
    fp16 = args.fp16_weights if (args.fp16_weights and not args.no_fp16) else None
    args.fp16_weights = fp16

    if args.rerender:
        with open(args.report) as f:
            report = json.load(f)
        report["markdown"] = markdown_report(report)
        tmp = args.report + ".tmp"
        with open(tmp, "w") as f:
            json.dump(report, f, indent=1)
        os.replace(tmp, args.report)
        print(report["markdown"])
        return 0 if report["verdict"]["ok"] else 1

    for path, what in ((args.binary, "binary"), (args.metallib, "metallib"),
                       (args.weights, "weights")):
        if not os.path.exists(path):
            print(f"error: {what} not found: {path}", file=sys.stderr)
            return 2

    cases = bench_cases(args.work_dir, args.photo_out_dir)
    if args.dry_run:
        print(f"binary   {args.binary}\nmetallib {args.metallib}\nweights  {args.weights}")
        print(f"refs     {args.ref_dir}\nreport   {args.report}\nwork     {args.work_dir}")
        for case in cases:
            if case["block"] not in blocks:
                continue
            reps = args.reps_2k if case["block"] == "2k" else args.reps_4k
            print(f"[{case['block']}] {case['name']}: -c {args.weights} -i {case['input']} "
                  f"-o {case['out']} -u {case['upscale']}  (+1 cold run, {reps} warm runs)")
        return 0

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
    if "4k" in blocks:
        os.makedirs(args.photo_out_dir, mode=0o700, exist_ok=True)
    failures = []

    report = {
        "schema": "vosr-native-bench/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": host_info(),
        "provenance": {
            "repo": repo_info(),
            "binary": file_info(args.binary),
            "metallib": file_info(args.metallib),
            "weights": {"w8a8": file_info(args.weights, digest=not args.skip_digests)},
        },
        "settings": {
            "taps": [{"name": n, "shape": list(s), "kind": k} for n, s, k in PARITY_TAPS],
            "blocks": sorted(blocks),
            "tolerance_rule": (f"per-tap rel_l2 <= {TOL_FACTOR:g} x the published PyTorch error of "
                               f"the same precision variant against the FP32 reference taps "
                               f"(build/test_ref/quant_eval.json); taps whose published error is "
                               f"0 use {TOL_EXACT:g}"),
            "algorithms": "wavelet (default), infer_steps 1, seed 42",
            "pytorch_2k": PYTORCH_2K,
            "pytorch_4k": PYTORCH_4K,
            "noise_note": ("2K/4K runs use the binary's splitmix64 noise stream, the PyTorch runs "
                           "used torch's Philox stream: those blocks measure visual similarity, "
                           "speed and memory; numerical parity is the 512 block"),
            "crop_note": (f"label crop box {list(LABEL_CROP)} (x,y,w,h) recovered by exact "
                          f"template match against crop-label-nb10-vosr2.png and re-verified "
                          f"at run time"),
        },
    }
    if fp16:
        report["provenance"]["weights"]["fp16"] = file_info(fp16,
                                                            digest=not args.skip_digests)

    if "parity" in blocks:
        report["parity"] = run_parity(args, published_variants(args.ref_dir), failures)

    bench = {}
    for name in ("2k", "4k"):
        if name in blocks:
            bench[name] = run_bench_block(name, cases, args, failures)
    report["bench"] = bench

    # a rebuild in the middle of the run would mix builds and invalidate the timings
    build_after = {"binary": file_info(args.binary, digest=not args.skip_digests),
                   "metallib": file_info(args.metallib, digest=not args.skip_digests)}
    for key in ("binary", "metallib"):
        before = build_signature(report["provenance"][key])
        after = build_signature(build_after[key])
        if before != after:
            failures.append(f"{key} changed during the run ({before} -> {after}): the timings "
                            f"mix two builds, re-run")
    report["provenance"]["build_changed_during_run"] = any(
        build_signature(report["provenance"][k]) != build_signature(build_after[k])
        for k in ("binary", "metallib"))

    report["verdict"] = {"ok": not failures, "failures": failures}
    report["markdown"] = markdown_report(report)

    tmp = args.report + ".tmp"
    with open(tmp, "w") as f:
        json.dump(jsonable(report), f, indent=1)
    os.replace(tmp, args.report)

    print(report["markdown"])
    print(f"report: {args.report}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
