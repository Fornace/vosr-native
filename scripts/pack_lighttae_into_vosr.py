#!/usr/bin/env python3
"""Repack the LightTAE (taew2_1_v2) encoder/decoder into a VOSR 2.0 checkpoint.

The VOSR checkpoint keeps its DiT and DINOv2 tensors untouched.  What changes is the VAE half:

  lighttae_dec   full Qwen-Image 2D VAE encoder + LightTAE decoder   (decode speed / fidelity A/B)
  lighttae_both  LightTAE encoder + LightTAE decoder                 (both halves replaced)

LightTAE tensors land in the layouts `src/vae.cpp` reads straight out of the mmap:

    3x3 conv -> F16 [9][OC][IC] tap-major (ky*3 + kx), bias F32 [OC]
    1x1 conv -> F16 [OC][IC]
    <model>.latents_mean / latents_std -> F32 [16]

Three folds are done here, in FP64, before the F16 cast (each is exact in the sense the reference
uses it):

  * encoder.2 (TPool 64, 2): the encoder always runs T = 4 copies of one frame, so the two time
    taps of that pool see identical frames and w[:, :64] + w[:, 64:] is one 64 -> 64 matrix.
    Left unfolded in the kernel this is the only difference from TAEHV.encode_video: 2.6e-6 in
    z units (scripts/reference, /Users/ffrappo/works/scratch/lightvae-eval/native).
  * encoder.17 (64 -> 16, the latent head): the Wan 2.1 latent normalisation
    z_vosr = (z_raw - wan_mean) / wan_std is affine, so it folds into the rows and bias here.
  * the decoder's Clamp / denormalisation is not foldable (tanh) and runs in the Metal input
    kernel from the latents_mean / latents_std tensors written below.

No digest of any file is computed here (see AGENTS.md: zero hashing).

Usage:
  python3 scripts/pack_lighttae_into_vosr.py \
      --base ~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors \
      --lighttae /Users/ffrappo/works/scratch/lightvae-eval/weights/lighttaew2_1_v2.safetensors \
      --out-dec /Users/ffrappo/works/scratch/lightvae-eval/vosr2_w8a8_lighttae_dec.safetensors \
      --out-both /Users/ffrappo/works/scratch/lightvae-eval/vosr2_w8a8_lighttae_both.safetensors
"""

import argparse
import json
import mmap
import os
import struct
import sys

import numpy as np

ALIGN_BYTES = 256
PAGE_BYTES = 16384

ST_DTYPE = {"F32": np.float32, "F16": np.float16, "I8": np.int8, "BF16": None, "U8": np.uint8,
            "I32": np.int32, "I64": np.int64}

# Wan 2.1 VAE latent statistics. LightTAE (taew2_1_v2) is trained on that latent space, and the
# VOSR 2.0 SR latent is normalised so that this pair maps it in and out (verified on the real
# 1024 px dump, 34.47 dB against the full Qwen VAE decode).
WAN_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
WAN_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
           3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]


# ---------------------------------------------------------------------------
# readers / writer
# ---------------------------------------------------------------------------
class MappedSafetensors:
    """mmap reader for the aligned writer below (the C++ side reads data_offsets the same way)."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.size = os.fstat(self.f.fileno()).st_size
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack("<Q", self.mm[:8])[0]
        header = json.loads(self.mm[8:8 + n].decode("utf-8"))
        self.meta = header.pop("__metadata__", {})
        self.base = 8 + n
        self.tensors = header

    def names(self):
        return sorted(self.tensors)

    def info(self, name):
        return self.tensors[name]

    def get(self, name):
        t = self.tensors[name]
        a, b = t["data_offsets"]
        dt = ST_DTYPE[t["dtype"]]
        if dt is None:
            raise TypeError(f"{name}: dtype {t['dtype']} is not handled here")
        arr = np.frombuffer(self.mm, dtype=dt, count=(b - a) // np.dtype(dt).itemsize,
                            offset=self.base + a)
        return arr.reshape(t["shape"])

    def close(self):
        self.mm.close()
        self.f.close()


def write_packed(path, entries, metadata):
    """Streaming, page-aligned writer matching scripts/export_vosr_weights.py.

    `entries` yields (name, dtype, shape, bytes) and is consumed once.  Tensors are written in the
    order given, each 256 B aligned; the data section starts on a 16 KiB page boundary so the
    region maps into one MTLBuffer with no copy.
    """
    header = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blocks = []
    offset = 0
    for name, dtype, shape, raw in entries:
        pad = (-offset) % ALIGN_BYTES
        if pad:
            blocks.append(b"\0" * pad)
            offset += pad
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blocks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-(8 + len(header_bytes))) % PAGE_BYTES)
    assert (8 + len(header_bytes)) % PAGE_BYTES == 0
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blocks:
            f.write(b)
    os.replace(tmp, path)
    return {"file_bytes": 8 + len(header_bytes) + offset, "n_tensors": len(header) - 1,
            "data_bytes": offset}


def align_order(names, sizes):
    """Same ordering rule as the exporter: the largest alignment slack first, then by name."""
    def key(n):
        w = sizes[n]
        return (-(w % ALIGN_BYTES), n)
    return sorted(names, key=key)


# ---------------------------------------------------------------------------
# LightTAE packing
# ---------------------------------------------------------------------------
def conv_taps(w):
    """[OC][IC][3][3] -> [9][OC][IC] tap major, the layout src/vae.cpp indexes."""
    oc, ic = w.shape[0], w.shape[1]
    return w.reshape(oc, ic, 9).transpose(2, 0, 1).copy()


def lt_tensor_map(sd, want_enc, want_dec):
    """LightTAE state dict -> {packed name: np array}, with the three documented folds."""
    out = {}
    folds = []

    def put(name, arr, dtype):
        out[name] = arr.astype(dtype, copy=False)

    keep = []
    if want_dec:
        keep += ["decoder"]
    if want_enc:
        keep += ["encoder"]
    for k in sorted(sd):
        if not any(k.startswith(p + ".") or k.startswith(p) for p in keep):
            continue
        if k.endswith(".weight") and sd[k].ndim == 4:
            if k == "encoder.2.conv.weight":
                w = sd[k].astype(np.float64).copy()
                w = w[:, :w.shape[1] // 2] + w[:, w.shape[1] // 2:]
                folds.append("encoder.2.conv <- w[:, :64] + w[:, 64] (T = 4 identical frames)")
                put("lighttae." + k, w.reshape(w.shape[0], w.shape[1]), np.float16)
            elif tuple(sd[k].shape[2:]) == (1, 1):
                put("lighttae." + k, sd[k].reshape(sd[k].shape[0], sd[k].shape[1]), np.float16)
            else:
                put("lighttae." + k, conv_taps(sd[k].astype(np.float32)), np.float16)
        elif k.endswith(".weight") and sd[k].ndim == 2:
            put("lighttae." + k, sd[k], np.float16)
        elif k == "encoder.17.bias":
            continue                      # folded together with the weight below
        elif k.endswith(".bias"):
            put("lighttae." + k, sd[k], np.float32)
        else:
            raise TypeError(f"{k}: unexpected LightTAE parameter")

    if want_enc:
        # encoder.17: z_vosr = (W x + b - wan_mean) / wan_std, folded in FP64 then cast.
        w = sd["encoder.17.weight"].astype(np.float64)
        b = sd["encoder.17.bias"].astype(np.float64)
        mean = np.asarray(WAN_MEAN, dtype=np.float64)
        std = np.asarray(WAN_STD, dtype=np.float64)
        out["lighttae.encoder.17.weight"] = conv_taps((w / std[:, None, None, None])
                                                      .astype(np.float32)).astype(np.float16)
        out["lighttae.encoder.17.bias"] = ((b - mean) / std).astype(np.float32)
        folds.append("encoder.17 <- (W / wan_std, (b - wan_mean) / wan_std)")

    if want_dec:
        out["lighttae.dec.latents_mean"] = np.asarray(WAN_MEAN, dtype=np.float32)
        out["lighttae.dec.latents_std"] = np.asarray(WAN_STD, dtype=np.float32)
    return out, folds


def check_lighttae(sd):
    """Fail loudly unless this is exactly the taew2_1_v2 architecture the kernels implement."""
    shapes = {
        "encoder.0.weight": (64, 3, 3, 3), "encoder.0.bias": (64,),
        "encoder.2.conv.weight": (64, 128, 1, 1),
        "encoder.3.weight": (64, 64, 3, 3),
        "encoder.7.conv.weight": (64, 128, 1, 1),
        "encoder.8.weight": (64, 64, 3, 3),
        "encoder.12.conv.weight": (64, 64, 1, 1),
        "encoder.13.weight": (64, 64, 3, 3),
        "encoder.17.weight": (16, 64, 3, 3), "encoder.17.bias": (16,),
        "decoder.1.weight": (256, 16, 3, 3), "decoder.1.bias": (256,),
        "decoder.7.conv.weight": (256, 256, 1, 1),
        "decoder.8.weight": (128, 256, 3, 3),
        "decoder.13.conv.weight": (256, 128, 1, 1),
        "decoder.14.weight": (64, 128, 3, 3),
        "decoder.19.conv.weight": (128, 64, 1, 1),
        "decoder.20.weight": (64, 64, 3, 3),
        "decoder.22.weight": (3, 64, 3, 3), "decoder.22.bias": (3,),
    }
    for i in (4, 5, 6, 9, 10, 11, 14, 15, 16):
        shapes[f"encoder.{i}.conv.0.weight"] = (64, 128, 3, 3)
        shapes[f"encoder.{i}.conv.2.weight"] = (64, 64, 3, 3)
        shapes[f"encoder.{i}.conv.4.weight"] = (64, 64, 3, 3)
    for i in (3, 4, 5):
        shapes[f"decoder.{i}.conv.0.weight"] = (256, 512, 3, 3)
        shapes[f"decoder.{i}.conv.2.weight"] = (256, 256, 3, 3)
        shapes[f"decoder.{i}.conv.4.weight"] = (256, 256, 3, 3)
    for i in (9, 10, 11):
        shapes[f"decoder.{i}.conv.0.weight"] = (128, 256, 3, 3)
        shapes[f"decoder.{i}.conv.2.weight"] = (128, 128, 3, 3)
        shapes[f"decoder.{i}.conv.4.weight"] = (128, 128, 3, 3)
    for i in (15, 16, 17):
        shapes[f"decoder.{i}.conv.0.weight"] = (64, 128, 3, 3)
        shapes[f"decoder.{i}.conv.2.weight"] = (64, 64, 3, 3)
        shapes[f"decoder.{i}.conv.4.weight"] = (64, 64, 3, 3)
    for name, want in shapes.items():
        if name not in sd:
            raise SystemExit(f"LightTAE checkpoint is missing {name}")
        if tuple(sd[name].shape) != want:
            raise SystemExit(f"LightTAE {name} is {tuple(sd[name].shape)}, expected {want}")
    extra = [k for k in sd if k.split(".")[0] not in ("encoder", "decoder")]
    if extra:
        raise SystemExit(f"unexpected LightTAE tensors: {extra}")
    n_params = sum(int(np.prod(v.shape)) for v in sd.values())
    return n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser(
        "~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors"))
    ap.add_argument("--lighttae", default="/Users/ffrappo/works/scratch/lightvae-eval/weights/"
                                         "lighttaew2_1_v2.safetensors")
    ap.add_argument("--out-dec", default="/Users/ffrappo/works/scratch/lightvae-eval/"
                                         "vosr2_w8a8_lighttae_dec.safetensors")
    ap.add_argument("--out-both", default="/Users/ffrappo/works/scratch/lightvae-eval/"
                                          "vosr2_w8a8_lighttae_both.safetensors")
    ap.add_argument("--only", choices=["dec", "both"], default=None)
    args = ap.parse_args()

    base = MappedSafetensors(args.base)
    lt = MappedSafetensors(args.lighttae)
    sd = {k: lt.get(k).copy() for k in lt.names()}
    n_params = check_lighttae(sd)
    print(f"lighttae: {len(sd)} tensors, {n_params/1e6:.2f} M parameters, "
          f"{os.path.getsize(args.lighttae)/1e6:.1f} MB fp32")
    lt.close()

    dropped = {"dec": ("vae.decoder.", "vae.post_quant_conv."),
               "both": ("vae.decoder.", "vae.post_quant_conv.", "vae.encoder.")}
    kept = [n for n in base.names()]
    for kind, out_path in (("dec", args.out_dec), ("both", args.out_both)):
        if args.only and args.only != kind:
            continue
        extra, folds = lt_tensor_map(sd, want_enc=(kind == "both"), want_dec=True)
        drop = dropped[kind]
        names = [n for n in kept if not n.startswith(drop)] + sorted(extra)
        sizes = {}
        for n in names:
            if n in extra:
                sizes[n] = int(extra[n].nbytes)
            else:
                t = base.info(n)
                sizes[n] = t["data_offsets"][1] - t["data_offsets"][0]
        meta = dict(base.meta)
        meta.update({
            "vae": "lighttae-dec" if kind == "dec" else "lighttae-enc+dec",
            "lighttae": "taew2_1_v2",
            "lighttae_source": os.path.basename(args.lighttae),
            "lighttae_folds": "; ".join(folds),
            "lighttae_normalisation": "wan21 latents_mean/latents_std (lighttae.dec.latents_*)",
        })

        def entries():
            for n in align_order(names, sizes):
                if n in extra:
                    a = extra[n]
                    yield n, {"float16": "F16", "float32": "F32"}[str(a.dtype)], a.shape, \
                        np.ascontiguousarray(a).tobytes()
                else:
                    t = base.info(n)
                    a, b = t["data_offsets"]
                    raw = base.mm[base.base + a:base.base + b]
                    yield n, t["dtype"], t["shape"], raw

        stats = write_packed(out_path, entries(), meta)
        print(f"{kind}: {out_path}")
        print(f"   {stats['n_tensors']} tensors, {stats['file_bytes']/1e6:.1f} MB "
              f"(base {os.path.getsize(args.base)/1e6:.1f} MB)")
        print(f"   dropped {len(kept) - len([n for n in kept if not n.startswith(drop)])} full-VAE "
              f"tensors, added {len(extra)} lighttae tensors")
    base.close()


if __name__ == "__main__":
    sys.exit(main())
