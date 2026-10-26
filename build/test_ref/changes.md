# Subagent 1 delivery: quantization evaluation and pre-folded weight export

## Files added (owned paths only)

| path | what |
|---|---|
| `scripts/export_vosr_weights.py` | algebraic pre-folding (FP64) + ConvRot W8A8 / FP16 exporter, 16 KiB page-aligned writer, fold verification |
| `scripts/eval_quant_quality.py` | FP32 reference pipeline + parity tap dump + precision-variant evaluation + export consistency check + MANIFEST/generation writer |
| `~/Models/vosr2-w8a8/vosr2_w8a8_convrot.safetensors` | 1687 tensors, 1,792,492,044 B |
| `~/Models/vosr2-fp16/vosr2_fp16.safetensors` | 1361 tensors, 3,385,844,236 B |
| `~/Models/vosr2-current` | symlink -> `vosr2-w8a8` (`MANIFEST.json`, `generation.json` inside) |
| `build/test_ref/*.bin` | 9 float32 reference taps for Metal parity |
| `build/test_ref/quant_eval.json` | precision table, metric definitions, export check |
| `build/test_ref/export_report.json` | fold verification + digests + alignment |
| `build/test_ref/README.md` | parity dump contract |

Nothing under `src/`, `shaders/`, `tools/` was touched. Another agent's `build/*.o`,
`build/*.air` and `build.sh` were left alone.

## Reproduce

```
PY=/Users/ffrappo/works/artifacts/imagineer/moss-baseline-20261020/tools/vosr-venv/bin/python
$PY scripts/export_vosr_weights.py      # ~48 s, deterministic (identical sha256 on re-run)
$PY scripts/eval_quant_quality.py       # ~45 s on a quiet machine
$PY scripts/eval_quant_quality.py --manifest-only   # regenerate MANIFEST/generation/symlink
```

## Verified

* VAE encoder fold: max_abs 6.2e-6, rel-L2 1.2e-6 vs the unfolded FP32 module.
* VAE decoder fold: max_abs 4.0e-6, rel-L2 5.9e-7.
* DINOv2 fold (18 blocks, real 448 input): max_abs 1.2e-4, rel-L2 6.9e-6.
* LightningDiT fold (36 blocks, real z_ca): max_abs 4.0e-5, rel-L2 1.3e-6.
* Dump pipeline == upstream `tiled_latent_inference`: `vae_dec_rgb` bit-identical.
* FP32 pipeline determinism on MPS: max_abs 0.0 across all taps on a repeat run.
* Exported codes vs source checkpoints: 1361/1361 tensors bit-exact in both files
  (INT8 weight grids and per-row scales included).
* Export re-run produces the same sha256 (deterministic).
* File layout: data section at 180224 / 147456 B (both multiples of 16384), every tensor
  offset a multiple of 256, 29 zero pad gaps totalling 3968 B per file.

## Measured quantization accuracy (512x512, seed 42, FP32 reference)

| variant | u rel-L2 | rgb rel-L2 | PSNR dB | SSIM | dE2000 mean | dE2000 max |
|---|---|---|---|---|---|---|
| fp32 | 0 | 0 | inf | 1.0 | 0 | 0 |
| bf16 | 2.72e-3 | 8.21e-3 | 50.21 | 0.99777 | 0.138 | 21.05 |
| fp16 | 6.16e-4 | 1.44e-3 | 65.30 | 0.99991 | 0.019 | 4.36 |
| w8a8 | 3.30e-3 | 1.00e-2 | 48.45 | 0.99811 | 0.111 | 28.42 |
| w4a8 | 2.61e-2 | 4.88e-2 | 34.73 | 0.96349 | 0.711 | 62.13 |

## Deliberate deviations to know about

* The safetensors files are **padded** between tensors (256 B tensor alignment as requested).
  The reference `safetensors` python/rust readers reject non-contiguous offsets, so use
  `src/safetensors.cpp` (or the header parser in the eval script) to read them.
* DINOv2 `pos_embed_448` row 0 is `class_pos + cls_token`; the consumer must not add
  `cls_token` again.
* `quant_conv` is fully consumed by the encoder fold and is not stored.
