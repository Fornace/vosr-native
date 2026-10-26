# VOSR test reference (512x512 parity dump)

Produced by `scripts/eval_quant_quality.py` running the PyTorch FP32 reference pipeline
(`~/works/reference/VOSR`) on one real 512x512 image at `upscale=1`, `tile_size=512`,
`seed=42`, `infer_steps=1`, full-image VAE. Torch 2.14.1 on MPS, `torch.compile` disabled,
eager FP32 everywhere.

The pipeline was A/B'd against the upstream
`inference_vosr_onestep.tiled_latent_inference` fast path on the same input and noise:
`vae_dec_rgb.bin` is bit-identical (max_abs diff 0.0).

Image: `~/works/artifacts/imagineer/moss-baseline-20261020/runs/opus-10x-delivery/r18/in/flyer.png`,
resized to 512x512 BICUBIC.

## Taps

All little-endian float32, C-order, no header. Sizes are exact.

| file | shape | notes |
|---|---|---|
| `lq_rgb.bin` | 1,3,512,512 | input in [-1,1] (already resized 512x512) |
| `vae_enc_latent.bin` | 1,16,64,64 | `(vae.encode(lq).mode() - mean) / std` |
| `dino_input_448.bin` | 1,3,448,448 | `(lq*0.5+0.5)` -> bicubic 448 -> clip -> ImageNet normalize |
| `dino_layer17.bin` | 1,1024,1024 | DINOv2-L patch tokens after blocks 0..17 |
| `dino_z_ca.bin` | 1,1024,1536 | `mlp_ca(layer_norm(dino_layer17))`, GELU tanh, LayerNorm eps 1e-5 |
| `noise_z.bin` | 1,16,64,64 | initial noise, `torch.Generator('cpu').manual_seed(42)` -> randn |
| `dit_u_out.bin` | 1,16,64,64 | `LightningDiT(cat(latent, z), t=1, r=0, [layer17])` |
| `sr_latent.bin` | 1,16,64,64 | `z - u` |
| `vae_dec_rgb.bin` | 1,3,512,512 | `vae.decode(sr*std+mean).clamp(-1,1)` |

`noise_z.bin` is meant for `VosrConfig::noise_file`; every other tap is the expected value
for the matching stage.

## Important details the dumps encode

* `dino.pos_embed_448` (in the weight files) already contains `cls_token` at row 0, so the
  token sequence is `[pos[0]; patch_tokens + pos[1:]]` and no separate cls embedding is added.
* DiT `t` is always 1.0 for the one-step model; `r` is unused (`auxiliary_time_cond=False`).
  The `t1_f0/t1_f1/t1_gate` tensors are the whole t-dependent part of the adaLN modulation.
* `rmsnorm` eps is 1e-6, DINOv2 LayerNorm eps 1e-6, DiT `layer_norm` (on `z_ca`) eps 1e-5.
* `mlp_ca` uses GELU with the tanh approximation (timm `Mlp`); the DINOv2 MLP uses exact GELU.
* RoPE: theta 10000, seq len 32, applied to q and k after q/k RMSNorm, before SDPA.

## quant_eval.json

Precision variants re-run through the same pipeline and compared against these dumps:
`fp32`, `bf16`, `fp16`, `w8a8` (ConvRot H256 INT8 weights + dynamic H256 INT8 activations),
`w4a8` (ConvRot H256 INT4 group-64 weights + H256 INT8 activations). Metric definitions and
per-tap rel-L2 are in the file. `export_check` re-derives every shipped INT8/F16 code from the
source checkpoints and compares it to `~/Models/vosr2-{w8a8,fp16}/*.safetensors`
(1361/1361 tensors bit-exact in both files).

## export_report.json

Fold verification from `scripts/export_vosr_weights.py`: encoder/decoder fold, DINOv2 fold and
DiT fold, each measured as max_abs and rel-L2 against the unfolded FP32 reference module,
plus file digests and alignment results.
