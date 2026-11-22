# Direct-from-DiT PixelDecoder for VOSR 2.0 (specification, not built)

The VAE decoder is the second largest stage of the restoration: measured on this machine (Apple
M5 Max, 40 GPU cores, macOS 27.x) it is **26.9 % of the kernel time at 4K** and **29.5 % at 8K**,
against 41.6 % for the LightningDiT. Its cost is not a kernel inefficiency that can be tuned away:
the 3x3 tensor convolutions already run at **49.9 TFLOP/s**, inside the 48-56 TFLOP/s band this
GPU reaches on that shape family, so the remaining 27 % is the amount of arithmetic the decoder
performs, not the speed at which it performs it.

This document fixes the tensor shapes for replacing that decoder with a small convolutional head
trained on the frozen DiT's pre-head hidden states, and states the return on investment that the
present measurements support. It follows the PixelDecoder of *FastFrames* (arXiv:2611.23226), but
every shape below is derived from this model, not copied.

## 1. Why the decoder is expensive, in numbers

Per 512x512 output tile (the DiT training tile: 64x64 latent px at factor 8), the Qwen-Image 2D
decoder performs:

| stage | resolution | channels | GFLOP per tile |
|---|---|---:|---:|
| `post_quant_conv`, `conv_in` | 64x64 -> 64x64 | 16 -> 384 | 0.5 |
| mid block (2 resnets) | 64x64 | 384 | 43.5 |
| `up_blocks.0` (3 resnets) | 64x64 | 384 | 65.3 |
| upsample + conv (384 -> 192) | 64 -> 128 | 384 -> 192 | 21.7 |
| `up_blocks.1` (1 + 2 resnets) | 128x128 | 192 -> 384 | 239.1 |
| upsample + conv (384 -> 192) | 128 -> 256 | 384 -> 192 | 87.0 |
| `up_blocks.2` (3 resnets) | 256x256 | 192 | 261.2 |
| upsample + conv (192 -> 96) | 256 -> 512 | 192 -> 96 | 87.0 |
| `up_blocks.3` (3 resnets) | 512x512 | 96 | 261.2 |
| `conv_out` | 512x512 | 96 -> 3 | 1.4 |
| **total** | | | **1067.9** |

Measured decode kernel time at 4K: 1732 ms over 81 tiles = 21.4 ms/tile, i.e. 49.9 TFLOP/s
(`kernel_vae_conv2d_tensor_3x3_96x64_f16`, 81.5 % of the decode stage). Note that 76 % of the
arithmetic happens at 256x256 and 512x512, where the decoder is already at full width but the
weight matrices are still small in the contraction axis (IC = 96 at the widest stage).

A PixelDecoder removes all of it. Its arithmetic runs on the **32x32 DiT token grid** (1024 tokens
per tile), which is 256 times fewer spatial positions than the 512x512 output.

## 2. Exact tensor shapes

Fixed by the checkpoint and the shipped geometry:

| quantity | value | source |
|---|---|---|
| DiT hidden width `D` | 1536 | `dit.final_layer.norm_final.weight` |
| DiT blocks / heads / head dim | 36 / 24 / 64 | `dit.blocks.*` |
| DiT token grid per tile | 32 x 32 = 1024 | patch 2 on the 64x64 latent tile |
| latent channels | 16 | `vae.post_quant_conv.weight` |
| VAE spatial factor | 8 | decoder up_blocks |
| output tile | 512 x 512 x 3 | 64 x 8 |
| output pixels per token | 16 x 16 x 3 = **768** | 512 / 32 |

### 2.1 Input

Two tensors from the frozen DiT's **last denoising step**, before `dit.final_layer.linear`:

1. `h` — the pre-head hidden state at the final layer's normalisation input,
   `[B, 1024, 1536]` f32 (the same tensor `kernel_rms_mul_add_f32` produces today as `xmod`
   before `kernel_dit_final_unpatchify`). This is the residual stream *after* all 36 blocks.
2. `m` — the final layer's AdaLN modulation pair, `[B, 2, 1536]` f32, which is
   `dit.final_layer.t1_f0` and `t1_f1` in the packed W8A8 checkpoint (already folded offline for
   `t = 1`). It carries the one-step schedule's scale/shift, so the head is schedule-conditioned
   for free at inference time.

`x0` (the post-final-layer latent the VAE currently decodes) is **not** an input. FastFrames is
explicit that reading the pre-head hidden state is what makes the head good: `x0` has already
passed through a 1536 -> 64 projection that was trained to be decoded by the VAE.

### 2.2 Head

```
# modulation + channel mix on the token grid
y   = LayerNorm(h) * (1 + scale(m)) + shift(m)          # [B, 1024, 1536]
y   = Conv1x1(y)                                        # [B, 1024, 1536]   (2.36 M params)
y   = y + h                                             # residual, ungated (see note)

# 3 ConvNeXt blocks, all at 32 x 32, no spatial or temporal upsampling inside the blocks
for blk in 0..2:
    t   = y
    y   = LayerNorm(y)                                   # channel-wise, per token
    y   = Conv3x3(depthwise, groups=1536, pad=1)(y)       # [B, 1024, 1536]   (13.8 k params)
    y   = Linear(1536 -> 6144)(y); y = GELU(y)            #                   (9.44 M params)
    y   = Linear(6144 -> 1536)(y)                         #                   (9.44 M params)
    y   = y * gate(blk)                                   # gate zero-initialised
    y   = t + y

# token -> pixels, in one linear layer
rgb = Linear(1536 -> 768)(y)                            # [B, 1024, 768]    (1.18 M params)
rgb = pixel_shuffle(rgb, 16)                            # [B, 3, 512, 512]
```

`pixel_shuffle(16)` maps token `(i, j)` to output rows `16i..16i+15`, columns `16j..16j+15`,
channel-major within the 768 = 16 x 16 x 3 block, then drops the 32-pixel tile overlap in the
existing Gaussian blend.

Parameter count: 2.36 M (channel mixer) + 3 x 18.90 M (blocks) + 1.18 M (final linear)
= **60.9 M**, versus 63.9 M for FastFrames' 1.3B head. It is the same order because the cost is
dominated by the 4x GELU MLP at width 1536, which is fixed by `D`.

Note on the residual: FastFrames gates the block residual with a zero-initialised scale so the
head starts as an identity + final linear. Keeping `y = y + h` before the blocks (rather than
relying on the LayerNorm path) preserves the exact `x0` the VAE would have seen at step 0, which
makes a staged rollout (head first, VAE as the reference) numerically comparable.

### 2.3 Decoding geometry

The restoration tiles the latent canvas with 64x64 latent tiles on a stride of 60 (4 latent px
overlap, 32 output px), and a Gaussian blends neighbouring tiles. The head inherits that geometry
unchanged: it consumes 1024 tokens per tile and produces 512x512x3, which is exactly what the
existing `kernel_tile_accumulate` / `kernel_tile_normalize` pair already consumes. **No part of the
tiling, the overlap, the blend or the streaming band decoder changes.**

## 3. Return on investment

Measured decode share, and the head's cost at the measured GEMM throughput of this GPU
(96 TFLOP/s for the INT8 ConvRot GEMMs, 50 TFLOP/s for F16 tensor convolution):

| | per tile | note |
|---|---:|---|
| VAE decode today | 21.4 ms measured | 1067.9 GFLOP at 49.9 TFLOP/s |
| head FLOPs | 3 x 2 x 1024 x (1536x6144 + 6144x1536) + 2 x 1024 x 1536 x 768 = 116.3 GFLOP | |
| head at 50 TFLOP/s | **2.3 ms** | estimate, unmeasured |
| head at 96 TFLOP/s (INT8) | **1.2 ms** | estimate, unmeasured |

So the decode stage is expected to fall from 26.9 % of kernel time at 4K to 1.4-2.8 %, i.e. roughly
**a further 1.30x** on top of the current pipeline, before any VAE-encoder work. These are
arithmetic projections from measured stage shares and measured GEMM rates, not measurements: the
head does not exist yet, and the projection assumes the head reaches the tensor-conv rate of the
VAE it replaces, which is the number to verify first.

## 4. Training plan

Frozen DiT, frozen VAE as the target generator.

* **Targets**: decode the *training* raster through the shipped VAE at its shipped precision, for
  the same tile geometry, and use the result as the reconstruction target. One VAE pass per
  sample, no backprop through the VAE.
* **Data**: real images at the restoration's native scales, tiled with the shipped
  `make_tile_grid(64, 4)` geometry so the head sees the same overlap statistics it will at
  inference. Hold out entire source images, not tiles, or the 4-latent-px overlap leaks.
* **Stage 1 (reconstruction)**: `0.5 L1 + 5.0 MSE + 0.05 L_grad` in RGB, plus a 1.0 relative-L2 on
  the 8-bit-quantised grid the wavelet colour fix actually blends against (that quantisation is
  lossy and in the loop, so the head should be trained through it).
* **Stage 2 (sharpen)**: frozen DINOv2 ViT-S/16 discriminator on the 448x448 crop the shipped
  DINOv2 stage already normalises to, 6 token heads at layers 4, 8, 12, relativistic softplus loss
  with finite-difference R1/R2 penalties.
* **Numerical guard**: the head writes into the same `pipe.qt` u8 grid the wavelet reads today, so
  the acceptance criterion is unchanged: the colour fix is bit-exact given the same grid, and the
  head's own quality is judged against the VAE on held-out images by PSNR/SSIM plus the DINOv2
  distance the discriminator already computes.

## 5. What is *not* in scope

* Replacing the VAE **encoder**. It is 19.8 % of kernel time and there is no `x0` analogue to read
  its result from: the encoder consumes the input image, not a hidden state. Its cost is the
  measured 45.2 TFLOP at 4K, and the encoder's tensor convolutions already run at 49 TFLOP/s.
* The KV-refinement network from FastFrames. It replaces a third DiT pass in an autoregressive
  video model; the restoration is one step, so it has no analogue.
* Anything that changes the recorded recipe. The head would be a new `MacModelDownloadKind` case
  and a new release, and the current decoder stays in the pack as the reference it is compared
  against.
