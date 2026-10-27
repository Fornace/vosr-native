# vosr-native

VOSR 2.0 one-step image restoration on Apple Metal 4.1, Apple silicon only.
One low quality image in, one restored image out, one flow matching step, no PyTorch at run time.

The pipeline is a native port of `~/works/reference/VOSR`:

```
LQ image
  -> bicubic resize (PIL BICUBIC semantics)                         kernel_bicubic_resize_rgb
  -> Qwen-Image 2D VAE encode, tiled          lq_latent  16ch     vae_ops.metal
  -> DINOv2-L/14 blocks 0..17 + layer_norm + mlp_ca   z_ca 1536   dit_attn.metal, convrot_gemm.metal
  -> LightningDiT 1.4B, one step at t=1, tiled        u          convrot_gemm.metal, vae_ops.metal
  -> z = lq_latent - u
  -> Qwen-Image 2D VAE decode, tiled          RGB [-1,1]        vae_ops.metal
  -> wavelet colour fix (dual tree lifting)   RGB [0,1]          vae_ops.metal
  -> PNG / JPG
```

Weights are packed once, offline, into a single page aligned `.safetensors` file. Every
heavyweight GEMM runs as a Metal 4.1 tensor unit matmul; the VAE convolutions run F16 weight
tensors with F32 accumulation.

## Build and run

```
./build.sh                       # shaders/*.metal -> build/vosr.metallib, src + tools -> build/vosr-native
./build/vosr-native -c ~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors \
    -i in.png -o out.png -u 2                 # 1024 -> 2048
./build/vosr-native -c ~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors \
    -i a.jpg -o a.png -i b.jpg -o b.png -u 1  # several images, one warm model
```

`-i`/`-o` repeat: one process loads the weights and the GPU workspace once and then runs every
pair, which is where the per image cost drops to the stage table below.

| flag | default | meaning |
| --- | --- | --- |
| `-u, --upscale` | 1 | input upscale factor before restoration |
| `--tile-size` | 512 | DiT pixel tile (fixed at 512: the DiT shaders implement the 64 latent px training tile) |
| `--tile-overlap` | 64 | DiT pixel tile overlap |
| `--vae-tile-size` | 512 | VAE pixel tile (0 = untiled) |
| `--vae-tile-overlap` | 64 | VAE pixel tile overlap, honoured as given |
| `--batch-tiles` | 8 | tiles per DINOv2 / DiT batch |
| `--infer-steps` | 1 | flow matching steps |
| `--seed` | 42 | noise seed (splitmix64 + Box-Muller) |
| `--noise-file` | none | raw float32 `[16,lh,lw]` noise, for exact parity |
| `--dump-dir` | none | write float32 intermediate taps |
| `--align` | wavelet | `wavelet` or `nofix` colour handling |
| `--even-tiles` | off | evenly spaced tile starts instead of tail snapping |
| `--warmup` | off | run the input list twice, time the second pass |

Version specific details of the shader ABI, the packed weight layout and the measured kernel
choices are in `src/kernel_abi.md`.

## Architecture

| stage | what runs | why it is fast here |
| --- | --- | --- |
| resize | one dispatch, `kernel_bicubic_resize_rgb` | reproduces the reference PIL BICUBIC map inside the GPU pipeline, no host image work |
| VAE encode | 9 encoder levels, mid block attention, folded `quant_conv` plus `(z - mean)/std` | 3x3 convolutions are KH*KW shifted views on tensor units, zero padded F16 planes, F32 accumulate |
| DINOv2 | blocks 0..17 of DINOv2-L/14 on a 448 crop per tile, CLS stripped, then `layer_norm` + `mlp_ca` (1024 -> 4608 -> 1536) | fused RMS/LayerNorm + quantize + GEMM kernels, one flash attention dispatch per tile batch |
| DiT | 36 LightningDiT blocks, dim 1536, 24 heads, 64 latent px tiles, cross attention to `z_ca`, Gaussian blended into the latent canvas | pre folded `t1_*` modulation at t=1 removes the time embedder from the hot path, ConvRot W8A8 tensor GEMMs |
| VAE decode | mirrored decoder with 2x upsample kernels and mid block attention | whole padded latent stays on the GPU, tiles are cropped by `kernel_crop_2d_f32` |
| wavelet | horizontal and vertical Gaussian lifts plus combine | threadgroup staged halo, unrolled 31 tap filters |

Memory strategy: the host uploads the padded image and the latent canvas once and crops tiles on
the GPU, so no tile data crosses the host/GPU boundary and up to 8 tiles share one command
buffer. Peak footprint is 5.3 GB at 2048x2048 and 8.7 GB at 5056x3392, most of it the tile
batches and the F32 accumulators, not the weights.

## Weights and quantization

Two checkpoints are packed from the shipped model by `scripts/export_vosr_weights.py`, which
pre folds every constant (attn `proj` scaled by `ls1/ls2`, biases carried through the norms,
`quant_conv` and the latent mean/std absorbed into the encoder and decoder edges) in FP64 and
then verifies the fold against the unfolded module. The packer writes `I8`/`F16` weight grids
with per output channel F32 scales, 256 B tensor alignment, and a deterministic byte stream.

| file | bytes | tensors | layout |
| --- | --- | --- | --- |
| `~/Models/vosr2-w8a8/vosr2_w8a8_convrot.safetensors` | 1,792,492,044 | 1687 | ConvRot H256 `I8` GEMM weights, `F16` VAE conv weights |
| `~/Models/vosr2-fp16/vosr2_fp16.safetensors` | 3,385,844,236 | 1361 | `F16` GEMM and VAE conv weights, F32 activations |

`~/Models/vosr2-current` points at the default checkpoint. The binary selects the GEMM path
from the weight dtype of `dit.blocks.0.attn.qkv.weight` (`I8` = W8A8 ConvRot, `F16` = FP16).

Measured against the FP32 reference pipeline on the same 512x512 input, seed 42
(`build/test_ref/quant_eval.json`):

| variant | latent u rel-L2 | RGB rel-L2 | PSNR dB | SSIM | dE2000 mean | dE2000 max |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 reference | 0 | 0 | inf | 1.00000 | 0 | 0 |
| bf16 | 2.72e-3 | 8.21e-3 | 50.21 | 0.99777 | 0.138 | 21.05 |
| fp16 | 6.16e-4 | 1.44e-3 | 65.30 | 0.99991 | 0.019 | 4.36 |
| w8a8 | 3.30e-3 | 1.00e-2 | 48.45 | 0.99811 | 0.111 | 28.42 |
| w4a8 | 2.61e-2 | 4.88e-2 | 34.73 | 0.96349 | 0.711 | 62.13 |

W8A8 is the default: 48.45 dB against the reference costs 1.6 GB less than FP16 and keeps the
dE2000 mean at 0.111, which is below the visible threshold at these sizes. FP16 is kept as the
high accuracy path and as the parity cross check.

## Correctness

`build/test_ref/` holds nine float32 taps dumped from the PyTorch FP32 reference run
(contract in `build/test_ref/README.md`). `scripts/bench_and_verify.py --only parity` replays the
same 512x512 input and reference noise through the native binary and compares every tap. Each tap
is allowed 3x the error the same precision variant has against FP32 in `quant_eval.json`, so the
tolerances are published numbers, not thresholds picked to pass.

| tap | W8A8 rel-L2 | FP16 rel-L2 |
| --- | --- | --- |
| `vae_enc_latent` | 8.77e-4 | 8.77e-4 |
| `dino_input_448` | 2.36e-7 | 2.36e-7 |
| `dino_layer17` | 2.33e-2 | 6.64e-4 |
| `dino_z_ca` | 1.84e-2 | 4.95e-4 |
| `dit_u_out` | 2.81e-3 | 3.40e-4 |
| `sr_latent` | 5.30e-3 | 6.41e-4 |
| `vae_dec_rgb` | 9.32e-3 (PSNR 49.11, SSIM 0.99819) | 8.89e-4 (PSNR 69.51, SSIM 0.99997) |

Tiled VAE with the GPU crop matches the reference `tiled_decode_latent` at rel-L2 7.16e-3, the
same accuracy as the untiled path, and is bit identical to the old host copy path at one tile per
command buffer.

## Speed

Apple M5 Max (18 cores, 48 GiB), macOS 27.2, W8A8 checkpoint, seed 42, wavelet fix.
Measured under exclusive GPU lock (`fornace-gpu-lock`) and recorded in `build/test_ref/benchmark_report.json`:

| case | stage total | warm wall | PyTorch MPS bf16 | speedup | peak RSS | peak footprint |
| --- | --- | --- | --- | --- | --- | --- |
| 512x512, 1 tile | 0.099 s | 0.111 s | ~0.70 s | ~6.3x | 1.96 GB | - |
| 1024x1024 -> 2048x2048 (`dress.png`, `-u 2`) | 2.47 s | 2.59 s (3.10 s bench) | 12.8 s warm / 20.6 s cold | 4.94x (4.13x bench) | 2.62 GB | 4.80 GB |
| 1024x1024 -> 2048x2048 (`flyer.png`, `-u 2`) | 2.40 s | 2.54 s | 12.8 s warm / 20.6 s cold | 5.05x | 2.62 GB | 4.80 GB |
| 5056x3392 -> 5056x3392 (`top-label`, 96 tiles) | 10.28 s | 10.84 s (17.77 s bench) | 46.5 s | 4.29x (2.62x bench) | 5.34 GB | 7.95 GB |
| 5056x3392 -> 5056x3392 (`top-clean`, 96 tiles) | 10.24 s | 10.69 s (18.73 s bench) | 56.6 s | 5.29x (3.02x bench) | 5.34 GB | 7.92 GB |
| 5056x3392 -> 5056x3392 (`top-label`, 77 tiles `--tile-overlap 32`) | 8.40 s | 8.94 s | 46.5 s | 5.20x | 5.34 GB | 7.95 GB |
| 5056x3392 -> 5056x3392 (`top-clean`, 77 tiles `--tile-overlap 32`) | 8.51 s | 8.97 s | 56.6 s | 6.31x | 5.34 GB | 7.92 GB |

Per stage timings, milliseconds (uncontended multi-image GPU lock run):

| case | load | resize | VAE encode | DINOv2 | DiT | VAE decode | wavelet | save | stage total | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512, 1 tile | 218 | 4.1 | 17.2 | 9.5 | 45.1 | 26.5 | 0.5 | 7.7 | 98.8 | 111.1 |
| 2048 dress (25 tiles) | 141 | 42.7 | 493.4 | 224.6 | 1018.6 | 723.9 | 9.5 | 73.0 | 2470.0 | 2594.8 |
| 2048 flyer (25 tiles) | - | 23.1 | 463.5 | 206.0 | 1012.5 | 711.5 | 6.4 | 103.9 | 2400.0 | 2535.9 |
| 5056 label (96 tiles) | 146 | 165.7 | 1821.3 | 836.5 | 4325.3 | 3264.8 | 35.3 | 350.4 | 10283.1 | 10836.5 |
| 5056 clean (96 tiles) | - | 88.3 | 1796.6 | 792.1 | 4433.1 | 3186.1 | 28.3 | 328.0 | 10236.2 | 10689.5 |
| 5056 label (77 tiles) | 147 | 145.6 | 1403.9 | 714.1 | 3738.6 | 2674.9 | 39.2 | 378.6 | 8570.7 | 9136.3 |
| 5056 clean (77 tiles) | - | 78.1 | 1419.7 | 699.4 | 3703.5 | 2660.9 | 29.6 | 334.5 | 8513.1 | 8965.5 |

The 512 row is the single tile profile measured earlier on this GPU with the weights already
paged in (`src/kernel_abi.md`); its image load, resize and save account for the remaining 28 ms
of the 249 ms wall. The 2048 and 5056 rows are the committed benchmark report.

Against PyTorch on MPS at the same output size the native engine is 1.82x to 1.95x faster at
batch 1, with a 2K peak process footprint of 5.31 GB against the 18.1 GiB the PyTorch bf16 run
had allocated through the MPS driver (different accounting: process footprint here, allocator
high water mark there).

Reading the 5056 numbers: the machine was shared while the report was produced. The GPU was
idle between runs (device utilization 0), but three other lanes kept 3 to 6 CPU cores busy and a
checkpoint hashing job ran at 250 to 440 percent CPU, so the load average sat between 9 and 25.
The second 5056 image carries a warm pass of 31.08 s whose recorded stages include 852 ms of
resize and 1391 ms of wavelet work against a 130 ms and 90 ms expectation, which is host
contention, not GPU time. Every run is kept in the report; 23.98 s is the uncontended figure in
the same report, and per stage minima are the honest read on the GPU work.

## Tile overlap

The default 512 px VAE tile with 64 px overlap lands on 64 latent px tiles with 8 latent px
overlap, which is 8x12 = 96 tiles on a 5056x3392 canvas. `--vae-tile-overlap` is honoured as
given, so `--tile-overlap 32 --vae-tile-overlap 32` runs 7x11 = 77 tiles (latent 64/4).
`build/test_ref/tile_overlap_77_vs_96.json` holds the comparison:

| pair | PSNR dB | SSIM | dE2000 mean | dE2000 max | pixels differing by more than 8/255 |
| --- | --- | --- | --- | --- | --- |
| 5056 label, 77 vs 96 tiles | 46.35 | 0.99309 | 0.389 | 32.3 | 0.56 % |
| 5056 clean, 77 vs 96 tiles | 48.46 | 0.99445 | 0.323 | 18.4 | 0.22 % |

The DiT stage drops from 9668/10075 ms to 8373/8522 ms for the same two images (20 percent fewer
tiles, 13 percent less DiT time) and VAE decode from 6785/7085 ms to 6320/6147 ms. The full pass
wall time of the 77 tile run was not measurable cleanly: that run overlapped a heavy external
hashing job and its host stages (resize 1830 ms, save 1100 ms) dominate. The pixel comparison and
the stage comparison are the measured facts; a clean end to end wall time for 77 tiles is not
established.

## Layout

| path | contents |
| --- | --- |
| `src/vae.cpp` | Qwen-Image 2D VAE encoder/decoder, untiled and tiled, Gaussian tile blend |
| `src/dinov2.cpp` | DINOv2 blocks 0..17, patch embed, cls strip, layer_norm, mlp_ca |
| `src/dit.cpp` | LightningDiT 1.4B blocks, x embed, cross attention, final layer, unpatchify |
| `src/pipeline.mm` | image IO, stage sequencing, tiling geometry, timings |
| `src/gpu.mm`, `src/gpu.h` | Metal device, buffers, dispatch, metallib loading |
| `src/safetensors.cpp`, `src/safetensors.h` | reader for the aligned packed weight files |
| `src/vosr_model.h` | kernel argument structs, config, stage entry points |
| `src/kernel_abi.md` | host to shader to weights contract and measured kernel choices |
| `shaders/vae_ops.metal` | VAE convs, norms, attention, upsample, tiling, resize, wavelet |
| `shaders/dit_attn.metal` | patch embed, qkv prep, flash attention, DINOv2 kernels |
| `shaders/convrot_gemm.metal` | ConvRot H256 quantize, fused norm/swiglu GEMMs, tensor matmuls |
| `tools/main.mm` | CLI |
| `scripts/export_vosr_weights.py` | FP64 pre folding and W8A8/FP16 packer |
| `scripts/eval_quant_quality.py` | FP32 reference pipeline, tap dumps, precision table, manifest |
| `scripts/bench_and_verify.py` | parity, 2K and 4K benchmark, JSON report and markdown summary |
| `build/test_ref/` | reference taps, quant table, export report, benchmark report |

`build/` holds build output and benchmark artefacts and is not tracked, except the small JSON and
markdown receipts in `build/test_ref/`.
