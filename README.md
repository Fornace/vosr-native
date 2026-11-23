# vosr-native

Native C++17 / Objective-C++ and macOS 27.2 Metal 4.1 one-step super-resolution engine for **VOSR 2.0 1.4B** (Qwen-Image 2D VAE or LightTAE taew2_1_v2 + 18-block DINOv2-L/14 + 36-block LightningDiT 1.4B + dual-tree wavelet colour fix) on Apple Silicon.

## Homes

| Role | Location |
| --- | --- |
| **Repository (local)** | `/Users/ffrappo/works/repos/vosr-native` (symlinked at `/Users/ffrappo/works/repos/product-photo/vosr-native`) |
| **Repository (GitHub)** | `matchbox::github/Fornace/vosr-native` (`Fornace/vosr-native`, private) |
| **Installed reference (W8A8 ConvRot, 1.79 GB)** | `/Users/ffrappo/Models/vosr2-current` -> `vosr2-w8a8/`: weights, `MANIFEST.json`, `generation.json`, and copies of `vosr-native`, `vosr.metallib`, `libvosr.a` and `include/` with their BLAKE3 in `release.json` |
| **FP16 model bundle (3.39 GB)** | Not installed locally: Hetzner storage box `storagebox:workspace-cleanup/20261106-mac-space/Models/vosr2-fp16/` and R2 `vosr2-20261027/vosr2_fp16.safetensors`; `./install.sh --fp16` restores `~/Models/vosr2-fp16/` |
| **Cloudflare R2 CDN (team weights)** | `s3://fornace-models/vosr2-20261027/` (`https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/vosr2-20261027/`) |
| **Mac model registry** | `matchbox::github/Fornace/fornace-models` (`./install.sh vosr2`) |
| **4K product-photo native outputs** | `/Users/ffrappo/works/artifacts/product-photo/filetto-attempt-10-vosr2-native/` |
| **Upstream Python reference** | `/Users/ffrappo/works/reference/VOSR/` |

## Status & Headline Results (Apple M5 Max, macOS 27.2)

- **Disk footprint reduced by 74.3%**: `1.79 GB` single page-aligned `.safetensors` bundle (`vosr2_w8a8_convrot.safetensors`) vs `6.97 GB` across 3 upstream FP32 checkpoints.
- **Peak memory reduced by 71-85%**: `1.96 GB` RSS at 512x512, `2.62 GB` RSS at 2K (`2048x2048`), and `5.34 GB` RSS at 4K (`5056x3392`) vs `18.1 GiB` peak MPS driver memory (`11.1 GiB` RSS) in PyTorch.
- **512x512 single-tile under 100 ms**: **`98.8 ms` GPU stages (`111.1 ms` wall)** vs `~700 ms` PyTorch MPS (**~6.3x faster**), with **49.11 dB PSNR / 0.99819 SSIM / 0.110 CIEDE2000** against the FP32 reference (FP16 bundle achieves **69.51 dB PSNR / 0.99997 SSIM**).
- **2K (`1024x1024 -> 2048x2048`, `-u 2`, 25 tiles)**: **`2.40 - 2.47 s` GPU stages (`2.54 - 2.59 s` wall)** vs `12.8 s` warm (`20.6 s` cold) PyTorch MPS (**5.0x faster than warm PyTorch, 8.1x faster than cold**).
- **4K (`5056x3392 -> 5056x3392`, `-u 1`)**:
  - **77 tiles (512 px tiles, fixed 32 px DiT and VAE overlap)**: **`8.40 - 8.51 s` GPU stages (`8.94 - 8.97 s` wall)** vs `46.5 - 56.6 s` PyTorch MPS (**5.2x to 6.3x faster**; `46.35 - 48.46 dB` PSNR against the 96-tile grid this tiling replaced on 2026-11-08, `build/test_ref/tile_overlap_77_vs_96.json`).

---

## Pipeline Overview

```
LQ image
  -> bicubic resize (PIL BICUBIC semantics)                         kernel_bicubic_resize_rgb
  -> VAE encode, tiled                        lq_latent  16ch     vae_ops.metal
     (Qwen-Image 2D VAE or LightTAE, whichever the checkpoint carries)
  -> DINOv2-L/14 blocks 0..17 + layer_norm + mlp_ca   z_ca 1536   dit_attn.metal, convrot_gemm.metal
  -> LightningDiT 1.4B, one step at t=1, tiled        u          convrot_gemm.metal, dit_attn.metal
  -> z = lq_latent - u
  -> VAE decode, tiled                        RGB [-1,1]        vae_ops.metal
  -> wavelet colour fix (dual tree lifting)   RGB [0,1]          vae_ops.metal
  -> PNG / JPG
```

## Install, Build and Run

```bash
# One-command team setup: builds vosr-native, downloads the 1.79 GB W8A8 weights from R2 into ~/Models/vosr2-w8a8,
# copies the runtime, header and generation.json there and links ~/Models/vosr2-current:
git clone matchbox::github/Fornace/vosr-native ~/works/repos/vosr-native
~/works/repos/vosr-native/install.sh            # add --fp16 to also fetch the 3.39 GB FP16 weights

# Run from any directory (defaults to ~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors and ~/Models/vosr2-current/vosr.metallib):
~/Models/vosr2-current/vosr-native -i in.png -o out.png -u 2                 # 1024 -> 2048
~/Models/vosr2-current/vosr-native -i a.jpg -o a.png -i b.jpg -o b.png -u 1  # several images, one warm model
```

`-i`/`-o` repeat: one process maps the weights and allocates the GPU workspace once, then runs every image pair in sequence.

| flag | default | meaning |
| --- | --- | --- |
| `-u, --upscale` | 1 | input upscale factor before restoration |
| `--tile-size` | 512 | DiT pixel tile (fixed at 512: the DiT shaders implement the 64 latent px training tile) |
| `--vae-tile-size` | 512 | VAE pixel tile (0 = untiled) |
| `--batch-tiles` | 8 | tiles per DINOv2 / DiT batch |
| `--infer-steps` | 1 | flow matching steps |
| `--seed` | 42 | noise seed (splitmix64 + Box-Muller) |
| `--noise-file` | none | raw float32 `[16,lh,lw]` noise, for exact parity |
| `--dump-dir` | none | write float32 intermediate taps |
| `--align` | wavelet | `wavelet` or `nofix` colour handling |
| `--even-tiles` | off | evenly spaced tile starts instead of tail snapping |
| `--warmup` | off | run the input list twice, time the second pass |

### In-process library (`libvosr.a`, `src/vosr_lib.h`)

Hosts that already hold pixels (a Swift/Objective-C app, an agent loop restoring crops) link the
same pipeline instead of spawning the CLI:

```bash
build/libvosr.a                      # built by build.sh next to vosr-native and vosr.metallib
~/Models/vosr2-current/libvosr.a     # install.sh copies the archive here
~/Models/vosr2-current/include       # copied ffi/vosr_lib.h and module map: Swift `import CVosr`
```

The C ABI keeps one Metal device and one loaded weight file per session, reads the recipe from the
installed `generation.json` (`vosr_settings_from_generation_json`), and restores raw RGB8 in and
out. `vosr_upscale_rgb8` runs the identical geometry as the CLI, including the reflect pad and
crop-back for crops below the 512 px DiT tile, and reports per-stage timings.

Per-dispatch GPU profiling is available at run time via `VOSR_PROFILE=all` or `VOSR_PROFILE=<substr>`. Full optimization details and kernel A/B tables are in [`docs/OPTIMIZATIONS.md`](docs/OPTIMIZATIONS.md); the host-to-shader ABI contract is in [`src/kernel_abi.md`](src/kernel_abi.md).

---

## Main Optimizations (`docs/OPTIMIZATIONS.md`)

1. **Offline FP64 Algebraic Pre-Folding & H256 ConvRot W8A8 Packing (`scripts/export_vosr_weights.py`)**:
   - Prunes unused DINOv2 blocks `18..23`, folds LayerScale `ls1/ls2` into `proj/fc2`, folds norm biases into linear biases, pre-interpolates `pos_embed_448` with `cls_token` in row 0, fuses `cross_attn.kv_linear`, precomputes `t=1` AdaLN modulations `t1_*`, folds VAE `quant_conv` and latent mean/std into `encoder.conv_out` and `post_quant_conv`, and applies $H_{256}$ Kronecker Hadamard rotation before INT8 row-wise quantization.
2. **Metal 4.1 `mpp::tensor_ops::matmul2d` INT8 & FP16 GEMMs with L2/SLC Super-Tile Swizzle (`shaders/convrot_gemm.metal`)**:
   - `8 x 5` super-tile swizzle (`convrot_swizzle`) cuts weight matrix DRAM re-reads at `B=8` from 128 to 16 (`-8.8%` on batched DiT GEMMs, sustaining 88-105 TOPS in-pipeline out of 121-124 TOPS bare peak).
3. **Half-Precision Intermediate Activations & Direct Register-Run `half4` Epilogue (`shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`, `src/dit.cpp`, `src/dinov2.cpp`)**:
   - Stores non-residual intermediates (`qkvbuf`, `caq`, `cakv`, `x12`, `attn`, `ffn`, `m1`) in `half` while keeping the residual stream `x` in `float`, cutting `swiglu` by `-43%` and `qkv_prep` by `-35%`.
   - Exploits the `64x128 / 4-simdgroup` cooperative-tensor fragment layout (4 contiguous columns per run) to convert to `half4` in registers and store 8-byte vectors directly without threadgroup staging or barriers (`-11.2%` to `-19.5%` across all 7 half-output GEMMs).
4. **Branchless H256 Butterfly & Packed Multi-Row Quantizers (`shaders/convrot_gemm.metal`)**:
   - Replaces the 4-way divergent `switch (lane & 3)` in `convrot_h4_lanes` with `h[d] = sum - 2 * x[3 - d]` (3 shuffles, 1 FMA, 0 branches) and packs `16 / ceil(k/256)` rows per 256-thread group.
5. **Register-Resident Pre-Scaled `Q` in FlashAttention (`shaders/dit_attn.metal`)**:
   - Keeps `Q * scale * log2(e)` in 16 registers per thread, eliminates 16 KB of threadgroup staging and its barrier, and splits the key loop into unguarded full blocks plus one tail block (51 TF/s, `-2.8%` to `-4.0%`).
6. **Channel-Last `F16 [H][W][C]` VAE Inter-Layer Planes & `[PH][PW][IC]` `xp` Staging (`shaders/vae_ops.metal`, `src/vae.cpp`)**:
   - Converts both `xp` and internal VAE feature maps (`cur, nxt, tmp, skip`) to channel-last `F16`, making 3x3 and 1x1 tensor convolutions stride-1 along `IC`, running 1x1 convs at full `F16 x F16` tensor rate (**2.50x faster**), eliminating all threadgroup transpose kernels (**`xp` writers 2.16x faster**), and speeding up `encoder.conv_in` (**4.40x**), `decoder.conv_out` (**3.78x**), `mid_attn` (**1.87x**), and `tile_normalize` (**37x at 4K**).
7. **Streaming Decode and Banded Colour Fix (`src/vae.cpp`, `src/pipeline.mm`)**:
   - The decoder no longer materialises the restored canvas: it accumulates one row of tiles at a time in a sliding `[3][512][W] + [512][W]` window and quantises the completed rows into a single u8 canvas (3 B/px) that is also the output raster.
   - The wavelet colour fix runs in 512-row strips with a 15-row reflect halo, reads the u8 grid through the host's exact `k/255` table (so the result is bit-identical to the f32 path) and writes RGB8 straight into the cropped raster. The RGBA staging buffer, the f32 result canvas and the host quantise pass are gone.
   - Peak RSS `4447 -> 2815 MB` at 4K and `30.6 -> 17.6 GB` at 16K; the colour-fix stage at 16K drops from `13.4 s` to `0.22 s`, which was the paging it used to cause.
8. **GPU-Resident Working Image (`src/pipeline.mm`, `src/vae.cpp`, `src/dinov2.cpp`)**:
   - The resized `[0,1]` canvas stays on the GPU (one `kernel_scale_bias_f32` produces the `[-1,1]` form); the VAE encoder and DINOv2 crop tiles straight out of it and both reflect pads are dispatches, removing three redundant full-canvas copies and 12.9 GB of host memcpy at 16K.
9. **Split-KV Mid-Block Attention (`shaders/vae_ops.metal`, `src/vae.cpp`, `12.5 -> 19.6 TF/s`)**:
   - The online-softmax key block widens from 64 to 128 keys (the widest that keeps the F32 score staging plus the F16 probability tile inside the 32 KB threadgroup limit) and the key range of each 32-query tile is split across 8 threadgroups whose unscaled F32 partials are folded by an FP32 log-sum-exp merge kernel. The kernel is latency bound rather than tensor bound, so the launch goes from 128 to 1024 threadgroups and the stalls overlap: 1.58x in the decoder and 1.64x in the encoder in the pipeline. This is the one optimization whose output is not bit identical; the shift is 48-50 dB PSNR, which is the pipeline's own one-ULP noise floor (see `docs/OPTIMIZATIONS.md` 6.1).

---

## Weights and Quantization Quality

Measured against the FP32 reference pipeline on the same 512x512 input, seed 42 (`build/test_ref/quant_eval.json`):

| variant | disk size | latent u rel-L2 | RGB rel-L2 | PSNR dB | SSIM | dE2000 mean | dE2000 max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 reference (3 files) | 6.97 GB | 0 | 0 | inf | 1.00000 | 0 | 0 |
| bf16 (PyTorch MPS) | 6.97 GB | 2.72e-3 | 8.21e-3 | 50.21 | 0.99777 | 0.138 | 21.05 |
| fp16 (`vosr2_fp16.safetensors`) | 3.39 GB | 6.16e-4 | 1.44e-3 | 65.30 | 0.99991 | 0.019 | 4.36 |
| **w8a8 (`vosr2_w8a8_convrot.safetensors`)** | **1.79 GB** | **3.30e-3** | **1.00e-2** | **48.45** | **0.99811** | **0.111** | **28.42** |
| w4a8 (evaluated, rejected) | ~1.05 GB | 2.61e-2 | 4.88e-2 | 34.73 | 0.96349 | 0.711 | 62.13 |

## 512x512 Tap Parity vs PyTorch FP32 Reference (`build/test_ref/benchmark_report.json`)

| tap | W8A8 rel-L2 | FP16 rel-L2 |
| --- | --- | --- |
| `lq_rgb` | 0.0 | 0.0 |
| `vae_enc_latent` | 8.93e-4 | 8.93e-4 |
| `dino_input_448` | 2.36e-7 | 2.36e-7 |
| `dino_layer17` | 2.33e-2 | 6.64e-4 |
| `dino_z_ca` | 1.84e-2 | 4.95e-4 |
| `dit_u_out` | 3.09e-3 | 3.82e-4 |
| `sr_latent` | 5.83e-3 | 7.22e-4 |
| `vae_dec_rgb` | **9.46e-3 (PSNR 49.00, SSIM 0.99817)** | **1.03e-3 (PSNR 68.25, SSIM 0.99996)** |

## Speed & Stage Breakdown (Apple M5 Max, macOS 27.2)

| case | stage total | warm wall | PyTorch MPS bf16 | speedup | peak RSS | peak footprint |
| --- | --- | --- | --- | --- | --- | --- |
| 512x512, 1 tile | **0.099 s** | **0.111 s** | ~0.70 s | **~6.3x** | 1.96 GB | - |
| 1024x1024 -> 2048x2048 (`dress.png`, `-u 2`) | **2.47 s** | **2.59 s** (3.10 s bench) | 12.8 s warm / 20.6 s cold | **4.94x** (4.13x bench) | 2.62 GB | 4.80 GB |
| 1024x1024 -> 2048x2048 (`flyer.png`, `-u 2`) | **2.40 s** | **2.54 s** | 12.8 s warm / 20.6 s cold | **5.05x** | 2.62 GB | 4.80 GB |
| 5056x3392 -> 5056x3392 (`top-label`, 77 tiles) | **8.40 s** | **8.94 s** | 46.5 s | **5.20x** | 5.34 GB | 7.95 GB |
| 5056x3392 -> 5056x3392 (`top-clean`, 77 tiles) | **8.51 s** | **8.97 s** | 56.6 s | **6.31x** | 5.34 GB | 7.92 GB |

Per-stage timings, milliseconds (uncontended multi-image GPU lock run):

| case | load | resize | VAE encode | DINOv2 | DiT | VAE decode | wavelet | save | stage total | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512, 1 tile | 218 | 4.1 | 17.2 | 9.5 | 45.1 | 26.5 | 0.5 | 7.7 | **98.8** | **111.1** |
| 2048 dress (25 tiles) | 141 | 42.7 | 493.4 | 224.6 | 1018.6 | 723.9 | 9.5 | 73.0 | **2470.0** | **2594.8** |
| 2048 flyer (25 tiles) | - | 23.1 | 463.5 | 206.0 | 1012.5 | 711.5 | 6.4 | 103.9 | **2400.0** | **2535.9** |
| 5056 label (77 tiles) | 147 | 145.6 | 1403.9 | 714.1 | 3738.6 | 2674.9 | 39.2 | 378.6 | **8570.7** | **9136.3** |
| 5056 clean (77 tiles) | - | 78.1 | 1419.7 | 699.4 | 3703.5 | 2660.9 | 29.6 | 334.5 | **8513.1** | **8965.5** |

## Repository Layout

| path | contents |
| --- | --- |
| `README.md` | overview, Homes table, CLI flags, quantization and benchmark tables |
| `docs/OPTIMIZATIONS.md` | consolidated hardware/kernel optimization log, A/B tables, and rejected variants |
| `docs/PIXEL_DECODER.md` | unbuilt specification for a direct-from-DiT ConvNeXt head that would replace the VAE decoder |
| `src/kernel_abi.md` | host-to-shader-to-weights ABI contract and launch grid table |
| `src/vae.cpp` | Qwen-Image 2D VAE encoder/decoder, channel-last F16 inter-layer planes, GPU tile blend |
| `src/dinov2.cpp` | DINOv2-L/14 blocks 0..17, patch embed, cls strip, layer_norm, mlp_ca |
| `src/dit.cpp` | LightningDiT 1.4B blocks, x embed, cross attention, final layer, unpatchify |
| `src/pipeline.mm` | image IO, stage sequencing, tiling geometry, wavelet orchestration, timings |
| `src/gpu.mm`, `src/gpu.h` | Metal device, buffers, dispatch, metallib loading, `VOSR_PROFILE` timer |
| `src/safetensors.cpp`, `src/safetensors.h` | zero-copy mmap reader for page-aligned packed weight files |
| `src/vosr_model.h` | kernel argument structs, config, stage entry points |
| `src/vosr_lib.h`, `src/vosr_lib.mm` | C ABI for in-process use: session lifetime, generation.json binding, RGB8 in/out |
| `ffi/module.modulemap`, `ffi/vosr_lib.h` | Clang module (`CVosr`) and public header for Swift hosts, copied by install.sh |
| `generation.json` | producer recipe (tiling, sampling, postprocess) that install.sh publishes beside the weights |
| `shaders/vae_ops.metal` | VAE convs, norms, attention, upsample, tiling, resize, wavelet |
| `shaders/dit_attn.metal` | patch embed, qkv prep, register-Q flash attention, DINOv2 kernels |
| `shaders/convrot_gemm.metal` | branchless H256 quantize, fused norm/swiglu, swizzled tensor GEMMs |
| `tools/main.mm` | CLI entry point |
| `scripts/export_vosr_weights.py` | FP64 algebraic pre-folder and ConvRot W8A8 / FP16 safetensors packer |
| `scripts/pack_lighttae_into_vosr.py` | LightTAE (taew2_1_v2) repacker: full-VAE checkpoint -> `lighttae_dec` / `lighttae_both` variants |
| `scripts/eval_quant_quality.py` | FP32 reference pipeline, parity tap dumper, and quantization evaluator |
| `scripts/bench_and_verify.py` | end-to-end 512 parity + 2K/4K benchmark and visual verification suite |
| `build/test_ref/` | parity contract (`README.md`) and JSON receipts (`benchmark_report.json`, `quant_eval.json`, `export_report.json`, `tile_overlap_77_vs_96.json`) |
