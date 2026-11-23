# Metal 4.1 & C++17 Optimizations (Apple M5 Max, macOS 27.2)

This document consolidates the kernel, quantization, memory-layout, and host-pipeline optimizations implemented in `vosr-native`, together with their interleaved A/B measurements under `fornace-gpu-lock` and the tested variants that were rejected.

---

## 1. End-to-End Speedup Progression

All measurements below were taken on Apple M5 Max (40 GPU cores, 18 CPU cores, 48 GiB unified memory, 546 GB/s DRAM bandwidth, macOS 27.2) using the W8A8 ConvRot checkpoint (`~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors`, 1.79 GB):

| Workload | PyTorch MPS (BF16) | Initial `vosr-native` (`eb2212f`) | Final `vosr-native` (`25fd70d`) | Total Speedup vs PyTorch | Peak Memory (PyTorch vs Final) |
|---|---|---|---|---|---|
| **512x512 (1 tile)** | ~700 ms | 214.5 ms stage / 267.6 ms wall | **98.8 ms stage / 111.1 ms wall** | **~6.3x** | ~9 GiB vs **1.96 GB RSS** |
| **2K `dress.png` (`1024 -> 2048`, 25 tiles)** | 12.8 s warm / 20.6 s cold | 5.87 s warm / 7.28 s cold | **2.47 s stage / 2.59 s wall** | **4.94x warm / 7.95x cold** | 18.1 GiB driver vs **2.62 GB RSS** |
| **2K `flyer.png` (`1024 -> 2048`, 25 tiles)** | 12.8 s warm / 20.6 s cold | 6.21 s warm / 6.89 s cold | **2.40 s stage / 2.54 s wall** | **5.05x warm / 8.11x cold** | 18.1 GiB driver vs **2.62 GB RSS** |
| **4K `top-label` (`5056x3392`, 96 tiles)** | 46.5 s | 22.73 s warm | **10.28 s stage / 10.84 s wall** | **4.29x** | 18.1 GiB+ vs **5.34 GB RSS** |
| **4K `top-clean` (`5056x3392`, 96 tiles)** | 56.6 s | 23.34 s warm | **10.24 s stage / 10.69 s wall** | **5.29x** | 18.1 GiB+ vs **5.34 GB RSS** |
| **4K `top-label` (`5056x3392`, 77 tiles)** | 46.5 s | 24.16 s | **8.40 s stage / 8.94 s wall** | **5.20x** | 18.1 GiB+ vs **5.34 GB RSS** |
| **4K `top-clean` (`5056x3392`, 77 tiles)** | 56.6 s | 26.08 s | **8.51 s stage / 8.97 s wall** | **6.31x** | 18.1 GiB+ vs **5.34 GB RSS** |

---

## 2. Offline Algebraic Pre-Folding & H256 ConvRot Quantization (`scripts/export_vosr_weights.py`)

Before quantizing or packing weights, `scripts/export_vosr_weights.py` performs exact FP64 algebraic folding verified against the unfolded FP32 PyTorch modules (`build/test_ref/export_report.json`):

1. **DINOv2-L/14 Layer Pruning & Folding (`rel-L2 = 6.89e-6` vs unfolded FP32)**:
   - `args.json` specifies `layer_dinov2b_list: [17]`, so blocks `18..23`, `norm`, and `head` are dead and pruned (removing 25% of DINOv2 weights and compute).
   - `ls1.gamma` and `ls2.gamma` are folded into `attn.proj` and `mlp.fc2` weights and biases.
   - `norm1.bias` and `norm2.bias` are folded into `attn.qkv.bias` and `mlp.fc1.bias`.
   - `pos_embed` (`1370 x 1024`) is bicubic-interpolated offline to `448x448` (`1025 x 1024`) with `cls_token` folded into row 0 (`dino.pos_embed_448`).
2. **Qwen-Image 2D VAE Folding & Tap-Major Packing (`rel-L2 = 1.21e-6` encode, `5.86e-7` decode)**:
   - `quant_conv[:16]` (mean path of the `32 -> 32` 1x1 conv) and `(z - latents_mean) / latents_std` are folded directly into `vae.encoder.conv_out` (`384 -> 16, 3x3`).
   - `z * latents_std + latents_mean` is folded into `vae.post_quant_conv` (`16 -> 16, 1x1`).
   - All 3x3 weights are transposed offline to tap-major `F16 [9][OC][IC]` layout so each 3x3 tap is a contiguous `[OC][IC]` matrix slice for `mpp::tensor_ops::matmul2d`.
3. **LightningDiT 1.4B Folding (`rel-L2 = 1.25e-6`)**:
   - `cross_attn.k_linear` and `v_linear` are concatenated into `cross_attn.kv_linear` (`[3072, 1536]`).
   - `dit.layer_norm.bias` is folded into `dit.mlp_ca.fc1.bias`.
   - One-step `t = 1.0` timestep embedding and all 36 blocks' `adaLN_modulation` (`SiLU + Linear -> 6*1536`) and `final_layer.adaLN_modulation` are evaluated offline in FP64 and stored as static vectors `t1_f0_msa, t1_f1_msa, t1_gate_msa, t1_f0_mlp, t1_f1_mlp, t1_gate_mlp` (`f0 = 1 + scale`, `f1 = shift`).
4. **H256 Kronecker Hadamard ConvRot W8A8 Quantization**:
   - All 326 linear weight matrices in DINOv2-L and LightningDiT (`K in {1024, 1536, 4096, 4608}`, all multiples of 256) are block-rotated by $H_{256} = H_4 \otimes H_4 \otimes H_4 \otimes H_4$ (scaled by $1/16$) and quantized per output channel to symmetric `int8_t` (`scale_w = max|w_rot| / 127`).
   - Packed into a single 16 KiB page-aligned, 256 B tensor-aligned `.safetensors` file mapped zero-copy into Metal via `mmap` + `newBufferWithBytesNoCopy`.
   - Saves **74.3% disk space** (`1.79 GB` vs `6.97 GB` FP32) and achieves **49.11 dB PSNR / 0.99819 SSIM / 0.110 CIEDE2000** vs FP32 reference on 512x512 parity.

---

## 3. DiT & DINOv2 Metal 4.1 Kernel Optimizations (`shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`)

### 3.1 L2/SLC Super-Tile Swizzle (`convrot_swizzle`, `-8.8%` on B=8 GEMMs)
- **Root cause of the initial B=8 slowdown**: Metal dispatches `(ceil(n/TN), ceil(rows/TM))` with `x` fastest. At `B = 8` (`rows = 8192, n = 4608`), an unswizzled grid placed a single activation row-panel across all 40 GPU cores and streamed the entire 7 MB weight matrix 128 times per GEMM (dropping throughput from 90+ TOPS at `B=1` to 25 TOPS at `B=8`).
- **Fix**: `convrot_swizzle` maps linear tile IDs onto `8 x 5` super-tiles (40 tiles = 1 GPU wave), covering 8 activation panels x 5 weight panels per wave and cutting weight re-reads from 128 to 16.

### 3.2 Half-Precision Intermediate Activations (`-33%` to `-43%` on Row Kernels, `-7.4%` End-to-End DiT)
- **Root cause**: At `B = 8`, each DiT block wrote and immediately re-read **1.2 GB of FP32 (`float`) intermediates** (`qkvbuf` 151 MB, `x12` 268 MB, `caq + cakv` 151 MB, `attn/caout` 50 MB), exceeding the 48 MB SLC cache.
- **Fix**: Non-residual intermediates (`qkvbuf`, `caq`, `cakv`, `x12`, `attn`/`caout`, DINOv2 `ffn`, `m1`) are stored as `half` (`FP16`), while the residual stream `x` stays `float` (`FP32`).
  - `kernel_swiglu_quantize_i8_convrot_f16in` (`[8192, 8192]`): `0.569 -> 0.322 ms` (**-43%**, 522 GB/s DRAM floor)
  - `kernel_vosr_qkv_prep_f16in` & `kernel_vosr_ca_qkv_prep_f16in`: `0.415 -> 0.271 ms` (**-35%**)
  - `kernel_quantize_i8_convrot_f16in`: `0.107 -> 0.072 ms` (**-33%**)

### 3.3 Direct Register-Run `half4` GEMM Epilogue (`-11%` to `-19.5%` on Half-Output GEMMs)
- **Root cause**: `mpp::tensor_ops::matmul2d` cooperative tensor `store()` requires the destination buffer dtype to match the `float` accumulator dtype. Staging the `64x128` tile through 16 KB of threadgroup memory with a barrier added 13-42% overhead over a bare GEMM.
- **Fix**: Inspecting `get_multidimensional_index` proved that on `64x128 / 4 simdgroups`, each thread holds 16 runs of **4 contiguous output columns of one row**. Converting each 4-column run in place with `float4` scale/bias/gate loads and a direct 8-byte `half4` store eliminated the 16 KB threadgroup buffer and barrier (bit-identical, `max |diff| = 0`):
  - `dit.qkv` (`1536 -> 4608`): `1.254 -> 1.082 ms` (**-13.7%**)
  - `dit.w12` (`1536 -> 8192`): `2.028 -> 1.772 ms` (**-12.6%**)
  - `dit.cakv` (`1536 -> 3072`): `0.886 -> 0.749 ms` (**-15.5%**)
  - `dit.caq` (`1536 -> 1536`): `0.439 -> 0.390 ms` (**-11.2%**)
  - `dino.qkv` (`1024 -> 3072`): `0.698 -> 0.562 ms` (**-19.5%**)
  - `dino.fc1` (`1024 -> 4096`): `0.920 -> 0.749 ms` (**-18.6%**)
  - `mlp_ca.fc1` (`1024 -> 4608`): `1.098 -> 0.909 ms` (**-17.2%**)

### 3.4 Branchless H256 Butterfly & Packed Multi-Row Quantizers
- **Branchless `convrot_h4_lanes`**: Row `d` of $H_4$ is all ones except `-1` at column `3 - d`, so `h[d] = (a + b + c + d) - 2 * x[3 - d]`. Replaced the 4-way divergent `switch (lane & 3)` and 4 shuffles per value with 3 `simd_shuffle_xor` calls and 1 FMA.
- **Packed 16-lane-group quantizers (`ConvRotLane`)**: Packed `16 / ceil(k/256)` rows into each 256-thread group (`4` rows/TG at `k=1024`, `2` rows/TG at `k=1536`) so all 256 threads carry active data, and fused `dit.layer_norm` + ConvRot quantize at the DINOv2 tail.

### 3.5 Register-Resident Pre-Scaled `Q` in FlashAttention (`kernel_flash_attn_nax_d64`, `-2.8%` to `-4.0%`)
- Kept loop-invariant pre-scaled `Q` (`Q * scale * log2(e)`) in 16 registers per thread instead of staging and re-reading it from 16 KB of threadgroup memory on every key block, and split the key loop into `Sk / 32` unguarded full blocks (`fa_nax_load_full`) plus at most one guarded tail block (reaching 51 TF/s out of the 61 TF/s FP16 tensor ceiling).

---

## 4. Qwen-Image 2D VAE Kernel & Layout Optimizations (`shaders/vae_ops.metal`, `src/vae.cpp`)

### 4.1 Channel-Last `F16 [PH][PW][IC]` Conv Input Plane `xp` (`-11.9%` VAE Stage Time)
- **Root cause**: Storing `xp` in planar `[IC][PH][PW]` gave the 3x3 tensor conv's B operand a 532 KB page stride per channel step at 512x512, and forced `decoder.conv_out` (`96 -> 3`) to gather 96 page-strided scalars per tap.
- **Fix**: Converted `xp` to channel-last `[PH][PW][IC]` (and `[4][SH][SW][IC]` for stride-2 polyphase pad) so `tb` has `dims(IC, tn) strides(1, IC)` with `transpose_right = true` (stride-1 along `IC`, matching `wt`).
  - `conv3x3` across 14 pipeline shapes: **1.04x to 1.23x faster** (reaching 48-56 TFLOP/s).
  - `decoder.conv_out` (`96 -> 3` at `512^2`, accumulating all 3 RGB channels in 1 pass with `gz = 1`): `1.564 -> 0.414 ms` (**3.78x faster**).
  - `encoder.conv_in` (`3 -> 96` at `512^2`, holding 27 input taps in registers and accumulating `OCC = 4` output channels per pass with `gz = 1`): `1.881 -> 0.427 ms` (**4.40x faster**).

### 4.2 Channel-Last `F16 [H][W][C]` Inter-Layer Feature Maps (`cur, nxt, tmp, skip`, `-13.8%` Further VAE Reduction at 4K)
- **Root cause**: Keeping inter-layer feature maps in planar `F32 [C][H][W]` required an 8-kernel threadgroup-transpose family (`kernel_vae_cl_tp`) on every `xp` write and forced 1x1 convolutions (`conv_shortcut`, `to_qkv`, `proj`) to run in mixed `F16 x F32` tensor mode (~15 TF/s) with a page-strided contraction axis.
- **Fix**: Converted `s.cur, s.nxt, s.tmp, s.skip` inside `encode_tile` / `decode_tile` to channel-last `F16 [H][W][C]` (while keeping tile boundaries `s.in` and `s.out` planar `F32` so `run_crop` and `run_tile_acc` are untouched):
  - **1x1 convolutions (`to_qkv`, `proj`, `conv_shortcut`)**: now contract `F16 [OC][IC] x F16 [N][IC]` at full FP16 tensor rate with stride-1 `IC`, dropping from `1.33 ms` to **`0.53 ms/tile` (2.50x faster)** and writing `to_qkv` directly as `F16 [3][N][C]` into `xp` (eliminating `kernel_vae_qkv_to_f16_nc`).
  - **`xp` writers (`RMSNorm2D+SiLU+pad`, `poly2`, `upsample2x`)**: deleted all 8 threadgroup-transpose kernels; direct coalesced `half4` reads/writes dropped writer time from `7.52 ms` to **`3.47 ms/tile` (2.16x faster, 550 GB/s)**.

### 4.3 256-Thread FP16 Mid-Block Attention & Chunked Tile Normalize
- **`kernel_vae_mid_attn` (`3.62 -> 1.93 ms/call`, 1.87x faster)**: Reads contiguous `F16 [3][N][C]` from `xp`, writes `F16` `P` tile once per key block, and launches 256 threads (8 simdgroups) per 32-query tile to halve per-thread PV accumulator registers from `ov[6][16]` (96 regs) to `ov[6][8]` (48 regs).
- **`kernel_tile_normalize` (`32.89 -> 0.89 ms` at 4K, 37x faster)**: Changed dispatch grid from `(C, 1, 1)` (3 threadgroups for 17.15M pixels) to `(ceil(H*W/256), C, 1)`.

### 4.4 Host Pipeline, Wavelet Target & 24-bpp PNG Writer (`src/pipeline.mm`, `src/vae.cpp`)
- **Non-square untiled decode bug fix**: `decode_tile` now takes both `(lt, lw_tile)` extents instead of assuming square tiles when `--vae-tile-size 0` is used (`rel-L2 1.133 -> 4.75e-2`).
- **GPU-resident wavelet target & `vImage` packing**: Decodes directly into the GPU target buffer and quantizes to the 8-bit grid in place (eliminating a 206 MB host round-trip at 4K), cutting `wavelet` from `75.8 ms` to `28-35 ms` at 4K (`0.5 ms` at 512x512).
- **Fast 24-bpp PNG writer**: Hands ImageIO a 24-bpp RGB bitmap (`kCGImageAlphaNone`) via `vImageConvert_RGBA8888toRGB888` with explicit `IMAGEIO_PNG_FILTER_SUB`, cutting `save` time by 40-55% (`7.2 ms` at 512, `73 ms` at 2K, `328-350 ms` at 4K).

---

## 5. Streaming Decode, Banded Colour Fix and the 8K/16K Memory Wall

### 5.1 Band-streamed decoder (`src/vae.cpp`, `-16 B/px` of canvas, `-49 %` wavelet)

The decoder used to accumulate the **whole restored canvas** in three f32 planes plus an overlap
weight plane, normalise it into a fourth canvas and hand that to a full-canvas wavelet that needed
four more f32 canvases (target/source horizontal blur, f32 result) plus an RGBA staging buffer:
**137 B per output pixel**, 9.2 GB at 8K and 36 GB at 16K, and the colour-fix stage paged.

The decoder now walks the tile grid one row of tiles at a time. Its accumulation window is
`[3][512][W]` plus `[512][W]`, and when the window advances the rows the *next* row of tiles still
touches are slid down instead of being recomputed, with only the newly entered rows zeroed. Rows
strictly below the next row's first canvas row are final (a tile grid never revisits them), so they
are normalised into a band and emitted.

The emitted rows are quantised on the GPU to the 8-bit grid the colour fix blends against
(`round(clip((v+1)/2,0,1) * 255)`) into **one u8 canvas**, which is also the output raster. 3 B/px
instead of 12. The wavelet then runs in 512-row strips with a 15-row reflect halo and writes
interleaved RGB8 straight into the cropped raster, so the RGBA8 staging buffer, the f32 result
canvas, the host-side `quantise_to_8bit_grid` pass and the `vImageConvert_RGBA8888toRGB888` pass are
all gone.

Two numerical details that make the u8 form bit-exact:

* `kernel_vae_band_quantise` stores the integer `k = round(clip((v+1)/2,0,1) * 255)` with MSL's
  `round` (ties away from zero, like C's `roundf`, not `rint`'s ties-to-even).
* The combine and horizontal-blur kernels read `k` back through a 256-entry table of the host's own
  `float32 k / 255`. A shader built with `-ffast-math` turns `/ 255.0f` into a reciprocal multiply
  and lands on a different rounding for some `k`, which would show up as ±1 in the PNG.

### 5.3 GPU working image (`src/pipeline.mm`, `src/vae.cpp`, `src/dinov2.cpp`)

The resized `[0,1]` canvas was copied back to the host twice (a dump copy and a `vDSP_vsmsa`
`[0,1] -> [-1,1]` pass), and then **both** the VAE encoder and DINOv2 copied their own full-canvas
staging buffer out of it. At 16K that is three redundant 3-plane f32 canvases and 12.9 GB of host
memcpy. The `[-1,1]` image is now one GPU buffer produced by `kernel_scale_bias_f32`, the encoder
crops tiles straight out of it (its `[H,W] -> [Hp,Wp]` reflect pad became `kernel_reflect_pad_f32`
instead of a host buffer), and DINOv2 crops out of it in place. The sub-64-latent reflect pad that
keeps small inputs at 1:1 scale is a dispatch too.

### 5.4 Dead f32 `z_ca` (`src/dinov2.cpp`, `src/pipeline.mm`)

`run_dinov2_and_mlp_ca_batched` always stacked the whole-canvas f32 `mlp_ca` output into the
caller's buffer, and `dit.cpp` only reads it when the checkpoint is not W8A8. The shipped pack
always is, and the cross-attention GEMM consumes the int8 form plus its per-token scale, so the
stack was dead: 455 MB of host RAM at 4K, 1.82 GB at 8K, 7.7 GB at 16K. It is now skipped unless a
caller asks for the f32 form or a dump directory asks for the tap.

### 5.5 Measured

Interleaved A/B under `fornace-gpu-lock`, minimum of 2-3 runs each, against the build before 5.1:

| | 4K before | 4K 5.1 | 4K 5.2 | 4K 5.4 | 8K before | 8K 5.1 | 8K 5.4 | 16K before | 16K 5.4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wavelet` stage (ms) | 39.4 | 17.8 | 19.9 | 14.7 | 147.6 | 60.7 | 60.5 | 13390 | **219** |
| peak RSS (MB) | 4447 | 3774 | 2815 | 2815 | 12109 | 9357 | **3888** | 30616 | **10089** |

The `wavelet` row is the clearest single number: **13.4 s -> 0.22 s at 16K**, which is the paging
the old full-canvas colour fix caused. Peak RSS falls **3.0x at 16K** (30.6 GB -> 10.1 GB) and
**3.1x at 8K**, so 16K now runs entirely in RAM on a 48 GB machine.

Wall time is not tabulated across these rows: the machine's throughput drifted by up to 1.7x between
sessions during this work (the same 8K workload measured 44.3 s and 28.4 s in different sessions,
and an unchanged stage moved by 30 % between two back-to-back runs), so only measurements taken
interleaved in one session are compared. Where an A/B was run that way:

| pair | stage total | notes |
|---|---:|---|
| 4K, baseline vs 5.1 | 13075 -> 12154 ms (-7.0 %) | min of 2 interleaved runs |
| 4K, baseline vs 5.2 | 14331 -> 13555 ms (-5.4 %) | min of 2 interleaved runs |
| 8K, baseline vs 5.1 | 44809 -> 44337 ms (-1.1 %) | outside the noise floor |
| 16K, baseline vs 5.1 | 221.5 -> 199.7 s (-9.8 %) | single runs, machine drifting slower |

PNG output is **byte-identical** to the previous build at 1K, 2K, 4K, 8K and 16K (the 16K PNG is
293.6 MB and compares equal byte for byte), and the `vae_dec_rgb` intermediate dump matches bit for
bit. Three small non-multiple-of-8 inputs (400x300, 126x142, 194x240, all below the 64-latent DiT
tile so both reflect-pad paths run) are byte-identical as well.

---

## 6. Where the remaining time goes

Per-kernel `VOSR_PROFILE=all` at 4K (81 tiles), summed as `mean x calls`, on the final build:

| stage | kernel sum (ms) | share | dominant kernel | share of stage |
|---|---:|---:|---|---:|
| `dit` | 3289 | 41.6 % | `mul_mm_i8_convrot_{f16out,}_64x128` | 62.2 % |
| | | | `flash_attn_nax_d64_f16out` | 21.9 % |
| | | | row kernels (swiglu, qkv prep, rms+quant, quant) | 14.4 % |
| `vae_decode` | 2126 | 26.9 % | `vae_conv2d_tensor_3x3_96x64_f16` | 81.5 % |
| `vae_encode` | 1563 | 19.8 % | `vae_conv2d_tensor_3x3_96x64_f16` | 74.6 % |
| `dinov2` | 910 | 11.5 % | `mul_mm_i8_convrot_{f16out,}_64x128` | 59.9 % |

Achieved throughput against the documented ceilings (see section 7 of the earlier text, the
`64x128` and `96x64` shapes):

| work | FLOPs at 4K | measured time | achieved | documented ceiling |
|---|---:|---:|---:|---:|
| DiT INT8 ConvRot GEMMs | 197 TFLOP | 2046 ms | **96.3 TF/s** | 89 TF/s measured on `qkv` alone |
| DiT FP16 flash attention | 37.6 TFLOP | 719 ms | **52.3 TF/s** | 61 TF/s FP16 tensor peak |
| VAE decode 3x3 tensor conv | 86.4 TFLOP | 1732 ms | **49.9 TF/s** | 48-56 TF/s |
| VAE encode 3x3 tensor conv | 45.2 TFLOP | 1166 ms | **38.8 TF/s** | 48-56 TF/s |
| whole pipeline | ~409 TFLOP | 7910 ms | 51.7 TF/s | |

That is the reason the remaining wins are architectural rather than kernel-level: the dominant GEMM
family is at or above the best measured single-GEMM rate, and attention is at 86 % of the FP16
tensor ceiling. Three items are still visibly below their ceiling and are the next kernel work:

1. **`vae_mid_attn`** was 12.5 TF/s (167 ms in decode, 195 ms in encode; 7.9 / 12.4 % of their
   stages). Done in 6.1: a 128-wide key block plus an 8-way split-KV with an FP32 LSE merge takes
   the kernel to **19.6 TF/s in the pipeline (1.58x decode, 1.64x encode)**. The 40 TF/s target was
   not reached and the reason is now measured: the kernel is latency bound, not tensor bound, and
   concurrency is what it lacks (6.1).
2. **The DiT row kernels** (473 ms, 14.4 % of the stage) are at 542 GB/s on a 546 GB/s part, so
   they can only be removed, not tuned: `swiglu_quantize` would fold into the `w12` GEMM epilogue
   if the packed `w12` rows were interleaved as `[g0..g63, u0..u63, ...]` so a 64x128 tile holds
   both halves of the gate, and `quantize_i8` of the attention output would fold into the
   flash-attention epilogue.
3. **`vae_encode` 3x3 tensor conv at 38.8 TF/s** versus 49.9 in the decoder, on the same kernel.
   The encoder's early stages run at 512x512 with `IC = 96` and `OC = 96`, i.e. `K = 96*9 = 864`
   with only one output-channel tile, so `ceil(OC/TM) = 1` and the grid has no second dimension to
   fill a wave with.

### 6.1 Mid-block attention: the key block is 128 and the key range is split 8 ways

`kernel_vae_mid_attn` runs one head of `d = 384` over the `64x64 = 4096` latent positions of a tile,
i.e. 25.8 GFLOP per call, and it was the one kernel an entire class below its ceiling (12.5 TF/s
against 52 TF/s for the DiT's flash attention). Two things were wrong with it, both measured with an
isolated in-process bench that alternates the variants inside one command stream (so drift hits every
arm equally; the absolute milliseconds move by up to 1.7x between sessions, the ratios do not):

| variant, N = 4096, C = 384 | kernel | merge | total | vs shipped |
|---|---:|---:|---:|---:|
| `BK = 64`, 128 threadgroups (shipped) | 3.602 ms | | 3.602 ms | 1.00x |
| `BK = 64`, split 2 | 3.356 | 0.036 | 3.392 | 1.06x |
| `BK = 64`, split 4 | 3.156 | 0.050 | 3.206 | 1.12x |
| `BK = 64`, split 8 | 2.946 | 0.112 | 3.058 | 1.18x |
| `BK = 128`, no split | 2.499 | | 2.499 | 1.44x |
| `BK = 128`, split 4 | 2.244 | 0.050 | 2.294 | 1.57x |
| **`BK = 128`, split 8** | **2.118** | **0.112** | **2.230** | **1.62x** |
| `BK = 128`, split 16 | 2.296 | 0.240 | 2.536 | 1.42x |

**Why the key block matters.** The kernel pays a fixed cost per key block that is not proportional
to the keys: one F32 score staging through threadgroup memory, three threadgroup barriers, the
384-wide PV rescale (48 registers per thread) and six accumulator round trips through the
cooperative tensor. At `BK = 64` those 64 blocks are a third of the call. `BK = 128` halves the
block count and is the widest block that still fits `sp` (F32, 16 KB) and `sph` (F16, 8 KB) inside
the 32 KB threadgroup limit, which is why 192 and 256 are not available with an F32 score tile.

**Why the split matters, and why it is not wave quantization.** The kernel is latency bound: a
single threadgroup of 256 threads runs at 160 GF/s, only 10 % of one core's tensor rate, because
per key block it chains `op_s` into a barrier into a scalar softmax into a barrier into six
dependent P*V matmuls. Measured concurrency: 1, 2, 4, 8, 20, 40, 64 threadgroups all take the same
1.26 ms (so the machine runs at least 64 of them at once and each is stalled most of the time), and
80 threadgroups take 2.26 ms. Adding threadgroups up to that point is free, and 128 already sits
past it, so the fix is to give every core *more* independent threadgroups to interleave, not fewer:
splitting the key range 8 ways takes the launch from 128 to 1024 threadgroups, each 4 key blocks
long. Split 16 overshoots (2048 threadgroups, the merge doubles to 0.24 ms) and is slower than 8.
The merge itself is exact in F32 (unscaled partials plus `exp2(m_s - M)` weights) and costs 3 to 5 %
of the call.

**In the pipeline** (`VOSR_PROFILE=all`, 4K, 81 tiles, per call):

| | min | mean |
|---|---:|---:|
| decode, `BK = 64` | 3.479 ms | 5.944 ms |
| decode, `BK = 128`, split 8 + merge | 1.843 + 0.156 | 3.538 + 0.215 |
| encode, `BK = 64` | 1.988 ms | 5.357 ms |
| encode, `BK = 128`, split 8 + merge | 1.163 + 0.129 | 3.061 + 0.215 |

That is 1.74x / 1.54x on the minima and 1.58x / 1.64x on the means, i.e. 19.6 TF/s. The remaining
gap to the DiT's 52 TF/s is the `d = 384` register budget: a threadgroup can only hold 32 queries
worth of output accumulator at 256 threads, so the six P*V matmuls are `32x64x128` tiles with eight
simdgroups, and every key block still walks the accumulators out of and back into the cooperative
tensor to rescale them.

**Output parity.** This is the first change in this file that is not bit identical: the online
softmax partitions 128 keys per block and each split keeps its own running max, so the F16 rounding
of `P` differs and the pipeline output moves. Measured against the previous build: 2K
(`1024 -> 2048`) **PSNR 50.44 dB, max |diff| 56, 12.7 % of samples differ, mean |diff| 0.18/255**;
512x512 **PSNR 48.24 dB, max 70, 23.0 % differ, mean 0.30/255**.

That number is the pipeline's own noise floor, not a quality loss, and the control is the reason to
believe it: **perturbing the input noise by one ULP (1.19e-7 relative) moves the output to PSNR
48.66 dB, max 69, 22.4 % of samples, mean 0.29/255** on the same 512x512 input. Any 1-ULP change
anywhere upstream of the W8A8 DiT lands in the same place, because the INT8 ConvRot activation
quantizer is a step function: an activation that sits within an ULP of a code boundary flips its
int8 code and the GEMM output jumps by a full quantization step. So the 48 to 50 dB figure measures
the discontinuity of the quantized pipeline, not the size of the attention change, and it is
smaller than the 49.11 dB the INT8 pack itself trades against FP32. `vae_enc_latent` moves by
`max 9.7e-5`, `mean 2.5e-6` (4.7e-5 relative), which is the direct, model-level statement of the
change.

### 6.2 Multi-tile batching of the VAE stages: measured, not built

The DiT runs 8 tiles per pass while the VAE encoder and decoder run one tile at a time, which is the
obvious place to look for the same batching win. It is not there, and the reason is measured rather
than argued. `kernel_vae_conv2d_tensor_3x3_96x64` at the `64x64` latent shape (the only VAE stage
whose grid is small: 256 threadgroups of 128 threads, `IC = OC = 384`) scales as:

| threadgroups | work | measured | per tile |
|---:|---|---:|---:|
| 64 x 4 (one tile) | 1 tile | 0.3401 ms | 0.3401 |
| 128 x 4 (one tile, `TN = 32`) | 1 tile | 0.3595 ms | 0.3595 |
| 256 x 4 (four tiles) | 4 tiles | 1.1845 ms | 0.2961 |
| 512 x 4 (four tiles, `TN = 32`) | 4 tiles | 1.3846 ms | 0.3462 |
| 4096 x 1 (`512x512`, `IC = 96`) | 1 tile | 1.1940 ms | |
| 8192 x 1 (`512x512`, `IC = 96`, `TN = 32`) | 1 tile | 1.2743 ms | |

So four tiles per dispatch is **1.15x** on that shape, and nothing else in the VAE changes: the
`128x128` conv already launches 1024 threadgroups (12.8 waves), the `256x256` and `512x512` ones
2048 to 4096, and splitting the work into smaller spatial tiles to fill the last wave instead
(`TN = 32`) is 5 to 17 % *slower* because the per-threadgroup efficiency loss is larger than the
tail. The `64x64` group is 10 conv calls in the decoder and 9 in the encoder, 408 ms of the 4K
pipeline (5.5 %), so batching it four tiles deep would save 56 ms, **0.75 % end to end**.

That is the whole prize, and it costs a restructure of a path that streams a 16K canvas: the four
scratch planes and the nine kernels between `down_blocks.9` and `conv_out` (and their decoder twins)
would each have to address a per-tile plane. It is buildable without an ABI change (the per-tile
strides follow from `OH*OW*OC` and `PH*PW*IC`, so `threadgroup_position_in_grid.z` can be the tile
index exactly as `kernel_vae_mid_attn` now uses it for the split) but it is not built, because 0.75 %
does not buy a change to the streaming decoder. The same arithmetic says the `128x128` stage would
gain 1.5 %, which is inside the tail it already has.

### 6.3 Audited and not pursued

* **Command-buffer bubbles.** After 5.1/5.2 the pipeline is GPU-bound: at 8K the accounting shows
  27950 ms of GPU execution against 297 ms of host work and 132 ms of driver submission, i.e.
  **1.5 %**. There is nothing left to pipeline away with a persistent command buffer or ICB. What
  *is* still serial is `load` (~140 ms) and `save` (1.6 s at 8K, 6.0 s at 16K, ~3-20 % of wall),
  which run outside the stage clock; the PNG encoder is the largest remaining host-side stage at
  16K and is a compression problem, not a Metal one.
* **Session-open overhead in the in-process ABI** (`src/vosr_lib.mm`). Measured with a probe that
  calls `vosr_upscale_rgb8` three times on one session: **0.2-0.9 ms per call** outside the
  pipeline (the RGB8 -> planar f32 conversion, and the output `malloc` + copy). `vosr_session_open`
  is 21 ms of Metal library creation plus 119 ms of weight mapping warm, up to ~505 ms cold, and
  the first call in a fresh process adds ~55 ms of `newComputePipelineState` compilation. The
  `+540 ms` in-app figure is that session, not the conversions: `MacResultUpscalingService.swift`
  opens one session per call, so it pays the map and the cold pipeline compile every time.
* **`128x128` GEMM, tail-aware swizzle, `BK=64/128` flash attention, `128x64` tensor conv, vImage
  and vDSP bounces** remain rejected as documented earlier in this file; the measured rates above
  are the hardware-bound verification that those shapes are not the constraint.
* **Every remaining kernel above 1 % of GPU time at 4K**, after 6.1, audited against what could
  still be removed, fused or retuned (4K `VOSR_PROFILE=all` sum, 7540 ms of stage wall):
  `mul_mm_i8_convrot_*` 2293 ms (30.4 %) is at 96.3 TF/s against a 121-124 TOPS bare peak and above
  the 89 TF/s a free-standing `qkv` GEMM measures; `vae_conv2d_tensor_3x3_96x64` 2898 ms (38.4 %) is
  at 42-50 TF/s against a 48-56 TF/s measured shape ceiling; `flash_attn_nax_d64` 905 ms (12.0 %) is
  at 52.3 TF/s of 61. The rest is either small or already at a wall: the DiT row kernels 473 ms
  (6.3 %) run at 542 GB/s on a 546 GB/s part so they can only be *removed*, which needs the packed
  `w12` rows re-interleaved in the checkpoint (a model re-pack, not a kernel change, and bit exact
  if it were done); `kernel_vae_norm_pad_cl_f16_96` 170 ms (2.3 %) is at 541-558 GB/s, i.e. DRAM
  bound, and removing it means folding the RMSNorm2D reduction into the producing conv's epilogue,
  which changes its reduction tree; `vae_mid_attn` 362 ms is done in 6.1. The elementwise tail is
  now 1.6 % in total (`poly2` 22 ms, `up2x` 25 ms, `norm_pad` 192/384 47 ms, the 1x1 convs 43 ms,
  `tile_accumulate`/`tile_normalize` 3 ms), and each of those is a single pass over a plane at
  500 GB/s or a tensor op whose fusion target is the kernel that already runs at the DRAM floor.

---

## 7. Measured Negative Results (Tested & Reverted)

1. **`kernel_mul_mm_i8_convrot_128x128` (`TM=128, TN=128, NSG=8`)**: Measured 0.53x-0.86x the speed of `64x128` across all DiT/DINOv2 shapes (`89 -> 68 TF/s` on `qkv`). A 256-thread group occupies a full GPU core on M5 Max, preventing two 128-thread groups from co-residing and overlapping waves.
2. **Tail-aware `convrot_swizzle` for `nM % 8 != 0` (`rows = B * 1025` in DINOv2)**: Measured 3.5% slower over 13 shapes because DINOv2 weights (3-7 MB) already fit in the 48 MB SLC cache between activation panels.
3. **Larger FlashAttention tiles (`BK = 64/128`, `BQ = 128`)**: Measured 4.4% slower due to register pressure from larger score/probability fragments.
4. **3x3 Tensor Conv `128x64` vs `96x64` and Grid Swizzling**: `96x64` beats `128x64` on every VAE shape (including `OC = 384` where both divide evenly), and spatial/channel grid swizzling on `conv2d_tensor_3x3` measured neutral (0.97-1.00x) because the kernel is tensor-pipe bound, not input-cache bound.
5. **`vImage` + `vDSP` for `u8 <-> f32` image load**: Measured 2.8x slower than the single-pass vectorized loop (`12.9 vs 4.6 ms` at 4K) due to multiple streaming passes.
6. **`TN = 32` tensor conv for the small latent stages** (isolated bench): 1.06x *slower* at the `64x64` latent shape (`0.3595` vs `0.3401` ms), 1.17x slower at 4x the work and 1.07x slower on `512x512`, because the per-threadgroup efficiency loss from halving the spatial tile is larger than the last-wave tail it removes. `96x64` stays the shape for every VAE conv.
7. **Mid-attention threadgroup shapes on the way to 6.1** (isolated bench, ratios within one process): 512 threads with a 64-query tile is 1.37x slower than the shipped shape (`3.287` vs `2.398` ms at `BK = 64`), because a second simdgroup-scope resident threadgroup hides more stall than the wider group removes; 16 queries on 128 threads (2x the threadgroups, half the work each) is 1.58x slower; `BK = 32` is 1.58x slower; `BK = 192` and `BK = 256` do not build (an F32 score tile plus an F16 P tile exceeds the 32 KB threadgroup limit, `MTLDevice.maxThreadgroupMemoryLength` is 32768 on this part); a 16-way split is 1.14x slower than 8-way.

## 7. LightTAE (taew2_1_v2) VAE: replacing the Qwen-Image 2D VAE encoder and decoder

The full Qwen-Image 2D VAE is a 384-channel encoder/decoder with a mid-block attention.  LightTAE
(`lighttaew2_1_v2.safetensors`, Apache-2.0, 128 tensors, 11.3 M parameters, 43.2 MB FP32) is a
TAEHV tiny autoencoder for the same 8x spatial, 16-channel Wan 2.1 latent, and both halves are now
native Metal 4.1 paths selected by the checkpoint (`lighttae.*` tensors), sharing the tile grid,
the gaussian blend and the streaming band sink of the full VAE.

### 7.1 The T = 1 plan (bit-exact against `taehv.py`)

VOSR decodes one latent, so every temporal construct collapses.  Each step below was verified
against `TAEHV.decode_video` / `encode_video` in FP32 on the real 1024 px VOSR dump
(`max_abs_diff` of the whole decode: **0.0**; encode: **2.6e-6**, from the one folded pool):

| step | what it saves |
| --- | --- |
| mem-block `conv.0` at T = 1 reads the first `n_in` of its packed `2 n_in` input rows (`KArgsVaeConv2d.w_row`) | halves that convolution's FLOPs (12 of the graph's mem-block conv.0s run at T = 1) |
| encoder TPool over four identical frames is folded to one 64 -> 64 matrix at pack time | one 1x1 conv instead of two taps |
| encoder TPool over the two frames that differ runs as one 128 -> 64 conv on the frame pair | one dispatch instead of two plus an accumulator |
| decoder TGrow(128, 2) writes its two frames as two 1x1 dispatches of 128 output rows, straight into the frame planes | no 256-channel output plane and no channel-split kernel |
| `frames_to_trim = 3` keeps only frame 3 of the decoder's four, which is `W[64:128]` of frame 1 | the full-resolution stage runs one frame: the 512 px `conv 64 -> 64` and `conv 64 -> 3` instead of four frames |
| decoder input applies `z * std + mean` and `Clamp(x) = tanh(x / 3) * 3` inside the pad kernel | one elementwise pass less |
| decoder output maps `[0,1]` to `[-1,1]` in the tensor-op epilogue (`out_scale = 2`, `out_shift = -1`) | one elementwise pass less |

Rejected: `decoder_time_upscale = (False, False, False)`, which drops the temporal structure the
checkpoint was trained with (27.85 dB against the full VAE decode against 34.47 dB for the plan
above; measured before this port, on the same dump).

### 7.2 Numerical parity (Metal 4.1 vs PyTorch FP32, real VOSR tensors)

A `--vae-tile-size 0` run dumps what it consumed and produced, so both halves are compared on the
pipeline's own data (`scripts/`-independent reference in
`/Users/ffrappo/works/scratch/lightvae-eval/native/`):

| tensor | PSNR vs PyTorch FP32 | worst \|diff\| |
| --- | --- | --- |
| `vae_enc_latent` (LightTAE encoder, z units) | **74.70 dB** | 3.5e-2 (peak 5.77) |
| `vae_dec_rgb` (LightTAE decoder, `[-1,1]` planes) | **64.35 dB** | 6.0e-3 |
| `vae_dec_rgb` against the F16-weight/F16-plane PyTorch analogue | 65.66 dB | 5.4e-3 |

The 50 dB bar is passed with 14 dB of margin on the decoder; what remains is the F16 storage of the
inter-layer planes (65.03 dB on its own) and the F16 weights (68.73 dB on their own).

### 7.3 Speed and quality (M5 Max, GPU lock, `--warmup` second pass)

| checkpoint | VAE encode | VAE decode | stage total | wall | file |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024x1024, 512 px tiles (9 tiles) | | | | | |
| `vosr2_w8a8_convrot` (full VAE) | 138.4 | 221.3 | 797.0 | 826.8 | 1792.5 MB |
| `..._lighttae_dec` (full encoder + LightTAE decoder) | 137.9 | **64.1** | 644.4 | 679.3 | 1761.6 MB |
| `..._lighttae_both` (LightTAE both halves) | **39.7** | **62.7** | 541.4 | 572.2 | 1726.0 MB |
| 4096x4096, 512 px tiles (81 tiles) | | | | | |
| `vosr2_w8a8_convrot` (full VAE) | 1253.9 | 2320.1 | 7737.3 | 8129.2 | |
| `..._lighttae_dec` | 1409.4 | **639.5** | 6341.0 | 6737.6 | |
| `..._lighttae_both` | **359.8** | **650.1** | 5372.2 | 5773.7 | |

Against the full VAE that is **3.5x on the decoder** (3.6x at 4K) and **3.5x on the encoder**.  Against the
decoded baseline (final 8-bit output, 1024 px): `lighttae_dec` 35.22 dB PSNR / 0.9688 SSIM /
1.69 MAE per 255, `lighttae_both` 34.44 dB / 0.9659 / 1.82 (they differ from each other by 41.72 dB).
The 512 px tile grid and one 1024 px tile agree to 55.30 dB / 0.17 MAE, i.e. the gaussian blend and
nothing else: the mem-block state is per tile and never crosses a tile boundary.
Labelled 2x crops of the three outputs:
`/Users/ffrappo/works/scratch/lightvae-eval/e2e/compare-vosr-metal-e2e.png`.

The per-dispatch profile (`VOSR_PROFILE=all`, 1024 px, 9 tiles) sums to 88.3 ms of kernel time in
`vae_decode` and 79.8 ms in `vae_encode`, of which the 3x3 tensor convs are 71.6 / 61.7 ms and the
plane pads, the 2x upsample, the two-plane concat and the stride-2 gather are 9.9 / 8.5 ms.  The
plan's own arithmetic at 512 px tiles is 246.7 GFLOP per tile for the decoder and 127 GFLOP per
tile for the encoder, i.e. 33.9 TF/s and 14.4 TF/s against the 48-56 TF/s this GPU measures on the
3x3 tensor shape (section 6).  The decoder sits at two thirds of that ceiling because the deep
stages dispatch 256-1024 threadgroup grids serially inside one tile; the encoder is lower because
its 64-channel 3x3 convs are the small-K shapes.  Both would move with stage-major (all tiles at
once) dispatch, which is the next architectural step, not a kernel step.
