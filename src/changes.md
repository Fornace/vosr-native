# src/ host audit (VAE + pipeline), 2026-10-26

Scope: `src/vae.cpp`, `src/pipeline.mm`, `src/gpu.h`, `src/gpu.mm` (host side of the Qwen-Image 2D
VAE path and the image IO around it). Shader work is in `shaders/changes.md` (Subagent A); the
DiT/DINOv2 work is in `src/dit.cpp` and `src/dinov2.cpp` (Subagent C).

Targets of the audit, as briefed: per tile `vae_encode` 42.4 ms and `vae_decode` 56.3 ms
(10.2 s of 24 s at 4K), 192 `commit_and_wait` calls, the mid-block attention, the 3x3 tensor conv
tile choice, and PNG save time.

## Measurement instrument

The Mac was shared with two other agents benchmarking the same GPU, which moves stage times by up
to 3x. Everything quoted here was measured under the exclusive GPU lock
(`fornace-gpu-lock` / `gpu_lock_run`) as *interleaved A/B pairs in the same window*, reported as the
median of the per-rep ratio (and, where stated, the minimum over reps). Two extra instruments:

* `VOSR_PROFILE=<substr>[,<substr>]|all` (in `src/gpu.mm`, unset = no behaviour change): splits the
  command buffer only around matching dispatches and books `commandBuffer.GPUStartTime/GPUEndTime`
  against them.
* a temporary `VOSR_VAE_GPUMS=1` probe that sums `last_gpu_ms()` over the commits of each VAE stage,
  i.e. stage GPU time without host stalls. Used to decide whether host work was worth touching at
  all; not kept in the tree.

## Finding 1: the VAE stages are 97-98% GPU kernel time (host batching is not the bottleneck)

`--warmup` pass on the 2048x2048 case, GPU lock held, 25 tiles:

| stage | GPU ms (sum of commit spans) | stage wall ms | GPU share |
|---|---|---|---|
| `vae_encode` | 1226 / 1200 | 1253 / 1223 | 97-98% |
| `vae_decode` | 2097 / 1734 | 2156 / 2526 | 69-97% |
| `save` | (host) | 160-174 | 0% |

So the host side of the VAE (tile crop, dispatch encoding, command buffer batching, blend setup) is
2-3% of the stage. The per-tile `commit_and_wait` concern in the brief was already addressed before
this audit: `encode_tiled`/`decode_tiled` batch 8 tiles per command buffer, so the 96 tile 4K run
waits about 12 times per stage, not 96. Removing those waits cannot move the stage by more than the
~2% host share, and the CPU-side dispatch encoding for 8 tiles is under a millisecond. Host
micro-optimisation in `vae.cpp` is therefore not where the 10.2 s lives; the cost is kernel time
(`shaders/changes.md`, findings 1-3: 3x3 tensor conv at 16-24 TF/s, `conv2d_small_oc` at
0.34 TMAC/s, mid attention).

Two structural notes for whoever tunes the tile grid:

* at 4K (latent 632x424, 512 px tile, 64 px overlap) the grid is 12x8 = 96 tiles = 393K latent
  pixels against a 268K pixel canvas, i.e. 47% redundant work. `--vae-tile-overlap 32` gives
  11x7 = 77 tiles (-20% VAE, -13% DiT) and was already measured at 46.35/48.46 dB against the
  96-tile output (`build/test_ref/tile_overlap_77_vs_96.json`). It is a product decision, so the
  default is untouched.
* `vae_encode` also pays one 3*H*W f32 host copy of the working image (206 MB at 4K, ~30 ms) because
  `run_vae_encode_tiled` takes the image as a host pointer and re-copies it into its scratch. That
  is inside the 2-3% host share above.

## Change 1 (`src/vae.cpp`): non-square untiled decode was broken

`decode_tile` took a single `lt` and used it for both tile dimensions (`int h = lt, wd = lt;`), while
`run_vae_decode_tiled` computes `tile_lh` and `tile_lw` independently. For the tiled path both are
`lt`, so nothing showed; for `--vae-tile-size 0` on a non-square image the decoder read the tile as a
square and produced garbage.

Measured on a 1024x512 input (latent 128x64), `vae_dec_rgb` untiled against the 512 px tiled run:

| | rel-L2 vs tiled |
|---|---|
| before | 1.133 (garbage) |
| after | 4.75e-02 |

The 1024x1024 square control gives 4.24e-02 for the same comparison, so the rectangle now behaves
like the square case; the remaining difference is the untiled decoder's global attention context and
the absence of tile blending, not a defect. A 512x512 image is bit-identical between the default and
`--vae-tile-size 0`, and the parity taps are unchanged.

## Change 2 (`src/vae.cpp`): size-dependent dispatch for the RMSNorm+SiLU+pad kernels

The dispatched `kernel_vae_rmsnorm_silu_pad_f16` gives one simdgroup per output pixel and lets lane
`c` walk channels `c, c+32, ...`, so the 32 lanes of a warp touch channel planes a whole plane apart;
the coalesced variant `kernel_vae_rmsnorm_silu_pad_f16_coal` (added in `5438f20`, one thread per
pixel, 4 rows x 64 columns per threadgroup) makes a warp read and write 32 consecutive columns of
one plane. Their measured crossover, min of 10 dispatches over 5 interleaved rounds:

| plane | C | simdgroup | coalesced | |
|---|---|---|---|---|
| 512x512 | 96 | 5.176 ms | 1.176 ms | 4.40x |
| 256x256 | 192 | 1.369 ms | 0.564 ms | 2.43x |
| 64x64 | 384 | 0.177 ms | 0.654 ms | 0.27x |

`run_rmsnorm_pad` now picks on `H*W >= 65536`, so the 512x512 (96 ch) and 256x256 (192 ch) calls of
every res block take the coalesced form and the 128x128 / 64x64 (384 ch) calls, where a whole warp
per pixel is the win, keep the simdgroup form. Effect on the stages, interleaved A/B under the GPU
lock, median of the per-rep ratio:

| case | stage | simdgroup only | size-dependent dispatch | |
|---|---|---|---|---|
| 2048x2048 (4 reps) | `vae_encode` | 1020.5 ms | 890.1 ms | -14.5% |
| | `vae_decode` | 1759.8 | 1698.7 | -4.0% |
| 5056x3392 (2 reps) | `vae_encode` | 4293.0 ms | 3734.3 ms | -13.0% |
| | `vae_decode` | 6876.2 | 6366.4 | -7.4% |

Numerically the two kernels agree to ~1e-5 relative (F16 output rounding): `vae_enc_latent` stays at
8.766e-04 against the reference tap.

A note on measurement method, because it cost time: measuring these two kernels with the
per-dispatch profiling mode (each dispatch isolated in its own command buffer) reported 1.5 ms
instead of 5.2 ms for the simdgroup kernel, which hides the whole effect and led to a first,
wrong conclusion that coalescing was worthless. Isolated dispatches pay the full pipeline ramp and
small-grid occupancy is not reproduced. Interleaved end-to-end A/B under the GPU lock, or a tight
micro-benchmark of the two kernels, is the instrument that works.

## Change 3 (`src/pipeline.mm`): PNG writer

`CGImageDestinationAddImage(dst, img, NULL)` gave libpng no filter choice and a 32 bpp RGBA bitmap,
so it ran its adaptive filter search over a channel that is discarded. The writer now hands ImageIO a
24 bpp RGB bitmap (`kCGImageAlphaNone`) and names the row filter explicitly
(`kCGImagePropertyPNGCompressionFilter = IMAGEIO_PNG_FILTER_SUB`). Same pixels, lossless PNG,
file +6.7% (19.51 -> 20.81 MB on a 4K photo).

Head to head in one process on the same pixels (min of 5, GPU lock held):

| case | old (32 bpp, default filters) | new (24 bpp, SUB) | ratio |
|---|---|---|---|
| 2048x2048 | 331 ms | 216 ms | 1.53x |
| 5056x3392 | 1299 ms | 757 ms | 1.72x |

Filter choice on the 24 bpp input at 4K: SUB 757, AVG 810, UP 825, PAETH 862, NONE 981.

## Change 4 (`src/pipeline.mm`): the wavelet stage

* The wavelet path now decodes straight into the GPU target buffer (`g_target`, a shared
  `MTLBuffer`) and quantises to the 8-bit grid in place, instead of decoding into a host vector,
  copying it into a GPU buffer, and quantising on the way. Saves one full-image host round trip
  (206 MB each way at 4K).
* The wavelet source is the working image on the GPU itself; the `memcpy` into `g_wsrc` only happens
  on the branch that actually needs the resize.
* RGBA -> RGB packing for the writer and planar -> RGB packing for `--align nofix` use
  `vImageConvert_RGBA8888toRGB888` / `vImageConvert_Planar8toRGB888` (0.3 ms per 17 Mpx against
  17.3 ms for the scalar interleave).
* The output pixel buffer is reused across images instead of a fresh zero-filled vector per image.
* `[0,1] -> [-1,1]` for the working image is `vDSP_vsmsa` instead of a 51 M element scalar loop.

Wavelet stage, minimum over reps, GPU lock held: 15.4 -> 9.4 ms at 2K, 75.8 -> 37.4 ms at 4K.

## End to end (interleaved pairs, GPU lock held, medians of the per-rep ratio)

**The host-pipeline changes alone** (`eb2212f` vs `eb2212f` + `src/pipeline.mm` and the
`decode_tile` fix, VAE kernels identical on both sides):

| case | stage | base | + host work | paired median |
|---|---|---|---|---|
| 2048x2048 (4 reps) | `save` | 175.6 ms | 108.3 ms | 0.604 |
| | `wavelet` | 15.4 | 9.4 | 0.539 |
| | `vae_encode` | 1089.6 | 1106.5 | 1.037 (identical code, noise) |
| | `vae_decode` | 2034.3 | 1956.9 | 0.977 (identical code, noise) |
| | `wall` | 6822.8 | 6535.7 | **0.957** |
| 5056x3392 (3 reps) | `save` | 679.4 ms | 423.6 ms | 0.598 |
| | `wavelet` | 75.8 | 37.4 | 1.559 (0.49 / 1.56 / 2.51, memory-pressure outlier) |
| | `wall` | 24345 | 24496 | 1.006 |

At 2K that is -4.2% wall; at 4K the save stage loses 256 ms (-38%) but the end-to-end effect sits
inside the +-8% run-to-run spread of the DiT/VAE stages, so 4K wall is reported as unchanged for the
host work alone.

**The whole tree** (`eb2212f` vs the tree as of `d8d59bf` + this dispatch change, i.e. every agent's
work: A's kernels, C's DiT/DINOv2, the host pipeline above, and the norm dispatch choice):

| case | stage | base | current | paired median |
|---|---|---|---|---|
| 2048x2048 (4 reps) | `vae_encode` | 1020.5 ms | 890.1 ms | 0.855 |
| | `vae_decode` | 1759.8 | 1698.7 | 0.959 |
| | `wavelet` | 29.8 | 11.9 | 0.370 |
| | `save` | 188.0 | 155.2 | 0.655 |
| | `wall` | 6122.2 | 5368.0 | **0.826** |
| 5056x3392 (2 reps) | `vae_encode` | 4293.0 ms | 3734.3 ms | -13.0% |
| | `vae_decode` | 6876.2 | 6366.4 | -7.4% |
| | `wavelet` | 119.4 | 72.4 | -39.4% |
| | `save` | 1164.1 | 817.6 | -29.8% |
| | `wall` | 24369 | 21373 | **0.864** |

VAE encode + decode is 11.17 s -> 10.10 s at 4K (-9.6%); the rest of that 4K wall gain is the
pipeline and the DiT work of the other two agents.

## Negative results (measured, reverted, do not repeat)

1. **128-row tensor conv tile for `OC % 128 == 0` (i.e. 384).** Isolated profile runs suggested
   1.4-2x on the 64x64 latent grid, but that did not survive an interleaved comparison, and
   `shaders/changes.md` measures `96x64` at or above `128x64` on every shape (it also avoids the
   33% waste when `OC` is not a multiple of 128). Reverted to `use_96x64(OC) = OC % 96 == 0`.
2. **Accelerate for the u8 <-> f32 conversions.** `vImageConvert_RGBA8888toPlanar8` plus `vDSP` is
   2.8x *slower* than the plainly written loop for loading an image (12.9 vs 4.6 ms at 5056x3392),
   and a `vDSP` chain for the 8-bit grid quantisation is 2.5x slower than the single fused scalar
   loop (14.2 vs 5.6 ms at 2048x2048) because it needs eight streaming passes instead of one. Both
   reverted. `vDSP` is only kept where it replaces a genuinely worse scalar form (the
   `[0,1] -> [-1,1]` affine, and `vDSP_vfixu8`/`vDSP_vindex` in the `--align nofix` path).
3. **`vDSP_vsdiv` for `round(k) / 255`** is not correctly rounded and shifted every 8-bit grid value
   by up to 1 ulp. The grid path uses the scalar division, the nofix path a correctly rounded
   table.

4. **Skipping the identity resample at `upscale 1`.** A PIL-bicubic resample at 1:1 maps output
   pixel `p` onto source pixel `p`, so the 16-tap kernel collapses to `[0, 0, 1, 0]`. Measured with
   the min of 5 alternating runs at 5056x3392: `resize` 112.5 -> 92.1 ms, but `wavelet`
   76.1 -> 107.0 ms, because the wavelet stage then has to upload the 206 MB working image that
   the resample used to leave resident on the GPU. Net 188.6 -> 199.1 ms, so reverted. An earlier
   comparison over 3 pairs claimed 544.7 -> 279.5 ms for this change; that was contention noise
   from other work on the machine, not the change (the same window had the base binary's `save`
   at 962 ms against its usual 705 ms).
5. **A 256-entry table for `(float)k / 255.0f` in the image load.** In a hot micro-benchmark at
   5056x3392 the division costs 77.8 ms against 10.2 ms for the table, but the real pass is a
   206 MB `assign`, 206 MB of writes and 68 MB of reads, so it is memory bound: over repeated
   in-app runs the division gives 25.4 / 10.4 / 27.1 / 52.7 ms and the table 32.5 / 22.7 ms,
   indistinguishable, and both are inside the `resize` stage's 112 ms min. Reverted. Same lesson
   as the norm kernel: a hot-buffer micro-benchmark does not reproduce a cold, page-faulting pass.

## Not done, and why

* `kernel_vae_conv2d_small_oc` (decoder `conv_out` 96->3 and encoder `conv_in` 3->96) costs
  2.2 ms/tile at 512^2 for 0.68 GMAC. A tensor-unit formulation wastes 5x on `OC = 3`, and the
  1x1 tap decomposition pays nine accumulator round trips; the fix is a dedicated kernel with the
  taps in registers, which is shader work (Subagent A has it queued in `shaders/changes.md`).
* `kernel_tile_normalize` still runs with grid `(C,1,1)` and 256 threads for the whole canvas
  (~0.44 ms per 512^2-equivalent, ~29 ms per stage at 4K, twice per image).
* The 47% tile over-coverage at 4K is a product decision (`--vae-tile-overlap`), not a defect.

## Verification

* `scripts/bench_and_verify.py --only parity` (W8A8 and FP16), final tree: all taps pass,
  `lq_rgb` exact, `vae_enc_latent` 8.766e-04, `vae_dec_rgb` 1.031e-02 (48.23 dB PSNR) and
  8.501e-04 (69.90 dB), and the `--align nofix` PNG is pixel-identical to
  `round(clip((vae_dec+1)/2)*255)`.
* 512x512 with `--vae-tile-size 0` is bit-identical to the default single-tile run.
* 1024x512 with `--vae-tile-size 0` (the fixed path) sits at 4.75e-02 rel-L2 against the tiled run,
  the same order as the 1024x1024 square control (4.24e-02), and no longer at 1.13.
