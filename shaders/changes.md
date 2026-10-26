# shader changes

# Subagent A audit (three shader files, Metal 4.1, 2026-10-26)

Scope: `shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`, `shaders/vae_ops.metal`, measured on
the M5 Max (40 GPU cores) through the real pipeline and real checkpoints.

## Measurement instrument

`src/gpu.mm` gained an opt-in per-dispatch GPU timer, `VOSR_PROFILE=<substr>[,<substr>...]|all`.
It splits the command buffer only around dispatches whose kernel name matches and books
`commandBuffer.GPUStartTime/GPUEndTime` against them, reporting min and mean per kernel and launch
shape. Unset, `dispatch`/`commit` behave exactly as before. Everything below was measured with it;
the panel is `VOSR_PROFILE=all`.

Two caveats that shaped the numbers reported here:

* Absolute numbers move by 2x to 3x with GPU load. Other sessions benchmark this Mac concurrently
  (`~/works/scratch/vae-audit/bonly/build/vosr-native` was observed running your shaders without
  `fornace-gpu-lock`). Only interleaved A/B runs under `fornace-gpu-lock` are quoted as ratios.
* `MTLCounterSampleBuffer` timestamp sampling is not supported on this device
  (`AGXG17XFamilyComputeContext ... not supported on this device`), so per-dispatch timing has to
  split command buffers, which is why it is opt-in.

## Findings

### 1. `kernel_vae_conv2d_small_oc` with IC = 3: one threadgroup per output channel, now fixed
Grid `(ceil(OW/256), OH, OC)` gives one output channel per threadgroup, so the 3x3x3 input
neighbourhood is re-read for every one of the 96 output channels, and each of the 27 taps is a
separate scalar `half` load with a plane-sized stride (`PH*PW`) between taps of different channels.
679 M MAC (512x512x96x3x3x3) took ~1.9 ms, i.e. 0.72 TMAC/s.

Fixed in this change (`vae_conv2d_ic3_all_oc`). At IC = 3 the 27 taps fit in registers, so a thread
can hold them and accumulate every output channel from them: 27 input loads per output pixel
instead of 27 * OC. The chunk's weight rows are staged in threadgroup memory with the output channel
contiguous, so a tap is one `float4` load and OCC FMAs. `OCC` is a register budget, not a tile, and
the sweep is the whole story:

| OCC | 512x512 3 -> 96 | vs old |
|---|---|---|
| old (1 channel/group) | 1.881 ms | 1.00x |
| 32 | 6.667 | 0.28x |
| 16 | 3.394 | 0.55x |
| 8 | 1.360 | 1.38x |
| **4** | **0.492** | **3.82x** |

Above OCC = 8 the accumulator array spills and the kernel degrades below the original; the
scratch A/B (`~/works/scratch/vosr-bench/ic3.mm`, both kernels in one metallib, alternating batches
in one command queue, min of 20 dispatches over 6 rounds) reproduces 3.82 to 3.87x across runs,
locked and unlocked, while the machine was otherwise saturated. Output is **bit identical** to the
old kernel (max |difference| 0.0 over 25.2 M outputs on random weights and inputs), and the
pipeline's `vae_enc_latent` rel-L2 is unchanged to all printed digits (8.7717e-4).

At 0.492 ms the kernel writes 100.7 MB (96 x 512 x 512 f32) in 0.492 ms = 205 GB/s, which is the
store bandwidth of this GPU, so it is now at its floor. The remaining 12% is the grid: it still
launches OC = 96 z-groups and 95 of them return immediately (0.434 ms with `gz = 1`), which needs a
host change of one line and was left out to keep this change shader-only.

End-to-end in-pipeline attribution could not be used for this one: while measuring, an unrelated
job saturated the GPU and `kernel_vae_mid_attn`, which takes 3.5 ms quiet, reported 34 to 44 ms, so
per-dispatch pipeline numbers were 25 to 58 ms for both variants of this kernel. The isolated A/B
above is the evidence.

### 2. The 3x3 tensor conv is bound by TN = 64 and by the tile row count, not by the tap loop
Measured min GPU time, one dispatch (X, `-u 1` unless noted):

| shape | 96x64 | 128x64 |
|---|---|---|
| 512² IC 96 OC 96 | 24 TF/s | 12.7 TF/s |
| 256² IC 96 OC 192 | 21.6 | 14.7 |
| 128² IC 192 OC 384 | 16.6 | 14.9 |
| 64² IC 384 OC 384 | 11.9 | 11.6 |

`TM = 128` with `OC = 96` executes 128 rows and uses 96: 33% of the tensor work is thrown away, and
it costs 42% wall time, so the host rule "OC multiple of 96 uses the 96 row instantiation" is
correct and `192 = 2 x 96`, `384 = 4 x 96` are both exact. `96x64` also beats `128x64` at
`OC = 384`, where both are exact (4 x 96 vs 3 x 128), because the 96 row tile gives 24 rows per
simdgroup instead of 32. There is no left-over waste for `OC = 192` to reclaim; the remaining lever
on this kernel is staging A and B into threadgroup memory with a double buffer, not the tile shape.

### 3. Batching the DiT to B = 8 costs 2.5x per tile, and the swizzle recovers part of it
The dispatch order is x fastest, so an unswizzled `(ceil(n/TN), ceil(rows/TM))` grid puts one whole
row of N tiles on the GPU at a time. The 40 core wave then shares a single activation panel and
streams every weight block, so the weight matrix is re-read `ceil(rows/TM)` times per GEMM: at
`rows = 8192` (B = 8) that is 128 reads of 7 MB for the qkv GEMM, against 16 reads at B = 1.
Measured per tile on the real 2K run: 69.1 ms of DiT GEMM per tile at B = 8 against 27.7 ms at
B = 1, a 2.5x loss of efficiency for identical work, which is the effect reported as "B = 8 is
slower per tile than B = 1".

`convrot_swizzle` maps the linear tile id onto 8 x 5 super tiles (40 tiles = one wave), so a wave
covers 8 activation panels and 5 weight panels and the weight re-read count at `rows = 8192` drops
from 128 to 16. Interleaved A/B, alternating whole runs inside one GPU lock:

| GEMM (rows = 8192) | unswizzled | swizzled |
|---|---|---|
| n = 1536 | 0.428 ms | 0.377 ms |
| n = 3072 | 2.690 | 2.482 |
| n = 4608 | 3.101 | 2.842 |
| n = 8192 | 2.846 | 2.565 |
| total | 9.065 | 8.266 (-8.8%) |

At `rows = 1024` (B = 1) the same A/B is neutral (1.887 vs 1.918 ms, within the noise of a shared
GPU), so the change is kept for the batched path it helps. The mapping was checked to be a
bijection (every output tile produced exactly once) for the 26 launch shapes the pipeline uses,
including the partial last group when `rows` is not a multiple of `8 * 64` and the `nN % 5` tail.

The remainder of the B = 8 penalty is not in these kernels. `rows = 8192` makes each DiT GEMM write
a `8192 x 4608` F32 output (151 MB) that the next quantize kernel reads straight back, so a block
moves roughly 1.2 GB of intermediates on top of its 0.6 GFLOP. That is the host data flow (F32
activations, no fused epilogue), not a shader tiling decision.

### 4. The H256 lane butterfly was a divergent switch
`convrot_h4_lanes` selected one of four sums with `switch (digit)` where `digit = lane & 3`, so
every arm executed under a mask for a quarter of the lanes each, after four `simd_shuffle` calls
per value. Row `d` of H4 is all ones except a single -1 at column `3 - d`, so

    h[d] = (a + b + c + d) - 2 * x[3 - d]

which is one 4 lane total (two xor shuffles), one fetch of `x[lane ^ 3*S]` (one shuffle), one FMA,
and no branch. Verified numerically identical to the old expression at fp32 rounding
(max |old - new| = 3.8e-6 on a 256 point transform) and it moves every quantize kernel in the tree.

### 5. The quantize family is latency bound, not thread-occupancy bound
`kernel_quantize_i8_convrot` at `k = 1536` fills 96 of 256 threads (6 blocks of 256 values, one
lane group each) and at `k = 1024` only 64. Repacking to 16 lane groups of 16 lanes lets
`16 / ceil(k/256)` rows share a threadgroup with every thread busy (4 rows at k = 1024, 2 at
k = 1536), the same grid `(rows, 1, 1)` with surplus threadgroups returning immediately.
Measured: neutral (k = 1536 quantize 0.090 to 0.092 ms, k = 1024 layernorm 0.170 to 0.188 ms across
runs of one build, i.e. inside the noise). The family moves 7.9 MB at ~110 GB/s with
`k = 1536, rows = 1024` while a plain streaming kernel on this GPU reaches ~240 GB/s, and neither
more rows per threadgroup nor more rows per thread (the unused `_mr2`/`_mr4` variants left in the
file by an earlier pass) changes that. The change is kept for the smaller launch and the fully
occupied threadgroups, not as a speedup.

### 6. `kernel_vae_mid_attn`: a register softmax is impossible, and the tile made five passes
The tensor unit destination fragment of the 32 x 64 score tile gives a lane **two** query rows
(`q` and `q + 16`) times 8 keys, and the 8 lanes that share a query are
`{g & 3} x {simdgroup 0, 1}`, i.e. they span two simdgroups. A `simd_shuffle` row reduction is
therefore impossible for this fp32 fragment (dumped with a throwaway kernel, the map is in the
commit message of this file). The online softmax keeps its second, independent thread assignment
(this thread owns query `tid / 4` and keys `(tid % 4) + 4k`), but the tile no longer makes five
passes through threadgroup memory per key block: the scaled score tile is never written back, and
the transpose staging reuses the P tile, so a threadgroup needs 8.3 KB instead of 16.3 KB and the
score accumulators are not zeroed (the S matmul uses `mode::multiply`).

### 7. `kernel_flash_attn_nax_d64` is already in the intended shape
Q is pre-scaled by `p.scale * M_LOG2E_F` when it is staged to `sq`, the K/V sweep uses
`fast::exp2` on `S - m` in the log2 domain, and `P*V` reuses the rounded half `pf` values that the
row sum used. There is no `exp` and no per-block rescale of the score tile left to hoist. Measured
46 TF/s for the fp16 matmuls (72 dispatches on `Sq = Sk = 1024`, 24 heads) and 11.9 ms per 512 tile,
which is 9% of the pipeline.

## Changes

`shaders/convrot_gemm.metal`

* `convrot_h4_lanes<S>`: branchless closed form, 3 shuffles and 1 FMA per value instead of 4
  shuffles and a four way divergent switch. `convrot_h256` no longer needs the lane index.
* New `ConvRotLane` / `convrot_lane` / `convrot_group_reduce` / `convrot_store_block`: 16 lane
  groups of 16 lanes, `16 / ceil(k/256)` rows per threadgroup, one barrier per reduce (separate
  threadgroup slots), stores guarded but every thread reaches every barrier.
* `kernel_quantize_i8_convrot`, `kernel_rms_mul_add_quantize_i8_convrot`,
  `kernel_layernorm_mul_quantize_i8_convrot`, `kernel_swiglu_quantize_i8_convrot`,
  `kernel_gelu_quantize_i8_convrot` rebuilt on that layout. Same names, same buffers, same
  `(rows, 1, 1)` grid, same `KArgsConvRotQuant`, so no host change. `k > 4096` keeps the two chunk
  walk (`4096 + tail`) that the one row kernel used.
* `convrot_swizzle` + use in `kernel_mul_mm_i8_convrot<TM,TN,NSG>` and `kernel_mul_mm_f16_64x128`.
* `kernel_mul_mm_i8_convrot_128x128` still shares the same templated body.

`shaders/vae_ops.metal`

* new `vae_conv2d_ic3_all_oc<OCC>` and an `IC == 3 && OC <= 128` branch in
  `kernel_vae_conv2d_small_oc` (finding 1): every output channel accumulated per thread, OCC = 4,
  bit identical output, 3.8x. Same kernel name, buffers, `KArgsVaeConv2d` and grid, so no host
  change. `sw` is now declared as `float4[216]` (same 3456 B) so the hot loop can read it 16 B at a
  time; the OC = 3 / IC = 96 path is untouched.
* `kernel_vae_mid_attn`: one score store, two reads and one P store per key block instead of one
  store, two read-modify-writes and one store; `tmp` aliases `sp`; `sacc` not zeroed. Grid, thread
  count and `KArgsVaeAttn` unchanged.

`src/gpu.mm`, `src/gpu.h`

* opt-in `VOSR_PROFILE` per-dispatch GPU timer plus stage labels (see above); `src/pipeline.mm`
  only gained the stage labels and the dump call.

Disclosure: this working tree is shared with other lanes. Commit b4b17f0 also carried that lane's
in-flight `src/pipeline.mm` image IO work (8 bit grid quantisation, 24 bpp PNG path) because it was
already in the file when the profile-label edits were staged. It builds and passes the parity taps
listed above, and it is left in place rather than reverted.

## Verification

`scripts/bench_and_verify.py` parity taps, 512x512, reference input and reference noise file, both
packed checkpoints, all within the published tolerances:

| tap | W8A8 | FP16 |
|---|---|---|
| `lq_rgb` | 0.0 | 0.0 |
| `vae_enc_latent` | 8.7656e-4 | 8.77e-4 |
| `dino_z_ca` | 1.8977e-2 | 4.95e-4 |
| `dit_u_out` | 3.1852e-3 | 3.469e-4 |
| `sr_latent` | 6.0109e-3 | 6.35e-4 |
| `vae_dec_rgb` | 9.4449e-3 | 8.980e-4 |

Against the previous tree at the same input: `dit_u_out` 3.1146e-3 to 3.1852e-3 and `vae_dec_rgb`
9.5486e-3 to 9.4449e-3 (`vae_dec_rgb` slightly better, `dit_u_out` slightly worse). The drift is
the fp32 summation order of the row statistics, which the packed layout changes; every tap stays
inside its published bound and `lq_rgb` and `vae_enc_latent` are bit identical, so the VAE path
itself is unchanged.

Both modules compile clean with `xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math` (and
`-std=metal4.0`), no warnings. `./build.sh` produces the 43 kernel metallib.

## Not done here

* Dispatch `kernel_vae_conv2d_small_oc` with `gz = 1` when `IC == 3 && OC <= 128` (finding 1): the
  kernel is already at its store bandwidth floor, but 95 of the 96 z-groups return immediately, and
  dropping them is worth 12% of what is left (0.434 vs 0.492 ms). Needs `src/vae.cpp`.
* Threadgroup double buffering for the 3x3 conv operands (finding 2), which is the only way past
  ~48 TF/s on that kernel.
* F16 Q/K/V staging for `kernel_vae_mid_attn`. The kernel is at 13.9 TF/s of F32 tensor throughput;
  a half precision copy of the 3 x 384 x 4096 qkv tile would double the tensor rate and halve the
  K/V re-read traffic, but it needs an extra kernel and buffer, so it is a host plus shader change.
* `_mr2` / `_mr4` rows-per-thread variants added by an earlier pass are still in
  `shaders/convrot_gemm.metal`, unreferenced by the host. The packed layout in this change covers
  the same ground; they can be deleted once no lane is editing that file.

---

# Subagent 5 (Metal 4.1 kernel optimization)

Kernel names, `KArgs*` layouts and every existing grid/threadgroup launch contract are unchanged,
so `src/*` and `tools/*` require no edits for the four optimized kernels. One new kernel is added
(`kernel_mul_mm_i8_convrot_128x128`) with the dispatch contract documented below.

## vae_ops.metal

### kernel_wavelet_blur_h (1.9x to 2.5x faster)
Each threadgroup stages one 256 wide column chunk plus its `2 * 15` reflect-101 halo
(`threadgroup float s_t[286], s_s[286]`) per channel, so the 31 taps read threadgroup memory
instead of running `reflect101` plus a global load on every tap. The 31 weights are hoisted into
registers (`wl[31]`) and the tap loop is fully unrolled. Grid `(H,1,1)`, threads `(256,1,1)`,
static threadgroup memory 2416 B.

### kernel_wavelet_blur_v_combine (part of the 1.9x to 2.5x above)
The 31 reflect-101 source rows are resolved once per thread (`yr[31]`) instead of on every tap,
the weights are register resident, and the tap loop is fully unrolled over both images.
Grid and threadgroup unchanged, static threadgroup memory 128 B.

### kernel_bicubic_resize_rgb (neutral)
`oy` is the same for all 256 threads, so the vertical taps `(yi, wy, 1 / sum(wy))` are built once
per threadgroup into `threadgroup int tg_yi[16], float tg_wy[16]` with one lane per tap and two
barriers, then copied to registers. The heavy part (`bicubic_w` per tap) is done by at most 16
lanes instead of 256. Measured neutral at 1024x1024->512x512, 512x512->512x512,
512x512->768x768 and 512x512->1024x1024: the kernel is gather bound, not tap-computation bound.
Grid `(HO,1,1)`, threads `(256,1,1)`, static threadgroup memory 144 B.

### kernel_vae_conv2d_small_oc (1.19x for encoder.conv_in, neutral for decoder.conv_out)
The `9 * IC` filter taps of the output channel `oc = gid.z` are staged once per threadgroup into
`threadgroup float sw[9 * 96]` (the only shapes this kernel serves are `IC = 3, OC = 96` and
`IC = 96, OC = 3`), then the 3x3 dot products read the staged copy. `IC > 96` keeps the original
direct device reads. The two paths are separate loops so the staged path still vectorises; a
`staged ? sw : wt` selection inside the inner loop cost 2.8x in an early measurement.

The early return on `oc >= p.OC` happens before any barrier (it is uniform in the threadgroup);
the per-thread `ow`/`oh` bounds check happens after the last barrier. Grid
`(ceil(OW/256), OH, OC)`, threads `(256,1,1)`, static threadgroup memory 3456 B.

## convrot_gemm.metal

`kernel_mul_mm_i8_convrot_64x128` is now the `TM = 64, TN = 128, NSG = 4` instantiation of
`kernel_mul_mm_i8_convrot<TM, TN, NSG>`; the body is unchanged. Added
`kernel_mul_mm_i8_convrot_128x128` = `<128, 128, 8>`:

| kernel | grid | threads | notes |
|---|---|---|---|
| `kernel_mul_mm_i8_convrot_64x128` | `(ceil(n/128), ceil(rows/64), 1)` | `(128,1,1)` | unchanged |
| `kernel_mul_mm_i8_convrot_128x128` | `(ceil(n/128), ceil(rows/128), 1)` | `(256,1,1)` | new, same buffers and `KArgsGemmI8ConvRot` |

Both read `activation` as `[rows][k]` int8 and `weight` as `[n][k]` int8 and are bit identical to
each other for the same input (verified on real w8a8 weights and real activation rows).

## Verification

* `xcrun -sdk macosx metal -std=metal4.0 -O3` and `-std=metal4.1`: 3 modules, 0 errors,
  0 warnings; `build/vosr.metallib` has 43 kernels, all 41 baseline names still present
  plus `kernel_mul_mm_i8_convrot_128x128` and `kernel_crop_2d_f32` (the latter already existed in
  the sources but was missing from the stale pre-built metallib).
* Every kernel resolves and builds a compute pipeline (43/43), threadgroup memory lengths above.
* Numeric parity against independent CPU references with real data and real exported weights:
  wavelet max_abs 1.8e-7 (fp64 reference) and 2.1e-6 (fp32 order mirror) with exact RGBA8 codes;
  bicubic max_abs 3.6e-7 (fp32 order mirror) for 512->768, 512->448, 512->300x500, 512->64 and
  512->512; small_oc max_abs <= 1.1e-6 against a double reference for both real shapes and for
  widths that leave a partial tail threadgroup; 128x128 GEMM identical to 64x128 and 9.5e-7 from
  the CPU int32 reference at 1024x4096x1024, 100 rows and 64 rows.
* Full pipeline with the real w8a8 weights and a real 512x512 image: every dumped tensor
  (`lq_rgb`, `vae_enc_latent`, `dino_z_ca`, `dit_u_out`, `sr_latent`, `vae_dec_rgb`, `noise_z`)
  and the output PNG are byte identical to the same run on the pre-optimization kernels, at
  upscale 1 (512x512, single tile) and at upscale 2 (1024x1024, 4 tiles, wavelet at 1024).
* GPU time per dispatch (min of alternating old/new batches inside one command buffer; this
  machine was shared with a concurrent build so per-run variance is large and only ratios are
  quoted): wavelet h+v 0.56x / 0.45x / 0.42x of the old time at 512x512, 1024x1024, 2048x2048
  (1.8x to 2.4x faster); `small_oc` `IC=3,OC=96` 512x512 0.82x (1.22x faster), `IC=96,OC=3`
  0.96x at 512x512 and 0.99x to 1.08x at 1024x1024 (neutral); bicubic 0.99x to 1.05x (neutral).
  The wavelet pair dominates the image post-processing stage, the other two are unchanged.
