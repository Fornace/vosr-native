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

---

# Subagent D: VAE mid attention F16, conv_out 96 -> 3, tile normalize grid, conv grid swizzle

Scope: `shaders/vae_ops.metal` and `src/vae.cpp` only. Measured on the M5 Max through the real
pipeline and the real checkpoints, under `fornace-gpu-lock`. Another lane's GPU work and a
long-lived local inference server ran throughout, so absolute numbers move by 2-3x between runs;
every ratio quoted below comes from an interleaved A/B in one window and is labelled by variant
order rotation where it matters.

## 1. `kernel_vae_mid_attn`: F16 tensor units on a contiguous `[3][N][C]` staging (1.48x)

`to_qkv` produced `F32 [3C][N]` and the kernel wrapped Q/K/V as `tensor<device float, N x C>` with
stride `(1, N)`, so the contraction axis (C) had a `N * 4 = 16 KB` stride between channels: the
tensor unit's K walk was one page per channel, and the F32 tensor rate is half the F16 one.

New `kernel_vae_qkv_to_f16_nc` (grid `(ceil(N/32), ceil(C/32), 3)`, 256 threads) transposes and
casts the three planes into `F16 [3][N][C]`, staged into the `xp` scratch the attention block
otherwise leaves idle (`3 * N * C` halves = 9.4 MB at N = 4096, C = 384, against the 102 MB `xp`).
Both matmuls then read half operands with a stride-1 contraction axis, and P is written once as F16
(`sph`, 4 KB) for `P * V` while the score tile stays F32 (`sp`) for the softmax statistics. The row
sum accumulates the same rounded F16 values that `P * V` multiplies, so numerator and denominator
agree.

The layout rules the fp16 operands need (they are *not* the F32 ones, and getting them wrong
silently produces garbage): an A operand is stride-1 along **K** when `transpose_left == false` and
along **M** when it is transposed; a B operand is stride-1 along **N** untransposed and along **K**
transposed; and the tensor's `dim0` is the descriptor's *second* index. With `[N][C]` (channel
contiguous, i.e. K contiguous) that makes Q a plain `(M, K)` A, K a transposed `(N, K)` B and V a
plain `(K, N)` B, all three declared `dims(C, N), strides(1, C)`:

    desc_s = matmul2d_descriptor(TM, BK, dynamic, /*left*/ false, /*right*/ true,  false, multiply)
    desc_o = matmul2d_descriptor(TM, DN, BK,      false,               false,          false, mma)
    tq/tk/tv = tensor<device half>(base, dextents(C, N), array{1, C});  slices are (0, m0), (0, ic),
                                                                        (dc * DN, ic)

Measured, isolated back-to-back A/B of the real kernels and launch shape (C = 384, N = 4096, grid
128 threadgroups, min of 16 interleaved dispatches, the new variant including its staging kernel):

| variant | min ms | median ms |
|---|---|---|
| old: F32 `[C][N]`, page-strided K | 3.443 | 3.537 |
| new: F16 `[N][C]` + transpose | **2.326** | 2.440 |

1.48x, and the two paths differ by rel-L2 2.88e-4 (the F16 rounding, see the parity table below).
The staging kernel itself is 0.070 ms (decode) / 0.090-0.161 ms (encode) per tile.

It is not the 3.6x the shape change should give. 25.8 GFLOP in 2.33 ms is 11 TF/s, while the same
F16 tensor ops run at 46 TF/s in `kernel_flash_attn_nax_d64`, and the old F32 version was already
2x off its own 13.9 TF/s tensor rate. Both versions therefore spend most of their time outside the
matmuls: a 12.4 KB threadgroup footprint (`sp` 8 KB + `sph` 4 KB) limits resident threadgroups,
`ov[6][16]` (96 F32 accumulator registers) is a spill risk, and each of the 64 key blocks pays two
barriers plus a 2048-element max/sum pass by 128 threads. The next step is a register softmax: the
F16 destination fragment gives each thread 2 query rows x 8 keys (verified map:
`(0,0..3),(8,0..3),(0,32..35),(8,32..35)`), so a row reduction is `xor 1, 2, 16` shuffles and `sp`
can disappear, dropping the threadgroup footprint to 4.4 KB.

## 2. `kernel_vae_conv2d_small_oc`: `OC == 3` accumulates every output channel (1.71x), plus `gz = 1`

`decoder.conv_out` (96 -> 3) launched one threadgroup per output channel, so three z-groups each
re-read the whole `96 x 514 x 514` F16 plane (150 MB at 512x512 for 50 MB of input). All
`9 * 3 * 96 = 2592` taps fit in threadgroup memory, so the new `vae_conv2d_oc3_all_ic<32>` path
stages 32 input channels x 9 taps x 3 outputs (864 floats, the whole existing `sw` buffer) per chunk
and accumulates `acc0..acc2` from each input sample it reads once. `src/vae.cpp` now also launches
`gz = 1` for both small-OC fast paths (`IC == 3 && OC <= 128`, `OC == 3 && IC % 32 == 0`), so the
`OC - 1` dummy z-slices are not dispatched at all.

Measured, isolated back-to-back A/B, 512x512, min of 16 interleaved dispatches:

| variant | min ms | median ms |
|---|---|---|
| old: `gz = 3`, one output channel per group | 1.564 | 1.586 |
| new: `gz = 1`, all three channels per thread | **0.914** | 0.976 |

1.71x (not 3x): with 3x fewer input reads the kernel stops being bandwidth bound and becomes
FMA/threadgroup-load bound (2592 FMA per pixel, one `sw` load per FMA). Padding the staged weight
row to `float4` per 3 outputs and dropping the chunk to 24 channels would make it one 16 B
threadgroup load per 3 FMA. Output differs from the old kernel only by fp32 summation order:
288629 / 786432 values, max |d| 5.96e-6.

Separately, both small-OC fast paths took their threadgroup barriers behind a
`if (ow >= OW || oh >= OH) return;` guard, so any launch whose width is not a multiple of 256 (an
untilated decode, the `decoder.conv_out` tail threadgroup) diverged around a barrier. Those threads
now run with a clamped address and skip only their stores.

## 3. `kernel_tile_normalize`: one threadgroup per 256 pixels of a channel (37x at 4K)

The grid was `(C, 1, 1)`: three (or sixteen) threadgroups of 256 threads walked the whole canvas, so
the 4K `5056x3392` composite normalisation ran 3 x 17.15 M pixels with 768 threads in flight. The
kernel now takes `[[threadgroups_per_grid]]` / `[[threads_per_threadgroup]]` and, when
`threadgroups_per_grid.y > 1`, normalises 256 consecutive pixels of channel `tgpig.y`; the
`(C, 1, 1)` grid keeps the old plane walk, which is what `src/dit.cpp` still launches (unchanged).
`src/vae.cpp` dispatches `(ceil(H*W/256), C, 1)`.

Measured, isolated back-to-back A/B, min of 6-16 interleaved dispatches, bit-identical output
(rel-L2 0.0):

| canvas | old | new | |
|---|---|---|---|
| C=3 5056x3392 (4K decode) | 32.892 ms | **0.887 ms** | 37.1x |
| C=3 512x512 | 0.371 ms | **0.009 ms** | 39.8x |
| C=16 64x64 (encode latent) | 0.009 ms | **0.004 ms** | 2.4x |

## 4. `kernel_vae_conv2d_tensor_3x3` grid swizzle: measured, no gain, not kept

Three orders were implemented and instantiated side by side (identity; all `ceil(OC/TM)` blocks of
one spatial tile adjacent; 8 spatial tiles x all blocks per super tile), each a bijection of the
same `(spatial tile, block)` set, and verified bit-identical against a float64 CPU reference on all
seven pipeline launch shapes (stride 1 and 2, `gy` 1/2/4) before any timing was taken.

Tight interleaved A/B (all three variants dispatched back to back, own command buffer per dispatch,
min/median of 16-30 samples per shape):

| shape | identity | per-tile | 8-tile | note |
|---|---|---|---|---|
| IC 96 OC 192 256² gy2 | 0.442 | 0.443 | 0.440 | |
| IC 192 OC 384 128² gy4 | 0.449 | 0.452 | 0.440 | |
| IC 384 OC 384 64² gy4 | 0.251 | 0.241 | 0.238 | the most frequent dispatch |
| IC 96 OC 96 512² gy1 | 0.898 | 0.900 | 0.893 | **control: identical code** |
| IC 192 OC 192 256² gy2 | 0.894 | 0.906 | 0.869 | |
| IC 384 OC 384 128² gy4 | 1.062 | 1.079 | 1.016 | |

The `gy == 1` control runs the same instructions in all three variants, and it moved by 0.5-2.7%,
which is the noise floor; no shape shows more than that outside noise, so the input-plane re-reads
the swizzle was meant to remove are not on the critical path (the kernel is tensor-unit bound at
12-24 TF/s). A pipeline 3-way (identity / per-tile / 8-tile, order rotated per round, 6 rounds,
2K 25-tile case) put the VAE stages at 2477 / - / 2552 ms (min), i.e. identity best, so the
swizzle was reverted and `kernel_vae_conv2d_tensor_3x3` keeps its plain `(tgpig.x, tgpig.y)` grid.

## Pipeline effect of the three kept changes

Interleaved whole-pipeline A/B against the same tree with the pre-change `vae.cpp` + `vae_ops.metal`
(same checkpoint, same `--warmup` pass, variant order rotated per round), VAE stage times from the
binary's own `timings` line:

| case | variant | vae_encode | vae_decode | vae stages | stage_total |
|---|---|---|---|---|---|
| 2K, 25 tiles, 8 rounds | baseline | 836.9 / 879.9 | 1588.3 / 1602.8 | 2448.1 / 2479.3 | 4604.2 |
| | this tree | **817.8 / 838.4** | **1485.2 / 1495.7** | **2317.9 / 2346.1** | **4528.0** |
| 4K, 96 tiles, 3 rounds | baseline | 3835.2 / 4181.6 | 6582.6 / 6719.3 | 10417.8 / 11038.8 | 20476.0 |
| | this tree | **3746.3 / 3799.5** | **6105.1 / 6564.9** | **9851.4 / 10364.4** | **19526.9** |

(min / median ms). 2K: VAE stages -5.3% (min) / -5.4% (median). 4K: VAE stages -5.4% / -6.1%,
stage total -4.6%, i.e. 0.57 s of the 10.4 s the two VAE stages cost at 4K. In one earlier window
with much heavier background GPU load the same A/B measured -9.8% (min) on the VAE stages, because
the pre-change kernels move more bytes and suffer more from contention; the quieter figure is the
one quoted.

## Verification

`scripts/bench_and_verify.py --only parity` (512x512, reference input and noise, both checkpoints),
`vae_enc_latent` and `vae_dec_rgb` against the published tolerances:

| tap | W8A8 before -> after | FP16 before -> after | tolerance |
|---|---|---|---|
| `vae_enc_latent` | 8.7656e-4 -> 8.765e-4 | 8.77e-4 -> 8.765e-4 | 2.764e-3 |
| `vae_dec_rgb` | 9.4449e-3 -> 9.223e-3 | 8.980e-4 -> 8.587e-4 | 3.013e-2 / 4.331e-3 |
| `dit_u_out` | 3.1852e-3 -> 3.327e-3 | 3.469e-4 -> 3.308e-4 | 9.907e-3 / 1.849e-3 |

All nine taps pass for both checkpoints (`Verdict: True`); `vae_dec_rgb` is slightly better than
before in both variants and `vae_enc_latent` is unchanged to four digits, so the F16 attention does
not move the published error.

Independent kernel verification, real metallib and real launch shapes against float64 CPU
references (a throwaway harness outside the tree, `~/works/scratch/vae-d/kern_test.mm`):

| kernel | check | result |
|---|---|---|
| `kernel_vae_qkv_to_f16_nc` | every element vs `(half)` of the source, N = 4096 / 1024 | 0 mismatches |
| `kernel_vae_mid_attn` | vs f64 CPU attention, C=384 N=4096 / 1024 | rel-L2 3.250e-4 / 3.259e-4 |
| `kernel_vae_mid_attn` | uniform scores (Q=K=0) -> `mean(V)` | rel-L2 1.1e-7 |
| `kernel_vae_mid_attn` | channel-constant V -> `O == V[c]` | rel-L2 4.8e-7 |
| `kernel_vae_conv2d_small_oc` OC3 | 512x512 and 31x17 (partial tail) | rel-L2 2.911e-4 / 3.040e-4 |
| `kernel_vae_conv2d_tensor_3x3_*` | 5 stride-1 shapes + 1 stride-2 (polyphase input) | rel-L2 1.84e-4 |
| `kernel_tile_normalize` | chunked, `(C,1,1)` dit grid, plane < 256 | rel-L2 <= 4.8e-8 |

## Not done here

* A register softmax for `kernel_vae_mid_attn` (see 1.): removes the F32 score tile, 12.4 KB -> 4.4
  KB of threadgroup memory, and the 2048-element stats pass. This is the remaining ~1.3 ms of that
  kernel.
* The 3x3 tensor conv's **B operand is still page strided**: `xp` is `[IC][PH][PW]`, so its K walk
  is one `PH*PW*2` byte step per channel (532 KB at 512x512). This is the same defect 1. fixed for
  the attention, on the kernel that is now 27 ms of the ~44 ms per-tile VAE kernel time (24 TF/s
  measured against the 46 TF/s the F16 tensor units reach elsewhere). Fixing it means channel-last
  `[PH][PW][IC]` staging, which touches all four plane writers and both conv strides, or
  threadgroup double buffering of the current layout.
* `float4`-packed weight rows in the `OC == 3` path (see 2.), worth another ~1.7x on that kernel.
