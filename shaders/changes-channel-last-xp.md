# Channel-last `xp`: the VAE conv input plane and every kernel that writes it

Owner of this change: Subagent G. Files: `shaders/vae_ops.metal`, `src/vae.cpp`.
`shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`, `src/dit.cpp`, `src/dinov2.cpp` are not
touched. Measured on the M5 Max (40 GPU cores) under `fornace-gpu-lock`, interleaved A/B, while a
CPU-side weight converter ran on the same machine (so only ratios within one interleaved run are
quoted as measurements; absolute milliseconds move by 2x between windows).

Instrument: `~/works/scratch/vae-g/vaecl.mm` (per-kernel A/B, every variant of a shape dispatched
back to back in its own command buffer, order rotated per round, numeric check against the planar
baseline on the same data), `~/works/scratch/vae-g/attn.mm` (the mid-attention variants) and
`~/works/scratch/vae-g/pipe_ab.sh` (whole pipeline, alternating binaries, order rotated per
round). Everything builds against two metallibs: `old.metal` is the pre-change shader file and
`new.metal` the channel-last one, so both layouts can be timed in one process.

## What changed

`xp` (the zero padded F16 conv input) is now **channel last**:

| plane | before | after |
|---|---|---|
| stride-1 conv input | `[IC][PH][PW]` | `[PH][PW][IC]` |
| stride-2 polyphase input | `[4][IC][SH][SW]` | `[4][SH][SW][IC]` |

The 3x3 tensor conv's B operand is then declared `dims(IC, tn) strides(1, IC)` with
`transpose_right = true`, i.e. stride-1 along the contraction axis, exactly like its A (weight)
operand. Before, B was `dims(tn, IC) strides(1, PH*PW)`: the tensor unit's K walk stepped one whole
page (532 KB at 512x512) per channel.

All five `xp` writers and both readers moved with it:

* `kernel_vae_rmsnorm_silu_pad_f16` (per-simdgroup pixel) and the new
  `kernel_vae_rmsnorm_silu_pad_f16_t{32,16}_{96,192,384}` (threadgroup transpose) replace
  `kernel_vae_rmsnorm_silu_pad_f16` + `_coal`.
* `kernel_vae_pad_f16` (C = 3 / 16 `conv_in`) writes channel last, one thread per pixel.
* `kernel_vae_pad_poly2_f16_t16_{96,192,384}` replaces `kernel_vae_pad_poly2_f16`.
* `kernel_vae_upsample2x_pad_f16_t16_{192,384}` replaces `kernel_vae_upsample2x_pad_f16`.
* `kernel_vae_conv2d_tensor_3x3_*` and `kernel_vae_conv2d_small_oc` (both fast paths and the
  generic path) read channel last; at `IC = 3` and `IC = 96 / OC = 3` a pixel's channels are one
  contiguous word instead of 27 / 9 page-strided scalars.

The transpose kernels (`kernel_vae_cl_tp<C, TGPIX, PAD, MODE>`, one template body, three modes:
norm+SiLU+pad, polyphase pad, 2x nearest upsample) do the planar -> channel-last conversion in one
pass through threadgroup memory: the read phase stages 32 consecutive columns of one channel plane
per warp as the **unscaled F32** source value, the write phase runs warp-per-pixel with lane =
channel, reading the tile with an odd stride so the lane banks spread. Staging the raw F32 value
means the result is rounded exactly once, at the store, like the planar kernels did.

`kernel_vae_mid_attn` (item 3 of the brief) also changed: 256 threads instead of 128.

## 1. The tensor conv's channel-last B operand: +7% on average, bit identical

`kernel_vae_conv2d_tensor_3x3*`, min ms of 14 interleaved rounds x 2, output **bit identical**
(max |difference| 0.0 on every one of the 16 pipeline shapes):

| shape | planar `xp` | channel-last | |
|---|---|---|---|
| 96->96 512^2 s1 (x10 per tile) | 0.882 | **0.821** | 1.07x |
| 192->96 512^2 s1 | 1.622 | **1.557** | 1.04x |
| 96->96 512^2 s2 | 0.280 | **0.259** | 1.08x |
| 96->192 256^2 s1 | 0.449 | **0.408** | 1.10x |
| 192->192 256^2 s1 (x9) | 0.827 | **0.783** | 1.06x |
| 192->192 256^2 s2 | 0.243 | **0.208** | 1.17x |
| 384->192 256^2 s1 | 1.747 | **1.496** | 1.17x |
| 192->384 128^2 s1 | 0.441 | **0.411** | 1.07x |
| 384->384 128^2 s1 (x8) | 0.950 | **0.773** | 1.23x |
| 384->384 128^2 s2 | 0.238 | **0.224** | 1.06x |
| 384->192 128^2 s1 | 0.486 | **0.399** | 1.22x |
| 384->384 64^2 s1 (x18) | 0.245 | **0.223** | 1.10x |
| 16->384 64^2 s1 | 0.030 | **0.030** | 1.02x |
| 384->16 64^2 s1 | 0.047 | **0.045** | 1.04x |

So the page-strided B operand costs only 4-23% here, and the reason is visible in the arithmetic:
these kernels already run at 24-28 T MAC/s (48-56 TFLOP/s) after the change, which is the same
rate `kernel_flash_attn_nax_d64` reaches, i.e. the practical tensor-unit ceiling of this GPU. The
conclusion in `changes.md` ("the only way past ~48 TF/s is threadgroup double buffering") is
therefore the same one measured here from the other side: the operand layout was not the limiter,
and there is nothing left in the tile shape.

`kernel_vae_conv2d_small_oc` is the exception: `decoder.conv_out` (96 -> 3) reads its input once per
output channel instead of once per plane, and channel-last makes all 96 channels of a tap one
contiguous word:

| shape | planar | channel-last | |
|---|---|---|---|
| 96->3 512^2 (`conv_out`) | **1.262** | **0.414** | 3.05x |
| 3->96 512^2 (`encoder.conv_in`) | 0.423 | **0.408** | 1.04x |

`conv_out` is now also inside the store-bandwidth floor: 3 x 512 x 512 f32 = 3.1 MB in 0.414 ms is
a compute, not a traffic, figure any more.

## 2. The plane writers: the F16 store was the problem, not the F32 load

Norm+SiLU+pad (min ms, 14 interleaved rounds, output equal to the planar kernels to 2 half ulps on
a handful of elements, from the fp32 summation order of the row statistics):

| C, plane | planar (shipped) | warp/pixel, ch-last | **tile transpose** | |
|---|---|---|---|---|
| 96, 512^2 (x11 per tile) | 0.479 | 0.477 | **0.332** (t32) | 1.45x |
| 96, 256^2 | 0.302 | 0.287 | **0.200** (t32) | 1.51x |
| 192, 256^2 (x9) | 0.258 | 0.252 | **0.209** (t16) | 1.23x |
| 192, 128^2 (x2) | 0.165 | 0.135 | **0.110** (t16) | 1.50x |
| 384, 128^2 (x8) | 0.206 | 0.172 | **0.157** (t16) | 1.31x |
| 384, 64^2 (x19) | 0.106 | **0.078** | 0.091 (t16) | 1.34x |

Polyphase pad, 2x upsample, zero pad:

| kernel, shape | planar (shipped) | direct ch-last | tile transpose | |
|---|---|---|---|---|
| poly2 96, 512^2 | **0.272** | 0.318 | 0.303 (t16) | 0.90x |
| poly2 192, 256^2 | 0.177 | 0.179 | **0.175** (t16) | 1.01x |
| poly2 384, 128^2 | 0.255 | 0.344 | **0.222** (t16) | 1.15x |
| up 384, 64^2 | 0.303 | 0.402 | **0.201** (t16) | 1.51x |
| up 384, 128^2 | 0.382 | **0.329** | 0.355 (t16) | 1.16x |
| up 192, 256^2 | **0.336** | 0.539 | 0.396 (t16) | 0.85x |
| pad 3, 512^2 | **0.027** | 0.031 | - | 0.88x |
| pad 16, 64^2 | **0.014** | 0.024 | - | 0.58x |

Two things this table settles:

* The polyphase writer cannot get faster: it moves 151 MB (100.7 MB read + 50.7 MB written) in
  0.272 ms, which is 555 GB/s, i.e. the DRAM bandwidth of this GPU. It is kept as the tile
  kernel only because the layout has to change; it costs 0.03 ms on the 512^2 shape and wins
  0.03 ms on the 128^2 one.
* At 192 channels the upsample is already at 450 GB/s (151 MB in 0.336 ms) and the tile kernel is
  18% slower there, while at 384 channels it is 1.5x faster (0.303 -> 0.201). Both are kept as the
  tile kernel; that is a net 0.07 ms per tile.
* The C = 3 / 16 zero pad loses 4 us and 10 us. There is no smaller-kernel option: `conv_in` must
  read the same channel-last plane as everything else.

## 3. `kernel_vae_mid_attn`: the register budget was the limiter, the threadgroup tile was not

Item 3 of the brief asked whether the 12.4 KB threadgroup footprint (`sp` 8 KB F32 score tile +
`sph` 4 KB F16 P tile) or the `ov[6][16]` register pressure was holding this kernel down. Measured
on the real shape (C = 384, N = 4096, 128 threadgroups), min ms of 12-20 interleaved rounds:

| variant | N = 4096 | N = 1024 | output |
|---|---|---|---|
| shipped: 128 threads, 12.4 KB, `ov[6][16]` | 2.278-2.303 | 0.406-0.466 | - |
| same + 12 KB of unused threadgroup memory | 2.250-2.307 (1.00x) | 0.404-0.419 (1.00x) | identical |
| F16 score tile, 4.4 KB (P overwrites it) | 2.360-2.384 (**0.96x**) | 0.419-0.449 (**0.97x**) | rel-L2 1.7e-4 |
| TM = 64 queries, 256 threads (half the K/V re-reads) | 2.322-2.363 (**0.97x**) | 0.405-0.407 (1.00x) | identical |
| **256 threads, TM = 32, `ov[6][8]**` (48 registers) | **1.946-2.133 (1.09-1.18x)** | **0.263-0.298 (1.37-1.55x)** | identical |

So neither the threadgroup footprint (adding 12 KB changes nothing) nor the K/V traffic (halving it
changes nothing) is on the critical path; the per-thread PV accumulator is. The shipped kernel now
launches 256 threads on 8 simdgroups with the same 32 x 64 query/key tile, which halves the
per-thread accumulator to `ov[6][8]` (48 registers) and gives the row statistics 8 slots of 8 keys
each instead of 4 of 16. It is **bit identical** (max |difference| 0.0 on real q/k/v) because the
per-key values, the max and the half-rounded P are unchanged. Note this only buys 0.2 ms per
attention call at N = 4096 (the latent resolution of a 512 tile); the kernel's 2.2 ms is
per-key-block serialisation (4 barriers x 64 blocks on a 32-query tile), which the 256-thread
launch partially hides, and the remaining fix would be a different query-tile structure (the
`TM = 64` variant above is *slower* despite half the traffic).

## Pipeline effect

`~/works/scratch/vae-g/pipe_ab.sh`: `r18/in/dress.png` 1024x1024 with `-u 2` (2048x2048, 25 VAE
tiles), fp16 checkpoint, `--warmup`, both binaries alternating and the order rotated per round; the
baseline binary is the same tree with `shaders/vae_ops.metal` + `src/vae.cpp` reverted. 16 rounds:

| stage | baseline min / median | this tree min / median | |
|---|---|---|---|
| `vae_encode` | 540.9 / 586.4 | **501.4 / 559.2** | -7.3% / -4.6% |
| `vae_decode` | 913.1 / 1016.5 | **792.3 / 895.6** | -13.2% / -11.9% |
| VAE stages (sum of the two) | 1467.7 / 1608.6 | **1293.7 / 1444.4** | -11.9% / -10.2% |

Per tile that is 7.0 ms in the encoder and 12.1 ms in the decoder of the per-tile VAE kernel time
(25 tiles). The decoder benefits more because 7 of its 96-channel 512^2 convs and 6 of its
512^2 norm+pad passes sit on the wider half of the tables above. `dit` and `dinov2` are unchanged
code and move only with the noise (5124-5889 ms across all 16 runs of both variants).

## Verification

`scripts/bench_and_verify.py --only parity`, 512x512, both packed checkpoints, all nine taps:

| tap | W8A8 before -> after | FP16 before -> after | tolerance |
|---|---|---|---|
| `vae_enc_latent` | 8.7656e-4 -> 8.770e-4 | 8.77e-4 -> 8.770e-4 | 2.764e-3 |
| `dit_u_out` | 3.1852e-3 -> 2.809e-3 | 3.469e-4 -> 3.395e-4 | 9.907e-3 / 1.849e-3 |
| `sr_latent` | 6.0109e-3 -> 5.300e-3 | 6.35e-4 -> 6.406e-4 | 1.870e-2 / 3.490e-3 |
| `vae_dec_rgb` | 9.4449e-3 -> 9.316e-3 | 8.980e-4 -> 8.891e-4 | 3.013e-2 / 4.331e-3 |

All nine taps pass for both checkpoints (`Verdict: True`). `vae_enc_latent` is unchanged to four
digits and both end-to-end taps are slightly *better* than before; the drift that remains is the
fp32 summation order of the row statistics, which the threadgroup transpose changes (the value is
rounded exactly once, at the store, as before).

Per-kernel numerics, from the harness's own checks on random data (real launch shapes):

| kernel | check | result |
|---|---|---|
| `kernel_vae_conv2d_tensor_3x3*` (14 shapes) | vs the planar kernel, same xp values | bit identical, 0 / 25 165 824 differ |
| `kernel_vae_conv2d_small_oc` (both fast paths) | same | bit identical |
| `kernel_vae_pad_f16`, `_poly2`, `_upsample2x` tiles | vs the planar kernel, permuted | bit identical |
| `kernel_vae_rmsnorm_silu_pad_f16*` tiles | vs the planar kernel, permuted | max |d| 2.0e-3 (1 half ulp), 2591 / 25 362 816 differ |
| `kernel_vae_mid_attn` 256 threads | vs the shipped kernel, real q/k/v | bit identical |

Modules compile clean with `xcrun -sdk macosx metal -std=metal4.1` and `-std=metal4.0`,
`-O3 -ffast-math`, no warnings; `./build.sh` produces the metallib and the binary.

## Not done here

* The 1x1 convs (`to_qkv`, `proj`, `conv_shortcut`, ~6 ms per tile) still read `x` as
  `[IC][N]` F32 with `stride(1, N)`, so *their* contraction axis is page strided: the same defect
  this change removed from the 3x3 conv and Subagent D removed from the attention (1.48x there).
  Fixing it means a channel-last F16 copy of the inter-layer F32 tensors, i.e. new buffers in the
  `res_block` / `attention_block` chain, which is a larger change than the one requested here.
* `kernel_vae_mid_attn` at 2.2 ms: bound by the per-key-block serialisation, not by memory or
  registers. A query tile that keeps more keys resident (or F16 K/V with a larger BK) would need
  the destination-fragment map of the 32 x 64 score tile at 256 threads, which is a rewrite of the
  softmax's second thread assignment.
* The conv activations are still F32 between layers (1.96 GB of stores + the same reads per tile at
  512x512). Subagent E did that for the DiT/DINOv2 path; the VAE path was left alone here because it
  changes the residual arithmetic, not just a layout.
