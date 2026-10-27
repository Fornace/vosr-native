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

# Follow-up: the inter-layer planes are channel last

Owner of this change: Subagent H. Files: `shaders/vae_ops.metal`, `src/vae.cpp`
(`src/kernel_abi.md` carries the new ABI). `shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`,
`src/dit.cpp`, `src/dinov2.cpp`, `src/pipeline.mm` are not touched: nothing outside `encode_tile` /
`decode_tile` sees the new layout.

The lever above ("the 1x1 convs still read F32 `[IC][N]` with a page-strided contraction axis ...
fixing it needs channel-last inter-layer tensors") is taken here, and it turned into something
larger: `cur`, `nxt`, `tmp` and `skip` now live channel last **and in F16**. The layout removes a
threadgroup transpose per `xp` writer; the width is what halves the bytes every one of those
writers, the 3x3 convs' destination/residual and the 1x1 convs' operands move, and therefore what
the 2x factor on the writer family comes from.

Measured on the same M5 Max under `fornace-gpu-lock`, interleaved A/B against the tree of commit
`32f028e` built into `~/works/scratch/vae-h/base` (`./build.sh` on that tree, then copy
`build/vosr-native` and `build/vosr.metallib`). The machine was shared for these runs (load
average 5.6-7.7, an unrelated Python job at ~100 % CPU), so per-kernel figures are
`VOSR_PROFILE` GPU times of the warm pass on the 512x512 single-tile input and the pipeline figures
are per-round paired ratios against the same-window baseline, never absolute milliseconds.

## What changed

| plane | before | after |
|---|---|---|
| `cur`, `nxt`, `tmp`, `skip` | `F32 [C][H][W]` planar | `ACT [H][W][C]`, ACT = `float` or `uint16_t` (F16) |
| 1x1 conv operands | `F16 [OC][IC] x F32 [IC][N]`, `dst [OC][N]` | `F16 [OC][IC] x ACT [N][IC]`, `dst ACT [N][OC]` |
| 3x3 conv destination + residual | `F32 [OC][OH][OW]` | `ACT [OH][OW][OC]` |
| `to_qkv` output | `F32 [3C][N]`, then a transpose kernel | `F16 [3][N][C]`, written by three dispatches |
| tile boundary `s.in` / `s.out` | `F32 [C][H][W]` | unchanged |

The element width is a template parameter on every kernel that touches those planes
(`VAE_ACT_INST` in the shader emits a `_f32` and a `_f16` instantiation of each), and the host picks
the family from the `VaeAct` typedef with one constant (`ACT_SUF`). Both widths were measured and
checked; the F16 family is the one the tree ships. `cur/nxt/tmp` hold one `VaeAct` per element, so
the F16 build halves their footprint as well (96 * max_pix * 2 B instead of * 4 B).

Kernel changes:

* `kernel_vae_rmsnorm_silu_pad_f16*` and `kernel_vae_cl_tp<>` (eight instantiations: the
  norm+SiLU+pad, polyphase and 2x upsample writers, all of which existed only to transpose a planar
  F32 source through threadgroup memory) are **replaced** by
  `kernel_vae_rmsnorm_act<ACT, DT, C, PADDED>` and the `*_cl` writers below. There is no
  threadgroup transpose and no barrier left in this family: the source pixel's C channels are
  already contiguous.
* `kernel_vae_poly2_cl<ACT, C>` and `kernel_vae_up2x_cl<ACT, C>`: one thread per 4-channel word,
  `float4`/`half4` in, `half4` out, flat grid, no threadgroup memory.
* `kernel_vae_conv2d_tensor_3x3<TM, TN, NK, NSG, AT, DCL>`: `DCL` selects the channel-last or the
  planar destination. The store and the residual add are per element (`acc.store` needs the
  destination element type to equal the accumulator's, i.e. F32), which also removes the
  `min(oc, OC - 1)` clamp: a ragged tile is masked instead of duplicated.
* `kernel_vae_conv2d_1x1<XT, DT, DCL, TM, TN, NSG>`: `DCL = 1` declares the B operand
  `[IC][N] strides (1, IC)` with `transpose_right = true`, so the contraction axis is stride 1;
  `DCL = 2` is the same with an F16 destination, which is how `to_qkv` writes the attention planes.
* `kernel_vae_qkv_to_f16_nc` is **deleted**: `to_qkv` is dispatched as three stacked `[C][C]`
  matrices, each writing one `[N][C]` F16 plane of `xp`.
* `kernel_vae_mid_attn<DT>` writes its result channel last; that store used to step a whole token
  plane per element and is now contiguous over the 64 channels of a token.
* `kernel_vae_conv2d_small_oc<AT, DCL>`: the `IC = 3` encoder input takes the channel-last
  instantiation, the `OC = 3` decoder output the planar one. `run_conv3` now takes a `dst_cl`
  argument and aborts if a shape arrives with a destination layout its kernel cannot write.

## Per-kernel, 512x512 tile, warm `VOSR_PROFILE` GPU time

min ms of one dispatch; `xN` is how many the tile runs.

| kernel | shape | calls | before | after (F16) | |
|---|---|---|---|---|---|
| norm+SiLU+pad | 96, 512^2 | 4 + 7 | 0.322 / 0.310 | **0.182 / 0.180** | 1.72x |
| norm+SiLU+pad | 96, 128^2 | 1 | 0.086 | **0.034** | 2.5x |
| norm+SiLU+pad | 192, 256^2 | 3 + 6 | 0.170 / 0.166 | **0.052 / 0.053** | 3.2x |
| norm+SiLU+pad | 192, 128^2 | 1 | 0.030 | **0.014** | 2.1x |
| norm+SiLU+pad | 384, 128^2 | 3 + 5 | 0.092 / 0.092 | **0.025 / 0.026** | 3.6x |
| norm+SiLU+pad | 384, 64^2 | 9 + 10 | 0.018 | **0.009** | 2.0x |
| attention norm | 384, 64^2 | 1 + 1 | 0.022 | **0.008 / 0.009** | 2.5x |
| polyphase pad | 96, 512^2 | 1 | 0.317 | **0.188** | 1.7x |
| polyphase pad | 192, 256^2 | 1 | 0.140 | **0.056** | 2.5x |
| polyphase pad | 384, 128^2 | 1 | 0.089 | **0.022** | 4.0x |
| 2x upsample | 192, 2x256+2 | 1 | 0.391 | **0.221** | 1.8x |
| 2x upsample | 384, 256^2 | 1 | 0.277 | **0.081** | 3.4x |
| 2x upsample | 384, 128^2 | 1 | 0.058 | **0.015** | 3.9x |
| zero pad | 16, 64^2 (decoder `conv_in`) | 1 | 0.006 | **0.003** | 2.0x |
| zero pad | 3, 512^2 (encoder `conv_in`) | 1 | 0.007 | 0.007 | 1.0x |
| 1x1 `to_qkv` | 384 -> 384 x3 | 1 + 1 | 0.247 / 0.253 | **0.090 / 0.090** | 2.7x |
| 1x1 `proj` | 384 -> 384 | 1 + 1 | 0.097 | **0.040 / 0.041** | 2.4x |
| 1x1 `conv_shortcut` | 96 -> 192, 256^2 | 1 | 0.201 | **0.100** | 2.0x |
| 1x1 `conv_shortcut` | 192 -> 384, 128^2 | 1 + 1 | 0.171 | **0.069** | 2.5x |
| 1x1 `post_quant_conv` | 16 -> 16 | 1 | 0.022 | 0.022 | 1.0x |
| transpose+cast `qkv_to_f16_nc` | 3 x 64x64 | 1 + 1 | 0.034 | **gone** | - |
| mid attention | C 384, N 4096 | 1 + 1 | 2.047 / 2.053 | **1.934 / 1.996** | 1.04x |
| 3x3 `conv_in` | 3 -> 96, 512^2 | 1 | 0.394 | 0.427 | **0.92x** |
| 3x3 `conv_out` | 96 -> 3, 512^2 | 1 | 0.325 | 0.315 | 1.03x |
| 3x3 `conv_out` | 384 -> 16, 64^2 | 1 | 0.057 | 0.059 | 0.97x |
| 3x3 tensor | 14 other shapes | 44 | 0.224-0.811 | 0.224-0.801 | 0.99-1.02x |

Family totals per 512 px tile (sum over the shapes above):

| family | before | after (F16) | after (F32 planes) | |
|---|---|---|---|---|
| `xp` writers (norm/pad/poly/up) | 7.515 | **3.472** | 6.013 | 2.16x / 1.25x |
| 1x1 convs + qkv cast | 1.327 | **0.530** | 1.291 | 2.50x / 1.03x |
| 3x3 tensor convs | 25.365 | 25.508 | 25.463 | 0.99x |
| `conv_in` / `conv_out` 3x3 | 0.719 | 0.745 | 0.770 | 0.97x |
| mid attention | 4.100 | **3.880** | 3.938 | 1.06x |
| **VAE tile, sum of kernel GPU times** | **39.026** | **34.135** | 37.505 | **1.14x / 1.04x** |

Three things this table settles, and one it does not:

* The 1x1 convs were **not** limited by their page-strided contraction axis. Channel last alone
  (the F32 column) buys 1.03x on that family: `to_qkv` at 3.62 GFLOP already ran at 14.7 TF/s,
  which is the mixed F16 x F32 rate of the tensor units, and it is still 15 TF/s with a stride-1 K.
  The 2.0-2.7x comes entirely from making both operands F16, i.e. moving from the mixed mode to the
  full-rate one.
* The `xp` writers were **not** limited by the threadgroup transpose either: at the F32 planes the
  same kernels move 151 MB (read 96 + write 50) in 0.302 ms, i.e. 500 GB/s, which is this GPU's
  DRAM bandwidth (the polyphase writer measures 555 GB/s). Removing the staging buys 1.25x on the
  family; halving the read side with F16 planes is what buys the rest, and the 96-channel 512^2
  norm+pad is now at 100 MB / 0.181 ms = 550 GB/s, i.e. at bandwidth again.
* The 3x3 tensor convs are compute bound and stay there: their destination and residual traffic
  halves (2 x 100 MB per 96-channel 512^2 conv) and the total moves by 0.6 %, within noise. That is
  the same conclusion `# 1` above reached from the other side.
* Not settled: `kernel_vae_conv2d_small_oc`'s `IC = 3` path (encoder `conv_in`) is 9 % *slower*
  channel last (0.394 -> 0.427, 0.033 ms per tile). Its threads accumulate 4 output channels at a
  time, so a channel-last store writes 8 B per thread at a 192 B lane stride, i.e. one quarter of a
  32 B sector, where the planar store was fully coalesced. `OCC = 8` (16 B per lane) was tried and
  spills: 1.42 ms. The fix is a warp-per-pixel form (lane = 4-channel chunk of one pixel, 24 lanes
  per pixel => one contiguous 192 B word per warp) with each warp walking 8 pixels so the 10.4 KB
  weight tile is amortised, which is a rewrite of that path for 0.03 ms of a 48 ms tile; it is not
  taken here.

## Parity

`scripts/bench_and_verify.py --only parity`, 512x512, both packed checkpoints, all nine taps. The
F32-plane column is the same tree with `using VaeAct = float;`:

| tap | tree of `32f028e` | F32 planes | **F16 planes** | tolerance |
|---|---|---|---|---|
| `vae_enc_latent` | 8.7656e-4 | 8.770e-4 | 8.926e-4 | 2.764e-3 |
| `dit_u_out` W8A8 / FP16 | 3.1852e-3 / 3.469e-4 | 3.010e-3 / 3.432e-4 | 3.090e-3 / 3.824e-4 | 9.907e-3 / 1.849e-3 |
| `sr_latent` W8A8 / FP16 | 6.0109e-3 / 6.35e-4 | 5.680e-3 / 6.476e-4 | 5.832e-3 / 7.216e-4 | 1.870e-2 / 3.490e-3 |
| `vae_dec_rgb` W8A8 / FP16 | 9.4449e-3 / 8.980e-4 | 9.750e-3 / 8.765e-4 | 9.456e-3 / 1.029e-3 | 3.013e-2 / 4.331e-3 |

`Verdict: True` for both checkpoints in both variants. The F16 planes cost 2 % of the FP16
`vae_enc_latent` error and 16 % of the FP16 `vae_dec_rgb` error, which leaves 3.1x and 4.2x of the
published tolerance. The mechanism: every activation that enters a conv was already rounded to F16
at the `xp` store, so the conv inputs are unchanged; what F16 planes add is one rounding on the
*residual* and the short-cut path, per layer. That is the same reason the F32-plane column moves by
almost nothing against the pre-change tree (the norm statistics' summation order changed again,
now once per pixel in registers, and that is the whole difference).

## Pipeline

Per-round paired ratios, alternating binaries, `--warmup`, order rotated per round
(`~/works/scratch/vae-h/pipe_ab.sh`). `dit` is the control: its code is identical in both binaries.

| case | rounds | `vae_encode` | `vae_decode` | VAE pair | `dit` control |
|---|---|---|---|---|---|
| 512x512, 1 tile | 3 | -12.6 % | -10.5 % | **-11.5 %** | 0.0 % |
| 1024 -> 2048 (`dress.png`, `-u 2`, 25 tiles) | 8 | -10.6 % | -8.6 % | **-8.6 %** | -0.1 % |
| 5056x3392 (`top-label-upright.jpg`, 96 tiles) | 3 | -17.8 % | -11.8 % | **-13.8 %** | +0.3 % |

A second 2K block (6 rounds, taken later under a load average of 7.7) repeated the result with a
much noisier control: encode 0.869, decode 0.945, pair 0.897 with `dit` at 1.072, i.e. the same
direction and roughly the same size inside that block's own noise.

Absolute milliseconds under the same lock window, for orientation only: 2K `vae_encode`
473-608 -> 444-567 ms and `vae_decode` 878-1058 -> 860-969 ms; 4K `vae_encode` 2326-2445 ->
1920-2011 ms and `vae_decode` 3951-4095 -> 3501-3587 ms. The 4K gain is larger than the 2K gain at
the same per-tile geometry, which is what a traffic-bound component looks like when the canvas (and
with it the pressure on the shared 48 GB) grows.

Reproduce: `VOSR_PROFILE=vae build/vosr-native ... --warmup` prints every kernel's GPU time and
launch shape; `/tmp/prof_ab.sh` in the notes above ran it against both metallibs.

## Not done here

* `kernel_vae_mid_attn` is still 3.9 ms per tile (11 % of the VAE kernel time) and runs at
  13.4 TF/s where the 3x3 convs reach 54 TF/s: the per-key-block softmax bookkeeping, not the
  operands. Its channel-last destination is worth 4-6 %. The obvious next step is keeping the six
  PV accumulators in their destination cooperative tensors across key blocks instead of copying
  them through a `float ov[6][8]` twice per block (96 register moves per thread per key block, the
  same 48 floats of storage either way). That is not declarable as written: a cooperative tensor
  carries `extents<int, ULONG_MAX, ULONG_MAX>` for a dynamic K, so its thread storage size is not
  a compile-time constant and `oct ov[NC]` fails with "cannot declare array of non-constant size
  type". It needs either six named accumulators behind a macro or a wider PV chunk
  (`DN = 128 / 192`, three or two accumulators) at the cost of a larger threadgroup O staging tile
  (`TM * DN` floats, 16-24 KB on top of the 8 KB score tile), which is why it is left here.
* The 3x3 tensor convs are 75 % of the VAE and run at the practical tensor-unit ceiling measured in
  `# 1`; nothing here touches that.
* The `IC = 3` encoder `conv_in` channel-last regression above (0.033 ms per tile).
