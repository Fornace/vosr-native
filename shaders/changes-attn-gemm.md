# DiT attention + GEMM epilogue pass

Owner: the DiT/attention shader lane (`shaders/dit_attn.metal`, `shaders/convrot_gemm.metal`,
`src/dit.cpp`, `src/dinov2.cpp`). Measured on the M5 Max (40 GPU cores) through interleaved
in-process A/Bs under `fornace-gpu-lock`, and end to end through the real 2K pipeline.

## What was already at the hardware limit

The 2K DiT stage is 85% tensor-bound, and both halves were already at peak, which is why this pass
is small:

| what | measured | peak evidence |
|---|---|---|
| int8 ConvRot GEMM, `rows = 8192` | 88 to 105 TF/s per shape | a bare `matmul2d` loop with no swizzle, no epilogue, f32 store reaches **121 to 124 TF/s** on the same shapes (`k4096 n4096 rows8192` 124.5); the pipeline number includes the epilogue below |
| flash attention | 51 TF/s | the same kernel with every K/V load hoisted out of the key loop (`mma + softmax` only) measures 53.7 TF/s, i.e. the kernel is arithmetic bound, not load bound |
| int8 vs f16 tensor rate, same 64x128/4-simdgroup tiling | int8 121 to 124 TF/s, f16 61 to 63 TF/s | `matmul2d` half operands top out at exactly half the int8 rate |
| quantize / rms / swiglu / qkv_prep row kernels | 560 to 600 GB/s | the machine's DRAM rate is 546 GB/s, so these are at the memory floor |

Attention variants that did **not** help (all bit identical, all within noise or slower):
`BQ = 128` (8 simdgroups), `BK = 64`, `BK = 128`, 2 or 4 query fragments per simdgroup,
2 simdgroups x 2 fragments, 8 simdgroups, and dropping the `exp2` entirely (a diagnostic: 4%
faster, which bounds the whole softmax at 4% of the kernel). K/V staging through threadgroup memory
was not present in this kernel to begin with: it already read `device half` fragments directly.

## Change 1: the half GEMM epilogue stores its runs directly

`kernel_mul_mm_i8_convrot` with a half destination used to stage the 64x128 tile in 16 KB of
threadgroup memory, barrier, and copy it back out 16 bytes at a time, because the cooperative tile
store cannot retype its elements to half. But the int8 tensor op already hands every thread its
accumulators in **runs of 4 contiguous output columns of one row** (16 runs per thread for the
64x128 / 4 simdgroup instantiation, dumped from `get_multidimensional_index`), so each run converts
in place and leaves as one 8-byte store, and each run reads its weight scale, bias and gate as one
`float4` instead of three scalar loads per element.

Isolated A/B (`rows = 8192`, bias on, min of 20 to 25 interleaved dispatches, output verified bit
identical, `max |diff| = 0` on every shape):

| GEMM | staged | direct | |
|---|---|---|---|
| `dit.qkv` k1536 n4608 | 1.254 ms | **1.082** | -13.7% |
| `dit.w12` k1536 n8192 | 2.028 | **1.772** | -12.6% |
| `dit.cakv` k1536 n3072 | 0.886 | **0.749** | -15.5% |
| `dit.caq` k1536 n1536 | 0.439 | **0.390** | -11.2% |
| `dino.qkv` k1024 n3072 | 0.698 | **0.562** | -19.5% |
| `dino.fc1` k1024 n4096 | 0.920 | **0.749** | -18.6% |
| `ca.fc1` k1024 n4608 | 1.098 | **0.909** | -17.2% |

Those are the four DiT GEMMs that use the half destination (qkv, cross q, cross kv, SwiGLU w12),
i.e. 64% of the DiT GEMM time, plus the DINOv2 and mlp_ca halves.

Two variants were rejected on measurement: the same runs written with `FOR_UNROLL` over the 16
runs (register pressure, slower), and a run-vectorised version of the **f32** epilogue (3 to 10%
slower than the existing per-element loop, so the f32 path keeps its tensor store and per-element
reads). Dropping the f32 residual cooperative tensor in favour of `float4` reads is neutral
(0.961 to 0.968 ms), which is why the f32 path was left alone: it is bandwidth bound on the 32 KB
residual read plus 32 KB store per tile, not instruction bound.

## Change 2: attention keeps Q in registers and splits the key sweep

`kernel_flash_attn_nax_d64` staged Q (pre-scaled by `scale * log2(e)`) into 16 KB of threadgroup
memory and re-read it out for every one of the 32 key blocks, with a barrier. Q is loop invariant,
so it now lives in registers (16 more registers) and the threadgroup array and the barrier are
gone. The key sweep is split into `p.Sk / BK` full blocks, which read K and V through an unguarded
fragment load, plus at most one guarded tail block, so the per-fragment row guard and the score
mask disappear from the hot path (DINOv2's 1025 tokens exercise the tail).

| shape | repo | this change | |
|---|---|---|---|
| `Sq = Sk = 1024`, 24 heads, 8 tiles | 1.011 ms | **0.984** | -2.8% |
| `Sq = Sk = 1025`, 16 heads, 8 tiles | 0.706 | **0.697** | -1.3% |
| `1024`, 24 heads, 1 tile | 0.150 | **0.144** | -4.0% |

Output is bit identical on all four shapes. The kernel also drops 16 KB of threadgroup memory per
threadgroup.

## End-to-end

Interleaved ABBA A/B of the whole pipeline at 2K (same 1025-token weights, same input), under very
heavy unrelated GPU load from other sessions (DiT stage 1550 to 2150 ms against 1048 ms quiet, wall
4.7 to 5.6 s against 3.2 s quiet):

| window | `dinov2` | `dit` |
|---|---|---|
| 12 runs, dit 1550 to 2150 ms | 341 to 321 ms, **-6.1%** | 1719 to 1708 ms, -0.6% |
| 8 runs, dit 1724 to 1738 ms | 336 to 319 ms, **-5.1%** | 1729 to 1689 ms, **-2.3%** |
| 12 runs, dit 3296 to 9785 ms | 677 to 587 ms, **-13.3%** | 3296 to 3101 ms, **-5.9%** |
| 8 runs, dit 9391 to 10535 ms | 1771 to 1634 ms, **-7.8%** | 10535 to 9827 ms, **-6.7%** |

Rounding across those windows (per-round means of ABBA pairs): `dinov2` -5 to -13%, `dit` -1 to
-6%, i.e. about -4% in a moderately loaded window and larger when the GPU is saturated, which is
the expected shape of the result: the change removes work, so it shows up most when the machine is
the constraint. Even the quietest window here (dit 1550 ms against 1048 ms for an idle machine) had
other sessions running; a quiet 2K run is still needed to quote the pipeline ratio as a single
number. The kernel-level A/Bs above remain the primary evidence (they cover 64% of the DiT GEMM
time plus the attention, interleaved in one process, outputs bit identical).

## Verification

`scripts/bench_and_verify.py --only parity` (512x512, reference input and noise, both checkpoints)
passes every tap, and every tap is unchanged from the published values:

| tap | W8A8 | FP16 |
|---|---|---|
| `dino_z_ca` | 1.843e-2 | 4.950e-4 |
| `dit_u_out` | 3.327e-3 | 3.308e-4 |
| `vae_dec_rgb` | 9.223e-3 | 8.587e-4 |

## Not done here (measured or scoped, no gain found)

* **Fusing the row kernels into the GEMM epilogues.** `qkv_prep` (0.257 ms per 8-tile window),
  `ca_qkv_prep` (0.270), `swiglu` (0.291), `rms_mul_add_quant` (0.111) and the three quantizers run
  at 560 to 600 GB/s, i.e. at the DRAM floor, so the only lever is removing traffic. Fusing
  RMSNorm + RoPE into the qkv GEMM epilogue needs a cross-lane sum of squares over each head's 64
  columns (the run layout gives a thread 4 columns of 2 rows, so the 64 columns of a head live in 8
  lanes of one simdgroup), and it would add 16 KB of threadgroup traffic to a kernel that is
  compute bound at peak. Bounded at about 30 ms of the 1048 ms 2K DiT stage, not attempted.
* **SwiGLU into the w12 epilogue** would need gate and value columns (4096 apart) in one
  threadgroup and 48 KB of threadgroup staging for the 256-wide quantize blocks: bounded at about
  32 ms, not attempted.
* **A 4-simdgroup attention tile** (the only route to the last 15% of the f16 tensor rate, 62 vs
  51 TF/s) needs a threadgroup score tile and a cross-simdgroup softmax reduction; the same design
  in `kernel_vae_mid_attn` runs at 7 TF/s. Bounded at about 30 ms, not attempted.
* **Window packing**: `batch_tiles = 8` leaves a 1-tile window at 2K (25 tiles), worth about 16 ms,
  but `batch_tiles = 9` would make 4K (96 tiles) worse; a host-side rule change with an unclear
  net, left as is.
