# Half-precision intermediate activations in the DiT / DINOv2 stages

Owner of this change: Subagent E. Files: `shaders/convrot_gemm.metal`, `shaders/dit_attn.metal`,
`src/dit.cpp`, `src/dinov2.cpp`, `src/vosr_model.h`. `shaders/vae_ops.metal` and `src/vae.cpp` are
not touched.

## What changed

**1. Every non-residual intermediate activation of the W8A8 path is `half`.**

Each of those buffers is written by exactly one int8 GEMM and read back by exactly one row kernel,
so the dtype is invisible outside that pair:

| buffer | shape at B = 8 | before | after | written by | read by |
|---|---|---|---|---|---|
| `qkvbuf` | `[8192, 4608]` | 151 MB | 75.6 MB | qkv GEMM | `kernel_vosr_qkv_prep_f16in` |
| `caq` / `cakv` | `[8192, 1536]` / `[8192, 3072]` | 50 + 101 MB | 25 + 50 MB | q / kv GEMM | `kernel_vosr_ca_qkv_prep_f16in` |
| `x12` | `[8192, 8192]` | 268 MB | 134 MB | w12 GEMM | `kernel_swiglu_quantize_i8_convrot_f16in` |
| `attn` / `caout` | `[8192, 1536]` | 50 MB | 25 MB | `kernel_flash_attn_nax_d64_f16out` | `kernel_quantize_i8_convrot_f16in` |
| `ffn` (DINOv2) | `[8256, 4096]` | 135 MB | 67.6 MB | fc1 GEMM | `kernel_gelu_quantize_i8_convrot_f16in` |
| `m1` (mlp_ca) | `[8192, 4608]` | 151 MB | 75.6 MB | fc1 GEMM | `kernel_gelu_quantize_i8_convrot_f16in` |

The residual stream `x`, the final-layer input, `z_ca` and every FP16-checkpoint buffer stay f32;
the FP16 weight path is byte-for-byte the path it was (it is the parity cross check). Kernels are
templated on the buffer dtype and instantiated under both names, so `kernel_quantize_i8_convrot`
(f32) and `kernel_quantize_i8_convrot_f16in` (half) share one body; the host picks by checkpoint
dtype. Debug taps (`VOSR_DUMP_DIR`) are converted back to f32 on the host, so every `dit_*.bin` /
`dino_*.bin` tap keeps its documented dtype.

**2. The half GEMM epilogue stages through threadgroup memory.**
`matmul2d`'s cooperative tile store requires the destination element type to equal the accumulator
type, so a half destination cannot use `out.store()`. Storing one half per element instead measured
**30% slower than the f32 store** in the pipeline (a 32-lane 2-byte store moves 64 B where the
tensor store moves 512 B), which is more than the halved write saves. The epilogue now writes the
tile to a threadgroup `half stage[TM*TN]` (16 KB) and copies it out as 16-byte vectors
(`kernel_mul_mm_i8_convrot_f16out_64x128`). That costs +5..10% over the f32 kernel instead of +30%.

## Measured effect

Interleaved A/B, `fornace-gpu-lock` held, minima over alternating dispatches in one process
(`~/works/scratch/vosr-e/gemmbench.mm`, GEMM + its consumer row kernel, `rows = 8192`):

| block flow | f32 | half | |
|---|---|---|---|
| w12 GEMM -> SwiGLU quantize | 3.190 ms | 3.087 ms | -3.3% |
| qkv GEMM -> quantize | 2.929 ms | 2.721 ms | -7.7% |
| caq GEMM -> quantize | 1.214 ms | 1.129 ms | -7.6% |
| cakv GEMM -> quantize | 1.834 ms | 1.854 ms | +1.1% |

Per-dispatch minima in the real pipeline (interleaved runs, `VOSR_PROFILE=all`, 2K, B = 8):

| kernel | before | after |
|---|---|---|
| `kernel_swiglu_quantize_i8_convrot` `[8192, 8192]` | 0.569 ms | 0.322 ms (-43%) |
| `kernel_vosr_qkv_prep_f16` (B = 8) | 0.415 | 0.271 (-35%) |
| `kernel_vosr_ca_qkv_prep_f16` (B = 8) | 0.419 | 0.272 (-35%) |
| `kernel_quantize_i8_convrot` `[8192, 1536]` | 0.107 | 0.072 (-33%) |
| `kernel_flash_attn_nax_d64` `g16x24x8` | 1.025 | 1.082 (+5.6%) |
| `kernel_mul_mm_i8_convrot_64x128` (half dst) | 1.856 | 1.946 (+5%) |

The row kernels land on the traffic model exactly (SwiGLU: 302 MB / 0.569 ms = 531 GB/s before,
168 MB / 0.322 ms = 522 GB/s after), i.e. they are now at the same bandwidth floor with half the
bytes.

End to end, paired runs, pristine `3b2c6bf` vs this tree, W8A8 checkpoint, `fornace-gpu-lock`
(the machine was shared with other sessions, so each pair is one run of each build back to back and
the per-pair ratio is the statistic):

| case | `dit` before | `dit` after | per-pair ratio |
|---|---|---|---|
| 2K (25 tiles, B = 8), 5 pairs | 2409 / 2272 / 2301 / 2268 / 2320 ms | 2246 / 2297 / 2285 / 2058 / 2108 ms | 1.072, 0.989, 1.007, 1.102, 1.101 (median **1.072**) |
| 4K (96 tiles, B = 8), 3 pairs | 8629 / 8914 / 8894 ms | 8098 / 8068 / 8285 ms | 1.066, 1.105, 1.074 (median **1.074**) |

So the DiT stage is ~7% faster at both resolutions. `dinov2` moves by 0 to -6% (it is dominated by
its GEMMs, whose weight matrices are 3 to 7 MB and already resident in the 48 MB SLC).

## Parity (512x512, `scripts/bench_and_verify.py --only parity`)

Both checkpoints pass every tap. W8A8:

| tap | before | after | tolerance |
|---|---|---|---|
| `dino_layer17` | 2.350e-02 | 2.327e-02 | 6.90e-02 |
| `dino_z_ca` | 1.898e-02 | 1.843e-02 | 5.50e-02 |
| `dit_u_out` | 3.009e-03 | 3.074e-03 | 9.91e-03 |
| `sr_latent` | 5.679e-03 | 5.801e-03 | 1.87e-02 |
| `vae_dec_rgb` | 1.031e-02 | 9.917e-03 | 3.01e-02 |

Rounding the intermediates to half costs about 2% of the `dit_u_out` error budget, i.e. it stays
far below the per-row int8 activation quantization it feeds (published PyTorch error x 3 is the
tolerance). The FP16 checkpoint is unchanged (identical f32 path) and still passes. Output is
bit-identical across `--batch-tiles 1 / 2 / 4 / 8` (PNG sha256 equal), so the new buffer layout is
batch-count independent.

## Two requested optimizations that measured as losses, and are not in the tree

**`kernel_mul_mm_i8_convrot_128x128` (TM 128, TN 128, NSG 8) loses to 64x128 on this GPU.**
Interleaved A/B, same metallib on both sides, 8-20 iterations per shape, all DiT and DINOv2 GEMM
shapes at `rows = 1024 / 2048 / 4096 / 8192 / 8200 / 8256`:

| shape | 64x128 | 128x128 | |
|---|---|---|---|
| qkv `k=1536 n=4608 rows=8192` | 1.298 ms (89 TF/s) | 1.719 ms (68 TF/s) | 0.76x |
| w12 `k=1536 n=8192 rows=8192` | 2.135 (97) | 2.890 (71) | 0.74x |
| proj `k=1536 n=1536 rows=1024` | 0.078 (62) | 0.146 (33) | 0.53x |
| dino fc1 `k=1024 n=4096 rows=8192` | 0.677 (102) | 1.026 (67) | 0.66x |
| ca fc2 `k=4608 n=1536 rows=8192` | 1.015 (114) | 1.176 (99) | 0.86x |

128x128 is 1.05x to 1.88x slower everywhere (output bit-identical, `relL2 = 0`). A 256-thread
threadgroup occupies one GPU core, so two 128-thread groups no longer co-reside and the second
simdgroup wave cannot overlap. The instantiation is kept (with this note) but the host dispatches
64x128.

**Activating `convrot_swizzle` for `nM % 8 != 0` (the DINOv2 `B * 1025` rows) is a small loss.**
The premise is right: `nM = 16B + 1` is never a multiple of `GROUP_M`, so every DINOv2 GEMM and
DiT `cross_attn.kv_linear` fall back to row-major. But the swizzle saves *weight* re-reads, and
those weight matrices are 3 to 7 MB, so they stay in the 48 MB SLC between activation panels: with
the tail-aware mapping the same GEMMs measure **3.5% slower** (mean ratio 1.035 over 13 shapes x
`rows = 8256`; the `rows = 8192` null control, where the mapping is bit-identical, measures 1.000).
Reverted.

**Larger attention key blocks lose too.** `BK = 64` (instead of 32) measured 1.028 -> 1.075 ms on
`g16x24x8` (-4.4%, interleaved in-process A/B on the same input) - the extra `sf`/`pf` fragments
push the register budget over the edge. Reverted.

## Where the DiT time actually is (2K, 25 tiles, B = 8, min per dispatch)

`dit` = 1048 ms before this change: GEMM 588, attention 236, qkv_prep 93, quantize 64, swiglu 64,
other 3. The GEMMs run at 107 to 115 TF/s, which is the int8 tensor peak of this GPU measured in
isolation, so at B = 8 the DiT is **compute** bound, not activation-bandwidth bound; that is why
halving 620 MB of intermediates per block buys ~7% and not more. Attention (236 ms, 22%) is the
next lever: it runs at 50 TF/s and a 64-key-block variant is slower, so it needs a different
decomposition (more heads per threadgroup or a wider query tile), not a bigger key block.
