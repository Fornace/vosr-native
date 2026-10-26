# shader changes (Subagent 5: Metal 4.1 kernel optimization)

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
