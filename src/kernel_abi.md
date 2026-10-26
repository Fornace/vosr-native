# vosr-native host <-> shader <-> weights contract

Owner of this file: the Host Engine lane (`src/vae.cpp`, `src/dinov2.cpp`, `src/dit.cpp`,
`src/pipeline.mm`, `tools/main.mm`, `build.sh`).

Everything below is what the host code dispatches or reads today, verified against the shaders in
`shaders/` and the packed weights produced by `scripts/export_vosr_weights.py`.

## Dispatch convention

`vosr::gpu::Device::dispatch(kernel, gx, gy, gz, tx, ty, tz, params, param_bytes, {buffers...})`

- `params` is bound at `[[buffer(0)]]` when `param_bytes > 0`.
- Buffers are bound at `[[buffer(1)]]`, `[[buffer(2)]]`, ... in the listed order; a `nullptr`
  entry binds a nil buffer (absent bias/gate/residual/rope tables).
- Params structs come from `src/vosr_model.h` (`KArgsVaeConv2d`, `KArgsVaeNormPad`,
  `KArgsConvRotQuant`, `KArgsGemmI8ConvRot`, `KArgsGemmF16`, `KArgsQkvPrep`,
  `KArgsFlashAttn`) or are declared next to their dispatcher (identical layout in the shader).
- A residual buffer may alias the output buffer; bias/gate/rope buffers may not.

## Kernel map (file that dispatches it -> kernels it uses)

| host file | kernels |
| --- | --- |
| `src/vae.cpp` | `kernel_vae_pad_f16`, `kernel_vae_rmsnorm_silu_pad_f16`, `kernel_vae_rmsnorm_silu_f32`, `kernel_vae_conv2d_tensor_3x3_96x64`, `kernel_vae_conv2d_tensor_3x3_128x64`, `kernel_vae_conv2d_small_oc`, `kernel_vae_conv2d_1x1_64x64`, `kernel_vae_conv2d_1x1_small`, `kernel_vae_upsample2x_pad_f16`, `kernel_vae_mid_attn`, `kernel_gaussian_weights_2d`, `kernel_tile_accumulate`, `kernel_tile_normalize` |
| `src/dinov2.cpp` | `kernel_dino_crop_bicubic_norm`, `kernel_dino_patch_gather`, `kernel_dino_patch_embed`, `kernel_dino_cls_embed`, `kernel_strip_cls_token`, `kernel_layernorm_mul_f32`, `kernel_quantize_i8_convrot`, `kernel_mul_mm_i8_convrot_64x128`, `kernel_mul_mm_f16_64x128`, `kernel_gelu_quantize_i8_convrot`, `kernel_gelu_f32`, `kernel_vosr_qkv_prep_f16`, `kernel_flash_attn_nax_d64` |
| `src/dit.cpp` | `kernel_dit_x_embed`, `kernel_dit_final_unpatchify`, `kernel_rms_mul_add_quantize_i8_convrot`, `kernel_rms_mul_add_f32`, `kernel_swiglu_quantize_i8_convrot`, `kernel_quantize_i8_convrot`, `kernel_mul_mm_i8_convrot_64x128`, `kernel_vosr_qkv_prep_f16`, `kernel_vosr_ca_qkv_prep_f16`, `kernel_flash_attn_nax_d64`, `kernel_gaussian_weights_2d`, `kernel_tile_accumulate`, `kernel_tile_normalize` |
| `src/pipeline.mm` | `kernel_bicubic_resize_rgb`, `kernel_wavelet_blur_h`, `kernel_wavelet_blur_v_combine` |

The exact parameter and buffer lists are in the header comment of each dispatcher's file.

## Grid / threadgroup shapes

| kernel | grid | threads |
| --- | --- | --- |
| `kernel_mul_mm_i8_convrot_64x128`, `kernel_mul_mm_f16_64x128` | `(ceil(n/128), ceil(rows/64), 1)` | `(128,1,1)` |
| `kernel_vae_conv2d_tensor_3x3_96x64` / `_128x64` | `(ceil(OW/64)*OH, ceil(OC/TM), 1)`, TM = 96 / 128 | `(128,1,1)` |
| `kernel_vae_conv2d_small_oc` | `(OH, 1, 1)` | `(256,1,1)` |
| `kernel_vae_conv2d_1x1_64x64` | `(ceil(N/64), ceil(OC/64), 1)` | `(128,1,1)` |
| `kernel_vae_conv2d_1x1_small` | `(ceil(N/256), 1, 1)` | `(256,1,1)` |
| `kernel_vae_rmsnorm_silu_pad_f16`, `kernel_vae_pad_f16` | `(PH, 1, 1)` | `(256,1,1)` |
| `kernel_vae_rmsnorm_silu_f32` | `(H, 1, 1)` | `(256,1,1)` |
| `kernel_vae_upsample2x_pad_f16` | `(2H+2, 1, 1)` | `(256,1,1)` |
| `kernel_vae_mid_attn` | `(ceil(N/32), 1, 1)` | `(128,1,1)` |
| `kernel_gaussian_weights_2d` | `(th, 1, 1)` | `(256,1,1)` |
| `kernel_tile_accumulate` | `(C, th, 1)` | `(128,1,1)` |
| `kernel_tile_normalize` | `(C, 1, 1)` | `(256,1,1)` |
| `kernel_layernorm_*`, `kernel_rms_mul_add_*`, `kernel_quantize_i8_convrot`, `kernel_swiglu_quantize_i8_convrot`, `kernel_gelu_*` | `(rows, 1, 1)` | `(256,1,1)` |
| `kernel_vosr_qkv_prep_f16`, `kernel_vosr_ca_qkv_prep_f16` | `(tokens, ceil(heads/4), batch)` | `(128,1,1)` |
| `kernel_flash_attn_nax_d64` | `(ceil(Sq/64), heads, batch)` | `(128,1,1)` |
| `kernel_dino_crop_bicubic_norm` | `(tiles, 448, 1)` | `(448,1,1)` |
| `kernel_dino_patch_gather`, `kernel_strip_cls_token` | `(tiles*1024, 1, 1)` | `(128,1,1)` |
| `kernel_dino_patch_embed` | `(ceil(tiles*1024/64), 1, 1)` | `(128,1,1)` |
| `kernel_dino_cls_embed` | `(tiles, 1, 1)` | `(256,1,1)` |
| `kernel_dit_x_embed` | `(ceil(rows/32), 1, 1)` | `(128,1,1)` |
| `kernel_dit_final_unpatchify` | `(ceil(rows/64), 1, 1)` | `(128,1,1)` |
| `kernel_bicubic_resize_rgb` | `(HO, 1, 1)` | `(256,1,1)` |
| `kernel_wavelet_blur_h`, `kernel_wavelet_blur_v_combine` | `(H, 1, 1)` | `(256,1,1)` |

## Host-side constraints that come from the kernels

- **VAE 3x3 convs** use the tensor instantiations only when `stride == 1`, `IC % 32 == 0` and
  `OC` is a multiple of the TM tile (`96` or `128`): the kernel views the padded input with an
  innermost stride equal to `p.stride`, and the tensor units need contiguous rows; and it clamps
  rather than masks out-of-range output channels, so a partial channel tile would write garbage.
  Everything else (the `IC = 3` encoder input, the `OC = 3` decoder output, the stride-2
  downsamplers) uses `kernel_vae_conv2d_small_oc` with an F32 `[OC][IC][KH*KW]` weight copy.
- **VAE 1x1 convs** use `kernel_vae_conv2d_1x1_64x64` when `OC % 64 == 0` (that kernel reads F32
  `[OC][IC]`), otherwise `kernel_vae_conv2d_1x1_small`.
- The 3x3 tensor kernels read the packed tap-major F16 weight directly; no repack pass is needed.
- The 2x upsample kernel emits `[C][2H+2][2W+2]` with a 1 px zero border, so the following conv
  declares pads `(1,1,1,1)` with `IH/IW = 2H/2W` to match `PH/PW`.
- The DiT shaders implement the 64 latent pixel training tile only (`Sq = Sk = 1024`); the
  cross-attention kernel indexes its q and kv rows with a single token count. `src/pipeline.mm`
  therefore fixes the DiT tile at 64 latent px and pads smaller inputs up to it (warning + crop
  of the final image back to the unpadded extent).
- `--noise-file` is required for bit-exact noise parity: the host RNG is splitmix64 + Box-Muller,
  not torch's Philox stream.

## Two shader bugs the host works around (both still present)

1. `kernel_layernorm_mul_quantize_i8_convrot` (`shaders/convrot_gemm.metal`) accumulates the
   variance with `s2 += (v[j] - mean)^2` **outside** its `if (active)` guard, so every inactive
   thread adds `16 * mean^2`. With `k = 1024` and 96 of 256 threads active the resulting `rstd`
   is far too small (measured scale ratio 0.76 .. 0.96 against the exact value). The host runs
   `kernel_layernorm_mul_f32` and then `kernel_quantize_i8_convrot` instead
   (`layernorm_quant_workaround` in `src/dinov2.cpp`).
2. `kernel_dino_patch_embed` (`shaders/dit_attn.metal`) runs `op.run(at, tw, acc)` without
   slicing `tw` by the column block, so every threadgroup with `tg.y > 0` recomputes columns
   0..127 while adding the bias/pos of its own block. The host drives one dispatch per 128 column
   block and offsets the weight/bias/pos/dst pointers by that block
   (`patch_embed_weight_padded` / `patch_embed` in `src/dinov2.cpp`).

Both workarounds are exact and can be removed once the shaders slice/guard correctly.

## Packed weight contract

One `.safetensors` file, produced by `scripts/export_vosr_weights.py`; names/dtypes below are what
the host reads. W8A8 tensors are `I8` with a per-output-channel F32 scale named
`<weight>_scale` (the host also accepts `<weight>.scale` and `<stem>.scale`).

### VAE (prefix `vae.`, folded by the packer)

- 3x3 convs: `F16 [9][OC][IC]` (tap major, tap = `ky*3 + kx`); 1x1 convs: `F16 [OC][IC]`
- biases `F32 [OC]`, RMSNorm2D gammas `F32 [C]` (`*.norm1.gamma`, `*.norm2.gamma`,
  `*.norm_out.gamma`, attention `*.norm.gamma`)
- `vae.encoder.conv_out` already carries `quant_conv[:16]` and `(z - mean) / std`
- `vae.post_quant_conv` already carries `z * std + mean`
- paths: `encoder.conv_in`, `encoder.down_blocks.{0,1,3,4,6,7,9,10}`,
  `encoder.down_blocks.{2,5,8}.resample.1`, `encoder.down_blocks.{3,6}.conv_shortcut`,
  `encoder.mid_block.{resnets.0,resnets.1,attentions.0}`, `encoder.norm_out.gamma`,
  `encoder.conv_out`, `post_quant_conv`, `decoder.conv_in`, `decoder.mid_block.*`,
  `decoder.up_blocks.{0..3}.resnets.{0,1,2}`, `decoder.up_blocks.1.resnets.0.conv_shortcut`,
  `decoder.up_blocks.{0,1,2}.upsamplers.0.resample.1`, `decoder.norm_out.gamma`,
  `decoder.conv_out`
- channel map (verified against the checkpoint): decoder `up_blocks.1.resnets.0` is
  `192 -> 384` (only rank-changing resblock with a `conv_shortcut`), `up_blocks.2.resnets.*` are
  `192 -> 192`, `up_blocks.3.resnets.*` are `96 -> 96`

### DINOv2 blocks 0..17 (prefix `dino.`)

- `dino.pos_embed_448` F32 `[1025][1024]` (already bicubically resampled to the 32x32 patch grid,
  with `cls_token` added to row 0), `dino.patch_embed.weight` F32 `[1024][588]`,
  `dino.patch_embed.bias` F32 `[1024]`
- `dino.blocks.{b}.norm1.weight`, `norm2.weight` F32 `[1024]` (no bias: folded)
- `attn.qkv.weight` I8/F16 + `_scale`, `attn.qkv.bias` (carries `W @ norm1.bias`),
  `attn.proj.weight` + `_scale` (`ls1` folded into rows), `attn.proj.bias` (`* ls1`),
  `mlp.fc1.weight` + `_scale`, `mlp.fc1.bias` (carries `W @ norm2.bias`),
  `mlp.fc2.weight` + `_scale` (`ls2` folded), `mlp.fc2.bias` (`* ls2`)
- there is no `dino.norm.*`: DINOv2-L has 24 blocks and `layer_dinov2b_list = [17]` selects the
  block-17 output, so `venc.norm` is never applied (verified against the reference taps)
- `dino.blocks.0.attn.qkv.weight` dtype selects the mode: `I8` = W8A8 ConvRot, `F16` = FP16

### DiT (prefix `dit.`, W8A8 required)

- `dit.x_embedder.weight` F32 `[1536][128]`, `.bias`; `dit.final_layer.linear.weight` F32
  `[64][1536]`, `.bias`; `dit.feat_rope.cos`, `.sin` F32 `[1024][64]`
- `dit.layer_norm.weight` F32 (bias folded into `dit.mlp_ca.fc1.bias`, eps 1e-5);
  `dit.mlp_ca.fc{1,2}.weight` I8 + `_scale`, `.bias`
- per block: `attn.qkv`, `attn.proj`, `cross_attn.q_linear`, `cross_attn.kv_linear` (k rows then
  v rows), `cross_attn.proj`, `mlp.w12`, `mlp.w3` (I8 + `_scale`) with their `.bias`; `attn.q_norm`
  / `attn.k_norm` / `cross_attn.q_norm` / `cross_attn.k_norm` F32 `[64]`; `t1_f0_msa`, `t1_f1_msa`,
  `t1_gate_msa`, `t1_f0_mlp`, `t1_f1_mlp`, `t1_gate_mlp` F32 `[1536]`; multi-step extra
  `scale_shift_table`, `norm1.weight`, `norm2.weight`
- `dit.final_layer.t1_f0`, `t1_f1` F32 `[1536]`; multi-step extra `t_embedder.mlp.{0,2}`,
  `t_block.1`, `adaLN_modulation.1`, `norm_final.weight`
- `t1_*` = the fused modulation at `t = 1.0`: `f0 = norm_weight * (1 + scale)`, `f1 = shift`,
  `gate` as-is. If they are missing the host builds the same values from `t_embedder` /
  `t_block` / `scale_shift_table` / `adaLN_modulation`.

## Measured parity and speed (M5 Max, `build/test_ref` taps, 512x512 single tile)

| tap | rel-L2 | note |
| --- | --- | --- |
| `vae_enc_latent.bin` | 1.78e-2 | F16 conv activations (shader design) |
| `dino_z_ca.bin` | 1.86e-2 | W8A8 ConvRot |
| `dit_u_out.bin` | 2.84e-3 | W8A8 ConvRot |
| `sr_latent.bin` | 6.2e-3 | |
| `vae_dec_rgb.bin` | 3.38e-2 | F16 conv activations; output Pearson r = 0.9985 vs reference |

Set `VOSR_DUMP_DIR=<dir>` to also write the intermediate taps used above
(`dino_input_448.bin`, `dino_layer17.bin`, `dit_x_embed.bin`, block-0 taps, ...).

Stage times for a 512x512 single tile run: VAE encode 260 ms, DINOv2 + mlp_ca 32 ms, DiT 80 ms,
VAE decode 50 ms, wavelet 1.3 ms (423 ms of GPU stages, 0.5 s wall). 1280x1280 (9 tiles) 2.0 s.
512 -> 2048 (4x, 25 tiles) 18.8 s; the remaining cost is dominated by the three stride-2
downsample convs, which have no tensor-unit path yet, and by the 1536 px VAE tile.
