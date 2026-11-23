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
| `src/vae.cpp` | `kernel_lt_pad_f32_{64,128,256}`, `kernel_lt_up2x_f32_{64,128,256}`, `kernel_lt_cat_f32`, `kernel_lt_catpad_f32`, `kernel_lt_poly2_f32`, `kernel_lt_dec_in_16`, `kernel_lt_enc_in_3` (LightTAE stages, see below), `kernel_vae_pad_f16`, `kernel_vae_pad_f16_cl_f32_16`, `kernel_vae_norm_pad_cl_f32_{96,192,384}`, `kernel_vae_rmsnorm_cl_f32_384`, `kernel_vae_poly2_cl_f32_{96,192,384}`, `kernel_vae_up2x_cl_f32_{192,384}`, `kernel_vae_conv2d_tensor_3x3_96x64_f32` / `_96x64_k16_f32` / `_128x64_f32` / `_16x64`, `kernel_vae_conv2d_small_oc`, `kernel_vae_conv2d_small_oc_cl_f32`, `kernel_vae_conv2d_1x1_64x64_f32`, `kernel_vae_conv2d_1x1_qkv_f32`, `kernel_vae_conv2d_1x1_small_cl_f32`, `kernel_vae_mid_attn_split_f32` with `kernel_vae_mid_attn_merge_f32`, `kernel_gaussian_weights_2d`, `kernel_tile_accumulate`, `kernel_tile_normalize`, `kernel_crop_2d_f32` (the `_f16` twins are the same kernels for the F16 inter-layer planes; `VAE_ACT_INST` in `shaders/vae_ops.metal` emits both) |
| `src/dinov2.cpp` | `kernel_dino_crop_bicubic_norm`, `kernel_dino_patch_gather`, `kernel_dino_patch_embed`, `kernel_dino_cls_embed`, `kernel_strip_cls_token`, `kernel_layernorm_mul_f32`, `kernel_quantize_i8_convrot`, `kernel_mul_mm_i8_convrot_64x128`, `kernel_mul_mm_f16_64x128`, `kernel_gelu_quantize_i8_convrot`, `kernel_gelu_f32`, `kernel_vosr_qkv_prep_f16`, `kernel_flash_attn_nax_d64` |
| `src/dit.cpp` | `kernel_dit_x_embed`, `kernel_dit_final_unpatchify`, `kernel_rms_mul_add_quantize_i8_convrot`, `kernel_rms_mul_add_f32`, `kernel_swiglu_quantize_i8_convrot`, `kernel_swiglu_f32`, `kernel_quantize_i8_convrot`, `kernel_mul_mm_i8_convrot_64x128`, `kernel_mul_mm_f16_64x128`, `kernel_vosr_qkv_prep_f16`, `kernel_vosr_ca_qkv_prep_f16`, `kernel_flash_attn_nax_d64`, `kernel_gaussian_weights_2d`, `kernel_tile_accumulate`, `kernel_tile_normalize` |
| `src/pipeline.mm` | `kernel_bicubic_resize_rgb`, `kernel_wavelet_blur_h`, `kernel_wavelet_blur_v_combine` |

The exact parameter and buffer lists are in the header comment of each dispatcher's file.

## Grid / threadgroup shapes

| kernel | grid | threads |
| --- | --- | --- |
| `kernel_mul_mm_i8_convrot_64x128`, `kernel_mul_mm_f16_64x128` | `(ceil(n/128), ceil(rows/64), 1)` | `(128,1,1)` |
| `kernel_vae_conv2d_tensor_3x3_96x64` / `_96x64_k16` / `_128x64` / `_16x64` | `(ceil(OW/64)*OH, ceil(OC/TM), 1)`, TM = 96 / 96 / 128 / 16 | `(128,1,1)` |
| `kernel_vae_conv2d_tensor_3x3_64x64` / `_64x64_k16` | `(ceil(OW/64)*OH, ceil(OC/64), 1)` (LightTAE's OC = 64, 128, 256) | `(128,1,1)` |
| `kernel_lt_pad_*_C` | `(ceil((W+2)*(C/4)/256), H+2, 1)` | `(256,1,1)` |
| `kernel_lt_up2x_*_C` | `(ceil(2W*(C/4)/256), 2H, 1)` | `(256,1,1)` |
| `kernel_lt_cat_*`, `kernel_lt_catpad_*` | `(ceil(W*16/256), H, 1)` / `(ceil((W+2)*16/256), H+2, 1)` | `(256,1,1)` |
| `kernel_lt_poly2_*` | `(ceil(SW*16/256), SH*4, 1)` | `(256,1,1)` |
| `kernel_lt_dec_in_16` | `(ceil((W+2)*4/256), H+2, 1)` | `(256,1,1)` |
| `kernel_lt_enc_in_3` | `(ceil((W+2)/256), H+2, 1)` | `(256,1,1)` |
| `kernel_vae_conv2d_small_oc`, `_small_oc_cl_*` | `(ceil(OW/256), OH, OC)`, or `(ceil(OW/256), OH, 1)` when `IC == 3 && OC <= 128` or `OC == 3 && IC % 32 == 0` | `(256,1,1)` |
| `kernel_vae_conv2d_1x1_64x64_*` | `(ceil(N/64), ceil(OC/64), 1)` | `(128,1,1)` |
| `kernel_vae_conv2d_1x1_qkv_*` | 3 dispatches, `(ceil(N/64), C/64, 1)` with the weight rows, bias and destination plane of q / k / v | `(128,1,1)` |
| `kernel_vae_conv2d_1x1_small_cl_*` | `(ceil(N/256), 1, 1)` | `(256,1,1)` |
| `kernel_vae_norm_pad_cl_*_{96,192,384}` | `(ceil(PW/8), PH, 1)`, one simdgroup per output pixel | `(256,1,1)` |
| `kernel_vae_rmsnorm_cl_*_384` | `(ceil(W/8), H, 1)` | `(256,1,1)` |
| `kernel_vae_pad_f16`, `kernel_vae_pad_f16_cl_*_16` | `(ceil(PW/256), PH, 1)`, one thread per output pixel | `(256,1,1)` |
| `kernel_vae_poly2_cl_*_{96,192,384}` | `(ceil(SW*(C/4)/256), SH*4, 1)`, row index `ry * 4 + poly`, one thread per 4-channel word | `(256,1,1)` |
| `kernel_vae_up2x_cl_*_{192,384}` | `(ceil((2W+2)*(C/4)/256), 2H+2, 1)`, one thread per 4-channel word | `(256,1,1)` |
| `kernel_vae_mid_attn_*` | `(ceil(N/32), 1, 1)` | `(256,1,1)` |
| `kernel_gaussian_weights_2d` | `(th, 1, 1)` | `(256,1,1)` |
| `kernel_tile_accumulate`, `kernel_crop_2d_f32` | `(C, th, 1)` | `(128,1,1)` |
| `kernel_tile_normalize` | `(ceil(H*W/256), C, 1)`, or `(C, 1, 1)` for the single-channel plane walk that `src/dit.cpp` still launches | `(256,1,1)` |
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

- **VAE convs read the packed F16 weights straight out of the mmap.** There is no host-side
  staging or dtype conversion: `kernel_vae_conv2d_tensor_3x3_*` and `kernel_vae_conv2d_small_oc`
  read the tap-major `F16 [KH*KW][OC][IC]` array, `kernel_vae_conv2d_1x1_64x64` and
  `kernel_vae_conv2d_1x1_small` read `F16 [OC][IC]`.
- **VAE conv input planes are channel last.** `xp` is `F16 [PH][PW][IC]` (polyphase
  `[4][SH][SW][IC]`), so a pixel's channels are one contiguous word and both operands of the 3x3
  tensor conv are stride 1 along the contraction axis. Every writer produces that layout:
  `kernel_vae_norm_pad_cl_*` (norm+SiLU+pad), `kernel_vae_poly2_cl_*` (stride 2),
  `kernel_vae_up2x_cl_*` and `kernel_vae_pad_f16{,_cl_*_16}` (`conv_in`, `C = 3 / 16`). A new
  writer or reader cannot pick its own layout.
- **VAE inter-layer planes are channel last too, `[H][W][C]`, in `float` or `uint16_t`
  (F16).** `s.cur`, `s.nxt`, `s.tmp` and `s.skip` in `src/vae.cpp` hold one `VaeAct` per element
  and every kernel that touches them is instantiated twice (`VAE_ACT_INST` in
  `shaders/vae_ops.metal`, name suffix `_f32` / `_f16`); the host picks the family with
  `ACT_SUF` from the `VaeAct` typedef and cannot mix widths inside a build. Only the tile boundary
  stays planar F32: `s.in`, written by `kernel_crop_2d_f32` and read by the encoder's
  `kernel_vae_pad_f16` (planar) or the decoder's `kernel_vae_conv2d_1x1_small_cl_*`, and `s.out`,
  written by the two `conv_out` kernels in planes for `kernel_tile_accumulate`. The planes come in
  two widths, so the host must bound-check them: the largest is
  `96 * max_pix` elements for `cur`/`nxt`/`tmp` and `48 * max_pix` for `skip` (a 96-channel plane
  at the full tile, a 192-channel one at a quarter of it), and
  `xp`'s `192 * (tile + 4)^2` halves also carry the attention's `[3][N][C]` F16 qkv staging.
- **VAE 3x3 convs** use the tensor instantiations when `IC % 32 == 0` or (`IC == 16` and
  `OC % 96 == 0`) and `OC` is a multiple of the TM tile (`96`, `128`, or `16` for the `OC = 16`
  encoder output). Every inter-layer conv writes its result and reads its residual channel last
  (`[OH][OW][OC]`); the `OC = 16` and `OC = 3` `conv_out` kernels are the only planar ones, and
  the host passes that choice down as `dst_cl` (`run_conv3`). The store is per element for both
  layouts, so a ragged `OC` tile is masked instead of clamped. Stride 1 reads the zero-padded
  `[PH][PW][IC]` plane directly; stride 2 reads the polyphase `[4][OH+1][OW+1][IC]` plane that
  `kernel_vae_poly2_cl_*` writes (each tap then lands on one contiguous phase). The `IC = 3`
  encoder input uses the channel-last instantiation of `kernel_vae_conv2d_small_oc`, the `OC = 3`
  decoder output its planar one.
- **VAE 1x1 convs** use `kernel_vae_conv2d_1x1_64x64_*` when `OC % 64 == 0` (the tensor op's
  dynamic K), otherwise `kernel_vae_conv2d_1x1_small_cl_*`. Both read `x` as `[N][IC]` and write
  `[N][OC]`, so the contraction axis is stride 1.
- **VAE mid-block attention**: `to_qkv` (`3C -> 3C`) is dispatched as three stacked `[C][C]`
  matrices by `kernel_vae_conv2d_1x1_qkv_*`, each writing its own `[N][C]` **F16** plane of the
  `xp` scratch buffer (the weight rows and bias of plane `p` are the rows `[pC, (p+1)C)` of the
  packed matrix, which is how q, k and v are stacked). There is no `[3C][N] -> [3][N][C]`
  transpose kernel any more. `kernel_vae_mid_attn_*` reads that staging (channel axis contiguous,
  the contraction axis of both matmuls) and writes the channel-last plane the next `proj` reads.
  It needs `3 * N * C` halves, i.e. less than the `192 * (tile + 4)^2` the conv path allocates for
  a 512 px tile.
- **`kernel_vae_conv2d_small_oc`'s two fast paths** (`IC == 3 && OC <= 128`, `OC == 3 &&
  IC % 32 == 0`) accumulate every output channel of a pixel in one thread, so only the z = 0
  threadgroups do work and the host launches `gz = 1`. Their threads reach every threadgroup
  barrier even past the last column (the address is clamped and only the stores are skipped).
  The `IC == 3` path is selected only by the `_cl` instantiation (channel-last destination) and
  the `OC == 3` path only by the planar one; a shape that arrives with the wrong destination
  layout aborts in `run_conv3` instead of writing the wrong order.
- **VAE tiling** uploads the whole padded image (`[3][Hp][Wp]`) and the whole latent
  (`[16][lh][lw]`) once and dispatches `kernel_crop_2d_f32` per tile, so no tile data crosses the
  host/GPU boundary; up to 8 tiles share one `dev.begin()` / `dev.commit()` pair (the dispatches
  in an encoder are serial and each is preceded by a buffer barrier). A host copy cannot be
  batched that way: it would overwrite the tile input of an uncommitted command buffer.
- The 2x upsample kernel emits channel-last `[2H+2][2W+2][C]` with a 1 px zero border, so the
  following conv
  declares pads `(1,1,1,1)` with `IH/IW = 2H/2W` to match `PH/PW`.
- **Row-kernel dispatch grid.** `kernel_quantize_i8_convrot`,
  `kernel_rms_mul_add_quantize_i8_convrot`, `kernel_layernorm_mul_quantize_i8_convrot`,
  `kernel_swiglu_quantize_i8_convrot` and `kernel_gelu_quantize_i8_convrot` pack several token
  rows into one 256-thread threadgroup (`ConvRotLane` in `shaders/convrot_gemm.metal`): 16
  lane-groups of 16 values cover 16 256-value blocks, a `k`-wide row uses `ceil(k/256)` of them
  and the remaining lane-groups take the next row. Their grid is
  `ceil(rows / convrot_rows_per_tg(k))` (`src/vosr_model.h`), i.e. 2 rows per threadgroup at
  `k = 1536`, 4 at `k = 1024`, 1 at `k >= 4096`; the kernel also guards a partial last
  threadgroup, so passing `rows` stays correct but launches threadgroups that exit at once. The
  `_f32` row kernels (`kernel_rms_mul_add_f32`, `kernel_layernorm_mul_f32`,
  `kernel_swiglu_f32`, `kernel_gelu_f32`) are still one row per threadgroup, grid `rows`.
- **DiT weight dtype selects the path**: `dit.blocks.0.attn.qkv.weight` `I8` = W8A8 ConvRot
  (`kernel_rms_mul_add_quantize_i8_convrot` + `kernel_mul_mm_i8_convrot_64x128` +
  `kernel_swiglu_quantize_i8_convrot`, per-row activation scales), `F16` =
  `kernel_rms_mul_add_f32` + `kernel_mul_mm_f16_64x128` + `kernel_swiglu_f32` (f32 activations,
  no quantization, no weight scales). Anything else aborts.
- The DiT shaders implement the 64 latent pixel training tile only (`Sq = Sk = 1024`); the
  cross-attention kernel indexes its q and kv rows with a single token count. `src/pipeline.mm`
  therefore fixes the DiT tile at 64 latent px and pads smaller inputs up to it (warning + crop
  of the final image back to the unpadded extent).
- `--noise-file` is required for bit-exact noise parity: the host RNG is splitmix64 + Box-Muller,
  not torch's Philox stream.
- One process holds one weight file: `-i/-o` repeat to run several images through the same warm
  model and GPU workspace.

## Shader bugs that used to need host workarounds (both fixed in the shaders)

1. `kernel_layernorm_mul_quantize_i8_convrot` (`shaders/convrot_gemm.metal`) used to accumulate
   the variance with `s2 += (v[j] - mean)^2` **outside** its `if (active)` guard, so every
   inactive thread added `16 * mean^2` and `rstd` came out far too small at `k = 1024`. The `s2`
   loop is now inside the guard, so `src/dinov2.cpp` dispatches the fused kernel directly.
2. `kernel_dino_patch_embed` (`shaders/dit_attn.metal`) used to run `op.run(at, tw, acc)` without
   slicing `tw` by the column block, so every threadgroup with `tg.y > 0` recomputed columns
   0..127. The kernel now slices its own column block, so one dispatch covers all of
   `ceil(1024/128) = 8` blocks with base pointers.

Both were verified through the DINOv2 parity tap (`dino_z_ca.bin`), which is 1.86e-2 with W8A8
and 4.95e-4 with FP16.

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

### LightTAE VAE (prefix `lighttae.`, packed by `scripts/pack_lighttae_into_vosr.py`)

The checkpoint says which VAE it carries: `lighttae.encoder.*` / `lighttae.decoder.*` run the
LightTAE (taew2_1_v2, Apache-2.0) T = 1 plan in `src/vae.cpp`; `vae.encoder.*` / `vae.decoder.*`
run the full Qwen-Image 2D VAE.  Each half is detected on its own, so a checkpoint may keep the
full encoder and replace only the decoder.  Both paths share the tile grid, the gaussian blend and
the band sink.

- tensor names keep their TAEHV module names (`lighttae.decoder.3.conv.0.weight`,
  `lighttae.encoder.17.bias`, ...), so a packed file can be read against `taehv.py` one to one
- 3x3 convs: `F16 [9][OC][IC]` tap major; 1x1 convs: `F16 [OC][IC]`; biases `F32 [OC]`
- `lighttae.encoder.2.conv.weight` is `F16 [64][64]`: `w[:, :64] + w[:, 64:]`, the first TPool over
  the four identical frames the encoder is fed
- `lighttae.encoder.17` carries `(z_raw - wan_mean) / wan_std` folded into its rows and bias
- `lighttae.dec.latents_mean` / `lighttae.dec.latents_std` are `F32 [16]`, the Wan 2.1 latent
  statistics the decoder input kernel applies (`z * std + mean`, then `tanh(x / 3) * 3`)
- a mem-block that runs at T = 1 has a zero past plane: its `conv.0` weight is packed at its full
  `2 n_in` input width and `KArgsVaeConv2d.w_row` (= `2 n_in`) with `IC` = `n_in` selects the half
  that is multiplied
- `KArgsVaeConv2d` gained `w_row`, `apply_relu`, `out_scale`, `out_shift` after `clamp_m1_p1`; all
  four zero-initialise, so every full-VAE call site keeps its exact behaviour.  `apply_relu` runs
  between the residual add and the store (LightTAE's mem-block activation), and
  `out_scale` / `out_shift` add the affine that maps the decoder's `[0,1]` output to `[-1,1]`
  before `clamp_m1_p1`.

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

### DiT (prefix `dit.`)

- `dit.x_embedder.weight` F32 `[1536][128]`, `.bias`; `dit.final_layer.linear.weight` F32
  `[64][1536]`, `.bias`; `dit.feat_rope.cos`, `.sin` F32 `[1024][64]`
- `dit.layer_norm.weight` F32 (bias folded into `dit.mlp_ca.fc1.bias`, eps 1e-5);
  `dit.mlp_ca.fc{1,2}.weight` I8/F16 (+ `_scale` only for I8), `.bias`
- per block: `attn.qkv`, `attn.proj`, `cross_attn.q_linear`, `cross_attn.kv_linear` (k rows then
  v rows), `cross_attn.proj`, `mlp.w12`, `mlp.w3` (I8 + `_scale`, or F16) with their `.bias`;
  `attn.q_norm` / `attn.k_norm` / `cross_attn.q_norm` / `cross_attn.k_norm` F32 `[64]`; `t1_f0_msa`,
  `t1_f1_msa`, `t1_gate_msa`, `t1_f0_mlp`, `t1_f1_mlp`, `t1_gate_mlp` F32 `[1536]`; multi-step
  extra `scale_shift_table`, `norm1.weight`, `norm2.weight`
- `dit.final_layer.t1_f0`, `t1_f1` F32 `[1536]`; multi-step extra `t_embedder.mlp.{0,2}`,
  `t_block.1`, `adaLN_modulation.1`, `norm_final.weight`
- `t1_*` = the fused modulation at `t = 1.0`: `f0 = norm_weight * (1 + scale)`, `f1 = shift`,
  `gate` as-is. If they are missing the host builds the same values from `t_embedder` /
  `t_block` / `scale_shift_table` / `adaLN_modulation`.
- weight dtype selects the mode exactly like DINOv2: `I8` = W8A8 ConvRot, `F16` = FP16.

## Measured parity (M5 Max, `build/test_ref` taps, 512x512 single tile, reference noise)

`vosr2_w8a8_convrot.safetensors`:

| tap | rel-L2 | note |
| --- | --- | --- |
| `vae_enc_latent.bin` | 8.77e-4 | F16 conv activations, tensor-unit 3x3 incl. stride 2 |
| `dino_z_ca.bin` | 1.86e-2 | W8A8 ConvRot |
| `dit_u_out.bin` | 3.12e-3 | W8A8 ConvRot |
| `sr_latent.bin` | 5.88e-3 | |
| `vae_dec_rgb.bin` | 9.55e-3 | |

`vosr2_fp16.safetensors`:

| tap | rel-L2 | note |
| --- | --- | --- |
| `vae_enc_latent.bin` | 8.77e-4 | VAE is F16 in both files |
| `dino_z_ca.bin` | 4.95e-4 | FP16 GEMM, f32 activations |
| `dit_u_out.bin` | 3.37e-4 | FP16 GEMM, f32 activations |
| `sr_latent.bin` | 6.35e-4 | |
| `vae_dec_rgb.bin` | 8.19e-4 | |

Set `VOSR_DUMP_DIR=<dir>` to also write the intermediate taps used above
(`dino_input_448.bin`, `dino_layer17.bin`, `dit_x_embed.bin`, block-0 taps, ...).

Tiled VAE (GPU crop, 8 tiles per command buffer) against the reference
`tiled_vae.tiled_decode_latent` on the same 160x160 latent, tile 512 px / overlap 64:
rel-L2 7.16e-3, i.e. the same accuracy as the untiled path. Tiled and untiled decoding differ
by 2.7e-1 in the reference too (each tile runs its own mid-block attention), so that gap is a
property of the reference tiling, not of this engine. Tiled encode/decode with the GPU crop is
bit-identical to the old host-copy path at one tile per command buffer.

## Measured speed (M5 Max)

Stage times for a 512x512 single tile run (W8A8): VAE encode 63 ms, DINOv2 + mlp_ca 31 ms, DiT
77 ms, VAE decode 49 ms, wavelet 2 ms (221 ms of GPU stages, 249 ms wall including the image
load with the weights already paged in). Several images in one invocation keep the weights and
GPU workspace warm: 512x512 FP16 runs land at 400-510 ms of wall time per image after the first.

## DiT GEMM tiling choice (measured, `kernel_mul_mm_i8_convrot_64x128` vs `_128x128`)

Real W8A8 weights, real activation sizes, min of 12 runs on the M5 Max:

| shape (k x n) | rows 1024 | rows 2048 | rows 4096 | rows 8192 |
| --- | --- | --- | --- | --- |
| 1536 x 4608 (attn.qkv) | 0.188 / 0.261 | 0.324 / 0.448 | 0.653 / 0.918 | 2.098 / 2.817 |
| 1536 x 1536 (attn.proj) | 0.095 / 0.127 | 0.134 / 0.177 | 0.249 / 0.344 | 0.700 / 0.968 |
| 1536 x 3072 (ca.kv) | 0.126 / 0.171 | 0.251 / 0.298 | 0.542 / 0.728 | 1.496 / 1.943 |
| 1536 x 8192 (mlp.w12) | 0.290 / 0.388 | 0.615 / 0.820 | 1.625 / 2.034 | 4.319 / 5.890 |
| 4096 x 1536 (mlp.w3) | 0.168 / 0.196 | 0.301 / 0.340 | 0.739 / 0.869 | 2.300 / 2.595 |

(ms, 64x128 / 128x128.) The 128-row instantiation is 15-40% slower at every shape and row
count on this GPU, including `rows >= 2048`, so the DiT keeps `kernel_mul_mm_i8_convrot_64x128`
(`kernel_mul_mm_f16_64x128` for FP16 weights).

## Reproduce the 512x512 parity table

`build/test_ref/lq_input_512.png` is the 512x512 input the reference taps were produced from
(the pipeline's own `lq_rgb.bin` tap of that run is bit-identical to `build/test_ref/lq_rgb.bin`).

```
./build.sh
./build/vosr-native -c ~/Models/vosr2-w8a8/vosr2_w8a8_convrot.safetensors \
  -i build/test_ref/lq_input_512.png -o /tmp/w8a8.png \
  --noise-file build/test_ref/noise_z.bin --dump-dir /tmp/dump-w8a8
./build/vosr-native -c ~/Models/vosr2-fp16/vosr2_fp16.safetensors \
  -i build/test_ref/lq_input_512.png -o /tmp/fp16.png \
  --noise-file build/test_ref/noise_z.bin --dump-dir /tmp/dump-fp16
```

Then compare `vae_enc_latent.bin`, `dino_z_ca.bin`, `dit_u_out.bin`, `sr_latent.bin` and
`vae_dec_rgb.bin` in each dump directory against the same-named files in `build/test_ref`
(each tap is raw little-endian float32, same shape; rel-L2 over the whole tensor).

Several images in one invocation, warm weights, one output each:

```
./build/vosr-native -c ~/Models/vosr2-fp16/vosr2_fp16.safetensors \
  -i in_a.png -o out_a.png -i in_b.png -o out_b.png
```

The per-image stage timings go to stdout (`image 1/2 ...`), the aggregate to stderr and the
final `timings (ms): ...` line to stdout.
