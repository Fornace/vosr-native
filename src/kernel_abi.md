# vosr-native host <-> shader <-> weights contract

Owner of this file: the Host Engine lane (`src/vae.cpp`, `src/dinov2.cpp`, `src/dit.cpp`,
`src/pipeline.mm`, `tools/main.mm`, `build.sh`).

Everything below is what the host code actually dispatches or reads. Shader authors
(`shaders/*.metal`) and the weight packer (`scripts/*`) must match it, or the two sides must be
changed together.

## Dispatch convention

`vosr::gpu::Device::dispatch(kernel, gx, gy, gz, tx, ty, tz, params, param_bytes, {buffers...})`

- `params` is bound at `[[buffer(0)]]` when `param_bytes > 0`.
- Buffers are bound at `[[buffer(1)]]`, `[[buffer(2)]]`, ... in the listed order.
- A `nullptr` buffer entry binds a nil buffer at that index (used for absent bias/gate/residual/cos/sin).
- Params structs: `KArgsVaeConv2d`, `KArgsVaeNormPad`, `KArgsConvRotQuant`,
  `KArgsGemmI8ConvRot`, `KArgsGemmF16`, `KArgsQkvPrep`, `KArgsFlashAttn` come from
  `src/vosr_model.h`. Stage-local structs are declared at the top of each `.cpp` with identical
  layout in the shader.
- A residual buffer may alias the output buffer (in-place `x += ...`); a gate/bias buffer may not.

## Grid / threadgroup shapes used by the host

| kernel family | grid | threads |
| --- | --- | --- |
| `kernel_gemm_i8_convrot`, `kernel_gemm_f16` | `(ceil(n/128), ceil(rows/64), 1)` | `(128,1,1)` |
| `kernel_vae_conv2d` | `(ceil(OW/8), ceil(OH/8), ceil(OC/32))` | `(8,8,4)` |
| `kernel_vae_norm_pad` | `(ceil(H*W/64), 1, 1)` | `(64,1,1)` |
| `kernel_vae_upsample2x_nearest` | `(ceil(C*4*H*W/256), 1, 1)` | `(256,1,1)` |
| `kernel_vae_attn` | `(ceil(tokens/32), 1, 1)` | `(128,1,1)` |
| `kernel_layer_norm`, `..._quantize_i8_convrot`, `kernel_rms_mul_add_*`, `kernel_quantize_i8_convrot`, `kernel_swiglu_quantize_i8_convrot` | `(ceil(rows/4), 1, 1)` | `(128,1,1)` |
| `kernel_gelu`, `kernel_strip_cls_token`, `kernel_dit_final_unpatchify` | `(ceil(elems/256), 1, 1)` | `(256,1,1)` |
| `kernel_vosr_qkv_prep_f16`, `kernel_vosr_ca_qkv_prep_f16` | `(ceil(tokens/64), num_heads, batch)` | `(64,1,1)` |
| `kernel_flash_attn_nax_d64` | `(ceil(Sq/64), num_heads*batch, 1)` | `(128,1,1)` |
| `kernel_dino_crop_bicubic_norm` | `(ceil(3*out_w*out_h/256),1,1)` per tile | `(256,1,1)` |
| `kernel_dino_patch_embed` | `(ceil(dim/128), batch*tokens, 1)` | `(128,1,1)` |
| `kernel_dit_x_embed` | `(ceil(dim/128), batch*tokens, 1)` | `(128,1,1)` |
| `kernel_bicubic_resize_rgb` | `(ceil(out_w/16), ceil(out_h/8), 1)` | `(16,8,1)` |
| `kernel_wavelet_blur_h`, `kernel_wavelet_blur_v_combine` | `(ceil(W/64), H, C)` | `(64,1,1)` |

## Kernel signatures

The authoritative per-kernel parameter/buffer lists live in the header comment block of the file
that dispatches them:

- `src/vae.cpp` - `kernel_vae_conv2d`, `kernel_vae_norm_pad`, `kernel_vae_upsample2x_nearest`, `kernel_vae_attn`
- `src/dinov2.cpp` - `kernel_dino_crop_bicubic_norm`, `kernel_dino_patch_embed`, `kernel_layer_norm`,
  `kernel_layer_norm_quantize_i8_convrot`, `kernel_gemm_i8_convrot`, `kernel_gemm_f16`, `kernel_gelu`,
  `kernel_quantize_i8_convrot`, `kernel_strip_cls_token`, `kernel_vosr_qkv_prep_f16`,
  `kernel_flash_attn_nax_d64`
- `src/dit.cpp` - `kernel_dit_x_embed`, `kernel_dit_final_unpatchify`,
  `kernel_rms_mul_add_quantize_i8_convrot`, `kernel_rms_mul_add_f32`,
  `kernel_swiglu_quantize_i8_convrot`, `kernel_vosr_qkv_prep_f16`,
  `kernel_vosr_ca_qkv_prep_f16`, `kernel_gemm_i8_convrot`
- `src/pipeline.mm` - `kernel_bicubic_resize_rgb`, `kernel_wavelet_blur_h`,
  `kernel_wavelet_blur_v_combine`

## Packed weight contract

One `.safetensors` file. Names are validated against the upstream checkpoints
(`Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors`, `dinov2_vitl14_pretrain.pth`,
`VOSR2/checkpoints/ema_model.safetensors`): every name the host reads maps to a real upstream
tensor through the transforms below.

Weight scales for W8A8 tensors are separate F32 `[n]` tensors named `<weight>.scale`
(also accepted: `<stem>.scale`, `<stem>_scale` with `<stem>` = name without `.weight`).

### VAE (184 tensors, prefix `vae.`)

| group | packed name | dtype | shape |
| --- | --- | --- | --- |
| conv 3x3 | `vae.<path>.weight` | F16 | `[KH*KW][OC][IC]`, index `(kh*KW+kw)*OC*IC + oc*IC + ic` |
| conv 1x1 | same | F16 | `[1][OC][IC]` |
| every bias | `vae.<path>.bias` | F32 | `[OC]` |
| RMSNorm2D | `vae.<path>.norm{,1,2}.gamma` / `norm_out.gamma` | F32 | `[C]` |

Paths: `encoder.conv_in`, `encoder.down_blocks.{0,1,3,4,6,7,9,10}` (resblocks),
`encoder.down_blocks.{2,5,8}.resample.1` (downsample, ZeroPad2d((0,1,0,1)) + 3x3 stride 2),
`encoder.down_blocks.{3,6}.conv_shortcut`, `encoder.mid_block.resnets.{0,1}`,
`encoder.mid_block.attentions.0.{norm.gamma,to_qkv.weight,to_qkv.bias,proj.weight,proj.bias}`,
`encoder.norm_out.gamma`, `encoder.conv_out`, `post_quant_conv`, `decoder.conv_in`,
`decoder.mid_block.*`, `decoder.up_blocks.{0..3}.resnets.{0,1,2}`,
`decoder.up_blocks.1.resnets.0.conv_shortcut`,
`decoder.up_blocks.{0,1,2}.upsamplers.0.resample.1`, `decoder.norm_out.gamma`, `decoder.conv_out`.

Folds the packer must apply:

- `encoder.conv_out` is `Conv2d(384 -> 16, 3x3)`: take `quant_conv[:, :16] @ conv_out.weight`
  and scale rows by `1 / latents_std[c]`; bias becomes
  `(quant_conv.bias[:16] + quant_conv[:16] @ conv_out.bias - latents_mean) / latents_std`.
  The host then produces the normalised latent directly (posterior `mode()`).
- `post_quant_conv` is `Conv2d(16 -> 16, 1x1)` with `z * latents_std + latents_mean` folded
  (weight rows scaled by `latents_std`, bias `post_quant_conv.bias + post_quant_conv @ latents_mean`).
- `encoder.conv_out.weight` is stored F16, so the fold is rounded once, at pack time.

### DINOv2 (prefix `dino.`)

- `dino.cls_token` F32 `[1024]`
- `dino.pos_embed` F32 `[1025][1024]` - already bicubically interpolated from 37x37 to 32x32
  (`interpolate_pos_encoding`, `align_corners=False`, antialias off because patch 14 <= 16).
- `dino.patch_embed.weight` F16 `[1024][588]` (PyTorch `[1024,3,14,14]` flattened per output channel),
  `dino.patch_embed.bias` F32 `[1024]`
- `dino.blocks.{0..17}.norm{1,2}.weight/.bias` F32 `[1024]` (DINOv2 LayerNorm has a bias)
- `dino.blocks.{0..17}.attn.qkv.weight` I8 (or F16) `[3072][1024]` + `.scale`, `.attn.qkv.bias` F32 `[3072]`
- `dino.blocks.{0..17}.attn.proj.weight` I8/F16 `[1024][1024]` + `.scale`, `.bias` F32
  - with `ls1.gamma` folded into the rows (`W *= ls1[:,None]`)
- `dino.blocks.{0..17}.mlp.fc1.weight` I8/F16 `[4096][1024]` + `.scale`, `.bias` F32
- `dino.blocks.{0..17}.mlp.fc2.weight` I8/F16 `[1024][4096]` + `.scale`, `.bias` F32
  - with `ls2.gamma` folded into the rows
- `dino.norm.weight/.bias` F32 `[1024]` (final LayerNorm, eps 1e-6)

`dino.blocks.0.attn.qkv.weight` dtype selects the whole DINOv2 mode: `I8` = W8A8 ConvRot,
`F16` = FP16 weights with F32 activations.

DiT-side head applied to the DINOv2 features (also read from this file):
`dit.layer_norm.weight/.bias` (LayerNorm 1024, eps 1e-5) and `dit.mlp_ca.fc1` `[4608][1024]`,
`dit.mlp_ca.fc2` `[1536][4608]` (+ `.scale`, biases F32), tanh-approx GELU between them.

### DiT (prefix `dit.`, W8A8 only)

The host aborts if `dit.blocks.0.attn.qkv.weight` is not `I8`.

- `dit.x_embedder.proj.weight` F16 `[1536][128]` (PyTorch `[1536,32,2,2]`, index
  `((c*2)+kh)*2+kh'`), `dit.x_embedder.proj.bias` F32 `[1536]`
- `dit.final_layer.linear.weight` F16 `[64][1536]`, `.bias` F32 `[64]`
- `dit.feat_rope.cos`, `dit.feat_rope.sin` F32 `[1024][64]` (only used when the tile is 64 latent px;
  other tile sizes get host-generated tables with the same `_get_dynamic_rope` positions)
- per block (`dit.blocks.{0..35}`):
  - `attn.qkv.weight` I8 `[4608][1536]` + `.scale`, `.bias` F32 `[4608]`
  - `attn.proj.weight` I8 `[1536][1536]` + `.scale`, `.bias` F32
  - `attn.q_norm.weight`, `attn.k_norm.weight` F32 `[64]`
  - `cross_attn.q_linear.weight` I8 `[1536][1536]` + `.scale`, `.bias` F32
  - `cross_attn.kv_linear.weight` I8 `[3072][1536]` + `.scale`, `.bias` F32
    - k rows first, then v rows (`torch.cat([k_linear.weight, v_linear.weight], 0)`, same for bias)
  - `cross_attn.proj.weight` I8 `[1536][1536]` + `.scale`, `.bias` F32
  - `cross_attn.q_norm.weight`, `cross_attn.k_norm.weight` F32 `[64]`
  - `mlp.w12.weight` I8 `[8192][1536]` + `.scale`, `.bias` F32
  - `mlp.w3.weight` I8 `[1536][4096]` + `.scale`, `.bias` F32
  - `t1_f0_msa`, `t1_f1_msa`, `t1_gate_msa`, `t1_f0_mlp`, `t1_f1_mlp`, `t1_gate_mlp` F32 `[1536]`
  - multi-step only: `scale_shift_table` F32 `[6][1536]`, `norm1.weight`, `norm2.weight` F32 `[1536]`
- `dit.final_layer.t1_f0`, `dit.final_layer.t1_f1` F32 `[1536]`
- multi-step only: `dit.t_embedder.mlp.{0,2}.weight/.bias`, `dit.t_block.1.weight/.bias`,
  `dit.final_layer.adaLN_modulation.1.weight/.bias`, `dit.final_layer.norm_final.weight`

`t1_*` tensors are the fused modulation at `t = 1.0`:
`shift, scale, gate = scale_shift_table + t_block(t_embedder(1.0)).reshape(6, 1536)` and
`f0 = norm_weight * (1 + scale)`, `f1 = shift`, `gate` as-is. For the final layer
`shift, scale = adaLN_modulation(c).chunk(2)` and `f0 = norm_final_weight * (1 + scale)`,
`f1 = shift`. If the `t1_*` tensors are absent the host builds the same values on the CPU.

## Reference parity notes

- VAE tiling reproduces `tiled_vae.py` exactly (verified against it): `_make_tile_grid`,
  `_gaussian_weights` (`var = 0.01`, rows divided by `tile_h`, cols by `tile_w`), `_pad_to_multiple`
  reflect padding, `_tile_params` order of the size/overlap caps, blend `acc / wacc`.
- The encoder normalises with `posterior.mode()`; no sampling per tile.
- DINOv2 crops the *clamped* pixel rect per tile and resizes the whole crop to 448x448
  (not a 1:1 window), matching `get_venc_features` per tile in `inference_vosr_onestep.py`.
- `--noise-file` is required for bit-exact noise parity (torch's Philox stream is not reproduced).
- The wavelet fix follows `wavelet_color_fix`: target quantised to 8 bit, `sigma = 5`,
  OpenCV ksize for a float image `cvRound(5*4*2+1)|1 = 41` (radius 20), `BORDER_REFLECT_101`,
  `out = clamp(source_low + (target - target_low), 0, 1)`. The source is resized with the GPU
  bicubic kernel instead of PIL LANCZOS, so that stage is not bit-exact.
  Note the radius (20) can exceed the image size for very small outputs: the shader must clamp the
  reflect-101 mirror indices (same convention as `pad_reflect` in `src/vae.cpp`).
