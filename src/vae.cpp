// ===========================================================================
// Qwen-Image 2D VAE (QwenImageVAE2D) encoder + decoder, tiled and untiled.
//
// Reference: /Users/ffrappo/works/reference/VOSR/models/qwenimage_vae2d.py
//            /Users/ffrappo/works/reference/VOSR/tiled_vae.py
//
// Layer order (encoder, dims = [96, 96, 192, 384, 384], num_res_blocks = 2):
//   conv_in(3->96, 3x3 pad 1)
//   down_blocks.0  ResBlock(96->96)      down_blocks.1  ResBlock(96->96)
//   down_blocks.2  Downsample(96->96)    ZeroPad2d((0,1,0,1)) + conv 3x3 stride 2
//   down_blocks.3  ResBlock(96->192)     down_blocks.4  ResBlock(192->192)
//   down_blocks.5  Downsample(192->192)
//   down_blocks.6  ResBlock(192->384)    down_blocks.7  ResBlock(384->384)
//   down_blocks.8  Downsample(384->384)
//   down_blocks.9  ResBlock(384->384)    down_blocks.10 ResBlock(384->384)
//   mid_block: resnets.0 -> attentions.0 -> resnets.1   (AttentionBlock2D)
//   norm_out (RMSNorm2D 384) + SiLU -> conv_out(384->16, 3x3 pad 1)
//   (conv_out already carries quant_conv[:16] and (z - mean) * (1/std) folded)
//
// Layer order (decoder, dims = [384, 384, 384, 192, 96]):
//   post_quant_conv(16->16, 1x1)   (already carries z * std + mean folded)
//   conv_in(16->384, 3x3 pad 1)
//   mid_block: resnets.0 -> attentions.0 -> resnets.1
//   up_blocks.0  3x (384->384) @lt                 -> Upsample2x nearest + conv 384->192 @2lt
//   up_blocks.1  (192->384, shortcut), 2x (384->384) @2lt -> Upsample2x + conv 384->192 @4lt
//   up_blocks.2  3x (192->192) @4lt                -> Upsample2x + conv 192->96 @8lt
//   up_blocks.3  3x (96->96) @8lt
//   norm_out (RMSNorm2D 96) + SiLU -> conv_out(96->3, 3x3 pad 1) + clamp(-1,1)
//
// ===========================================================================
// SHADER ABI (shaders/vae_ops.metal)
// ---------------------------------------------------------------------------
// Params at [[buffer(0)]], then the listed buffers at [[buffer(1)]]...
// Two layouts, both channel last. The padded F16 conv plane `xp` is [PH][PW][IC] (polyphase
// [4][SH][SW][IC] for the stride-2 convolution). The inter-layer feature planes (`cur`, `nxt`,
// `tmp`, `skip`) are [H][W][C] with element type `VaeAct` (float or uint16_t = F16), and every
// kernel below that touches one is instantiated for both widths with a `_f32` / `_f16` suffix;
// `ACT_SUF` picks the family. Both operands of the 3x3 tensor conv and the B operand of the 1x1
// convs are then stride 1 along their contraction axis. Only the tile boundary is planar F32.
//
// kernel_vae_norm_pad_cl_{f32,f16}_{96,192,384}   params KArgsVaeNormPad
//   [1] src ACT [H][W][C] [2] gamma f32 [C] [3] dst_pad f16 [PH][PW][C]
//   y = F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma  (+ SiLU when apply_silu)
//   grid (ceil(PW/8), PH, 1) threads (256, 1, 1); one simdgroup per pixel, lane = channel
// kernel_vae_rmsnorm_cl_{f32,f16}_384    params KArgsVaeNormPad {C,H,W,0,0,0,0,0}
//   [1] src ACT [H][W][C] [2] gamma [3] dst ACT [H][W][C]   grid (ceil(W/8), H, 1)
// kernel_vae_pad_f16                     params KArgsVaeNormPad
//   [1] src f32 [C][H][W] (planar tile input, C = 3) [2] unused [3] dst_pad f16 [PH][PW][C]
//   grid (ceil(PW/256), PH, 1) threads (256, 1, 1)
// kernel_vae_pad_f16_cl_{f32,f16}_16     params KArgsVaeNormPad
//   [1] src ACT [H][W][16] (decoder latents) [2] unused [3] dst_pad f16 [PH][PW][C]
// kernel_vae_poly2_cl_{f32,f16}_{96,192,384}      params KArgsVaeNormPad
//   [1] src ACT [H][W][C] [2] unused [3] dst f16 [4][SH][SW][C], SH = (H>>1)+1, SW = (W>>1)+1
//   grid (ceil(SW*C/4/256), SH * 4, 1) threads (256, 1, 1); the row index is ry * 4 + poly,
//   one thread per 4-channel word
// kernel_vae_up2x_cl_{f32,f16}_{192,384}          params KArgsVaeNormPad {C,H,W,0,...}
//   [1] src ACT [H][W][C] [2] unused [3] dst f16 [2H+2][2W+2][C] (nearest 2x, 1 px zero border)
//   grid (ceil((2W+2)*C/4/256), 2H+2, 1) threads (256, 1, 1)
// kernel_vae_conv2d_small_oc             params KArgsVaeConv2d   (planar destination)
//   [1] w f16 [KH*KW][OC][IC] (tap major)  [2] xp f16 [PH][PW][IC]  [3] dst f32 [OC][OH][OW]
//   [4] bias f32 [OC] (null if has_bias==0)  [5] residual f32 [OC][OH][OW] (null if unused)
//   grid (ceil(OW/256), OH, OC) threads (256, 1, 1)   (PH = IH+pt+pb, PW = IW+pl+pr)
//   The IC == 3 and the OC == 3 kernels accumulate every output channel per thread and only run
//   the z = 0 threadgroups, so those shapes are launched with gz = 1.
// kernel_vae_conv2d_small_oc_cl_{f32,f16}         params KArgsVaeConv2d   (IC = 3 only)
//   same buffers, but dst and residual are ACT [OH][OW][OC]
// kernel_vae_conv2d_tensor_3x3_{96x64,96x64_k16,128x64}_{f32,f16}    params KArgsVaeConv2d
//   same weight layout and buffers; dst and residual are ACT [OH][OW][OC]
//   grid (ceil(OW/64)*OH, ceil(OC/TM), 1) threads (128, 1, 1), TM = 96 / 96 / 128
// kernel_vae_conv2d_tensor_3x3_16x64     params KArgsVaeConv2d   (planar, encoder conv_out)
//   dst f32 [OC][OH][OW], no residual,    grid as above with TM = 16
// kernel_vae_conv2d_1x1_64x64_{f32,f16}  params KArgsVaeConv2d
//   [1] w f16 [OC][IC] [2] x ACT [N][IC] [3] dst ACT [N][OC] [4] bias [5] residual ACT [N][OC]
//   grid (ceil(N/64), ceil(OC/64), 1) threads (128, 1, 1)
// kernel_vae_conv2d_1x1_qkv_{f32,f16}    params KArgsVaeConv2d  (to_qkv, one dispatch per plane)
//   [1] w f16 [C][C] (rows [pC, (p+1)C) of the packed [3C][C])  [2] x ACT [N][C]
//   [3] dst f16 [N][C] (plane p of the attention's [3][N][C])   [4] bias f32 [C]
//   grid (ceil(N/64), ceil(C/64), 1) threads (128, 1, 1), three dispatches (q, k, v)
// kernel_vae_conv2d_1x1_small_cl_{f32,f16}        params KArgsVaeConv2d
//   [1] w f16 [OC][IC] [2] x f32 [IC][N] (planar tile input) [3] dst ACT [N][OC]
//   [4] bias, [5] residual (null when unused)
//   grid (ceil(N/256), 1, 1) threads (256, 1, 1), N = OH*OW
// kernel_crop_2d_f32                     params KTileAcc {C, H, W, th, tw, y0, x0, pad0}
//   [1] src f32 [C][H][W]  [2] dst_tile f32 [C][th][tw]
//   grid (C, th, 1) threads (128, 1, 1)   (GPU tile crop out of the staged full image)
// kernel_vae_mid_attn_split_{f32,f16}    params KArgsVaeAttn {C, N, scale, pad0}
//   [1] qkv f16 [3][N][C]  [2] part f32 [8][N][C] unscaled partial O  [3] logs f32 [2][8][N]
//   grid (ceil(N/32), 8, 1) threads 256.  ATTN_BK = 128 keys per online-softmax block and
//   ATTN_SPLIT = 8 threadgroups per query tile (shaders/vae_ops.metal); the host's grid depth and
//   its scratch sizes must both agree with ATTN_SPLIT.
// kernel_vae_mid_attn_merge_{f32,f16}    params KArgsVaeAttn
//   [1] part  [2] logs  [3] dst ACT [N][C]        grid (ceil(N/32), 1, 1) threads 256
// kernel_gaussian_weights_2d             params {C, th, tw, pad0, var, pad1}
//   [1] dst f32 [C][th][tw]     grid (th, 1, 1) threads (256, 1, 1)
// kernel_tile_accumulate                 params {C, H, W, th, tw, y0, x0, pad0}
//   [1] tile [C][th][tw] [2] gw [C][th][tw] [3] acc [C][H][W] [4] wacc [H][W]
//   grid (C, th, 1) threads (128, 1, 1)
// kernel_tile_normalize                  params {C, H, W, pad0}
//   [1] acc [2] wacc [3] dst
//   grid (ceil(H*W/256), C, 1) threads (256, 1, 1); a (C, 1, 1) grid keeps the plane walk that
//   dit.cpp still launches
// ===========================================================================

#include "vosr_model.h"
#include "vosr_fail.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vosr {
namespace {

constexpr int AE_FACTOR = 8;       // Qwen-Image VAE spatial compression
constexpr float GAUSS_VAR = 0.01f; // tiled_vae._gaussian_weights variance

// Element type of the inter-layer feature planes (`cur`, `nxt`, `tmp`, `skip`): they are stored
// channel last, [H][W][C], and every kernel that reads or writes one is instantiated for both
// widths (VAE_ACT_INST in shaders/vae_ops.metal).  Only the tile boundary - `s.in` from
// kernel_crop_2d_f32 and `s.out` for kernel_tile_accumulate - stays planar F32.  The host never
// interprets the values, so the F16 variant is spelled uint16_t.
using VaeAct = uint16_t;   // F16 planes
constexpr bool kActHalf = sizeof(VaeAct) == 2;
constexpr const char* ACT_SUF = kActHalf ? "f16" : "f32";

struct KVaeAttn {
    int32_t C;
    int32_t N;
    float scale;
    int32_t pad0;
};

struct KGauss2d {
    int32_t C;
    int32_t th;
    int32_t tw;
    int32_t pad0;
    float var;
    float pad1;
};

struct KTileAcc {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t th;
    int32_t tw;
    int32_t y0;
    int32_t x0;
    int32_t pad0;
};

struct KTileNorm {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t pad0;
};

// ---------------------------------------------------------------------------
// weight cache: every VAE conv kernel reads the packed F16 weights straight out of
// the mmap, in the layout the packer wrote ([KH*KW][OC][IC] tap major for 3x3,
// [OC][IC] for 1x1). Nothing is staged or converted on the host any more.
// ---------------------------------------------------------------------------

struct CachedConv {
    std::string name;
    const void* wt = nullptr; // F16 tap-major [KH*KW][OC][IC] straight from the weights file
    const void* bias = nullptr;
    int OC = 0, IC = 0, KH = 0, KW = 0;
    int taps() const { return KH * KW; }
    bool is_1x1() const { return KH == 1 && KW == 1; }
    // Tensor-unit 3x3 (TM x 64, NK = 32): needs a whole number of 32-wide K chunks (or the
    // IC = 16 / OC % 96 case with the k-16 instantiation) and an output channel count that is a
    // multiple of the TM tile, because the kernel clamps out-of-range rows instead of masking
    // them. Stride 2 reads the polyphase plane kernel_vae_pad_poly2_f16 writes, so each tap is
    // one contiguous phase; stride 1 reads the zero-padded plane directly.
    bool tensor3(int stride) const {
        return KH == 3 && (stride == 1 || stride == 2) &&
               (IC % 32 == 0 || (IC == 16 && OC % 96 == 0)) &&
               (OC % 96 == 0 || OC % 128 == 0 || OC == 16);
    }
    // Tensor-unit 1x1 (64 x 64) requires a multiple of 64 output channels (dynamic K).
    bool tensor1() const { return is_1x1() && OC % 64 == 0; }
};

// OC multiples of 96 use the 96-row instantiation, other multiples of 128 the 128-row one
bool use_96x64(int OC) { return OC % 96 == 0; }

struct VaeConvCache {
    const SafetensorsFile* owner = nullptr;
    std::unordered_map<std::string, CachedConv> map;
};

VaeConvCache& conv_cache(const SafetensorsFile& weights) {
    static VaeConvCache cache;
    if (cache.owner != &weights) {
        cache.map.clear();
        cache.owner = &weights;
    }
    return cache;
}

CachedConv& get_conv(const SafetensorsFile& weights, const std::string& name) {
    VaeConvCache& cache = conv_cache(weights);
    auto it = cache.map.find(name);
    if (it != cache.map.end()) return it->second;

    const TensorView& wt = weights.get(name + ".weight");
    if (wt.dtype != "F16") {
        vosr::fail("vae: '%s.weight' must be F16 (got %s)\n", name.c_str(), wt.dtype.c_str());
    }
    CachedConv c;
    if (wt.shape.size() == 2) {
        // packed 1x1 conv: [OC][IC]
        c.KH = 1;
        c.KW = 1;
        c.OC = (int)wt.shape[0];
        c.IC = (int)wt.shape[1];
    } else if (wt.shape.size() == 3) {
        // packed 3x3 conv: [KH*KW][OC][IC]
        if (wt.shape[0] != 9) {
            vosr::fail("vae: '%s.weight' has %lld taps, expected 9\n", name.c_str(),
                    (long long)wt.shape[0]);
        }
        c.KH = 3;
        c.KW = 3;
        c.OC = (int)wt.shape[1];
        c.IC = (int)wt.shape[2];
    } else {
        vosr::fail("vae: unexpected weight rank %zu for '%s.weight'\n", wt.shape.size(),
                name.c_str());
    }
    c.name = name;
    c.bias = weights.has(name + ".bias") ? weights.get(name + ".bias").data : nullptr;
    c.wt = wt.data;
    auto res = cache.map.emplace(name, c);
    return res.first->second;
}

// ---------------------------------------------------------------------------
// kernel names: every inter-layer-plane kernel is instantiated for both element widths, so the
// name carries the one this build allocated (keep in step with VAE_ACT_INST in vae_ops.metal).
// ---------------------------------------------------------------------------

std::string act_name(const char* stem, const char* tail = "") {
    return std::string(stem) + "_" + ACT_SUF + tail;
}

// One dispatch cache per shape family: the names are built once, not per tile.
struct KVaeNames {
    std::string norm_pad[3], poly2[3], up2x[2], attn_norm, pad16, conv3[3], conv3_planar16,
        conv1, conv1_qkv, conv1_small, attn_split, attn_merge, small_oc, small_oc_cl;
    KVaeNames() {
        norm_pad[0] = act_name("kernel_vae_norm_pad_cl", "_96");
        norm_pad[1] = act_name("kernel_vae_norm_pad_cl", "_192");
        norm_pad[2] = act_name("kernel_vae_norm_pad_cl", "_384");
        poly2[0] = act_name("kernel_vae_poly2_cl", "_96");
        poly2[1] = act_name("kernel_vae_poly2_cl", "_192");
        poly2[2] = act_name("kernel_vae_poly2_cl", "_384");
        up2x[0] = act_name("kernel_vae_up2x_cl", "_192");
        up2x[1] = act_name("kernel_vae_up2x_cl", "_384");
        attn_norm = act_name("kernel_vae_rmsnorm_cl", "_384");
        pad16 = act_name("kernel_vae_pad_f16_cl", "_16");
        conv3[0] = act_name("kernel_vae_conv2d_tensor_3x3_96x64");
        conv3[1] = act_name("kernel_vae_conv2d_tensor_3x3_96x64_k16");
        conv3[2] = act_name("kernel_vae_conv2d_tensor_3x3_128x64");
        conv3_planar16 = "kernel_vae_conv2d_tensor_3x3_16x64";
        conv1 = act_name("kernel_vae_conv2d_1x1_64x64");
        conv1_qkv = act_name("kernel_vae_conv2d_1x1_qkv");
        conv1_small = act_name("kernel_vae_conv2d_1x1_small_cl");
        attn_split = act_name("kernel_vae_mid_attn_split");
        attn_merge = act_name("kernel_vae_mid_attn_merge");
        small_oc = "kernel_vae_conv2d_small_oc";
        small_oc_cl = act_name("kernel_vae_conv2d_small_oc_cl");
    }
    const std::string& norm(int C) const {
        return C == 96 ? norm_pad[0] : (C == 192 ? norm_pad[1] : norm_pad[2]);
    }
    const std::string& poly(int C) const {
        return C == 96 ? poly2[0] : (C == 192 ? poly2[1] : poly2[2]);
    }
    const std::string& up(int C) const { return C == 192 ? up2x[0] : up2x[1]; }
};

const KVaeNames& vae_names() {
    static const KVaeNames names;
    return names;
}

// ---------------------------------------------------------------------------
// kernel launchers
// ---------------------------------------------------------------------------

// RMSNorm2D (+ SiLU) + 1 px zero padding of a channel-last plane into the F16 conv plane `xp`.
// One simdgroup per output pixel; C = 96 / 192 / 384 are the only widths the VAE has.
void run_rmsnorm_pad(gpu::Device& dev, int C, int H, int W, const void* gamma, bool silu,
                     int pt, int pl, int pb, int pr, const void* src, void* dst_pad_f16) {
    if (C != 96 && C != 192 && C != 384) {
        vosr::fail("vae: no channel-last norm+pad kernel for C = %d\n", C);
    }
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = pt;
    p.pad_left = pl;
    p.pad_bottom = pb;
    p.pad_right = pr;
    p.apply_silu = silu ? 1 : 0;
    const int PH = H + pt + pb;
    const int PW = W + pl + pr;
    dev.dispatch(vae_names().norm(C), (uint32_t)((PW + 7) / 8), (uint32_t)PH, 1, 256, 1, 1, &p,
                 sizeof(p), {src, gamma, dst_pad_f16});
}

// RMSNorm2D without padding or SiLU: the mid-block attention input, channel last in and out.
void run_attn_norm(gpu::Device& dev, int C, int H, int W, const void* gamma, const void* src,
                   void* dst) {
    if (C != 384) {
        vosr::fail("vae: no channel-last attention norm kernel for C = %d\n", C);
    }
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.apply_silu = 0;
    dev.dispatch(vae_names().attn_norm, (uint32_t)((W + 7) / 8), (uint32_t)H, 1, 256, 1, 1, &p,
                 sizeof(p), {src, gamma, dst});
}

// Zero padding F32 -> F16 of the planar tile input `s.in` for the encoder's conv_in (C = 3).
void run_pad_f16(gpu::Device& dev, int C, int H, int W, int pt, int pl, int pb, int pr,
                 const void* src, void* dst_pad_f16) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = pt;
    p.pad_left = pl;
    p.pad_bottom = pb;
    p.pad_right = pr;
    p.apply_silu = 0;
    const int PW = W + pl + pr;
    dev.dispatch("kernel_vae_pad_f16", (uint32_t)((PW + 255) / 256), (uint32_t)(H + pt + pb), 1,
                 256, 1, 1, &p, sizeof(p), {src, nullptr, dst_pad_f16});
}

// Same zero pad from a channel-last source: the decoder's conv_in (C = 16 latents).
void run_pad_f16_cl(gpu::Device& dev, int C, int H, int W, int pt, int pl, int pb, int pr,
                    const void* src, void* dst_pad_f16) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = pt;
    p.pad_left = pl;
    p.pad_bottom = pb;
    p.pad_right = pr;
    const int PW = W + pl + pr;
    dev.dispatch(vae_names().pad16, (uint32_t)((PW + 255) / 256), (uint32_t)(H + pt + pb), 1, 256,
                 1, 1, &p, sizeof(p), {src, nullptr, dst_pad_f16});
}

// Polyphase 2x2 de-interleaved zero padding: writes [4][SH][SW][C] with SH = (H>>1)+1. The grid
// row index is ry * 4 + poly, so the four phases of one source row are dispatched next to each
// other and share their source cache lines.
void run_pad_poly2_f16(gpu::Device& dev, int C, int H, int W, const void* src, void* dst_poly_f16) {
    if (C != 96 && C != 192 && C != 384) {
        vosr::fail("vae: no channel-last polyphase pad kernel for C = %d\n", C);
    }
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    const int SH = (H >> 1) + 1;
    const int SW = (W >> 1) + 1;
    const int vecs = SW * (C / 4);
    dev.dispatch(vae_names().poly(C), (uint32_t)((vecs + 255) / 256), (uint32_t)(SH * 4), 1, 256,
                 1, 1, &p, sizeof(p), {src, nullptr, dst_poly_f16});
}

void run_upsample2x(gpu::Device& dev, int C, int H, int W, const void* src, void* dst_pad_f16) {
    if (C != 192 && C != 384) {
        vosr::fail("vae: no channel-last upsample kernel for C = %d\n", C);
    }
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    const int PW = 2 * W + 2;
    const int vecs = PW * (C / 4);
    dev.dispatch(vae_names().up(C), (uint32_t)((vecs + 255) / 256), (uint32_t)(2 * H + 2), 1, 256,
                 1, 1, &p, sizeof(p), {src, nullptr, dst_pad_f16});
}

// 3x3 (or KHxKW) convolution from the padded F16 plane `xp`.  `residual` and `out` are channel-last
// [OH][OW][OC] inter-layer planes except for the two conv_out kernels, which write the planar tile
// output `s.out` that kernel_tile_accumulate consumes in planes.
void run_conv3(gpu::Device& dev, CachedConv& c, int IH, int IW, int stride, int pt, int pl,
               int pb, int pr, const void* xp_f16, const void* residual, void* out, int clamp,
               int dst_cl) {
    KArgsVaeConv2d p{};
    p.IC = c.IC;
    p.OC = c.OC;
    p.IH = IH;
    p.IW = IW;
    p.OH = (IH + pt + pb - c.KH) / stride + 1;
    p.OW = (IW + pl + pr - c.KW) / stride + 1;
    p.KH = c.KH;
    p.KW = c.KW;
    p.stride = stride;
    p.pad_top = pt;
    p.pad_left = pl;
    p.pad_bottom = pb;
    p.pad_right = pr;
    p.has_bias = c.bias ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.clamp_m1_p1 = clamp ? 1 : 0;
    if (c.tensor3(stride)) {
        // tensor units: one threadgroup per 64 output columns of one row, TM output channels
        const int TN = 64;
        int TM = 128;
        const std::string& kn = vae_names().conv3[2];
        const char* kname = kn.c_str();
        if (c.OC == 16) {
            TM = 16;
            kname = vae_names().conv3_planar16.c_str();
            if (dst_cl) {
                vosr::fail("vae: conv_out to a channel-last plane is not implemented\n");
            }
        } else if (c.IC == 16 && use_96x64(c.OC)) {
            TM = 96;
            kname = vae_names().conv3[1].c_str();
        } else if (use_96x64(c.OC)) {
            TM = 96;
            kname = vae_names().conv3[0].c_str();
        } else if (!dst_cl) {
            vosr::fail("vae: planar 3x3 tensor conv for OC = %d is not instantiated\n", c.OC);
        }
        const int tpr = (p.OW + TN - 1) / TN;
        const uint32_t gx = (uint32_t)(tpr * p.OH);
        const uint32_t gy = (uint32_t)((p.OC + TM - 1) / TM);
        dev.dispatch(kname, gx, gy, 1, 128, 1, 1, &p, sizeof(p),
                     {c.wt, xp_f16, out, c.bias, residual});
        return;
    }
    // Both small-OC shapes accumulate every output channel of a pixel in one thread and only the
    // z = 0 threadgroups do work, so the other OC - 1 z slices are not launched at all.
    const bool ic3_all_oc = (c.IC == 3 && c.OC <= 128);
    const bool oc3_all_ic = (c.OC == 3 && (c.IC & 31) == 0);
    if (!ic3_all_oc && !oc3_all_ic) {
        vosr::fail("vae: no 3x3 kernel for IC = %d OC = %d\n", c.IC, c.OC);
    }
    if (ic3_all_oc != (dst_cl != 0) || (oc3_all_ic && dst_cl)) {
        vosr::fail("vae: 3x3 IC = %d OC = %d does not match its destination layout\n", c.IC,
                c.OC);
    }
    dev.dispatch((dst_cl ? vae_names().small_oc_cl : vae_names().small_oc).c_str(),
                 (uint32_t)((p.OW + 255) / 256), (uint32_t)p.OH, 1u, 256, 1, 1, &p, sizeof(p),
                 {c.wt, xp_f16, out, c.bias, residual});
}

// One 1x1 convolution over a channel-last plane: [N][IC] x [IC][OC] -> [N][OC], with the residual
// read channel last.  The tensor op needs OC % 64 == 0 (dynamic K); every shape in the VAE has it.
void run_conv1(gpu::Device& dev, CachedConv& c, int H, int W, const void* x, const void* residual,
               void* out) {
    if (!c.tensor1()) {
        vosr::fail("vae: 1x1 conv with OC = %d is not a tensor-op shape\n", c.OC);
    }
    KArgsVaeConv2d p{};
    p.IC = c.IC;
    p.OC = c.OC;
    p.IH = H;
    p.IW = W;
    p.OH = H;
    p.OW = W;
    p.KH = 1;
    p.KW = 1;
    p.stride = 1;
    p.has_bias = c.bias ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    const int64_t n = (int64_t)H * W;
    const int TM = 64, TN = 64;
    dev.dispatch(vae_names().conv1, (uint32_t)((n + TN - 1) / TN),
                 (uint32_t)((p.OC + TM - 1) / TM), 1, 128, 1, 1, &p, sizeof(p),
                 {c.wt, x, out, c.bias, residual});
}

// to_qkv (3C -> 3C) split into three stacked [C][C] matrices, each writing its own [N][C] F16 plane:
// the attention then reads q, k and v as three channel-last operands and the separate
// [3][C][N] -> [3][N][C] transpose kernel is gone.  The weight rows of plane p are the rows
// [pC, (p + 1)C) of the packed [3C][C] matrix, which is how q, k and v are stacked.
void run_conv1_qkv(gpu::Device& dev, CachedConv& c, int H, int W, const void* x, void* out_f16) {
    const int C = c.IC;
    if (c.OC != 3 * C) {
        vosr::fail("vae: to_qkv is %d -> %d, expected 3C -> C\n", c.IC, c.OC);
    }
    KArgsVaeConv2d p{};
    p.IC = C;
    p.OC = C;
    p.IH = H;
    p.IW = W;
    p.OH = H;
    p.OW = W;
    p.KH = 1;
    p.KW = 1;
    p.stride = 1;
    p.has_bias = c.bias ? 1 : 0;
    p.has_residual = 0;
    const int64_t n = (int64_t)H * W;
    const int TM = 64, TN = 64;
    const uint32_t gx = (uint32_t)((n + TN - 1) / TN);
    const uint32_t gy = (uint32_t)((C + TM - 1) / TM);
    for (int plane = 0; plane < 3; ++plane) {
        const void* w = (const uint16_t*)c.wt + (size_t)plane * C * c.IC;
        const void* b = c.bias ? (const float*)c.bias + (size_t)plane * C : nullptr;
        void* dst = (uint16_t*)out_f16 + (size_t)plane * n * C;
        dev.dispatch(vae_names().conv1_qkv, gx, gy, 1, 128, 1, 1, &p, sizeof(p),
                     {w, x, dst, b, nullptr});
    }
}

// Small 1x1 (post_quant_conv 16 -> 16): planar F32 tile input `s.in` -> channel-last plane.
void run_conv1_small_cl(gpu::Device& dev, CachedConv& c, int H, int W, const void* x_planar,
                        void* out) {
    KArgsVaeConv2d p{};
    p.IC = c.IC;
    p.OC = c.OC;
    p.IH = H;
    p.IW = W;
    p.OH = H;
    p.OW = W;
    p.KH = 1;
    p.KW = 1;
    p.stride = 1;
    p.has_bias = c.bias ? 1 : 0;
    p.has_residual = 0;
    const int64_t n = (int64_t)H * W;
    dev.dispatch(vae_names().conv1_small, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, &p,
                 sizeof(p), {c.wt, x_planar, out, c.bias, nullptr});
}

// Single head mid-block attention, C = 384.  The key blocks of one query tile are split across
// ATTN_SPLIT threadgroups (shaders/vae_ops.metal) and kernel_vae_mid_attn_merge folds their
// unscaled F32 partials with the FP32 log-sum-exp weights, so the two dispatches replace the single
// whole-range pass.  The partial planes are per-device scratch: 8 * N * 384 F32, i.e. 50 MB on a
// 64x64 latent tile.
void run_mid_attn(gpu::Device& dev, int C, int N, const void* qkv_f16, void* out) {
    constexpr int SPLIT = 8;
    KVaeAttn p{C, N, 1.0f / std::sqrt((float)C), 0};
    gpu::Buf& part = dev.scratch("vae.attn_part", (size_t)(int64_t(SPLIT) * N * C) * sizeof(float));
    gpu::Buf& logs = dev.scratch("vae.attn_logs", (size_t)(2 * int64_t(SPLIT) * N) * sizeof(float));
    dev.dispatch(vae_names().attn_split, (uint32_t)((N + 31) / 32), SPLIT, 1, 256, 1, 1, &p,
                 sizeof(p), {qkv_f16, part.p, logs.p});
    dev.dispatch(vae_names().attn_merge, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1, &p, sizeof(p),
                 {part.p, logs.p, out});
}

void run_gauss2d(gpu::Device& dev, int C, int th, int tw, void* dst) {
    KGauss2d p{C, th, tw, 0, GAUSS_VAR, 0.0f};
    dev.dispatch("kernel_gaussian_weights_2d", (uint32_t)th, 1, 1, 256, 1, 1, &p, sizeof(p), {dst});
}

void run_tile_acc(gpu::Device& dev, int C, int H, int W, int th, int tw, int y0, int x0,
                  const void* tile, const void* gw, void* acc, void* wacc) {
    KTileAcc p{C, H, W, th, tw, y0, x0, 0};
    dev.dispatch("kernel_tile_accumulate", (uint32_t)C, (uint32_t)th, 1, 128, 1, 1, &p, sizeof(p),
                 {tile, gw, acc, wacc});
}

// [C][H][W] -> [C][th][tw] tile at (y0, x0), on the GPU.
void run_crop(gpu::Device& dev, int C, int H, int W, int th, int tw, int y0, int x0,
              const void* src, void* dst) {
    KTileAcc p{C, H, W, th, tw, y0, x0, 0};
    dev.dispatch("kernel_crop_2d_f32", (uint32_t)C, (uint32_t)th, 1, 128, 1, 1, &p, sizeof(p),
                 {src, dst});
}

void run_tile_norm(gpu::Device& dev, int C, int H, int W, const void* acc, const void* wacc,
                   void* dst) {
    KTileNorm p{C, H, W, 0};
    const int64_t plane = (int64_t)H * W;
    // One threadgroup per 256 pixels of one channel: the whole canvas is in flight instead of C
    // threadgroups of 256 threads walking every plane. C == 1 keeps the single-threadgroup grid
    // that kernel_tile_normalize still handles for dit.cpp.
    if (C > 1) {
        dev.dispatch("kernel_tile_normalize", (uint32_t)((plane + 255) / 256), (uint32_t)C, 1,
                     256, 1, 1, &p, sizeof(p), {acc, wacc, dst});
        return;
    }
    dev.dispatch("kernel_tile_normalize", (uint32_t)C, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {acc, wacc, dst});
}

// ---------------------------------------------------------------------------
// reusable scratch, allocated once per stage call (nothing inside the tile loop)
//   in, out         planar F32 tile boundary, [C][H][W]
//   cur, nxt, tmp   channel-last feature planes, [H][W][96], 96 * max_pix VaeAct
//   skip            channel-last shortcut output, [H][W][48], 48 * max_pix VaeAct
//   xp              F16 padded conv input, [P+4][P+4][192] halves; also carries the attention's
//                   [3][N][C] F16 qkv staging (3 * 384 * N halves, at most 1/12 of its size)
// ---------------------------------------------------------------------------

struct VaeScratch {
    gpu::Buf in, out, cur, nxt, tmp, skip, xp;

    VaeAct* curf() const { return cur.as<VaeAct>(); }
    VaeAct* nxtf() const { return nxt.as<VaeAct>(); }
    VaeAct* tmpf() const { return tmp.as<VaeAct>(); }
    VaeAct* skipf() const { return skip.as<VaeAct>(); }
    void* xpp() const { return xp.p; }
};

// Scratch comes from the device's own named cache (gpu::Device::scratch): reused across calls on
// one device, released with it, and never inherited by a different device.
VaeScratch ensure_scratch(gpu::Device& dev, int64_t max_pix, int tile_h, int tile_w) {
    VaeScratch s;
    const size_t f = sizeof(float);
    const size_t a = sizeof(VaeAct);
    // padded F16 conv input. The largest plane is the last 2x upsample staging,
    // [192][P+2][P+2] (P = tile_h); norm pads are [96][P+2][P+2] at most, the mid-block
    // staging [384][P/2+2][P/2+2]. Size for the 192 channel staging plus margin.
    const int64_t pad_elems = (int64_t)192 * (tile_h + 4) * (tile_w + 4);
    s.in = dev.scratch("vae.in", (size_t)(16 * max_pix) * f);
    s.out = dev.scratch("vae.out", (size_t)(16 * max_pix) * f);
    s.cur = dev.scratch("vae.cur", (size_t)(96 * max_pix) * a);
    s.nxt = dev.scratch("vae.nxt", (size_t)(96 * max_pix) * a);
    s.tmp = dev.scratch("vae.tmp", (size_t)(96 * max_pix) * a);
    s.skip = dev.scratch("vae.skip", (size_t)(48 * max_pix) * a);
    s.xp = dev.scratch("vae.xp", (size_t)pad_elems * sizeof(uint16_t));
    return s;
}

// ---------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------

void res_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
               const VaeAct* cur, VaeAct* nxt, VaeAct* T, VaeAct* S, void* xp,
               int IC, int OC, int H, int Wd) {
    const VaeAct* resid = cur;
    if (IC != OC) {
        run_conv1(dev, get_conv(w, p + ".conv_shortcut"), H, Wd, cur, nullptr, S);
        resid = S;
    }
    run_rmsnorm_pad(dev, IC, H, Wd, w.get(p + ".norm1.gamma").data, true, 1, 1, 1, 1, cur, xp);
    run_conv3(dev, get_conv(w, p + ".conv1"), H, Wd, 1, 1, 1, 1, 1, xp, nullptr, T, 0, 1);
    run_rmsnorm_pad(dev, OC, H, Wd, w.get(p + ".norm2.gamma").data, true, 1, 1, 1, 1, T, xp);
    run_conv3(dev, get_conv(w, p + ".conv2"), H, Wd, 1, 1, 1, 1, 1, xp, resid, nxt, 0, 1);
}

void attention_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
                     const VaeAct* cur, VaeAct* nxt, VaeAct* T, void* xp,
                     int C, int H, int Wd) {
    // identity = cur; x = RMSNorm2D(x); qkv = to_qkv(x); attn; proj + identity
    // (so the 1x1 convs, the qkv staging and the attention all read and write distinct extents;
    //  xp holds the F16 [3][N][C] qkv staging that the attention consumes)
    const int N = H * Wd;
    run_attn_norm(dev, C, H, Wd, w.get(p + ".norm.gamma").data, cur, T);
    run_conv1_qkv(dev, get_conv(w, p + ".to_qkv"), H, Wd, T, xp);   // [3][N][C] f16
    run_mid_attn(dev, C, N, xp, T);
    run_conv1(dev, get_conv(w, p + ".proj"), H, Wd, T, cur, nxt);
}

// ---------------------------------------------------------------------------
// tile geometry helpers, copied verbatim from tiled_vae.py
// ---------------------------------------------------------------------------

std::vector<int> make_tile_grid(int length, int tile, int overlap) {
    int stride = std::max(tile - overlap, 1);
    if (length <= tile) return {0};
    std::vector<int> pos;
    for (int p = 0; p <= length - tile; p += stride) pos.push_back(p);
    if (pos.back() + tile < length) pos.push_back(length - tile);
    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    return pos;
}

void tile_params(int tile_size_px, int lh, int lw, int& lt, int& ov) {
    lt = std::max(tile_size_px / AE_FACTOR, 1);
    ov = std::max(VAE_TILE_OVERLAP_PX / AE_FACTOR, 1);
    lt = std::min(lt, std::min(lh, lw));
    ov = std::min(ov, lt - 1);
}

// _pad_to_multiple(x, 8) with mode="reflect" (periodic reflect101), right/bottom only. The
// working image lives on the GPU, so the pad is one dispatch into a scratch buffer instead of a
// host copy of the whole canvas.
struct KArgsReflectPadHost {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t Hp;
    int32_t Wp;
};

void pad_reflect_gpu(gpu::Device& dev, gpu::Buf& dst, const void* src, int C, int H, int W,
                     int Hp, int Wp) {
    KArgsReflectPadHost p{C, H, W, Hp, Wp};
    dev.dispatch("kernel_reflect_pad_f32", (uint32_t)((Wp + 255) / 256), (uint32_t)Hp,
                 (uint32_t)C, 256, 1, 1, &p, sizeof(p), {src, dst.p});
}

// ---------------------------------------------------------------------------
// one encoder tile: s.in ([3][IH][IW] f32) -> s.out ([16][IH/8][IW/8] f32)
// ---------------------------------------------------------------------------

void encode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int IH, int IW) {
    VaeAct* A = s.curf();
    VaeAct* B = s.nxtf();
    VaeAct* T = s.tmpf();
    VaeAct* S = s.skipf();
    void* xp = s.xpp();

    int h = IH, wd = IW;
    run_pad_f16(dev, 3, h, wd, 1, 1, 1, 1, s.in.p, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.conv_in"), h, wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0, 1);

    // down_blocks.0, .1 : 96 -> 96
    res_block(dev, w, "vae.encoder.down_blocks.0", A, B, T, S, xp, 96, 96, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.1", B, A, T, S, xp, 96, 96, h, wd);
    // down_blocks.2 : ZeroPad2d((0,1,0,1)) + 3x3 stride 2, 96 -> 96
    run_pad_poly2_f16(dev, 96, h, wd, A, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.2.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, B, 0, 1);
    h /= 2;
    wd /= 2;
    // down_blocks.3 : 96 -> 192 ; down_blocks.4 : 192 -> 192
    res_block(dev, w, "vae.encoder.down_blocks.3", B, A, T, S, xp, 96, 192, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.4", A, B, T, S, xp, 192, 192, h, wd);
    // down_blocks.5 : Downsample 192 -> 192
    run_pad_poly2_f16(dev, 192, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.5.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, A, 0, 1);
    h /= 2;
    wd /= 2;
    // down_blocks.6 : 192 -> 384 ; down_blocks.7 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.6", A, B, T, S, xp, 192, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.7", B, A, T, S, xp, 384, 384, h, wd);
    // down_blocks.8 : Downsample 384 -> 384
    run_pad_poly2_f16(dev, 384, h, wd, A, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.8.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, B, 0, 1);
    h /= 2;
    wd /= 2;
    // down_blocks.9, .10 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.9", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.10", A, B, T, S, xp, 384, 384, h, wd);
    // mid_block : resnets.0 -> attentions.0 -> resnets.1
    res_block(dev, w, "vae.encoder.mid_block.resnets.0", B, A, T, S, xp, 384, 384, h, wd);
    attention_block(dev, w, "vae.encoder.mid_block.attentions.0", A, B, T, xp, 384, h, wd);
    res_block(dev, w, "vae.encoder.mid_block.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    // norm_out (RMSNorm2D + SiLU) -> conv_out(384 -> 16)
    run_rmsnorm_pad(dev, 384, h, wd, w.get("vae.encoder.norm_out.gamma").data, true, 1, 1, 1, 1, A,
                    xp);
    run_conv3(dev, get_conv(w, "vae.encoder.conv_out"), h, wd, 1, 1, 1, 1, 1, xp, nullptr,
              s.out.as<float>(), 0, 0);
}

// ---------------------------------------------------------------------------
// one decoder tile: s.in ([16][lt][lw] f32) -> s.out ([3][8lt][8lw] f32)
// ---------------------------------------------------------------------------

void decode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int lt, int lw_tile) {
    VaeAct* A = s.curf();
    VaeAct* B = s.nxtf();
    VaeAct* T = s.tmpf();
    VaeAct* S = s.skipf();
    void* xp = s.xpp();

    int h = lt, wd = lw_tile;

    // post_quant_conv (1x1 16 -> 16, planar `s.in` -> channel-last A) then conv_in (3x3 16 -> 384)
    run_conv1_small_cl(dev, get_conv(w, "vae.post_quant_conv"), h, wd, s.in.p, A);
    run_pad_f16_cl(dev, 16, h, wd, 1, 1, 1, 1, A, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.conv_in"), h, wd, 1, 1, 1, 1, 1, xp, nullptr, B, 0, 1);
    // mid_block
    res_block(dev, w, "vae.decoder.mid_block.resnets.0", B, A, T, S, xp, 384, 384, h, wd);
    attention_block(dev, w, "vae.decoder.mid_block.attentions.0", A, B, T, xp, 384, h, wd);
    res_block(dev, w, "vae.decoder.mid_block.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    // current: A (384 @ lt)

    // ---- up_blocks.0 : 3x (384->384) @lt, upsample 384 -> 192 @2lt ----
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.0", A, B, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.2", A, B, T, S, xp, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.0.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0, 1);
    h *= 2;
    wd *= 2;

    // ---- up_blocks.1 : (192->384), 2x (384->384) @2lt, upsample 384 -> 192 @4lt ----
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.0", A, B, T, S, xp, 192, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.2", A, B, T, S, xp, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.1.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0, 1);
    h *= 2;
    wd *= 2;

    // ---- up_blocks.2 : 3x (192->192) @4lt, upsample 192 -> 96 @8lt ----
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.0", A, B, T, S, xp, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.1", B, A, T, S, xp, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.2", A, B, T, S, xp, 192, 192, h, wd);
    run_upsample2x(dev, 192, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.2.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0, 1);
    h *= 2;
    wd *= 2;

    // ---- up_blocks.3 : 3x (96->96) @8lt ----
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.0", A, B, T, S, xp, 96, 96, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.1", B, A, T, S, xp, 96, 96, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.2", A, B, T, S, xp, 96, 96, h, wd);

    // norm_out (RMSNorm2D + SiLU) -> conv_out(96 -> 3) + clamp(-1, 1)
    run_rmsnorm_pad(dev, 96, h, wd, w.get("vae.decoder.norm_out.gamma").data, true, 1, 1, 1, 1, B,
                    xp);
    run_conv3(dev, get_conv(w, "vae.decoder.conv_out"), h, wd, 1, 1, 1, 1, 1, xp, nullptr,
              s.out.as<float>(), 1, 0);
}

} // namespace

// ---------------------------------------------------------------------------
// tiled / untiled encode
// ---------------------------------------------------------------------------

void run_vae_encode_tiled(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* lq_rgb, int H, int W,
                          float* out_latent, int lh, int lw,
                          int vae_tile_size) {
    if (H <= 0 || W <= 0) {
        vosr::fail("vae encode: invalid image %dx%d\n", W, H);
    }
    const int Hp = ((H + AE_FACTOR - 1) / AE_FACTOR) * AE_FACTOR;
    const int Wp = ((W + AE_FACTOR - 1) / AE_FACTOR) * AE_FACTOR;
    const int lh_p = Hp / AE_FACTOR;
    const int lw_p = Wp / AE_FACTOR;
    if (lh_p != lh || lw_p != lw) {
        vosr::fail("vae encode: latent dims mismatch: image %dx%d -> %dx%d, caller said %dx%d\n",
                W, H, lh_p, lw_p, lw, lh);
    }

    // The working image is already on the GPU (the caller resized it there), so the encoder crops
    // tiles straight out of that buffer: no host copy of the canvas, and the [H, W] -> [Hp, Wp]
    // reflect pad is one dispatch into scratch on the rare non-multiple-of-8 extent.
    gpu::Buf pad_buf;
    const float* src = lq_rgb;
    if (Hp != H || Wp != W) {
        pad_buf = dev.scratch("vae.enc.pad", sizeof(float) * (size_t)3 * Hp * Wp);
        dev.begin();
        pad_reflect_gpu(dev, pad_buf, lq_rgb, 3, H, W, Hp, Wp);
        dev.commit();
        src = pad_buf.as<float>();
    }

    int lt = 0, ov = 0;
    const bool tiled = vae_tile_size > 0;
    if (tiled) tile_params(vae_tile_size, lh_p, lw_p, lt, ov);

    std::vector<int> h_pos, w_pos;
    const bool single = !tiled || (lh_p <= lt && lw_p <= lt);
    if (single) {
        h_pos = {0};
        w_pos = {0};
    } else {
        h_pos = make_tile_grid(lh_p, lt, ov);
        w_pos = make_tile_grid(lw_p, lt, ov);
    }

    const int tile_h = single ? lh_p : lt;
    const int tile_w = single ? lw_p : lt;
    const int64_t tile_pix = (int64_t)tile_h * AE_FACTOR * tile_w * AE_FACTOR;
    VaeScratch s = ensure_scratch(dev, tile_pix, tile_h * AE_FACTOR, tile_w * AE_FACTOR);

    const int lc = 16;
    const int th = tile_h, tw = tile_w;
    gpu::Buf& acc = dev.scratch("vae.enc.acc", sizeof(float) * (size_t)lc * lh_p * lw_p);
    gpu::Buf& wacc = dev.scratch("vae.enc.wacc", sizeof(float) * (size_t)lh_p * lw_p);
    gpu::Buf& gw = dev.scratch("vae.enc.gw", sizeof(float) * (size_t)lc * th * tw);
    gpu::Buf& lat = dev.scratch("vae.enc.lat", sizeof(float) * (size_t)lc * lh_p * lw_p);
    memset(acc.p, 0, sizeof(float) * (size_t)lc * lh_p * lw_p);
    memset(wacc.p, 0, sizeof(float) * (size_t)lh_p * lw_p);
    run_gauss2d(dev, lc, th, tw, gw.p);

    float* in = s.in.as<float>();
    const float* out = s.out.as<float>();
    const int tile_px_h = th * AE_FACTOR;
    const int tile_px_w = tw * AE_FACTOR;

    // one command buffer carries up to kTilesPerCommit tiles: the dispatches inside an
    // encoder are serial, so the shared scratch is reused safely and the CPU only waits
    // once every eight tiles.
    constexpr int kTilesPerCommit = 8;
    int issued = 0;
    bool open = false;
    for (int hi : h_pos) {
        for (int wi : w_pos) {
            if (!open) {
                dev.begin();
                open = true;
            }
            run_crop(dev, 3, Hp, Wp, tile_px_h, tile_px_w, hi * AE_FACTOR, wi * AE_FACTOR,
                     src, in);
            encode_tile(dev, weights, s, tile_px_h, tile_px_w);
            run_tile_acc(dev, lc, lh_p, lw_p, th, tw, hi, wi, out, gw.p, acc.p, wacc.p);
            if (++issued == kTilesPerCommit) {
                dev.commit();
                issued = 0;
                open = false;
            }
        }
    }
    if (open) dev.commit();

    dev.begin();
    run_tile_norm(dev, lc, lh_p, lw_p, acc.p, wacc.p, lat.p);
    dev.commit();
    memcpy(out_latent, lat.p, sizeof(float) * (size_t)lc * lh * lw);
}

// ---------------------------------------------------------------------------
// tiled / untiled decode
// ---------------------------------------------------------------------------

void run_vae_decode_tiled(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* sr_latent, int lh, int lw,
                          int H, int W, int vae_tile_size, VaeBandSink sink,
                          void* sink_ctx) {
    const int out_h = lh * AE_FACTOR;
    const int out_w = lw * AE_FACTOR;
    if (H != out_h || W != out_w) {
        vosr::fail("vae decode: canvas mismatch: latent %dx%d -> %dx%d, caller said %dx%d\n",
                lw, lh, out_w, out_h, W, H);
    }

    int lt = 0, ov = 0;
    const bool tiled = vae_tile_size > 0;
    if (tiled) tile_params(vae_tile_size, lh, lw, lt, ov);

    std::vector<int> h_pos, w_pos;
    const bool single = !tiled || (lh <= lt && lw <= lt);
    if (single) {
        h_pos = {0};
        w_pos = {0};
    } else {
        h_pos = make_tile_grid(lh, lt, ov);
        w_pos = make_tile_grid(lw, lt, ov);
    }

    const int tile_lh = single ? lh : lt;
    const int tile_lw = single ? lw : lt;
    VaeScratch s = ensure_scratch(dev, (int64_t)tile_lh * AE_FACTOR * tile_lw * AE_FACTOR,
                                  tile_lh * AE_FACTOR, tile_lw * AE_FACTOR);

    const int ph = tile_lh * AE_FACTOR;
    const int pw = tile_lw * AE_FACTOR;
    // The decoded canvas is never materialised: one tile row of the grid is accumulated at a time
    // (a [3][ph][W] and a [ph][W] window instead of the whole output), normalised into a band and
    // handed to the sink.  That is what keeps 8K and 16K inside the machine's memory: the full
    // canvas accumulators cost 16 B per output pixel.
    gpu::Buf& acc = dev.scratch("vae.dec.acc", sizeof(float) * 3 * (size_t)ph * out_w);
    gpu::Buf& wacc = dev.scratch("vae.dec.wacc", sizeof(float) * (size_t)ph * out_w);
    gpu::Buf& band = dev.scratch("vae.dec.band", sizeof(float) * 3 * (size_t)ph * out_w);
    gpu::Buf& gw = dev.scratch("vae.dec.gw", sizeof(float) * 3 * (size_t)ph * pw);
    gpu::Buf& src_g = dev.scratch("vae.dec.src", sizeof(float) * (size_t)16 * lh * lw);
    if (!acc.ok() || !wacc.ok() || !band.ok() || !gw.ok() || !src_g.ok()) {
        vosr::fail("vae decode: blend buffers allocation failed\n");
    }
    memcpy(src_g.p, sr_latent, sizeof(float) * (size_t)16 * lh * lw);
    run_gauss2d(dev, 3, ph, pw, gw.p);

    float* in = s.in.as<float>();
    const float* out = s.out.as<float>();

    // The accumulation window is [win_y0, win_y0 + ph) of the output canvas. Each row of tiles
    // covers exactly its own window, so the tile accumulator's y0 is always 0; when the window
    // advances, the rows the next row of tiles still touches are slid down instead of being
    // recomputed, and only the rows that enter it fresh are zeroed. A pixel is emitted once no
    // tile row can reach it any more, which is the next row's first canvas row.
    int win_y0 = 0;
    memset(acc.p, 0, sizeof(float) * 3 * (size_t)ph * out_w);
    memset(wacc.p, 0, sizeof(float) * (size_t)ph * out_w);
    for (size_t r = 0; r < h_pos.size(); ++r) {
        const int hi = h_pos[r];
        const int a = hi * AE_FACTOR;
        const int shift = a - win_y0;
        if (shift > 0) {
            const size_t keep = (size_t)(ph - shift) * (size_t)out_w;
            for (int c = 0; c < 3; ++c) {
                float* base = acc.as<float>() + (size_t)c * ph * out_w;
                memmove(base, base + (size_t)shift * out_w, sizeof(float) * keep);
                memset(base + keep, 0, sizeof(float) * ((size_t)shift * (size_t)out_w));
            }
            float* wb = wacc.as<float>();
            memmove(wb, wb + (size_t)shift * out_w, sizeof(float) * keep);
            memset(wb + keep, 0, sizeof(float) * ((size_t)shift * (size_t)out_w));
            win_y0 = a;
        }
        dev.begin();
        for (int wi : w_pos) {
            run_crop(dev, 16, lh, lw, tile_lh, tile_lw, hi, wi, src_g.p, in);
            decode_tile(dev, weights, s, tile_lh, tile_lw);
            run_tile_acc(dev, 3, ph, out_w, ph, pw, 0, wi * AE_FACTOR, out, gw.p, acc.p,
                         wacc.p);
        }
        run_tile_norm(dev, 3, ph, out_w, acc.p, wacc.p, band.p);
        dev.commit();
        const int next_y = (r + 1 < h_pos.size()) ? h_pos[r + 1] * AE_FACTOR : out_h;
        const int ny = std::min(ph, std::max(0, next_y - win_y0));
        if (ny > 0) sink(sink_ctx, win_y0, ny, ph, band.as<float>());
    }
}

} // namespace vosr
