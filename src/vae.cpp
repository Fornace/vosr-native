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

// ---------------------------------------------------------------------------
// LightTAE (taew2_1_v2, Apache-2.0) encoder and decoder: the T = 1 plan.
//
// The checkpoint detects itself: `lighttae.dec.1.weight` present runs this path, `vae.decoder.*`
// present runs the Qwen-Image 2D VAE path above.  Both halves are driven by the same tile grid,
// gaussian blending and band sink as the full VAE, so the pipeline is unchanged.
//
// The reference is TAEHV at T = 1 (taehv.py, `decoder_time_upscale = (False, True, True)`), whose
// temporal structure collapses as follows (verified bit-exact in FP32 against PyTorch, and to
// 65 dB (decode) / 2.9e-3 latent units (encode) with the F16 weights and planes this path runs):
//
//   * a mem-block at T = 1 sees a zero past plane, so its conv.0 multiplies only the first half of
//     its packed input rows (w_row = 2 n_in, IC = n_in): half the FLOPs, identical values.
//   * the decoder duplicates a frame in time at each TGrow, through the two halves of its 1x1
//     matrix; `frames_to_trim = 3` keeps only the last of the four frames, so the frames 0..2 of
//     the last stage are never computed.  The decoder's second stage carries two frames (frame 1's
//     past is frame 0), which is why the 1/2-resolution stage runs twice.
//   * the encoder is fed four identical frames, so its first TPool's two time taps are one folded
//     64 -> 64 matrix (pack time), the next TPool averages the two frames that differ, and every
//     block below it runs at T = 1.
//
// The Wan 2.1 latent statistics live in the checkpoint: the decoder input kernel applies
// z_raw = z * std + mean then Clamp(x) = tanh(x / 3) * 3, and the encoder head has
// (z_raw - mean) / std folded into its rows and bias.  The decoder's last convolution maps [0,1] to
// [-1,1] inside the tensor-op epilogue (out_scale = 2, out_shift = -1, clamp).
// ---------------------------------------------------------------------------

struct LtNames {
    std::string pad[3], up2x[3], cat, catpad, poly2, dec_in, enc_in;
    std::string conv3_64, conv3_64k16, conv3_16, conv1, small_oc_cl;
    LtNames() {
        pad[0] = act_name("kernel_lt_pad", "_64");
        pad[1] = act_name("kernel_lt_pad", "_128");
        pad[2] = act_name("kernel_lt_pad", "_256");
        up2x[0] = act_name("kernel_lt_up2x", "_64");
        up2x[1] = act_name("kernel_lt_up2x", "_128");
        up2x[2] = act_name("kernel_lt_up2x", "_256");
        cat = act_name("kernel_lt_cat");
        catpad = act_name("kernel_lt_catpad");
        poly2 = act_name("kernel_lt_poly2");
        dec_in = "kernel_lt_dec_in_16";
        enc_in = "kernel_lt_enc_in_3";
        conv3_64 = act_name("kernel_vae_conv2d_tensor_3x3_64x64");
        conv3_64k16 = act_name("kernel_vae_conv2d_tensor_3x3_64x64_k16");
        conv3_16 = "kernel_vae_conv2d_tensor_3x3_16x64";
        conv1 = act_name("kernel_vae_conv2d_1x1_64x64");
        small_oc_cl = act_name("kernel_vae_conv2d_small_oc_cl");
    }
    const std::string& pad_at(int C) const {
        return C == 64 ? pad[0] : (C == 128 ? pad[1] : pad[2]);
    }
    const std::string& up_at(int C) const {
        return C == 64 ? up2x[0] : (C == 128 ? up2x[1] : up2x[2]);
    }
};

const LtNames& lt_names() {
    static const LtNames names;
    return names;
}

// The checkpoint names its own VAE, and each half is detected on its own so that a checkpoint can
// keep the full Qwen-Image 2D encoder while running the LightTAE decoder:
//   `lighttae.encoder.*` / `lighttae.decoder.*`  LightTAE (the tensors keep their TAEHV module
//                                                names), 128 tensors, F16 tap-major weights
//   `vae.encoder.*` / `vae.decoder.*`            the full Qwen-Image 2D VAE
bool light_encode(const SafetensorsFile& w) {
    return w.has("lighttae.encoder.0.weight") && w.has("lighttae.encoder.17.weight");
}

bool light_decode(const SafetensorsFile& w) {
    return w.has("lighttae.decoder.1.weight") && w.has("lighttae.decoder.22.weight") &&
           w.has("lighttae.dec.latents_std");
}

// ---------------------------------------------------------------------------
// LightTAE stage launchers.  Every source is a channel-last plane of `VaeAct`; every convolution
// input is the F16 plane with a one pixel zero border that the tensor-op kernels read.
// ---------------------------------------------------------------------------

const int LT_PAD = 1;

// A stage that writes a plane verifies its scratch up front: a channel count that does not match
// the buffer it was handed would otherwise overwrite the next allocation silently.
void lt_need(const gpu::Buf& b, size_t bytes, const char* what) {
    if (b.bytes < bytes) {
        vosr::fail("lighttae: scratch for %s holds %zu bytes, the stage writes %zu\n", what,
                   b.bytes, bytes);
    }
}

// [H][W][C] -> padded [H+2][W+2][C] F16.
void lt_pad(gpu::Device& dev, int C, int H, int W, const void* src, gpu::Buf& dst_pad) {
    lt_need(dst_pad, (size_t)C * (size_t)(H + 2) * (size_t)(W + 2) * sizeof(VaeAct),
            "lt_pad");
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = LT_PAD;
    p.pad_left = LT_PAD;
    p.pad_bottom = LT_PAD;
    p.pad_right = LT_PAD;
    const int PW = W + 2 * LT_PAD;
    const int vecs = PW * (C / 4);
    dev.dispatch(lt_names().pad_at(C), (uint32_t)((vecs + 255) / 256), (uint32_t)(H + 2 * LT_PAD),
                 1, 256, 1, 1, &p, sizeof(p), {src, nullptr, dst_pad.p});
}

// [H][W][C] -> [2H][2W][C] nearest 2x, no border (the decoder's TGrow reads the big plane).
void lt_up2x(gpu::Device& dev, int C, int H, int W, const void* src, gpu::Buf& dst) {
    lt_need(dst, (size_t)C * (size_t)(2 * H) * (size_t)(2 * W) * sizeof(VaeAct), "lt_up2x");
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    const int PW = 2 * W;
    const int vecs = PW * (C / 4);
    dev.dispatch(lt_names().up_at(C), (uint32_t)((vecs + 255) / 256), (uint32_t)(2 * H), 1, 256, 1,
                 1, &p, sizeof(p), {src, nullptr, dst.p});
}

// Two 64-channel planes -> one 128-channel plane (the encoder's second TPool).
void lt_cat(gpu::Device& dev, int H, int W, const void* a, const void* b, gpu::Buf& dst) {
    lt_need(dst, (size_t)128 * (size_t)H * (size_t)W * sizeof(VaeAct), "lt_cat");
    KArgsVaeNormPad p{};
    p.C = 64;
    p.H = H;
    p.W = W;
    const int vecs = W * 16;
    dev.dispatch(lt_names().cat, (uint32_t)((vecs + 255) / 256), (uint32_t)H, 1, 256, 1, 1, &p,
                 sizeof(p), {a, b, dst.p});
}

// Two 64-channel planes -> one padded F16 128-channel conv plane, pixel = [current | past].
void lt_catpad(gpu::Device& dev, int H, int W, const void* cur, const void* past,
              gpu::Buf& dst_pad) {
    lt_need(dst_pad, (size_t)128 * (size_t)(H + 2) * (size_t)(W + 2) * sizeof(VaeAct),
            "lt_catpad");
    KArgsVaeNormPad p{};
    p.C = 64;
    p.H = H;
    p.W = W;
    p.pad_top = LT_PAD;
    p.pad_left = LT_PAD;
    p.pad_bottom = LT_PAD;
    p.pad_right = LT_PAD;
    const int PW = W + 2 * LT_PAD;
    const int vecs = PW * 16;
    dev.dispatch(lt_names().catpad, (uint32_t)((vecs + 255) / 256), (uint32_t)(H + 2 * LT_PAD), 1,
                 256, 1, 1, &p, sizeof(p), {cur, past, dst_pad.p});
}

// Stride-2 gather with the convolution's symmetric padding -> [4][SH][SW][64] F16.
void lt_poly2(gpu::Device& dev, int H, int W, const void* src, gpu::Buf& dst_poly) {
    lt_need(dst_poly, (size_t)64 * 4 * (size_t)((H >> 1) + 1) * (size_t)((W >> 1) + 1) *
                          sizeof(VaeAct), "lt_poly2");
    KArgsVaeNormPad p{};
    p.C = 64;
    p.H = H;
    p.W = W;
    const int SH = (H >> 1) + 1;
    const int SW = (W >> 1) + 1;
    const int vecs = SW * 16;
    dev.dispatch(lt_names().poly2, (uint32_t)((vecs + 255) / 256), (uint32_t)(SH * 4), 1, 256, 1,
                 1, &p, sizeof(p), {src, nullptr, dst_poly.p});
}

// Planar f32 latents [16][H][W] -> denormalised, clamped, padded F16 [H+2][W+2][16].
void lt_dec_in(gpu::Device& dev, int H, int W, const void* lat_planar, const void* mean,
               const void* std, gpu::Buf& dst_pad) {
    lt_need(dst_pad, (size_t)16 * (size_t)(H + 2) * (size_t)(W + 2) * sizeof(VaeAct), "lt_dec_in");
    KArgsVaeNormPad p{};
    p.C = 16;
    p.H = H;
    p.W = W;
    p.pad_top = LT_PAD;
    p.pad_left = LT_PAD;
    p.pad_bottom = LT_PAD;
    p.pad_right = LT_PAD;
    const int PW = W + 2 * LT_PAD;
    const int vecs = PW * 4;
    dev.dispatch(lt_names().dec_in, (uint32_t)((vecs + 255) / 256), (uint32_t)(H + 2 * LT_PAD), 1,
                 256, 1, 1, &p, sizeof(p), {lat_planar, mean, std, dst_pad.p});
}

// Planar f32 rgb [3][H][W] in [-1,1] -> [0,1], padded F16 [H+2][W+2][3].
void lt_enc_in(gpu::Device& dev, int H, int W, const void* rgb_planar, gpu::Buf& dst_pad) {
    lt_need(dst_pad, (size_t)3 * (size_t)(H + 2) * (size_t)(W + 2) * sizeof(VaeAct), "lt_enc_in");
    KArgsVaeNormPad p{};
    p.C = 3;
    p.H = H;
    p.W = W;
    p.pad_top = LT_PAD;
    p.pad_left = LT_PAD;
    p.pad_bottom = LT_PAD;
    p.pad_right = LT_PAD;
    const int PW = W + 2 * LT_PAD;
    dev.dispatch(lt_names().enc_in, (uint32_t)((PW + 255) / 256), (uint32_t)(H + 2 * LT_PAD), 1,
                 256, 1, 1, &p, sizeof(p), {rgb_planar, nullptr, dst_pad.p});
}

struct LtConv {
    int ic = 0;              // 0 = the packed input-channel count
    int w_row = 0;           // 0 = the packed input-channel count
    const void* residual = nullptr;
    bool relu = false;
    float scale = 0.0f;
    float shift = 0.0f;
    int clamp = 0;
    int planar = 0;
};

// plain, relu (+ optional residual), T = 1 mem-block conv.0 (half the packed rows), and the
// decoder's last two convolutions.
LtConv lt_plain() { return LtConv{}; }
LtConv lt_relu(const void* residual = nullptr) {
    LtConv o;
    o.relu = true;
    o.residual = residual;
    return o;
}
LtConv lt_sliced(int n_in) {
    LtConv o;
    o.ic = n_in;
    o.w_row = 2 * n_in;
    o.relu = true;
    return o;
}
LtConv lt_latent_head() {
    LtConv o;
    o.planar = 1;
    return o;
}
LtConv lt_rgb_out() {
    LtConv o;
    o.scale = 2.0f;
    o.shift = -1.0f;
    o.clamp = 1;
    o.planar = 1;
    return o;
}

// One 3x3 convolution of the LightTAE graph.  OC 64 uses the 64-row tensor tile, 128 and 256 the
// 128-row one, 16 (the encoder's latent head) the planar 16-row one; IC 16 is the only shape that
// needs the k-16 tensor mode.
void lt_conv3(gpu::Device& dev, const SafetensorsFile& w, const char* name, int IH, int IW,
              int stride, int pt, int pl, int pb, int pr, const void* xp, const LtConv& o,
              gpu::Buf& out) {
    CachedConv& c = get_conv(w, name);
    const int IC = o.ic != 0 ? o.ic : c.IC;
    KArgsVaeConv2d p{};
    p.IC = IC;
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
    p.has_residual = o.residual ? 1 : 0;
    p.clamp_m1_p1 = o.clamp;
    lt_need(out, (size_t)p.OH * (size_t)p.OW * (size_t)c.OC *
                     (o.planar ? sizeof(float) : sizeof(VaeAct)), name);
    p.w_row = o.w_row;
    p.apply_relu = o.relu ? 1 : 0;
    p.out_scale = o.scale;
    p.out_shift = o.shift;
    if (c.KH != 3 || c.KW != 3) {
        vosr::fail("lighttae: '%s' is not a 3x3 convolution\n", name);
    }
    if (IC == 3) {
        // the encoder's rgb head 3 -> 64: every output channel accumulated in one thread
        if (o.planar) {
            vosr::fail("lighttae: '%s' with IC = 3 needs a channel-last destination\n", name);
        }
        if (c.OC > 128) vosr::fail("lighttae: '%s' has OC = %d for an IC = 3 input\n", name, c.OC);
        dev.dispatch(lt_names().small_oc_cl.c_str(), (uint32_t)((p.OW + 255) / 256),
                     (uint32_t)p.OH, 1, 256, 1, 1, &p, sizeof(p),
                     {c.wt, xp, out.p, c.bias, o.residual});
        return;
    }
    if (c.OC == 3) {
        // the decoder's rgb head: three output planes, every output channel in one thread
        if (!o.planar) {
            vosr::fail("lighttae: '%s' writes the planar tile and cannot go channel last\n", name);
        }
        if ((IC & 31) != 0) vosr::fail("lighttae: '%s' has IC = %d\n", name, IC);
        dev.dispatch("kernel_vae_conv2d_small_oc", (uint32_t)((p.OW + 255) / 256),
                     (uint32_t)p.OH, 1, 256, 1, 1, &p, sizeof(p),
                     {c.wt, xp, out.p, c.bias, o.residual});
        return;
    }
    int TM = 64;
    const char* kname = lt_names().conv3_64.c_str();
    if (c.OC == 16) {
        TM = 16;
        kname = lt_names().conv3_16.c_str();
        if (!o.planar) vosr::fail("lighttae: '%s' is the 16-row conv, which needs a planar tile\n",
                                  name);
    } else if (c.OC % 64 == 0) {
        TM = 64;
        kname = (IC % 32 == 0) ? lt_names().conv3_64.c_str() : lt_names().conv3_64k16.c_str();
    } else if (c.OC % 64 != 0) {
        vosr::fail("lighttae: no 3x3 tensor tile for OC = %d ('%s')\n", c.OC, name);
    }
    if (IC % 32 != 0 && (IC != 16 || c.OC == 16)) {
        vosr::fail("lighttae: no tensor mode for IC = %d ('%s')\n", IC, name);
    }
    const int TN = 64;
    const int tpr = (p.OW + TN - 1) / TN;
    const uint32_t gx = (uint32_t)(tpr * p.OH);
    const uint32_t gy = (uint32_t)((p.OC + TM - 1) / TM);
    dev.dispatch(kname, gx, gy, 1, 128, 1, 1, &p, sizeof(p),
                 {c.wt, xp, out.p, c.bias, o.residual});
}

// One 1x1 convolution (every TGrow / TPool matrix).  `rows` selects an output-channel range of the
// packed matrix: the decoder's last TGrow only keeps the frame that survives the trim, so it runs
// rows [64, 128) alone.
void lt_conv1(gpu::Device& dev, const SafetensorsFile& w, const char* name, int rows_lo, int rows,
              int H, int W, const void* src, gpu::Buf& out) {
    CachedConv& c = get_conv(w, name);
    if (!c.is_1x1()) vosr::fail("lighttae: '%s' is not a 1x1 convolution\n", name);
    if (c.OC % 64 != 0 || rows % 64 != 0) {
        vosr::fail("lighttae: 1x1 '%s' with %d rows is not a 64-row tensor shape\n", name, rows);
    }
    if (c.IC % 32 != 0) vosr::fail("lighttae: 1x1 '%s' has IC = %d\n", name, c.IC);
    KArgsVaeConv2d p{};
    p.IC = c.IC;
    p.OC = rows;
    p.IH = H;
    p.IW = W;
    p.OH = H;
    p.OW = W;
    p.KH = 1;
    p.KW = 1;
    p.stride = 1;
    p.has_bias = c.bias ? 1 : 0;
    const int64_t n = (int64_t)H * W;
    lt_need(out, (size_t)n * (size_t)rows * sizeof(VaeAct), name);
    const int TM = 64, TN = 64;
    const void* wp = (const uint16_t*)c.wt + (size_t)rows_lo * (size_t)c.IC;
    const void* bp = c.bias ? (const float*)c.bias + rows_lo : nullptr;
    dev.dispatch(lt_names().conv1, (uint32_t)((n + TN - 1) / TN),
                 (uint32_t)((rows + TM - 1) / TM), 1, 128, 1, 1, &p, sizeof(p),
                 {wp, src, out.p, bp, nullptr});
}

// ---------------------------------------------------------------------------
// decoder: latent tile [16][lt][lw] f32 -> planar tile [3][8lt][8lw] f32 in [-1,1]
// ---------------------------------------------------------------------------

struct LtDecScratch {
    gpu::Buf in, out;
    gpu::Buf s8[4], s8p;                        // 1/8: 256 channels
    gpu::Buf s4[4], s4u, s4v, s4p128, s4p256;   // 1/4: 128 channels (s4u, s4v, s4p256: 256)
    gpu::Buf s2[2][4], s2g[3], s2p64, s2p128;   // 1/2: two frames of 64 channels
    gpu::Buf f1u, f1a, f1p;                     // full resolution: 64 channels
};

// One mem-block at T = 1: the past plane is zero, so conv.0 multiplies the first n_in of its
// 2 n_in packed input rows.  ReLU is fused into each convolution's store.
void lt_memblock_t1(gpu::Device& dev, const SafetensorsFile& w, const std::string& p, int C,
                    int H, int Wd, const gpu::Buf& in, gpu::Buf& out, gpu::Buf& mid,
                    gpu::Buf& nxt, gpu::Buf& pad) {
    lt_pad(dev, C, H, Wd, in.p, pad);
    lt_conv3(dev, w, (p + ".conv.0").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_sliced(C), mid);
    lt_pad(dev, C, H, Wd, mid.p, pad);
    lt_conv3(dev, w, (p + ".conv.2").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(), nxt);
    lt_pad(dev, C, H, Wd, nxt.p, pad);
    lt_conv3(dev, w, (p + ".conv.4").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(in.p), out);
}

// One mem-block at T = 2: frame 0 reads the zero half of the packed rows, frame 1 reads
// cat([current, past]) as one 2 C plane, and each frame keeps its own residual.
void lt_memblock_t2(gpu::Device& dev, const SafetensorsFile& w, const std::string& p, int C,
                    int H, int Wd, const gpu::Buf& in0, const gpu::Buf& in1, gpu::Buf& out0,
                    gpu::Buf& out1, gpu::Buf& mid0, gpu::Buf& mid1, gpu::Buf& nxt0,
                    gpu::Buf& nxt1, gpu::Buf& pad, gpu::Buf& catpad) {
    lt_pad(dev, C, H, Wd, in0.p, pad);
    lt_conv3(dev, w, (p + ".conv.0").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_sliced(C), mid0);
    lt_catpad(dev, H, Wd, in1.p, in0.p, catpad);
    lt_conv3(dev, w, (p + ".conv.0").c_str(), H, Wd, 1, 1, 1, 1, 1, catpad.p, lt_relu(), mid1);
    lt_pad(dev, C, H, Wd, mid0.p, pad);
    lt_conv3(dev, w, (p + ".conv.2").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(), nxt0);
    lt_pad(dev, C, H, Wd, mid1.p, pad);
    lt_conv3(dev, w, (p + ".conv.2").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(), nxt1);
    lt_pad(dev, C, H, Wd, nxt0.p, pad);
    lt_conv3(dev, w, (p + ".conv.4").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(in0.p), out0);
    lt_pad(dev, C, H, Wd, nxt1.p, pad);
    lt_conv3(dev, w, (p + ".conv.4").c_str(), H, Wd, 1, 1, 1, 1, 1, pad.p, lt_relu(in1.p), out1);
}

void lt_decode_tile(gpu::Device& dev, const SafetensorsFile& w, LtDecScratch& s, int lt, int lw) {
    const void* mean = w.get("lighttae.dec.latents_mean").data;
    const void* std = w.get("lighttae.dec.latents_std").data;
    // ---- 1/8 resolution, one frame ----
    lt_dec_in(dev, lt, lw, s.in.p, mean, std, s.s8p);
    lt_conv3(dev, w, "lighttae.decoder.1", lt, lw, 1, 1, 1, 1, 1, s.s8p.p, lt_relu(), s.s8[0]);
    const char* mb8[3] = {"lighttae.decoder.3", "lighttae.decoder.4", "lighttae.decoder.5"};
    for (int i = 0; i < 3; ++i) {
        gpu::Buf& in = s.s8[i & 1];
        gpu::Buf& out = s.s8[(i & 1) ^ 1];
        lt_memblock_t1(dev, w, mb8[i], 256, lt, lw, in, out, s.s8[2], s.s8[3], s.s8p);
    }
    // ---- upsample to 1/4, TGrow 256 -> 256 at T = 1, then 256 -> 128 ----
    lt_up2x(dev, 256, lt, lw, s.s8[1].p, s.s4u);
    lt_conv1(dev, w, "lighttae.decoder.7.conv", 0, 256, 2 * lt, 2 * lw, s.s4u.p, s.s4v);
    lt_pad(dev, 256, 2 * lt, 2 * lw, s.s4v.p, s.s4p256);
    lt_conv3(dev, w, "lighttae.decoder.8", 2 * lt, 2 * lw, 1, 1, 1, 1, 1, s.s4p256.p, lt_plain(),
             s.s4[1]);
    // conv8 left its result in s4[1]; the three blocks ping-pong from there and land in s4[0]
    const char* mb4[3] = {"lighttae.decoder.9", "lighttae.decoder.10", "lighttae.decoder.11"};
    for (int i = 0; i < 3; ++i) {
        gpu::Buf& in = s.s4[(i & 1) ^ 1];
        gpu::Buf& out = s.s4[i & 1];
        lt_memblock_t1(dev, w, mb4[i], 128, 2 * lt, 2 * lw, in, out, s.s4[2], s.s4[3], s.s4p128);
    }
    // ---- upsample to 1/2, TGrow 128 -> 256 gives the two frames the rest of the decoder needs ----
    lt_up2x(dev, 128, 2 * lt, 2 * lw, s.s4[0].p, s.s2g[0]);   // staging for the 1x1 conv
    lt_conv1(dev, w, "lighttae.decoder.13.conv", 0, 128, 4 * lt, 4 * lw, s.s2g[0].p, s.s2g[1]);
    lt_conv1(dev, w, "lighttae.decoder.13.conv", 128, 128, 4 * lt, 4 * lw, s.s2g[0].p,
             s.s2g[2]);
    // frame 0 and frame 1 at 1/2 resolution, both through conv 128 -> 64
    lt_pad(dev, 128, 4 * lt, 4 * lw, s.s2g[1].p, s.s2p128);
    lt_conv3(dev, w, "lighttae.decoder.14", 4 * lt, 4 * lw, 1, 1, 1, 1, 1, s.s2p128.p, lt_plain(),
             s.s2[0][0]);
    lt_pad(dev, 128, 4 * lt, 4 * lw, s.s2g[2].p, s.s2p128);
    lt_conv3(dev, w, "lighttae.decoder.14", 4 * lt, 4 * lw, 1, 1, 1, 1, 1, s.s2p128.p, lt_plain(),
             s.s2[0][1]);
    // mem-block 15: (s2[0][0], s2[0][1]) -> (s2[1][0], s2[1][1])
    lt_memblock_t2(dev, w, "lighttae.decoder.15", 64, 4 * lt, 4 * lw, s.s2[0][0], s.s2[0][1],
                   s.s2[1][0], s.s2[1][1], s.s2[1][2], s.s2[1][3], s.s2[0][2], s.s2[0][3],
                   s.s2p64, s.s2p128);
    // mem-block 16: -> (s2[0][0], s2[0][1])
    lt_memblock_t2(dev, w, "lighttae.decoder.16", 64, 4 * lt, 4 * lw, s.s2[1][0], s.s2[1][1],
                   s.s2[0][0], s.s2[0][1], s.s2[0][2], s.s2[0][3], s.s2[1][2], s.s2[1][3],
                   s.s2p64, s.s2p128);
    // mem-block 17: -> (s2[1][0], s2[1][1])
    lt_memblock_t2(dev, w, "lighttae.decoder.17", 64, 4 * lt, 4 * lw, s.s2[0][0], s.s2[0][1],
                   s.s2[1][0], s.s2[1][1], s.s2[1][2], s.s2[1][3], s.s2[0][2], s.s2[0][3],
                   s.s2p64, s.s2p128);
    // ---- full resolution: only the frame that survives frames_to_trim = 3 is computed ----
    lt_up2x(dev, 64, 4 * lt, 4 * lw, s.s2[1][1].p, s.f1u);
    lt_conv1(dev, w, "lighttae.decoder.19.conv", 64, 64, 8 * lt, 8 * lw, s.f1u.p, s.f1a);
    lt_pad(dev, 64, 8 * lt, 8 * lw, s.f1a.p, s.f1p);
    lt_conv3(dev, w, "lighttae.decoder.20", 8 * lt, 8 * lw, 1, 1, 1, 1, 1, s.f1p.p, lt_relu(),
             s.f1a);
    lt_pad(dev, 64, 8 * lt, 8 * lw, s.f1a.p, s.f1p);
    lt_conv3(dev, w, "lighttae.decoder.22", 8 * lt, 8 * lw, 1, 1, 1, 1, 1, s.f1p.p, lt_rgb_out(),
             s.out);
}

LtDecScratch ensure_lt_dec_scratch(gpu::Device& dev, int lt, int lw) {
    LtDecScratch s;
    const size_t h = sizeof(VaeAct);
    const size_t f = sizeof(float);
    const int p8 = lt, q8 = lw;          // 1/8
    const int p4 = 2 * lt, q4 = 2 * lw;  // 1/4
    const int p2 = 4 * lt, q2 = 4 * lw;  // 1/2
    const int p1 = 8 * lt, q1 = 8 * lw;  // full
    s.in = dev.scratch("lt.dec.in", (size_t)16 * p8 * q8 * f);
    s.out = dev.scratch("lt.dec.out", (size_t)3 * p1 * q1 * f);
    for (int i = 0; i < 4; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "lt.dec.s8_%d", i);
        s.s8[i] = dev.scratch(name, (size_t)256 * p8 * q8 * h);
    }
    s.s8p = dev.scratch("lt.dec.s8p", (size_t)256 * (p8 + 2) * (q8 + 2) * h);
    {
        static const char* names[4] = {"lt.dec.s4a", "lt.dec.s4b", "lt.dec.s4c", "lt.dec.s4d"};
        for (int i = 0; i < 4; ++i) {
            s.s4[i] = dev.scratch(names[i], (size_t)128 * p4 * q4 * h);
        }
    }
    s.s4u = dev.scratch("lt.dec.s4u", (size_t)256 * p4 * q4 * h);
    s.s4v = dev.scratch("lt.dec.s4v", (size_t)256 * p4 * q4 * h);
    s.s4p128 = dev.scratch("lt.dec.s4p128", (size_t)128 * (p4 + 2) * (q4 + 2) * h);
    s.s4p256 = dev.scratch("lt.dec.s4p256", (size_t)256 * (p4 + 2) * (q4 + 2) * h);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            char name[32];
            snprintf(name, sizeof(name), "lt.dec.s2_%d_%d", i, j);
            s.s2[i][j] = dev.scratch(name, (size_t)64 * p2 * q2 * h);
        }
    }
    for (int i = 0; i < 3; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "lt.dec.s2g_%d", i);
        s.s2g[i] = dev.scratch(name, (size_t)128 * p2 * q2 * h);
    }
    s.s2p64 = dev.scratch("lt.dec.s2p64", (size_t)64 * (p2 + 2) * (q2 + 2) * h);
    s.s2p128 = dev.scratch("lt.dec.s2p128", (size_t)128 * (p2 + 2) * (q2 + 2) * h);
    s.f1u = dev.scratch("lt.dec.f1u", (size_t)64 * p1 * q1 * h);
    s.f1a = dev.scratch("lt.dec.f1a", (size_t)64 * p1 * q1 * h);
    s.f1p = dev.scratch("lt.dec.f1p", (size_t)64 * (p1 + 2) * (q1 + 2) * h);
    return s;
}

// ---------------------------------------------------------------------------
// encoder: pixel tile [3][IH][IW] f32 in [-1,1] -> planar latent tile [16][IH/8][IW/8] f32
// ---------------------------------------------------------------------------

struct LtEncScratch {
    gpu::Buf in, out;
    gpu::Buf e_in, e_a, e_b, e_p, e_poly;                       // full resolution, 64 channels
    gpu::Buf h[2][4], h_cat, h_p, h_catpad, h_poly;             // 1/2: two frames, 64 channels
    gpu::Buf q[4], q_p, q_poly;                                 // 1/4, 64 channels
    gpu::Buf l[4], l_p;                                         // 1/8, 64 channels
};

void lt_encode_tile(gpu::Device& dev, const SafetensorsFile& w, LtEncScratch& s, int IH, int IW) {
    // ---- full resolution: conv_in, the folded first pool, then the first stride-2 conv ----
    lt_enc_in(dev, IH, IW, s.in.p, s.e_in);
    lt_conv3(dev, w, "lighttae.encoder.0", IH, IW, 1, 1, 1, 1, 1, s.e_in.p, lt_relu(), s.e_a);
    lt_conv1(dev, w, "lighttae.encoder.2.conv", 0, 64, IH, IW, s.e_a.p, s.e_b);
    lt_poly2(dev, IH, IW, s.e_b.p, s.e_poly);
    lt_conv3(dev, w, "lighttae.encoder.3", IH, IW, 2, 0, 0, 1, 1, s.e_poly.p, lt_plain(),
             s.e_a);                                    // -> (IH/2, IW/2)
    const int H2 = IH / 2, W2 = IW / 2;
    // ---- 1/2 resolution, two live frames ----
    lt_memblock_t2(dev, w, "lighttae.encoder.4", 64, H2, W2, s.e_a, s.e_a, s.h[0][0], s.h[0][1],
                   s.h[1][2], s.h[1][3], s.h[1][0], s.h[1][1], s.h_p, s.h_catpad);
    lt_memblock_t2(dev, w, "lighttae.encoder.5", 64, H2, W2, s.h[0][0], s.h[0][1], s.h[1][0],
                   s.h[1][1], s.h[0][2], s.h[0][3], s.h[1][2], s.h[1][3], s.h_p, s.h_catpad);
    lt_memblock_t2(dev, w, "lighttae.encoder.6", 64, H2, W2, s.h[1][0], s.h[1][1], s.h[0][0],
                   s.h[0][1], s.h[1][2], s.h[1][3], s.h[0][2], s.h[0][3], s.h_p, s.h_catpad);
    // ---- the second TPool averages the two frames that differ, then a stride-2 conv ----
    lt_cat(dev, H2, W2, s.h[0][0].p, s.h[0][1].p, s.h_cat);
    lt_conv1(dev, w, "lighttae.encoder.7.conv", 0, 64, H2, W2, s.h_cat.p, s.h[1][0]);
    lt_poly2(dev, H2, W2, s.h[1][0].p, s.h_poly);
    lt_conv3(dev, w, "lighttae.encoder.8", H2, W2, 2, 0, 0, 1, 1, s.h_poly.p, lt_plain(),
             s.q[0]);                                   // -> (H2/2, W2/2)
    const int H4 = H2 / 2, W4 = W2 / 2;
    // ---- 1/4 and 1/8 resolution, one frame each ----
    const char* mbq[3] = {"lighttae.encoder.9", "lighttae.encoder.10", "lighttae.encoder.11"};
    for (int i = 0; i < 3; ++i) {
        lt_memblock_t1(dev, w, mbq[i], 64, H4, W4, s.q[i & 1], s.q[(i & 1) ^ 1], s.q[2], s.q[3],
                       s.q_p);
    }
    lt_conv1(dev, w, "lighttae.encoder.12.conv", 0, 64, H4, W4, s.q[1].p, s.q[0]);
    lt_poly2(dev, H4, W4, s.q[0].p, s.q_poly);
    lt_conv3(dev, w, "lighttae.encoder.13", H4, W4, 2, 0, 0, 1, 1, s.q_poly.p, lt_plain(),
             s.l[0]);                                   // -> (H4/2, W4/2)
    const int H8 = H4 / 2, W8 = W4 / 2;
    const char* mbl[3] = {"lighttae.encoder.14", "lighttae.encoder.15", "lighttae.encoder.16"};
    for (int i = 0; i < 3; ++i) {
        lt_memblock_t1(dev, w, mbl[i], 64, H8, W8, s.l[i & 1], s.l[(i & 1) ^ 1], s.l[2], s.l[3],
                       s.l_p);
    }
    // ---- latent head: (W x + b - wan_mean) / wan_std already folded into the packed rows ----
    lt_pad(dev, 64, H8, W8, s.l[1].p, s.l_p);
    lt_conv3(dev, w, "lighttae.encoder.17", H8, W8, 1, 1, 1, 1, 1, s.l_p.p, lt_latent_head(),
             s.out);
}

LtEncScratch ensure_lt_enc_scratch(gpu::Device& dev, int IH, int IW) {
    LtEncScratch s;
    const size_t h = sizeof(VaeAct);
    const size_t f = sizeof(float);
    const int H2 = IH / 2, W2 = IW / 2;
    const int H4 = H2 / 2, W4 = W2 / 2;
    const int H8 = H4 / 2, W8 = W4 / 2;
    s.in = dev.scratch("lt.enc.in", (size_t)3 * IH * IW * f);
    s.out = dev.scratch("lt.enc.out", (size_t)16 * H8 * W8 * f);
    s.e_in = dev.scratch("lt.enc.e_in", (size_t)3 * (IH + 2) * (IW + 2) * h);
    s.e_a = dev.scratch("lt.enc.e_a", (size_t)64 * IH * IW * h);
    s.e_b = dev.scratch("lt.enc.e_b", (size_t)64 * IH * IW * h);
    s.e_p = dev.scratch("lt.enc.e_p", (size_t)64 * (IH + 2) * (IW + 2) * h);
    s.e_poly = dev.scratch("lt.enc.e_poly", (size_t)64 * 4 * ((IH >> 1) + 1) * ((IW >> 1) + 1) * h);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i == 2 && j > 0) break;
            char name[32];
            snprintf(name, sizeof(name), "lt.enc.h_%d_%d", i, j);
            s.h[i][j] = dev.scratch(name, (size_t)64 * H2 * W2 * h);
        }
    }
    s.h_cat = dev.scratch("lt.enc.h_cat", (size_t)128 * H2 * W2 * h);
    s.h_p = dev.scratch("lt.enc.h_p", (size_t)64 * (H2 + 2) * (W2 + 2) * h);
    s.h_catpad = dev.scratch("lt.enc.h_catpad", (size_t)128 * (H2 + 2) * (W2 + 2) * h);
    s.h_poly = dev.scratch("lt.enc.h_poly", (size_t)64 * 4 * ((H2 >> 1) + 1) * ((W2 >> 1) + 1) * h);
    for (int i = 0; i < 4; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "lt.enc.q_%d", i);
        s.q[i] = dev.scratch(name, (size_t)64 * H4 * W4 * h);
    }
    s.q_p = dev.scratch("lt.enc.q_p", (size_t)64 * (H4 + 2) * (W4 + 2) * h);
    s.q_poly = dev.scratch("lt.enc.q_poly", (size_t)64 * 4 * ((H4 >> 1) + 1) * ((W4 >> 1) + 1) * h);
    for (int i = 0; i < 4; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "lt.enc.l_%d", i);
        s.l[i] = dev.scratch(name, (size_t)64 * H8 * W8 * h);
    }
    s.l_p = dev.scratch("lt.enc.l_p", (size_t)64 * (H8 + 2) * (W8 + 2) * h);
    return s;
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
    const bool light = light_encode(weights);
    VaeScratch s{};
    LtEncScratch ls;
    if (light) {
        ls = ensure_lt_enc_scratch(dev, tile_h * AE_FACTOR, tile_w * AE_FACTOR);
    } else {
        s = ensure_scratch(dev, tile_pix, tile_h * AE_FACTOR, tile_w * AE_FACTOR);
    }

    const int lc = 16;
    const int th = tile_h, tw = tile_w;
    gpu::Buf& acc = dev.scratch("vae.enc.acc", sizeof(float) * (size_t)lc * lh_p * lw_p);
    gpu::Buf& wacc = dev.scratch("vae.enc.wacc", sizeof(float) * (size_t)lh_p * lw_p);
    gpu::Buf& gw = dev.scratch("vae.enc.gw", sizeof(float) * (size_t)lc * th * tw);
    gpu::Buf& lat = dev.scratch("vae.enc.lat", sizeof(float) * (size_t)lc * lh_p * lw_p);
    memset(acc.p, 0, sizeof(float) * (size_t)lc * lh_p * lw_p);
    memset(wacc.p, 0, sizeof(float) * (size_t)lh_p * lw_p);
    run_gauss2d(dev, lc, th, tw, gw.p);

    float* in = light ? ls.in.as<float>() : s.in.as<float>();
    const float* out = light ? ls.out.as<float>() : s.out.as<float>();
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
            if (light) {
                lt_encode_tile(dev, weights, ls, tile_px_h, tile_px_w);
            } else {
                encode_tile(dev, weights, s, tile_px_h, tile_px_w);
            }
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
    const bool light = light_decode(weights);
    VaeScratch s{};
    LtDecScratch ls;
    if (light) {
        ls = ensure_lt_dec_scratch(dev, tile_lh, tile_lw);
    } else {
        s = ensure_scratch(dev, (int64_t)tile_lh * AE_FACTOR * tile_lw * AE_FACTOR,
                           tile_lh * AE_FACTOR, tile_lw * AE_FACTOR);
    }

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

    float* in = light ? ls.in.as<float>() : s.in.as<float>();
    const float* out = light ? ls.out.as<float>() : s.out.as<float>();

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
            if (light) {
                lt_decode_tile(dev, weights, ls, tile_lh, tile_lw);
            } else {
                decode_tile(dev, weights, s, tile_lh, tile_lw);
            }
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
