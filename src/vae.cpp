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
// Conv activations are F16 zero-padded **channel-last** planes ([PH][PW][IC], polyphase
// [4][SH][SW][IC] for the stride-2 convolution); accumulation and results are F32.  Both operands
// of the 3x3 tensor conv are then stride-1 along their contraction axis.
//
// kernel_vae_rmsnorm_silu_pad_f16        params KArgsVaeNormPad
//   [1] src f32 [C][H][W] [2] gamma f32 [C] [3] dst_pad f16 [PH][PW][C]
//   y = F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma  (+ SiLU when apply_silu)
//   grid (ceil(PW/8), PH, 1) threads (256, 1, 1); one simdgroup per pixel, used for C = 384 on
//   planes of at most 64x64
// kernel_vae_rmsnorm_silu_pad_f16_t{32,16}_{96,192,384}   params KArgsVaeNormPad
//   same buffers and maths, but the plane is transposed through threadgroup memory (F32) so that
//   both the planar read and the channel-last write are coalesced
//   grid (ceil(PW/TGPIX), PH, 1) threads (256, 1, 1), TGPIX = 32 for C = 96 and 16 above
// kernel_vae_rmsnorm_silu_f32            params KArgsVaeNormPad
//   [1] src f32 [C][H][W] [2] gamma [3] dst f32 [C][H][W]     grid (H,1,1) threads 256
// kernel_vae_pad_f16                     params KArgsVaeNormPad
//   [1] src f32 [C][H][W] [2] unused [3] dst_pad f16 [PH][PW][C]
//   grid (ceil(PW/256), PH, 1) threads (256, 1, 1)
// kernel_vae_pad_poly2_f16_t16_{96,192,384}   params KArgsVaeNormPad
//   [1] src f32 [C][H][W] [2] unused [3] dst f16 [4][SH][SW][C], SH = (H>>1)+1, SW = (W>>1)+1
//   grid (ceil(SW/TGPIX), SH * 4, 1) threads (256, 1, 1); the row index is ry * 4 + poly
// kernel_vae_upsample2x_pad_f16_t16_{192,384}   params KArgsVaeNormPad {C,H,W,0,...}
//   [1] src f32 [C][H][W] [2] unused [3] dst f16 [2H+2][2W+2][C]  (nearest 2x, 1 px zero border)
//   grid (ceil((2W+2)/TGPIX), 2H+2, 1) threads (256, 1, 1), TGPIX = 16
// kernel_vae_conv2d_small_oc             params KArgsVaeConv2d
//   [1] w f16 [KH*KW][OC][IC] (tap major)  [2] xp f16 [PH][PW][IC]  [3] dst f32 [OC][OH][OW]
//   [4] bias f32 [OC] (null if has_bias==0)  [5] residual f32 [OC][OH][OW] (null if unused)
//   grid (ceil(OW/256), OH, OC) threads (256, 1, 1)   (PH = IH+pt+pb, PW = IW+pl+pr)
//   The IC == 3 and the OC == 3 kernels accumulate every output channel per thread and only run
//   the z = 0 threadgroups, so those shapes are launched with gz = 1.
// kernel_vae_conv2d_tensor_3x3_*        params KArgsVaeConv2d, same weight layout
//   grid (ceil(OW/64)*OH, ceil(OC/TM), 1) threads (128, 1, 1), TM = 16 / 96 / 128
// kernel_vae_conv2d_1x1_64x64            params KArgsVaeConv2d
//   [1] w f16 [OC][IC] [2] x f32 [IC][N] [3] dst f32 [OC][N]
//   grid (ceil(N/64), ceil(OC/64), 1) threads (128, 1, 1)
// kernel_vae_conv2d_1x1_small            params KArgsVaeConv2d
//   [1] w f16 [OC][IC] [2] x f32 [IC][N] [3] dst f32 [OC][N]
//   [4] bias, [5] residual (null when unused)
//   grid (ceil(N/256), 1, 1) threads (256, 1, 1), N = OH*OW
// kernel_crop_2d_f32                     params KTileAcc {C, H, W, th, tw, y0, x0, pad0}
//   [1] src f32 [C][H][W]  [2] dst_tile f32 [C][th][tw]
//   grid (C, th, 1) threads (128, 1, 1)   (GPU tile crop out of the staged full image)
// kernel_vae_qkv_to_f16_nc               params KArgsVaeAttn {C, N, unused, pad0}
//   [1] qkv f32 [3][C][N]  [2] out f16 [3][N][C]  (transpose + cast, 32 x 32 tiles)
//   grid (ceil(N/32), ceil(C/32), 3) threads (256, 1, 1)
// kernel_vae_mid_attn                    params KArgsVaeAttn {C, N, scale, pad0}
//   [1] qkv f16 [3][N][C]  [2] dst f32 [C][N]     grid (ceil(N/32), 1, 1) threads 256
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
        fprintf(stderr, "vae: '%s.weight' must be F16 (got %s)\n", name.c_str(), wt.dtype.c_str());
        abort();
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
            fprintf(stderr, "vae: '%s.weight' has %lld taps, expected 9\n", name.c_str(),
                    (long long)wt.shape[0]);
            abort();
        }
        c.KH = 3;
        c.KW = 3;
        c.OC = (int)wt.shape[1];
        c.IC = (int)wt.shape[2];
    } else {
        fprintf(stderr, "vae: unexpected weight rank %zu for '%s.weight'\n", wt.shape.size(),
                name.c_str());
        abort();
    }
    c.name = name;
    c.bias = weights.has(name + ".bias") ? weights.get(name + ".bias").data : nullptr;
    c.wt = wt.data;
    auto res = cache.map.emplace(name, c);
    return res.first->second;
}

// ---------------------------------------------------------------------------
// kernel launchers
// ---------------------------------------------------------------------------

void run_rmsnorm_pad(gpu::Device& dev, int C, int H, int W, const void* gamma, bool silu,
                     int pt, int pl, int pb, int pr, const void* src, void* dst_pad_f16) {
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
    // The output plane is channel last, so the planar F32 source has to be transposed. The
    // threadgroup-tile kernels do that in one pass with coalesced reads and writes; the
    // per-simdgroup kernel keeps a whole pixel in registers and only beats them on the smallest
    // C = 384 plane (64x64: 0.078 vs 0.091 ms). Tile width: 32 pixels while the tile fits in
    // 13 KB (C = 96), 16 above that, because at 26 KB the threadgroup occupancy halves.
    if (C == 384 && (int64_t)H * W <= 4096) {
        dev.dispatch("kernel_vae_rmsnorm_silu_pad_f16", (uint32_t)((PW + 7) / 8), (uint32_t)PH, 1,
                     256, 1, 1, &p, sizeof(p), {src, gamma, dst_pad_f16});
        return;
    }
    const char* kname = nullptr;
    int tpx = 16;
    if (C == 96) {
        kname = "kernel_vae_rmsnorm_silu_pad_f16_t32_96";
        tpx = 32;
    } else if (C == 192) {
        kname = "kernel_vae_rmsnorm_silu_pad_f16_t16_192";
    } else if (C == 384) {
        kname = "kernel_vae_rmsnorm_silu_pad_f16_t16_384";
    } else {
        fprintf(stderr, "vae: no channel-last norm+pad kernel for C = %d\n", C);
        abort();
    }
    dev.dispatch(kname, (uint32_t)((PW + tpx - 1) / tpx), (uint32_t)PH, 1, 256, 1, 1, &p,
                 sizeof(p), {src, gamma, dst_pad_f16});
}

void run_rmsnorm_f32(gpu::Device& dev, int C, int H, int W, const void* gamma, bool silu,
                     const void* src, void* dst) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = 0;
    p.pad_left = 0;
    p.pad_bottom = 0;
    p.pad_right = 0;
    p.apply_silu = silu ? 1 : 0;
    dev.dispatch("kernel_vae_rmsnorm_silu_f32", (uint32_t)((W + 7) / 8), (uint32_t)H, 1, 256, 1,
                 1, &p, sizeof(p), {src, gamma, dst});
}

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

// Polyphase 2x2 de-interleaved zero padding: writes [4][SH][SW][C] with SH = (H>>1)+1. The grid
// row index is ry * 4 + poly, so the four phases of one source row are dispatched next to each
// other and share their source cache lines.
void run_pad_poly2_f16(gpu::Device& dev, int C, int H, int W, const void* src, void* dst_poly_f16) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    const int SH = (H >> 1) + 1;
    const int SW = (W >> 1) + 1;
    const char* kname = nullptr;
    if (C == 96) kname = "kernel_vae_pad_poly2_f16_t16_96";
    else if (C == 192) kname = "kernel_vae_pad_poly2_f16_t16_192";
    else if (C == 384) kname = "kernel_vae_pad_poly2_f16_t16_384";
    else {
        fprintf(stderr, "vae: no channel-last polyphase pad kernel for C = %d\n", C);
        abort();
    }
    dev.dispatch(kname, (uint32_t)((SW + 15) / 16), (uint32_t)(SH * 4), 1, 256, 1, 1, &p,
                 sizeof(p), {src, nullptr, dst_poly_f16});
}

void run_upsample2x(gpu::Device& dev, int C, int H, int W, const void* src, void* dst_pad_f16) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    const char* kname = (C == 192) ? "kernel_vae_upsample2x_pad_f16_t16_192"
                                   : "kernel_vae_upsample2x_pad_f16_t16_384";
    if (C != 192 && C != 384) {
        fprintf(stderr, "vae: no channel-last upsample kernel for C = %d\n", C);
        abort();
    }
    dev.dispatch(kname, (uint32_t)((2 * W + 2 + 15) / 16), (uint32_t)(2 * H + 2), 1, 256, 1, 1, &p,
                 sizeof(p), {src, nullptr, dst_pad_f16});
}

// 3x3 (or KHxKW) convolution from a padded F16 plane.
void run_conv3(gpu::Device& dev, CachedConv& c, int IH, int IW, int stride, int pt, int pl,
               int pb, int pr, const void* xp_f16, const void* residual, void* out, int clamp) {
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
        const char* kname = "kernel_vae_conv2d_tensor_3x3_128x64";
        if (c.OC == 16) {
            TM = 16;
            kname = "kernel_vae_conv2d_tensor_3x3_16x64";
        } else if (c.IC == 16 && use_96x64(c.OC)) {
            TM = 96;
            kname = "kernel_vae_conv2d_tensor_3x3_96x64_k16";
        } else if (use_96x64(c.OC)) {
            TM = 96;
            kname = "kernel_vae_conv2d_tensor_3x3_96x64";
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
    const uint32_t gz = (ic3_all_oc || oc3_all_ic) ? 1u : (uint32_t)p.OC;
    dev.dispatch("kernel_vae_conv2d_small_oc", (uint32_t)((p.OW + 255) / 256), (uint32_t)p.OH,
                 gz, 256, 1, 1, &p, sizeof(p), {c.wt, xp_f16, out, c.bias, residual});
}

void run_conv1(gpu::Device& dev, CachedConv& c, int H, int W, const void* x,
               const void* residual, void* out) {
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
    p.pad_top = 0;
    p.pad_left = 0;
    p.pad_bottom = 0;
    p.pad_right = 0;
    p.has_bias = c.bias ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.clamp_m1_p1 = 0;
    const int64_t n = (int64_t)H * W;
    if (c.tensor1()) {
        const int TM = 64, TN = 64;
        dev.dispatch("kernel_vae_conv2d_1x1_64x64", (uint32_t)((n + TN - 1) / TN),
                     (uint32_t)((p.OC + TM - 1) / TM), 1, 128, 1, 1, &p, sizeof(p),
                     {c.wt, x, out, c.bias, residual});
        return;
    }
    dev.dispatch("kernel_vae_conv2d_1x1_small", (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, &p,
                 sizeof(p), {c.wt, x, out, c.bias, residual});
}

// to_qkv [3C][N] F32 -> [3][N][C] F16 so the mid-block attention can run both of its matmuls on
// the tensor units with a contiguous contraction axis and half the K/V bytes.
void run_qkv_f16(gpu::Device& dev, int C, int N, const void* qkv_f32, void* out_f16) {
    KVaeAttn p{C, N, 0.0f, 0};
    dev.dispatch("kernel_vae_qkv_to_f16_nc", (uint32_t)((N + 31) / 32), (uint32_t)((C + 31) / 32),
                 3, 256, 1, 1, &p, sizeof(p), {qkv_f32, out_f16});
}

void run_mid_attn(gpu::Device& dev, int C, int N, const void* qkv_f16, void* out) {
    KVaeAttn p{C, N, 1.0f / std::sqrt((float)C), 0};
    dev.dispatch("kernel_vae_mid_attn", (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1, &p, sizeof(p),
                 {qkv_f16, out});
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
//   cur, nxt, tmp   F32 feature maps    96 * max_pix floats
//   skip            F32 rank-change shortcut output, 48 * max_pix floats
//   xp              F16 padded conv input, 96 * (P+4)^2 halves
// ---------------------------------------------------------------------------

struct VaeScratch {
    gpu::Buf in, out, cur, nxt, tmp, skip, xp;
    int64_t max_pix = -1;

    float* curf() const { return cur.as<float>(); }
    float* nxtf() const { return nxt.as<float>(); }
    float* tmpf() const { return tmp.as<float>(); }
    float* skipf() const { return skip.as<float>(); }
    void* xpp() const { return xp.p; }
};

void release_scratch(VaeScratch& s, gpu::Device& dev) {
    for (gpu::Buf* b : {&s.in, &s.out, &s.cur, &s.nxt, &s.tmp, &s.skip, &s.xp}) {
        if (b->ok()) dev.free_buf(*b);
    }
    s.max_pix = -1;
}

void ensure_scratch(gpu::Device& dev, VaeScratch& s, int64_t max_pix, int tile_h, int tile_w) {
    if (s.max_pix >= max_pix && s.in.ok() && s.xp.ok()) return;
    release_scratch(s, dev);
    const size_t f = sizeof(float);
    // padded F16 conv input. The largest plane is the last 2x upsample staging,
    // [192][P+2][P+2] (P = tile_h); norm pads are [96][P+2][P+2] at most, the mid-block
    // staging [384][P/2+2][P/2+2]. Size for the 192 channel staging plus margin.
    const int64_t pad_elems = (int64_t)192 * (tile_h + 4) * (tile_w + 4);
    s.in = dev.alloc((size_t)(16 * max_pix) * f);
    s.out = dev.alloc((size_t)(16 * max_pix) * f);
    s.cur = dev.alloc((size_t)(96 * max_pix) * f);
    s.nxt = dev.alloc((size_t)(96 * max_pix) * f);
    s.tmp = dev.alloc((size_t)(96 * max_pix) * f);
    s.skip = dev.alloc((size_t)(48 * max_pix) * f);
    s.xp = dev.alloc((size_t)pad_elems * sizeof(uint16_t));
    if (!s.in.ok() || !s.out.ok() || !s.cur.ok() || !s.nxt.ok() || !s.tmp.ok() || !s.skip.ok() ||
        !s.xp.ok()) {
        fprintf(stderr, "vae: scratch allocation failed for max_pix=%lld\n", (long long)max_pix);
        abort();
    }
    s.max_pix = max_pix;
}

// ---------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------

void res_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
               const float* cur, float* nxt, float* T, float* S, void* xp,
               int IC, int OC, int H, int Wd) {
    const float* resid = cur;
    if (IC != OC) {
        run_conv1(dev, get_conv(w, p + ".conv_shortcut"), H, Wd, cur, nullptr, S);
        resid = S;
    }
    run_rmsnorm_pad(dev, IC, H, Wd, w.get(p + ".norm1.gamma").data, true, 1, 1, 1, 1, cur, xp);
    run_conv3(dev, get_conv(w, p + ".conv1"), H, Wd, 1, 1, 1, 1, 1, xp, nullptr, T, 0);
    run_rmsnorm_pad(dev, OC, H, Wd, w.get(p + ".norm2.gamma").data, true, 1, 1, 1, 1, T, xp);
    run_conv3(dev, get_conv(w, p + ".conv2"), H, Wd, 1, 1, 1, 1, 1, xp, resid, nxt, 0);
}

void attention_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
                     const float* cur, float* nxt, float* T, float* Q, void* xp,
                     int C, int H, int Wd) {
    // identity = cur; x = RMSNorm2D(x); qkv = to_qkv(x); attn; proj + identity
    // (so the 1x1 convs, the qkv staging and the attention all read and write distinct extents;
    //  xp holds the F16 [3][N][C] qkv staging that the attention consumes)
    const int N = H * Wd;
    run_rmsnorm_f32(dev, C, H, Wd, w.get(p + ".norm.gamma").data, false, cur, T);
    run_conv1(dev, get_conv(w, p + ".to_qkv"), H, Wd, T, nullptr, Q); // [3C][N] f32
    run_qkv_f16(dev, C, N, Q, xp);                                    // [3][N][C] f16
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

void tile_params(int tile_size_px, int tile_overlap_px, int lh, int lw, int& lt, int& ov) {
    lt = std::max(tile_size_px / AE_FACTOR, 1);
    ov = std::max(tile_overlap_px / AE_FACTOR, 1);
    lt = std::min(lt, std::min(lh, lw));
    ov = std::min(ov, lt - 1);
}

// _pad_to_multiple(x, 8) with mode="reflect" (reflect101), right/bottom only
void pad_reflect(const float* src, int C, int H, int W, int Hp, int Wp, std::vector<float>& dst) {
    dst.assign((size_t)C * Hp * Wp, 0.0f);
    std::vector<int> col((size_t)Wp), row((size_t)Hp);
    for (int x = 0; x < Wp; ++x) {
        int m = (x < W) ? x : (2 * (W - 1) - x);
        col[(size_t)x] = m < 0 ? 0 : (m >= W ? W - 1 : m);
    }
    for (int y = 0; y < Hp; ++y) {
        int m = (y < H) ? y : (2 * (H - 1) - y);
        row[(size_t)y] = m < 0 ? 0 : (m >= H ? H - 1 : m);
    }
    for (int c = 0; c < C; ++c) {
        const float* s = src + (size_t)c * H * W;
        float* d = dst.data() + (size_t)c * Hp * Wp;
        for (int y = 0; y < Hp; ++y) {
            const float* srow = s + (size_t)row[(size_t)y] * W;
            float* drow = d + (size_t)y * Wp;
            for (int x = 0; x < Wp; ++x) drow[x] = srow[col[(size_t)x]];
        }
    }
}

// ---------------------------------------------------------------------------
// one encoder tile: s.in ([3][IH][IW] f32) -> s.out ([16][IH/8][IW/8] f32)
// ---------------------------------------------------------------------------

void encode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int IH, int IW) {
    float* A = s.curf();
    float* B = s.nxtf();
    float* T = s.tmpf();
    float* S = s.skipf();
    void* xp = s.xpp();

    int h = IH, wd = IW;
    run_pad_f16(dev, 3, h, wd, 1, 1, 1, 1, s.in.p, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.conv_in"), h, wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0);

    // down_blocks.0, .1 : 96 -> 96
    res_block(dev, w, "vae.encoder.down_blocks.0", A, B, T, S, xp, 96, 96, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.1", B, A, T, S, xp, 96, 96, h, wd);
    // down_blocks.2 : ZeroPad2d((0,1,0,1)) + 3x3 stride 2, 96 -> 96
    run_pad_poly2_f16(dev, 96, h, wd, A, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.2.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, B, 0);
    h /= 2;
    wd /= 2;
    // down_blocks.3 : 96 -> 192 ; down_blocks.4 : 192 -> 192
    res_block(dev, w, "vae.encoder.down_blocks.3", B, A, T, S, xp, 96, 192, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.4", A, B, T, S, xp, 192, 192, h, wd);
    // down_blocks.5 : Downsample 192 -> 192
    run_pad_poly2_f16(dev, 192, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.5.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, A, 0);
    h /= 2;
    wd /= 2;
    // down_blocks.6 : 192 -> 384 ; down_blocks.7 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.6", A, B, T, S, xp, 192, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.7", B, A, T, S, xp, 384, 384, h, wd);
    // down_blocks.8 : Downsample 384 -> 384
    run_pad_poly2_f16(dev, 384, h, wd, A, xp);
    run_conv3(dev, get_conv(w, "vae.encoder.down_blocks.8.resample.1"), h, wd, 2, 0, 0, 1, 1,
              xp, nullptr, B, 0);
    h /= 2;
    wd /= 2;
    // down_blocks.9, .10 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.9", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.10", A, B, T, S, xp, 384, 384, h, wd);
    // mid_block : resnets.0 -> attentions.0 -> resnets.1
    res_block(dev, w, "vae.encoder.mid_block.resnets.0", B, A, T, S, xp, 384, 384, h, wd);
    attention_block(dev, w, "vae.encoder.mid_block.attentions.0", A, B, T, S, xp, 384, h, wd);
    res_block(dev, w, "vae.encoder.mid_block.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    // norm_out (RMSNorm2D + SiLU) -> conv_out(384 -> 16)
    run_rmsnorm_pad(dev, 384, h, wd, w.get("vae.encoder.norm_out.gamma").data, true, 1, 1, 1, 1, A,
                    xp);
    run_conv3(dev, get_conv(w, "vae.encoder.conv_out"), h, wd, 1, 1, 1, 1, 1, xp, nullptr,
              s.out.as<float>(), 0);
}

// ---------------------------------------------------------------------------
// one decoder tile: s.in ([16][lt][lw] f32) -> s.out ([3][8lt][8lw] f32)
// ---------------------------------------------------------------------------

void decode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int lt, int lw_tile) {
    float* A = s.curf();
    float* B = s.nxtf();
    float* T = s.tmpf();
    float* S = s.skipf();
    void* xp = s.xpp();

    int h = lt, wd = lw_tile;

    // post_quant_conv (1x1 16 -> 16) then conv_in (3x3 16 -> 384)
    run_conv1(dev, get_conv(w, "vae.post_quant_conv"), h, wd, s.in.p, nullptr, A);
    run_pad_f16(dev, 16, h, wd, 1, 1, 1, 1, A, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.conv_in"), h, wd, 1, 1, 1, 1, 1, xp, nullptr, B, 0);
    // mid_block
    res_block(dev, w, "vae.decoder.mid_block.resnets.0", B, A, T, S, xp, 384, 384, h, wd);
    attention_block(dev, w, "vae.decoder.mid_block.attentions.0", A, B, T, S, xp, 384, h, wd);
    res_block(dev, w, "vae.decoder.mid_block.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    // current: A (384 @ lt)

    // ---- up_blocks.0 : 3x (384->384) @lt, upsample 384 -> 192 @2lt ----
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.0", A, B, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.2", A, B, T, S, xp, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.0.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0);
    h *= 2;
    wd *= 2;

    // ---- up_blocks.1 : (192->384), 2x (384->384) @2lt, upsample 384 -> 192 @4lt ----
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.0", A, B, T, S, xp, 192, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.1", B, A, T, S, xp, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.2", A, B, T, S, xp, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.1.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0);
    h *= 2;
    wd *= 2;

    // ---- up_blocks.2 : 3x (192->192) @4lt, upsample 192 -> 96 @8lt ----
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.0", A, B, T, S, xp, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.1", B, A, T, S, xp, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.2", A, B, T, S, xp, 192, 192, h, wd);
    run_upsample2x(dev, 192, h, wd, B, xp);
    run_conv3(dev, get_conv(w, "vae.decoder.up_blocks.2.upsamplers.0.resample.1"), 2 * h,
              2 * wd, 1, 1, 1, 1, 1, xp, nullptr, A, 0);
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
              s.out.as<float>(), 1);
}

} // namespace

// ---------------------------------------------------------------------------
// tiled / untiled encode
// ---------------------------------------------------------------------------

void run_vae_encode_tiled(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* lq_rgb, int H, int W,
                          float* out_latent, int lh, int lw,
                          int vae_tile_size, int vae_tile_overlap) {
    if (H <= 0 || W <= 0) {
        fprintf(stderr, "vae encode: invalid image %dx%d\n", W, H);
        abort();
    }
    const int Hp = ((H + AE_FACTOR - 1) / AE_FACTOR) * AE_FACTOR;
    const int Wp = ((W + AE_FACTOR - 1) / AE_FACTOR) * AE_FACTOR;
    const int lh_p = Hp / AE_FACTOR;
    const int lw_p = Wp / AE_FACTOR;
    if (lh_p != lh || lw_p != lw) {
        fprintf(stderr, "vae encode: latent dims mismatch: image %dx%d -> %dx%d, caller said %dx%d\n",
                W, H, lh_p, lw_p, lw, lh);
        abort();
    }

    std::vector<float> padded;
    if (Hp != H || Wp != W) pad_reflect(lq_rgb, 3, H, W, Hp, Wp, padded);
    const float* src = padded.empty() ? lq_rgb : padded.data();

    int lt = 0, ov = 0;
    const bool tiled = vae_tile_size > 0;
    if (tiled) tile_params(vae_tile_size, vae_tile_overlap, lh_p, lw_p, lt, ov);

    std::vector<int> h_pos, w_pos;
    const bool single = !tiled || (lh_p <= lt && lw_p <= lt);
    if (single) {
        h_pos = {0};
        w_pos = {0};
    } else {
        h_pos = make_tile_grid(lh_p, lt, ov);
        w_pos = make_tile_grid(lw_p, lt, ov);
    }

    static VaeScratch s;
    const int tile_h = single ? lh_p : lt;
    const int tile_w = single ? lw_p : lt;
    const int64_t tile_pix = (int64_t)tile_h * AE_FACTOR * tile_w * AE_FACTOR;
    ensure_scratch(dev, s, tile_pix, tile_h * AE_FACTOR, tile_w * AE_FACTOR);

    const int lc = 16;
    const int th = tile_h, tw = tile_w;
    auto ensure_buf = [&](gpu::Buf& b, size_t need) -> gpu::Buf& {
        if (!b.ok() || b.bytes < need) {
            if (b.ok()) dev.free_buf(b);
            b = dev.alloc(need);
        }
        return b;
    };
    static gpu::Buf s_acc, s_wacc, s_gw, s_lat;
    gpu::Buf& acc = ensure_buf(s_acc, sizeof(float) * (size_t)lc * lh_p * lw_p);
    gpu::Buf& wacc = ensure_buf(s_wacc, sizeof(float) * (size_t)lh_p * lw_p);
    gpu::Buf& gw = ensure_buf(s_gw, sizeof(float) * (size_t)lc * th * tw);
    gpu::Buf& lat = ensure_buf(s_lat, sizeof(float) * (size_t)lc * lh_p * lw_p);
    static gpu::Buf s_src; // the whole padded image, uploaded once
    gpu::Buf& src_g = ensure_buf(s_src, sizeof(float) * (size_t)3 * Hp * Wp);
    if (!acc.ok() || !wacc.ok() || !gw.ok() || !lat.ok() || !src_g.ok()) {
        fprintf(stderr, "vae encode: blend buffers allocation failed\n");
        abort();
    }
    memset(acc.p, 0, sizeof(float) * (size_t)lc * lh_p * lw_p);
    memset(wacc.p, 0, sizeof(float) * (size_t)lh_p * lw_p);
    memcpy(src_g.p, src, sizeof(float) * (size_t)3 * Hp * Wp);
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
                     src_g.p, in);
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
                          float* out_rgb, int H, int W,
                          int vae_tile_size, int vae_tile_overlap) {
    const int out_h = lh * AE_FACTOR;
    const int out_w = lw * AE_FACTOR;
    if (H != out_h || W != out_w) {
        fprintf(stderr, "vae decode: canvas mismatch: latent %dx%d -> %dx%d, caller said %dx%d\n",
                lw, lh, out_w, out_h, W, H);
        abort();
    }

    int lt = 0, ov = 0;
    const bool tiled = vae_tile_size > 0;
    if (tiled) tile_params(vae_tile_size, vae_tile_overlap, lh, lw, lt, ov);

    std::vector<int> h_pos, w_pos;
    const bool single = !tiled || (lh <= lt && lw <= lt);
    if (single) {
        h_pos = {0};
        w_pos = {0};
    } else {
        h_pos = make_tile_grid(lh, lt, ov);
        w_pos = make_tile_grid(lw, lt, ov);
    }

    static VaeScratch s;
    const int tile_lh = single ? lh : lt;
    const int tile_lw = single ? lw : lt;
    const int64_t tile_pix = (int64_t)tile_lh * AE_FACTOR * tile_lw * AE_FACTOR;
    ensure_scratch(dev, s, tile_pix, tile_lh * AE_FACTOR, tile_lw * AE_FACTOR);

    const int ph = tile_lh * AE_FACTOR;
    const int pw = tile_lw * AE_FACTOR;
    auto ensure_buf = [&](gpu::Buf& b, size_t need) -> gpu::Buf& {
        if (!b.ok() || b.bytes < need) {
            if (b.ok()) dev.free_buf(b);
            b = dev.alloc(need);
        }
        return b;
    };
    static gpu::Buf s_acc, s_wacc, s_gw, s_pix;
    gpu::Buf& acc = ensure_buf(s_acc, sizeof(float) * 3 * (size_t)out_h * out_w);
    gpu::Buf& wacc = ensure_buf(s_wacc, sizeof(float) * (size_t)out_h * out_w);
    gpu::Buf& gw = ensure_buf(s_gw, sizeof(float) * 3 * (size_t)ph * pw);
    gpu::Buf& pix = ensure_buf(s_pix, sizeof(float) * 3 * (size_t)out_h * out_w);
    static gpu::Buf s_src; // the whole latent canvas, uploaded once
    gpu::Buf& src_g = ensure_buf(s_src, sizeof(float) * (size_t)16 * lh * lw);
    if (!acc.ok() || !wacc.ok() || !gw.ok() || !pix.ok() || !src_g.ok()) {
        fprintf(stderr, "vae decode: blend buffers allocation failed\n");
        abort();
    }
    memset(acc.p, 0, sizeof(float) * 3 * (size_t)out_h * out_w);
    memset(wacc.p, 0, sizeof(float) * (size_t)out_h * out_w);
    memcpy(src_g.p, sr_latent, sizeof(float) * (size_t)16 * lh * lw);
    run_gauss2d(dev, 3, ph, pw, gw.p);

    float* in = s.in.as<float>();
    const float* out = s.out.as<float>();

    constexpr int kTilesPerCommit = 8;
    int issued = 0;
    bool open = false;
    for (int hi : h_pos) {
        for (int wi : w_pos) {
            if (!open) {
                dev.begin();
                open = true;
            }
            run_crop(dev, 16, lh, lw, tile_lh, tile_lw, hi, wi, src_g.p, in);
            decode_tile(dev, weights, s, tile_lh, tile_lw);
            run_tile_acc(dev, 3, out_h, out_w, ph, pw, hi * AE_FACTOR, wi * AE_FACTOR, out, gw.p,
                         acc.p, wacc.p);
            if (++issued == kTilesPerCommit) {
                dev.commit();
                issued = 0;
                open = false;
            }
        }
    }
    if (open) dev.commit();

    dev.begin();
    run_tile_norm(dev, 3, out_h, out_w, acc.p, wacc.p, pix.p);
    dev.commit();
    memcpy(out_rgb, pix.p, sizeof(float) * 3 * (size_t)out_h * out_w);
}

} // namespace vosr
