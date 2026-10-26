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
//   up_blocks.0  resnets.0..2 (384->384) @lt      -> Upsample2x nearest + conv 384->192 @2lt
//   up_blocks.1  resnets.0 (192->384, shortcut) , resnets.1..2 (384->384) @2lt
//                                                  -> Upsample2x + conv 384->192 @4lt
//   up_blocks.2  resnets.0 (96->192, shortcut) , resnets.1..2 (192->192) @4lt
//                                                  -> Upsample2x + conv 192->96 @8lt
//   up_blocks.3  resnets.0..2 (96->96) @8lt
//   norm_out (RMSNorm2D 96) + SiLU -> conv_out(96->3, 3x3 pad 1) + clamp(-1,1)
//
// ===========================================================================
// SHADER ABI (must match shaders/vae.metal)
// ---------------------------------------------------------------------------
// Every dispatch binds `params` at [[buffer(0)]] when param_bytes > 0, then the
// listed buffers at [[buffer(1)]], [[buffer(2)]], ... in the order printed here.
//
// kernel_vae_conv2d                    params KArgsVaeConv2d
//   [1] W    f16  [KH*KW][OC][IC]      (index (kh*KW + kw) major, then OC, then IC)
//   [2] bias f32  [OC]                 (null when has_bias == 0)
//   [3] in   f32  [IC][IH][IW]         (NCHW, single image)
//   [4] res  f32  [OC][OH][OW]         (null when has_residual == 0)
//   [5] out  f32  [OC][OH][OW]         (null when clamp_m1_p1, otherwise clamp to [-1,1])
//   OH = (IH + pad_top + pad_bottom - KH) / stride + 1, OW likewise
//   grid (ceil(OW/8), ceil(OH/8), ceil(OC/32))   threads (8, 8, 4)
//
// kernel_vae_norm_pad                  params KArgsVaeNormPad     (RMSNorm2D, no bias)
//   RMS over the C channels of each pixel: y = x * rsqrt(mean_c(x^2) + 1e-12) * gamma
//   [1] in    f32 [C][H][W]
//   [2] gamma f32 [C]
//   [3] out   f32 [C][H+pt+pb][W+pl+pr]   (zero border; apply_silu -> y = silu(y))
//   grid (ceil(H*W/64), 1, 1)   threads (64, 1, 1)
//
// kernel_vae_upsample2x_nearest        params { int32 C, H, W, pad0; }
//   nearest 2x upsample
//   [1] in  f32 [C][H][W]   [2] out f32 [C][2H][2W]
//   grid (ceil(C*4*H*W/256), 1, 1)   threads (256, 1, 1)
//
// kernel_vae_attn                      params { int32 tokens, int32 dim, float scale, int32 pad0; }
//   single head self attention (AttentionBlock2D), scale = 1/sqrt(dim)
//   [1] qkv f32 [3*dim][H][W]   q = channels [0, dim), k = [dim, 2dim), v = [2dim, 3dim)
//   [2] out f32 [dim][H][W]
//   grid (ceil(tokens/32), 1, 1)   threads (128, 1, 1)
// ===========================================================================

#include "vosr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace vosr {
namespace {

constexpr int AE_FACTOR = 8;          // Qwen-Image VAE spatial compression
constexpr float GAUSS_VAR = 0.01f;    // tiled_vae._gaussian_weights variance

struct KVaeUpsample {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t pad0;
};

struct KVaeAttn {
    int32_t tokens;
    int32_t dim;
    float scale;
    int32_t pad0;
};

// ---------------------------------------------------------------------------
// weight access helpers
// ---------------------------------------------------------------------------

const void* wptr(const SafetensorsFile& w, const std::string& name, const char* want_dtype) {
    const TensorView& t = w.get(name);
    if (want_dtype && t.dtype != want_dtype) {
        fprintf(stderr, "vae: tensor '%s' has dtype %s, expected %s\n",
                name.c_str(), t.dtype.c_str(), want_dtype);
        abort();
    }
    return t.data;
}

// ---------------------------------------------------------------------------
// kernel launchers
// ---------------------------------------------------------------------------

struct ConvSpec {
    int IC = 0, OC = 0, IH = 0, IW = 0;
    int KH = 3, KW = 3;
    int stride = 1;
    int pad_t = 0, pad_l = 0, pad_b = 0, pad_r = 0;
    int has_bias = 1, has_residual = 0, clamp_m1_p1 = 0;
    const void* w = nullptr;
    const void* bias = nullptr;
};

void run_conv(gpu::Device& dev, const ConvSpec& s, const void* in, const void* residual, void* out) {
    KArgsVaeConv2d p{};
    p.IC = s.IC;
    p.OC = s.OC;
    p.IH = s.IH;
    p.IW = s.IW;
    p.OH = (s.IH + s.pad_t + s.pad_b - s.KH) / s.stride + 1;
    p.OW = (s.IW + s.pad_l + s.pad_r - s.KW) / s.stride + 1;
    p.KH = s.KH;
    p.KW = s.KW;
    p.stride = s.stride;
    p.pad_top = s.pad_t;
    p.pad_left = s.pad_l;
    p.pad_bottom = s.pad_b;
    p.pad_right = s.pad_r;
    p.has_bias = s.has_bias;
    p.has_residual = s.has_residual;
    p.clamp_m1_p1 = s.clamp_m1_p1;
    uint32_t gx = (uint32_t)((p.OW + 7) / 8);
    uint32_t gy = (uint32_t)((p.OH + 7) / 8);
    uint32_t gz = (uint32_t)((p.OC + 31) / 32);
    dev.dispatch("kernel_vae_conv2d", gx, gy, gz, 8, 8, 4, &p, sizeof(p),
                 {s.w, s.has_bias ? s.bias : nullptr, in,
                  s.has_residual ? residual : nullptr, out});
}

void run_norm(gpu::Device& dev, int C, int H, int W, const void* gamma, bool silu,
              const void* in, void* out) {
    KArgsVaeNormPad p{};
    p.C = C;
    p.H = H;
    p.W = W;
    p.pad_top = 0;
    p.pad_left = 0;
    p.pad_bottom = 0;
    p.pad_right = 0;
    p.apply_silu = silu ? 1 : 0;
    const uint32_t gx = (uint32_t)(((int64_t)H * W + 63) / 64);
    dev.dispatch("kernel_vae_norm_pad", gx, 1, 1, 64, 1, 1, &p, sizeof(p), {in, gamma, out});
}

void run_upsample2x(gpu::Device& dev, int C, int H, int W, const void* in, void* out) {
    KVaeUpsample p{C, H, W, 0};
    int64_t total = (int64_t)C * 4 * H * W;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    dev.dispatch("kernel_vae_upsample2x_nearest", gx, 1, 1, 256, 1, 1, &p, sizeof(p), {in, out});
}

void run_attn(gpu::Device& dev, int tokens, int dim, const void* qkv, void* out) {
    KVaeAttn p{tokens, dim, 1.0f / std::sqrt((float)dim), 0};
    uint32_t gx = (uint32_t)((tokens + 31) / 32);
    dev.dispatch("kernel_vae_attn", gx, 1, 1, 128, 1, 1, &p, sizeof(p), {qkv, out});
}

// ---------------------------------------------------------------------------
// reusable scratch (no allocation happens inside the tile loop)
//   a, b     ping-pong feature maps, 96 * max_pix floats each
//   tmp      norm / qkv scratch, 96 * max_pix floats
//   up       nearest-2x staging + rank-change shortcut, 192 * max_pix floats
//   in/out   tile input (16ch latent or 3ch rgb) and tile output
// ---------------------------------------------------------------------------

struct VaeScratch {
    gpu::Buf in, out, a, b, tmp, up;
    int64_t max_pix = -1;

    float* A() const { return a.as<float>(); }
    float* B() const { return b.as<float>(); }
    float* T() const { return tmp.as<float>(); }
    float* U() const { return up.as<float>(); }
};

void release(VaeScratch& s, gpu::Device& dev) {
    for (gpu::Buf* b : {&s.in, &s.out, &s.a, &s.b, &s.tmp, &s.up}) {
        if (b->ok()) dev.free_buf(*b);
    }
    s.max_pix = -1;
}

void ensure_scratch(gpu::Device& dev, VaeScratch& s, int64_t max_pix) {
    if (s.max_pix == max_pix && s.in.ok() && s.a.ok()) return;
    release(s, dev);
    const size_t f = sizeof(float);
    // in: 16 channel latent tile or 3 channel rgb tile (16 * pix covers both)
    s.in = dev.alloc((size_t)(16 * max_pix) * f);
    // out: 3 channel rgb tile or 16 channel latent tile at pix/64
    s.out = dev.alloc((size_t)(3 * max_pix) * f);
    s.a = dev.alloc((size_t)(96 * max_pix) * f);
    s.b = dev.alloc((size_t)(96 * max_pix) * f);
    s.tmp = dev.alloc((size_t)(96 * max_pix) * f);
    s.up = dev.alloc((size_t)(192 * max_pix) * f);
    if (!s.in.ok() || !s.out.ok() || !s.a.ok() || !s.b.ok() || !s.tmp.ok() || !s.up.ok()) {
        fprintf(stderr, "vae: scratch allocation failed for max_pix=%lld (%.1f MiB)\n",
                (long long)max_pix, (double)((16 + 3 + 96 * 3 + 192) * max_pix * 4) / (1024.0 * 1024.0));
        abort();
    }
    s.max_pix = max_pix;
}

// ---------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------

void res_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
               const float* cur, float* nxt, float* T, float* S,
               int IC, int OC, int H, int Wd) {
    const float* resid = cur;
    if (IC != OC) {
        ConvSpec sc;
        sc.IC = IC;
        sc.OC = OC;
        sc.IH = H;
        sc.IW = Wd;
        sc.KH = 1;
        sc.KW = 1;
        sc.w = wptr(w, p + ".conv_shortcut.weight", "F16");
        sc.bias = wptr(w, p + ".conv_shortcut.bias", "F32");
        run_conv(dev, sc, cur, nullptr, S);
        resid = S;
    }
    run_norm(dev, IC, H, Wd, wptr(w, p + ".norm1.gamma", "F32"), true, cur, T);

    ConvSpec c1;
    c1.IC = IC;
    c1.OC = OC;
    c1.IH = H;
    c1.IW = Wd;
    c1.pad_t = c1.pad_l = c1.pad_b = c1.pad_r = 1;
    c1.w = wptr(w, p + ".conv1.weight", "F16");
    c1.bias = wptr(w, p + ".conv1.bias", "F32");
    run_conv(dev, c1, T, nullptr, nxt);

    run_norm(dev, OC, H, Wd, wptr(w, p + ".norm2.gamma", "F32"), true, nxt, T);

    ConvSpec c2;
    c2.IC = OC;
    c2.OC = OC;
    c2.IH = H;
    c2.IW = Wd;
    c2.pad_t = c2.pad_l = c2.pad_b = c2.pad_r = 1;
    c2.w = wptr(w, p + ".conv2.weight", "F16");
    c2.bias = wptr(w, p + ".conv2.bias", "F32");
    c2.has_residual = 1;
    run_conv(dev, c2, T, resid, nxt);
}

void attention_block(gpu::Device& dev, const SafetensorsFile& w, const std::string& p,
                     const float* cur, float* nxt, float* T, float* S,
                     int C, int H, int Wd) {
    // identity = cur; x = RMSNorm(x); qkv = to_qkv(x); attn; proj + identity
    run_norm(dev, C, H, Wd, wptr(w, p + ".norm.gamma", "F32"), false, cur, T);

    ConvSpec qkv;
    qkv.IC = C;
    qkv.OC = 3 * C;
    qkv.IH = H;
    qkv.IW = Wd;
    qkv.KH = 1;
    qkv.KW = 1;
    qkv.w = wptr(w, p + ".to_qkv.weight", "F16");
    qkv.bias = wptr(w, p + ".to_qkv.bias", "F32");
    run_conv(dev, qkv, T, nullptr, S);

    run_attn(dev, H * Wd, C, S, T);

    ConvSpec proj;
    proj.IC = C;
    proj.OC = C;
    proj.IH = H;
    proj.IW = Wd;
    proj.KH = 1;
    proj.KW = 1;
    proj.w = wptr(w, p + ".proj.weight", "F16");
    proj.bias = wptr(w, p + ".proj.bias", "F32");
    proj.has_residual = 1;
    run_conv(dev, proj, T, cur, nxt);
}

// ---------------------------------------------------------------------------
// one encoder tile: s.in -> s.out  ([3][IH][IW] f32 -> [16][IH/8][IW/8] f32)
// ---------------------------------------------------------------------------

void encode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int IH, int IW) {
    float* A = s.A();
    float* B = s.B();
    float* T = s.T();
    float* U = s.U();

    ConvSpec ci;
    ci.IC = 3;
    ci.OC = 96;
    ci.IH = IH;
    ci.IW = IW;
    ci.pad_t = ci.pad_l = ci.pad_b = ci.pad_r = 1;
    ci.w = wptr(w, "vae.encoder.conv_in.weight", "F16");
    ci.bias = wptr(w, "vae.encoder.conv_in.bias", "F32");
    run_conv(dev, ci, s.in.p, nullptr, A);

    int h = IH, wd = IW;
    // down_blocks.0, .1 : 96 -> 96
    res_block(dev, w, "vae.encoder.down_blocks.0", A, B, T, U, 96, 96, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.1", B, A, T, U, 96, 96, h, wd);
    // down_blocks.2 : Downsample 96 -> 96, ZeroPad2d((0,1,0,1)) + 3x3 stride 2
    {
        ConvSpec d;
        d.IC = 96;
        d.OC = 96;
        d.IH = h;
        d.IW = wd;
        d.stride = 2;
        d.pad_b = 1;
        d.pad_r = 1;
        d.w = wptr(w, "vae.encoder.down_blocks.2.resample.1.weight", "F16");
        d.bias = wptr(w, "vae.encoder.down_blocks.2.resample.1.bias", "F32");
        run_conv(dev, d, A, nullptr, B);
        h /= 2;
        wd /= 2;
    }
    // down_blocks.3 : 96 -> 192 ; down_blocks.4 : 192 -> 192
    res_block(dev, w, "vae.encoder.down_blocks.3", B, A, T, U, 96, 192, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.4", A, B, T, U, 192, 192, h, wd);
    // down_blocks.5 : Downsample 192 -> 192
    {
        ConvSpec d;
        d.IC = 192;
        d.OC = 192;
        d.IH = h;
        d.IW = wd;
        d.stride = 2;
        d.pad_b = 1;
        d.pad_r = 1;
        d.w = wptr(w, "vae.encoder.down_blocks.5.resample.1.weight", "F16");
        d.bias = wptr(w, "vae.encoder.down_blocks.5.resample.1.bias", "F32");
        run_conv(dev, d, B, nullptr, A);
        h /= 2;
        wd /= 2;
    }
    // down_blocks.6 : 192 -> 384 ; down_blocks.7 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.6", A, B, T, U, 192, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.7", B, A, T, U, 384, 384, h, wd);
    // down_blocks.8 : Downsample 384 -> 384
    {
        ConvSpec d;
        d.IC = 384;
        d.OC = 384;
        d.IH = h;
        d.IW = wd;
        d.stride = 2;
        d.pad_b = 1;
        d.pad_r = 1;
        d.w = wptr(w, "vae.encoder.down_blocks.8.resample.1.weight", "F16");
        d.bias = wptr(w, "vae.encoder.down_blocks.8.resample.1.bias", "F32");
        run_conv(dev, d, A, nullptr, B);
        h /= 2;
        wd /= 2;
    }
    // down_blocks.9, .10 : 384 -> 384
    res_block(dev, w, "vae.encoder.down_blocks.9", B, A, T, U, 384, 384, h, wd);
    res_block(dev, w, "vae.encoder.down_blocks.10", A, B, T, U, 384, 384, h, wd);
    // mid_block : resnets.0 -> attentions.0 -> resnets.1
    res_block(dev, w, "vae.encoder.mid_block.resnets.0", B, A, T, U, 384, 384, h, wd);
    attention_block(dev, w, "vae.encoder.mid_block.attentions.0", A, B, T, U, 384, h, wd);
    res_block(dev, w, "vae.encoder.mid_block.resnets.1", B, A, T, U, 384, 384, h, wd);
    // norm_out + SiLU -> conv_out(384 -> 16)
    run_norm(dev, 384, h, wd, wptr(w, "vae.encoder.norm_out.gamma", "F32"), true, A, T);
    ConvSpec co;
    co.IC = 384;
    co.OC = 16;
    co.IH = h;
    co.IW = wd;
    co.pad_t = co.pad_l = co.pad_b = co.pad_r = 1;
    co.w = wptr(w, "vae.encoder.conv_out.weight", "F16");
    co.bias = wptr(w, "vae.encoder.conv_out.bias", "F32");
    run_conv(dev, co, T, nullptr, s.out.p);
}

// ---------------------------------------------------------------------------
// one decoder tile: s.in -> s.out  ([16][lt][lt] f32 -> [3][8lt][8lt] f32)
// ---------------------------------------------------------------------------

void decode_tile(gpu::Device& dev, const SafetensorsFile& w, VaeScratch& s, int lt) {
    float* A = s.A();
    float* B = s.B();
    float* T = s.T();
    float* U = s.U();

    int h = lt, wd = lt;

    // post_quant_conv (1x1, 16 -> 16) then conv_in (3x3, 16 -> 384)
    {
        ConvSpec pq;
        pq.IC = 16;
        pq.OC = 16;
        pq.IH = h;
        pq.IW = wd;
        pq.KH = 1;
        pq.KW = 1;
        pq.w = wptr(w, "vae.post_quant_conv.weight", "F16");
        pq.bias = wptr(w, "vae.post_quant_conv.bias", "F32");
        run_conv(dev, pq, s.in.p, nullptr, A);
    }
    {
        ConvSpec ci;
        ci.IC = 16;
        ci.OC = 384;
        ci.IH = h;
        ci.IW = wd;
        ci.pad_t = ci.pad_l = ci.pad_b = ci.pad_r = 1;
        ci.w = wptr(w, "vae.decoder.conv_in.weight", "F16");
        ci.bias = wptr(w, "vae.decoder.conv_in.bias", "F32");
        run_conv(dev, ci, A, nullptr, B);
    }
    // mid_block : resnets.0 -> attentions.0 -> resnets.1
    res_block(dev, w, "vae.decoder.mid_block.resnets.0", B, A, T, U, 384, 384, h, wd);
    attention_block(dev, w, "vae.decoder.mid_block.attentions.0", A, B, T, U, 384, h, wd);
    res_block(dev, w, "vae.decoder.mid_block.resnets.1", B, A, T, U, 384, 384, h, wd);
    // current tensor: A (384 @ lt)

    // ---- up_blocks.0 : 3x (384 -> 384) @lt, then upsample 384 -> 192 @2lt ----
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.0", A, B, T, U, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.1", B, A, T, U, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.0.resnets.2", A, B, T, U, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, U);
    {
        ConvSpec up;
        up.IC = 384;
        up.OC = 192;
        up.IH = 2 * h;
        up.IW = 2 * wd;
        up.pad_t = up.pad_l = up.pad_b = up.pad_r = 1;
        up.w = wptr(w, "vae.decoder.up_blocks.0.upsamplers.0.resample.1.weight", "F16");
        up.bias = wptr(w, "vae.decoder.up_blocks.0.upsamplers.0.resample.1.bias", "F32");
        run_conv(dev, up, U, nullptr, A);
    }
    h *= 2;
    wd *= 2;

    // ---- up_blocks.1 : (192 -> 384, shortcut), 2x (384 -> 384) @2lt, upsample 384 -> 192 @4lt ----
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.0", A, B, T, U, 192, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.1", B, A, T, U, 384, 384, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.1.resnets.2", A, B, T, U, 384, 384, h, wd);
    run_upsample2x(dev, 384, h, wd, B, U);
    {
        ConvSpec up;
        up.IC = 384;
        up.OC = 192;
        up.IH = 2 * h;
        up.IW = 2 * wd;
        up.pad_t = up.pad_l = up.pad_b = up.pad_r = 1;
        up.w = wptr(w, "vae.decoder.up_blocks.1.upsamplers.0.resample.1.weight", "F16");
        up.bias = wptr(w, "vae.decoder.up_blocks.1.upsamplers.0.resample.1.bias", "F32");
        run_conv(dev, up, U, nullptr, A);
    }
    h *= 2;
    wd *= 2;

    // ---- up_blocks.2 : 3x (192 -> 192) @4lt, upsample 192 -> 96 @8lt ----
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.0", A, B, T, U, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.1", B, A, T, U, 192, 192, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.2.resnets.2", A, B, T, U, 192, 192, h, wd);
    run_upsample2x(dev, 192, h, wd, B, U);
    {
        ConvSpec up;
        up.IC = 192;
        up.OC = 96;
        up.IH = 2 * h;
        up.IW = 2 * wd;
        up.pad_t = up.pad_l = up.pad_b = up.pad_r = 1;
        up.w = wptr(w, "vae.decoder.up_blocks.2.upsamplers.0.resample.1.weight", "F16");
        up.bias = wptr(w, "vae.decoder.up_blocks.2.upsamplers.0.resample.1.bias", "F32");
        run_conv(dev, up, U, nullptr, A);
    }
    h *= 2;
    wd *= 2;

    // ---- up_blocks.3 : 3x (96 -> 96) @8lt, no upsampler ----
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.0", A, B, T, U, 96, 96, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.1", B, A, T, U, 96, 96, h, wd);
    res_block(dev, w, "vae.decoder.up_blocks.3.resnets.2", A, B, T, U, 96, 96, h, wd);

    // norm_out + SiLU -> conv_out(96 -> 3) + clamp(-1, 1)
    run_norm(dev, 96, h, wd, wptr(w, "vae.decoder.norm_out.gamma", "F32"), true, B, T);
    ConvSpec co;
    co.IC = 96;
    co.OC = 3;
    co.IH = h;
    co.IW = wd;
    co.pad_t = co.pad_l = co.pad_b = co.pad_r = 1;
    co.clamp_m1_p1 = 1;
    co.w = wptr(w, "vae.decoder.conv_out.weight", "F16");
    co.bias = wptr(w, "vae.decoder.conv_out.bias", "F32");
    run_conv(dev, co, T, nullptr, s.out.p);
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
    ov = std::max(tile_overlap_px / AE_FACTOR, lt / 8);
    lt = std::min(lt, std::min(lh, lw));
    ov = std::min(ov, lt - 1);
}

// _gaussian_weights(tile_h, tile_w, channels) -> wy (per row) * wx (per col)
void gaussian_weights(int tile_h, int tile_w, std::vector<float>& out) {
    out.resize((size_t)tile_h * tile_w);
    const float mid_h = (tile_h - 1) * 0.5f;
    const float mid_w = (tile_w - 1) * 0.5f;
    std::vector<float> wy((size_t)tile_h), wx((size_t)tile_w);
    for (int y = 0; y < tile_h; ++y) {
        float d = ((float)y - mid_h) / (float)tile_h;
        wy[(size_t)y] = std::exp(-(d * d) / (2.0f * GAUSS_VAR));
    }
    for (int x = 0; x < tile_w; ++x) {
        float d = ((float)x - mid_w) / (float)tile_w;
        wx[(size_t)x] = std::exp(-(d * d) / (2.0f * GAUSS_VAR));
    }
    for (int y = 0; y < tile_h; ++y) {
        for (int x = 0; x < tile_w; ++x) out[(size_t)y * tile_w + x] = wy[(size_t)y] * wx[(size_t)x];
    }
}

// _pad_to_multiple(x, 8) with mode="reflect" (reflect101), right/bottom only
void pad_reflect(const float* src, int C, int H, int W, int Hp, int Wp, std::vector<float>& dst) {
    dst.assign((size_t)C * Hp * Wp, 0.0f);
    // reflect (PyTorch mode="reflect", i.e. reflect101); mirrored indices are clamped so
    // that images narrower than the padding amount stay in bounds.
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

    VaeScratch s;
    const int tile_h = single ? lh_p : lt;
    const int tile_w = single ? lw_p : lt;
    const int64_t tile_pix = (int64_t)tile_h * AE_FACTOR * tile_w * AE_FACTOR;
    ensure_scratch(dev, s, tile_pix);

    const int lc = 16;
    std::vector<float> acc((size_t)lc * lh_p * lw_p, 0.0f);
    std::vector<float> wacc((size_t)lh_p * lw_p, 0.0f);
    std::vector<float> gauss;
    // tile_h/tile_w in latent units for the gaussian mask
    gaussian_weights(tile_h, tile_w, gauss);

    float* in = s.in.as<float>();
    const float* out = s.out.as<float>();

    for (int hi : h_pos) {
        for (int wi : w_pos) {
            const int th = tile_h, tw = tile_w;
            // upload the pixel tile [3][th*8][tw*8] from the padded image
            for (int c = 0; c < 3; ++c) {
                const float* srow = src + (size_t)c * Hp * Wp + (size_t)(hi * AE_FACTOR) * Wp +
                                    (size_t)(wi * AE_FACTOR);
                float* drow = in + (size_t)c * th * AE_FACTOR * tw * AE_FACTOR;
                for (int y = 0; y < th * AE_FACTOR; ++y) {
                    memcpy(drow + (size_t)y * tw * AE_FACTOR, srow + (size_t)y * Wp,
                           sizeof(float) * (size_t)tw * AE_FACTOR);
                }
            }
            dev.begin();
            encode_tile(dev, weights, s, th * AE_FACTOR, tw * AE_FACTOR);
            dev.commit();

            // gaussian blend of the [16][th][tw] latent tile
            const int oh = th, ow = tw;
            for (int c = 0; c < lc; ++c) {
                const float* z = out + (size_t)c * oh * ow;
                float* dst = acc.data() + ((size_t)c * lh_p + hi) * lw_p + wi;
                for (int y = 0; y < oh; ++y) {
                    const float* zrow = z + (size_t)y * ow;
                    const float* grow = gauss.data() + (size_t)y * ow;
                    float* drow = dst + (size_t)y * lw_p;
                    for (int x = 0; x < ow; ++x) drow[x] += zrow[x] * grow[x];
                }
            }
            {
                float* dst = wacc.data() + (size_t)hi * lw_p + wi;
                for (int y = 0; y < oh; ++y) {
                    const float* grow = gauss.data() + (size_t)y * ow;
                    float* drow = dst + (size_t)y * lw_p;
                    for (int x = 0; x < ow; ++x) drow[x] += grow[x];
                }
            }
        }
    }

    // blended = acc / wacc, cropped to (lh, lw) which equals (lh_p, lw_p) here
    for (int c = 0; c < lc; ++c) {
        const float* a = acc.data() + (size_t)c * lh_p * lw_p;
        float* dst = out_latent + (size_t)c * lh * lw;
        for (int y = 0; y < lh; ++y) {
            for (int x = 0; x < lw; ++x) {
                const size_t idx = (size_t)y * lw_p + x;
                dst[(size_t)y * lw + x] = a[idx] / wacc[idx];
            }
        }
    }
    release(s, dev);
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

    VaeScratch s;
    const int tile_lh = single ? lh : lt;
    const int tile_lw = single ? lw : lt;
    const int64_t tile_pix = (int64_t)tile_lh * AE_FACTOR * tile_lw * AE_FACTOR;
    ensure_scratch(dev, s, tile_pix);

    const int ph = tile_lh * AE_FACTOR;
    const int pw = tile_lw * AE_FACTOR;
    std::vector<float> acc((size_t)3 * out_h * out_w, 0.0f);
    std::vector<float> wacc((size_t)out_h * out_w, 0.0f);
    std::vector<float> gauss;
    gaussian_weights(ph, pw, gauss);

    float* in = s.in.as<float>();
    const float* out = s.out.as<float>();

    for (int hi : h_pos) {
        for (int wi : w_pos) {
            for (int c = 0; c < 16; ++c) {
                const float* srow = sr_latent + ((size_t)c * lh + hi) * lw + wi;
                float* drow = in + (size_t)c * tile_lh * tile_lw;
                for (int y = 0; y < tile_lh; ++y) {
                    memcpy(drow + (size_t)y * tile_lw, srow + (size_t)y * lw,
                           sizeof(float) * (size_t)tile_lw);
                }
            }
            dev.begin();
            decode_tile(dev, weights, s, tile_lh);
            dev.commit();

            const int px = hi * AE_FACTOR, py = wi * AE_FACTOR;
            for (int c = 0; c < 3; ++c) {
                const float* t = out + (size_t)c * ph * pw;
                float* dst = acc.data() + ((size_t)c * out_h + px) * out_w + py;
                for (int y = 0; y < ph; ++y) {
                    const float* trow = t + (size_t)y * pw;
                    const float* grow = gauss.data() + (size_t)y * pw;
                    float* drow = dst + (size_t)y * out_w;
                    for (int x = 0; x < pw; ++x) drow[x] += trow[x] * grow[x];
                }
            }
            {
                float* dst = wacc.data() + (size_t)px * out_w + py;
                for (int y = 0; y < ph; ++y) {
                    const float* grow = gauss.data() + (size_t)y * pw;
                    float* drow = dst + (size_t)y * out_w;
                    for (int x = 0; x < pw; ++x) drow[x] += grow[x];
                }
            }
        }
    }

    for (int c = 0; c < 3; ++c) {
        const float* a = acc.data() + (size_t)c * out_h * out_w;
        float* dst = out_rgb + (size_t)c * out_h * out_w;
        for (size_t i = 0; i < (size_t)out_h * out_w; ++i) {
            float v = a[i] / wacc[i];
            // (acc / wacc).clamp(-1, 1)
            dst[i] = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
        }
    }
    release(s, dev);
}

} // namespace vosr
