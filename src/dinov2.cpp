// ===========================================================================
// DINOv2-L/14 (18 blocks) batched tile encoder + mlp_ca -> z_ca
//
// Reference: /Users/ffrappo/works/reference/VOSR/inference_vosr_onestep.py
//   get_venc_features():  raw = (0.5 * lq + 0.5) * 255 ; x = raw / 255 = (lq + 1) / 2
//                         x = F.interpolate(x, 448, mode='bicubic').clip(0, 1)
//                         x = Normalize(imagenet_mean, imagenet_std)(x)
//   z[-1] = venc.norm(blocks_17_output)[:, 1:]   (final LayerNorm, cls stripped)
// Reference: models/lightningdit.py LightningDiT.forward
//   z = layer_norm(z) ; z = mlp_ca(z)            (1024 -> 4608 -> 1536, tanh GELU)
//
// Per tile crop (latent space coords, lt_size = DiT latent tile side):
//   ph_s = hi * 8, pw_s = wi * 8
//   ph_e = min((hi + lt_size) * 8, H), pw_e = min((wi + lt_size) * 8, W)
// The crop is resized to 448x448, i.e. the whole crop (not a 1:1 window).
//
// ===========================================================================
// SHADER ABI (must match shaders/dinov2.metal)
// ---------------------------------------------------------------------------
// Params at [[buffer(0)]] when present, then buffers at [[buffer(1)]]...
//
// kernel_dino_crop_bicubic_norm
//   params { int32 src_w, src_h, x0, y0, cw, ch, out_w, out_h;
//            int32 dst; float mean[3]; float inv_std[3]; }
//   v01    = (in + 1) * 0.5                       // in is [3][src_h][src_w] f32 in [-1,1]
//   crop   = v01[:, y0:y0+ch, x0:x0+cw]           // cw/ch are the clamped pixel bounds
//   resize = bicubic (align_corners = false) to (out_w, out_h) = (448, 448), then clamp(0,1)
//   out    = (resize - mean[c]) * inv_std[c]      // written to dst tile [] of [B,3,out_h,out_w]
//   [1] in  f32 [3][src_h][src_w]   [2] out f32 [B][3][out_h][out_w]
//   grid (ceil(3*out_w*out_h/256), 1, 1) threads (256, 1, 1)  -> one dispatch per tile
//
// kernel_dino_patch_embed
//   params { int32 tokens, int32 dim, int32 patch, int32 in_ch, int32 size, int32 batch;
//            int32 pad0, int32 pad1; }
//   token 0 = cls_token + pos_embed[0]; token 1+t = patch t (row-major p=size/patch grid)
//   out[b*tokens + t][oc] = (bias[oc]) + sum_j W[oc][j] * patchvec[j]
//     patchvec[j] = in[b][c][py*patch+ky][px*patch+kx], j = ((c*patch)+ky)*patch+kx
//     plus pos_embed[b*tokens + t][oc]
//   [1] in    f32 [B][3][size][size]
//   [2] W     f16 [dim][in_ch*patch*patch]        (row per output channel, PyTorch flatten)
//   [3] bias  f32 [dim]
//   [4] cls   f32 [dim]                           (dino.cls_token)
//   [5] pos   f32 [tokens][dim]                   (pos_embed already interpolated to 33x33 -> 1025)
//   [6] out   f32 [B*tokens][dim]
//   grid (ceil(dim/128), batch*tokens, 1) threads (128, 1, 1)
//
// kernel_layer_norm
//   params { int32 rows, int32 n, float eps, int32 pad0; }
//   y[r][i] = (x[r][i] - mean_r) * rsqrt(var_r + eps) * gamma[i] + beta[i]   (biased var)
//   [1] x f32 [rows][n]  [2] gamma f32 [n]  [3] beta f32 [n]  [4] out f32 [rows][n]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_layer_norm_quantize_i8_convrot  (same math, then int8 convrot quantize)
//   [1] x  [2] gamma  [3] beta
//   [4] out_q int8 [rows][n]   [5] out_scale f32 [rows]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_gemm_i8_convrot                params KArgsGemmI8ConvRot
//   out[r][c] = (gate ? gate[c*gate_stride] : 1) * (sum_k A[r][k]*W[c][k]*ascl[r]*wscl[c] + bias[c])
//               + (residual ? residual[r][c] : 0)
//   [1] A int8 [rows][k] [2] ascl f32 [rows] [3] W int8 [n][k] [4] wscl f32 [n]
//   [5] bias f32 [n] (null if has_bias==0) [6] gate f32 (null if has_gate==0)
//   [7] residual f32 [rows][n] (null if has_residual==0) [8] out f32 [rows][n]
//   grid (ceil(n/128), ceil(rows/64), 1) threads (128, 1, 1)
//
// kernel_gemm_f16                       params KArgsGemmF16
//   same semantics with f32 activations and f16 weights
//   [1] A f32 [rows][k] [2] W f16 [n][k] [3] bias [4] gate [5] residual [6] out f32
//   grid (ceil(n/128), ceil(rows/64), 1) threads (128, 1, 1)
//
// kernel_gelu
//   params { int32 rows, int32 n, int32 stride, int32 tanh_approx; }
//   x[i] = 0.5*x*(1 + erf(x/sqrt(2)))                 (tanh_approx == 0)
//   x[i] = 0.5*x*(1 + tanh(0.7978845608*(x + 0.044715*x^3)))   (tanh_approx == 1)
//   [1] in f32 [rows][stride]  [2] out f32 [rows][stride]   (may alias)
//   grid (ceil(rows*n/256), 1, 1) threads (256, 1, 1)
//
// kernel_quantize_i8_convrot            params KArgsConvRotQuant {k, rows, row_stride, eps}
//   [1] x f32 [rows][row_stride]  [2] out_q int8 [rows][k]  [3] out_scale f32 [rows]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_strip_cls_token
//   params { int32 batch, int32 tokens, int32 dim, int32 pad0; }
//   out[b*(tokens-1) + t][i] = in[b*tokens + 1 + t][i]
//   [1] in f32 [batch*tokens][dim]  [2] out f32 [batch*(tokens-1)][dim]
//   grid (ceil(batch*(tokens-1)*dim/256), 1, 1) threads (256, 1, 1)
//
// kernel_vosr_qkv_prep_f16              params KArgsQkvPrep
//   qkv rows are [b*tokens + t][ (q|k|v)*dim + h*64 + d ]
//   out Q/K/V are [b*num_heads + h][tokens][64] f16
//   use_qk_norm: RMSNorm over head_dim (eps = params.eps, weight q_norm/k_norm)
//   use_rope:    q,t = q*cos[t] + rotate_half(q)*sin[t]   (cos/sin are [tokens][64])
//   [1] qkv f32 [batch*tokens][3*dim]
//   [2] q_norm f32 [64] (null if !use_qk_norm) [3] k_norm f32 [64]
//   [4] cos f32 [tokens][64] (null if !use_rope) [5] sin f32 [tokens][64]
//   [6] Q f16 [batch*num_heads][tokens][64]
//   [7] K f16 [batch*num_heads][tokens][64]
//   [8] V f16 [batch*num_heads][tokens][64]
//   grid (ceil(tokens/64), num_heads, batch) threads (64, 1, 1)
//
// kernel_flash_attn_nax_d64             params KArgsFlashAttn
//   [1] Q f16 [batch*num_heads][Sq][64] [2] K f16 [3] V f16
//   [4] out f32 [batch*Sq][num_heads*64]     (token major, heads concatenated)
//   grid (ceil(Sq/64), num_heads*batch, 1) threads (128, 1, 1)
// ===========================================================================

#include "vosr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vosr {
namespace {

constexpr int DINO_SIZE = 448;
constexpr int DINO_PATCH = 14;
constexpr int DINO_DIM = 1024;
constexpr int DINO_HEADS = 16;
constexpr int DINO_HEAD_DIM = 64;
constexpr int DINO_BLOCKS = 18;
constexpr int DINO_TOKENS = (DINO_SIZE / DINO_PATCH) * (DINO_SIZE / DINO_PATCH) + 1; // 1025
constexpr int DINO_FFN = 4096;
constexpr int DIT_DIM = 1536;
constexpr int DIT_MLP_CA_HIDDEN = 4608;
constexpr int Z_CA_DIM = 1024; // enc_dim

constexpr float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
constexpr float IMAGENET_STD[3] = {0.229f, 0.224f, 0.225f};

struct KDinoCrop {
    int32_t src_w;
    int32_t src_h;
    int32_t x0;
    int32_t y0;
    int32_t cw;
    int32_t ch;
    int32_t out_w;
    int32_t out_h;
    int32_t dst;
    float mean[3];
    float inv_std[3];
};

struct KDinoPatchEmbed {
    int32_t tokens;
    int32_t dim;
    int32_t patch;
    int32_t in_ch;
    int32_t size;
    int32_t batch;
    int32_t pad0;
    int32_t pad1;
};

struct KLayerNorm {
    int32_t rows;
    int32_t n;
    float eps;
    int32_t pad0;
};

struct KGelu {
    int32_t rows;
    int32_t n;
    int32_t stride;
    int32_t tanh_approx;
};

struct KStripCls {
    int32_t batch;
    int32_t tokens;
    int32_t dim;
    int32_t pad0;
};

// ---------------------------------------------------------------------------
// tensor helpers
// ---------------------------------------------------------------------------

bool is_i8(const SafetensorsFile& w, const std::string& name) {
    const std::string& dt = w.get(name).dtype;
    if (dt == "I8") return true;
    if (dt == "F16") return false;
    fprintf(stderr, "dinov2: tensor '%s' has unsupported dtype %s (want I8 or F16)\n",
            name.c_str(), dt.c_str());
    abort();
}

const void* wmat(const SafetensorsFile& w, const std::string& name) {
    (void)is_i8(w, name);
    return w.get(name).data;
}

// per output channel weight scale produced by the packer
const void* wscale(const SafetensorsFile& w, const std::string& weight_name) {
    std::string stem = weight_name;
    const std::string suffix = ".weight";
    if (stem.size() > suffix.size() &&
        stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0) {
        stem = stem.substr(0, stem.size() - suffix.size());
    }
    const char* candidates[] = {".weight.scale", ".scale", "_scale"};
    for (const char* c : candidates) {
        if (w.has(weight_name + c)) return w.get(weight_name + c).data;
        if (w.has(stem + c)) return w.get(stem + c).data;
    }
    fprintf(stderr, "dinov2: missing weight scale for '%s' (tried %s.weight.scale, %s.scale, %s_scale)\n",
            weight_name.c_str(), weight_name.c_str(), stem.c_str(), stem.c_str());
    abort();
}

// ---------------------------------------------------------------------------
// kernel launchers
// ---------------------------------------------------------------------------

void gemm_i8(gpu::Device& dev, int k, int n, int rows,
             const void* A, const void* ascl, const void* W, const void* wscl,
             const void* bias, const void* gate, const void* residual, void* out,
             int tokens_per_batch) {
    KArgsGemmI8ConvRot p{};
    p.k = k;
    p.n = n;
    p.rows = rows;
    p.has_bias = bias ? 1 : 0;
    p.has_gate = gate ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.gate_stride = 0;
    p.tokens_per_batch = tokens_per_batch;
    uint32_t gx = (uint32_t)((n + 127) / 128);
    uint32_t gy = (uint32_t)((rows + 63) / 64);
    dev.dispatch("kernel_gemm_i8_convrot", gx, gy, 1, 128, 1, 1, &p, sizeof(p),
                 {A, ascl, W, wscl, bias, gate, residual, out});
}

void gemm_f16(gpu::Device& dev, int k, int n, int rows,
              const void* A, const void* W, const void* bias, const void* gate,
              const void* residual, void* out, int tokens_per_batch) {
    KArgsGemmF16 p{};
    p.k = k;
    p.n = n;
    p.rows = rows;
    p.has_bias = bias ? 1 : 0;
    p.has_gate = gate ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.gate_stride = 0;
    p.tokens_per_batch = tokens_per_batch;
    uint32_t gx = (uint32_t)((n + 127) / 128);
    uint32_t gy = (uint32_t)((rows + 63) / 64);
    dev.dispatch("kernel_gemm_f16", gx, gy, 1, 128, 1, 1, &p, sizeof(p),
                 {A, W, bias, gate, residual, out});
}

void layer_norm(gpu::Device& dev, int rows, int n, float eps,
                const void* x, const void* gamma, const void* beta, void* out) {
    KLayerNorm p{rows, n, eps, 0};
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_layer_norm", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x, gamma, beta, out});
}

void layer_norm_quant(gpu::Device& dev, int rows, int n, float eps,
                      const void* x, const void* gamma, const void* beta,
                      void* out_q, void* out_scl) {
    KLayerNorm p{rows, n, eps, 0};
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_layer_norm_quantize_i8_convrot", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x, gamma, beta, out_q, out_scl});
}

void gelu(gpu::Device& dev, int rows, int n, int stride, bool tanh_approx,
          const void* in, void* out) {
    KGelu p{rows, n, stride, tanh_approx ? 1 : 0};
    int64_t total = (int64_t)rows * n;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    dev.dispatch("kernel_gelu", gx, 1, 1, 256, 1, 1, &p, sizeof(p), {in, out});
}

void quantize_i8(gpu::Device& dev, int rows, int k, const void* x, void* out_q, void* out_scl) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = (uint32_t)k;
    p.eps = 0.0f;
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_quantize_i8_convrot", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x, out_q, out_scl});
}

void strip_cls(gpu::Device& dev, int batch, int tokens, int dim, const void* in, void* out) {
    KStripCls p{batch, tokens, dim, 0};
    int64_t total = (int64_t)batch * (tokens - 1) * dim;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    dev.dispatch("kernel_strip_cls_token", gx, 1, 1, 256, 1, 1, &p, sizeof(p), {in, out});
}

void qkv_prep(gpu::Device& dev, int tokens, int num_heads, int batch,
              const void* qkv, const void* q_norm, const void* k_norm,
              const void* cos_t, const void* sin_t,
              void* Q, void* K, void* V, bool use_qk_norm, bool use_rope) {
    KArgsQkvPrep p{};
    p.tokens = tokens;
    p.num_heads = num_heads;
    p.head_dim = 64;
    p.batch = batch;
    p.use_qk_norm = use_qk_norm ? 1 : 0;
    p.use_rope = use_rope ? 1 : 0;
    p.eps = 1e-6f;
    p.pad0 = 0.0f;
    uint32_t gx = (uint32_t)((tokens + 63) / 64);
    dev.dispatch("kernel_vosr_qkv_prep_f16", gx, (uint32_t)num_heads, (uint32_t)batch,
                 64, 1, 1, &p, sizeof(p),
                 {qkv, q_norm, k_norm, cos_t, sin_t, Q, K, V});
}

void flash_attn(gpu::Device& dev, int Sq, int Sk, int num_heads, int batch,
                const void* Q, const void* K, const void* V, void* out) {
    KArgsFlashAttn p{};
    p.Sq = Sq;
    p.Sk = Sk;
    p.num_heads = num_heads;
    p.batch = batch;
    p.scale = 1.0f / std::sqrt(64.0f);
    p.pad0 = p.pad1 = p.pad2 = 0;
    uint32_t gx = (uint32_t)((Sq + 63) / 64);
    dev.dispatch("kernel_flash_attn_nax_d64", gx, (uint32_t)(num_heads * batch), 1,
                 128, 1, 1, &p, sizeof(p), {Q, K, V, out});
}

void crop_bicubic_norm(gpu::Device& dev, const KDinoCrop& p, const void* in, void* out) {
    const int64_t total = (int64_t)3 * p.out_w * p.out_h;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    dev.dispatch("kernel_dino_crop_bicubic_norm", gx, 1, 1, 256, 1, 1, &p, sizeof(p), {in, out});
}

void patch_embed(gpu::Device& dev, int tokens, int dim, int patch, int in_ch, int size,
                 int batch, const void* in, const void* W, const void* bias,
                 const void* cls, const void* pos, void* out) {
    KDinoPatchEmbed p{tokens, dim, patch, in_ch, size, batch, 0, 0};
    uint32_t gx = (uint32_t)((dim + 127) / 128);
    dev.dispatch("kernel_dino_patch_embed", gx, (uint32_t)(batch * tokens), 1,
                 128, 1, 1, &p, sizeof(p), {in, W, bias, cls, pos, out});
}

} // namespace

// ---------------------------------------------------------------------------
// staged forward for a batch of tiles
// ---------------------------------------------------------------------------

void run_dinov2_and_mlp_ca_batched(gpu::Device& dev, const SafetensorsFile& weights,
                                   const float* lq_rgb, int H, int W,
                                   const std::vector<std::pair<int, int>>& tile_coords,
                                   int lt_size, int batch_tiles,
                                   float* out_z_ca, int8_t* out_z_ca_q, float* out_z_ca_scale) {
    const int ntiles = (int)tile_coords.size();
    if (ntiles == 0) return;
    const int bmax = std::max(1, batch_tiles);
    const int D = DINO_DIM;
    const int TOK = DINO_TOKENS;
    const int HEADS = DINO_HEADS;
    const int HD = DINO_HEAD_DIM;
    const int FFN = DINO_FFN;
    const int ROWS = bmax * TOK;
    const int ROWS_C = bmax * (TOK - 1);

    const bool dino_i8 = is_i8(weights, "dino.blocks.0.attn.qkv.weight");
    const bool ca_i8 = is_i8(weights, "dit.mlp_ca.fc1.weight");
    const bool want_q = out_z_ca_q != nullptr && out_z_ca_scale != nullptr;

    // ---- buffers (allocated once per stage call, reused across batches) ----
    auto alloc = [&](size_t n_elems, size_t elem) {
        gpu::Buf b = dev.alloc(n_elems * elem);
        if (!b.ok()) {
            fprintf(stderr, "dinov2: allocation of %zu bytes failed\n", n_elems * elem);
            abort();
        }
        return b;
    };
    // the LQ image has to be resident on the GPU (the crop kernel reads it per tile)
    gpu::Buf b_lq = alloc((size_t)3 * std::max(H, 1) * std::max(W, 1), 4);
    memcpy(b_lq.p, lq_rgb, sizeof(float) * (size_t)3 * std::max(H, 1) * std::max(W, 1));
    gpu::Buf b_img = alloc((size_t)bmax * 3 * DINO_SIZE * DINO_SIZE, 4);
    gpu::Buf b_x = alloc((size_t)ROWS * D, 4);
    gpu::Buf b_xn = alloc((size_t)ROWS * D, 4);
    gpu::Buf b_xq = alloc((size_t)ROWS * D, 1);
    gpu::Buf b_xs = alloc((size_t)ROWS, 4);
    gpu::Buf b_qkv = alloc((size_t)ROWS * 3 * D, 4);
    // [bmax*heads][TOK][64] f16
    gpu::Buf b_q = alloc((size_t)bmax * HEADS * TOK * HD, 2);
    gpu::Buf b_k = alloc((size_t)bmax * HEADS * TOK * HD, 2);
    gpu::Buf b_v = alloc((size_t)bmax * HEADS * TOK * HD, 2);
    gpu::Buf b_attn = alloc((size_t)ROWS * D, 4);
    gpu::Buf b_attni = alloc((size_t)ROWS * D, 1);
    gpu::Buf b_attns = alloc((size_t)ROWS, 4);
    gpu::Buf b_ffn = alloc((size_t)ROWS * FFN, 4);
    gpu::Buf b_ffni = alloc((size_t)ROWS * FFN, 1);
    gpu::Buf b_ffns = alloc((size_t)ROWS, 4);
    gpu::Buf b_xc = alloc((size_t)ROWS_C * D, 4);
    gpu::Buf b_xc2 = alloc((size_t)ROWS_C * D, 4);
    gpu::Buf b_xc3 = alloc((size_t)ROWS_C * D, 4);
    gpu::Buf b_m1 = alloc((size_t)ROWS_C * DIT_MLP_CA_HIDDEN, 4);
    gpu::Buf b_m1i = alloc((size_t)ROWS_C * DIT_MLP_CA_HIDDEN, 1);
    gpu::Buf b_m1s = alloc((size_t)ROWS_C, 4);
    gpu::Buf b_zca = alloc((size_t)ROWS_C * DIT_DIM, 4);
    gpu::Buf b_zcai = alloc((size_t)ROWS_C * DIT_DIM, 1);
    gpu::Buf b_zcas = alloc((size_t)ROWS_C, 4);

    float* img = b_img.as<float>();
    float* x = b_x.as<float>();
    float* xn = b_xn.as<float>();
    int8_t* xq = b_xq.as<int8_t>();
    float* xs = b_xs.as<float>();
    float* qkvbuf = b_qkv.as<float>();
    void* Q = b_q.p;
    void* K = b_k.p;
    void* V = b_v.p;
    float* attn = b_attn.as<float>();
    int8_t* attnq = b_attni.as<int8_t>();
    float* attns = b_attns.as<float>();
    float* ffn = b_ffn.as<float>();
    int8_t* ffni = b_ffni.as<int8_t>();
    float* ffns = b_ffns.as<float>();
    float* xc = b_xc.as<float>();
    float* xc2 = b_xc2.as<float>();
    float* xc3 = b_xc3.as<float>();
    float* m1 = b_m1.as<float>();
    int8_t* m1q = b_m1i.as<int8_t>();
    float* m1s = b_m1s.as<float>();
    float* zca = b_zca.as<float>();
    int8_t* zcai = b_zcai.as<int8_t>();
    float* zcas = b_zcas.as<float>();

    const void* pos_embed = weights.ptr("dino.pos_embed");
    const void* cls_token = weights.ptr("dino.cls_token");
    const void* pe_w = wmat(weights, "dino.patch_embed.weight");
    const void* pe_b = weights.ptr("dino.patch_embed.bias");
    const void* norm_w = weights.ptr("dino.norm.weight");
    const void* norm_b = weights.ptr("dino.norm.bias");
    const void* lin_w = weights.ptr("dit.layer_norm.weight");
    const void* lin_b = weights.ptr("dit.layer_norm.bias");
    const void* fc1_w = wmat(weights, "dit.mlp_ca.fc1.weight");
    const void* fc1_b = weights.ptr("dit.mlp_ca.fc1.bias");
    const void* fc2_w = wmat(weights, "dit.mlp_ca.fc2.weight");
    const void* fc2_b = weights.ptr("dit.mlp_ca.fc2.bias");

    for (int start = 0; start < ntiles; start += bmax) {
        const int B = std::min(bmax, ntiles - start);
        const int rows = B * TOK;
        const int rows_c = B * (TOK - 1);

        // ---- 1. per tile pixel crop -> [B,3,448,448] normalized ----
        dev.begin();
        for (int i = 0; i < B; ++i) {
            const int hi = tile_coords[(size_t)(start + i)].first;
            const int wi = tile_coords[(size_t)(start + i)].second;
            const int x0 = wi * 8;
            const int y0 = hi * 8;
            const int x1 = std::min((wi + lt_size) * 8, W);
            const int y1 = std::min((hi + lt_size) * 8, H);
            KDinoCrop p{};
            p.src_w = W;
            p.src_h = H;
            p.x0 = x0;
            p.y0 = y0;
            p.cw = std::max(1, x1 - x0);
            p.ch = std::max(1, y1 - y0);
            p.out_w = DINO_SIZE;
            p.out_h = DINO_SIZE;
            p.dst = i;
            for (int c = 0; c < 3; ++c) {
                p.mean[c] = IMAGENET_MEAN[c];
                p.inv_std[c] = 1.0f / IMAGENET_STD[c];
            }
            crop_bicubic_norm(dev, p, b_lq.p, img);
        }
        // ---- 2. patch embed + cls + pos ----
        patch_embed(dev, TOK, D, DINO_PATCH, 3, DINO_SIZE, B, img, pe_w, pe_b, cls_token,
                    pos_embed, x);

        // ---- 3. 18 transformer blocks ----
        for (int blk = 0; blk < DINO_BLOCKS; ++blk) {
            const std::string base = "dino.blocks." + std::to_string(blk);
            const std::string qkv_name = base + ".attn.qkv.weight";
            const std::string proj_name = base + ".attn.proj.weight";
            const std::string fc1_name = base + ".mlp.fc1.weight";
            const std::string fc2_name = base + ".mlp.fc2.weight";

            // --- self attention ---
            if (dino_i8) {
                layer_norm_quant(dev, rows, D, 1e-6f, x, weights.ptr(base + ".norm1.weight"),
                                 weights.ptr(base + ".norm1.bias"), xq, xs);
                gemm_i8(dev, D, 3 * D, rows, xq, xs, wmat(weights, qkv_name),
                        wscale(weights, qkv_name), weights.ptr(base + ".attn.qkv.bias"),
                        nullptr, nullptr, qkvbuf, TOK);
            } else {
                layer_norm(dev, rows, D, 1e-6f, x, weights.ptr(base + ".norm1.weight"),
                           weights.ptr(base + ".norm1.bias"), xn);
                gemm_f16(dev, D, 3 * D, rows, xn, wmat(weights, qkv_name),
                         weights.ptr(base + ".attn.qkv.bias"), nullptr, nullptr, qkvbuf, TOK);
            }
            qkv_prep(dev, TOK, HEADS, B, qkvbuf, nullptr, nullptr, nullptr, nullptr,
                     Q, K, V, false, false);
            flash_attn(dev, TOK, TOK, HEADS, B, Q, K, V, attn);
            if (dino_i8) {
                quantize_i8(dev, rows, D, attn, attnq, attns);
                gemm_i8(dev, D, D, rows, attnq, attns, wmat(weights, proj_name),
                        wscale(weights, proj_name), weights.ptr(base + ".attn.proj.bias"),
                        nullptr, x, x, TOK);
            } else {
                gemm_f16(dev, D, D, rows, attn, wmat(weights, proj_name),
                         weights.ptr(base + ".attn.proj.bias"), nullptr, x, x, TOK);
            }

            // --- mlp (SwiGLU-free DINOv2 FFN, exact GELU) ---
            if (dino_i8) {
                layer_norm_quant(dev, rows, D, 1e-6f, x, weights.ptr(base + ".norm2.weight"),
                                 weights.ptr(base + ".norm2.bias"), xq, xs);
                gemm_i8(dev, D, FFN, rows, xq, xs, wmat(weights, fc1_name),
                        wscale(weights, fc1_name), weights.ptr(base + ".mlp.fc1.bias"),
                        nullptr, nullptr, ffn, TOK);
                gelu(dev, rows, FFN, FFN, false, ffn, ffn);
                quantize_i8(dev, rows, FFN, ffn, ffni, ffns);
                gemm_i8(dev, FFN, D, rows, ffni, ffns, wmat(weights, fc2_name),
                        wscale(weights, fc2_name), weights.ptr(base + ".mlp.fc2.bias"),
                        nullptr, x, x, TOK);
            } else {
                layer_norm(dev, rows, D, 1e-6f, x, weights.ptr(base + ".norm2.weight"),
                           weights.ptr(base + ".norm2.bias"), xn);
                gemm_f16(dev, D, FFN, rows, xn, wmat(weights, fc1_name),
                         weights.ptr(base + ".mlp.fc1.bias"), nullptr, nullptr, ffn, TOK);
                gelu(dev, rows, FFN, FFN, false, ffn, ffn);
                gemm_f16(dev, FFN, D, rows, ffn, wmat(weights, fc2_name),
                         weights.ptr(base + ".mlp.fc2.bias"), nullptr, x, x, TOK);
            }
        }

        // ---- 4. strip cls token, DINOv2 final LayerNorm, DiT layer_norm ----
        strip_cls(dev, B, TOK, D, x, xc);
        layer_norm(dev, rows_c, D, 1e-6f, xc, norm_w, norm_b, xc2);
        layer_norm(dev, rows_c, D, 1e-5f, xc2, lin_w, lin_b, xc3);

        // ---- 5. mlp_ca: 1024 -> 4608 (tanh GELU) -> 1536 ----
        if (ca_i8) {
            const std::string fc1_name = "dit.mlp_ca.fc1.weight";
            const std::string fc2_name = "dit.mlp_ca.fc2.weight";
            quantize_i8(dev, rows_c, D, xc3, m1q, m1s);
            gemm_i8(dev, D, DIT_MLP_CA_HIDDEN, rows_c, m1q, m1s, fc1_w,
                    wscale(weights, fc1_name), fc1_b, nullptr, nullptr, m1, Z_CA_DIM);
            gelu(dev, rows_c, DIT_MLP_CA_HIDDEN, DIT_MLP_CA_HIDDEN, true, m1, m1);
            quantize_i8(dev, rows_c, DIT_MLP_CA_HIDDEN, m1, m1q, m1s);
            gemm_i8(dev, DIT_MLP_CA_HIDDEN, DIT_DIM, rows_c, m1q, m1s, fc2_w,
                    wscale(weights, fc2_name), fc2_b, nullptr, nullptr, zca, Z_CA_DIM);
        } else {
            gemm_f16(dev, D, DIT_MLP_CA_HIDDEN, rows_c, xc3, fc1_w, fc1_b, nullptr, nullptr, m1,
                     Z_CA_DIM);
            gelu(dev, rows_c, DIT_MLP_CA_HIDDEN, DIT_MLP_CA_HIDDEN, true, m1, m1);
            gemm_f16(dev, DIT_MLP_CA_HIDDEN, DIT_DIM, rows_c, m1, fc2_w, fc2_b, nullptr, nullptr,
                     zca, Z_CA_DIM);
        }
        if (want_q) {
            quantize_i8(dev, rows_c, DIT_DIM, zca, zcai, zcas);
        }
        dev.commit();

        // ---- 6. copy the batch results out to host ----
        const size_t tile_elems = (size_t)Z_CA_DIM * DIT_DIM;
        memcpy(out_z_ca + (size_t)start * tile_elems, zca, sizeof(float) * (size_t)B * tile_elems);
        if (want_q) {
            memcpy(out_z_ca_q + (size_t)start * tile_elems, zcai,
                   sizeof(int8_t) * (size_t)B * tile_elems);
            memcpy(out_z_ca_scale + (size_t)start * Z_CA_DIM, zcas,
                   sizeof(float) * (size_t)B * Z_CA_DIM);
        }
    }

    for (gpu::Buf* b : {&b_lq, &b_img, &b_x, &b_xn, &b_xq, &b_xs, &b_qkv, &b_q, &b_k,
                        &b_v, &b_attn, &b_attni, &b_attns, &b_ffn, &b_ffni, &b_ffns, &b_xc,
                        &b_xc2, &b_xc3, &b_m1, &b_m1i, &b_m1s, &b_zca, &b_zcai, &b_zcas}) {
        if (b->ok()) dev.free_buf(*b);
    }
}

} // namespace vosr
