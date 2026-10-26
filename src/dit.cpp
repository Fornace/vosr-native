// ===========================================================================
// LightningDiT 1.4B (36 blocks, dim 1536, 24 heads) batched tiled step.
//
// Reference: /Users/ffrappo/works/reference/VOSR/models/lightningdit.py
//   x = x_embedder(cat([lq_latent, z], 1))            PatchEmbed(32ch, patch 2)
//   c = t_embedder(t) ; c0 = t_block(c)                (SiLU + Linear -> 6 * 1536)
//   per block b:  shift/scale/gate = scale_shift_table[b] + c0.reshape(6, 1536)
//     x = x + gate_msa  * attn(modulate_adasin(norm1(x), shift_msa, scale_msa), rope)
//     x = x + cross_attn(x, z_ca)                      (q_linear / k_linear+v_linear)
//     x = x + gate_mlp  * mlp (modulate_adasin(norm2(x), shift_mlp, scale_mlp))
//   final_layer: shift, scale = adaLN_modulation(c).chunk(2)
//                x = linear(norm_final(x) * (1 + scale) + shift)
//   unpatchify -> (1, 16, side, side)
//
// modulate_adasin(x, shift, scale) = x * (1 + scale) + shift, so the fused
// per-channel tensors are  f0 = norm_weight * (1 + scale),  f1 = shift.
//
// t_cur == 1.0 (single step inference) uses the packer precomputed t1_* tensors;
// any other t is computed on the host from t_embedder / t_block / scale_shift_table.
//
// Tile geometry: the DiT works on square latent tiles of side `lt_size`
// (multiple of patch_size 2). Tokens per tile = (lt_size/2)^2, at most 1024
// (lt_size = 64). The cross-attention conditioning z_ca always has 1024 tokens
// per tile (DINOv2 on a 448x448 crop -> 32x32 patches).
//
// ===========================================================================
// SHADER ABI (must match shaders/dit.metal)
// ---------------------------------------------------------------------------
// Params at [[buffer(0)]] when present, then buffers at [[buffer(1)]]...
//
// kernel_dit_x_embed
//   params { int32 batch, tokens, dim, patch, in_ch, grid, lat_w, lat_h; }
//   For tile i with rect rects[i] = {x0, y0, w, h} (latent coords, w = h = grid*patch):
//     patchvec[j] = cat(lq[c][y0+py*patch+ky][x0+px*patch+kx],
//                       z [c][y0+py*patch+ky][x0+px*patch+kx])
//                   with j = ((c*patch) + ky)*patch + kx, c in [0, in_ch)
//     out[i*tokens + py*grid + px][oc] = bias[oc] + sum_j W[oc][j] * patchvec[j]
//   [1] lq f32 [in_ch][lat_h][lat_w]  [2] z f32 [in_ch][lat_h][lat_w]
//   [3] rects int32 [batch][4]        [4] W f16 [dim][2*in_ch*patch*patch]
//   [5] bias f32 [dim]                [6] out f32 [batch*tokens][dim]
//   grid (ceil(dim/128), batch*tokens, 1) threads (128, 1, 1)
//
// kernel_dit_final_unpatchify
//   params { int32 batch, tokens, dim, channels, patch, grid, pad0, pad1; }
//   side = grid * patch
//     out[b][c][(py*patch+pp)*side + (px*patch+qq)] =
//         bias[(pp*patch+qq)*channels + c]
//       + sum_k W[(pp*patch+qq)*channels + c][k] * x_mod[b*tokens + py*grid + px][k]
//   [1] x_mod f32 [batch*tokens][dim]  [2] W f16 [patch*patch*channels][dim]
//   [3] bias f32 [patch*patch*channels]  [4] out f32 [batch][channels][side][side]
//   grid (ceil(batch*channels*side*side/256), 1, 1) threads (256, 1, 1)
//
// kernel_rms_mul_add_quantize_i8_convrot    params KArgsConvRotQuant {k, rows, row_stride, eps}
//   h = x * rsqrt(mean_k(x^2) + eps) * f0 + f1, then convrot int8 quantize
//   [1] x f32 [rows][k]  [2] f0 f32 [k]  [3] f1 f32 [k]
//   [4] out_q int8 [rows][k]  [5] out_scale f32 [rows]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_rms_mul_add_f32                     params KArgsConvRotQuant
//   [1] x [2] f0 [3] f1 [4] out f32 [rows][k]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_swiglu_quantize_i8_convrot          params KArgsConvRotQuant {k = 2*hidden}
//   h[i] = silu(x[i]) * x[hidden + i], then convrot int8 quantize
//   [1] x12 f32 [rows][k]  [2] out_q int8 [rows][hidden]  [3] out_scale f32 [rows]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_quantize_i8_convrot                 params KArgsConvRotQuant
//   [1] x f32 [rows][k]  [2] out_q int8  [3] out_scale f32 [rows]
//   grid (ceil(rows/4), 1, 1) threads (128, 1, 1)
//
// kernel_vosr_qkv_prep_f16 (KArgsQkvPrep, use_rope = 1) and
// kernel_vosr_ca_qkv_prep_f16 (KArgsQkvPrep, use_rope = 0); both take 9 buffers,
// null cos/sin for the cross-attention variant:
//   [1] a0  f32 [batch*tokens][3*dim] for self, [batch*tokens][dim] for cross
//   [2] a1  f32 null for self, [batch*tokens][2*dim] for cross  (k then v)
//   [3] q_norm f32 [64]      [4] k_norm f32 [64]
//   [5] cos f32 [tokens][64] (null if !use_rope)
//   [6] sin f32 [tokens][64] (null if !use_rope)
//   [7] Q f16 [batch*heads][tokens][64]  [8] K [9] V
//   grid (ceil(tokens/64), num_heads, batch) threads (64, 1, 1)
//
// kernel_flash_attn_nax_d64   params KArgsFlashAttn {Sq, Sk, num_heads, batch, scale}
//   [1] Q f16 [batch*heads][Sq][64] [2] K [3] V [4] out f32 [batch*Sq][heads*64]
//   grid (ceil(Sq/64), num_heads*batch, 1) threads (128, 1, 1)
//
// kernel_gemm_i8_convrot      (see dinov2.cpp ABI note)
//   [1] A int8 [rows][k] [2] ascl f32 [rows] [3] W int8 [n][k] [4] wscl f32 [n]
//   [5] bias [6] gate [7] residual [8] out f32   (residual may alias out)
//   grid (ceil(n/128), ceil(rows/64), 1) threads (128, 1, 1)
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

constexpr int DIT_DIM = 1536;
constexpr int DIT_HEADS = 24;
constexpr int DIT_HEAD_DIM = 64;
constexpr int DIT_BLOCKS = 36;
constexpr int DIT_TRAIN_TOKENS = 1024; // 32 x 32 latent patches (the 64x64 training tile)
constexpr int DIT_HIDDEN12 = 2 * 4096; // SwiGLU w12 output width (8192)
constexpr int DIT_HIDDEN = 4096;       // SwiGLU inner width
constexpr int Z_CA_TOKENS = 1024;      // DINOv2 patch count per tile
constexpr int LAT_CH = 16;
constexpr int ROPE_BASE_GRID = 32;     // training-time patch grid (64 / 2)
constexpr float GAUSS_VAR = 0.01f;

struct KDitXEmbed {
    int32_t batch;
    int32_t tokens;
    int32_t dim;
    int32_t patch;
    int32_t in_ch;
    int32_t grid;
    int32_t lat_w;
    int32_t lat_h;
};

struct KDitFinalUnpatch {
    int32_t batch;
    int32_t tokens;
    int32_t dim;
    int32_t channels;
    int32_t patch;
    int32_t grid;
    int32_t pad0;
    int32_t pad1;
};

// ---------------------------------------------------------------------------
// tensor helpers
// ---------------------------------------------------------------------------

const void* wmat_i8(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "I8") {
        fprintf(stderr,
                "dit: tensor '%s' has dtype %s; this stage requires W8A8 ConvRot weights (I8).\n"
                "     Re-pack the checkpoint with W8A8 DiT weights.\n",
                name.c_str(), t.dtype.c_str());
        abort();
    }
    return t.data;
}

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
    fprintf(stderr, "dit: missing weight scale for '%s' (tried .weight.scale / .scale / _scale)\n",
            weight_name.c_str());
    abort();
}

const float* f32_tensor(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "F32") {
        fprintf(stderr, "dit: tensor '%s' must be F32 (got %s)\n", name.c_str(), t.dtype.c_str());
        abort();
    }
    return t.f32();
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

void rms_mul_add_quant(gpu::Device& dev, int rows, int k, float eps,
                       const void* x, const void* f0, const void* f1,
                       void* out_q, void* out_scl) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = (uint32_t)k;
    p.eps = eps;
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_rms_mul_add_quantize_i8_convrot", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x, f0, f1, out_q, out_scl});
}

void rms_mul_add_f32(gpu::Device& dev, int rows, int k, float eps,
                     const void* x, const void* f0, const void* f1, void* out) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = (uint32_t)k;
    p.eps = eps;
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_rms_mul_add_f32", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x, f0, f1, out});
}

void swiglu_quant(gpu::Device& dev, int rows, int k, const void* x12, void* out_q, void* out_scl) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = (uint32_t)k;
    p.eps = 0.0f;
    uint32_t gx = (uint32_t)((rows + 3) / 4);
    dev.dispatch("kernel_swiglu_quantize_i8_convrot", gx, 1, 1, 128, 1, 1, &p, sizeof(p),
                 {x12, out_q, out_scl});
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

void x_embed(gpu::Device& dev, const KDitXEmbed& p, const void* lq, const void* z,
             const void* rects, const void* W, const void* bias, void* out) {
    uint32_t gx = (uint32_t)((p.dim + 127) / 128);
    dev.dispatch("kernel_dit_x_embed", gx, (uint32_t)(p.batch * p.tokens), 1, 128, 1, 1,
                 &p, sizeof(p), {lq, z, rects, W, bias, out});
}

void final_unpatchify(gpu::Device& dev, const KDitFinalUnpatch& p, const void* xmod,
                      const void* W, const void* bias, void* out) {
    const int side = p.grid * p.patch;
    const int64_t total = (int64_t)p.batch * p.channels * side * side;
    uint32_t gx = (uint32_t)((total + 255) / 256);
    dev.dispatch("kernel_dit_final_unpatchify", gx, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {xmod, W, bias, out});
}

void qkv_prep(gpu::Device& dev, int tokens, int num_heads, int batch, const char* kernel,
              const void* a0, const void* a1, const void* q_norm, const void* k_norm,
              const void* cos_t, const void* sin_t, void* Q, void* K, void* V, bool use_rope) {
    KArgsQkvPrep p{};
    p.tokens = tokens;
    p.num_heads = num_heads;
    p.head_dim = DIT_HEAD_DIM;
    p.batch = batch;
    p.use_qk_norm = 1;
    p.use_rope = use_rope ? 1 : 0;
    p.eps = 1e-6f;
    p.pad0 = 0.0f;
    uint32_t gx = (uint32_t)((tokens + 63) / 64);
    dev.dispatch(kernel, gx, (uint32_t)num_heads, (uint32_t)batch, 64, 1, 1, &p, sizeof(p),
                 {a0, a1, q_norm, k_norm, cos_t, sin_t, Q, K, V});
}

void flash_attn(gpu::Device& dev, int Sq, int Sk, int num_heads, int batch,
                const void* Q, const void* K, const void* V, void* out) {
    KArgsFlashAttn p{};
    p.Sq = Sq;
    p.Sk = Sk;
    p.num_heads = num_heads;
    p.batch = batch;
    p.scale = 1.0f / std::sqrt((float)DIT_HEAD_DIM);
    p.pad0 = p.pad1 = p.pad2 = 0;
    uint32_t gx = (uint32_t)((Sq + 63) / 64);
    dev.dispatch("kernel_flash_attn_nax_d64", gx, (uint32_t)(num_heads * batch), 1, 128, 1, 1,
                 &p, sizeof(p), {Q, K, V, out});
}

// ---------------------------------------------------------------------------
// host side RoPE tables, identical to VisionRotaryEmbeddingFast(dim=32, pt=32)
// and to LightningDiT._get_dynamic_rope for a different patch grid.
//   freqs[j] = 1 / (10000 ^ (2j / 32)),  j in [0, 16)
//   pos(i)   = i / grid * 32
//   cos[t][:] = [ cos(pos_y*freq)[0..15] (x2), cos(pos_x*freq)[0..15] (x2) ]
// ---------------------------------------------------------------------------

void build_rope(int grid, std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int half = DIT_HEAD_DIM / 2;      // 32
    const int nfreq = half / 2;             // 16
    std::vector<double> freq((size_t)nfreq);
    for (int j = 0; j < nfreq; ++j) {
        freq[(size_t)j] = std::exp(-std::log(10000.0) * (double)(2 * j) / (double)half);
    }
    cos_out.assign((size_t)grid * grid * DIT_HEAD_DIM, 0.0f);
    sin_out.assign((size_t)grid * grid * DIT_HEAD_DIM, 0.0f);
    for (int y = 0; y < grid; ++y) {
        const double py = (grid > 0) ? (double)y / (double)grid * (double)ROPE_BASE_GRID : 0.0;
        for (int x = 0; x < grid; ++x) {
            const double px = (grid > 0) ? (double)x / (double)grid * (double)ROPE_BASE_GRID : 0.0;
            const size_t tok = (size_t)y * grid + x;
            float* c = cos_out.data() + tok * DIT_HEAD_DIM;
            float* s = sin_out.data() + tok * DIT_HEAD_DIM;
            for (int j = 0; j < nfreq; ++j) {
                const double ay = py * freq[(size_t)j];
                const double ax = px * freq[(size_t)j];
                for (int r = 0; r < 2; ++r) {
                    c[(size_t)(2 * j + r)] = (float)std::cos(ay);
                    s[(size_t)(2 * j + r)] = (float)std::sin(ay);
                    c[(size_t)(half + 2 * j + r)] = (float)std::cos(ax);
                    s[(size_t)(half + 2 * j + r)] = (float)std::sin(ax);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// t != 1.0 fallback: build the fused modulation tensors on the host
//   layout: [block][6][DIT_DIM] = f0_msa, f1_msa, gate_msa, f0_mlp, f1_mlp, gate_mlp
// ---------------------------------------------------------------------------

void silu_inplace(std::vector<float>& v) {
    for (float& x : v) x = x / (1.0f + std::exp(-x));
}

std::vector<float> linear(const TensorView& W, const TensorView& b, const std::vector<float>& x) {
    const int64_t n = W.shape[0];
    const int64_t k = W.shape[1];
    if ((int64_t)x.size() != k) {
        fprintf(stderr, "dit: modulation linear input mismatch %zu vs %lld\n", x.size(),
                (long long)k);
        abort();
    }
    if (W.dtype != "F32" || b.dtype != "F32") {
        fprintf(stderr, "dit: modulation weights must be F32 (got %s / %s)\n", W.dtype.c_str(),
                b.dtype.c_str());
        abort();
    }
    std::vector<float> y((size_t)n, 0.0f);
    const float* w = W.f32();
    const float* bv = b.f32();
    for (int64_t r = 0; r < n; ++r) {
        const float* wr = w + r * k;
        float acc = bv[r];
        for (int64_t c = 0; c < k; ++c) acc += wr[c] * x[(size_t)c];
        y[(size_t)r] = acc;
    }
    return y;
}

void build_modulations_cpu(const SafetensorsFile& w, float t, std::vector<float>& mods,
                           std::vector<float>& fin) {
    const int D = DIT_DIM;
    std::vector<float> te(256, 0.0f);
    const int half = 128;
    for (int i = 0; i < half; ++i) {
        const float freq = std::exp(-std::log(10000.0f) * (float)i / (float)half);
        const float a = t * freq;
        te[(size_t)i] = std::cos(a);
        te[(size_t)(half + i)] = std::sin(a);
    }
    std::vector<float> e = linear(w.get("dit.t_embedder.mlp.0.weight"),
                                  w.get("dit.t_embedder.mlp.0.bias"), te);
    silu_inplace(e);
    std::vector<float> c = linear(w.get("dit.t_embedder.mlp.2.weight"),
                                  w.get("dit.t_embedder.mlp.2.bias"), e);
    std::vector<float> cs = c;
    silu_inplace(cs);
    std::vector<float> c0 = linear(w.get("dit.t_block.1.weight"), w.get("dit.t_block.1.bias"), cs);

    mods.assign((size_t)DIT_BLOCKS * 6 * D, 0.0f);
    for (int b = 0; b < DIT_BLOCKS; ++b) {
        const std::string base = "dit.blocks." + std::to_string(b);
        const float* s = f32_tensor(w, base + ".scale_shift_table");
        const float* w1 = f32_tensor(w, base + ".norm1.weight");
        const float* w2 = f32_tensor(w, base + ".norm2.weight");
        float* dst = mods.data() + (size_t)b * 6 * D;
        for (int i = 0; i < D; ++i) {
            const float shift_msa = s[(size_t)0 * D + i] + c0[(size_t)0 * D + i];
            const float scale_msa = s[(size_t)1 * D + i] + c0[(size_t)1 * D + i];
            const float gate_msa = s[(size_t)2 * D + i] + c0[(size_t)2 * D + i];
            const float shift_mlp = s[(size_t)3 * D + i] + c0[(size_t)3 * D + i];
            const float scale_mlp = s[(size_t)4 * D + i] + c0[(size_t)4 * D + i];
            const float gate_mlp = s[(size_t)5 * D + i] + c0[(size_t)5 * D + i];
            dst[(size_t)0 * D + i] = w1[i] * (1.0f + scale_msa);
            dst[(size_t)1 * D + i] = shift_msa;
            dst[(size_t)2 * D + i] = gate_msa;
            dst[(size_t)3 * D + i] = w2[i] * (1.0f + scale_mlp);
            dst[(size_t)4 * D + i] = shift_mlp;
            dst[(size_t)5 * D + i] = gate_mlp;
        }
    }
    std::vector<float> a = linear(w.get("dit.final_layer.adaLN_modulation.1.weight"),
                                  w.get("dit.final_layer.adaLN_modulation.1.bias"), cs);
    const float* nf = f32_tensor(w, "dit.final_layer.norm_final.weight");
    fin.assign((size_t)2 * D, 0.0f);
    for (int i = 0; i < D; ++i) {
        const float shift = a[(size_t)i];
        const float scale = a[(size_t)(D + i)];
        fin[(size_t)i] = nf[i] * (1.0f + scale);
        fin[(size_t)(D + i)] = shift;
    }
}

void gaussian_weights(int tile, std::vector<float>& out) {
    out.resize((size_t)tile * tile);
    const float mid = (tile - 1) * 0.5f;
    std::vector<float> wy((size_t)tile);
    for (int i = 0; i < tile; ++i) {
        const float d = ((float)i - mid) / (float)tile;
        wy[(size_t)i] = std::exp(-(d * d) / (2.0f * GAUSS_VAR));
    }
    for (int y = 0; y < tile; ++y) {
        for (int x = 0; x < tile; ++x) out[(size_t)y * tile + x] = wy[(size_t)y] * wy[(size_t)x];
    }
}

} // namespace

// ---------------------------------------------------------------------------
// batched DiT step
// ---------------------------------------------------------------------------

void run_dit_batched_step(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* lq_latent, const float* z_latent,
                          int lh, int lw,
                          const std::vector<std::pair<int, int>>& tile_coords,
                          int lt_size, int batch_tiles,
                          float t_cur,
                          const float* z_ca, const int8_t* z_ca_q, const float* z_ca_scale,
                          float* out_u_blended) {
    const int ntiles = (int)tile_coords.size();
    if (ntiles == 0) return;
    const int bmax = std::max(1, batch_tiles);
    const int D = DIT_DIM;
    const int side = lt_size;
    if (side % 2 != 0) {
        fprintf(stderr, "dit: latent tile side %d is not a multiple of the patch size 2\n", side);
        abort();
    }
    const int grid = side / 2;
    const int TOK = grid * grid;
    if (TOK > DIT_TRAIN_TOKENS) {
        fprintf(stderr,
                "vosr: warning: DiT tile %d latent px (%d tokens) is larger than the 64 latent px "
                "training tile; results are out of distribution and memory use grows with tokens\n",
                side, TOK);
    }

    // ---- modulation tensors (t1_* fast path, host fallback) ----
    const bool have_t1 = weights.has("dit.blocks.0.t1_f0_msa");
    gpu::Buf mods_gpu, fin_gpu;
    if (t_cur != 1.0f || !have_t1) {
        std::vector<float> mods_cpu, fin_cpu;
        build_modulations_cpu(weights, t_cur, mods_cpu, fin_cpu);
        mods_gpu = dev.alloc(sizeof(float) * mods_cpu.size());
        fin_gpu = dev.alloc(sizeof(float) * fin_cpu.size());
        if (!mods_gpu.ok() || !fin_gpu.ok()) {
            fprintf(stderr, "dit: modulation buffer allocation failed\n");
            abort();
        }
        memcpy(mods_gpu.p, mods_cpu.data(), sizeof(float) * mods_cpu.size());
        memcpy(fin_gpu.p, fin_cpu.data(), sizeof(float) * fin_cpu.size());
    }
    auto block_mod = [&](int b, int slot) -> const float* {
        if (mods_gpu.ok()) return mods_gpu.as<float>() + ((size_t)b * 6 + slot) * D;
        static const char* names[6] = {"t1_f0_msa", "t1_f1_msa", "t1_gate_msa",
                                       "t1_f0_mlp", "t1_f1_mlp", "t1_gate_mlp"};
        const std::string n = "dit.blocks." + std::to_string(b) + "." + names[slot];
        return f32_tensor(weights, n);
    };
    const float* final_f0 = fin_gpu.ok() ? fin_gpu.as<float>()
                                        : f32_tensor(weights, "dit.final_layer.t1_f0");
    const float* final_f1 = fin_gpu.ok() ? fin_gpu.as<float>() + D
                                        : f32_tensor(weights, "dit.final_layer.t1_f1");

    // ---- RoPE tables ----
    gpu::Buf rope_cos_g, rope_sin_g;
    const void* rope_cos = nullptr;
    const void* rope_sin = nullptr;
    if (grid == ROPE_BASE_GRID && weights.has("dit.feat_rope.cos") &&
        weights.has("dit.feat_rope.sin")) {
        rope_cos = f32_tensor(weights, "dit.feat_rope.cos");
        rope_sin = f32_tensor(weights, "dit.feat_rope.sin");
    } else {
        std::vector<float> rc, rs;
        build_rope(grid, rc, rs);
        rope_cos_g = dev.alloc(sizeof(float) * rc.size());
        rope_sin_g = dev.alloc(sizeof(float) * rs.size());
        if (!rope_cos_g.ok() || !rope_sin_g.ok()) {
            fprintf(stderr, "dit: rope buffer allocation failed\n");
            abort();
        }
        memcpy(rope_cos_g.p, rc.data(), sizeof(float) * rc.size());
        memcpy(rope_sin_g.p, rs.data(), sizeof(float) * rs.size());
        rope_cos = rope_cos_g.p;
        rope_sin = rope_sin_g.p;
    }

    // ---- buffers (max tile geometry, reused across batches) ----
    auto alloc = [&](size_t n_elems, size_t elem) {
        gpu::Buf b = dev.alloc(n_elems * elem);
        if (!b.ok()) {
            fprintf(stderr, "dit: allocation of %zu bytes failed\n", n_elems * elem);
            abort();
        }
        return b;
    };
    const size_t lat_elems = (size_t)LAT_CH * lh * lw;
    const int max_rows = bmax * TOK;
    const int max_zrows = bmax * Z_CA_TOKENS;
    gpu::Buf b_lq = alloc(lat_elems, 4);
    gpu::Buf b_z = alloc(lat_elems, 4);
    gpu::Buf b_rects = alloc((size_t)bmax * 4, 4);
    gpu::Buf b_x = alloc((size_t)max_rows * D, 4);
    gpu::Buf b_xq = alloc((size_t)max_rows * D, 1);
    gpu::Buf b_xs = alloc((size_t)max_rows, 4);
    gpu::Buf b_qkv = alloc((size_t)max_rows * 3 * D, 4);
    gpu::Buf b_q = alloc((size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf b_k = alloc((size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf b_v = alloc((size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf b_attn = alloc((size_t)max_rows * D, 4);
    gpu::Buf b_attni = alloc((size_t)max_rows * D, 1);
    gpu::Buf b_attns = alloc((size_t)max_rows, 4);
    gpu::Buf b_caq = alloc((size_t)max_rows * D, 4);
    gpu::Buf b_caqi = alloc((size_t)max_rows * D, 1);
    gpu::Buf b_caqs = alloc((size_t)max_rows, 4);
    gpu::Buf b_cakv = alloc((size_t)max_zrows * 2 * D, 4);
    gpu::Buf b_caq2 = alloc((size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf b_cak = alloc((size_t)bmax * DIT_HEADS * Z_CA_TOKENS * DIT_HEAD_DIM, 2);
    gpu::Buf b_cav = alloc((size_t)bmax * DIT_HEADS * Z_CA_TOKENS * DIT_HEAD_DIM, 2);
    gpu::Buf b_caout = alloc((size_t)max_rows * D, 4);
    gpu::Buf b_caouti = alloc((size_t)max_rows * D, 1);
    gpu::Buf b_caouts = alloc((size_t)max_rows, 4);
    gpu::Buf b_x12 = alloc((size_t)max_rows * DIT_HIDDEN12, 4);
    gpu::Buf b_hq = alloc((size_t)max_rows * DIT_HIDDEN, 1);
    gpu::Buf b_hs = alloc((size_t)max_rows, 4);
    gpu::Buf b_xmod = alloc((size_t)max_rows * D, 4);
    gpu::Buf b_ut = alloc((size_t)bmax * LAT_CH * side * side, 4);
    gpu::Buf b_zca = alloc((size_t)max_zrows * D, 4);
    gpu::Buf b_zcai = alloc((size_t)max_zrows * D, 1);
    gpu::Buf b_zcas = alloc((size_t)max_zrows, 4);

    memcpy(b_lq.p, lq_latent, sizeof(float) * lat_elems);
    memcpy(b_z.p, z_latent, sizeof(float) * lat_elems);

    float* x = b_x.as<float>();
    int8_t* xq = b_xq.as<int8_t>();
    float* xs = b_xs.as<float>();
    float* qkvbuf = b_qkv.as<float>();
    float* attn = b_attn.as<float>();
    int8_t* attnq = b_attni.as<int8_t>();
    float* attns = b_attns.as<float>();
    float* caq = b_caq.as<float>();
    int8_t* caqi = b_caqi.as<int8_t>();
    float* caqs = b_caqs.as<float>();
    float* cakv = b_cakv.as<float>();
    float* caout = b_caout.as<float>();
    int8_t* caoutq = b_caouti.as<int8_t>();
    float* caouts = b_caouts.as<float>();
    float* x12 = b_x12.as<float>();
    int8_t* hq = b_hq.as<int8_t>();
    float* hs = b_hs.as<float>();
    float* xmod = b_xmod.as<float>();
    float* ut = b_ut.as<float>();
    float* zca_g = b_zca.as<float>();
    int8_t* zcai_g = b_zcai.as<int8_t>();
    float* zcas_g = b_zcas.as<float>();

    const void* xe_w = weights.ptr("dit.x_embedder.proj.weight");
    const void* xe_b = weights.ptr("dit.x_embedder.proj.bias");
    const void* fl_w = weights.ptr("dit.final_layer.linear.weight");
    const void* fl_b = weights.ptr("dit.final_layer.linear.bias");
    const bool explicit_q = (z_ca_q != nullptr && z_ca_scale != nullptr);

    std::vector<float> u_acc((size_t)LAT_CH * lh * lw, 0.0f);
    std::vector<float> w_acc((size_t)lh * lw, 0.0f);
    std::vector<float> gauss;
    gaussian_weights(side, gauss);

    const size_t tile_lat = (size_t)Z_CA_TOKENS * D;

    for (int start = 0; start < ntiles; start += bmax) {
        const int B = std::min(bmax, ntiles - start);
        const int rows = B * TOK;
        const int zrows = B * Z_CA_TOKENS;

        int32_t* rects = b_rects.as<int32_t>();
        for (int i = 0; i < B; ++i) {
            rects[i * 4 + 0] = tile_coords[(size_t)(start + i)].second * 8;
            rects[i * 4 + 1] = tile_coords[(size_t)(start + i)].first * 8;
            rects[i * 4 + 2] = side;
            rects[i * 4 + 3] = side;
            if (!(z_ca_q && z_ca_scale)) {
                memcpy(zca_g + (size_t)i * tile_lat, z_ca + (size_t)(start + i) * tile_lat,
                       sizeof(float) * tile_lat);
            }
            if (z_ca_q && z_ca_scale) {
                memcpy(zcai_g + (size_t)i * tile_lat, z_ca_q + (size_t)(start + i) * tile_lat,
                       sizeof(int8_t) * tile_lat);
                memcpy(zcas_g + (size_t)i * Z_CA_TOKENS,
                       z_ca_scale + (size_t)(start + i) * Z_CA_TOKENS,
                       sizeof(float) * (size_t)Z_CA_TOKENS);
            }
        }

        dev.begin();

        {
            KDitXEmbed p{};
            p.batch = B;
            p.tokens = TOK;
            p.dim = D;
            p.patch = 2;
            p.in_ch = LAT_CH;
            p.grid = grid;
            p.lat_w = lw;
            p.lat_h = lh;
            x_embed(dev, p, b_lq.p, b_z.p, b_rects.p, xe_w, xe_b, x);
        }
        if (!explicit_q) {
            // z_ca was handed over as f32: quantize this batch's rows once
            quantize_i8(dev, zrows, D, zca_g, zcai_g, zcas_g);
        }

        for (int b = 0; b < DIT_BLOCKS; ++b) {
            const std::string base = "dit.blocks." + std::to_string(b);
            const std::string qkv_name = base + ".attn.qkv.weight";
            const std::string proj_name = base + ".attn.proj.weight";
            const std::string caq_name = base + ".cross_attn.q_linear.weight";
            const std::string cakv_name = base + ".cross_attn.kv_linear.weight";
            const std::string caproj_name = base + ".cross_attn.proj.weight";
            const std::string w12_name = base + ".mlp.w12.weight";
            const std::string w3_name = base + ".mlp.w3.weight";

            const float* f0_msa = block_mod(b, 0);
            const float* f1_msa = block_mod(b, 1);
            const float* gate_msa = block_mod(b, 2);
            const float* f0_mlp = block_mod(b, 3);
            const float* f1_mlp = block_mod(b, 4);
            const float* gate_mlp = block_mod(b, 5);

            // --- self attention ---
            rms_mul_add_quant(dev, rows, D, 1e-6f, x, f0_msa, f1_msa, xq, xs);
            gemm_i8(dev, D, 3 * D, rows, xq, xs, wmat_i8(weights, qkv_name),
                    wscale(weights, qkv_name), weights.ptr(base + ".attn.qkv.bias"), nullptr,
                    nullptr, qkvbuf, TOK);
            qkv_prep(dev, TOK, DIT_HEADS, B, "kernel_vosr_qkv_prep_f16", qkvbuf, nullptr,
                     weights.ptr(base + ".attn.q_norm.weight"),
                     weights.ptr(base + ".attn.k_norm.weight"), rope_cos, rope_sin, b_q.p,
                     b_k.p, b_v.p, true);
            flash_attn(dev, TOK, TOK, DIT_HEADS, B, b_q.p, b_k.p, b_v.p, attn);
            quantize_i8(dev, rows, D, attn, attnq, attns);
            gemm_i8(dev, D, D, rows, attnq, attns, wmat_i8(weights, proj_name),
                    wscale(weights, proj_name), weights.ptr(base + ".attn.proj.bias"), gate_msa,
                    x, x, TOK);

            // --- cross attention against z_ca ---
            quantize_i8(dev, rows, D, x, caqi, caqs);
            gemm_i8(dev, D, D, rows, caqi, caqs, wmat_i8(weights, caq_name),
                    wscale(weights, caq_name), weights.ptr(base + ".cross_attn.q_linear.bias"),
                    nullptr, nullptr, caq, TOK);
            gemm_i8(dev, D, 2 * D, zrows, zcai_g, zcas_g, wmat_i8(weights, cakv_name),
                    wscale(weights, cakv_name), weights.ptr(base + ".cross_attn.kv_linear.bias"),
                    nullptr, nullptr, cakv, Z_CA_TOKENS);
            qkv_prep(dev, Z_CA_TOKENS, DIT_HEADS, B, "kernel_vosr_ca_qkv_prep_f16", caq, cakv,
                     weights.ptr(base + ".cross_attn.q_norm.weight"),
                     weights.ptr(base + ".cross_attn.k_norm.weight"), nullptr, nullptr, b_caq2.p,
                     b_cak.p, b_cav.p, false);
            flash_attn(dev, TOK, Z_CA_TOKENS, DIT_HEADS, B, b_caq2.p, b_cak.p, b_cav.p, caout);
            quantize_i8(dev, rows, D, caout, caoutq, caouts);
            gemm_i8(dev, D, D, rows, caoutq, caouts, wmat_i8(weights, caproj_name),
                    wscale(weights, caproj_name), weights.ptr(base + ".cross_attn.proj.bias"),
                    nullptr, x, x, TOK);

            // --- SwiGLU mlp ---
            rms_mul_add_quant(dev, rows, D, 1e-6f, x, f0_mlp, f1_mlp, xq, xs);
            gemm_i8(dev, D, DIT_HIDDEN12, rows, xq, xs, wmat_i8(weights, w12_name),
                    wscale(weights, w12_name), weights.ptr(base + ".mlp.w12.bias"), nullptr,
                    nullptr, x12, TOK);
            swiglu_quant(dev, rows, DIT_HIDDEN12, x12, hq, hs);
            gemm_i8(dev, DIT_HIDDEN, D, rows, hq, hs, wmat_i8(weights, w3_name),
                    wscale(weights, w3_name), weights.ptr(base + ".mlp.w3.bias"), gate_mlp, x, x,
                    TOK);
        }

        rms_mul_add_f32(dev, rows, D, 1e-6f, x, final_f0, final_f1, xmod);
        {
            KDitFinalUnpatch p{};
            p.batch = B;
            p.tokens = TOK;
            p.dim = D;
            p.channels = LAT_CH;
            p.patch = 2;
            p.grid = grid;
            p.pad0 = p.pad1 = 0;
            final_unpatchify(dev, p, xmod, fl_w, fl_b, ut);
        }
        dev.commit();

        for (int i = 0; i < B; ++i) {
            const int hi = tile_coords[(size_t)(start + i)].first;
            const int wi = tile_coords[(size_t)(start + i)].second;
            for (int c = 0; c < LAT_CH; ++c) {
                const float* src = ut + ((size_t)i * LAT_CH + c) * side * side;
                float* dst = u_acc.data() + ((size_t)c * lh + hi) * lw + wi;
                for (int y = 0; y < side; ++y) {
                    const float* srow = src + (size_t)y * side;
                    const float* grow = gauss.data() + (size_t)y * side;
                    float* drow = dst + (size_t)y * lw;
                    for (int x = 0; x < side; ++x) drow[x] += srow[x] * grow[x];
                }
            }
            float* dst = w_acc.data() + (size_t)hi * lw + wi;
            for (int y = 0; y < side; ++y) {
                const float* grow = gauss.data() + (size_t)y * side;
                float* drow = dst + (size_t)y * lw;
                for (int x = 0; x < side; ++x) drow[x] += grow[x];
            }
        }
    }

    for (size_t i = 0; i < (size_t)lh * lw; ++i) w_acc[i] = 1.0f / w_acc[i];
    for (int c = 0; c < LAT_CH; ++c) {
        const float* a = u_acc.data() + (size_t)c * lh * lw;
        float* dst = out_u_blended + (size_t)c * lh * lw;
        for (size_t i = 0; i < (size_t)lh * lw; ++i) dst[i] = a[i] * w_acc[i];
    }

    for (gpu::Buf* b : {&b_lq, &b_z, &b_rects, &b_x, &b_xq, &b_xs, &b_qkv, &b_q, &b_k, &b_v,
                        &b_attn, &b_attni, &b_attns, &b_caq, &b_caqi, &b_caqs, &b_cakv,
                        &b_caq2, &b_cak, &b_cav, &b_caout, &b_caouti, &b_caouts, &b_x12, &b_hq,
                        &b_hs, &b_xmod, &b_ut, &b_zca, &b_zcai, &b_zcas, &mods_gpu, &fin_gpu,
                        &rope_cos_g, &rope_sin_g}) {
        if (b->ok()) dev.free_buf(*b);
    }
}

} // namespace vosr
