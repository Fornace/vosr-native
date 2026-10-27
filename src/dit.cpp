// ===========================================================================
// LightningDiT 1.4B (36 blocks, dim 1536, 24 heads) batched tiled step.
//
// Reference: /Users/ffrappo/works/reference/VOSR/models/lightningdit.py
//   x = x_embedder(cat([lq_latent, z], 1))            PatchEmbed(32ch, patch 2) -> 1024 tokens
//   c = t_embedder(t) ; c0 = t_block(c)                (SiLU + Linear -> 6 * 1536)
//   per block b:  shift/scale/gate = scale_shift_table[b] + c0.reshape(6, 1536)
//     x = x + gate_msa  * attn(modulate_adasin(norm1(x), shift_msa, scale_msa), rope)
//     x = x + cross_attn(x, z_ca)                      (q_linear / fused k+v linear)
//     x = x + gate_mlp  * mlp (modulate_adasin(norm2(x), shift_mlp, scale_mlp))
//   final_layer: shift, scale = adaLN_modulation(c).chunk(2)
//                x = linear(norm_final(x) * (1 + scale) + shift)
//   unpatchify -> (1, 16, 64, 64); tiles are Gaussian blended into the latent canvas.
//
// modulate_adasin(x, shift, scale) = x * (1 + scale) + shift, so the fused per-channel
// tensors are  f0 = norm_weight * (1 + scale),  f1 = shift.
//
// t_cur == 1.0 (single step inference) uses the packer precomputed t1_* tensors; any other t
// is built on the host from t_embedder / t_block / scale_shift_table / adaLN_modulation.
//
// Tile geometry: the shaders implement the 64-latent-pixel training tile only
// (32x32 patches = 1024 tokens), which is also required for the cross-attention kernel
// (it indexes q and kv rows with one token count).
//
// ===========================================================================
// SHADER ABI (shaders/dit_attn.metal + convrot_gemm.metal + vae_ops.metal)
// ---------------------------------------------------------------------------
// kernel_dit_x_embed        params KArgsDitXEmbed {rows, tokens_per_tile, side, latent_c,
//                             lh, lw, out_features, patch}
//   [1] lq f32 [16][lh][lw]  [2] z f32 [16][lh][lw]  [3] coords int2 [batch] = (hi, wi)
//   [4] x_embed_w f32 [out_features][128]  [5] x_embed_b f32 [out_features]
//   [6] dst f32 [rows][out_features]
//   grid (ceil(rows/32), 1, 1) threads (128, 1, 1)
// kernel_dit_final_unpatchify  params KArgsDitFinal {rows, k, channels, side, patch,
//                             tokens_per_tile, pad0, pad1}
//   [1] x f32 [rows][k]  [2] final_w f32 [64][k]  [3] final_b f32 [64]
//   [4] u_tiles f32 [batch][channels][side*patch][side*patch]
//   grid (ceil(rows/64), 1, 1) threads (128, 1, 1)
// kernel_rms_mul_add_quantize_i8_convrot   params KArgsConvRotQuant (row_stride 0)
//   [1] x f32 [rows][k] [2] f0 [k] [3] f1 [k] [4] q int8 [5] scale [rows]   grid (rows,1,1)/256
// kernel_rms_mul_add_f32                   same, [4] dst f32 [rows][k]       grid (rows,1,1)/256
// kernel_swiglu_quantize_i8_convrot        params {k = 4096, row_stride = 8192}
//   [1] x12 f32 [rows][8192] [2] q int8 [rows][4096] [3] scale [rows]     grid (rows,1,1)/256
// kernel_swiglu_f32                        same, [2] dst f32 [rows][4096]
// kernel_quantize_i8_convrot               [1] x [2] q [3] scale          grid (rows,1,1)/256
// kernel_mul_mm_i8_convrot_64x128          [1] weight [2] activation [3] act_scale
//   [4] weight_scale [5] bias [6] dst [7] gate [8] residual
//   grid (ceil(n/128), ceil(rows/64), 1) threads (128, 1, 1)
//   ..._f16out_64x128 is the same kernel with a half [1] dst (never with gate/residual)
// kernel_mul_mm_f16_64x128                 [1] weight f16 [n][k] [2] activation f32 [rows][k]
//   [3] bias [4] dst [5] gate [6] residual, same grid
//
// Weight precision selects the path: the dtype of `dit.blocks.0.attn.qkv.weight` is I8 for
// vosr2_w8a8_convrot (quantize activations, int8 GEMM with weight scales) and F16 for
// vosr2_fp16 (f32 activations straight into the FP16 tensor GEMM, no quantization).
// In the W8A8 path every non-residual activation buffer (qkvbuf / cross-attn q+KV / SwiGLU w12 /
// attention output) is half and the row kernel that consumes it is the `_f16in` variant; the
// residual stream `x` and the final layer stay f32.
// kernel_vosr_qkv_prep_f16 / kernel_vosr_ca_qkv_prep_f16   params KArgsQkvPrep
//   grid (tokens, ceil(heads/4), batch) threads (128, 1, 1); `_f16in` = half qkv / q / kv input
// kernel_flash_attn_nax_d64   params KArgsFlashAttn
//   grid (ceil(Sq/64), heads, batch) threads (128, 1, 1); `_f16out` = half dst
// kernel_gaussian_weights_2d / kernel_tile_accumulate / kernel_tile_normalize
//   (shaders/vae_ops.metal) Gaussian tile blending of u into the latent canvas.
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
constexpr int DIT_SIDE = 64;        // latent tile side supported by the shaders
constexpr int DIT_GRID = 32;        // patch grid per side
constexpr int DIT_TOKENS = 1024;    // DIT_GRID^2
constexpr int DIT_HIDDEN12 = 8192;  // SwiGLU w12 output width
constexpr int DIT_HIDDEN = 4096;    // SwiGLU inner width
constexpr int LAT_CH = 16;
constexpr int Z_TOKENS = 1024;      // z_ca tokens per tile (equals DIT_TOKENS)
constexpr float GAUSS_VAR = 0.01f;

struct KDitXEmbed {
    int32_t rows;
    int32_t tokens_per_tile;
    int32_t side;
    int32_t latent_c;
    int32_t lh;
    int32_t lw;
    int32_t out_features;
    int32_t patch;
};

struct KDitFinal {
    int32_t rows;
    int32_t k;
    int32_t channels;
    int32_t side;
    int32_t patch;
    int32_t tokens_per_tile;
    int32_t pad0;
    int32_t pad1;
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
// tensor helpers
// ---------------------------------------------------------------------------

const float* f32_tensor(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "F32") {
        fprintf(stderr, "dit: tensor '%s' must be F32 (got %s)\n", name.c_str(), t.dtype.c_str());
        abort();
    }
    return t.f32();
}

const void* wmat_i8(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "I8") {
        fprintf(stderr,
                "dit: tensor '%s' has dtype %s; the W8A8 path requires int8 weights (I8).\n"
                "     Re-pack the checkpoint, or point -c at vosr2_fp16 for the F16 path.\n",
                name.c_str(), t.dtype.c_str());
        abort();
    }
    return t.data;
}

const void* wmat_f16(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "F16") {
        fprintf(stderr, "dit: tensor '%s' has dtype %s; the FP16 path requires F16 weights.\n",
                name.c_str(), t.dtype.c_str());
        abort();
    }
    return t.data;
}

// I8 selects the W8A8 ConvRot path, F16 the FP16 path; anything else is a broken checkpoint.
bool is_i8(const SafetensorsFile& w, const std::string& name) {
    const std::string& dt = w.get(name).dtype;
    if (dt == "I8") return true;
    if (dt == "F16") return false;
    fprintf(stderr, "dit: tensor '%s' has unsupported dtype %s (want I8 or F16)\n",
            name.c_str(), dt.c_str());
    abort();
}

const void* wscale(const SafetensorsFile& w, const std::string& weight_name) {
    static const char* suffixes[] = {"_scale", ".scale", ".weight_scale"};
    for (const char* s : suffixes) {
        const std::string cand = weight_name + s;
        if (w.has(cand)) return w.get(cand).data;
    }
    fprintf(stderr, "dit: missing weight scale for '%s'\n", weight_name.c_str());
    abort();
}

// optional debug taps (VOSR_DUMP_DIR), read only after the command buffer completed
const char* dv_dump_dir() {
    const char* d = getenv("VOSR_DUMP_DIR");
    return (d && *d) ? d : nullptr;
}

void dv_dump(const char* name, const void* data, size_t count, size_t elem) {
    const char* dir = dv_dump_dir();
    if (!dir) return;
    const std::string path = std::string(dir) + "/" + name;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite(data, elem, count, f);
    fclose(f);
}

// Taps stay f32 whatever dtype the intermediate buffer has.
void dv_dump_act(const char* name, const void* data, size_t count, bool half_src) {
    if (!dv_dump_dir()) return;
    if (!half_src) {
        dv_dump(name, data, count, 4);
        return;
    }
    std::vector<float> tmp(count);
    const _Float16* h = reinterpret_cast<const _Float16*>(data);
    for (size_t i = 0; i < count; ++i) tmp[i] = (float)h[i];
    dv_dump(name, tmp.data(), count, 4);
}

// ---------------------------------------------------------------------------
// kernel launchers
// ---------------------------------------------------------------------------

void gemm_i8(gpu::Device& dev, int k, int n, int rows, const void* W, const void* A,
             const void* ascl, const void* Wscl, const void* bias, void* out, const void* gate,
             const void* residual, bool half_dst) {
    KArgsGemmI8ConvRot p{};
    p.k = k;
    p.n = n;
    p.rows = rows;
    p.has_bias = bias ? 1 : 0;
    p.has_gate = gate ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.gate_stride = 0;
    p.tokens_per_batch = DIT_TOKENS;
    // half_dst: the destination is a half activation buffer that only a row kernel reads back
    // (qkv, cross-attn q/kv, SwiGLU w12). The residual stream is always f32.
    const char* kern = half_dst ? "kernel_mul_mm_i8_convrot_f16out_64x128"
                                : "kernel_mul_mm_i8_convrot_64x128";
    dev.dispatch(kern, (uint32_t)((n + 127) / 128), (uint32_t)((rows + 63) / 64), 1, 128, 1, 1,
                 &p, sizeof(p), {W, A, ascl, Wscl, bias, out, gate, residual});
}

void rms_mul_add_quant(gpu::Device& dev, int rows, int k, float eps, const void* x, const void* f0,
                       const void* f1, void* q, void* scl) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = 0; // f0/f1 are single [k] vectors shared by every row
    p.eps = eps;
    dev.dispatch("kernel_rms_mul_add_quantize_i8_convrot",
                 (uint32_t)((rows + convrot_rows_per_tg(k) - 1) / convrot_rows_per_tg(k)), 1, 1,
                 256, 1, 1, &p, sizeof(p), {x, f0, f1, q, scl});
}

void rms_mul_add_f32(gpu::Device& dev, int rows, int k, float eps, const void* x, const void* f0,
                     const void* f1, void* out) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = 0;
    p.eps = eps;
    dev.dispatch("kernel_rms_mul_add_f32", (uint32_t)rows, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {x, f0, f1, out});
}

// FP16 weight GEMM: weight [n][k] f16, activation [rows][k] f32, both row major.
void gemm_f16(gpu::Device& dev, int k, int n, int rows, const void* W, const void* A,
              const void* bias, void* out, const void* gate, const void* residual) {
    KArgsGemmF16 p{};
    p.k = k;
    p.n = n;
    p.rows = rows;
    p.has_bias = bias ? 1 : 0;
    p.has_gate = gate ? 1 : 0;
    p.has_residual = residual ? 1 : 0;
    p.gate_stride = 0;
    p.tokens_per_batch = DIT_TOKENS;
    dev.dispatch("kernel_mul_mm_f16_64x128", (uint32_t)((n + 127) / 128),
                 (uint32_t)((rows + 63) / 64), 1, 128, 1, 1, &p, sizeof(p),
                 {W, A, bias, out, gate, residual});
}

void swiglu_quant(gpu::Device& dev, int rows, const void* x12, void* q, void* scl) {
    KArgsConvRotQuant p{};
    p.k = DIT_HIDDEN;
    p.rows = rows;
    p.row_stride = (uint32_t)DIT_HIDDEN12; // real row stride of the [rows][8192] input
    p.eps = 0.0f;
    dev.dispatch("kernel_swiglu_quantize_i8_convrot_f16in",
                 (uint32_t)((rows + convrot_rows_per_tg(DIT_HIDDEN) - 1) /
                            convrot_rows_per_tg(DIT_HIDDEN)),
                 1, 1, 256, 1, 1, &p, sizeof(p), {x12, q, scl});
}

// FP16 path: silu(x1) * x2 into f32 [rows][4096].
void swiglu_f32(gpu::Device& dev, int rows, const void* x12, void* out) {
    KArgsConvRotQuant p{};
    p.k = DIT_HIDDEN;
    p.rows = rows;
    p.row_stride = (uint32_t)DIT_HIDDEN12;
    p.eps = 0.0f;
    dev.dispatch("kernel_swiglu_f32", (uint32_t)rows, 1, 1, 256, 1, 1, &p, sizeof(p), {x12, out});
}

void quantize_i8(gpu::Device& dev, int rows, int k, const void* x, void* q, void* scl,
                 bool half_src) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = 0;
    p.eps = 0.0f;
    dev.dispatch(half_src ? "kernel_quantize_i8_convrot_f16in" : "kernel_quantize_i8_convrot",
                 (uint32_t)((rows + convrot_rows_per_tg(k) - 1) / convrot_rows_per_tg(k)), 1, 1,
                 256, 1, 1, &p, sizeof(p), {x, q, scl});
}

void x_embed(gpu::Device& dev, const KDitXEmbed& p, const void* lq, const void* z,
             const void* coords, const void* W, const void* b, void* out) {
    dev.dispatch("kernel_dit_x_embed", (uint32_t)((p.rows + 31) / 32), 1, 1, 128, 1, 1, &p,
                 sizeof(p), {lq, z, coords, W, b, out});
}

void final_unpatchify(gpu::Device& dev, const KDitFinal& p, const void* x, const void* W,
                      const void* b, void* u_tiles) {
    dev.dispatch("kernel_dit_final_unpatchify", (uint32_t)((p.rows + 63) / 64), 1, 1, 128, 1, 1,
                 &p, sizeof(p), {x, W, b, u_tiles});
}

// kernel_vosr_qkv_prep_f16 takes one packed qkv input (8 buffers),
// kernel_vosr_ca_qkv_prep_f16 takes separate q and kv inputs (7 buffers, no rope tables).
// The `_f16in` variant reads the half activations the W8A8 GEMM epilogue writes.
void qkv_prep_self(gpu::Device& dev, const KArgsQkvPrep& p, const void* qkv, const void* qn,
                   const void* kn, const void* cos_t, const void* sin_t, void* Q, void* K,
                   void* V, bool half_in) {
    dev.dispatch(half_in ? "kernel_vosr_qkv_prep_f16in" : "kernel_vosr_qkv_prep_f16",
                 (uint32_t)p.tokens, (uint32_t)((p.num_heads + 3) / 4), (uint32_t)p.batch, 128,
                 1, 1, &p, sizeof(p), {qkv, qn, kn, cos_t, sin_t, Q, K, V});
}

void qkv_prep_cross(gpu::Device& dev, const KArgsQkvPrep& p, const void* q, const void* kv,
                    const void* qn, const void* kn, void* Q, void* K, void* V, bool half_in) {
    dev.dispatch(half_in ? "kernel_vosr_ca_qkv_prep_f16in" : "kernel_vosr_ca_qkv_prep_f16",
                 (uint32_t)p.tokens, (uint32_t)((p.num_heads + 3) / 4), (uint32_t)p.batch, 128,
                 1, 1, &p, sizeof(p), {q, kv, qn, kn, Q, K, V});
}

void flash_attn(gpu::Device& dev, const KArgsFlashAttn& p, const void* Q, const void* K,
                const void* V, void* out, bool half_out) {
    dev.dispatch(half_out ? "kernel_flash_attn_nax_d64_f16out" : "kernel_flash_attn_nax_d64",
                 (uint32_t)((p.Sq + 63) / 64), (uint32_t)p.num_heads, (uint32_t)p.batch, 128, 1,
                 1, &p, sizeof(p), {Q, K, V, out});
}

void gauss2d(gpu::Device& dev, int C, int th, int tw, void* dst) {
    KGauss2d p{C, th, tw, 0, GAUSS_VAR, 0.0f};
    dev.dispatch("kernel_gaussian_weights_2d", (uint32_t)th, 1, 1, 256, 1, 1, &p, sizeof(p), {dst});
}

void tile_acc(gpu::Device& dev, int C, int H, int W, int th, int tw, int y0, int x0,
              const void* tile, const void* gw, void* acc, void* wacc) {
    KTileAcc p{C, H, W, th, tw, y0, x0, 0};
    dev.dispatch("kernel_tile_accumulate", (uint32_t)C, (uint32_t)th, 1, 128, 1, 1, &p, sizeof(p),
                 {tile, gw, acc, wacc});
}

void tile_norm(gpu::Device& dev, int C, int H, int W, const void* acc, const void* wacc,
               void* dst) {
    KTileNorm p{C, H, W, 0};
    dev.dispatch("kernel_tile_normalize", (uint32_t)C, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {acc, wacc, dst});
}

// ---------------------------------------------------------------------------
// t != 1.0 fallback: build the fused modulation tensors on the host
//   layout [block][6][DIT_DIM] = f0_msa, f1_msa, gate_msa, f0_mlp, f1_mlp, gate_mlp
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
    if (lt_size != DIT_SIDE) {
        fprintf(stderr, "dit: tile side %d is not supported; the DiT kernels implement the %d "
                        "latent pixel training tile\n", lt_size, DIT_SIDE);
        abort();
    }
    const int bmax = std::max(1, batch_tiles);
    const int D = DIT_DIM;
    const int TOK = DIT_TOKENS;
    const int rows_max = bmax * TOK;
    const bool dit_i8 = is_i8(weights, "dit.blocks.0.attn.qkv.weight");
    const bool explicit_q = (z_ca_q != nullptr && z_ca_scale != nullptr);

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

    // Every per-block weight, bias, scale, norm and modulation pointer, resolved once: the
    // batch loop below re-enters the block loop for every batch (and for every diffusion
    // step), and a tensor lookup is a string hash on the safetensors index.
    struct BlockPtrs {
        const void* qkv_w; const void* qkv_ws; const void* qkv_b;
        const void* proj_w; const void* proj_ws; const void* proj_b;
        const void* caq_w; const void* caq_ws; const void* caq_b;
        const void* cakv_w; const void* cakv_ws; const void* cakv_b;
        const void* caproj_w; const void* caproj_ws; const void* caproj_b;
        const void* w12_w; const void* w12_ws; const void* w12_b;
        const void* w3_w; const void* w3_ws; const void* w3_b;
        const void* q_norm; const void* k_norm;
        const void* caq_norm; const void* cak_norm;
        const float* f0_msa; const float* f1_msa; const float* gate_msa;
        const float* f0_mlp; const float* f1_mlp; const float* gate_mlp;
    };
    std::vector<BlockPtrs> bp((size_t)DIT_BLOCKS);
    for (int b = 0; b < DIT_BLOCKS; ++b) {
        const std::string base = "dit.blocks." + std::to_string(b);
        BlockPtrs& e = bp[(size_t)b];
        e.qkv_w = dit_i8 ? wmat_i8(weights, base + ".attn.qkv.weight")
                            : wmat_f16(weights, base + ".attn.qkv.weight");
        e.qkv_ws = dit_i8 ? wscale(weights, base + ".attn.qkv.weight") : nullptr;
        e.qkv_b = weights.get(base + ".attn.qkv.bias").data;
        e.proj_w = dit_i8 ? wmat_i8(weights, base + ".attn.proj.weight")
                            : wmat_f16(weights, base + ".attn.proj.weight");
        e.proj_ws = dit_i8 ? wscale(weights, base + ".attn.proj.weight") : nullptr;
        e.proj_b = weights.get(base + ".attn.proj.bias").data;
        e.caq_w = dit_i8 ? wmat_i8(weights, base + ".cross_attn.q_linear.weight")
                            : wmat_f16(weights, base + ".cross_attn.q_linear.weight");
        e.caq_ws = dit_i8 ? wscale(weights, base + ".cross_attn.q_linear.weight") : nullptr;
        e.caq_b = weights.get(base + ".cross_attn.q_linear.bias").data;
        e.cakv_w = dit_i8 ? wmat_i8(weights, base + ".cross_attn.kv_linear.weight")
                            : wmat_f16(weights, base + ".cross_attn.kv_linear.weight");
        e.cakv_ws = dit_i8 ? wscale(weights, base + ".cross_attn.kv_linear.weight") : nullptr;
        e.cakv_b = weights.get(base + ".cross_attn.kv_linear.bias").data;
        e.caproj_w = dit_i8 ? wmat_i8(weights, base + ".cross_attn.proj.weight")
                            : wmat_f16(weights, base + ".cross_attn.proj.weight");
        e.caproj_ws = dit_i8 ? wscale(weights, base + ".cross_attn.proj.weight") : nullptr;
        e.caproj_b = weights.get(base + ".cross_attn.proj.bias").data;
        e.w12_w = dit_i8 ? wmat_i8(weights, base + ".mlp.w12.weight")
                            : wmat_f16(weights, base + ".mlp.w12.weight");
        e.w12_ws = dit_i8 ? wscale(weights, base + ".mlp.w12.weight") : nullptr;
        e.w12_b = weights.get(base + ".mlp.w12.bias").data;
        e.w3_w = dit_i8 ? wmat_i8(weights, base + ".mlp.w3.weight")
                            : wmat_f16(weights, base + ".mlp.w3.weight");
        e.w3_ws = dit_i8 ? wscale(weights, base + ".mlp.w3.weight") : nullptr;
        e.w3_b = weights.get(base + ".mlp.w3.bias").data;
        e.q_norm = weights.get(base + ".attn.q_norm.weight").data;
        e.k_norm = weights.get(base + ".attn.k_norm.weight").data;
        e.caq_norm = weights.get(base + ".cross_attn.q_norm.weight").data;
        e.cak_norm = weights.get(base + ".cross_attn.k_norm.weight").data;
        e.f0_msa = block_mod(b, 0);
        e.f1_msa = block_mod(b, 1);
        e.gate_msa = block_mod(b, 2);
        e.f0_mlp = block_mod(b, 3);
        e.f1_mlp = block_mod(b, 4);
        e.gate_mlp = block_mod(b, 5);
    }
    const float* final_f0 =
        fin_gpu.ok() ? fin_gpu.as<float>() : f32_tensor(weights, "dit.final_layer.t1_f0");
    const float* final_f1 =
        fin_gpu.ok() ? fin_gpu.as<float>() + D : f32_tensor(weights, "dit.final_layer.t1_f1");

    const void* rope_cos = f32_tensor(weights, "dit.feat_rope.cos");
    const void* rope_sin = f32_tensor(weights, "dit.feat_rope.sin");
    const void* xe_w = f32_tensor(weights, "dit.x_embedder.weight");
    const void* xe_b = f32_tensor(weights, "dit.x_embedder.bias");
    const void* fl_w = f32_tensor(weights, "dit.final_layer.linear.weight");
    const void* fl_b = f32_tensor(weights, "dit.final_layer.linear.bias");

    // ---- buffers ----
    // Non-residual activations (qkv, cross-attn q/kv, SwiGLU w12, attention output) are `half` in
    // the W8A8 path: each is written once and read once by a row kernel, and at B = 8 the f32
    // copies moved 1.2 GB per block. The residual stream `x` and the final layer stay f32.
    const size_t act_elem = dit_i8 ? 2 : 4;
    auto ensure = [&](gpu::Buf& b, size_t n_elems, size_t elem) -> gpu::Buf& {
        const size_t need = n_elems * elem;
        if (!b.ok() || b.bytes < need) {
            if (b.ok()) dev.free_buf(b);
            b = dev.alloc(need);
            if (!b.ok()) {
                fprintf(stderr, "dit: allocation of %zu bytes failed\n", need);
                abort();
            }
        }
        return b;
    };
    const size_t lat_elems = (size_t)LAT_CH * lh * lw;
    static gpu::Buf s_lq, s_z, s_coords, s_x, s_xq, s_xs, s_qkv, s_q, s_k, s_v;
    static gpu::Buf s_attn, s_x12, s_hq, s_hs, s_ut, s_zca, s_zcai, s_zcas, s_xmod;
    static gpu::Buf s_acc, s_wacc, s_gw, s_blend;

    gpu::Buf& b_lq = ensure(s_lq, lat_elems, 4);
    gpu::Buf& b_z = ensure(s_z, lat_elems, 4);
    gpu::Buf& b_coords = ensure(s_coords, (size_t)bmax * 2, 4);
    gpu::Buf& b_x = ensure(s_x, (size_t)rows_max * D, 4);
    gpu::Buf& b_xq = ensure(s_xq, (size_t)rows_max * D, 1);
    gpu::Buf& b_xs = ensure(s_xs, (size_t)rows_max, 4);
    gpu::Buf& b_qkv = ensure(s_qkv, (size_t)rows_max * 3 * D, act_elem);
    gpu::Buf& b_q = ensure(s_q, (size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf& b_k = ensure(s_k, (size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf& b_v = ensure(s_v, (size_t)bmax * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
    gpu::Buf& b_attn = ensure(s_attn, (size_t)rows_max * D, act_elem);
    gpu::Buf& b_x12 = ensure(s_x12, (size_t)rows_max * DIT_HIDDEN12, act_elem);
    // f32 stand-in for the final-layer input; only the W8A8 path needs it (attn is half there)
    gpu::Buf& b_xmod = dit_i8 ? ensure(s_xmod, (size_t)rows_max * D, 4) : s_xmod;
    gpu::Buf& b_hq = ensure(s_hq, (size_t)rows_max * DIT_HIDDEN, dit_i8 ? 1 : 4);
    gpu::Buf& b_hs = ensure(s_hs, (size_t)rows_max, 4);
    gpu::Buf& b_ut = ensure(s_ut, (size_t)bmax * LAT_CH * DIT_SIDE * DIT_SIDE, 4);
    gpu::Buf& b_zca = ensure(s_zca, (size_t)rows_max * D, 4);
    gpu::Buf& b_zcai = ensure(s_zcai, (size_t)rows_max * D, 1);
    gpu::Buf& b_zcas = ensure(s_zcas, (size_t)rows_max, 4);
    gpu::Buf& b_acc = ensure(s_acc, (size_t)LAT_CH * lh * lw, 4);
    gpu::Buf& b_wacc = ensure(s_wacc, (size_t)lh * lw, 4);
    gpu::Buf& b_gw = ensure(s_gw, (size_t)LAT_CH * DIT_SIDE * DIT_SIDE, 4);
    gpu::Buf& b_blend = ensure(s_blend, (size_t)LAT_CH * lh * lw, 4);

    gpu::Buf& b_caq2 = b_q;
    gpu::Buf& b_cak = b_k;
    gpu::Buf& b_cav = b_v;

    memset(b_acc.p, 0, (size_t)LAT_CH * lh * lw * 4);
    memset(b_wacc.p, 0, (size_t)lh * lw * 4);
    memcpy(b_lq.p, lq_latent, sizeof(float) * lat_elems);
    memcpy(b_z.p, z_latent, sizeof(float) * lat_elems);

    float* x = b_x.as<float>();
    int8_t* xq = b_xq.as<int8_t>();
    float* xs = b_xs.as<float>();
    // Intermediate activations: `void *` because the W8A8 path stores them as half and the FP16
    // path as f32; every launcher takes an untyped pointer.
    void* qkvbuf = b_qkv.p;
    int8_t* attnq = xq;
    float* attns = xs;
    void* caq = qkvbuf;
    int8_t* caqi = xq;
    float* caqs = xs;
    void* cakv = (char*)qkvbuf + (size_t)rows_max * D * act_elem;
    void* attn = b_attn.p;
    void* caout = attn;
    int8_t* caoutq = xq;
    float* caouts = xs;
    void* x12 = b_x12.p;
    int8_t* hq = b_hq.as<int8_t>();
    float* hqf = b_hq.as<float>(); // FP16 mode: SwiGLU writes f32, the GEMM reads f32
    float* hs = b_hs.as<float>();
    void* xmod = dit_i8 ? b_xmod.p : b_attn.p;
    void* xn = b_attn.p; // FP16 mode normalised activation; attn is free and f32 there
    float* ut = b_ut.as<float>();
    float* zca_g = b_zca.as<float>();
    int8_t* zcai_g = b_zcai.as<int8_t>();
    float* zcas_g = b_zcas.as<float>();
    gauss2d(dev, LAT_CH, DIT_SIDE, DIT_SIDE, b_gw.p);

    const size_t tile_lat = (size_t)Z_TOKENS * D;

    for (int start = 0; start < ntiles; start += bmax) {
        const int B = std::min(bmax, ntiles - start);
        const int rows = B * TOK;

        int32_t* coords = b_coords.as<int32_t>();
        for (int i = 0; i < B; ++i) {
            coords[i * 2 + 0] = tile_coords[(size_t)(start + i)].first;
            coords[i * 2 + 1] = tile_coords[(size_t)(start + i)].second;
        }
        // the batch window [start, start + B) is contiguous on both sides, so one copy
        if (explicit_q) {
            memcpy(zcai_g, z_ca_q + (size_t)start * tile_lat,
                   sizeof(int8_t) * tile_lat * (size_t)B);
            memcpy(zcas_g, z_ca_scale + (size_t)start * Z_TOKENS,
                   sizeof(float) * (size_t)Z_TOKENS * (size_t)B);
        } else {
            memcpy(zca_g, z_ca + (size_t)start * tile_lat, sizeof(float) * tile_lat * (size_t)B);
        }

        dev.begin();

        // ---- 1. patch embed of [lq, z] ----
        {
            KDitXEmbed p{};
            p.rows = rows;
            p.tokens_per_tile = TOK;
            p.side = DIT_GRID;
            p.latent_c = LAT_CH;
            p.lh = lh;
            p.lw = lw;
            p.out_features = D;
            p.patch = 2;
            x_embed(dev, p, b_lq.p, b_z.p, b_coords.p, xe_w, xe_b, x);
        }
        if (dit_i8 && !explicit_q) quantize_i8(dev, rows, D, zca_g, zcai_g, zcas_g, false);
        if (dv_dump_dir()) {
            dev.commit();
            dv_dump("dit_x_embed.bin", x, (size_t)rows * D, 4);
            dv_dump("dit_rope_cos.bin", rope_cos, 65536, 4);
            dv_dump("dit_rope_sin.bin", rope_sin, 65536, 4);
            dev.begin();
        }

        // ---- 2. 36 blocks ----
        for (int b = 0; b < DIT_BLOCKS; ++b) {
            const BlockPtrs& wb = bp[(size_t)b];
            const float* f0_msa = wb.f0_msa;
            const float* f1_msa = wb.f1_msa;
            const float* gate_msa = wb.gate_msa;
            const float* f0_mlp = wb.f0_mlp;
            const float* f1_mlp = wb.f1_mlp;
            const float* gate_mlp = wb.gate_mlp;

            // ---- self attention ----
            {
                const void* bias = wb.qkv_b;
                if (dit_i8) {
                    rms_mul_add_quant(dev, rows, D, 1e-6f, x, f0_msa, f1_msa, xq, xs);
                    gemm_i8(dev, D, 3 * D, rows, wb.qkv_w, xq, xs, wb.qkv_ws, bias, qkvbuf,
                            nullptr, nullptr, true);
                } else {
                    rms_mul_add_f32(dev, rows, D, 1e-6f, x, f0_msa, f1_msa, xn);
                    gemm_f16(dev, D, 3 * D, rows, wb.qkv_w, xn, bias, qkvbuf, nullptr, nullptr);
                }
            }
            KArgsQkvPrep qp{};
            qp.tokens = TOK;
            qp.num_heads = DIT_HEADS;
            qp.head_dim = DIT_HEAD_DIM;
            qp.batch = B;
            qp.use_qk_norm = 1;
            qp.use_rope = 1;
            qp.eps = 1e-6f;
            qp.pad0 = 0.0f;
            qkv_prep_self(dev, qp, qkvbuf, wb.q_norm, wb.k_norm, rope_cos, rope_sin, b_q.p,
                          b_k.p, b_v.p, dit_i8);
            if (b == 0 && dv_dump_dir()) {
                dev.commit();
                dv_dump_act("dit_b0_preqkv.bin", qkvbuf, (size_t)rows * 3 * D, dit_i8);
                dv_dump("dit_b0_preq.bin", b_q.p, (size_t)B * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
                dv_dump("dit_b0_qn.bin", wb.q_norm, 64, 4);
                dev.begin();
            }
            KArgsFlashAttn fa{};
            fa.Sq = TOK;
            fa.Sk = TOK;
            fa.num_heads = DIT_HEADS;
            fa.batch = B;
            fa.scale = 1.0f / std::sqrt((float)DIT_HEAD_DIM);
            fa.pad0 = fa.pad1 = fa.pad2 = 0;
            flash_attn(dev, fa, b_q.p, b_k.p, b_v.p, attn, dit_i8);
            {
                const void* bias = wb.proj_b;
                if (dit_i8) {
                    quantize_i8(dev, rows, D, attn, attnq, attns, true);
                    gemm_i8(dev, D, D, rows, wb.proj_w, attnq, attns, wb.proj_ws, bias, x,
                            gate_msa, x, false);
                } else {
                    gemm_f16(dev, D, D, rows, wb.proj_w, attn, bias, x, gate_msa, x);
                }
            }

            if (b == 0 && dv_dump_dir()) {
                dev.commit();
                dv_dump_act("dit_b0_qkv.bin", qkvbuf, (size_t)rows * 3 * D, dit_i8);
                dv_dump_act("dit_b0_attn.bin", attn, (size_t)rows * D, dit_i8);
                dv_dump("dit_b0_x1.bin", x, (size_t)rows * D, 4);
                dv_dump("dit_b0_q.bin", b_q.p, (size_t)B * DIT_HEADS * TOK * DIT_HEAD_DIM, 2);
                if (dit_i8) {
                    dv_dump("dit_b0_attnq.bin", attnq, (size_t)rows * D, 1);
                    dv_dump("dit_b0_attns.bin", attns, (size_t)rows, 4);
                }
                dev.begin();
            }
            // --- cross attention against z_ca ---
            {
                const void* q_bias = wb.caq_b;
                const void* kv_bias = wb.cakv_b;
                if (dit_i8) {
                    quantize_i8(dev, rows, D, x, caqi, caqs, false);
                    gemm_i8(dev, D, D, rows, wb.caq_w, caqi, caqs, wb.caq_ws, q_bias, caq,
                            nullptr, nullptr, true);
                    gemm_i8(dev, D, 2 * D, rows, wb.cakv_w, zcai_g, zcas_g, wb.cakv_ws, kv_bias,
                            cakv, nullptr, nullptr, true);
                } else {
                    gemm_f16(dev, D, D, rows, wb.caq_w, x, q_bias, caq, nullptr, nullptr);
                    gemm_f16(dev, D, 2 * D, rows, wb.cakv_w, zca_g, kv_bias, cakv, nullptr,
                             nullptr);
                }
            }
            KArgsQkvPrep cap{};
            cap.tokens = TOK;
            cap.num_heads = DIT_HEADS;
            cap.head_dim = DIT_HEAD_DIM;
            cap.batch = B;
            cap.use_qk_norm = 1;
            cap.use_rope = 0;
            cap.eps = 1e-6f;
            cap.pad0 = 0.0f;
            qkv_prep_cross(dev, cap, caq, cakv, wb.caq_norm, wb.cak_norm, b_caq2.p, b_cak.p,
                           b_cav.p, dit_i8);
            flash_attn(dev, fa, b_caq2.p, b_cak.p, b_cav.p, caout, dit_i8);
            {
                const void* bias = wb.caproj_b;
                if (dit_i8) {
                    quantize_i8(dev, rows, D, caout, caoutq, caouts, true);
                    gemm_i8(dev, D, D, rows, wb.caproj_w, caoutq, caouts, wb.caproj_ws, bias, x,
                            nullptr, x, false);
                } else {
                    gemm_f16(dev, D, D, rows, wb.caproj_w, caout, bias, x, nullptr, x);
                }
            }

            if (b == 0 && dv_dump_dir()) {
                dev.commit();
                dv_dump("dit_b0_x2.bin", x, (size_t)rows * D, 4);
                dv_dump_act("dit_b0_caout.bin", caout, (size_t)rows * D, dit_i8);
                dev.begin();
            }
            // --- SwiGLU mlp ---
            {
                const void* w12_bias = wb.w12_b;
                const void* w3_bias = wb.w3_b;
                if (dit_i8) {
                    rms_mul_add_quant(dev, rows, D, 1e-6f, x, f0_mlp, f1_mlp, xq, xs);
                    gemm_i8(dev, D, DIT_HIDDEN12, rows, wb.w12_w, xq, xs, wb.w12_ws, w12_bias,
                            x12, nullptr, nullptr, true);
                    swiglu_quant(dev, rows, x12, hq, hs);
                    gemm_i8(dev, DIT_HIDDEN, D, rows, wb.w3_w, hq, hs, wb.w3_ws, w3_bias, x,
                            gate_mlp, x, false);
                } else {
                    rms_mul_add_f32(dev, rows, D, 1e-6f, x, f0_mlp, f1_mlp, xn);
                    gemm_f16(dev, D, DIT_HIDDEN12, rows, wb.w12_w, xn, w12_bias, x12, nullptr,
                             nullptr);
                    swiglu_f32(dev, rows, x12, hqf);
                    gemm_f16(dev, DIT_HIDDEN, D, rows, wb.w3_w, hqf, w3_bias, x, gate_mlp, x);
                }
            }
        }

        if (dv_dump_dir()) {
            dev.commit();
            dv_dump("dit_afterblk.bin", x, (size_t)rows * D, 4);
            dv_dump("dit_xmod.bin", x, (size_t)rows * D, 4);
            dev.begin();
        }
        // ---- 3. final layer + unpatchify ----
        rms_mul_add_f32(dev, rows, D, 1e-6f, x, final_f0, final_f1, xmod);
        {
            KDitFinal p{};
            p.rows = rows;
            p.k = D;
            p.channels = LAT_CH;
            p.side = DIT_GRID;
            p.patch = 2;
            p.tokens_per_tile = TOK;
            p.pad0 = p.pad1 = 0;
            final_unpatchify(dev, p, xmod, fl_w, fl_b, ut);
        }
        if (dv_dump_dir()) {
            dev.commit();
            dv_dump("dit_u_tiles.bin", ut, (size_t)B * LAT_CH * DIT_SIDE * DIT_SIDE, 4);
            dev.begin();
        }
        // ---- 4. Gaussian blend into the latent canvas ----
        for (int i = 0; i < B; ++i) {
            const int hi = tile_coords[(size_t)(start + i)].first;
            const int wi = tile_coords[(size_t)(start + i)].second;
            tile_acc(dev, LAT_CH, lh, lw, DIT_SIDE, DIT_SIDE, hi, wi,
                     ut + (size_t)i * LAT_CH * DIT_SIDE * DIT_SIDE, b_gw.p, b_acc.p, b_wacc.p);
        }
        dev.commit();
    }

    dev.begin();
    tile_norm(dev, LAT_CH, lh, lw, b_acc.p, b_wacc.p, b_blend.p);
    dev.commit();
    memcpy(out_u_blended, b_blend.p, sizeof(float) * (size_t)LAT_CH * lh * lw);

    for (gpu::Buf* b : {&mods_gpu, &fin_gpu}) {
        if (b->ok()) dev.free_buf(*b);
    }
}

} // namespace vosr
