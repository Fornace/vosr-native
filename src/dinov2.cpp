// ===========================================================================
// DINOv2-L/14 blocks 0..17 + dit.layer_norm + mlp_ca -> z_ca
//
// Reference: /Users/ffrappo/works/reference/VOSR/inference_vosr_onestep.py
//   raw = (0.5 * lq + 0.5) * 255 ; x = raw / 255 = (lq + 1) / 2
//   x = F.interpolate(crop, 448, mode='bicubic').clip(0, 1)
//   x = Normalize(imagenet_mean, imagenet_std)(x)
//   z = blocks 17 output, cls stripped            (DINOv2-L has 24 blocks, block 17 is
//                                                  selected, so venc.norm is NOT applied)
// Reference: models/lightningdit.py LightningDiT.forward
//   z = layer_norm(z) ; z = mlp_ca(z)             (1024 -> 4608 -> 1536, tanh GELU)
//
// Per tile crop (latent space coords, lt_size = 64):
//   ph_s = hi * 8, pw_s = wi * 8
//   ph_e = min((hi + lt_size) * 8, H), pw_e = min((wi + lt_size) * 8, W)
// The crop is resized to 448x448, i.e. the whole crop (not a 1:1 window).
//
// Packed weights (scripts/export_vosr_weights.py fold_dino / fold_dit) already carry the
// foldings this stage relies on: norm1.bias -> qkv.bias, ls1.gamma -> proj rows,
// norm2.bias -> fc1.bias, ls2.gamma -> fc2 rows, layer_norm.bias -> mlp_ca.fc1.bias.
//
// ===========================================================================
// SHADER ABI (shaders/dit_attn.metal + convrot_gemm.metal)
// ---------------------------------------------------------------------------
// kernel_dino_crop_bicubic_norm    params KArgsDinoCrop {tiles, channels, in_h, in_w,
//                                     out_side, boundary_mode, pad0, pad1}
//   [1] lq_rgb f32 [3][in_h][in_w]   [2] bounds int4 [tiles] = (ph_s, pw_s, ph_e, pw_e)
//   [3] dino_crops f32 [tiles][3][448][448]
//   grid (tiles, 448, 1) threads (448, 1, 1)
// kernel_dino_patch_gather         params KArgsDinoPatch {tiles, patch_side, in_side,
//                                     tokens_side, dim, patch, pad0, pad1}
//   [1] dino_crops   [2] patches f32 [tiles*1024][3*14*14]
//   grid (tiles*1024, 1, 1) threads (128, 1, 1)
// kernel_dino_patch_embed         params KArgsDinoPatch
//   [1] patches [2] patch_embed_w f32 [dim][588] [3] patch_embed_b f32 [dim]
//   [4] pos_embed f32 [1025][dim]  [5] dst f32 [tiles*1025][dim]
//   grid (ceil(tiles*1024/64), ceil(dim/128), 1) threads (128, 1, 1)
// kernel_dino_cls_embed           params KArgsDinoPatch
//   [1] pos_embed [2] dst      grid (tiles, 1, 1) threads (256, 1, 1)
// kernel_strip_cls_token          params KArgsDinoPatch
//   [1] src [tiles*1025][dim]  [2] dst [tiles*1024][dim]
//   grid (tiles*1024, 1, 1) threads (128, 1, 1)
//
// Row kernels (grid ceil(rows / convrot_rows_per_tg(k)), threads (256, 1, 1)); KArgsConvRotQuant
//   has row_stride as a broadcast block for the norm tables (0 = one [k] vector) and as the tanh
//   flag for the GELU kernels. The `_f16in` variants read the half activation buffers the W8A8
//   GEMM epilogue writes:
// kernel_layernorm_mul_quantize_i8_convrot  [1] x [2] f0 [3] q [4] scale
// kernel_layernorm_mul_f32                  [1] x [2] f0 [3] dst
// kernel_gelu_quantize_i8_convrot           [1] x [2] q [3] scale
// kernel_gelu_f32                           [1] x [2] dst
// kernel_quantize_i8_convrot                [1] x [2] q [3] scale
//
// GEMMs (see shaders/convrot_gemm.metal, grid (ceil(n/128), ceil(rows/64), 1), threads 128):
//   kernel_mul_mm_i8_convrot_64x128  [1] weight i8 [n][k] [2] activation i8 [rows][k]
//       [3] act_scale [4] weight_scale [5] bias [6] dst [7] gate [8] residual
//       ..._f16out_64x128 is the same kernel with a half [1] dst (never with gate/residual)
//   kernel_mul_mm_f16_64x128         [1] weight f16 [n][k] [2] activation f32 [rows][k]
//       [3] bias [4] dst [5] gate [6] residual
//
// kernel_vosr_qkv_prep_f16        params KArgsQkvPrep
//   [1] qkv f32 (or half: `_f16in`) [batch*tokens][3*dim] [2] q_norm [3] k_norm [4] rope_cos
//   [5] rope_sin [6] Q f16 [batch*heads][tokens][64] [7] K [8] V
//   grid (tokens, ceil(heads/4), batch) threads (128, 1, 1)
// kernel_flash_attn_nax_d64       params KArgsFlashAttn
//   [1] Q [2] K [3] V [4] dst f32 (or half: `_f16out`) [batch*Sq][heads*64]
//   grid (ceil(Sq/64), heads, batch) threads (128, 1, 1)
// ===========================================================================

#include "vosr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vosr {
namespace {

constexpr int DINO_SIZE = 448;
constexpr int DINO_PATCH = 14;
constexpr int DINO_TOKENS_SIDE = DINO_SIZE / DINO_PATCH;      // 32
constexpr int DINO_PATCHES = DINO_TOKENS_SIDE * DINO_TOKENS_SIDE; // 1024
constexpr int DINO_TOKENS = DINO_PATCHES + 1;                 // 1025 (CLS first)
constexpr int DINO_DIM = 1024;
constexpr int DINO_HEADS = 16;
constexpr int DINO_HEAD_DIM = 64;
constexpr int DINO_BLOCKS = 18;
constexpr int DINO_FFN = 4096;
constexpr int DIT_DIM = 1536;
constexpr int MLP_CA_HIDDEN = 4608;
constexpr int Z_TOKENS = 1024;   // z_ca tokens per tile
constexpr int Z_DIM = 1024;      // z_ca hidden width

struct KDinoPatch {
    int32_t tiles;
    int32_t patch_side;
    int32_t in_side;
    int32_t tokens_side;
    int32_t dim;
    int32_t patch;
    int32_t pad0;
    int32_t pad1;
};

struct KDinoCrop {
    int32_t tiles;
    int32_t channels;
    int32_t in_h;
    int32_t in_w;
    int32_t out_side;
    int32_t boundary_mode;
    int32_t pad0;
    int32_t pad1;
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

const void* wscale(const SafetensorsFile& w, const std::string& weight_name) {
    static const char* suffixes[] = {"_scale", ".scale", ".weight_scale"};
    for (const char* s : suffixes) {
        const std::string cand = weight_name + s;
        if (w.has(cand)) return w.get(cand).data;
    }
    std::string stem = weight_name;
    const std::string tail = ".weight";
    if (stem.size() > tail.size() &&
        stem.compare(stem.size() - tail.size(), tail.size(), tail) == 0) {
        stem = stem.substr(0, stem.size() - tail.size());
        for (const char* s : suffixes) {
            const std::string cand = stem + s;
            if (w.has(cand)) return w.get(cand).data;
        }
    }
    fprintf(stderr, "dinov2: missing weight scale for '%s'\n", weight_name.c_str());
    abort();
}

const float* f32_tensor(const SafetensorsFile& w, const std::string& name) {
    const TensorView& t = w.get(name);
    if (t.dtype != "F32") {
        fprintf(stderr, "dinov2: tensor '%s' must be F32 (got %s)\n", name.c_str(),
                t.dtype.c_str());
        abort();
    }
    return t.f32();
}


// Optional debug taps (VOSR_DUMP_DIR): intermediate tensors for parity comparisons with
// build/test_ref. Written after the batch's command buffer has completed.
const char* dev_dump_dir() {
    const char* d = getenv("VOSR_DUMP_DIR");
    return (d && *d) ? d : nullptr;
}

bool dev_dump_enabled() { return dev_dump_dir() != nullptr; }

void dump_tap(gpu::Device& dev, const char* name, const void* data, size_t count, size_t elem) {
    const char* dir = dev_dump_dir();
    if (!dir) return;
    (void)dev;
    std::string path = std::string(dir) + "/" + name;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "dinov2: cannot write tap '%s'\n", path.c_str());
        return;
    }
    fwrite(data, elem, count, f);
    fclose(f);
}

// Taps stay f32 whatever dtype the intermediate buffer has.
void dump_tap_act(gpu::Device& dev, const char* name, const void* data, size_t count,
                  bool half_src) {
    if (!dev_dump_dir()) return;
    if (!half_src) {
        dump_tap(dev, name, data, count, 4);
        return;
    }
    std::vector<float> tmp(count);
    const _Float16* h = reinterpret_cast<const _Float16*>(data);
    for (size_t i = 0; i < count; ++i) tmp[i] = (float)h[i];
    dump_tap(dev, name, tmp.data(), count, 4);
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
    p.tokens_per_batch = Z_DIM;
    // half_dst: the destination is a half activation buffer that only a row kernel reads back.
    // The residual stream is always f32.
    const char* kern = half_dst ? "kernel_mul_mm_i8_convrot_f16out_64x128"
                                : "kernel_mul_mm_i8_convrot_64x128";
    dev.dispatch(kern, (uint32_t)((n + 127) / 128), (uint32_t)((rows + 63) / 64), 1, 128, 1, 1,
                 &p, sizeof(p), {W, A, ascl, Wscl, bias, out, gate, residual});
}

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
    p.tokens_per_batch = Z_DIM;
    dev.dispatch("kernel_mul_mm_f16_64x128", (uint32_t)((n + 127) / 128),
                 (uint32_t)((rows + 63) / 64), 1, 128, 1, 1, &p, sizeof(p),
                 {W, A, bias, out, gate, residual});
}

void layernorm_f32(gpu::Device& dev, int rows, int k, float eps, const void* x, const void* f0,
                   void* out) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = 0;
    p.eps = eps;
    dev.dispatch("kernel_layernorm_mul_f32", (uint32_t)rows, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {x, f0, out});
}

void gelu_quant(gpu::Device& dev, int rows, int k, bool tanh_approx, const void* x, void* q,
                void* scl, bool half_src) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = tanh_approx ? 1u : 0u; // tanh flag, not a stride
    p.eps = 0.0f;
    dev.dispatch(half_src ? "kernel_gelu_quantize_i8_convrot_f16in"
                          : "kernel_gelu_quantize_i8_convrot",
                 (uint32_t)((rows + convrot_rows_per_tg(k) - 1) / convrot_rows_per_tg(k)), 1, 1,
                 256, 1, 1, &p, sizeof(p), {x, q, scl});
}

void gelu_f32(gpu::Device& dev, int rows, int k, bool tanh_approx, const void* x, void* out) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = tanh_approx ? 1u : 0u;
    p.eps = 0.0f;
    dev.dispatch("kernel_gelu_f32", (uint32_t)rows, 1, 1, 256, 1, 1, &p, sizeof(p), {x, out});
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

// Fused LayerNorm + ConvRot int8 (shaders/convrot_gemm.metal).
void layernorm_quant(gpu::Device& dev, int rows, int k, float eps, const void* x, const void* f0,
                     void* q, void* scl) {
    KArgsConvRotQuant p{};
    p.k = k;
    p.rows = rows;
    p.row_stride = 0;
    p.eps = eps;
    dev.dispatch("kernel_layernorm_mul_quantize_i8_convrot",
                 (uint32_t)((rows + convrot_rows_per_tg(k) - 1) / convrot_rows_per_tg(k)), 1, 1,
                 256, 1, 1, &p, sizeof(p), {x, f0, q, scl});
}

void crop_bicubic_norm(gpu::Device& dev, const KDinoCrop& p, const void* lq, const void* bounds,
                       void* crops) {
    dev.dispatch("kernel_dino_crop_bicubic_norm", (uint32_t)p.tiles, (uint32_t)p.out_side, 1,
                 448, 1, 1, &p, sizeof(p), {lq, bounds, crops});
}

void patch_gather(gpu::Device& dev, const KDinoPatch& p, const void* crops, void* patches) {
    dev.dispatch("kernel_dino_patch_gather", (uint32_t)(p.tiles * DINO_PATCHES), 1, 1, 128, 1, 1,
                 &p, sizeof(p), {crops, patches});
}

void patch_embed(gpu::Device& dev, const SafetensorsFile& w, const KDinoPatch& p,
                 const void* patches, const void* b, const void* pos, void* dst) {
    const int rows = p.tiles * DINO_PATCHES;
    const void* W = w.get("dino.patch_embed.weight").data;
    dev.dispatch("kernel_dino_patch_embed", (uint32_t)((rows + 63) / 64),
                 (uint32_t)((DINO_DIM + 127) / 128), 1, 128, 1, 1,
                 &p, sizeof(p), {patches, W, b, pos, dst});
}

void cls_embed(gpu::Device& dev, const KDinoPatch& p, const void* pos, void* dst) {
    dev.dispatch("kernel_dino_cls_embed", (uint32_t)p.tiles, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {pos, dst});
}

void strip_cls(gpu::Device& dev, const KDinoPatch& p, const void* src, void* dst) {
    dev.dispatch("kernel_strip_cls_token", (uint32_t)(p.tiles * DINO_PATCHES), 1, 1, 128, 1, 1,
                 &p, sizeof(p), {src, dst});
}

void qkv_prep(gpu::Device& dev, const KArgsQkvPrep& p, const void* qkv, const void* qn,
              const void* kn, const void* cos_t, const void* sin_t, void* Q, void* K, void* V,
              bool half_in) {
    dev.dispatch(half_in ? "kernel_vosr_qkv_prep_f16in" : "kernel_vosr_qkv_prep_f16",
                 (uint32_t)p.tokens, (uint32_t)((p.num_heads + 3) / 4), (uint32_t)p.batch, 128,
                 1, 1, &p, sizeof(p), {qkv, qn, kn, cos_t, sin_t, Q, K, V});
}

void flash_attn(gpu::Device& dev, const KArgsFlashAttn& p, const void* Q, const void* K,
                const void* V, void* out, bool half_out) {
    dev.dispatch(half_out ? "kernel_flash_attn_nax_d64_f16out" : "kernel_flash_attn_nax_d64",
                 (uint32_t)((p.Sq + 63) / 64), (uint32_t)p.num_heads, (uint32_t)p.batch, 128, 1,
                 1, &p, sizeof(p), {Q, K, V, out});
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
    const int rows_max = bmax * DINO_TOKENS;                 // 1025 per tile
    const int patches_max = bmax * DINO_PATCHES;             // 1024 per tile
    const int rp = ((rows_max + 63) / 64) * 64;               // GEMM row padding
    const int rcp = ((patches_max + 63) / 64) * 64;

    const bool dino_i8 = is_i8(weights, "dino.blocks.0.attn.qkv.weight");
    const bool ca_i8 = is_i8(weights, "dit.mlp_ca.fc1.weight");
    const bool want_q = out_z_ca_q != nullptr && out_z_ca_scale != nullptr;
    // Non-residual activations (qkv, attention output, fc1 output) are half in the W8A8 path:
    // each is written by one GEMM and read by one row kernel. `x` (the residual stream), the
    // mlp_ca output z_ca and the f32 taps stay f32.
    const size_t act_elem = dino_i8 ? 2 : 4;
    const size_t ca_elem = ca_i8 ? 2 : 4;

    auto ensure = [&](gpu::Buf& b, size_t n_elems, size_t elem) -> gpu::Buf& {
        const size_t need = n_elems * elem;
        if (!b.ok() || b.bytes < need) {
            if (b.ok()) dev.free_buf(b);
            b = dev.alloc(need);
            if (!b.ok()) {
                fprintf(stderr, "dinov2: allocation of %zu bytes failed\n", need);
                abort();
            }
        }
        return b;
    };
    static gpu::Buf s_lq, s_bounds, s_crops, s_patches, s_x, s_xn, s_xq, s_xs, s_qkv;
    static gpu::Buf s_q, s_k, s_v, s_attn, s_attnq, s_attns, s_ffn, s_ffnq, s_ffns;
    static gpu::Buf s_xc, s_xc2, s_m1, s_m1q, s_m1s, s_zca, s_zcaq, s_zcas;

    gpu::Buf& b_lq = ensure(s_lq, (size_t)3 * H * W, 4);
    memcpy(b_lq.p, lq_rgb, sizeof(float) * (size_t)3 * H * W);
    gpu::Buf& b_bounds = ensure(s_bounds, (size_t)bmax * 4, 4);
    gpu::Buf& b_crops = ensure(s_crops, (size_t)bmax * 3 * DINO_SIZE * DINO_SIZE, 4);
    gpu::Buf& b_patches = ensure(s_patches, (size_t)patches_max * 3 * DINO_PATCH * DINO_PATCH, 4);
    gpu::Buf& b_x = ensure(s_x, (size_t)rp * D, 4);
    gpu::Buf& b_xn = ensure(s_xn, (size_t)rp * D, 4);
    gpu::Buf& b_xq = ensure(s_xq, (size_t)rp * D, 1);
    gpu::Buf& b_xs = ensure(s_xs, (size_t)rp, 4);
    gpu::Buf& b_qkv = ensure(s_qkv, (size_t)rp * 3 * D, act_elem);
    gpu::Buf& b_q = ensure(s_q, (size_t)bmax * DINO_HEADS * DINO_TOKENS * DINO_HEAD_DIM, 2);
    gpu::Buf& b_k = ensure(s_k, (size_t)bmax * DINO_HEADS * DINO_TOKENS * DINO_HEAD_DIM, 2);
    gpu::Buf& b_v = ensure(s_v, (size_t)bmax * DINO_HEADS * DINO_TOKENS * DINO_HEAD_DIM, 2);
    gpu::Buf& b_attn = ensure(s_attn, (size_t)rp * D, act_elem);
    gpu::Buf& b_attnq = ensure(s_attnq, (size_t)rp * D, 1);
    gpu::Buf& b_attns = ensure(s_attns, (size_t)rp, 4);
    gpu::Buf& b_ffn = ensure(s_ffn, (size_t)rp * DINO_FFN, act_elem);
    gpu::Buf& b_ffnq = ensure(s_ffnq, (size_t)rp * DINO_FFN, 1);
    gpu::Buf& b_ffns = ensure(s_ffns, (size_t)rp, 4);
    gpu::Buf& b_xc = ensure(s_xc, (size_t)rcp * D, 4);
    gpu::Buf& b_xc2 = ensure(s_xc2, (size_t)rcp * D, 4);
    gpu::Buf& b_m1 = ensure(s_m1, (size_t)rcp * MLP_CA_HIDDEN, ca_elem);
    gpu::Buf& b_m1q = ensure(s_m1q, (size_t)rcp * MLP_CA_HIDDEN, 1);
    gpu::Buf& b_m1s = ensure(s_m1s, (size_t)rcp, 4);
    gpu::Buf& b_zca = ensure(s_zca, (size_t)rcp * DIT_DIM, 4);
    gpu::Buf& b_zcaq = ensure(s_zcaq, (size_t)rcp * DIT_DIM, 1);
    gpu::Buf& b_zcas = ensure(s_zcas, (size_t)rcp, 4);

    float* x = b_x.as<float>();
    float* xn = b_xn.as<float>();
    int8_t* xq = b_xq.as<int8_t>();
    float* xs = b_xs.as<float>();
    void* qkvbuf = b_qkv.p;
    void* attn = b_attn.p;
    int8_t* attnq = b_attnq.as<int8_t>();
    float* attns = b_attns.as<float>();
    void* ffn = b_ffn.p;
    int8_t* ffnq = b_ffnq.as<int8_t>();
    float* ffns = b_ffns.as<float>();
    float* xc = b_xc.as<float>();
    float* xc2 = b_xc2.as<float>();
    void* m1 = b_m1.p;
    int8_t* m1q = b_m1q.as<int8_t>();
    float* m1s = b_m1s.as<float>();
    float* zca = b_zca.as<float>();
    int8_t* zcaq = b_zcaq.as<int8_t>();
    float* zcas = b_zcas.as<float>();

    const void* pos_embed = f32_tensor(weights, "dino.pos_embed_448");
    const void* pe_b = f32_tensor(weights, "dino.patch_embed.bias");
    const void* lin_w = f32_tensor(weights, "dit.layer_norm.weight");

    for (int start = 0; start < ntiles; start += bmax) {
        const int B = std::min(bmax, ntiles - start);
        const int rows = B * DINO_TOKENS;
        const int rows_c = B * DINO_PATCHES;

        KDinoPatch kp{};
        kp.tiles = B;
        kp.patch_side = DINO_PATCH;
        kp.in_side = DINO_SIZE;
        kp.tokens_side = DINO_TOKENS_SIDE;
        kp.dim = D;
        kp.patch = DINO_PATCH;
        kp.pad0 = kp.pad1 = 0;

        KDinoCrop kc{};
        kc.tiles = B;
        kc.channels = 3;
        kc.in_h = H;
        kc.in_w = W;
        kc.out_side = DINO_SIZE;
        kc.boundary_mode = 0; // clamp taps to the crop edge (torch bicubic)
        kc.pad0 = kc.pad1 = 0;

        int32_t* bounds = b_bounds.as<int32_t>();
        for (int i = 0; i < B; ++i) {
            const int hi = tile_coords[(size_t)(start + i)].first;
            const int wi = tile_coords[(size_t)(start + i)].second;
            bounds[i * 4 + 0] = hi * 8;
            bounds[i * 4 + 1] = wi * 8;
            bounds[i * 4 + 2] = std::min((hi + lt_size) * 8, H);
            bounds[i * 4 + 3] = std::min((wi + lt_size) * 8, W);
        }

        dev.begin();
        // ---- 1. crop + normalize, patch embed ----
        crop_bicubic_norm(dev, kc, b_lq.p, b_bounds.p, b_crops.p);
        patch_gather(dev, kp, b_crops.p, b_patches.p);
        patch_embed(dev, weights, kp, b_patches.p, pe_b, pos_embed, x);
        cls_embed(dev, kp, pos_embed, x);
        const bool tap = dev_dump_enabled();
        // debug taps must be read after completion: close the encoder, copy, reopen it
        auto tap_dump = [&](const char* n, const void* ptr, size_t cnt, size_t elem) {
            if (!tap) return;
            dev.commit();
            dump_tap(dev, n, ptr, cnt, elem);
            dev.begin();
        };

        // ---- 2. 18 transformer blocks ----
        for (int blk = 0; blk < DINO_BLOCKS; ++blk) {
            const std::string base = "dino.blocks." + std::to_string(blk);
            const std::string qkv_name = base + ".attn.qkv.weight";
            const std::string proj_name = base + ".attn.proj.weight";
            const std::string fc1_name = base + ".mlp.fc1.weight";
            const std::string fc2_name = base + ".mlp.fc2.weight";
            const void* n1 = f32_tensor(weights, base + ".norm1.weight");
            const void* n2 = f32_tensor(weights, base + ".norm2.weight");

            // --- self attention ---
            if (dino_i8) {
                layernorm_quant(dev, rows, D, 1e-6f, x, n1, xq, xs);
                gemm_i8(dev, D, 3 * D, rows, weights.get(qkv_name).data, xq, xs,
                        wscale(weights, qkv_name), weights.get(base + ".attn.qkv.bias").data,
                        qkvbuf, nullptr, nullptr, true);
            } else {
                layernorm_f32(dev, rows, D, 1e-6f, x, n1, xn);
                gemm_f16(dev, D, 3 * D, rows, weights.get(qkv_name).data, xn,
                         weights.get(base + ".attn.qkv.bias").data, qkvbuf, nullptr, nullptr);
            }
            if (blk == 0) {
                tap_dump("dino_b0_ln1.bin", dino_i8 ? (const void*)xq : (const void*)xn,
                         (size_t)rows * D, dino_i8 ? 1 : 4);
                tap_dump("dino_b0_ln1s.bin", xs, (size_t)rows, 4);
                tap_dump("dino_embed.bin", x, (size_t)rows * D, 4);
            }
            KArgsQkvPrep qp{};
            qp.tokens = DINO_TOKENS;
            qp.num_heads = DINO_HEADS;
            qp.head_dim = DINO_HEAD_DIM;
            qp.batch = B;
            qp.use_qk_norm = 0;
            qp.use_rope = 0;
            qp.eps = 1e-6f;
            qp.pad0 = 0.0f;
            qkv_prep(dev, qp, qkvbuf, nullptr, nullptr, nullptr, nullptr, b_q.p, b_k.p, b_v.p,
                     dino_i8);
            KArgsFlashAttn fa{};
            fa.Sq = DINO_TOKENS;
            fa.Sk = DINO_TOKENS;
            fa.num_heads = DINO_HEADS;
            fa.batch = B;
            fa.scale = 1.0f / std::sqrt((float)DINO_HEAD_DIM);
            fa.pad0 = fa.pad1 = fa.pad2 = 0;
            if (blk == 0) {
                dump_tap_act(dev, "dino_b0_qkv.bin", qkvbuf, (size_t)rows * 3 * D, dino_i8);
            }
            flash_attn(dev, fa, b_q.p, b_k.p, b_v.p, attn, dino_i8);
            if (blk == 0) dump_tap_act(dev, "dino_b0_attn.bin", attn, (size_t)rows * D, dino_i8);
            if (dino_i8) {
                quantize_i8(dev, rows, D, attn, attnq, attns, true);
                if (blk == 0) {
                    tap_dump("dino_b0_attnq.bin", attnq, (size_t)rows * D, 1);
                    tap_dump("dino_b0_attns.bin", attns, (size_t)rows, 4);
                }
                gemm_i8(dev, D, D, rows, weights.get(proj_name).data, attnq, attns,
                        wscale(weights, proj_name), weights.get(base + ".attn.proj.bias").data,
                        x, nullptr, x, false);
            } else {
                gemm_f16(dev, D, D, rows, weights.get(proj_name).data, attn,
                         weights.get(base + ".attn.proj.bias").data, x, nullptr, x);
            }

            if (blk == 0) tap_dump("dino_b0_afterproj.bin", x, (size_t)rows * D, 4);
            char blkname[64];
            snprintf(blkname, sizeof(blkname), "dino_afterblk%02d.bin", blk);
            tap_dump(blkname, x, (size_t)rows * D, 4);
            // --- mlp (exact GELU) ---
            if (dino_i8) {
                layernorm_quant(dev, rows, D, 1e-6f, x, n2, xq, xs);
                gemm_i8(dev, D, DINO_FFN, rows, weights.get(fc1_name).data, xq, xs,
                        wscale(weights, fc1_name), weights.get(base + ".mlp.fc1.bias").data, ffn,
                        nullptr, nullptr, true);
                gelu_quant(dev, rows, DINO_FFN, false, ffn, ffnq, ffns, true);
                gemm_i8(dev, DINO_FFN, D, rows, weights.get(fc2_name).data, ffnq, ffns,
                        wscale(weights, fc2_name), weights.get(base + ".mlp.fc2.bias").data, x,
                        nullptr, x, false);
            } else {
                layernorm_f32(dev, rows, D, 1e-6f, x, n2, xn);
                gemm_f16(dev, D, DINO_FFN, rows, weights.get(fc1_name).data, xn,
                         weights.get(base + ".mlp.fc1.bias").data, ffn, nullptr, nullptr);
                gelu_f32(dev, rows, DINO_FFN, false, ffn, ffn);
                gemm_f16(dev, DINO_FFN, D, rows, weights.get(fc2_name).data, ffn,
                         weights.get(base + ".mlp.fc2.bias").data, x, nullptr, x);
            }
        }

        if (tap) {
            char nm[64];
            snprintf(nm, sizeof(nm), "dino_blk%02d.bin", DINO_BLOCKS - 1);
            tap_dump(nm, x, (size_t)rows * D, 4);
        }
        // ---- 3. strip CLS, dit.layer_norm (eps 1e-5, bias folded into mlp_ca.fc1.bias) ----
        // The W8A8 path needs the int8 activation anyway, so layer_norm and the ConvRot
        // quantizer run as one kernel and never write the f32 normalised copy.
        strip_cls(dev, kp, x, xc);

        // ---- 4. mlp_ca: 1024 -> 4608 (tanh GELU) -> 1536 ----
        const std::string fc1_name = "dit.mlp_ca.fc1.weight";
        const std::string fc2_name = "dit.mlp_ca.fc2.weight";
        if (ca_i8) {
            layernorm_quant(dev, rows_c, Z_DIM, 1e-5f, xc, lin_w, m1q, m1s);
            gemm_i8(dev, Z_DIM, MLP_CA_HIDDEN, rows_c, weights.get(fc1_name).data, m1q, m1s,
                    wscale(weights, fc1_name), weights.get("dit.mlp_ca.fc1.bias").data, m1, nullptr,
                    nullptr, true);
            gelu_quant(dev, rows_c, MLP_CA_HIDDEN, true, m1, m1q, m1s, true);
            gemm_i8(dev, MLP_CA_HIDDEN, DIT_DIM, rows_c, weights.get(fc2_name).data, m1q, m1s,
                    wscale(weights, fc2_name), weights.get("dit.mlp_ca.fc2.bias").data, zca,
                    nullptr, nullptr, false);
        } else {
            layernorm_f32(dev, rows_c, Z_DIM, 1e-5f, xc, lin_w, xc2);
            gemm_f16(dev, Z_DIM, MLP_CA_HIDDEN, rows_c, weights.get(fc1_name).data, xc2,
                     weights.get("dit.mlp_ca.fc1.bias").data, m1, nullptr, nullptr);
            gelu_f32(dev, rows_c, MLP_CA_HIDDEN, true, m1, m1);
            gemm_f16(dev, MLP_CA_HIDDEN, DIT_DIM, rows_c, weights.get(fc2_name).data, m1,
                     weights.get("dit.mlp_ca.fc2.bias").data, zca, nullptr, nullptr);
        }
        if (want_q) quantize_i8(dev, rows_c, DIT_DIM, zca, zcaq, zcas, false);
        dev.commit();

        // ---- 5. optional debug taps (valid only after the command buffer completed) ----
        if (dev_dump_enabled()) {
            dump_tap(dev, "dino_input_448.bin", b_crops.p, (size_t)B * 3 * DINO_SIZE * DINO_SIZE, 4);
            dump_tap(dev, "dino_layer17.bin", xc, (size_t)rows_c * D, 4);
        }

        // ---- 6. hand the batch results back ----
        const size_t tile_elems = (size_t)Z_TOKENS * DIT_DIM;
        memcpy(out_z_ca + (size_t)start * tile_elems, zca, sizeof(float) * (size_t)B * tile_elems);
        if (want_q) {
            memcpy(out_z_ca_q + (size_t)start * tile_elems, zcaq,
                   sizeof(int8_t) * (size_t)B * tile_elems);
            memcpy(out_z_ca_scale + (size_t)start * Z_TOKENS, zcas,
                   sizeof(float) * (size_t)B * Z_TOKENS);
        }
    }

    // keep DINOv2 workspace buffers persistent across runs
}

} // namespace vosr
