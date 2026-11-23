#pragma once
#include "gpu.h"
#include "safetensors.h"
#include <cstdint>
#include <string>
#include <vector>

namespace vosr {

// ============================================================================
// Shared Kernel Parameter Structs (mirrored in shaders/*.metal)
// ============================================================================

struct KArgsConvRotQuant {
    int32_t k;
    int32_t rows;
    uint32_t row_stride; // in floats (or halves)
    float eps;
};

// Kernel argument structs for the fused row kernels take `KArgsConvRotQuant`. Those kernels
// pack several token rows into one threadgroup (shaders/convrot_gemm.metal, `ConvRotLane`):
// 256 threads are 16 lane-groups of 16 values, one 256-value H256 block each, so a row of
// k values uses ceil(k/256) lane-groups and the rest of the threadgroup takes the next row.
// The dispatch grid is ceil(rows / convrot_rows_per_tg(k)), never `rows`.
inline constexpr int convrot_rows_per_tg(int k) {
    const int nb = (k + 255) / 256;
    return nb >= 16 ? 1 : 16 / nb;
}

struct KArgsGemmI8ConvRot {
    int32_t k;
    int32_t n;
    int32_t rows;
    int32_t has_bias;
    int32_t has_gate;
    int32_t has_residual;
    int32_t gate_stride; // 0 if gate is [1, n], n if gate is [B, n] with B = rows / 1024
    int32_t tokens_per_batch; // 1024
};

struct KArgsGemmF16 {
    int32_t k;
    int32_t n;
    int32_t rows;
    int32_t has_bias;
    int32_t has_gate;
    int32_t has_residual;
    int32_t gate_stride;
    int32_t tokens_per_batch;
};

struct KArgsQkvPrep {
    int32_t tokens;     // e.g. 1024 or 1025
    int32_t num_heads;  // 24 for DiT, 16 for DINOv2
    int32_t head_dim;   // 64
    int32_t batch;      // number of tiles in batch
    int32_t use_qk_norm;
    int32_t use_rope;
    float eps;
    float pad0;
};

struct KArgsFlashAttn {
    int32_t Sq;         // query tokens per tile (1024 or 1025)
    int32_t Sk;         // key tokens per tile (1024 or 1025)
    int32_t num_heads;  // 24 or 16
    int32_t batch;      // number of tiles in batch
    float scale;        // 1.0f / sqrt(64.0f) = 0.125f
    int32_t pad0, pad1, pad2;
};

struct KArgsVaeConv2d {
    int32_t IC;
    int32_t OC;
    int32_t IH;
    int32_t IW;
    int32_t OH;
    int32_t OW;
    int32_t KH;
    int32_t KW;
    int32_t stride;
    int32_t pad_top;
    int32_t pad_left;
    int32_t pad_bottom;
    int32_t pad_right;
    int32_t has_bias;
    int32_t has_residual;
    int32_t clamp_m1_p1;
    // Weight row stride in elements, 0 = IC.  A mem-block that runs at T = 1 has a zero past plane,
    // so its conv.0 reads only the first n_in input channels of a [OC][2 n_in] packed matrix: the
    // row stride stays 2 n_in and IC is the half that is actually multiplied.
    int32_t w_row;
    int32_t apply_relu;
    // Affine epilogue before the clamp, used by LightTAE's last conv ([-1,1] = 2 * [0,1] - 1).
    // 0 disables it, so every existing call site keeps its exact behaviour.
    float out_scale;
    float out_shift;
};

struct KArgsVaeNormPad {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t pad_top;
    int32_t pad_left;
    int32_t pad_bottom;
    int32_t pad_right;
    int32_t apply_silu;
};

// ============================================================================
// Workspace & Pipeline Context
// ============================================================================

// Tile overlap in pixels, DiT and VAE: 32 px (latent 4) gives 77 tiles at 5056x3392. It is the
// only tiling; there is no setting for another overlap.
constexpr int TILE_OVERLAP_PX = 32;
constexpr int VAE_TILE_OVERLAP_PX = 32;

struct VosrConfig {
    int upscale = 1;
    int tile_size = 512;       // pixel tile size for DiT (latent 64x64)
    int vae_tile_size = 512;   // pixel tile size for VAE (0 = untiled; 512 keeps tiles in M5 Max SLC)
    int batch_tiles = 8;       // number of tiles batched together in DINOv2 & DiT
    int infer_steps = 1;
    uint32_t seed = 42;
    bool wavelet_fix = true;
    bool even_tiles = false;   // if true, avoid near-duplicate tiny tail tiles
    std::string noise_file;    // optional raw float32 [1, 16, lh, lw] noise file for exact parity checks
    std::string dump_dir;      // optional directory to dump intermediate tensors for parity verification
};

struct VosrTimings {
    double load_ms = 0.0;
    double resize_ms = 0.0;
    double vae_encode_ms = 0.0;
    double dinov2_ms = 0.0;
    double dit_ms = 0.0;
    double vae_decode_ms = 0.0;
    double wavelet_ms = 0.0;
    double save_ms = 0.0;
    double total_gpu_ms = 0.0;
    double total_wall_ms = 0.0;
};

struct RunOptions {
    std::string weights_path;
    std::string metallib_path;
    std::vector<std::string> inputs;  // every input is paired with one output
    std::vector<std::string> outputs;
    bool warmup = false;
    VosrConfig cfg;
};

// Public in-process pipeline entry point implemented in src/pipeline.mm
int run_vosr(const RunOptions& opt, VosrTimings* timings);

// Monotonic milliseconds since the first call, shared by the pipeline and the C ABI.
double now_ms();

// Internal: one already-decoded planar RGB image (f32 [3][H0][W0], [0,1]) through the whole
// pipeline, with the same geometry, tiling and settings as run_vosr. `started_ms` is the call's
// entry timestamp (now_ms() semantics) so `resize_ms` covers everything before the GPU resize.
// Writes the restored 8-bit RGB pixels ([3][*result_h][*result_w], row-major) the pipeline would
// otherwise save. Returns 0 or a nonzero stage status; a nonzero return carries no pixels.
int run_image_core(gpu::Device& dev, const SafetensorsFile& weights, const float* src01,
                   int W0, int H0, const VosrConfig& cfg, const std::string& dump_dir,
                   double started_ms, std::vector<uint8_t>* out_rgb, int* result_w,
                   int* result_h, VosrTimings* timings);

// Stage entry points implemented in src/vae.cpp, src/dinov2.cpp, src/dit.cpp
void run_vae_encode_tiled(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* lq_rgb, int H, int W,
                          float* out_latent, int lh, int lw,
                          int vae_tile_size);

// The decoder never materialises the restored canvas. It walks the tile grid one row of tiles at
// a time, normalises that row's overlap-weighted accumulation into a band and hands the rows that
// no later tile can touch to `sink` as planar f32 [3][ny][W] in [-1,1] (GPU memory, row stride
// `band_rows`, valid only for the duration of the call).  `ctx` is the caller's own state.
typedef void (*VaeBandSink)(void* ctx, int y0, int ny, int band_rows, const float* band);

void run_vae_decode_tiled(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* sr_latent, int lh, int lw,
                          int H, int W, int vae_tile_size, VaeBandSink sink, void* sink_ctx);

void run_dinov2_and_mlp_ca_batched(gpu::Device& dev, const SafetensorsFile& weights,
                                   const float* lq_rgb, int H, int W,
                                   const std::vector<std::pair<int, int>>& tile_coords,
                                   int lt_size, int batch_tiles,
                                   float* out_z_ca, int8_t* out_z_ca_q, float* out_z_ca_scale);

void run_dit_batched_step(gpu::Device& dev, const SafetensorsFile& weights,
                          const float* lq_latent, const float* z_latent,
                          int lh, int lw,
                          const std::vector<std::pair<int, int>>& tile_coords,
                          int lt_size, int batch_tiles,
                          float t_cur,
                          const float* z_ca, const int8_t* z_ca_q, const float* z_ca_scale,
                          float* out_u_blended);

} // namespace vosr
