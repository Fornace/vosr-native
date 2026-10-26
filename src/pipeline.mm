// ===========================================================================
// VOSR host pipeline: image IO (ImageIO), GPU resize, VAE encode, DINOv2 +
// mlp_ca, tiled LightningDiT step, VAE decode, GPU wavelet color fix, save.
//
// ===========================================================================
// SHADER ABI used here (shaders/vae_ops.metal)
// ---------------------------------------------------------------------------
// kernel_bicubic_resize_rgb     params KArgsImageResize {C, HI, WI, HO, WO, a, antialias,
//                                 pil_mode}
//   [1] src f32 [C][HI][WI]   [2] dst f32 [C][HO][WO]
//   grid (HO, 1, 1) threads (256, 1, 1)
//   (PIL BICUBIC: a = -0.5, antialias = 1, pil_mode = 1)
//
// kernel_wavelet_blur_h         params KArgsWavelet {C, H, W, pad0}
//   [1] target f32 [C][H][W]  [2] source f32 [C][H][W]
//   [3] tmp_target f32        [4] tmp_source f32        (horizontal Gaussian, sigma 5)
//   grid (H, 1, 1) threads (256, 1, 1)
// kernel_wavelet_blur_v_combine params KArgsWavelet
//   [1] tmp_target [2] tmp_source [3] target f32
//   [4] out f32 [C][H][W]     [5] out_rgba uchar4 [H][W]
//   out = clamp(source_low + (target - target_low), 0, 1)
//   grid (H, 1, 1) threads (256, 1, 1)
// ===========================================================================

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "vosr_model.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vosr {

struct RunOptions {
    std::string weights_path;
    std::string metallib_path;
    std::vector<std::string> inputs;  // every input is paired with one output
    std::vector<std::string> outputs;
    bool warmup = false;
    VosrConfig cfg;
};

int run_vosr(const RunOptions& opt, VosrTimings* timings);

namespace {

constexpr int AE_FACTOR = 8;
constexpr int LAT_CH = 16;
constexpr int Z_CA_TOKENS = 1024;
constexpr int DIT_DIM = 1536;
constexpr int DIT_TILE_LATENT = 64; // the DiT shaders implement the 64 latent px tile
constexpr float PIL_BICUBIC_A = -0.5f;

struct KArgsImageResize {
    int32_t C;
    int32_t HI;
    int32_t WI;
    int32_t HO;
    int32_t WO;
    float a;
    int32_t antialias;
    int32_t pil_mode;
};

struct KArgsWavelet {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t pad0;
};

double now_ms() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// v = round(clip((v + 1) / 2, 0, 1) * 255) / 255, in place: the 8-bit grid the reference
// quantises the decoded image to before the wavelet colour fix. One fused pass; clang vectorises
// it, and it beats the equivalent vDSP chain (which needs eight separate passes) by 2.5x.
void quantise_to_8bit_grid(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = (x[i] + 1.0f) * 0.5f;
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        x[i] = std::round(v * 255.0f) / 255.0f;
    }
}

// f32 [-1,1] plane -> u8 plane: round(clip((v + 1) / 2, 0, 1) * 255). Evaluated in double,
// which is the form the parity harness checks the `--align nofix` PNG against: in float32 a few
// taps land exactly on .5 and round the other way. This path only runs for that diagnostic mode.
void quantise_to_u8(const float* x, uint8_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double v = ((double)x[i] + 1.0) * 0.5;
        v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        dst[i] = (uint8_t)std::lround(v * 255.0);
    }
}

// ---------------------------------------------------------------------------
// image IO
// ---------------------------------------------------------------------------

bool load_image_rgb(const std::string& path, std::vector<float>& rgb, int& w, int& h) {
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:p];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!src) {
            fprintf(stderr, "vosr: cannot open image '%s'\n", path.c_str());
            return false;
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) {
            fprintf(stderr, "vosr: cannot decode image '%s'\n", path.c_str());
            return false;
        }
        const size_t iw = CGImageGetWidth(img);
        const size_t ih = CGImageGetHeight(img);
        if (iw == 0 || ih == 0) {
            CGImageRelease(img);
            fprintf(stderr, "vosr: image '%s' has zero size\n", path.c_str());
            return false;
        }
        std::vector<uint8_t> rgba((size_t)iw * ih * 4, 255);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), iw, ih, 8, iw * 4, cs,
                                                 kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(img);
            fprintf(stderr, "vosr: cannot create bitmap context for '%s'\n", path.c_str());
            return false;
        }
        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)iw, (CGFloat)ih), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        w = (int)iw;
        h = (int)ih;
        rgb.assign((size_t)3 * w * h, 0.0f);
        // The plain loop beats vImageConvert_RGBA8888toPlanar8 plus vDSP by 2.8x here (4.6 ms vs
        // 12.9 ms for 5056x3392): this is a streaming pattern clang vectorises well, while the
        // Accelerate path pays for its own tiling and threads.
        for (int c = 0; c < 3; ++c) {
            float* dst = rgb.data() + (size_t)c * w * h;
            for (int y = 0; y < h; ++y) {
                const uint8_t* row = rgba.data() + ((size_t)y * w) * 4;
                for (int x = 0; x < w; ++x) dst[(size_t)y * w + x] = (float)row[x * 4 + c] / 255.0f;
            }
        }
    }
    return true;
}

// Writes 8-bit RGB. The PNG path hands ImageIO a 24 bpp RGB bitmap (no alpha channel to
// filter and compress) and names the row filter explicitly: libpng's adaptive filter search is
// the expensive part of a default PNG encode, and IMAGEIO_PNG_FILTER_SUB is the best of the
// fixed filters on this output (build/test_ref numbers in src/kernel_abi.md).
bool save_image_rgb(const std::string& path, const uint8_t* rgb, int w, int h) {
    @autoreleasepool {
        std::string lower = path;
        for (char& ch : lower) ch = (char)std::tolower((unsigned char)ch);
        auto ends_with = [&lower](const char* s) {
            const size_t n = strlen(s);
            return lower.size() >= n && lower.compare(lower.size() - n, n, s) == 0;
        };
        const bool jpeg = ends_with(".jpg") || ends_with(".jpeg");
        CFStringRef type = jpeg ? CFSTR("public.jpeg") : CFSTR("public.png");

        NSString* p = [NSString stringWithUTF8String:path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:p];
        CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, rgb, (size_t)w * h * 3, NULL);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGImageRef img = CGImageCreate((size_t)w, (size_t)h, 8, 24, (size_t)w * 3, cs,
                                       (CGBitmapInfo)kCGImageAlphaNone, dp, NULL, false,
                                       kCGRenderingIntentDefault);
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(dp);
        if (!img) {
            fprintf(stderr, "vosr: cannot build CGImage for '%s'\n", path.c_str());
            return false;
        }
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, type, 1,
                                                                   NULL);
        if (!dst) {
            CGImageRelease(img);
            fprintf(stderr, "vosr: cannot create image destination '%s'\n", path.c_str());
            return false;
        }
        NSMutableDictionary* opts = [NSMutableDictionary dictionary];
        if (jpeg) {
            opts[(__bridge NSString*)kCGImageDestinationLossyCompressionQuality] = @0.95;
        } else {
            opts[(__bridge NSString*)kCGImagePropertyPNGDictionary] = @{
                (__bridge NSString*)kCGImagePropertyPNGCompressionFilter :
                    @(IMAGEIO_PNG_FILTER_SUB)
            };
        }
        CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)opts);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        if (!ok) {
            fprintf(stderr, "vosr: failed to write '%s'\n", path.c_str());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// noise (splitmix64 + Box-Muller). Torch's Philox stream is not reproduced;
// pass --noise-file for bit exact parity runs.
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return (float)((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float gauss() {
        float u1 = uniform();
        const float u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

// ---------------------------------------------------------------------------
// tiling (tiled_vae.py geometry, latent space)
// ---------------------------------------------------------------------------

std::vector<int> make_tile_grid(int length, int tile, int overlap, bool even) {
    if (length <= tile) return {0};
    const int stride = std::max(tile - overlap, 1);
    std::vector<int> pos;
    if (even) {
        int n = (length - overlap + stride - 1) / stride;
        if (n < 1) n = 1;
        const int span = length - tile;
        for (int i = 0; i < n; ++i) {
            const int p = (n == 1) ? 0 : (int)std::lround((double)i * (double)span / (double)(n - 1));
            pos.push_back(std::min(std::max(p, 0), span));
        }
    } else {
        for (int p = 0; p <= length - tile; p += stride) pos.push_back(p);
        if (pos.back() + tile < length) pos.push_back(length - tile);
    }
    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    return pos;
}

void ensure_dir(const std::string& path) {
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:path.c_str()];
        [[NSFileManager defaultManager] createDirectoryAtPath:p
                                 withIntermediateDirectories:YES
                                                  attributes:nil
                                                       error:nil];
    }
}

void run_resize_rgb(gpu::Device& dev, int C, int IH, int IW, int OH, int OW, const void* src,
                    void* dst) {
    KArgsImageResize p{};
    p.C = C;
    p.HI = IH;
    p.WI = IW;
    p.HO = OH;
    p.WO = OW;
    p.a = PIL_BICUBIC_A;
    p.antialias = 1;
    p.pil_mode = 1;
    dev.dispatch("kernel_bicubic_resize_rgb", (uint32_t)OH, 1, 1, 256, 1, 1, &p, sizeof(p),
                 {src, dst});
}

} // namespace

// ---------------------------------------------------------------------------

int run_vosr(const RunOptions& opt, VosrTimings* timings) {
    const double t_start = now_ms();
    const size_t nimg = opt.inputs.size();
    if (nimg == 0 || opt.outputs.size() != nimg) {
        fprintf(stderr, "vosr: %zu input(s) and %zu output(s); every -i needs one -o\n", nimg,
                opt.outputs.size());
        return 1;
    }

    gpu::Device dev;
    if (!dev.init(opt.metallib_path)) {
        fprintf(stderr, "vosr: Metal initialisation failed (%s)\n", opt.metallib_path.c_str());
        return 1;
    }
    fprintf(stderr, "vosr: device %s\n", dev.device_name().c_str());
    SafetensorsFile weights;
    if (!weights.load(opt.weights_path, dev)) {
        fprintf(stderr, "vosr: cannot load weights '%s'\n", opt.weights_path.c_str());
        return 1;
    }
    fprintf(stderr, "vosr: weights %.1f MiB\n", (double)weights.file_bytes() / (1024.0 * 1024.0));
    const double load_ms = now_ms() - t_start;

    // One weight load and one GPU workspace serve every image of the run: the model stays
    // resident, the pipelines are already compiled after the first image, and the wavelet
    // buffers are only re-allocated when a later image is larger.
    auto process_one = [&](size_t idx, VosrTimings& acc) -> int {
        const double t_pass = now_ms();
        VosrTimings t; // this image only; the pass sum is added to `acc` at the end
        const std::string& in_path = opt.inputs[idx];
        const std::string& out_path = opt.outputs[idx];
        const std::string dump_dir =
            opt.cfg.dump_dir.empty() ? std::string()
                                     : (nimg > 1 ? opt.cfg.dump_dir + "/img" + std::to_string(idx)
                                                 : opt.cfg.dump_dir);
        if (!dump_dir.empty()) ensure_dir(dump_dir);
        {
            const size_t slash = out_path.find_last_of('/');
            if (slash != std::string::npos && slash > 0) ensure_dir(out_path.substr(0, slash));
        }

        auto ensure = [&](gpu::Buf& b, size_t need) -> gpu::Buf& {
            if (!b.ok() || b.bytes < need) {
                if (b.ok()) dev.free_buf(b);
                b = dev.alloc(need);
            }
            return b;
        };

        // ---- input image ----
        std::vector<float> src01;
        int W0 = 0, H0 = 0;
        if (!load_image_rgb(in_path, src01, W0, H0)) return 1;
        const int up = std::max(1, opt.cfg.upscale);
        int Ht = H0 * up;
        int Wt = W0 * up;
        fprintf(stderr, "vosr: input %dx%d -> %dx%d (upscale %d)\n", W0, H0, Wt, Ht, up);

        // ---- GPU PIL-bicubic resize of the LQ image to the working resolution ----
        dev.set_profile_label("resize");
        static gpu::Buf s_img, s_lq, s_lqpad;
        // A 1:1 "resize" is the identity (the source coordinate of output pixel p is exactly p and
        // the bicubic weights degenerate to [0, 0, 1, 0]), so at upscale 1 the decoded pixels are
        // already the working image. Skipping the pass avoids a full 16-tap resample over the
        // image plus the upload and the read-back: 0.3 s of the 4K pass at 5056x3392.
        const bool same_size = (Ht == H0 && Wt == W0);
        gpu::Buf& g_img = ensure(s_img, sizeof(float) * (size_t)3 * H0 * W0);
        std::vector<float> lq01;
        gpu::Buf* work_gpu = nullptr; // working-resolution image on the GPU, kept when resampled
        if (same_size) {
            lq01 = std::move(src01);
        } else {
            gpu::Buf& g_lq01 = ensure(s_lq, sizeof(float) * (size_t)3 * Ht * Wt);
            if (!g_img.ok() || !g_lq01.ok()) {
                fprintf(stderr, "vosr: input buffers allocation failed\n");
                return 1;
            }
            memcpy(g_img.p, src01.data(), sizeof(float) * (size_t)3 * H0 * W0);
            dev.begin();
            run_resize_rgb(dev, 3, H0, W0, Ht, Wt, g_img.p, g_lq01.p);
            dev.commit();
            lq01.resize((size_t)3 * Ht * Wt);
            memcpy(lq01.data(), g_lq01.p, sizeof(float) * lq01.size());
            work_gpu = &g_lq01;
        }

        int lh = (Ht + AE_FACTOR - 1) / AE_FACTOR;
        int lw = (Wt + AE_FACTOR - 1) / AE_FACTOR;
        const int lh0 = lh, lw0 = lw; // unpadded latent, defines the final output crop

        // ---- the DiT shaders implement the 64 latent px training tile only ----
        if (lh < DIT_TILE_LATENT || lw < DIT_TILE_LATENT) {
            const int need_h = std::max(Ht, DIT_TILE_LATENT * AE_FACTOR);
            const int need_w = std::max(Wt, DIT_TILE_LATENT * AE_FACTOR);
            gpu::Buf& g_pad = ensure(s_lqpad, sizeof(float) * (size_t)3 * need_h * need_w);
            if (!g_pad.ok()) {
                fprintf(stderr, "vosr: padded input allocation failed\n");
                return 1;
            }
            if (!work_gpu) { // the working image only exists on the host in the 1:1 path
                gpu::Buf& g_src = ensure(s_img, sizeof(float) * (size_t)3 * Ht * Wt);
                if (!g_src.ok()) {
                    fprintf(stderr, "vosr: input buffers allocation failed\n");
                    return 1;
                }
                memcpy(g_src.p, lq01.data(), sizeof(float) * lq01.size());
                work_gpu = &g_src;
            }
            dev.begin();
            // edge-clamp replicate: resize with the src and dst given the same extents is not
            // a crop, so grow by resampling the already resized image onto the padded canvas
            run_resize_rgb(dev, 3, Ht, Wt, need_h, need_w, work_gpu->p, g_pad.p);
            dev.commit();
            work_gpu = &g_pad;
            fprintf(stderr,
                    "vosr: warning: latent %dx%d is below the %d px DiT tile; the working image "
                    "is padded to %dx%d and the output cropped back\n",
                    lw0, lh0, DIT_TILE_LATENT, need_w, need_h);
            Ht = need_h;
            Wt = need_w;
            lh = (Ht + AE_FACTOR - 1) / AE_FACTOR;
            lw = (Wt + AE_FACTOR - 1) / AE_FACTOR;
            lq01.assign((size_t)3 * Ht * Wt, 0.0f);
            memcpy(lq01.data(), g_pad.p, sizeof(float) * lq01.size());
        }
        fprintf(stderr, "vosr: latent %dx%d (%d ch)\n", lw, lh, LAT_CH);

        const size_t lq_elems = (size_t)3 * Ht * Wt;
        std::vector<float> lq(lq_elems);
        const float lq_scale = 2.0f, lq_bias = -1.0f; // [0,1] -> [-1,1]
        vDSP_vsmsa(lq01.data(), 1, &lq_scale, &lq_bias, lq.data(), 1, lq_elems);
        t.resize_ms = now_ms() - t_pass;

        // ---- DiT tile grid (latent space) ----
        const int lt_size = DIT_TILE_LATENT;
        const int lt_overlap = std::max(1, std::min(opt.cfg.tile_overlap / AE_FACTOR, lt_size - 1));
        if (opt.cfg.tile_size != 0 && opt.cfg.tile_size != DIT_TILE_LATENT * AE_FACTOR) {
            fprintf(stderr,
                    "vosr: warning: --tile-size %d ignored, the DiT kernels implement the %d px "
                    "training tile\n",
                    opt.cfg.tile_size, DIT_TILE_LATENT * AE_FACTOR);
        }
        std::vector<int> h_pos = make_tile_grid(lh, lt_size, lt_overlap, opt.cfg.even_tiles);
        std::vector<int> w_pos = make_tile_grid(lw, lt_size, lt_overlap, opt.cfg.even_tiles);
        std::vector<std::pair<int, int>> tiles;
        tiles.reserve(h_pos.size() * w_pos.size());
        for (int hi : h_pos) {
            for (int wi : w_pos) tiles.emplace_back(hi, wi);
        }
        const int ntiles = (int)tiles.size();
        fprintf(stderr, "vosr: dit grid %zux%zu (tile %d, overlap %d) = %d tiles, batch %d\n",
                h_pos.size(), w_pos.size(), lt_size, lt_overlap, ntiles,
                std::max(1, opt.cfg.batch_tiles));

        // dump helper: a requested dump that cannot be written is a failure
        auto dump = [&](const char* name, const void* data, size_t count, size_t elem) -> bool {
            if (dump_dir.empty()) return true;
            const std::string path = dump_dir + "/" + name;
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) {
                fprintf(stderr, "vosr: cannot write '%s'\n", path.c_str());
                return false;
            }
            const size_t n = fwrite(data, elem, count, f);
            fclose(f);
            if (n != count) {
                fprintf(stderr, "vosr: short write to '%s'\n", path.c_str());
                return false;
            }
            return true;
        };

        // ---- VAE encode ----
        dev.set_profile_label("vae_encode");
        double t_stage = now_ms();
        std::vector<float> latent((size_t)LAT_CH * lh * lw, 0.0f);
        run_vae_encode_tiled(dev, weights, lq.data(), Ht, Wt, latent.data(), lh, lw,
                             opt.cfg.vae_tile_size, opt.cfg.vae_tile_overlap);
        t.vae_encode_ms = now_ms() - t_stage;
        if (!dump("vae_enc_latent.bin", latent.data(), latent.size(), sizeof(float)) ||
            !dump("lq_rgb.bin", lq.data(), lq.size(), sizeof(float)) ||
            !dump("lq_rgb01.bin", lq01.data(), lq01.size(), sizeof(float))) {
            return 1;
        }

        // ---- DINOv2 + mlp_ca -> z_ca ----
        dev.set_profile_label("dinov2");
        t_stage = now_ms();
        const bool dit_i8 = weights.has("dit.blocks.0.attn.qkv.weight") &&
                            weights.get("dit.blocks.0.attn.qkv.weight").dtype == "I8";
        const size_t zca_tile = (size_t)Z_CA_TOKENS * DIT_DIM;
        std::vector<float> z_ca((size_t)ntiles * zca_tile, 0.0f);
        std::vector<int8_t> z_ca_q;
        std::vector<float> z_ca_scale;
        if (dit_i8) {
            z_ca_q.assign((size_t)ntiles * zca_tile, 0);
            z_ca_scale.assign((size_t)ntiles * Z_CA_TOKENS, 0.0f);
        }
        run_dinov2_and_mlp_ca_batched(dev, weights, lq.data(), Ht, Wt, tiles, lt_size,
                                      opt.cfg.batch_tiles, z_ca.data(),
                                      dit_i8 ? z_ca_q.data() : nullptr,
                                      dit_i8 ? z_ca_scale.data() : nullptr);
        t.dinov2_ms = now_ms() - t_stage;
        if (!dump("dino_z_ca.bin", z_ca.data(), z_ca.size(), sizeof(float))) return 1;

        // ---- initial noise ----
        std::vector<float> z((size_t)LAT_CH * lh * lw, 0.0f);
        if (!opt.cfg.noise_file.empty()) {
            FILE* f = fopen(opt.cfg.noise_file.c_str(), "rb");
            if (!f) {
                fprintf(stderr, "vosr: cannot open noise file '%s'\n", opt.cfg.noise_file.c_str());
                return 1;
            }
            const size_t got = fread(z.data(), sizeof(float), z.size(), f);
            fclose(f);
            if (got != z.size()) {
                fprintf(stderr, "vosr: noise file '%s' has %zu floats, expected %zu\n",
                        opt.cfg.noise_file.c_str(), got, z.size());
                return 1;
            }
        } else {
            Rng rng((uint64_t)opt.cfg.seed * 0x9E3779B97F4A7C15ull + 0x1234567ull);
            for (size_t i = 0; i < z.size(); ++i) z[i] = rng.gauss();
        }
        if (!dump("noise_z.bin", z.data(), z.size(), sizeof(float))) return 1;

        // ---- diffusion steps ----
        dev.set_profile_label("dit");
        t_stage = now_ms();
        const int steps = std::max(1, opt.cfg.infer_steps);
        std::vector<float> u((size_t)LAT_CH * lh * lw, 0.0f);
        for (int s = 0; s < steps; ++s) {
            const float t_cur = 1.0f - (float)s / (float)steps;
            const float t_next = 1.0f - (float)(s + 1) / (float)steps;
            const double t_dit = now_ms();
            run_dit_batched_step(dev, weights, latent.data(), z.data(), lh, lw, tiles, lt_size,
                                 opt.cfg.batch_tiles, t_cur, z_ca.data(),
                                 dit_i8 ? z_ca_q.data() : nullptr,
                                 dit_i8 ? z_ca_scale.data() : nullptr, u.data());
            const float dt = t_cur - t_next;
            for (size_t i = 0; i < z.size(); ++i) z[i] -= dt * u[i];
            if (steps > 1) {
                fprintf(stderr, "vosr: step %d/%d t=%.4f dt=%.4f (%.1f ms)\n", s + 1, steps, t_cur,
                        dt, now_ms() - t_dit);
            }
        }
        t.dit_ms = now_ms() - t_stage;
        if (!dump("dit_u_out.bin", u.data(), u.size(), sizeof(float)) ||
            !dump("sr_latent.bin", z.data(), z.size(), sizeof(float))) {
            return 1;
        }

        // ---- VAE decode ----
        dev.set_profile_label("vae_decode");
        t_stage = now_ms();
        const int Oh = lh * AE_FACTOR;
        const int Ow = lw * AE_FACTOR;
        const size_t opix = (size_t)Oh * Ow;
        // The wavelet colour fix quantises the decoded image to the 8 bit grid before blending,
        // so that path decodes straight into the GPU target buffer (shared memory, no host round
        // trip) and quantises it in place; the uv planes stay on the GPU between the two blurs.
        static gpu::Buf s_target, s_wsrc, s_tmp_t, s_tmp_s, s_out, s_rgba;
        gpu::Buf* g_target = nullptr;
        std::vector<float> sr_host;
        if (opt.cfg.wavelet_fix) {
            g_target = &ensure(s_target, sizeof(float) * 3 * opix);
            if (!g_target->ok()) {
                fprintf(stderr, "vosr: wavelet buffers allocation failed\n");
                return 1;
            }
        } else {
            sr_host.assign(3 * opix, 0.0f);
        }
        float* sr_rgb = opt.cfg.wavelet_fix ? g_target->as<float>() : sr_host.data();
        run_vae_decode_tiled(dev, weights, z.data(), lh, lw, sr_rgb, Oh, Ow,
                             opt.cfg.vae_tile_size, opt.cfg.vae_tile_overlap);
        t.vae_decode_ms = now_ms() - t_stage;
        if (!dump("vae_dec_rgb.bin", sr_rgb, 3 * opix, sizeof(float))) return 1;

        // ---- output pixels ----
        dev.set_profile_label("image");
        t_stage = now_ms();
        static std::vector<uint8_t> s_rgb_out;
        s_rgb_out.resize((size_t)3 * opix);
        uint8_t* rgb = s_rgb_out.data();
        vImage_Buffer dst_buf{rgb, (vImagePixelCount)Oh, (vImagePixelCount)Ow, (size_t)3 * Ow};
        if (opt.cfg.wavelet_fix) {
            gpu::Buf& g_wsrc = ensure(s_wsrc, sizeof(float) * 3 * opix);
            gpu::Buf& g_tmp_t = ensure(s_tmp_t, sizeof(float) * 3 * opix);
            gpu::Buf& g_tmp_s = ensure(s_tmp_s, sizeof(float) * 3 * opix);
            gpu::Buf& g_out = ensure(s_out, sizeof(float) * 3 * opix);
            gpu::Buf& g_rgba = ensure(s_rgba, 4 * opix);
            if (!g_wsrc.ok() || !g_tmp_t.ok() || !g_tmp_s.ok() || !g_out.ok() || !g_rgba.ok()) {
                fprintf(stderr, "vosr: wavelet buffers allocation failed\n");
                return 1;
            }
            for (int c = 0; c < 3; ++c) quantise_to_8bit_grid(sr_rgb + (size_t)c * opix, opix);
            KArgsWavelet wv{3, Oh, Ow, 0};
            // the wavelet source is the working image itself unless it had to be resized
            if (!work_gpu) { // 1:1 path: the working image is still host-side, upload it once
                gpu::Buf& g_src = ensure(s_img, sizeof(float) * 3 * lq_elems);
                if (!g_src.ok()) {
                    fprintf(stderr, "vosr: wavelet buffers allocation failed\n");
                    return 1;
                }
                memcpy(g_src.p, lq01.data(), sizeof(float) * lq_elems);
                work_gpu = &g_src;
            }
            void* wsrc = work_gpu->p;
            dev.begin();
            if (Wt != Ow || Ht != Oh) {
                run_resize_rgb(dev, 3, Ht, Wt, Oh, Ow, work_gpu->p, g_wsrc.p);
                wsrc = g_wsrc.p;
            }
            dev.dispatch("kernel_wavelet_blur_h", (uint32_t)Oh, 1, 1, 256, 1, 1, &wv, sizeof(wv),
                         {g_target->p, wsrc, g_tmp_t.p, g_tmp_s.p});
            dev.dispatch("kernel_wavelet_blur_v_combine", (uint32_t)Oh, 1, 1, 256, 1, 1, &wv,
                         sizeof(wv),
                         {g_tmp_t.p, g_tmp_s.p, g_target->p, g_out.p, g_rgba.p});
            dev.commit();
            vImage_Buffer src_buf{g_rgba.p, (vImagePixelCount)Oh, (vImagePixelCount)Ow, (size_t)4 * Ow};
            if (vImageConvert_RGBA8888toRGB888(&src_buf, &dst_buf, kvImageNoFlags) != kvImageNoError) {
                fprintf(stderr, "vosr: RGBA to RGB conversion failed\n");
                return 1;
            }
        } else {
            // planar [-1,1] f32 -> three u8 planes -> interleaved RGB
            static std::vector<uint8_t> s_plane;
            s_plane.resize(3 * opix);
            for (int c = 0; c < 3; ++c) {
                quantise_to_u8(sr_rgb + (size_t)c * opix, s_plane.data() + (size_t)c * opix, opix);
            }
            vImage_Buffer p0{s_plane.data(), (vImagePixelCount)Oh, (vImagePixelCount)Ow, (size_t)Ow};
            vImage_Buffer p1{s_plane.data() + opix, (vImagePixelCount)Oh, (vImagePixelCount)Ow,
                             (size_t)Ow};
            vImage_Buffer p2{s_plane.data() + 2 * opix, (vImagePixelCount)Oh,
                             (vImagePixelCount)Ow, (size_t)Ow};
            if (vImageConvert_Planar8toRGB888(&p0, &p1, &p2, &dst_buf, kvImageNoFlags) !=
                kvImageNoError) {
                fprintf(stderr, "vosr: planar to RGB conversion failed\n");
                return 1;
            }
        }
        t.wavelet_ms = now_ms() - t_stage;

        // ---- crop back to the unpadded extent when the input was padded up to the tile ----
        const int keep_w = lw0 * AE_FACTOR;
        const int keep_h = lh0 * AE_FACTOR;
        int out_w = Ow, out_h = Oh;
        std::vector<uint8_t> cropped;
        const uint8_t* out_px = rgb;
        if (keep_w != Ow || keep_h != Oh) {
            out_w = std::min(keep_w, Ow);
            out_h = std::min(keep_h, Oh);
            cropped.assign((size_t)3 * out_w * out_h, 0);
            for (int y = 0; y < out_h; ++y) {
                memcpy(cropped.data() + (size_t)y * out_w * 3, rgb + (size_t)y * Ow * 3,
                       (size_t)out_w * 3);
            }
            out_px = cropped.data();
        }

        // ---- save ----
        t_stage = now_ms();
        if (!save_image_rgb(out_path, out_px, out_w, out_h)) return 1;
        t.save_ms = now_ms() - t_stage;

        fprintf(stderr, "vosr: wrote %s (%dx%d)\n", out_path.c_str(), out_w, out_h);
        t.total_gpu_ms =
            t.vae_encode_ms + t.dinov2_ms + t.dit_ms + t.vae_decode_ms + t.wavelet_ms;
        t.total_wall_ms = now_ms() - t_pass;
        if (nimg > 1) {
            printf("image %zu/%zu timings (ms): resize %.1f vae_encode %.1f dinov2 %.1f dit %.1f "
                   "vae_decode %.1f wavelet %.1f save %.1f | stage_total %.1f wall %.1f\n",
                   idx + 1, nimg, t.resize_ms, t.vae_encode_ms, t.dinov2_ms, t.dit_ms,
                   t.vae_decode_ms, t.wavelet_ms, t.save_ms, t.total_gpu_ms, t.total_wall_ms);
            fflush(stdout);
        }
        acc.resize_ms += t.resize_ms;
        acc.vae_encode_ms += t.vae_encode_ms;
        acc.dinov2_ms += t.dinov2_ms;
        acc.dit_ms += t.dit_ms;
        acc.vae_decode_ms += t.vae_decode_ms;
        acc.wavelet_ms += t.wavelet_ms;
        acc.save_ms += t.save_ms;
        return 0;
    };

    const int n_passes = opt.warmup ? 2 : 1;
    VosrTimings agg;
    for (int pass = 0; pass < n_passes; ++pass) {
        const double t_pass = now_ms();
        VosrTimings acc;
        int rc = 0;
        for (size_t k = 0; k < nimg && rc == 0; ++k) rc = process_one(k, acc);
        if (rc != 0) return rc;
        acc.load_ms = load_ms;
        acc.total_gpu_ms = acc.vae_encode_ms + acc.dinov2_ms + acc.dit_ms + acc.vae_decode_ms +
                           acc.wavelet_ms;
        acc.total_wall_ms = now_ms() - t_pass;
        agg = acc;
        if (getenv("VOSR_PROFILE")) gpu::Device::dump_profile();
        if (opt.warmup && pass == 0) {
            fprintf(stderr, "vosr: warmup pass gpu %.1f ms wall %.1f ms\n", acc.total_gpu_ms,
                    acc.total_wall_ms);
        }
    }
    if (timings) *timings = agg;
    return 0;
}

} // namespace vosr
