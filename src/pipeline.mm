// ===========================================================================
// VOSR host pipeline: image IO (ImageIO), GPU resize, VAE encode, DINOv2 +
// mlp_ca, tiled LightningDiT step, VAE decode, GPU wavelet color fix, save.
//
// ===========================================================================
// SHADER ABI used here (must match shaders/pipeline.metal)
// ---------------------------------------------------------------------------
// kernel_bicubic_resize_rgb
//   params { int32 in_w, in_h, out_w, out_h; float out_scale, out_bias; int32 pad0, pad1; }
//   bicubic resize (align_corners = false), then out = v * out_scale + out_bias
//   [1] in  f32 [3][in_h][in_w]   [2] out f32 [3][out_h][out_w]
//   grid (ceil(out_w/16), ceil(out_h/8), 1) threads (16, 8, 1)
//
// kernel_wavelet_blur_h
//   params { int32 C, W, H, radius; float sigma; int32 pad0, pad1, pad2; }
//   separable Gaussian, taps = exp(-x^2 / (2 sigma^2)) normalised, BORDER_REFLECT_101
//   (mirror indices clamped, the radius can exceed the image for tiny outputs)
//   [1] in f32 [C][H][W]   [2] out f32 [C][H][W]      (horizontal pass)
//   grid (ceil(W/64), H, C) threads (64, 1, 1)
//
// kernel_wavelet_blur_v_combine
//   same params; vertical pass of both the target and the source low band, then
//     out[c][y][x] = clamp(source_low + (target - target_low), 0, 1)
//   [1] tmp_target f32 [C][H][W] (already blurred horizontally)
//   [2] target     f32 [C][H][W]
//   [3] tmp_source f32 [C][H][W] (already blurred horizontally)
//   [4] out        f32 [C][H][W] in [0,1]
//   grid (ceil(W/64), H, C) threads (64, 1, 1)
// ===========================================================================

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "vosr_model.h"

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
    std::string input_path;
    std::string output_path;
    VosrConfig cfg;
};

int run_vosr(const RunOptions& opt, VosrTimings* timings);

namespace {

constexpr int AE_FACTOR = 8;
constexpr int LAT_CH = 16;
constexpr int Z_CA_TOKENS = 1024;
constexpr int DIT_DIM = 1536;
constexpr float WAVELET_SIGMA = 5.0f;
// cv2.GaussianBlur(ksize=(0,0)) on a float image: ksize = cvRound(sigma*4*2 + 1) | 1 = 41
constexpr int WAVELET_RADIUS = 20;

struct KResizeRgb {
    int32_t in_w;
    int32_t in_h;
    int32_t out_w;
    int32_t out_h;
    float out_scale;
    float out_bias;
    int32_t pad0;
    int32_t pad1;
};

struct KBlur {
    int32_t C;
    int32_t W;
    int32_t H;
    int32_t radius;
    float sigma;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};

double now_ms() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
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

bool save_image_rgb(const std::string& path, const float* rgb01, int w, int h) {
    @autoreleasepool {
        std::vector<uint8_t> px((size_t)w * h * 4, 255);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = ((size_t)y * w + x) * 4;
                for (int c = 0; c < 3; ++c) {
                    float v = rgb01[((size_t)c * h + y) * w + x];
                    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                    px[i + (size_t)c] = (uint8_t)std::lround(v * 255.0f);
                }
            }
        }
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
        CGDataProviderRef dp =
            CGDataProviderCreateWithData(NULL, px.data(), px.size(), NULL);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGImageRef img = CGImageCreate((size_t)w, (size_t)h, 8, 32, (size_t)w * 4, cs,
                                       kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big, dp,
                                       NULL, false, kCGRenderingIntentDefault);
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
        if (jpeg) {
            const void* keys[] = {kCGImageDestinationLossyCompressionQuality};
            const void* vals[] = {CFBridgingRetain(@0.95)};
            CFDictionaryRef opts = CFDictionaryCreate(NULL, keys, vals, 1,
                                                      &kCFTypeDictionaryKeyCallBacks,
                                                      &kCFTypeDictionaryValueCallBacks);
            CGImageDestinationAddImage(dst, img, opts);
            CFRelease(opts);
            CFRelease(vals[0]);
        } else {
            CGImageDestinationAddImage(dst, img, NULL);
        }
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
// random noise (splitmix64 + Box-Muller). Torch's Philox stream is not
// reproduced; pass --noise-file for bit exact parity runs.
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
    float uniform() {
        return (float)((next() >> 11) * (1.0 / 9007199254740992.0));
    }
    float gauss() {
        float u1 = uniform();
        float u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        const float r = std::sqrt(-2.0f * std::log(u1));
        return r * std::cos(6.283185307179586f * u2);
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

} // namespace

// ---------------------------------------------------------------------------

int run_vosr(const RunOptions& opt, VosrTimings* timings) {
    VosrTimings tm;
    const double t_start = now_ms();

    if (opt.cfg.dump_dir.size()) ensure_dir(opt.cfg.dump_dir);
    {
        const size_t slash = opt.output_path.find_last_of('/');
        if (slash != std::string::npos && slash > 0) ensure_dir(opt.output_path.substr(0, slash));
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

    // ---- input image ----
    std::vector<float> src01;
    int W0 = 0, H0 = 0;
    if (!load_image_rgb(opt.input_path, src01, W0, H0)) return 1;
    const int up = std::max(1, opt.cfg.upscale);
    const int Ht = H0 * up;
    const int Wt = W0 * up;
    fprintf(stderr, "vosr: input %dx%d -> %dx%d (upscale %d)\n", W0, H0, Wt, Ht, up);
    tm.load_ms = now_ms() - t_start;

    // ---- GPU bicubic resize of the LQ image to the working resolution ----
    const size_t lq_elems = (size_t)3 * Ht * Wt;
    gpu::Buf g_src = dev.alloc(sizeof(float) * (size_t)3 * H0 * W0);
    gpu::Buf g_lq01 = dev.alloc(sizeof(float) * lq_elems);
    if (!g_src.ok() || !g_lq01.ok()) {
        fprintf(stderr, "vosr: input buffers allocation failed\n");
        return 1;
    }
    memcpy(g_src.p, src01.data(), sizeof(float) * (size_t)3 * H0 * W0);
    {
        KResizeRgb p{};
        p.in_w = W0;
        p.in_h = H0;
        p.out_w = Wt;
        p.out_h = Ht;
        p.out_scale = 1.0f;
        p.out_bias = 0.0f;
        dev.begin();
        dev.dispatch("kernel_bicubic_resize_rgb", (uint32_t)((Wt + 15) / 16),
                     (uint32_t)((Ht + 7) / 8), 1, 16, 8, 1, &p, sizeof(p),
                     {g_src.p, g_lq01.p});
        dev.commit();
    }
    dev.free_buf(g_src);
    std::vector<float> lq01(lq_elems);
    memcpy(lq01.data(), g_lq01.p, sizeof(float) * lq_elems);
    std::vector<float> lq(lq_elems);
    for (size_t i = 0; i < lq_elems; ++i) lq[i] = lq01[i] * 2.0f - 1.0f;
    tm.resize_ms = now_ms() - t_start - tm.load_ms;

    const int lh = (Ht + AE_FACTOR - 1) / AE_FACTOR;
    const int lw = (Wt + AE_FACTOR - 1) / AE_FACTOR;
    fprintf(stderr, "vosr: latent %dx%d (%d ch)\n", lw, lh, LAT_CH);

    // ---- DiT tile grid (latent space) ----
    const int patch = 2;
    if (lh < patch || lw < patch) {
        fprintf(stderr,
                "vosr: input too small: latent %dx%d, the DiT patch size is %d "
                "(need at least %d x %d latent pixels, i.e. %d x %d input pixels)\n",
                lw, lh, patch, patch, patch, patch * AE_FACTOR, patch * AE_FACTOR);
        return 1;
    }
    // tile_size <= 0 means "no DiT tiling": one tile covering the whole latent square
    int lt_size = (opt.cfg.tile_size > 0)
                      ? std::max((opt.cfg.tile_size / AE_FACTOR / patch) * patch, patch)
                      : std::min(lh, lw);
    int lt_overlap = (opt.cfg.tile_overlap > 0)
                         ? std::max(opt.cfg.tile_overlap / AE_FACTOR, lt_size / 8)
                         : std::max(lt_size / 8, 1);
    lt_size = std::min(lt_size, std::min(lh, lw));
    lt_overlap = std::min(lt_overlap, lt_size - 1);
    lt_size = std::max(patch, (lt_size / patch) * patch); // keep the patch grid integral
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
        if (opt.cfg.dump_dir.empty()) return true;
        const std::string path = opt.cfg.dump_dir + "/" + name;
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
    double t_stage = now_ms();
    std::vector<float> latent((size_t)LAT_CH * lh * lw, 0.0f);
    run_vae_encode_tiled(dev, weights, lq.data(), Ht, Wt, latent.data(), lh, lw,
                         opt.cfg.vae_tile_size, opt.cfg.vae_tile_overlap);
    tm.vae_encode_ms = now_ms() - t_stage;
    if (!dump("vae_enc_latent.bin", latent.data(), latent.size(), sizeof(float)) ||
        !dump("lq_rgb_m1.bin", lq.data(), lq.size(), sizeof(float)) ||
        !dump("lq_rgb01.bin", lq01.data(), lq01.size(), sizeof(float))) {
        return 1;
    }

    // ---- DINOv2 + mlp_ca -> z_ca ----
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
    tm.dinov2_ms = now_ms() - t_stage;
    if (!dump("dino_z_ca.bin", z_ca.data(), z_ca.size(), sizeof(float))) return 1;
    if (dit_i8 && !opt.cfg.dump_dir.empty()) {
        if (!dump("dino_z_ca_q.bin", z_ca_q.data(), z_ca_q.size(), sizeof(int8_t)) ||
            !dump("dino_z_ca_scale.bin", z_ca_scale.data(), z_ca_scale.size(), sizeof(float))) {
            return 1;
        }
    }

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
    if (!dump("z_noise.bin", z.data(), z.size(), sizeof(float))) return 1;

    // ---- diffusion steps ----
    t_stage = now_ms();
    const int steps = std::max(1, opt.cfg.infer_steps);
    std::vector<float> u((size_t)LAT_CH * lh * lw, 0.0f);
    double last_dit_ms = 0.0;
    for (int s = 0; s < steps; ++s) {
        const float t_cur = 1.0f - (float)s / (float)steps;
        const float t_next = 1.0f - (float)(s + 1) / (float)steps;
        const double t_dit = now_ms();
        run_dit_batched_step(dev, weights, latent.data(), z.data(), lh, lw, tiles, lt_size,
                             opt.cfg.batch_tiles, t_cur, z_ca.data(),
                             dit_i8 ? z_ca_q.data() : nullptr,
                             dit_i8 ? z_ca_scale.data() : nullptr, u.data());
        last_dit_ms = now_ms() - t_dit;
        const float dt = t_cur - t_next;
        for (size_t i = 0; i < z.size(); ++i) z[i] -= dt * u[i];
        if (steps > 1) {
            fprintf(stderr, "vosr: step %d/%d t=%.4f dt=%.4f (%.1f ms)\n", s + 1, steps, t_cur, dt,
                    last_dit_ms);
        }
    }
    tm.dit_ms = now_ms() - t_stage;
    if (!dump("dit_u_out.bin", u.data(), u.size(), sizeof(float)) ||
        !dump("sr_latent.bin", z.data(), z.size(), sizeof(float))) {
        return 1;
    }

    // ---- VAE decode ----
    t_stage = now_ms();
    const int Oh = lh * AE_FACTOR;
    const int Ow = lw * AE_FACTOR;
    std::vector<float> sr_rgb((size_t)3 * Oh * Ow, 0.0f);
    run_vae_decode_tiled(dev, weights, z.data(), lh, lw, sr_rgb.data(), Oh, Ow,
                         opt.cfg.vae_tile_size, opt.cfg.vae_tile_overlap);
    tm.vae_decode_ms = now_ms() - t_stage;
    if (!dump("vae_dec_rgb.bin", sr_rgb.data(), sr_rgb.size(), sizeof(float))) return 1;

    // ---- output pixels ----
    t_stage = now_ms();
    std::vector<float> out01((size_t)3 * Oh * Ow, 0.0f);
    if (opt.cfg.wavelet_fix) {
        gpu::Buf g_target = dev.alloc(sizeof(float) * out01.size());
        gpu::Buf g_tmp_t = dev.alloc(sizeof(float) * out01.size());
        gpu::Buf g_tmp_s = dev.alloc(sizeof(float) * out01.size());
        gpu::Buf g_out = dev.alloc(sizeof(float) * out01.size());
        gpu::Buf g_src_sr = dev.alloc(sizeof(float) * out01.size());
        if (!g_target.ok() || !g_tmp_t.ok() || !g_tmp_s.ok() || !g_out.ok() || !g_src_sr.ok()) {
            fprintf(stderr, "vosr: wavelet buffers allocation failed\n");
            return 1;
        }
        // reference quantises the SR image to 8 bit before the wavelet fix
        float* tgt = g_target.as<float>();
        for (int c = 0; c < 3; ++c) {
            const float* s = sr_rgb.data() + (size_t)c * Oh * Ow;
            float* d = tgt + (size_t)c * Oh * Ow;
            for (size_t i = 0; i < (size_t)Oh * Ow; ++i) {
                float v = (s[i] + 1.0f) * 0.5f;
                v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                d[i] = std::round(v * 255.0f) / 255.0f;
            }
        }
        KResizeRgb rp{};
        rp.in_w = Wt;
        rp.in_h = Ht;
        rp.out_w = Ow;
        rp.out_h = Oh;
        rp.out_scale = 1.0f;
        rp.out_bias = 0.0f;
        KBlur bp{};
        bp.C = 3;
        bp.W = Ow;
        bp.H = Oh;
        bp.radius = WAVELET_RADIUS;
        bp.sigma = WAVELET_SIGMA;
        dev.begin();
        if (Wt == Ow && Ht == Oh) {
            memcpy(g_src_sr.p, g_lq01.p, sizeof(float) * out01.size());
        } else {
            dev.dispatch("kernel_bicubic_resize_rgb", (uint32_t)((Ow + 15) / 16),
                         (uint32_t)((Oh + 7) / 8), 1, 16, 8, 1, &rp, sizeof(rp),
                         {g_lq01.p, g_src_sr.p});
        }
        dev.dispatch("kernel_wavelet_blur_h", (uint32_t)((Ow + 63) / 64), (uint32_t)Oh, 3, 64, 1, 1,
                     &bp, sizeof(bp), {g_target.p, g_tmp_t.p});
        dev.dispatch("kernel_wavelet_blur_h", (uint32_t)((Ow + 63) / 64), (uint32_t)Oh, 3, 64, 1, 1,
                     &bp, sizeof(bp), {g_src_sr.p, g_tmp_s.p});
        dev.dispatch("kernel_wavelet_blur_v_combine", (uint32_t)((Ow + 63) / 64), (uint32_t)Oh, 3,
                     64, 1, 1, &bp, sizeof(bp), {g_tmp_t.p, g_target.p, g_tmp_s.p, g_out.p});
        dev.commit();
        memcpy(out01.data(), g_out.p, sizeof(float) * out01.size());
        for (gpu::Buf* b : {&g_target, &g_tmp_t, &g_tmp_s, &g_out, &g_src_sr}) dev.free_buf(*b);
    } else {
        for (size_t i = 0; i < out01.size(); ++i) {
            float v = (sr_rgb[i] + 1.0f) * 0.5f;
            out01[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
    }
    tm.wavelet_ms = now_ms() - t_stage;

    // ---- save ----
    t_stage = now_ms();
    if (!save_image_rgb(opt.output_path, out01.data(), Ow, Oh)) return 1;
    tm.save_ms = now_ms() - t_stage;
    dev.free_buf(g_lq01);
    fprintf(stderr, "vosr: wrote %s (%dx%d)\n", opt.output_path.c_str(), Ow, Oh);

    tm.total_gpu_ms = tm.vae_encode_ms + tm.dinov2_ms + tm.dit_ms + tm.vae_decode_ms + tm.wavelet_ms;
    tm.total_wall_ms = now_ms() - t_start;
    if (timings) *timings = tm;
    return 0;
}

} // namespace vosr
