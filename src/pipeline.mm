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

// Monotonic milliseconds since the first call. Shared with the C ABI (src/vosr_lib.mm) so the
// stage timings of one in-process call line up with the command line tool's.
double now_ms() {
    using clk = std::chrono::steady_clock;
    static const auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

namespace {

// One stage's GPU/host split (see gpu::Device::Stats). `wall` is the surrounding clock, so
// `host` is everything the stage did outside a command buffer (copies, conversions, host math)
// and `submit` is the part of each commit the GPU did not occupy (driver + wake-up latency).
struct StageStat {
    const char* name = nullptr;
    double wall = 0.0;
    vosr::gpu::Device::Stats gpu;
};

bool stats_enabled() {
    static const bool on = [] {
        const char* e = getenv("VOSR_STATS");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

void print_stage_stats(const std::vector<StageStat>& rows) {
    if (!stats_enabled()) return;
    fprintf(stderr,
            "vosr: stage split (ms)  stage        wall   gpu_exec   submit    host   commits  "
            "dispatches\n");
    double wall = 0.0, gpu = 0.0, submit = 0.0, host = 0.0;
    for (const StageStat& r : rows) {
        const double g = r.gpu.commit_gpu_ms;
        const double sub = r.gpu.commit_wall_ms - g;
        const double h = r.wall - r.gpu.commit_wall_ms;
        fprintf(stderr, "vosr: %-12s %10.1f %10.1f %8.1f %7.1f %9llu %11llu\n", r.name, r.wall, g,
                sub, h, (unsigned long long)r.gpu.commits,
                (unsigned long long)r.gpu.dispatches);
        wall += r.wall;
        gpu += g;
        submit += sub;
        host += h;
    }
    fprintf(stderr, "vosr: %-12s %10.1f %10.1f %8.1f %7.1f\n", "TOTAL", wall, gpu, submit, host);
}

} // namespace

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

struct KArgsWaveletBand {
    int32_t C;
    int32_t H;         // canvas height (reflect101 in y)
    int32_t W;         // canvas width
    int32_t plane;     // canvas plane stride = H * W
    int32_t tmp_rows;  // rows in the staged blurred buffer
    int32_t tmp_y0;    // canvas row of tmp row 0
    int32_t y0;        // first canvas row this dispatch produces
    int32_t ny;        // rows produced by this dispatch
    int32_t dst_w;     // destination raster width (the cropped output)
    int32_t dst_h;     // destination raster height
};

struct KArgsReflectPadHost {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t Hp;
    int32_t Wp;
};

struct KArgsScaleBias {
    long n;
    float scale;
    float bias;
    int32_t pad0;
};

struct KArgsBandQuant {
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t ny;
    int32_t y0;
    int32_t band_h;
    int32_t pad0;
    int32_t pad1;
};

// v = round(clip((v + 1) / 2, 0, 1) * 255) / 255, in place: the 8-bit grid the reference
// quantises the decoded image to before the wavelet colour fix. The wavelet stage now does this on
// the GPU into a u8 canvas (kernel_vae_band_quantise), which is the only form of the decoded image
// that stays resident; the table below is the one thing the combine kernel needs back from it.
//
// The values are the host's own float32 k / 255, computed once, so reading the u8 canvas back
// reproduces the previous float grid bit for bit (a shader compiled with -ffast-math would turn
// the division into a reciprocal multiply and land on a different rounding for some k).
const float* grid_lut() {
    static const std::vector<float> table = [] {
        std::vector<float> t(256);
        for (int k = 0; k < 256; ++k) t[(size_t)k] = (float)k / 255.0f;
        return t;
    }();
    return table.data();
}

// Same grid computed in double, which is the form the parity harness checks the `--align nofix`
// PNG against: in float32 a few taps land exactly on .5 and round the other way. This path only
// runs for that diagnostic mode.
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

// Receives one normalised decoder band (planar f32 [3][ny][Ow] in [-1,1], GPU memory, row stride
// `band_rows`) and turns it into the form the tail keeps: the quantised 8 bit grid canvas for the
// wavelet colour fix, or the interleaved raster directly for the `--align nofix` diagnostic.
// Nothing here allocates per band, so a 16K canvas costs 3 bytes per pixel instead of 12.
struct DecodeSink {
    gpu::Device* dev = nullptr;
    gpu::Buf* qt = nullptr;   // [3][canvas_h][canvas_w] u8 quantised grid (wavelet path)
    uint8_t* raster = nullptr;
    int out_w = 0;
    int out_h = 0;
    int canvas_w = 0;
    int canvas_h = 0;
    bool wavelet = true;
    bool dump_failed = false;
    FILE* dump = nullptr;     // [3][canvas_h][canvas_w] f32, written band by band
};

void decode_band_sink(void* ctx, int y0, int ny, int band_rows, const float* band) {
    DecodeSink* s = static_cast<DecodeSink*>(ctx);
    if (s->dump) {
        for (int c = 0; c < 3; ++c) {
            const long off = (long)(sizeof(float) *
                                    ((size_t)c * (size_t)s->canvas_h + (size_t)y0) *
                                    (size_t)s->canvas_w);
            if (fseek(s->dump, off, SEEK_SET) != 0 ||
                fwrite(band + (size_t)c * band_rows * s->canvas_w, sizeof(float),
                       (size_t)ny * s->canvas_w, s->dump) != (size_t)ny * s->canvas_w) {
                fprintf(stderr, "vosr: short write to the vae_dec_rgb dump\n");
                s->dump_failed = true;
                fclose(s->dump);
                s->dump = nullptr;
                return;
            }
        }
    }
    if (s->wavelet) {
        KArgsBandQuant q{};
        q.C = 3;
        q.H = s->canvas_h;
        q.W = s->canvas_w;
        q.ny = ny;
        q.y0 = y0;
        q.band_h = band_rows;
        s->dev->dispatch("kernel_vae_band_quantise",
                         (uint32_t)((s->canvas_w + 255) / 256), (uint32_t)ny, 3, 256, 1, 1, &q,
                         sizeof(q), {band, s->qt->p});
        return;
    }
    // nofix: the reference rounds in double on the host, so this diagnostic path keeps that form.
    // The band's channel stride is `band_rows`, not `ny`, so each plane is copied on its own.
    std::vector<float> host((size_t)3 * ny * s->canvas_w);
    for (int c = 0; c < 3; ++c) {
        memcpy(host.data() + (size_t)c * ny * s->canvas_w,
               band + (size_t)c * band_rows * s->canvas_w,
               sizeof(float) * (size_t)ny * s->canvas_w);
    }
    std::vector<uint8_t> plane(host.size());
    for (int c = 0; c < 3; ++c) {
        quantise_to_u8(host.data() + (size_t)c * ny * s->canvas_w,
                       plane.data() + (size_t)c * ny * s->canvas_w, (size_t)ny * s->canvas_w);
    }
    const int nx = std::min(s->canvas_w, s->out_w);
    for (int r = 0; r < ny; ++r) {
        const int y = y0 + r;
        if (y >= s->out_h) break;
        const uint8_t* p0 = plane.data() + (size_t)0 * ny * s->canvas_w + (size_t)r * s->canvas_w;
        const uint8_t* p1 = plane.data() + (size_t)1 * ny * s->canvas_w + (size_t)r * s->canvas_w;
        const uint8_t* p2 = plane.data() + (size_t)2 * ny * s->canvas_w + (size_t)r * s->canvas_w;
        uint8_t* d = s->raster + (size_t)y * s->out_w * 3;
        for (int x = 0; x < nx; ++x) {
            d[x * 3 + 0] = p0[x];
            d[x * 3 + 1] = p1[x];
            d[x * 3 + 2] = p2[x];
        }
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
// In-process core: one already-decoded RGB image (planar f32 [3][H][W] in [0,1]) through the
// whole pipeline. run_vosr wraps it with image IO; the C ABI in vosr_lib.mm hands over raw
// pixels from a host that never writes a file. Stage timings cover this call only.
// ---------------------------------------------------------------------------

int run_image_core(gpu::Device& dev, const SafetensorsFile& weights, const float* src01,
                   int W0, int H0, const VosrConfig& cfg, const std::string& dump_dir,
                   double started_ms, std::vector<uint8_t>* out_rgb, int* result_w,
                   int* result_h, VosrTimings* timings) {
    VosrTimings t;
    const double t_pass = started_ms;
    if (!dump_dir.empty()) ensure_dir(dump_dir);
    // Per-stage GPU/host accounting, printed with VOSR_STATS=1 (see StageStat).
    std::vector<StageStat> stat_rows;
    struct StageClock {
        gpu::Device& dev;
        const char* name;
        double t0;
        StageClock(gpu::Device& d, const char* n) : dev(d), name(n), t0(now_ms()) {
            dev.reset_stats();
        }
        double end(double* out, std::vector<StageStat>* rows) {
            const double w = now_ms() - t0;
            if (out) *out = w;
            if (rows) rows->push_back({name, w, dev.stats()});
            return w;
        }
    };
    const bool want_stats = stats_enabled();
    std::vector<StageStat>* const srows = want_stats ? &stat_rows : nullptr;
    auto ensure = [&](const char* name, size_t need) -> gpu::Buf& {
        return dev.scratch(name, need);
    };
    const int up = std::max(1, cfg.upscale);
    const int Ht_orig = H0 * up;
    const int Wt_orig = W0 * up;
    int Ht = Ht_orig;
    int Wt = Wt_orig;
    fprintf(stderr, "vosr: input %dx%d -> %dx%d (upscale %d)\n", W0, H0, Wt_orig, Ht_orig, up);

    // ---- GPU PIL-bicubic resize of the LQ image to the working resolution ----
    dev.set_profile_label("resize");
    StageClock stage_resize(dev, "resize");
    gpu::Buf& g_img = ensure("pipe.img", sizeof(float) * (size_t)3 * H0 * W0);
    gpu::Buf& g_lq01 = ensure("pipe.lq", sizeof(float) * (size_t)3 * Ht * Wt);
    if (!g_img.ok() || !g_lq01.ok()) {
        fprintf(stderr, "vosr: input buffers allocation failed\n");
        return 1;
    }
    memcpy(g_img.p, src01, sizeof(float) * (size_t)3 * H0 * W0);
    dev.begin();
    run_resize_rgb(dev, 3, H0, W0, Ht, Wt, g_img.p, g_lq01.p);
    dev.commit();

    int lh = (Ht + AE_FACTOR - 1) / AE_FACTOR;
    int lw = (Wt + AE_FACTOR - 1) / AE_FACTOR;
    const int lh0 = lh, lw0 = lw; // unpadded latent

    // ---- the DiT shaders implement the 64 latent px training tile only ----
    gpu::Buf* lq_gpu = &g_lq01;
    if (lh < DIT_TILE_LATENT || lw < DIT_TILE_LATENT) {
        const int need_h = std::max(lh, DIT_TILE_LATENT) * AE_FACTOR;
        const int need_w = std::max(lw, DIT_TILE_LATENT) * AE_FACTOR;
        gpu::Buf& g_pad = ensure("pipe.lqpad", sizeof(float) * (size_t)3 * need_h * need_w);
        if (!g_pad.ok()) {
            fprintf(stderr, "vosr: padded input allocation failed\n");
            return 1;
        }
        // Reflect-pad the [Ht, Wt] resized crop at (0, 0) onto the [need_h, need_w] working
        // canvas so [0..Ht_orig, 0..Wt_orig] stays at 1:1 target scale and cropping the
        // top-left [Ht_orig, Wt_orig] after decode/wavelet preserves the full input region.
        {
            KArgsReflectPadHost rp{3, Ht, Wt, need_h, need_w};
            dev.begin();
            dev.dispatch("kernel_reflect_pad_f32", (uint32_t)((need_w + 255) / 256),
                         (uint32_t)need_h, 3, 256, 1, 1, &rp, sizeof(rp),
                         {g_lq01.p, g_pad.p});
            dev.commit();
        }
        lq_gpu = &g_pad;
        fprintf(stderr,
                "vosr: warning: latent %dx%d is below the %d px DiT tile; the working image "
                "is reflect-padded from %dx%d to %dx%d and the output cropped back to %dx%d\n",
                lw0, lh0, DIT_TILE_LATENT, Wt_orig, Ht_orig, need_w, need_h, Wt_orig, Ht_orig);
        Ht = need_h;
        Wt = need_w;
        lh = (Ht + AE_FACTOR - 1) / AE_FACTOR;
        lw = (Wt + AE_FACTOR - 1) / AE_FACTOR;
    }
    fprintf(stderr, "vosr: latent %dx%d (%d ch)\n", lw, lh, LAT_CH);

    // [0,1] -> [-1,1] on the GPU. The encoder and DINOv2 used to consume a host copy of this
    // canvas (plus a second host copy of the [0,1] form for the dump): at 16K that is 6.4 GB of
    // host RAM and four full-canvas passes, and neither stage ever needs the pixels on the CPU.
    const size_t lq_elems = (size_t)3 * Ht * Wt;
    gpu::Buf& g_lq11 = ensure("pipe.lq11", sizeof(float) * lq_elems);
    if (!g_lq11.ok()) {
        fprintf(stderr, "vosr: working image allocation failed\n");
        return 1;
    }
    {
        KArgsScaleBias sb{};
        sb.n = (long)lq_elems;
        sb.scale = 2.0f;
        sb.bias = -1.0f;
        dev.begin();
        dev.dispatch("kernel_scale_bias_f32", (uint32_t)((lq_elems + 255) / 256), 1, 1, 256, 1, 1,
                     &sb, sizeof(sb), {lq_gpu->p, g_lq11.p});
        dev.commit();
    }
    stage_resize.end(&t.resize_ms, srows);

    // ---- DiT tile grid (latent space) ----
    const int lt_size = DIT_TILE_LATENT;
    const int lt_overlap = std::max(1, std::min(TILE_OVERLAP_PX / AE_FACTOR, lt_size - 1));
    if (cfg.tile_size != 0 && cfg.tile_size != DIT_TILE_LATENT * AE_FACTOR) {
        fprintf(stderr,
                "vosr: warning: --tile-size %d ignored, the DiT kernels implement the %d px "
                "training tile\n",
                cfg.tile_size, DIT_TILE_LATENT * AE_FACTOR);
    }
    std::vector<int> h_pos = make_tile_grid(lh, lt_size, lt_overlap, cfg.even_tiles);
    std::vector<int> w_pos = make_tile_grid(lw, lt_size, lt_overlap, cfg.even_tiles);
    std::vector<std::pair<int, int>> tiles;
    tiles.reserve(h_pos.size() * w_pos.size());
    for (int hi : h_pos) {
        for (int wi : w_pos) tiles.emplace_back(hi, wi);
    }
    const int ntiles = (int)tiles.size();
    fprintf(stderr, "vosr: dit grid %zux%zu (tile %d, overlap %d) = %d tiles, batch %d\n",
            h_pos.size(), w_pos.size(), lt_size, lt_overlap, ntiles,
            std::max(1, cfg.batch_tiles));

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

    if (!dump("lq_rgb01.bin", lq_gpu->p, (size_t)3 * Ht * Wt, sizeof(float)) ||
        !dump("lq_rgb.bin", g_lq11.p, (size_t)3 * Ht * Wt, sizeof(float))) {
        return 1;
    }

    // ---- VAE encode ----
    dev.set_profile_label("vae_encode");
    StageClock stage_enc(dev, "vae_encode");
    std::vector<float> latent((size_t)LAT_CH * lh * lw, 0.0f);
    run_vae_encode_tiled(dev, weights, g_lq11.as<float>(), Ht, Wt, latent.data(), lh, lw,
                         cfg.vae_tile_size);
    stage_enc.end(&t.vae_encode_ms, srows);
    if (!dump("vae_enc_latent.bin", latent.data(), latent.size(), sizeof(float))) {
        return 1;
    }

    // ---- DINOv2 + mlp_ca -> z_ca ----
    dev.set_profile_label("dinov2");
    StageClock stage_dino(dev, "dinov2");
    const bool dit_i8 = weights.has("dit.blocks.0.attn.qkv.weight") &&
                        weights.get("dit.blocks.0.attn.qkv.weight").dtype == "I8";
    const size_t zca_tile = (size_t)Z_CA_TOKENS * DIT_DIM;
    // The W8A8 checkpoint makes the f32 z_ca redundant (the DiT consumes the int8 form and its
    // per-token scale), so it is only stacked when a dump asks for it. Holding it costs 1.82 GB
    // of host RAM at 8K and 7.7 GB at 16K.
    const bool want_zca_f32 = !dit_i8 || !dump_dir.empty();
    std::vector<float> z_ca;
    std::vector<int8_t> z_ca_q;
    std::vector<float> z_ca_scale;
    if (want_zca_f32) z_ca.assign((size_t)ntiles * zca_tile, 0.0f);
    if (dit_i8) {
        z_ca_q.assign((size_t)ntiles * zca_tile, 0);
        z_ca_scale.assign((size_t)ntiles * Z_CA_TOKENS, 0.0f);
    }
    run_dinov2_and_mlp_ca_batched(dev, weights, g_lq11.as<float>(), Ht, Wt, tiles, lt_size,
                                  cfg.batch_tiles, want_zca_f32 ? z_ca.data() : nullptr,
                                  dit_i8 ? z_ca_q.data() : nullptr,
                                  dit_i8 ? z_ca_scale.data() : nullptr);
    stage_dino.end(&t.dinov2_ms, srows);
    if (want_zca_f32 && !dump("dino_z_ca.bin", z_ca.data(), z_ca.size(), sizeof(float))) {
        return 1;
    }

    // ---- initial noise ----
    std::vector<float> z((size_t)LAT_CH * lh * lw, 0.0f);
    if (!cfg.noise_file.empty()) {
        FILE* f = fopen(cfg.noise_file.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "vosr: cannot open noise file '%s'\n", cfg.noise_file.c_str());
            return 1;
        }
        const size_t got = fread(z.data(), sizeof(float), z.size(), f);
        fclose(f);
        if (got != z.size()) {
            fprintf(stderr, "vosr: noise file '%s' has %zu floats, expected %zu\n",
                    cfg.noise_file.c_str(), got, z.size());
            return 1;
        }
    } else {
        Rng rng((uint64_t)cfg.seed * 0x9E3779B97F4A7C15ull + 0x1234567ull);
        for (size_t i = 0; i < z.size(); ++i) z[i] = rng.gauss();
    }
    if (!dump("noise_z.bin", z.data(), z.size(), sizeof(float))) return 1;

    // ---- diffusion steps ----
    dev.set_profile_label("dit");
    StageClock stage_dit(dev, "dit");
    const int steps = std::max(1, cfg.infer_steps);
    std::vector<float> u((size_t)LAT_CH * lh * lw, 0.0f);
    for (int s = 0; s < steps; ++s) {
        const float t_cur = 1.0f - (float)s / (float)steps;
        const float t_next = 1.0f - (float)(s + 1) / (float)steps;
        const double t_dit = now_ms();
        run_dit_batched_step(dev, weights, latent.data(), z.data(), lh, lw, tiles, lt_size,
                             cfg.batch_tiles, t_cur, want_zca_f32 ? z_ca.data() : nullptr,
                             dit_i8 ? z_ca_q.data() : nullptr,
                             dit_i8 ? z_ca_scale.data() : nullptr, u.data());
        const float dt = t_cur - t_next;
        for (size_t i = 0; i < z.size(); ++i) z[i] -= dt * u[i];
        if (steps > 1) {
            fprintf(stderr, "vosr: step %d/%d t=%.4f dt=%.4f (%.1f ms)\n", s + 1, steps, t_cur,
                    dt, now_ms() - t_dit);
        }
    }
    stage_dit.end(&t.dit_ms, srows);
    if (!dump("dit_u_out.bin", u.data(), u.size(), sizeof(float)) ||
        !dump("sr_latent.bin", z.data(), z.size(), sizeof(float))) {
        return 1;
    }

    // ---- VAE decode: banded, straight into the quantised u8 canvas ----
    dev.set_profile_label("vae_decode");
    StageClock stage_dec(dev, "vae_decode");
    const int Oh = lh * AE_FACTOR;
    const int Ow = lw * AE_FACTOR;
    const size_t opix = (size_t)Oh * Ow;
    // The exact unpadded target extent (Wt_orig x Ht_orig) is the raster the writer consumes.
    const int out_w = std::min(Wt_orig, Ow);
    const int out_h = std::min(Ht_orig, Oh);
    // Host pixels are per call: a process-static buffer would be shared by every session and
    // every concurrent call in this process.  It is device-owned shared memory so the wavelet and
    // the nofix path write the finished raster directly; the caller's vector gets one copy.
    gpu::Buf& g_rgb = ensure("pipe.rgb", (size_t)3 * out_w * out_h);
    if (!g_rgb.ok()) {
        fprintf(stderr, "vosr: output raster allocation failed\n");
        return 1;
    }
    uint8_t* rgb = g_rgb.as<uint8_t>();

    // The wavelet colour fix quantises the decoded image to the 8 bit grid before blending, so
    // that path keeps the decoded image as a u8 canvas (3 bytes per pixel) instead of three f32
    // planes (12): the only full-canvas buffer the tail needs. Nothing else in the pipeline ever
    // materialises the restored canvas in f32.
    DecodeSink ds;
    ds.dev = &dev;
    ds.qt = cfg.wavelet_fix ? &ensure("pipe.qt", 3 * opix) : nullptr;
    ds.raster = rgb;
    ds.out_w = out_w;
    ds.out_h = out_h;
    ds.canvas_w = Ow;
    ds.canvas_h = Oh;
    ds.wavelet = cfg.wavelet_fix;
    ds.dump = nullptr;
    if (ds.qt && !ds.qt->ok()) {
        fprintf(stderr, "vosr: decoded canvas allocation failed\n");
        return 1;
    }
    if (!dump_dir.empty()) {
        const std::string dp = dump_dir + "/vae_dec_rgb.bin";
        ds.dump = fopen(dp.c_str(), "wb");
        if (!ds.dump) {
            fprintf(stderr, "vosr: cannot write '%s'\n", dp.c_str());
            return 1;
        }
    }
    run_vae_decode_tiled(dev, weights, z.data(), lh, lw, Oh, Ow, cfg.vae_tile_size,
                         decode_band_sink, &ds);
    if (ds.dump) {
        const bool closed = fclose(ds.dump) == 0;
        ds.dump = nullptr;
        if (!closed) {
            fprintf(stderr, "vosr: short write to the vae_dec_rgb dump\n");
            return 1;
        }
    }
    if (ds.dump_failed) return 1;
    stage_dec.end(&t.vae_decode_ms, srows);

    // ---- wavelet colour fix: strip based, in place on the u8 raster ----
    dev.set_profile_label("image");
    StageClock stage_img(dev, "wavelet+enc");
    if (cfg.wavelet_fix) {
        constexpr int R = 15;          // kWaveletRadius
        constexpr int kStrip = 512;    // output rows per strip
        const int tmp_rows = kStrip + 2 * R;
        gpu::Buf& g_tmp_t = ensure("pipe.wtmp_t", sizeof(float) * 3 * (size_t)tmp_rows * Ow);
        gpu::Buf& g_tmp_s = ensure("pipe.wtmp_s", sizeof(float) * 3 * (size_t)tmp_rows * Ow);
        if (!g_tmp_t.ok() || !g_tmp_s.ok()) {
            fprintf(stderr, "vosr: wavelet strip buffers allocation failed\n");
            return 1;
        }
        // the wavelet source is the working image itself unless it had to be resized
        gpu::Buf* wsrc = lq_gpu;
        gpu::Buf g_wsrc;
        if (Wt != Ow || Ht != Oh) {
            g_wsrc = ensure("pipe.wsrc", sizeof(float) * 3 * opix);
            if (!g_wsrc.ok()) {
                fprintf(stderr, "vosr: resized wavelet source allocation failed\n");
                return 1;
            }
            dev.begin();
            run_resize_rgb(dev, 3, Ht, Wt, Oh, Ow, lq_gpu->p, g_wsrc.p);
            dev.commit();
            wsrc = &g_wsrc;
        }
        const gpu::Buf& g_lut = ensure("pipe.glut", 256 * sizeof(float));
        if (!g_lut.ok()) {
            fprintf(stderr, "vosr: 8 bit grid table allocation failed\n");
            return 1;
        }
        memcpy(g_lut.p, grid_lut(), 256 * sizeof(float));
        for (int y0 = 0; y0 < Oh; y0 += kStrip) {
            const int y1 = std::min(y0 + kStrip, Oh);
            const int t0 = std::max(0, y0 - R);
            const int t1 = std::min(Oh, y1 + R);
            KArgsWaveletBand wv{};
            wv.C = 3;
            wv.H = Oh;
            wv.W = Ow;
            wv.plane = Oh * Ow;
            wv.tmp_rows = t1 - t0;
            wv.tmp_y0 = t0;
            wv.y0 = t0;
            wv.ny = t1 - t0;
            wv.dst_w = out_w;
            wv.dst_h = out_h;
            dev.begin();
            dev.dispatch("kernel_wavelet_blur_h_band", (uint32_t)(t1 - t0), 1, 1, 256, 1, 1, &wv,
                         sizeof(wv), {ds.qt->p, wsrc->p, g_tmp_t.p, g_tmp_s.p, g_lut.p});
            // The vertical pass indexes the staged window from tmp_y0 and produces the strip's own
            // rows, so only its dispatch origin moves.
            wv.y0 = y0;
            wv.ny = y1 - y0;
            dev.dispatch("kernel_wavelet_blur_v_combine_band", (uint32_t)(y1 - y0), 1, 1, 256, 1,
                         1, &wv, sizeof(wv),
                         {g_tmp_t.p, g_tmp_s.p, ds.qt->p, g_lut.p, rgb});
            dev.commit();
        }
    }
    t.wavelet_ms = stage_img.end(nullptr, srows);

    t.total_gpu_ms = t.vae_encode_ms + t.dinov2_ms + t.dit_ms + t.vae_decode_ms + t.wavelet_ms;
    t.total_wall_ms = now_ms() - started_ms;
    print_stage_stats(stat_rows);
    out_rgb->assign(rgb, rgb + (size_t)3 * out_w * out_h);
    *result_w = out_w;
    *result_h = out_h;
    if (timings) *timings = t;
    return 0;
}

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
    // resident, the pipelines are already compiled after the first image, and the named scratch
    // buffers only grow when a later image is larger.
    auto process_one = [&](size_t idx, VosrTimings& acc) -> int {
        const double t_pass = now_ms();
        VosrTimings t;
        const std::string& in_path = opt.inputs[idx];
        const std::string& out_path = opt.outputs[idx];
        const std::string dump_dir =
            opt.cfg.dump_dir.empty() ? std::string()
                                     : (nimg > 1 ? opt.cfg.dump_dir + "/img" + std::to_string(idx)
                                                 : opt.cfg.dump_dir);
        {
            const size_t slash = out_path.find_last_of('/');
            if (slash != std::string::npos && slash > 0) ensure_dir(out_path.substr(0, slash));
        }
        std::vector<float> src01;
        int W0 = 0, H0 = 0;
        if (!load_image_rgb(in_path, src01, W0, H0)) return 1;
        std::vector<uint8_t> rgb;
        int out_w = 0, out_h = 0;
        if (run_image_core(dev, weights, src01.data(), W0, H0, opt.cfg, dump_dir, t_pass, &rgb,
                           &out_w, &out_h, &t) != 0) {
            return 1;
        }

        const double t_save = now_ms();
        if (!save_image_rgb(out_path, rgb.data(), out_w, out_h)) return 1;
        t.save_ms = now_ms() - t_save;
        t.total_wall_ms = now_ms() - t_pass;
        fprintf(stderr, "vosr: wrote %s (%dx%d)\n", out_path.c_str(), out_w, out_h);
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
