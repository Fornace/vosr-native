// In-process C ABI over the VOSR pipeline (src/vosr_lib.h).
//
// This file owns only the boundary: session lifetime (one device plus one weight file), the
// generation.json recipe binding, and RGB8 <-> planar f32 conversion. The restoration itself is
// run_image_core in src/pipeline.mm, the same code the command line tool runs.
#include "vosr_lib.h"

#import <Foundation/Foundation.h>

#include "vosr_fail.h"
#include "vosr_model.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct vosr_session {
    vosr::gpu::Device dev;
    vosr::SafetensorsFile weights;
    std::string device_name;
    std::string weights_sha256; // of the mapped bytes, computed once at open
};

namespace {

void set_err(char* err, size_t err_len, const char* fmt, ...) {
    if (!err || err_len == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

// generation.json through Foundation, which this producer already links: the recipe is the
// installed model's own declaration, read as typed members. No defaults and no guessed values:
// a missing or mistyped member rejects the recipe.
bool integer_member(NSDictionary* object, NSString* key, NSString* what, int64_t lo, int64_t hi,
                    int32_t* out, char* err, size_t err_len) {
    id value = object[key];
    if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
        set_err(err, err_len, "generation.json %s has no integer %s", what.UTF8String,
                key.UTF8String);
        return false;
    }
    const double number = [value doubleValue];
    if (!isfinite(number) || number != floor(number) || number < (double)lo || number > (double)hi) {
        set_err(err, err_len, "generation.json %s.%s = %s is not an integer in %lld..%lld",
                what.UTF8String, key.UTF8String, [[value description] UTF8String], (long long)lo,
                (long long)hi);
        return false;
    }
    *out = (int32_t)(int64_t)number;
    return true;
}

NSDictionary* object_member(NSDictionary* root, NSString* key, char* err, size_t err_len) {
    id value = root[key];
    if (![value isKindOfClass:[NSDictionary class]]) {
        set_err(err, err_len, "generation.json has no %s object", key.UTF8String);
        return nil;
    }
    return (NSDictionary*)value;
}

} // namespace


extern "C" {

int vosr_settings_from_generation_json(const char* path, vosr_settings* out, char* err,
                                       size_t err_len) {
    if (!path || !out) {
        set_err(err, err_len, "vosr_settings_from_generation_json needs a path and an output");
        return VOSR_BAD_ARGUMENT;
    }
    @autoreleasepool {
        NSData* bytes = [NSData dataWithContentsOfFile:@(path)];
        if (!bytes) {
            set_err(err, err_len, "cannot read '%s'", path);
            return VOSR_ERROR;
        }
        NSError* parse_error = nil;
        id root = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:&parse_error];
        if (![root isKindOfClass:[NSDictionary class]]) {
            set_err(err, err_len, "'%s' is not a JSON object: %s", path,
                    parse_error ? parse_error.localizedDescription.UTF8String : "invalid JSON");
            return VOSR_ERROR;
        }
        NSDictionary* document = (NSDictionary*)root;
        NSDictionary* tiling = object_member(document, @"tiling", err, err_len);
        NSDictionary* sampling = object_member(document, @"sampling", err, err_len);
        NSDictionary* post = object_member(document, @"postprocess", err, err_len);
        if (!tiling || !sampling || !post) return VOSR_ERROR;

        vosr_settings settings{};
        // The recipe declares tiling and sampling; upscale is the caller's working scale.
        settings.upscale = 1;
        if (!integer_member(tiling, @"tile_size", @"tiling", 1, INT32_MAX, &settings.tile_size,
                            err, err_len) ||
            !integer_member(tiling, @"tile_overlap", @"tiling", 0, INT32_MAX,
                            &settings.tile_overlap, err, err_len) ||
            !integer_member(tiling, @"vae_tile_size", @"tiling", 0, INT32_MAX,
                            &settings.vae_tile_size, err, err_len) ||
            !integer_member(tiling, @"vae_tile_overlap", @"tiling", 0, INT32_MAX,
                            &settings.vae_tile_overlap, err, err_len) ||
            !integer_member(tiling, @"batch_tiles", @"tiling", 1, INT32_MAX, &settings.batch_tiles,
                            err, err_len) ||
            !integer_member(sampling, @"infer_steps", @"sampling", 1, INT32_MAX,
                            &settings.infer_steps, err, err_len)) {
            return VOSR_ERROR;
        }
        // The DiT kernels implement the 64 latent px training tile (512 px at factor 8); another
        // tile would silently change the model's geometry.
        if (settings.tile_size != 512) {
            set_err(err, err_len,
                    "generation.json tile_size %d is not usable: the DiT kernels implement the "
                    "512 px tile",
                    settings.tile_size);
            return VOSR_ERROR;
        }
        id seed = sampling[@"seed"];
        if (![seed isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)seed) == CFBooleanGetTypeID() ||
            [seed doubleValue] != floor([seed doubleValue]) || [seed doubleValue] < 0 ||
            [seed doubleValue] > (double)UINT32_MAX) {
            set_err(err, err_len, "generation.json sampling has no seed in 0..%u", UINT32_MAX);
            return VOSR_ERROR;
        }
        settings.seed = (uint32_t)[seed doubleValue];
        id colour = post[@"color_fix"];
        if (![colour isKindOfClass:[NSString class]]) {
            set_err(err, err_len, "generation.json postprocess has no string color_fix");
            return VOSR_ERROR;
        }
        if ([colour hasPrefix:@"wavelet"]) {
            settings.wavelet_fix = 1;
        } else if ([colour isEqualToString:@"none"] || [colour isEqualToString:@"nofix"]) {
            settings.wavelet_fix = 0;
        } else {
            set_err(err, err_len, "unsupported generation.json color_fix '%s'",
                    [colour UTF8String]);
            return VOSR_ERROR;
        }
        *out = settings;
        return VOSR_OK;
    }
}

int vosr_session_open(const char* weights_path, const char* metallib_path,
                      vosr_session** out_session, char* err, size_t err_len) {
    if (out_session) *out_session = nullptr;
    if (!weights_path || !metallib_path || !out_session) {
        set_err(err, err_len, "vosr_session_open needs weights, metallib and an output session");
        return VOSR_BAD_ARGUMENT;
    }
    vosr_session* s = new vosr_session();
    if (!s->dev.init(metallib_path)) {
        set_err(err, err_len, "Metal initialisation failed for metallib '%s'", metallib_path);
        delete s;
        return VOSR_ERROR;
    }
    try {
        if (!s->weights.load(weights_path, s->dev)) {
            set_err(err, err_len, "cannot load weights '%s'", weights_path);
            delete s;
            return VOSR_ERROR;
        }
    } catch (const vosr::Error& failure) {
        set_err(err, err_len, "%s", failure.message.c_str());
        delete s;
        return VOSR_ERROR;
    }
    s->device_name = s->dev.device_name();
    // One hash of the mapped weights per session: the digest that identity reports.
    s->weights_sha256 = s->weights.mapped_sha256();
    fprintf(stderr, "vosr_lib: %s, weights %.1f MiB sha256 %s\n", s->device_name.c_str(),
            (double)s->weights.file_bytes() / (1024.0 * 1024.0), s->weights_sha256.c_str());
    *out_session = s;
    return VOSR_OK;
}

void vosr_session_close(vosr_session* session) { delete session; }

const char* vosr_device_name(const vosr_session* session) {
    return session ? session->device_name.c_str() : "";
}

const char* vosr_session_weights_sha256(const vosr_session* session) {
    return session ? session->weights_sha256.c_str() : "";
}

int vosr_upscale_rgb8(vosr_session* session, const uint8_t* rgb, int32_t width, int32_t height,
                      int32_t stride, const vosr_settings* settings, uint8_t** out_rgb,
                      int32_t* out_width, int32_t* out_height, vosr_timings* timings, char* err,
                      size_t err_len) {
    if (out_rgb) *out_rgb = nullptr;
    if (out_width) *out_width = 0;
    if (out_height) *out_height = 0;
    if (!session) {
        set_err(err, err_len, "vosr_upscale_rgb8 needs an open session");
        return VOSR_BAD_ARGUMENT;
    }
    if (!rgb || width <= 0 || height <= 0 || !out_rgb || !out_width || !out_height) {
        set_err(err, err_len, "vosr_upscale_rgb8 needs RGB pixels, positive dimensions and outputs");
        return VOSR_BAD_ARGUMENT;
    }
    const int64_t needed_stride = (int64_t)width * 3;
    if (stride < needed_stride) {
        set_err(err, err_len, "row stride %d is below width*3 = %lld", stride,
                (long long)needed_stride);
        return VOSR_BAD_ARGUMENT;
    }
    if (!settings) {
        set_err(err, err_len,
                "settings are required: load them with vosr_settings_from_generation_json");
        return VOSR_BAD_ARGUMENT;
    }
    const vosr_settings s = *settings;
    // Constraints the kernel and the requested canvas actually impose.
    if (s.tile_size != 512) {
        set_err(err, err_len, "tile_size %d is not usable: the DiT kernels implement the 512 px tile",
                s.tile_size);
        return VOSR_BAD_ARGUMENT;
    }
    if (s.tile_overlap < 0) {
        set_err(err, err_len, "tile_overlap %d must be nonnegative", s.tile_overlap);
        return VOSR_BAD_ARGUMENT;
    }
    if (s.vae_tile_size < 0 || s.vae_tile_overlap < 0) {
        set_err(err, err_len, "vae tiling must be nonnegative (0 = untiled), got tile %d overlap %d",
                s.vae_tile_size, s.vae_tile_overlap);
        return VOSR_BAD_ARGUMENT;
    }
    if (s.infer_steps < 1 || s.batch_tiles < 1) {
        set_err(err, err_len, "infer_steps %d and batch_tiles %d must be positive", s.infer_steps,
                s.batch_tiles);
        return VOSR_BAD_ARGUMENT;
    }
    if (s.upscale < 1) {
        set_err(err, err_len, "upscale %d must be positive", s.upscale);
        return VOSR_BAD_ARGUMENT;
    }
    const int64_t canvas_w = (int64_t)width * s.upscale;
    const int64_t canvas_h = (int64_t)height * s.upscale;
    if (canvas_w > INT32_MAX || canvas_h > INT32_MAX ||
        canvas_w * canvas_h > (int64_t)PTRDIFF_MAX / 3) {
        set_err(err, err_len, "restored canvas %lldx%lld does not fit the output buffer",
                (long long)canvas_w, (long long)canvas_h);
        return VOSR_BAD_ARGUMENT;
    }

    vosr::VosrConfig cfg;
    cfg.upscale = s.upscale;
    cfg.tile_size = s.tile_size;
    cfg.tile_overlap = s.tile_overlap;
    cfg.vae_tile_size = s.vae_tile_size;
    cfg.vae_tile_overlap = s.vae_tile_overlap;
    cfg.batch_tiles = s.batch_tiles;
    cfg.infer_steps = s.infer_steps;
    cfg.seed = s.seed;
    cfg.wavelet_fix = s.wavelet_fix != 0;

    // RGB8 -> planar f32 [0,1], the range the resize stage consumes.
    std::vector<float> src01((size_t)3 * width * height);
    for (int c = 0; c < 3; ++c) {
        float* plane = src01.data() + (size_t)c * width * height;
        for (int32_t y = 0; y < height; ++y) {
            const uint8_t* row = rgb + (size_t)y * stride;
            for (int32_t x = 0; x < width; ++x) plane[(size_t)y * width + x] = (float)row[x * 3 + c] / 255.0f;
        }
    }

    const double started = vosr::now_ms();
    std::vector<uint8_t> out;
    int32_t w = 0, h = 0;
    vosr::VosrTimings t;
    int rc = 0;
    try {
        rc = vosr::run_image_core(session->dev, session->weights, src01.data(), width, height, cfg,
                                  std::string(), started, &out, &w, &h, &t);
    } catch (const vosr::Error& failure) {
        set_err(err, err_len, "%s", failure.message.c_str());
        return VOSR_ERROR;
    }
    if (rc != 0) {
        set_err(err, err_len, "vosr stage failed with status %d (see the producer diagnostics)", rc);
        return VOSR_ERROR;
    }
    if (out.size() != (size_t)3 * w * h || w <= 0 || h <= 0) {
        set_err(err, err_len, "pipeline returned %zu bytes for %dx%d pixels", out.size(), w, h);
        return VOSR_ERROR;
    }
    uint8_t* pixels = (uint8_t*)malloc(out.size());
    if (!pixels) {
        set_err(err, err_len, "cannot allocate %zu output bytes", out.size());
        return VOSR_ERROR;
    }
    memcpy(pixels, out.data(), out.size());
    if (timings) {
        timings->resize_ms = t.resize_ms;
        timings->vae_encode_ms = t.vae_encode_ms;
        timings->dinov2_ms = t.dinov2_ms;
        timings->dit_ms = t.dit_ms;
        timings->vae_decode_ms = t.vae_decode_ms;
        timings->wavelet_ms = t.wavelet_ms;
        timings->stage_ms = t.total_gpu_ms;
        timings->wall_ms = t.total_wall_ms;
    }
    *out_rgb = pixels;
    *out_width = w;
    *out_height = h;
    return VOSR_OK;
}

void vosr_image_free(uint8_t* pixels) { free(pixels); }

} // extern "C"
