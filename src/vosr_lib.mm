// In-process C ABI over the VOSR pipeline (src/vosr_lib.h).
//
// This file owns only the boundary: session lifetime (one device plus one weight file), the
// generation.json recipe binding, and RGB8 <-> planar f32 conversion. The restoration itself is
// run_image_core in src/pipeline.mm, the same code the command line tool runs.
#include "vosr_lib.h"

#include "vosr_model.h"

#include <algorithm>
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
};

namespace {

void set_err(char* err, size_t err_len, const char* fmt, ...) {
    if (!err || err_len == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_len, fmt, ap);
    va_end(ap);
}

// ---------------------------------------------------------------------------
// generation.json reader: a small JSON value tree, enough to bind the recipe fields by name
// instead of scanning text. Missing or mistyped fields are errors at the call below.
// ---------------------------------------------------------------------------

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    const Json* field(const char* name) const {
        for (const auto& f : fields) {
            if (f.first == name) return &f.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p;
    const char* end;
    std::string error;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool fail(const char* why) {
        if (error.empty()) error = why;
        return false;
    }
    bool parse_string(std::string& out) {
        ws();
        if (p >= end || *p != '"') return fail("expected a string");
        ++p;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                switch (*p) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u': {
                    // Recipe fields are ASCII; keep non-ASCII escapes as they are.
                    if (p + 4 >= end) return fail("truncated \\u escape");
                    out.append("\\u");
                    out.append(p + 1, 4);
                    p += 4;
                    break;
                }
                default: out.push_back(*p); break;
                }
                ++p;
                continue;
            }
            out.push_back(*p++);
        }
        if (p >= end) return fail("unterminated string");
        ++p;
        return true;
    }
    bool parse_number(double& out) {
        ws();
        const char* start = p;
        char* next = nullptr;
        out = strtod(start, &next);
        if (next == start) return fail("expected a number");
        p = next;
        return true;
    }
    bool parse_value(Json& v) {
        ws();
        if (p >= end) return fail("unexpected end of input");
        switch (*p) {
        case '{': {
            v.kind = Json::Object;
            ++p;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                Json child;
                if (!parse_value(child)) return false;
                v.fields.emplace_back(std::move(key), std::move(child));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
            return fail("unterminated object");
        }
        case '[': {
            v.kind = Json::Array;
            ++p;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                Json child;
                if (!parse_value(child)) return false;
                v.items.push_back(std::move(child));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
            return fail("unterminated array");
        }
        case '"':
            v.kind = Json::String;
            return parse_string(v.text);
        case 't':
            if (end - p < 4 || strncmp(p, "true", 4) != 0) return fail("invalid literal");
            p += 4;
            v.kind = Json::Bool;
            v.boolean = true;
            return true;
        case 'f':
            if (end - p < 5 || strncmp(p, "false", 5) != 0) return fail("invalid literal");
            p += 5;
            v.kind = Json::Bool;
            return true;
        case 'n':
            if (end - p < 4 || strncmp(p, "null", 4) != 0) return fail("invalid literal");
            p += 4;
            v.kind = Json::Null;
            return true;
        default:
            v.kind = Json::Number;
            return parse_number(v.number);
        }
    }
};

bool read_file(const char* path, std::string& out) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char buf[65536];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    const bool ok = ferror(f) == 0;
    fclose(f);
    return ok;
}

const Json* object_field(const Json& root, const char* a, const char* b, const char* what,
                         char* err, size_t err_len) {
    const Json* node = &root;
    for (const char* name : {a, b}) {
        if (!name) continue;
        const Json* next = node->field(name);
        if (!next || next->kind != Json::Object) {
            set_err(err, err_len, "generation.json has no %s object (%s)", what, name);
            return nullptr;
        }
        node = next;
    }
    return node;
}

bool int_field(const Json* node, const char* name, const char* what, int64_t lo, int64_t hi,
               int32_t* out, char* err, size_t err_len) {
    const Json* v = node->field(name);
    if (!v || v->kind != Json::Number) {
        set_err(err, err_len, "generation.json %s has no numeric %s", what, name);
        return false;
    }
    const double n = v->number;
    if (n != (double)(int64_t)n || (int64_t)n < lo || (int64_t)n > hi) {
        set_err(err, err_len, "generation.json %s.%s = %g is outside %lld..%lld", what, name, n,
                (long long)lo, (long long)hi);
        return false;
    }
    *out = (int32_t)(int64_t)n;
    return true;
}

} // namespace

extern "C" {

int vosr_settings_default(vosr_settings* out, char* err, size_t err_len) {
    if (!out) {
        set_err(err, err_len, "vosr_settings_default needs an output struct");
        return VOSR_BAD_ARGUMENT;
    }
    const vosr::VosrConfig d;
    out->upscale = d.upscale;
    out->tile_size = d.tile_size;
    out->tile_overlap = d.tile_overlap;
    out->vae_tile_size = d.vae_tile_size;
    out->vae_tile_overlap = d.vae_tile_overlap;
    out->batch_tiles = d.batch_tiles;
    out->infer_steps = d.infer_steps;
    out->seed = d.seed;
    out->wavelet_fix = d.wavelet_fix ? 1 : 0;
    return VOSR_OK;
}

int vosr_settings_from_generation_json(const char* path, vosr_settings* out, char* err,
                                       size_t err_len) {
    if (!path || !out) {
        set_err(err, err_len, "vosr_settings_from_generation_json needs a path and an output");
        return VOSR_BAD_ARGUMENT;
    }
    std::string text;
    if (!read_file(path, text)) {
        set_err(err, err_len, "cannot read '%s'", path);
        return VOSR_ERROR;
    }
    JsonParser parser{text.data(), text.data() + text.size(), {}};
    Json root;
    if (!parser.parse_value(root) || root.kind != Json::Object) {
        set_err(err, err_len, "'%s' is not a JSON object: %s", path,
                parser.error.empty() ? "invalid JSON" : parser.error.c_str());
        return VOSR_ERROR;
    }
    const Json* tiling = object_field(root, "tiling", nullptr, "tiling", err, err_len);
    if (!tiling) return VOSR_ERROR;
    const Json* sampling = object_field(root, "sampling", nullptr, "sampling", err, err_len);
    if (!sampling) return VOSR_ERROR;
    const Json* post = object_field(root, "postprocess", nullptr, "postprocess", err, err_len);
    if (!post) return VOSR_ERROR;

    vosr_settings s{};
    if (vosr_settings_default(&s, err, err_len) != VOSR_OK) return VOSR_ERROR;
    s.upscale = 1; // not a recipe field: the caller picks the working scale
    if (!int_field(tiling, "tile_size", "tiling", 1, 8192, &s.tile_size, err, err_len) ||
        !int_field(tiling, "tile_overlap", "tiling", 0, 8191, &s.tile_overlap, err, err_len) ||
        !int_field(tiling, "vae_tile_size", "tiling", 0, 16384, &s.vae_tile_size, err, err_len) ||
        !int_field(tiling, "vae_tile_overlap", "tiling", 0, 16383, &s.vae_tile_overlap, err,
                   err_len) ||
        !int_field(tiling, "batch_tiles", "tiling", 1, 64, &s.batch_tiles, err, err_len) ||
        !int_field(sampling, "infer_steps", "sampling", 1, 64, &s.infer_steps, err, err_len)) {
        return VOSR_ERROR;
    }
    {
        const Json* seed = sampling->field("seed");
        if (!seed || seed->kind != Json::Number || seed->number != (double)(uint32_t)seed->number) {
            set_err(err, err_len, "generation.json sampling has no unsigned integer seed");
            return VOSR_ERROR;
        }
        s.seed = (uint32_t)seed->number;
    }
    {
        const Json* colour = post->field("color_fix");
        if (!colour || colour->kind != Json::String) {
            set_err(err, err_len, "generation.json postprocess has no string color_fix");
            return VOSR_ERROR;
        }
        const std::string& mode = colour->text;
        if (mode.rfind("wavelet", 0) == 0) {
            s.wavelet_fix = 1;
        } else if (mode == "none" || mode == "nofix") {
            s.wavelet_fix = 0;
        } else {
            set_err(err, err_len, "unsupported generation.json color_fix '%s'", mode.c_str());
            return VOSR_ERROR;
        }
    }
    if (s.tile_size != 512) {
        set_err(err, err_len,
                "generation.json tile_size %d is not usable: the DiT kernels implement the 512 px "
                "tile",
                s.tile_size);
        return VOSR_ERROR;
    }
    *out = s;
    return VOSR_OK;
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
    if (!s->weights.load(weights_path, s->dev)) {
        set_err(err, err_len, "cannot load weights '%s'", weights_path);
        delete s;
        return VOSR_ERROR;
    }
    s->device_name = s->dev.device_name();
    fprintf(stderr, "vosr_lib: %s, weights %.1f MiB\n", s->device_name.c_str(),
            (double)s->weights.file_bytes() / (1024.0 * 1024.0));
    *out_session = s;
    return VOSR_OK;
}

void vosr_session_close(vosr_session* session) { delete session; }

const char* vosr_device_name(const vosr_session* session) {
    return session ? session->device_name.c_str() : "";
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
    vosr_settings s{};
    if (settings) {
        s = *settings;
    } else if (vosr_settings_default(&s, err, err_len) != VOSR_OK) {
        return VOSR_ERROR;
    }
    if (s.upscale < 1 || s.upscale > 8) {
        set_err(err, err_len, "upscale %d is outside 1..8", s.upscale);
        return VOSR_BAD_ARGUMENT;
    }
    if (s.infer_steps < 1 || s.batch_tiles < 1 || s.tile_overlap < 0 || s.vae_tile_overlap < 0 ||
        s.vae_tile_size < 0) {
        set_err(err, err_len, "invalid settings (steps %d, batch %d, overlaps %d/%d, vae tile %d)",
                s.infer_steps, s.batch_tiles, s.tile_overlap, s.vae_tile_overlap, s.vae_tile_size);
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
    const int rc = vosr::run_image_core(session->dev, session->weights, src01.data(), width, height,
                                        cfg, std::string(), started, &out, &w, &h, &t);
    if (rc != 0) {
        set_err(err, err_len, "vosr stage failed with status %d (see the producer diagnostics)",
                rc);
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
