// C ABI for in-process VOSR 2.0 use (Swift, Objective-C, C).
//
// One session owns one Metal device and one loaded weight file; every call reuses them, so a
// host that restores many crops pays the weight load and pipeline compile once. The engine reads
// and writes raw RGB8 pixels: no image file is written and no process is spawned.
//
// Thread safety: a session is not thread safe. Serialise calls per session; separate sessions are
// independent devices. Fatal device or weight-contract failures inside the stages abort with the
// diagnostic on stderr, as the command line tool always did; every caller mistake this ABI can
// see (paths, dimensions, stride, settings) is reported through `err` with a nonzero status.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vosr_session vosr_session;

enum { VOSR_OK = 0, VOSR_ERROR = 1, VOSR_BAD_ARGUMENT = 2 };

// Recipe and geometry, normally loaded from the installed model's generation.json so the host
// never invents settings. `upscale` scales the input before restoration: an HxW crop comes back
// at (H*upscale)x(W*upscale).
typedef struct vosr_settings {
    int32_t upscale;
    int32_t tile_size; // the DiT kernels implement the 512 px tile only
    int32_t tile_overlap;
    int32_t vae_tile_size;
    int32_t vae_tile_overlap;
    int32_t batch_tiles;
    int32_t infer_steps;
    uint32_t seed;
    int32_t wavelet_fix; // 1 = generation.json "wavelet" colour fix, 0 = none
} vosr_settings;

// Stage timings of one call, milliseconds. `stage_ms` sums the GPU stages; `wall_ms` is the whole
// call including host geometry and transfers.
typedef struct vosr_timings {
    double resize_ms;
    double vae_encode_ms;
    double dinov2_ms;
    double dit_ms;
    double vae_decode_ms;
    double wavelet_ms;
    double stage_ms;
    double wall_ms;
} vosr_timings;

// Producer defaults (512/64 tiles, 512/64 VAE tiles, batch 8, one step, seed 42, wavelet fix).
int vosr_settings_default(vosr_settings* out, char* err, size_t err_len);

// Read tiling, sampling and postprocess from a generation.json produced with the weights.
// Unsupported or missing values are an error; nothing is guessed.
int vosr_settings_from_generation_json(const char* path, vosr_settings* out, char* err,
                                       size_t err_len);

// Opens a session on the given weights and metallib. On failure `*out_session` is NULL and `err`
// holds the reason.
int vosr_session_open(const char* weights_path, const char* metallib_path,
                      vosr_session** out_session, char* err, size_t err_len);
void vosr_session_close(vosr_session* session);

// The Metal device the session runs on (borrowed, valid until close).
const char* vosr_device_name(const vosr_session* session);

// Restores one RGB8 image. `stride` is the input row stride in bytes (>= width*3); output is
// tightly packed, (height*upscale) rows of (width*upscale) RGB pixels, released with
// vosr_image_free. `settings` may be NULL for the producer defaults. On failure the output
// pointers stay NULL and `err` holds the reason or the failing stage.
int vosr_upscale_rgb8(vosr_session* session, const uint8_t* rgb, int32_t width, int32_t height,
                      int32_t stride, const vosr_settings* settings, uint8_t** out_rgb,
                      int32_t* out_width, int32_t* out_height, vosr_timings* timings, char* err,
                      size_t err_len);

void vosr_image_free(uint8_t* pixels);

#ifdef __cplusplus
}
#endif
