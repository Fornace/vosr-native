// ===========================================================================
// vosr-native CLI: one-step VOSR (Qwen-Image 2D VAE + DINOv2-L + LightningDiT
// 1.4B) on Metal.
//
//   build/vosr-native -c weights.safetensors -i in.png -o out.png [options]
//
// Implemented by vosr::run_vosr in src/pipeline.mm.
// ===========================================================================

#import <Foundation/Foundation.h>

#include "vosr_fail.h"
#include "vosr_model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

void usage(const char* argv0) {
    fprintf(stderr,
            "usage: %s [-c <weights.safetensors>] -i <in> -o <out> [-i <in> -o <out> ...] [options]\n"
            "\n"
            "  -c, --checkpoint PATH     packed weights (default ~/Models/vosr2-current/vosr2_w8a8_convrot.safetensors)\n"
            "  -i, --input PATH          low quality input image (repeatable, one -o each)\n"
            "  -o, --output PATH         output image (.png or .jpg), pairs with the previous -i\n"
            "      --metallib PATH       metallib (default build/vosr.metallib or ~/Models/vosr2-current/vosr.metallib)\n"
            "  -u, --upscale N           input upscale factor before restoration (default 1)\n"
            "      --tile-size N         DiT pixel tile size, 0 disables tiling (default 512)\n"
            "      --tile-overlap N      DiT pixel tile overlap (default 32; 64 is the 96-tile 4K grid)\n"
            "      --vae-tile-size N     VAE pixel tile size, 0 disables tiling (default 512)\n"
            "      --vae-tile-overlap N  VAE pixel tile overlap (default 32)\n"
            "      --batch-tiles N       tiles per DINOv2 / DiT batch (default 8)\n"
            "      --infer-steps N       flow matching steps (default 1)\n"
            "      --seed N              noise seed (default 42)\n"
            "      --noise-file PATH     raw float32 [16,lh,lw] noise for exact parity\n"
            "      --dump-dir DIR        write float32 intermediate tensors\n"
            "      --align METHOD        wavelet | nofix (default wavelet)\n"
            "      --even-tiles          evenly spaced tile starts instead of tail snapping\n"
            "      --warmup              run the whole input list twice, time the second pass\n"
            "  -h, --help                this message\n",
            argv0);
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        vosr::RunOptions opt;
        bool explicit_metallib = false;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&](const char* what) -> const char* {
                if (i + 1 >= argc) {
                    fprintf(stderr, "vosr-native: %s needs a value\n", what);
                    std::exit(2);
                }
                return argv[++i];
            };
            if (a == "-c" || a == "--checkpoint") {
                opt.weights_path = val(a.c_str());
            } else if (a == "-i" || a == "--input") {
                opt.inputs.push_back(val(a.c_str()));
            } else if (a == "-o" || a == "--output") {
                opt.outputs.push_back(val(a.c_str()));
            } else if (a == "--metallib") {
                opt.metallib_path = val(a.c_str());
                explicit_metallib = true;
            } else if (a == "-u" || a == "--upscale") {
                opt.cfg.upscale = std::atoi(val(a.c_str()));
            } else if (a == "--tile-size") {
                opt.cfg.tile_size = std::atoi(val(a.c_str()));
            } else if (a == "--tile-overlap") {
                opt.cfg.tile_overlap = std::atoi(val(a.c_str()));
            } else if (a == "--vae-tile-size") {
                opt.cfg.vae_tile_size = std::atoi(val(a.c_str()));
            } else if (a == "--vae-tile-overlap") {
                opt.cfg.vae_tile_overlap = std::atoi(val(a.c_str()));
            } else if (a == "--batch-tiles") {
                opt.cfg.batch_tiles = std::atoi(val(a.c_str()));
            } else if (a == "--infer-steps") {
                opt.cfg.infer_steps = std::atoi(val(a.c_str()));
            } else if (a == "--seed") {
                opt.cfg.seed = (uint32_t)std::strtoul(val(a.c_str()), nullptr, 10);
            } else if (a == "--noise-file") {
                opt.cfg.noise_file = val(a.c_str());
            } else if (a == "--dump-dir") {
                opt.cfg.dump_dir = val(a.c_str());
            } else if (a == "--align") {
                const std::string m = val(a.c_str());
                if (m == "wavelet") {
                    opt.cfg.wavelet_fix = true;
                } else if (m == "nofix") {
                    opt.cfg.wavelet_fix = false;
                } else {
                    fprintf(stderr, "vosr-native: unknown --align '%s' (wavelet | nofix)\n",
                            m.c_str());
                    return 2;
                }
            } else if (a == "--even-tiles") {
                opt.cfg.even_tiles = true;
            } else if (a == "--warmup") {
                opt.warmup = true;
            } else if (a == "-h" || a == "--help") {
                usage(argv[0]);
                return 0;
            } else {
                fprintf(stderr, "vosr-native: unknown option '%s'\n", a.c_str());
                usage(argv[0]);
                return 2;
            }
        }

        const char* home = std::getenv("HOME");
        const std::string home_str = home ? home : "";
        if (opt.weights_path.empty() && !home_str.empty()) {
            opt.weights_path = home_str + "/Models/vosr2-current/vosr2_w8a8_convrot.safetensors";
        }
        if (!explicit_metallib) {
            NSFileManager* fm = [NSFileManager defaultManager];
            auto exists = [&](const std::string& p) -> bool {
                return !p.empty() && [fm fileExistsAtPath:[NSString stringWithUTF8String:p.c_str()]];
            };
            std::string bin_dir;
            if (argv[0]) {
                const std::string a0(argv[0]);
                const size_t sl = a0.find_last_of('/');
                if (sl != std::string::npos) bin_dir = a0.substr(0, sl);
            }
            if (exists("build/vosr.metallib")) {
                opt.metallib_path = "build/vosr.metallib";
            } else if (!bin_dir.empty() && exists(bin_dir + "/vosr.metallib")) {
                opt.metallib_path = bin_dir + "/vosr.metallib";
            } else if (!home_str.empty() && exists(home_str + "/Models/vosr2-current/vosr.metallib")) {
                opt.metallib_path = home_str + "/Models/vosr2-current/vosr.metallib";
            } else {
                opt.metallib_path = "build/vosr.metallib";
            }
        }

        if (opt.weights_path.empty() || opt.inputs.empty() || opt.outputs.empty()) {
            usage(argv[0]);
            return 2;
        }
        if (opt.inputs.size() != opt.outputs.size()) {
            fprintf(stderr, "vosr-native: %zu inputs but %zu outputs; give one -o per -i\n",
                    opt.inputs.size(), opt.outputs.size());
            return 2;
        }

        vosr::VosrTimings tm;
        // Fatal stage failures print their diagnostic (src/vosr_fail.h) and unwind here: the tool
        // exits nonzero instead of aborting, and an in-process caller gets the same text as a status.
        int rc = 0;
        try {
            rc = vosr::run_vosr(opt, &tm);
        } catch (const vosr::Error&) {
            return 1;
        } catch (const std::exception& error) {
            fprintf(stderr, "vosr-native: %s\n", error.what());
            return 1;
        }
        if (rc != 0) return rc;

        printf("timings (ms): load %.1f resize %.1f vae_encode %.1f dinov2 %.1f dit %.1f "
               "vae_decode %.1f wavelet %.1f save %.1f | stage_total %.1f wall %.1f\n",
               tm.load_ms, tm.resize_ms, tm.vae_encode_ms, tm.dinov2_ms, tm.dit_ms,
               tm.vae_decode_ms, tm.wavelet_ms, tm.save_ms, tm.total_gpu_ms, tm.total_wall_ms);
        return 0;
    }
}
