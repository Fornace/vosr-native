#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vosr::gpu {

struct Impl;

struct Buf {
    void* p = nullptr;
    size_t bytes = 0;
    bool ok() const { return p != nullptr; }
    template <typename T> T* as() const { return reinterpret_cast<T*>(p); }
};

class Device {
public:
    Device();
    ~Device();

    bool init(const std::string& metallib_path);
    std::string device_name() const;

    Buf alloc(size_t bytes);
    void free_buf(Buf& b);
    Buf wrap(const void* page_aligned_ptr, size_t bytes);

    // Named scratch buffer owned by this device: one entry per name, grown when `bytes` grows,
    // released with the device. Repeated in-process calls reuse the same GPU memory, and a new
    // device never inherits another device's buffers. The reference stays valid for the life of
    // the device. Allocation failure goes through vosr::fail with the name and size, which prints
    // the diagnostic and throws, as the stages' other fatal paths do.
    Buf& scratch(const char* name, size_t bytes);

    void begin();
    // Binds params at [[buffer(0)]] (if param_bytes > 0), and buffers[i] at [[buffer(i + 1)]] (or [[buffer(i)]] if param_bytes == 0).
    // Emits a buffer memory barrier before dispatch when staying inside the same command encoder.
    void dispatch(const std::string& kernel,
                  uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t tx, uint32_t ty, uint32_t tz,
                  const void* params, size_t param_bytes,
                  const std::vector<const void*>& buffers,
                  size_t threadgroup_mem_bytes = 0,
                  bool barrier_before = true);
    void barrier();
    void commit();

    // Opt-in (VOSR_PROFILE=1) per-dispatch GPU timing: every dispatch gets its own command
    // buffer so commandBuffer.GPUStartTime/GPUEndTime measures exactly that kernel. Off by
    // default; dispatch/commit behave exactly as before when VOSR_PROFILE is unset.
    void set_profile_label(const char* label);
    static void dump_profile();

    double last_wall_ms() const { return last_wall_ms_; }
    double last_gpu_ms() const { return last_gpu_ms_; }
    size_t allocated_bytes() const;

    // Accounting for one stage: reset before the stage, read after it. commit_wall is the host time
    // blocked in commit()+waitUntilCompleted, commit_gpu the GPU time of those command buffers
    // (which already contains the inter-kernel launch gaps). stage_wall - commit_wall is host work
    // done between commits, and commit_wall - commit_gpu is driver submission and wake-up latency.
    struct Stats {
        double commit_wall_ms = 0.0;
        double commit_gpu_ms = 0.0;
        uint64_t commits = 0;
        uint64_t dispatches = 0;
    };
    void reset_stats();
    Stats stats() const;

private:
    Impl* impl_ = nullptr;
    double last_wall_ms_ = 0.0;
    double last_gpu_ms_ = 0.0;
};

} // namespace vosr::gpu
