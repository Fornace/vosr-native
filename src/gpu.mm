#import <Metal/Metal.h>
#include "gpu.h"
#include "vosr_fail.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <array>
#include <mutex>
#include <vector>
#include <string>
#include <unordered_map>

namespace vosr::gpu {

struct RegEntry {
    uintptr_t base;
    size_t length;
    id<MTLBuffer> buf;
};

struct Impl {
    id<MTLDevice> device = nil;    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<uintptr_t, RegEntry> bufreg;
    std::unordered_map<std::string, Buf> scratch;
    std::mutex mutex;
    bool has_dispatched_in_enc = false;
    // Opt-in GPU timing (VOSR_PROFILE=<substr>[,<substr>...] or "all"): the command buffer is
    // split *only* around dispatches whose name matches, so those kernels are timed by
    // commandBuffer.GPUStartTime/GPUEndTime inside an otherwise untouched encoder stream.
    // Everything else keeps batching into one command buffer, so the GPU clock state is the one
    // of a normal run. Reports min / mean over all timed instances.
    bool profile = false;
    std::vector<std::string> profile_filters;
    std::string profile_label;
    std::string pending_name;
    std::map<std::string, std::array<double, 3>> profile_sums;  // name -> {sum, min, count}
    // Accounting that is always on (a few adds per dispatch/commit): how much of the wall clock
    // each command buffer spent executing on the GPU and how much the host waited for it. The
    // difference against the stage wall time is the host-side work (copies, conversions) and the
    // difference between the commit GPU time and the sum of the kernels it contains is the
    // inter-kernel launch gap. Printed by dump_stats (VOSR_STATS=1).
    double acc_commit_wall_ms = 0.0;
    double acc_commit_gpu_ms = 0.0;
    uint64_t n_commit = 0;
    uint64_t n_dispatch = 0;
};

static Impl* g_impl = nullptr;
Device::Device() = default;
Device::~Device() {
    if (g_impl == impl_) g_impl = nullptr; // dump_profile must not read a destroyed device
    delete impl_;
}

bool Device::init(const std::string& metallib_path) {
    // Re-initialising a device discards the previous one and its scratch cache: every buffer the
    // earlier device allocated belongs to it.
    if (impl_) {
        if (g_impl == impl_) g_impl = nullptr;
        delete impl_;
    }
    impl_ = new Impl();
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        fprintf(stderr, "vosr::gpu: no Metal device found\n");
        return false;
    }
    impl_->queue = [impl_->device newCommandQueueWithMaxCommandBufferCount:64];
    const char* prof = getenv("VOSR_PROFILE");
    if (prof && prof[0] && prof[0] != '0') {
        const std::string spec(prof);
        size_t pos = 0;
        while (pos <= spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string one = spec.substr(pos, comma == std::string::npos ? comma : comma - pos);
            if (!one.empty()) impl_->profile_filters.push_back(one);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        impl_->profile = !impl_->profile_filters.empty();
    }
    g_impl = impl_;
    NSError* err = nil;
    NSString* libPath = [NSString stringWithUTF8String:metallib_path.c_str()];
    NSURL* libURL = [NSURL fileURLWithPath:libPath];
    id<MTLLibrary> lib = [impl_->device newLibraryWithURL:libURL error:&err];
    if (!lib) {
        fprintf(stderr, "vosr::gpu: failed to load metallib (%s): %s\n",
                metallib_path.c_str(), err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    impl_->library = lib;
    return true;
}

std::string Device::device_name() const {
    if (!impl_ || !impl_->device) return "none";
    return std::string(impl_->device.name.UTF8String);
}

size_t Device::allocated_bytes() const {
    if (!impl_ || !impl_->device) return 0;
    return (size_t)impl_->device.currentAllocatedSize;
}

static Buf alloc_locked(Impl* im, size_t bytes) {
    Buf b;
    if (bytes == 0) bytes = 256;
    bytes = (bytes + 255) & ~size_t(255);
    id<MTLBuffer> buf = [im->device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!buf) {
        fprintf(stderr, "vosr::gpu: alloc failed for %zu bytes\n", bytes);
        return b;
    }
    uintptr_t addr = (uintptr_t)buf.contents;
    im->bufreg[addr] = {addr, bytes, buf};
    b.p = buf.contents;
    b.bytes = bytes;
    return b;
}

Buf Device::alloc(size_t bytes) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    return alloc_locked(impl_, bytes);
}

Buf& Device::scratch(const char* name, size_t bytes) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    Buf& b = impl_->scratch[name];
    if (b.ok() && b.bytes >= bytes) return b;
    if (b.ok()) impl_->bufreg.erase((uintptr_t)b.p);
    b = alloc_locked(impl_, bytes);
    if (!b.ok()) {
        vosr::fail("vosr::gpu: scratch '%s' allocation of %zu bytes failed\n", name, bytes);
    }
    return b;
}

void Device::free_buf(Buf& b) {
    if (!b.p || !impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mutex);
    uintptr_t addr = (uintptr_t)b.p;
    impl_->bufreg.erase(addr);
    b.p = nullptr;
    b.bytes = 0;
}

Buf Device::wrap(const void* page_aligned_ptr, size_t bytes) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    Buf b;
    uintptr_t addr = (uintptr_t)page_aligned_ptr;
    // Align down to 16KB page boundary
    uintptr_t page_base = addr & ~uintptr_t(16383);
    size_t offset = addr - page_base;
    size_t aligned_len = ((bytes + offset) + 16383) & ~size_t(16383);

    id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:(void*)page_base
                                                         length:aligned_len
                                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                    deallocator:nil];
    if (!buf) {
        fprintf(stderr, "vosr::gpu: wrap NoCopy failed for %p (%zu B), falling back to copy\n", page_aligned_ptr, bytes);
        buf = [impl_->device newBufferWithBytes:page_aligned_ptr
                                         length:bytes
                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buf) return b;
        uintptr_t caddr = (uintptr_t)buf.contents;
        impl_->bufreg[caddr] = {caddr, bytes, buf};
        b.p = buf.contents;
        b.bytes = bytes;
        return b;
    }
    impl_->bufreg[page_base] = {page_base, aligned_len, buf};
    b.p = (void*)page_aligned_ptr;
    b.bytes = bytes;
    return b;
}

static id<MTLComputePipelineState> get_pipeline(Impl* im, const std::string& kernel) {    auto it = im->pipelines.find(kernel);
    if (it != im->pipelines.end()) return it->second;
    NSString* name = [NSString stringWithUTF8String:kernel.c_str()];
    id<MTLFunction> fn = [im->library newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "vosr::gpu: kernel '%s' not found in metallib\n", kernel.c_str());
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> ps = [im->device newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        fprintf(stderr, "vosr::gpu: pipeline '%s' failed: %s\n", kernel.c_str(),
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    im->pipelines[kernel] = ps;
    return ps;
}

static bool profile_match(Impl* im, const std::string& kernel) {
    for (const auto& f : im->profile_filters) {
        if (f == "all" || kernel.find(f) != std::string::npos) return true;
    }
    return false;
}

// Ends the encoder, commits, waits and books the GPU time against pending_name.
static void flush_and_time(Impl* im, double* wall_ms, double* gpu_ms) {
    if (im->enc) {
        [im->enc endEncoding];
        im->enc = nil;
    }
    if (!im->cmd) {
        if (wall_ms) *wall_ms = 0.0;
        if (gpu_ms) *gpu_ms = 0.0;
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cmd = im->cmd;
    im->cmd = nil;
    im->has_dispatched_in_enc = false;
    [cmd commit];
    [cmd waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gs = cmd.GPUStartTime;
    const double ge = cmd.GPUEndTime;
    const double gpu = (ge > gs && gs > 0.0) ? (ge - gs) * 1000.0 : wall;
    if (!im->pending_name.empty()) {
        auto& e = im->profile_sums[im->pending_name];
        e[0] += gpu;
        e[1] = (e[2] == 0.0 || gpu < e[1]) ? gpu : e[1];
        e[2] += 1.0;
        im->pending_name.clear();
    }
    if (cmd.error) {
        vosr::fail("vosr::gpu: command buffer error: %s\n",
                cmd.error.localizedDescription.UTF8String);
    }
    im->acc_commit_wall_ms += wall;
    im->acc_commit_gpu_ms += gpu;
    im->n_commit += 1;
    if (wall_ms) *wall_ms = wall;
    if (gpu_ms) *gpu_ms = gpu;
}

void Device::begin() {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    if (impl_->enc) {
        [impl_->enc endEncoding];
        impl_->enc = nil;
    }
    if (impl_->cmd) {
        [impl_->cmd commit];
        [impl_->cmd waitUntilCompleted];
        impl_->cmd = nil;
    }
    impl_->cmd = [impl_->queue commandBuffer];
    impl_->enc = [impl_->cmd computeCommandEncoder];
    impl_->has_dispatched_in_enc = false;
}

void Device::barrier() {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    if (impl_->enc && impl_->has_dispatched_in_enc) {
        [impl_->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void Device::dispatch(const std::string& kernel,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t tx, uint32_t ty, uint32_t tz,
                      const void* params, size_t param_bytes,
                      const std::vector<const void*>& buffers,
                      size_t threadgroup_mem_bytes,
                      bool barrier_before) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    if (!impl_->enc) {
        impl_->cmd = [impl_->queue commandBuffer];
        impl_->enc = [impl_->cmd computeCommandEncoder];
        impl_->has_dispatched_in_enc = false;
    }
    const bool timed = impl_->profile && profile_match(impl_, kernel);
    if (timed) {
        char shape[128];
        snprintf(shape, sizeof(shape), " g%ux%ux%u t%ux%ux%u", gx, gy, gz, tx, ty, tz);
        double w = 0.0, g = 0.0;
        flush_and_time(impl_, &w, &g);   // closes the previous group (records pending_name)
        impl_->cmd = [impl_->queue commandBuffer];
        impl_->enc = [impl_->cmd computeCommandEncoder];
        impl_->has_dispatched_in_enc = false;
        impl_->pending_name =
            (impl_->profile_label.empty() ? kernel : impl_->profile_label + "/" + kernel) + shape;
    }
    if (barrier_before && impl_->has_dispatched_in_enc) {
        [impl_->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    id<MTLComputePipelineState> ps = get_pipeline(impl_, kernel);
    if (!ps) vosr::fail("vosr::gpu: no pipeline for kernel '%s'\n", kernel.c_str());
    [impl_->enc setComputePipelineState:ps];

    uint32_t slot = 0;
    if (params && param_bytes > 0) {
        [impl_->enc setBytes:params length:param_bytes atIndex:slot++];
    }
    for (size_t i = 0; i < buffers.size(); ++i, ++slot) {
        const void* bp = buffers[i];
        if (!bp) {
            [impl_->enc setBuffer:nil offset:0 atIndex:slot];
            continue;
        }
        uintptr_t addr = (uintptr_t)bp;
        auto bi = impl_->bufreg.upper_bound(addr);
        if (bi != impl_->bufreg.begin()) {
            --bi;
            const auto& ent = bi->second;
            if (addr >= ent.base && addr < ent.base + ent.length) {
                NSUInteger offset = addr - ent.base;
                [impl_->enc setBuffer:ent.buf offset:offset atIndex:slot];
                continue;
            }
        }
        vosr::fail("vosr::gpu: unregistered buffer %p at arg %zu for kernel '%s'\n", bp, i, kernel.c_str());
    }
    if (threadgroup_mem_bytes > 0) {
        size_t aligned_tg = (threadgroup_mem_bytes + 15) & ~size_t(15);
        [impl_->enc setThreadgroupMemoryLength:aligned_tg atIndex:0];
    }
    MTLSize tg = MTLSizeMake(tx, ty, tz);
    if (tg.width * tg.height * tg.depth > ps.maxTotalThreadsPerThreadgroup) {
        vosr::fail("vosr::gpu: threadgroup %ux%ux%u exceeds max %lu for '%s'\n",
                tx, ty, tz, (unsigned long)ps.maxTotalThreadsPerThreadgroup, kernel.c_str());
    }
    MTLSize grid = MTLSizeMake(gx, gy, gz);
    [impl_->enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    impl_->has_dispatched_in_enc = true;
    impl_->n_dispatch += 1;
}

void Device::commit() {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    double wall = 0.0, gpu = 0.0;
    flush_and_time(impl_, &wall, &gpu);
    last_wall_ms_ = wall;
    last_gpu_ms_ = gpu;
}

void Device::set_profile_label(const char* label) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    impl_->profile_label = label ? label : "";
}

// Always-on accounting for one stage: call reset_stats(), run the stage, then read the three
// numbers. cheap enough to leave in the hot path (four adds and three counters per dispatch).
void Device::reset_stats() {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    impl_->acc_commit_wall_ms = 0.0;
    impl_->acc_commit_gpu_ms = 0.0;
    impl_->n_commit = 0;
    impl_->n_dispatch = 0;
}

Device::Stats Device::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    Stats s;
    s.commit_wall_ms = impl_->acc_commit_wall_ms;
    s.commit_gpu_ms = impl_->acc_commit_gpu_ms;
    s.commits = impl_->n_commit;
    s.dispatches = impl_->n_dispatch;
    return s;
}

void Device::dump_profile() {
    // deliberately not thread safe: the pipeline is single threaded
    if (!g_impl || !g_impl->profile) return;
    fprintf(stderr, "vosr::gpu profile (min / mean over instances, ms)\n");
    for (auto& kv : g_impl->profile_sums) {
        fprintf(stderr, "  %-58s %8.3f min %8.3f mean  %5d x\n", kv.first.c_str(), kv.second[1],
                kv.second[0] / kv.second[2], (int) kv.second[2]);
    }
    g_impl->profile_sums.clear();
}


} // namespace vosr::gpu
