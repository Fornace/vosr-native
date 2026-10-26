#import <Metal/Metal.h>
#include "gpu.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

namespace vosr::gpu {

struct RegEntry {
    uintptr_t base;
    size_t length;
    id<MTLBuffer> buf;
};

struct Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<uintptr_t, RegEntry> bufreg;
    std::mutex mutex;
    bool has_dispatched_in_enc = false;
};

Device::Device() = default;
Device::~Device() { delete impl_; }

bool Device::init(const std::string& metallib_path) {
    impl_ = new Impl();
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        fprintf(stderr, "vosr::gpu: no Metal device found\n");
        return false;
    }
    impl_->queue = [impl_->device newCommandQueueWithMaxCommandBufferCount:64];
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

Buf Device::alloc(size_t bytes) {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    Buf b;
    if (bytes == 0) bytes = 256;
    bytes = (bytes + 255) & ~size_t(255);
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes
        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!buf) {
        fprintf(stderr, "vosr::gpu: alloc failed for %zu bytes\n", bytes);
        return b;
    }
    uintptr_t addr = (uintptr_t)buf.contents;
    impl_->bufreg[addr] = {addr, bytes, buf};
    b.p = buf.contents;
    b.bytes = bytes;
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

static id<MTLComputePipelineState> get_pipeline(Impl* im, const std::string& kernel) {
    auto it = im->pipelines.find(kernel);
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
    if (barrier_before && impl_->has_dispatched_in_enc) {
        [impl_->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    id<MTLComputePipelineState> ps = get_pipeline(impl_, kernel);
    if (!ps) abort();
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
        fprintf(stderr, "vosr::gpu: unregistered buffer %p at arg %zu for kernel '%s'\n", bp, i, kernel.c_str());
        abort();
    }
    if (threadgroup_mem_bytes > 0) {
        size_t aligned_tg = (threadgroup_mem_bytes + 15) & ~size_t(15);
        [impl_->enc setThreadgroupMemoryLength:aligned_tg atIndex:0];
    }
    MTLSize tg = MTLSizeMake(tx, ty, tz);
    if (tg.width * tg.height * tg.depth > ps.maxTotalThreadsPerThreadgroup) {
        fprintf(stderr, "vosr::gpu: threadgroup %ux%ux%u exceeds max %lu for '%s'\n",
                tx, ty, tz, (unsigned long)ps.maxTotalThreadsPerThreadgroup, kernel.c_str());
        abort();
    }
    MTLSize grid = MTLSizeMake(gx, gy, gz);
    [impl_->enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    impl_->has_dispatched_in_enc = true;
}

void Device::commit() {
    std::lock_guard<std::mutex> lk(impl_->mutex);
    if (impl_->enc) {
        [impl_->enc endEncoding];
        impl_->enc = nil;
    }
    if (!impl_->cmd) return;
    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cmd = impl_->cmd;
    impl_->cmd = nil;
    impl_->has_dispatched_in_enc = false;
    [cmd commit];
    [cmd waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();
    last_wall_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double gs = cmd.GPUStartTime;
    double ge = cmd.GPUEndTime;
    last_gpu_ms_ = (ge > gs && gs > 0.0) ? (ge - gs) * 1000.0 : last_wall_ms_;
    if (cmd.error) {
        fprintf(stderr, "vosr::gpu: command buffer error: %s\n", cmd.error.localizedDescription.UTF8String);
        abort();
    }
}

} // namespace vosr::gpu
