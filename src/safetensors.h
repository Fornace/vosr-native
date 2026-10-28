#pragma once
#include "gpu.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vosr {

struct TensorView {
    std::string name;
    std::string dtype; // "F32", "F16", "BF16", "I8"
    std::vector<int64_t> shape;
    const void* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    const float* f32() const { return reinterpret_cast<const float*>(data); }
    const uint16_t* f16() const { return reinterpret_cast<const uint16_t*>(data); }
    const int8_t* i8() const { return reinterpret_cast<const int8_t*>(data); }
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    bool load(const std::string& path, gpu::Device& dev);
    bool has(const std::string& name) const;
    const TensorView& get(const std::string& name) const;
    const void* ptr(const std::string& name) const { return get(name).data; }
    const float* f32(const std::string& name) const { return get(name).f32(); }
    const uint16_t* f16(const std::string& name) const { return get(name).f16(); }
    const int8_t* i8(const std::string& name) const { return get(name).i8(); }

    const std::unordered_map<std::string, TensorView>& tensors() const { return tensors_; }
    size_t file_bytes() const { return file_size_; }

    // SHA-256 of the bytes this file has mapped and wrapped for the GPU, computed on demand.
    // Empty string when nothing is mapped. This is the identity a session can report: the same
    // bytes it reads weights from, not a second read of the path.
    std::string mapped_sha256() const;

private:
    int fd_ = -1;
    void* mmap_ptr_ = nullptr;
    size_t file_size_ = 0;
    gpu::Buf gpu_buf_;
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace vosr
