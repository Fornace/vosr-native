#include "safetensors.h"
#include "vosr_fail.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vosr {

SafetensorsFile::~SafetensorsFile() {
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) {
        munmap(mmap_ptr_, file_size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
}

static void skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
}

static std::string parse_str(const char*& p, const char* end) {
    skip_ws(p, end);
    if (p >= end || *p != '"') return "";
    ++p;
    std::string s;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            ++p;
        }
        s.push_back(*p++);
    }
    if (p < end && *p == '"') ++p;
    return s;
}

static int64_t parse_int(const char*& p, const char* end) {
    skip_ws(p, end);
    char* next = nullptr;
    int64_t v = strtoll(p, &next, 10);
    p = next;
    return v;
}

static void skip_value(const char*& p, const char* end) {
    skip_ws(p, end);
    if (p >= end) return;
    if (*p == '"') {
        parse_str(p, end);
    } else if (*p == '{') {
        int depth = 1;
        ++p;
        while (p < end && depth > 0) {
            if (*p == '"') {
                --p;
                parse_str(++p, end);
            } else if (*p == '{') {
                ++depth; ++p;
            } else if (*p == '}') {
                --depth; ++p;
            } else {
                ++p;
            }
        }
    } else if (*p == '[') {
        int depth = 1;
        ++p;
        while (p < end && depth > 0) {
            if (*p == '[') { ++depth; ++p; }
            else if (*p == ']') { --depth; ++p; }
            else ++p;
        }
    } else {
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
    }
}

bool SafetensorsFile::load(const std::string& path, gpu::Device& dev) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "SafetensorsFile: cannot open '%s'\n", path.c_str());
        return false;
    }
    struct stat st;
    if (fstat(fd_, &st) != 0 || st.st_size < 8) {
        fprintf(stderr, "SafetensorsFile: invalid file '%s'\n", path.c_str());
        return false;
    }
    file_size_ = (size_t)st.st_size;
    mmap_ptr_ = mmap(nullptr, file_size_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd_, 0);
    if (mmap_ptr_ == MAP_FAILED) {
        fprintf(stderr, "SafetensorsFile: mmap failed for '%s'\n", path.c_str());
        return false;
    }
    madvise(mmap_ptr_, file_size_, MADV_WILLNEED);

    uint64_t header_len = 0;
    memcpy(&header_len, mmap_ptr_, sizeof(uint64_t));
    if (8 + header_len > file_size_) {
        fprintf(stderr, "SafetensorsFile: corrupt header length %llu\n", (unsigned long long)header_len);
        return false;
    }

    // Wrap the entire mmap region into a single unified-memory MTLBuffer
    gpu_buf_ = dev.wrap(mmap_ptr_, file_size_);
    if (!gpu_buf_.ok()) {
        fprintf(stderr, "SafetensorsFile: failed to wrap mmap buffer on GPU\n");
        return false;
    }
    const uint8_t* data_base = reinterpret_cast<const uint8_t*>(gpu_buf_.p) + 8 + header_len;

    const char* p = reinterpret_cast<const char*>(mmap_ptr_) + 8;
    const char* end = p + header_len;
    skip_ws(p, end);
    if (p >= end || *p != '{') return false;
    ++p;

    while (p < end) {
        skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { ++p; continue; }
        std::string key = parse_str(p, end);
        skip_ws(p, end);
        if (p < end && *p == ':') ++p;
        skip_ws(p, end);
        if (key == "__metadata__") {
            skip_value(p, end);
            continue;
        }
        if (p >= end || *p != '{') return false;
        ++p;
        TensorView tv;
        tv.name = key;
        uint64_t off_start = 0, off_end = 0;
        while (p < end) {
            skip_ws(p, end);
            if (p >= end || *p == '}') { ++p; break; }
            if (*p == ',') { ++p; continue; }
            std::string field = parse_str(p, end);
            skip_ws(p, end);
            if (p < end && *p == ':') ++p;
            skip_ws(p, end);
            if (field == "dtype") {
                tv.dtype = parse_str(p, end);
            } else if (field == "shape") {
                if (*p == '[') {
                    ++p;
                    while (p < end) {
                        skip_ws(p, end);
                        if (*p == ']') { ++p; break; }
                        if (*p == ',') { ++p; continue; }
                        tv.shape.push_back(parse_int(p, end));
                    }
                }
            } else if (field == "data_offsets") {
                if (*p == '[') {
                    ++p;
                    off_start = (uint64_t)parse_int(p, end);
                    skip_ws(p, end);
                    if (*p == ',') ++p;
                    off_end = (uint64_t)parse_int(p, end);
                    skip_ws(p, end);
                    if (*p == ']') ++p;
                }
            } else {
                skip_value(p, end);
            }
        }
        tv.data = data_base + off_start;
        tv.nbytes = (size_t)(off_end - off_start);
        tensors_[key] = std::move(tv);
    }
    return true;
}

std::string SafetensorsFile::mapped_sha256() const {
    if (!mmap_ptr_ || mmap_ptr_ == MAP_FAILED || file_size_ == 0) return std::string();
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(mmap_ptr_);
    size_t remaining = file_size_;
    while (remaining > 0) {
        // CC_LONG is 32 bits: hash in 1 GiB pieces so any file size is covered.
        const size_t chunk = std::min(remaining, size_t(1) << 30);
        CC_SHA256_Update(&ctx, p, (CC_LONG)chunk);
        p += chunk;
        remaining -= chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char* hex = "0123456789abcdef";
    std::string out;
    out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
    for (unsigned char byte : digest) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 0x0f]);
    }
    return out;
}

bool SafetensorsFile::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorView& SafetensorsFile::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        vosr::fail("SafetensorsFile: missing required tensor '%s'\n", name.c_str());
    }
    return it->second;
}

} // namespace vosr
