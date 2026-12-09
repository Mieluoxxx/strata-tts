#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata_tts {

struct GgufTensor {
    std::string raw_name;
    std::string logical_name;
    std::vector<uint64_t> dims; // GGUF order: dim[0] is fastest (contiguous)
    uint32_t type = 0;          // GGML type enum (0=F32, 1=F16, 8=Q8_0, 10=Q2_K, 11=Q3_K, 12=Q4_K, 30=BF16)
    uint64_t rel_offset = 0;    // Offset relative to data_start
    uint64_t abs_offset = 0;    // Absolute byte offset in file (for pread L3 SSD)
    uint64_t n_bytes = 0;

    uint64_t elements() const noexcept {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
};

// Zero-copy mmap GGUF reader specialized for audiocpp Drama-3 packages.
// Keeps both the mmap view (for fast host lookup / initial load) and a POSIX fd (for L3 SSD pread).
class Drama3Gguf {
public:
    Drama3Gguf() = default;
    ~Drama3Gguf();

    Drama3Gguf(const Drama3Gguf&) = delete;
    Drama3Gguf& operator=(const Drama3Gguf&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    const GgufTensor* find(const std::string& logical_name) const;
    const GgufTensor& require(const std::string& logical_name) const;

    const uint8_t* data(const GgufTensor& t) const noexcept { return base_ + t.abs_offset; }
    int fd() const noexcept { return fd_; }
    size_t file_size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }
    const std::vector<GgufTensor>& tensors() const noexcept { return tensors_; }

    // Dequantize one row (length = dims[0]) of a 2D tensor into out[0..dims[0]-1] on CPU (Host-side lookup).
    // Supports F32, F16, BF16, Q8_0, Q4_0, Q4_K.
    void dequant_row_f32(const GgufTensor& t, int64_t row, float* out) const;

    // Dequantize an entire small tensor (norm, bias, router, etc.) into F32 vector on host.
    std::vector<float> read_all_f32(const GgufTensor& t, float add_bias = 0.0f, bool neg_exp = false) const;

    // Quantize one F32 row (len multiple of 32) into GGML Q8_0 blocks (34 bytes per 32 floats).
    static void quantize_row_q8_0(const float* src, uint8_t* dst, int64_t n);

    // Online quantize an entire FP16/BF16/F32 2D tensor [n_in, n_out] into Q8_0 bytes on host.
    std::vector<uint8_t> convert_to_q8_0(const GgufTensor& t) const;

    static size_t type_row_bytes(uint32_t type, int64_t n_in);
    static const char* type_name(uint32_t type);

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    uint64_t data_start_ = 0;
    uint64_t alignment_ = 32;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;
};

} // namespace strata_tts
