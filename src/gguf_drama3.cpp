#include "strata_tts/gguf_drama3.hpp"

#include "strata/quant/dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata_tts {
namespace {

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            uint32_t m = man, e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            u = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Cursor {
    const uint8_t* p;
    size_t n;
    size_t off = 0;

    void need(size_t k) const {
        if (k > n - off) throw std::runtime_error("GGUF truncated");
    }
    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    void skip(size_t k) {
        need(k);
        off += k;
    }
    std::string str() {
        uint64_t len = read<uint64_t>();
        need((size_t)len);
        std::string s(reinterpret_cast<const char*>(p + off), (size_t)len);
        off += (size_t)len;
        return s;
    }
};

size_t scalar_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void skip_kv_val(Cursor& c, uint32_t vt) {
    if (size_t sz = scalar_size(vt)) {
        c.skip(sz);
        return;
    }
    if (vt == 8) {
        (void)c.str();
        return;
    }
    if (vt == 9) {
        uint32_t et = c.read<uint32_t>();
        uint64_t cnt = c.read<uint64_t>();
        if (size_t esz = scalar_size(et)) {
            c.skip((size_t)(esz * cnt));
        } else {
            for (uint64_t i = 0; i < cnt; ++i) skip_kv_val(c, et);
        }
        return;
    }
    throw std::runtime_error("GGUF unknown metadata type");
}

} // namespace

Drama3Gguf::~Drama3Gguf() { close(); }

void Drama3Gguf::close() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(const_cast<uint8_t*>(base_), size_);
    }
    base_ = nullptr;
    size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    name_to_idx_.clear();
}

const char* Drama3Gguf::type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        default: return "UNK";
    }
}

size_t Drama3Gguf::type_row_bytes(uint32_t t, int64_t n_in) {
    switch (t) {
        case 0: return (size_t)n_in * 4;
        case 1: case 30: return (size_t)n_in * 2;
        case 2: return (size_t)(n_in / 32) * 18;
        case 8: return (size_t)(n_in / 32) * 34;
        case 10: return (size_t)(n_in / 256) * 84;
        case 11: return (size_t)(n_in / 256) * 110;
        case 12: return (size_t)(n_in / 256) * 144;
        case 13: return (size_t)(n_in / 256) * 176;
        case 14: return (size_t)(n_in / 256) * 210;
        case 16: return (size_t)(n_in / 256) * 66;
        case 17: return (size_t)(n_in / 256) * 74;
        case 18: return (size_t)(n_in / 256) * 98;
        case 19: return (size_t)(n_in / 256) * 50;
        case 20: return (size_t)(n_in / 32) * 18;
        case 21: return (size_t)(n_in / 256) * 110;
        case 22: return (size_t)(n_in / 256) * 82;
        case 23: return (size_t)(n_in / 256) * 136;
        default:
            throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

bool Drama3Gguf::open(const std::string& path, std::string& err) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "cannot open GGUF: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 24) {
        err = "invalid GGUF file size";
        close();
        return false;
    }
    size_ = (size_t)st.st_size;
    void* mem = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mem == MAP_FAILED) {
        err = "mmap failed for " + path;
        close();
        return false;
    }
    base_ = static_cast<const uint8_t*>(mem);
    // Avoid prefetching the entire 16GB+ file into page cache blindly when L3 SSD paging is desired.
    madvise(mem, size_, MADV_RANDOM);

    try {
        Cursor c{base_, size_, 0};
        char magic[4];
        for (int i = 0; i < 4; ++i) magic[i] = c.read<char>();
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            err = "bad GGUF magic";
            close();
            return false;
        }
        const uint32_t ver = c.read<uint32_t>();
        if (ver < 2 || ver > 3) {
            err = "unsupported GGUF version: " + std::to_string(ver);
            close();
            return false;
        }
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();

        std::vector<std::string> logical_names;
        alignment_ = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            uint32_t vt = c.read<uint32_t>();
            if (key == "general.alignment" && vt == 4) {
                alignment_ = c.read<uint32_t>();
            } else if (key == "audiocpp.tensor_names" && vt == 9) {
                uint32_t et = c.read<uint32_t>();
                uint64_t cnt = c.read<uint64_t>();
                if (et != 8) throw std::runtime_error("audiocpp.tensor_names not string array");
                logical_names.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) logical_names.push_back(c.str());
            } else {
                skip_kv_val(c, vt);
            }
        }

        tensors_.resize((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor& t = tensors_[(size_t)i];
            t.raw_name = c.str();
            t.logical_name = (i < logical_names.size()) ? logical_names[(size_t)i] : t.raw_name;
            uint32_t nd = c.read<uint32_t>();
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.read<uint64_t>();
            t.type = c.read<uint32_t>();
            t.rel_offset = c.read<uint64_t>();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < nd; ++d) rows *= t.dims[d];
            t.n_bytes = rows * (uint64_t)type_row_bytes(t.type, (int64_t)t.dims[0]);
        }

        data_start_ = (c.off + alignment_ - 1) / alignment_ * alignment_;
        name_to_idx_.reserve(tensors_.size() * 2);
        for (size_t i = 0; i < tensors_.size(); ++i) {
            tensors_[i].abs_offset = data_start_ + tensors_[i].rel_offset;
            name_to_idx_[tensors_[i].logical_name] = i;
            if (tensors_[i].raw_name != tensors_[i].logical_name) {
                name_to_idx_[tensors_[i].raw_name] = i;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        close();
        return false;
    }
    return true;
}

const GgufTensor* Drama3Gguf::find(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    return it == name_to_idx_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor& Drama3Gguf::require(const std::string& name) const {
    const GgufTensor* t = find(name);
    if (!t) throw std::runtime_error("Drama3Gguf: missing tensor " + name);
    return *t;
}

void Drama3Gguf::dequant_row_f32(const GgufTensor& t, int64_t row, float* out) const {
    const int64_t n = (int64_t)t.dims[0];
    const size_t rb = type_row_bytes(t.type, n);
    const uint8_t* src = data(t) + (size_t)row * rb;
    if (t.type == 0) {
        std::memcpy(out, src, (size_t)n * 4);
    } else if (t.type == 1) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
    } else if (t.type == 30) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (t.type == 8) {
        const int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* q = src + b * 34;
            uint16_t dh;
            std::memcpy(&dh, q, 2);
            const float d = f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(q + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
        }
    } else if (t.type == 2) {
        const int64_t nb = n / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* q = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, q, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = q[2 + j];
                out[b * 32 + j] = d * (float)((int)(v & 0x0fu) - 8);
                out[b * 32 + j + 16] = d * (float)((int)(v >> 4) - 8);
            }
        }
    } else if (strata::quant::can_dequant(static_cast<strata::quant::Type>(t.type))) {
        strata::quant::dequant_row(static_cast<strata::quant::Type>(t.type), src, out, n);
    } else {
        throw std::runtime_error("dequant_row_f32 unsupported type " + std::string(type_name(t.type)));
    }
}

std::vector<float> Drama3Gguf::read_all_f32(const GgufTensor& t, float add_bias, bool neg_exp) const {
    const uint64_t total = t.elements();
    const int64_t row_len = (int64_t)t.dims[0];
    const int64_t n_rows = (int64_t)(total / (uint64_t)row_len);
    std::vector<float> out((size_t)total);
    for (int64_t r = 0; r < n_rows; ++r) {
        dequant_row_f32(t, r, out.data() + (size_t)r * (size_t)row_len);
    }
    if (add_bias != 0.0f) {
        for (float& v : out) v += add_bias;
    }
    if (neg_exp) {
        for (float& v : out) v = -std::exp(v);
    }
    return out;
}

void Drama3Gguf::quantize_row_q8_0(const float* src, uint8_t* dst, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* q = dst + b * 34;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(q, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(q + 2);
        for (int j = 0; j < 32; ++j) {
            int v = (int)std::lrintf(x[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qs[j] = (int8_t)v;
        }
    }
}

std::vector<uint8_t> Drama3Gguf::convert_to_q8_0(const GgufTensor& t) const {
    const int64_t n_in = (int64_t)t.dims[0];
    const int64_t n_out = (int64_t)(t.elements() / (uint64_t)n_in);
    const size_t rb = (size_t)(n_in / 32) * 34;
    std::vector<uint8_t> out((size_t)n_out * rb);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_out; ++r) {
        std::vector<float> tmp((size_t)n_in);
        dequant_row_f32(t, r, tmp.data());
        quantize_row_q8_0(tmp.data(), out.data() + (size_t)r * rb, n_in);
    }
    return out;
}

} // namespace strata_tts
