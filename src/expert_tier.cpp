#include "strata_tts/expert_tier.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

namespace strata_tts {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline size_t gcd_sz(size_t a, size_t b) {
    while (b) { size_t t = a % b; a = b; b = t; }
    return a;
}
inline size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }

inline size_t block_bytes(int t) {
    switch (t) {
        case 8: return 34;
        case 10: return 84;
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 19: return 50;
        case 20: return 18;
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        default: return 16;
    }
}

inline void pread_exact(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, dst + got, n - got, (off_t)(off + got));
        if (r <= 0) throw std::runtime_error("L3 SSD pread failed");
        got += (size_t)r;
    }
}

} // namespace

ExpertTierManager::~ExpertTierManager() {
    for (auto& L : layers_) {
        if (L.d_slots) cudaFree(L.d_slots);
        if (L.d_slot_of) cudaFree(L.d_slot_of);
        if (L.h_slots) cudaFreeHost(L.h_slots);
    }
}

void ExpertTierManager::pack_expert_from_mmap(const LayerStorage& L, int e, uint8_t* dst) const {
    std::memcpy(dst, L.mmap_g + (size_t)e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.layout.up_off, L.mmap_u + (size_t)e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.layout.down_off, L.mmap_d + (size_t)e * L.src_dsz, L.src_dsz);
}

void ExpertTierManager::read_expert_from_ssd(const LayerStorage& L, int e, uint8_t* dst) {
    const auto t0 = Clock::now();
    const int fd = gguf_->fd();
    pread_exact(fd, dst, L.src_gsz, L.file_off_g + (uint64_t)e * L.src_gsz);
    pread_exact(fd, dst + L.layout.up_off, L.src_gsz, L.file_off_u + (uint64_t)e * L.src_gsz);
    pread_exact(fd, dst + L.layout.down_off, L.src_dsz, L.file_off_d + (uint64_t)e * L.src_dsz);
    stats_.l3_ssd_misses += 1;
    stats_.l3_ssd_bytes_read += (uint64_t)(2 * L.src_gsz + L.src_dsz);
    stats_.l3_ssd_read_ms += ms_since(t0);
}

bool ExpertTierManager::load_profile(const std::string& path, std::vector<std::vector<int>>& ranked_out) const {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4];
    uint32_t ver = 0, nl = 0, ne = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&nl), 4);
    in.read(reinterpret_cast<char*>(&ne), 4);
    if (!in || std::memcmp(magic, "STRP", 4) != 0 || ver != 1 || nl != (uint32_t)cfg_.n_layers) {
        return false;
    }
    ranked_out.assign(nl, std::vector<int>(ne));
    for (uint32_t l = 0; l < nl; ++l) {
        std::vector<int32_t> tmp(ne);
        in.read(reinterpret_cast<char*>(tmp.data()), (std::streamsize)(ne * sizeof(int32_t)));
        for (uint32_t i = 0; i < ne; ++i) ranked_out[l][i] = tmp[i];
    }
    return (bool)in;
}

bool ExpertTierManager::save_profile(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const char magic[4] = {'S', 'T', 'R', 'P'};
    uint32_t max_ne = 0;
    for (const auto& L : layers_) max_ne = std::max(max_ne, (uint32_t)L.n_expert);
    const uint32_t ver = 1, nl = (uint32_t)cfg_.n_layers, ne = max_ne;
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&nl), 4);
    out.write(reinterpret_cast<const char*>(&ne), 4);
    for (uint32_t l = 0; l < nl; ++l) {
        const uint32_t lne = (uint32_t)layers_[l].n_expert;
        std::vector<int32_t> order(lne);
        std::iota(order.begin(), order.end(), 0);
        const auto& sc = layers_[l].score;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sc[(size_t)a] > sc[(size_t)b]; });
        order.resize(ne, -1);
        out.write(reinterpret_cast<const char*>(order.data()), (std::streamsize)(ne * sizeof(int32_t)));
    }
    return (bool)out;
}

bool ExpertTierManager::init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt,
                             cudaStream_t stream, std::string& err) {
    const auto t0 = Clock::now();
    gguf_ = &gguf;
    cfg_ = cfg;

    std::vector<std::vector<int>> prewarm;
    bool has_prewarm = false;
    if (!opt.load_profile_path.empty()) {
        has_prewarm = load_profile(opt.load_profile_path, prewarm);
        if (has_prewarm) {
            std::fprintf(stderr, "[strata-tts] loaded STRP prewarm profile: %s\n", opt.load_profile_path.c_str());
        } else {
            std::fprintf(stderr, "[strata-tts] warning: could not load STRP profile %s (falling back to default order)\n",
                         opt.load_profile_path.c_str());
        }
    }

    layers_.resize((size_t)cfg.n_layers);
    const std::string root = "model_weights/model.language_model.layers.";
    vram_bytes_ = 0;
    ram_bytes_ = 0;
    all_vram_ = true;
    int total_experts = 0, total_vram_slots = 0, total_ram_slots = 0;
    bool any_ssd_paging = false;

    for (int l = 0; l < (int)cfg.n_layers; ++l) {
        LayerStorage& L = layers_[(size_t)l];
        const std::string p = root + std::to_string(l) + ".mlp.experts.";
        const GgufTensor& tg = gguf.require(p + "gate_proj.weight");
        const GgufTensor& tu = gguf.require(p + "up_proj.weight");
        const GgufTensor& td = gguf.require(p + "down_proj.weight");

        const int ne = (int)tg.dims[2];
        L.n_expert = ne;
        const int v_slots = std::max(0, std::min(ne, opt.vram_slots));
        const bool layer_all_vram = (v_slots == ne);
        const int r_slots = layer_all_vram ? 0 : std::max(std::min(ne, std::max(v_slots, 16)), std::min(ne, opt.ram_slots));
        if (!layer_all_vram) all_vram_ = false;
        if (!layer_all_vram && r_slots < ne) any_ssd_paging = true;
        total_experts += ne;
        total_vram_slots += v_slots;
        total_ram_slots += r_slots;

        if (!strata::kernels::native_expert_supported((int)tg.type, (int)td.type, cfg.hidden_size, cfg.moe_ff)) {
            err = "Unsupported expert quant types: " + std::string(Drama3Gguf::type_name(tg.type)) + "/" +
                  std::string(Drama3Gguf::type_name(td.type));
            return false;
        }
        L.layout = strata::kernels::native_expert_layout((int)tg.type, (int)td.type, cfg.hidden_size, cfg.moe_ff);
        if (!layer_all_vram) {
            if (!strata::kernels::cpu::native_fmt((int)tg.type, (int)td.type, cfg.hidden_size, cfg.moe_ff, L.cpu_fmt, err)) {
                return false;
            }
        }
        L.src_gsz = (size_t)cfg.moe_ff * L.layout.gu_row;
        L.src_dsz = (size_t)cfg.hidden_size * L.layout.d_row;
        const size_t al = lcm_sz(lcm_sz(block_bytes(L.layout.gu_type), block_bytes(L.layout.d_type)), 16);
        L.stride = (L.layout.bytes + al - 1) / al * al;

        L.mmap_g = gguf.data(tg);
        L.mmap_u = gguf.data(tu);
        L.mmap_d = gguf.data(td);
        L.file_off_g = tg.abs_offset;
        L.file_off_u = tu.abs_offset;
        L.file_off_d = td.abs_offset;

        L.vram_slots = v_slots;
        L.ram_slots = r_slots;
        L.slot_of_vram.assign((size_t)ne, -1);
        L.vram_exp.assign((size_t)v_slots, -1);
        L.slot_of_ram.assign((size_t)ne, -1);
        L.ram_exp.assign((size_t)L.ram_slots, -1);
        L.ram_lru.assign((size_t)L.ram_slots, 0);
        L.score.assign((size_t)ne, 0.0);

        if (v_slots > 0) {
            const size_t vb = (size_t)v_slots * L.stride;
            if (cudaMalloc(&L.d_slots, vb) != cudaSuccess) {
                err = "cudaMalloc failed for L1 VRAM expert cache at layer " + std::to_string(l);
                return false;
            }
            vram_bytes_ += vb;
            if (!layer_all_vram) {
                if (cudaMalloc(&L.d_slot_of, (size_t)ne * sizeof(int32_t)) != cudaSuccess) {
                    err = "cudaMalloc failed for L1 slot_of table";
                    return false;
                }
                vram_bytes_ += (size_t)ne * sizeof(int32_t);
            }
        }

        if (!layer_all_vram) {
            const size_t rb = (size_t)L.ram_slots * L.stride;
            if (cudaHostAlloc(&L.h_slots, rb, cudaHostAllocDefault) != cudaSuccess) {
                err = "cudaHostAlloc failed for L2 RAM expert pool at layer " + std::to_string(l);
                return false;
            }
            ram_bytes_ += rb;
        }
    }

    // Populate L2 RAM & L1 VRAM (respecting STRP prewarm order if provided)
    std::vector<uint8_t> staging;

    for (int l = 0; l < (int)cfg.n_layers; ++l) {
        LayerStorage& L = layers_[(size_t)l];
        const int ne = L.n_expert;
        const bool layer_all_vram = (L.vram_slots == ne);
        std::vector<int> order;
        if (has_prewarm) {
            order.reserve((size_t)ne);
            for (int e : prewarm[(size_t)l]) {
                if (e >= 0 && e < ne) order.push_back(e);
            }
        }
        if ((int)order.size() != ne) {
            order.resize((size_t)ne);
            std::iota(order.begin(), order.end(), 0);
        }

        if (layer_all_vram) {
            if (staging.size() < (size_t)ne * L.stride) staging.resize((size_t)ne * L.stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < ne; ++e) {
                pack_expert_from_mmap(L, e, staging.data() + (size_t)e * L.stride);
                L.slot_of_vram[(size_t)e] = e;
                L.vram_exp[(size_t)e] = e;
            }
            cudaMemcpy(L.d_slots, staging.data(), (size_t)ne * L.stride, cudaMemcpyHostToDevice);
        } else {
            // Fill L2 Pinned RAM slots with top `ram_slots` experts
            #pragma omp parallel for schedule(static)
            for (int s = 0; s < L.ram_slots; ++s) {
                const int e = order[(size_t)s];
                pack_expert_from_mmap(L, e, L.h_slots + (size_t)s * L.stride);
                L.slot_of_ram[(size_t)e] = s;
                L.ram_exp[(size_t)s] = e;
                L.ram_lru[(size_t)s] = (uint64_t)(L.ram_slots - s); // hotter experts get higher initial LRU
            }
            // Seed initial L1 VRAM slots from top `vram_slots` experts (which are guaranteed to be in L2[0..vram_slots-1])
            for (int s = 0; s < L.vram_slots; ++s) {
                const int e = order[(size_t)s];
                L.slot_of_vram[(size_t)e] = s;
                L.vram_exp[(size_t)s] = e;
                if (has_prewarm) L.score[(size_t)e] = 4.0 + (double)(L.vram_slots - s) * 0.15;
            }
            if (L.vram_slots > 0) {
                cudaMemcpyAsync(L.d_slots, L.h_slots, (size_t)L.vram_slots * L.stride, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(L.d_slot_of, L.slot_of_vram.data(), (size_t)ne * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            }
        }
    }
    cudaStreamSynchronize(stream);

    if (!all_vram_) {
        const int n_threads = std::max(1, opt.cpu_threads);
        pool_ = std::make_unique<strata::kernels::cpu::ExpertPool>(n_threads);
        act_buf_.resize((size_t)64 * strata::kernels::cpu::kNativeActBytes);
        jobs_.reserve(64);
    }

    std::fprintf(stderr, "[strata-tts] ExpertTier ready in %.2f s: L1 VRAM %d/%d total slots (%.2f GiB), "
                         "L2 Pinned RAM %d/%d total slots (%.2f GiB), L3 NVMe SSD %s, CPU threads=%d\n",
                 ms_since(t0) / 1000.0, total_vram_slots, total_experts, (double)vram_bytes_ / (1 << 30),
                 total_ram_slots, total_experts, (double)ram_bytes_ / (1 << 30),
                 any_ssd_paging ? "ACTIVE (pread paging)" : "standby (full RAM)",
                 all_vram_ ? 0 : opt.cpu_threads);
    return true;
}

const uint8_t* ExpertTierManager::ensure_in_ram(int l, int e, const int32_t* protected_ids, int n_protected) {
    LayerStorage& L = layers_[(size_t)l];
    ++lru_clock_;
    int s = L.slot_of_ram[(size_t)e];
    if (s >= 0) {
        L.ram_lru[(size_t)s] = lru_clock_;
        stats_.l2_ram_hits += 1;
        return L.h_slots + (size_t)s * L.stride;
    }
    // Cold miss -> L3 NVMe SSD pread into LRU-evicted L2 RAM slot
    int victim = -1;
    uint64_t best_lru = UINT64_MAX;
    for (int c = 0; c < L.ram_slots; ++c) {
        const int ce = L.ram_exp[(size_t)c];
        bool is_prot = false;
        for (int p = 0; p < n_protected; ++p) {
            if (protected_ids[p] == ce) { is_prot = true; break; }
        }
        if (is_prot) continue;
        if (L.ram_lru[(size_t)c] < best_lru) {
            best_lru = L.ram_lru[(size_t)c];
            victim = c;
        }
    }
    if (victim < 0) victim = 0;
    const int old_e = L.ram_exp[(size_t)victim];
    if (old_e >= 0) L.slot_of_ram[(size_t)old_e] = -1;
    uint8_t* dst = L.h_slots + (size_t)victim * L.stride;
    read_expert_from_ssd(L, e, dst);
    L.ram_exp[(size_t)victim] = e;
    L.slot_of_ram[(size_t)e] = victim;
    L.ram_lru[(size_t)victim] = lru_clock_;
    return dst;
}

void ExpertTierManager::run_cpu_misses(int l, int T, const float* h_act_f32,
                                       const int32_t* miss_toks, const int32_t* miss_exps,
                                       const int32_t* miss_dsts, int n_miss, float* h_out_f32) {
    if (n_miss <= 0) return;
    const auto t0 = Clock::now();
    LayerStorage& L = layers_[(size_t)l];
    const size_t H = (size_t)cfg_.hidden_size;

    // Quantize needed token activations once per token
    if ((size_t)T * strata::kernels::cpu::kNativeActBytes > act_buf_.size()) {
        act_buf_.resize((size_t)T * strata::kernels::cpu::kNativeActBytes);
    }
    if (T == 1) {
        strata::kernels::cpu::native_quant_act(L.cpu_fmt, h_act_f32, act_buf_.data());
    } else {
        for (int t = 0; t < T; ++t) {
            strata::kernels::cpu::native_quant_act(L.cpu_fmt, h_act_f32 + (size_t)t * H,
                                                   act_buf_.data() + (size_t)t * strata::kernels::cpu::kNativeActBytes);
        }
    }

    // Group miss entries by expert ID so each expert weight is read once across tokens in the batch
    std::vector<int> idx((size_t)n_miss);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return miss_exps[a] < miss_exps[b]; });

    // First ensure all unique missed experts are resident in L2 RAM (fetching cold misses from L3 NVMe SSD)
    std::vector<int32_t> unique_exps;
    unique_exps.reserve((size_t)n_miss);
    for (int i : idx) {
        if (unique_exps.empty() || unique_exps.back() != miss_exps[i]) unique_exps.push_back(miss_exps[i]);
    }

    jobs_.clear();
    size_t pos = 0;
    while (pos < idx.size()) {
        const int e = miss_exps[idx[pos]];
        const uint8_t* blob = ensure_in_ram(l, e, unique_exps.data(), (int)unique_exps.size());
        while (pos < idx.size() && miss_exps[idx[pos]] == e) {
            strata::kernels::cpu::ExpertJobMulti j{};
            j.blob = blob;
            j.nt = 0;
            while (pos < idx.size() && miss_exps[idx[pos]] == e && j.nt < strata::kernels::cpu::MAXT) {
                const int k = idx[pos++];
                const int tok = miss_toks[k];
                const int dst = miss_dsts[k];
                j.nact[j.nt] = act_buf_.data() + (size_t)tok * strata::kernels::cpu::kNativeActBytes;
                j.out[j.nt] = h_out_f32 + (size_t)dst * H;
                j.nt++;
            }
            jobs_.push_back(j);
        }
    }

    pool_->run_split_multi_native(L.cpu_fmt, jobs_.data(), (int)jobs_.size());
    stats_.l2_cpu_compute_ms += ms_since(t0);
}

void ExpertTierManager::record_routes(int l, const int32_t* expert_ids, int count) {
    auto& sc = layers_[(size_t)l].score;
    for (int i = 0; i < count; ++i) {
        const int e = expert_ids[i];
        if (e >= 0 && e < (int)sc.size()) sc[(size_t)e] += 1.0;
    }
}

void ExpertTierManager::rebalance(int max_swaps_per_layer, cudaStream_t stream) {
    if (all_vram_ || max_swaps_per_layer <= 0) return;
    for (int l = 0; l < (int)cfg_.n_layers; ++l) {
        LayerStorage& L = layers_[(size_t)l];
        const int ne = L.n_expert;
        if (L.vram_slots <= 0 || L.vram_slots >= ne) continue;

        // Collect candidates outside L1 (that are already warm in L2 RAM so rebalance never stalls on SSD)
        std::vector<int> cold_in_vram;
        cold_in_vram.reserve((size_t)L.vram_slots);
        for (int s = 0; s < L.vram_slots; ++s) cold_in_vram.push_back(s);
        std::sort(cold_in_vram.begin(), cold_in_vram.end(), [&](int sa, int sb) {
            return L.score[(size_t)L.vram_exp[(size_t)sa]] < L.score[(size_t)L.vram_exp[(size_t)sb]];
        });

        std::vector<int> hot_outside;
        for (int e = 0; e < ne; ++e) {
            if (L.slot_of_vram[(size_t)e] < 0 && L.slot_of_ram[(size_t)e] >= 0 && L.score[(size_t)e] > 0.0) {
                hot_outside.push_back(e);
            }
        }
        std::sort(hot_outside.begin(), hot_outside.end(), [&](int ea, int eb) {
            return L.score[(size_t)ea] > L.score[(size_t)eb];
        });

        int swaps = 0;
        const int lim = std::min({max_swaps_per_layer, (int)cold_in_vram.size(), (int)hot_outside.size()});
        for (int k = 0; k < lim; ++k) {
            const int s = cold_in_vram[(size_t)k];
            const int old_e = L.vram_exp[(size_t)s];
            const int new_e = hot_outside[(size_t)k];
            if (L.score[(size_t)new_e] <= L.score[(size_t)old_e] * 1.05) break;

            const int ram_s = L.slot_of_ram[(size_t)new_e];
            const uint8_t* src = L.h_slots + (size_t)ram_s * L.stride;
            cudaMemcpyAsync(L.d_slots + (size_t)s * L.stride, src, L.stride, cudaMemcpyHostToDevice, stream);

            L.slot_of_vram[(size_t)old_e] = -1;
            L.slot_of_vram[(size_t)new_e] = s;
            L.vram_exp[(size_t)s] = new_e;
            swaps++;
        }
        if (swaps > 0) {
            cudaMemcpyAsync(L.d_slot_of, L.slot_of_vram.data(), (size_t)ne * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            stats_.l1_swaps += swaps;
        }
        // Exponential decay
        for (double& v : L.score) v *= 0.5;
    }
}

} // namespace strata_tts
