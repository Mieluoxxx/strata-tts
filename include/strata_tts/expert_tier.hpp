#pragma once

#include "strata_tts/gguf_drama3.hpp"
#include "strata_tts/types.hpp"

#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_tts {

// Three-tier heterogeneous MoE expert engine:
//   L1: GPU VRAM hot expert cache (vram_slots per layer, Strata native [gate|up|down] blob)
//   L2: Pinned Host RAM warm expert pool (ram_slots per layer, computed in-place by Strata AVX2/AVX-512 ExpertPool)
//   L3: NVMe SSD cold expert backing store (direct pread into L2 LRU slot when ram_slots < 256)
// Plus Strata exponential-decay periodic rebalancing and STRP speaker prewarm profile persistence.
class ExpertTierManager {
public:
    ExpertTierManager() = default;
    ~ExpertTierManager();

    ExpertTierManager(const ExpertTierManager&) = delete;
    ExpertTierManager& operator=(const ExpertTierManager&) = delete;

    struct LayerStorage {
        int n_expert = 256;
        strata::kernels::NativeExpertLayout layout{};
        strata::kernels::cpu::NativeFmt cpu_fmt{};
        size_t stride = 0;

        // Backing file offsets & mmap pointers for L3 SSD / initial packing
        const uint8_t* mmap_g = nullptr;
        const uint8_t* mmap_u = nullptr;
        const uint8_t* mmap_d = nullptr;
        uint64_t file_off_g = 0;
        uint64_t file_off_u = 0;
        uint64_t file_off_d = 0;
        size_t src_gsz = 0;
        size_t src_dsz = 0;

        // L1 GPU hot slots
        int vram_slots = 0;
        uint8_t* d_slots = nullptr;       // [vram_slots * stride]
        int32_t* d_slot_of = nullptr;     // [n_expert] device lookup table (-1 if not in L1)
        std::vector<int> slot_of_vram;    // [n_expert]
        std::vector<int> vram_exp;        // [vram_slots]

        // L2 Pinned Host RAM warm slots
        int ram_slots = 0;
        uint8_t* h_slots = nullptr;       // [ram_slots * stride] cudaHostAlloc
        std::vector<int> slot_of_ram;     // [n_expert] (-1 if cold on L3 NVMe SSD)
        std::vector<int> ram_exp;         // [ram_slots]
        std::vector<uint64_t> ram_lru;    // [ram_slots]

        // Exponential-decay routing scores for periodic L1/L2 promotion
        std::vector<double> score;        // [n_expert]
    };

    bool init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt,
              cudaStream_t stream, std::string& err);

    bool all_in_vram() const noexcept { return all_vram_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t ram_bytes() const noexcept { return ram_bytes_; }

    const LayerStorage& layer(int l) const noexcept { return layers_[(size_t)l]; }
    LayerStorage& layer(int l) noexcept { return layers_[(size_t)l]; }

    // Fetch expert blob pointer in L2 Pinned RAM for CPU computation.
    // If expert is cold on L3 NVMe SSD (ram_slots < 256), reads it via pread into an evicted L2 LRU slot.
    // `protected_ids` prevents evicting another expert needed in the same layer/step.
    const uint8_t* ensure_in_ram(int l, int expert_id, const int32_t* protected_ids, int n_protected);

    // Run CPU in-place expert computation for all L1-miss experts in layer `l` (concurrently with GPU L1-hit kernel).
    // `h_act_f32`: [T * H] host activation (already copied via pinned DMA).
    // `miss_toks`, `miss_exps`, `miss_dsts`: list of `n_miss` entries to compute on CPU.
    // Writes outputs into `h_out_f32[dst * H]` (host pinned).
    void run_cpu_misses(int l, int T, const float* h_act_f32,
                        const int32_t* miss_toks, const int32_t* miss_exps, const int32_t* miss_dsts,
                        int n_miss, float* h_out_f32);

    // Record routing choices for a committed decode step (or prefill rows).
    void record_routes(int l, const int32_t* expert_ids, int count);

    // Periodic hot-expert rebalance (promote hottest experts from L2/L3 into L1 VRAM, halve scores).
    void rebalance(int max_swaps_per_layer, cudaStream_t stream);

    // Save/Load STRP speaker hot-expert prewarm profile to/from SSD.
    bool save_profile(const std::string& path) const;
    bool load_profile(const std::string& path, std::vector<std::vector<int>>& ranked_out) const;

    const TierStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }
    void add_l1_hits(int64_t n) noexcept { stats_.l1_gpu_hits += n; }

private:
    void pack_expert_from_mmap(const LayerStorage& L, int e, uint8_t* dst) const;
    void read_expert_from_ssd(const LayerStorage& L, int e, uint8_t* dst);

    const Drama3Gguf* gguf_ = nullptr;
    Drama3Config cfg_{};
    bool all_vram_ = false;
    size_t vram_bytes_ = 0;
    size_t ram_bytes_ = 0;
    uint64_t lru_clock_ = 0;
    TierStats stats_{};

    std::vector<LayerStorage> layers_;
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool_;
    std::vector<uint8_t> act_buf_; // quantized CPU activations per token
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs_;
};

} // namespace strata_tts
