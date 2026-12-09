#pragma once

#include "strata_tts/gguf_drama3.hpp"
#include "strata_tts/types.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace strata_tts {

struct TowerSnapshot {
    int64_t pos = 0;
    std::vector<uint8_t> kv_blob; // 13 layers of (K[0..pos-1], V[0..pos-1]) in FP16
};

// 13-layer Codebook-MTP Audio Tower (4 shared enrichment + 9 residual codebook layers).
// Supports:
//   - Online FP16 -> Q8_0 (W8A16) weight quantization at load (-1.10 GiB VRAM, Strata DP4A MMVQ kernels)
//   - Full FP16 mode (via cuBLAS) for exact parity comparison
//   - Device-position CUDA Graph capture for decode (shared 4-layer block + each residual layer)
class Drama3AudioTower {
public:
    Drama3AudioTower() = default;
    ~Drama3AudioTower();

    Drama3AudioTower(const Drama3AudioTower&) = delete;
    Drama3AudioTower& operator=(const Drama3AudioTower&) = delete;

    bool init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt,
              const std::vector<float>& code_emb_host, cudaStream_t stream, std::string& err);

    void reset();

    // Prefill tower KV caches on prompt frames [0..frames.size()-2] using backbone hidden states.
    void prefill(const std::vector<float>& backbone_hidden_f32, const std::vector<Drama3Frame>& frames, int64_t prefix = 0);

    // Decode all 9 residual codebooks for one generated frame at `position`, given:
    //   - `backbone_hidden_f32` [H]
    //   - `current` previous frame (provides extra = sum_{book=2..9} codebook_embeddings[book] for layer 0)
    //   - `semantic_code` (0..4095)
    // Returns completed Drama3Frame with all 10 codebooks populated.
    Drama3Frame decode_frame(const float* backbone_hidden_f32, const Drama3Frame& current,
                             int32_t semantic_code, int64_t position,
                             float temperature, int top_k, float top_p, bool greedy,
                             std::mt19937& rng, double* sampling_ms_acc = nullptr);

    TowerSnapshot capture_snapshot(int64_t valid_len) const;
    void restore_snapshot(const TowerSnapshot& snap);

    size_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t vram_kv_bytes() const noexcept { return vram_kv_bytes_; }

private:
    struct TowerMat {
        uint8_t* d = nullptr; // Q8_0 bytes if q8_mode, else __half bytes
        bool is_q8 = false;
        int n_in = 0;
        int n_out = 0;
    };

    struct Layer {
        // Embedding table [4096, 2048] on GPU (Q8_0 or F16)
        uint8_t* d_emb = nullptr;
        bool emb_is_q8 = false;

        const float* enorm = nullptr;
        const float* hnorm = nullptr;
        const float* input_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* post_norm = nullptr;
        const float* final_norm = nullptr;

        TowerMat eh;
        TowerMat qkv;
        TowerMat wo;
        TowerMat gate;
        TowerMat up;
        TowerMat down;
        TowerMat head; // valid for residual layers (4..12)

        __half* d_k_cache = nullptr; // [2 * max_ctx * 256]
        __half* d_v_cache = nullptr; // [2 * max_ctx * 256]
    };

    void compute_extra_host(const Drama3Frame& frame, float* out_f32) const;
    void mm_tower(const TowerMat& w, const float* x_f32, void* x_q8, float* y_f32, int T, bool reuse_q8 = false);
    void run_layer_step_device(int li, bool has_extra, bool compute_head);
    void run_layer_prefill(int li, int T, int pos0, bool has_extra);

    Drama3Config cfg_{};
    EngineOptions opt_{};
    int max_ctx_ = 2048;
    bool use_q8_ = true;
    bool use_graph_ = true;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    const std::vector<float>* code_emb_host_ = nullptr;

    std::vector<Layer> layers_; // 13 layers (0..3 shared, 4..12 residual)

    // Device scratch
    float* d_hidden_ = nullptr;   // [T * H]
    float* d_emb_ = nullptr;      // [T * H]
    float* d_extra_ = nullptr;    // [T * H]
    float* d_eh_cat_ = nullptr;   // [T * 2*H]
    float* d_mixed_ = nullptr;    // [T * H]
    float* d_norm_ = nullptr;     // [T * H]
    float* d_qkv_ = nullptr;      // [T * (2*QD + 2*KVD)]
    float* d_q_ = nullptr;        // [T * QD]
    float* d_gate_ = nullptr;     // [T * QD]
    float* d_att_ = nullptr;      // [T * QD]
    float* d_proj_ = nullptr;     // [T * H]
    float* d_ff_g_ = nullptr;     // [T * FF]
    float* d_ff_u_ = nullptr;     // [T * FF]
    float* d_ff_h_ = nullptr;     // [T * FF]
    float* d_logits_ = nullptr;   // [4096]
    __half* d_x16_ = nullptr;     // [T * max_in] (FP16 fallback path)
    void* d_q8_ = nullptr;        // Q8_1 quantized activation scratch

    // Device scalars for CUDA Graph reuse across positions/codes
    int32_t* d_pos_ = nullptr;    // [1]
    int32_t* d_code_ = nullptr;   // [1]
    float* d_mask_ = nullptr;     // [1]
    int32_t* d_codes_prefill_ = nullptr; // [max_ctx]
    float* d_masks_prefill_ = nullptr;   // [max_ctx]

    // Pinned host staging
    float* h_logits_pin_ = nullptr; // [4096]
    float* h_extra_pin_ = nullptr;  // [H]
    float* h_hidden_pin_ = nullptr; // [H]
    int32_t* h_scalar_pin_ = nullptr; // [4] (pos, code)

    // CUDA Graphs: shared_graph_ runs layers 0..3; res_graphs_[0..8] run layer 4+i + head
    cudaGraphExec_t shared_graph_ = nullptr;
    std::vector<cudaGraphExec_t> res_graphs_;

    std::vector<void*> gpu_allocs_;
    size_t vram_bytes_ = 0;
    size_t vram_kv_bytes_ = 0;
};

// Shared top-p / top-k / temperature sampler used by both Backbone and Audio Tower.
int32_t sample_logits_host(const float* logits, int n, float temperature, int top_k, float top_p,
                           bool greedy, std::mt19937& rng);

} // namespace strata_tts
