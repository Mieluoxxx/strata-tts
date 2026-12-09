#pragma once

#include "strata_tts/expert_tier.hpp"
#include "strata_tts/gguf_drama3.hpp"
#include "strata_tts/types.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_tts {

// Snapshot of all 40-layer backbone recurrent + KV states (for RAM L2 / SSD L3 speaker prefix cache).
struct BackboneSnapshot {
    int64_t pos = 0;
    std::vector<float> last_hidden;
    std::vector<uint8_t> gdn_blob; // 30 layers of (conv + S)
    std::vector<uint8_t> kv_blob;  // 10 layers of (K[0..pos-1], V[0..pos-1]) in FP16
};

// 40-layer Drama-3 Hybrid DeltaNet + FullAttn + Three-Tier MoE Backbone Engine.
class Drama3Backbone {
public:
    Drama3Backbone() = default;
    ~Drama3Backbone();

    Drama3Backbone(const Drama3Backbone&) = delete;
    Drama3Backbone& operator=(const Drama3Backbone&) = delete;

    bool init(const Drama3Gguf& gguf, const Drama3Config& cfg, const EngineOptions& opt, std::string& err);

    void reset();

    // Host-side zero-VRAM embedding lookup: mixes token_embd + codebook_embeddings[book 1] / sqrt(2) for semantic frames.
    void embed_frames_host(const std::vector<Drama3Frame>& frames, std::vector<float>& out_f32) const;

    // Prefill `T` frames (embeddings [T * H] on host). Returns all T hidden states [T * H] on host (after final norm).
    void prefill(const std::vector<float>& embeddings_f32, int T, std::vector<float>& hidden_out_f32);

    // Single decode step for 1 frame embedding [H] on host. Returns normed hidden state [H] on host.
    void step(const float* embedding_f32, float* hidden_out_f32);

    // Compute 4097-way [EOS, semantic 0..4095] logits on GPU from current normed hidden state (already on GPU in d_hidden_last_).
    void lm_head_from_last(std::vector<float>& logits_out_4097);

    // Capture / Restore prefix state for speaker reference caching (RAM / SSD).
    BackboneSnapshot capture_snapshot() const;
    void restore_snapshot(const BackboneSnapshot& snap);

    // Accessors for metrics & diagnostics
    cudaStream_t stream() const noexcept { return stream_; }
    ExpertTierManager& tier() noexcept { return tier_; }
    const ExpertTierManager& tier() const noexcept { return tier_; }
    int64_t pos() const noexcept { return pos_; }
    size_t vram_dense_bytes() const noexcept { return vram_dense_bytes_; }
    size_t vram_lm_head_bytes() const noexcept { return vram_lm_head_bytes_; }
    size_t vram_kv_state_bytes() const noexcept { return vram_kv_state_bytes_; }

    // Host-side codebook embedding lookup helper for Audio Tower (zero VRAM).
    const std::vector<float>& codebook_embeddings_host() const noexcept { return code_emb_host_; }

private:
    struct Mat {
        uint8_t* d = nullptr;
        int type = 0;
        int n_in = 0;
        int n_out = 0;
    };

    struct Layer {
        bool full_attn = false;
        const float* attn_norm = nullptr;
        const float* post_norm = nullptr;
        // GDN
        Mat qkv, zg, ssm_out;
        const float* alpha = nullptr;
        const float* beta = nullptr;
        const float* dt = nullptr;
        const float* ssm_a = nullptr;
        const float* conv = nullptr;
        const float* ssm_norm = nullptr;
        // Full Attn
        Mat wq, wk, wv, wo;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        // MoE
        int n_expert = 256;
        const float* router = nullptr;
        const float* sh_gate_inp = nullptr;
        Mat sh_gate, sh_up, sh_down;
        // Recurrent / KV State
        float* d_conv_hist = nullptr; // [8192 * 3]
        float* d_ssm_state = nullptr; // [32 * 128 * 128]
        __half* d_k_cache = nullptr;  // [2 * max_ctx * 256]
        __half* d_v_cache = nullptr;  // [2 * max_ctx * 256]
    };

    void run_tokens(const float* host_emb, int T, float* host_hidden_out, bool is_prefill);
    void mm_q8(const Mat& w, const void* x_q8_1, float* y, int T);
    void mm_f32_rows(const float* W_d, const float* x_d, float* y_d, int n_in, int n_out, int T);

    const Drama3Gguf* gguf_ = nullptr;
    Drama3Config cfg_{};
    EngineOptions opt_{};
    int max_ctx_ = 2048;
    int max_chunk_ = 512;
    int64_t pos_ = 0;
    int64_t decode_steps_ = 0;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cudaEvent_t ev_route_ = nullptr;

    // Host-side zero-VRAM embeddings
    const GgufTensor* emb_tensor_ = nullptr;
    std::vector<float> code_emb_host_; // [10 * 4096 * 2048] on host

    // GPU weights
    std::vector<Layer> layers_;
    const float* d_out_norm_ = nullptr;
    Mat lm_head_{}; // 4097 rows (audio-only) or 252288 rows
    bool audio_head_only_ = true;

    // Tiered MoE expert manager
    ExpertTierManager tier_;

    // GPU scratch buffers
    float* d_x_ = nullptr;
    float* d_h_ = nullptr;
    float* d_y_ = nullptr;
    float* d_qkv_ = nullptr;
    float* d_hc_ = nullptr;
    float* d_z_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_gdn_y_ = nullptr;
    float* d_qg_ = nullptr;
    float* d_q_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_att_ = nullptr;
    float* d_rlogits_ = nullptr;
    float* d_ewts_ = nullptr;
    float* d_eparts_ = nullptr;
    float* d_moe_out_ = nullptr;
    float* d_sg_ = nullptr;
    float* d_su_ = nullptr;
    float* d_sh_ = nullptr;
    float* d_sy_ = nullptr;
    float* d_sgate_ = nullptr;
    float* d_hidden_last_ = nullptr;
    float* d_logits_ = nullptr;

    void* d_xq8_ = nullptr;
    void* d_q8_ = nullptr;
    void* d_escr_ = nullptr;

    int32_t* d_ids_ = nullptr;
    unsigned long long* d_grp_ptr_ = nullptr;
    int32_t* d_grp_start_ = nullptr;
    int32_t* d_n_groups_ = nullptr;
    int32_t* d_ent_dst_ = nullptr;
    int32_t* d_ent_tok_ = nullptr;
    int32_t* d_miss_dst_ = nullptr;
    float* d_cpu_eparts_ = nullptr;

    // Pinned host staging for hybrid GPU/CPU overlap
    float* h_act_pin_ = nullptr;
    float* h_cpu_out_pin_ = nullptr;
    int32_t* h_ids_pin_ = nullptr;
    float* h_hidden_pin_ = nullptr;

    // Allocation tracking for cleanup & VRAM accounting
    std::vector<void*> gpu_allocs_;
    size_t vram_dense_bytes_ = 0;
    size_t vram_lm_head_bytes_ = 0;
    size_t vram_kv_state_bytes_ = 0;
};

} // namespace strata_tts
