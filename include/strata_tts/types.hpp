#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_tts {

// [0] = token id (text or semantic_begin + semantic_code), [1] = semantic_code (0..4095), [2..10] = 9 residual codes.
using Drama3Frame = std::array<int32_t, 11>;

struct Drama3Config {
    // Backbone (Qwen3.5-35B-A3B hybrid DeltaNet + FullAttn MoE)
    int64_t n_layers = 40;
    int64_t full_attn_interval = 4; // layers 3,7,11,...,39 are full attention
    int64_t hidden_size = 2048;
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t n_rot = 64;             // partial_rotary_factor = 0.25
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    // Gated DeltaNet
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 32;
    int64_t ssm_state_size = 128;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 8192; // 2*16*128 + 32*128
    int64_t ssm_value_dim = 4096;     // 32*128

    // MoE
    int64_t n_expert = 256;
    int64_t top_k = 8;
    int64_t moe_ff = 512;
    int64_t shared_ff = 512;

    // Vocabulary & semantic audio ids
    int64_t vocab_size = 252288;
    int32_t eos_token_id = 248046;
    int32_t semantic_begin = 248099;
    int32_t codebook_size = 4096;

    // Audio Tower (Codebook-MTP: 4 shared + 9 residual layers)
    int64_t tower_shared_layers = 4;
    int64_t tower_residual_layers = 9;
    int64_t tower_ff = 6144;
    int64_t tower_heads = 16;
    int64_t tower_kv_heads = 2;
    int64_t tower_head_dim = 256;
    int64_t tower_n_rot = 64;
    float tower_rope_theta = 10000000.0f;
    float tower_rms_eps = 1e-6f;
    int64_t vq_backbone_codebooks = 1;

    static constexpr int sample_rate = 44100;
    static constexpr int hop_length = 2048; // 21.5332 Hz audio frame rate

    bool is_full_attn(int64_t l) const noexcept {
        return ((l + 1) % full_attn_interval) == 0;
    }
    bool is_semantic(int32_t tok) const noexcept {
        return tok >= semantic_begin && tok < semantic_begin + codebook_size;
    }
};

struct EngineOptions {
    std::string model_path;
    std::string text;
    std::string out_wav = "output.wav";
    std::string ref_wav;
    std::string ref_text;

    // Memory / VRAM / SSD tiering controls
    int max_context = 2048;
    int vram_slots = 64;        // L1 GPU hot expert slots per layer (0..256)
    int ram_slots = 256;        // L2 Pinned RAM warm expert slots per layer (<256 enables L3 NVMe SSD paging)
    int cpu_threads = 8;        // CPU worker threads for in-place RAM expert compute
    int rebalance_every = 32;   // Dynamic hot-expert rebalance interval (steps)
    int rebalance_max_swaps = 8;// Max slots replaced per layer per rebalance
    bool tower_q8 = true;       // Online FP16 -> Q8_0 (W8A16) quantization for Audio Tower (-1.10 GiB VRAM)
    bool tower_graph = true;    // CUDA Graph capture for 13-layer Audio Tower decode
    bool audio_head_only = true;// 4097-row audio-only LM head (-540 MiB VRAM)
    bool kv_fp16 = true;        // FP16 KV cache for 10 FullAttn + 13 Tower layers
    bool q8_packed = false;     // Disable duplicate Q8_0 packed weight copies on 6GB cards (-1.42 GiB VRAM)

    // MiniMax-style async streaming codec controls
    std::string codec_device = "cpu"; // "cpu" saves 1.29 GiB VRAM, "gpu" for comparison
    bool async_codec = true;          // Async chunked streaming codec thread overlapped with AR
    int codec_first_chunk = 4;        // First chunk frames (~185 ms audio) for ultra-low TTFA
    int codec_chunk_frames = 8;       // Steady-state streaming chunk frames

    // Persistence / Prewarm (L3 SSD)
    std::string load_profile_path;    // Load STRP speaker/language hot-expert prewarm profile
    std::string dump_profile_path;    // Save STRP hot-expert profile after run
    std::string prefix_cache_dir;     // RAM L2 + NVMe SSD L3 speaker prefix snapshot directory

    // Generation & Sampling
    int max_frames = 300;
    uint32_t seed = 123;
    float temperature = 0.8f;
    float top_p = 0.9f;
    int top_k = 4097;
    bool greedy = false;

    // Diagnostics / Parity / Benchmark
    std::string dump_hidden_path;     // Dump backbone prefill & step hidden states for parity check
    int bench_steps = 0;              // If >0, run pure timed synthesis loop of N frames after prompt
};

struct TierStats {
    int64_t l1_gpu_hits = 0;
    int64_t l2_ram_hits = 0;
    int64_t l3_ssd_misses = 0;
    int64_t l1_swaps = 0;
    uint64_t l3_ssd_bytes_read = 0;
    double l2_cpu_compute_ms = 0.0;
    double l3_ssd_read_ms = 0.0;
};

struct RunMetrics {
    // Memory accounting (bytes)
    size_t vram_backbone_dense_bytes = 0;
    size_t vram_lm_head_bytes = 0;
    size_t vram_tower_bytes = 0;
    size_t vram_kv_state_bytes = 0;
    size_t vram_expert_cache_bytes = 0;
    size_t vram_codec_bytes = 0;
    size_t ram_expert_pool_bytes = 0;
    size_t vram_total_measured_bytes = 0;

    // Timing breakdown (ms)
    double load_ms = 0.0;
    double prefill_backbone_ms = 0.0;
    double prefill_tower_ms = 0.0;
    double decode_backbone_ms = 0.0;
    double decode_lm_head_ms = 0.0;
    double decode_tower_ms = 0.0;
    double decode_sampling_ms = 0.0;
    double codec_total_ms = 0.0;
    double codec_wait_tail_ms = 0.0; // Non-overlapped codec tail after AR finishes
    double ttfa_ms = 0.0;            // Time to first audio chunk decoded
    double wall_ms = 0.0;

    // Output & Tiering
    int64_t prompt_rows = 0;
    int64_t generated_frames = 0;
    double audio_duration_s = 0.0;
    bool prefix_cache_hit = false;
    TierStats tier;
};

} // namespace strata_tts
