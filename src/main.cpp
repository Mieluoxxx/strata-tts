#include "strata_tts/audio_tower.hpp"
#include "strata_tts/backbone.hpp"
#include "strata_tts/frontend_codec.hpp"
#include "strata_tts/gguf_drama3.hpp"
#include "strata_tts/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint64_t hash_prompt(const std::vector<strata_tts::Drama3Frame>& frames) {
    uint64_t h = 14695981039346656037ull;
    for (const auto& f : frames) {
        for (int32_t v : f) {
            h ^= (uint64_t)(uint32_t)v;
            h *= 1099511628211ull;
        }
    }
    return h;
}

bool save_prefix_disk(const std::string& path, const strata_tts::BackboneSnapshot& b, const strata_tts::TowerSnapshot& t) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const char magic[4] = {'S', 'P', 'F', 'X'};
    out.write(magic, 4);
    auto write_vec = [&](const auto& v) {
        uint64_t n = v.size();
        out.write(reinterpret_cast<const char*>(&n), 8);
        if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(n * sizeof(v[0])));
    };
    out.write(reinterpret_cast<const char*>(&b.pos), 8);
    write_vec(b.last_hidden);
    write_vec(b.gdn_blob);
    write_vec(b.kv_blob);
    out.write(reinterpret_cast<const char*>(&t.pos), 8);
    write_vec(t.kv_blob);
    return (bool)out;
}

bool load_prefix_disk(const std::string& path, strata_tts::BackboneSnapshot& b, strata_tts::TowerSnapshot& t) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "SPFX", 4) != 0) return false;
    auto read_vec = [&](auto& v) {
        uint64_t n = 0;
        in.read(reinterpret_cast<char*>(&n), 8);
        v.resize((size_t)n);
        if (n > 0) in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(v[0])));
    };
    in.read(reinterpret_cast<char*>(&b.pos), 8);
    read_vec(b.last_hidden);
    read_vec(b.gdn_blob);
    read_vec(b.kv_blob);
    in.read(reinterpret_cast<char*>(&t.pos), 8);
    read_vec(t.kv_blob);
    return (bool)in;
}

void print_usage() {
    std::fprintf(stderr,
        "Strata-TTS (Drama-3 Hybrid MoE + MiniMax Async Streaming TTS Engine)\n"
        "Usage: strata-tts --model <drama3.gguf> --text <text> --out <out.wav> [options]\n"
        "  --vram-slots N        L1 GPU hot expert slots/layer (0..256, default 64)\n"
        "  --ram-slots N         L2 Pinned RAM warm slots/layer (<256 enables L3 NVMe SSD paging, default 256)\n"
        "  --cpu-threads N       CPU threads for in-place RAM expert compute (default 8)\n"
        "  --max-context N       KV cache capacity (default 2048)\n"
        "  --tower-fp16          Keep Audio Tower in FP16 (default: online Q8_0 W8A16, saves 1.10 GiB VRAM)\n"
        "  --no-tower-graph      Disable Audio Tower CUDA Graph capture\n"
        "  --full-lm-head        Keep full 252k LM head (default: 4097 audio-only rows, saves 540 MiB VRAM)\n"
        "  --codec-device cpu|gpu Fish DAC codec device (default cpu, saves 1.29 GiB VRAM)\n"
        "  --no-async-codec      Disable MiniMax-style async chunked streaming codec overlap\n"
        "  --first-chunk N       First streaming codec chunk frames for TTFA (default 4)\n"
        "  --chunk-frames N      Steady-state streaming codec chunk frames (default 8)\n"
        "  --load-profile PATH   Load STRP hot-expert prewarm profile from SSD\n"
        "  --dump-profile PATH   Save STRP hot-expert profile to SSD after run\n"
        "  --prefix-cache DIR    Enable SSD L3 prefix state snapshot caching\n"
        "  --ref-wav PATH        Reference audio WAV for zero-shot voice cloning\n"
        "  --ref-text TEXT       Transcript for reference audio\n"
        "  --max-frames N        Max audio frames to generate (default 300)\n"
        "  --seed N              RNG seed (default 123)\n"
        "  --temp F              Sampling temperature (default 0.8)\n"
        "  --top-p F             Top-p nucleus sampling (default 0.9)\n"
        "  --greedy              Greedy decoding (temp=0, for parity testing)\n"
        "  --dump-hidden PATH    Dump backbone prefill hidden & first step logits (binary F32) for parity\n");
}

} // namespace

int main(int argc, char** argv) {
    strata_tts::EngineOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--model") opt.model_path = next();
        else if (a == "--text") opt.text = next();
        else if (a == "--out") opt.out_wav = next();
        else if (a == "--ref-wav") opt.ref_wav = next();
        else if (a == "--ref-text") opt.ref_text = next();
        else if (a == "--vram-slots") opt.vram_slots = std::atoi(next().c_str());
        else if (a == "--ram-slots") opt.ram_slots = std::atoi(next().c_str());
        else if (a == "--cpu-threads") opt.cpu_threads = std::atoi(next().c_str());
        else if (a == "--max-context") opt.max_context = std::atoi(next().c_str());
        else if (a == "--rebalance-every") opt.rebalance_every = std::atoi(next().c_str());
        else if (a == "--tower-fp16") opt.tower_q8 = false;
        else if (a == "--tower-q8") opt.tower_q8 = true;
        else if (a == "--no-tower-graph") opt.tower_graph = false;
        else if (a == "--full-lm-head") opt.audio_head_only = false;
        else if (a == "--q8-packed") opt.q8_packed = true;
        else if (a == "--codec-device") opt.codec_device = next();
        else if (a == "--no-async-codec") opt.async_codec = false;
        else if (a == "--first-chunk") opt.codec_first_chunk = std::atoi(next().c_str());
        else if (a == "--chunk-frames") opt.codec_chunk_frames = std::atoi(next().c_str());
        else if (a == "--load-profile") opt.load_profile_path = next();
        else if (a == "--dump-profile") opt.dump_profile_path = next();
        else if (a == "--prefix-cache") opt.prefix_cache_dir = next();
        else if (a == "--max-frames") opt.max_frames = std::atoi(next().c_str());
        else if (a == "--seed") opt.seed = (uint32_t)std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--temp") opt.temperature = std::strtof(next().c_str(), nullptr);
        else if (a == "--top-p") opt.top_p = std::strtof(next().c_str(), nullptr);
        else if (a == "--top-k") opt.top_k = std::atoi(next().c_str());
        else if (a == "--greedy") opt.greedy = true;
        else if (a == "--dump-hidden") opt.dump_hidden_path = next();
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); print_usage(); return 2; }
    }
    if (opt.model_path.empty() || opt.text.empty()) {
        print_usage();
        return 2;
    }

    strata_tts::Drama3Config cfg;
    strata_tts::RunMetrics metrics;

    size_t free_before = 0, total_vram = 0;
    cudaMemGetInfo(&free_before, &total_vram);

    const auto t_load0 = Clock::now();
    std::string err;

    // 1. Open zero-copy mmap GGUF
    strata_tts::Drama3Gguf gguf;
    if (!gguf.open(opt.model_path, err)) {
        std::fprintf(stderr, "Failed to open GGUF: %s\n", err.c_str());
        return 1;
    }

    // 2. Init 40-layer hybrid MoE backbone
    strata_tts::Drama3Backbone backbone;
    if (!backbone.init(gguf, cfg, opt, err)) {
        std::fprintf(stderr, "Backbone init failed: %s\n", err.c_str());
        return 1;
    }

    // 3. Init 13-layer Codebook-MTP Audio Tower (online Q8_0 or FP16 + CUDA Graph)
    strata_tts::Drama3AudioTower tower;
    if (!tower.init(gguf, cfg, opt, backbone.codebook_embeddings_host(), backbone.stream(), err)) {
        std::fprintf(stderr, "AudioTower init failed: %s\n", err.c_str());
        return 1;
    }

    // 4. Init Drama-3 Tokenizer & Fish DAC Codec (CPU by default -> 0 VRAM)
    strata_tts::Drama3FrontendAndCodec frontend;
    if (!frontend.init(opt, err)) {
        std::fprintf(stderr, "Frontend+Codec init failed: %s\n", err.c_str());
        return 1;
    }

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_vram);
    metrics.load_ms = ms_since(t_load0);
    metrics.vram_backbone_dense_bytes = backbone.vram_dense_bytes();
    metrics.vram_lm_head_bytes = backbone.vram_lm_head_bytes();
    metrics.vram_tower_bytes = tower.vram_bytes();
    metrics.vram_kv_state_bytes = backbone.vram_kv_state_bytes() + tower.vram_kv_bytes();
    metrics.vram_expert_cache_bytes = backbone.tier().vram_bytes();
    metrics.ram_expert_pool_bytes = backbone.tier().ram_bytes();
    metrics.vram_total_measured_bytes = (free_before > free_after) ? (free_before - free_after) : 0;

    // Build Drama-3 prompt frames
    const auto prompt = frontend.build_prompt(opt.text, opt.ref_wav, opt.ref_text, opt.max_context - 1);
    metrics.prompt_rows = (int64_t)prompt.size();
    const int max_frames = std::min(opt.max_frames, opt.max_context - (int)prompt.size());
    if (max_frames <= 0) {
        std::fprintf(stderr, "Prompt too long (%zu rows) for max_context=%d\n", prompt.size(), opt.max_context);
        return 1;
    }

    // Reset tier counters before timed synthesis
    backbone.tier().reset_stats();
    backbone.reset();
    tower.reset();

    const auto t_gen0 = Clock::now();
    std::vector<float> cur_hidden((size_t)cfg.hidden_size);

    // Optional L3 SSD prefix cache lookup
    std::string pcache_file;
    if (!opt.prefix_cache_dir.empty()) {
        std::filesystem::create_directories(opt.prefix_cache_dir);
        char hex[32];
        std::snprintf(hex, sizeof hex, "%016llx.spfx", (unsigned long long)hash_prompt(prompt));
        pcache_file = (std::filesystem::path(opt.prefix_cache_dir) / hex).string();
        strata_tts::BackboneSnapshot bsnap;
        strata_tts::TowerSnapshot tsnap;
        if (load_prefix_disk(pcache_file, bsnap, tsnap)) {
            const auto tp0 = Clock::now();
            backbone.restore_snapshot(bsnap);
            tower.restore_snapshot(tsnap);
            cur_hidden = bsnap.last_hidden;
            metrics.prefill_backbone_ms = ms_since(tp0);
            metrics.prefix_cache_hit = true;
        }
    }

    if (!metrics.prefix_cache_hit) {
        std::vector<float> prompt_emb;
        backbone.embed_frames_host(prompt, prompt_emb);

        std::vector<float> prefill_hidden;
        const auto tp0 = Clock::now();
        backbone.prefill(prompt_emb, (int)prompt.size(), prefill_hidden);
        metrics.prefill_backbone_ms = ms_since(tp0);

        const auto tt0 = Clock::now();
        tower.prefill(prefill_hidden, prompt, 0);
        metrics.prefill_tower_ms = ms_since(tt0);

        const size_t H = (size_t)cfg.hidden_size;
        std::memcpy(cur_hidden.data(), prefill_hidden.data() + (prompt.size() - 1) * H, H * sizeof(float));

        if (!pcache_file.empty()) {
            auto bsnap = backbone.capture_snapshot();
            auto tsnap = tower.capture_snapshot((int64_t)prompt.size() - 1);
            save_prefix_disk(pcache_file, bsnap, tsnap);
        }
    }

    // Start MiniMax-style async chunked streaming codec thread
    frontend.begin_stream(opt.async_codec, opt.codec_first_chunk, opt.codec_chunk_frames, t_gen0);

    // Autoregressive generation loop
    strata_tts::Drama3Frame current = prompt.back();
    std::mt19937 rng(opt.seed);
    std::deque<int32_t> recent;
    std::vector<strata_tts::Drama3Frame> generated;
    generated.reserve((size_t)max_frames);
    std::vector<float> logits_4097;
    std::vector<float> next_emb((size_t)cfg.hidden_size);

    std::ofstream dump_f;
    if (!opt.dump_hidden_path.empty()) {
        dump_f.open(opt.dump_hidden_path, std::ios::binary);
        // Write prefill last hidden [2048 f32]
        dump_f.write(reinterpret_cast<const char*>(cur_hidden.data()), (std::streamsize)(cur_hidden.size() * 4));
    }

    for (int step = 0; step < max_frames; ++step) {
        // 1. Audio-only LM Head (4097 rows = 8.9 MiB)
        const auto tl0 = Clock::now();
        backbone.lm_head_from_last(logits_4097);
        metrics.decode_lm_head_ms += ms_since(tl0);

        if (step == 0 && dump_f) {
            dump_f.write(reinterpret_cast<const char*>(logits_4097.data()), (std::streamsize)(logits_4097.size() * 4));
        }

        // 2. Semantic token sampling + repetition-avoiding resample (matches Fish Drama-3 spec)
        const auto ts0 = Clock::now();
        const int32_t first = strata_tts::sample_logits_host(
            logits_4097.data(), (int)logits_4097.size(), opt.temperature, opt.top_k, opt.top_p, opt.greedy, rng);
        const int32_t second = strata_tts::sample_logits_host(
            logits_4097.data(), (int)logits_4097.size(), 1.0f, 30, 0.95f, opt.greedy, rng);
        const int32_t first_tok = (first == 0) ? cfg.eos_token_id : (cfg.semantic_begin + first - 1);
        const bool repeats = (!opt.greedy && first != 0 && std::find(recent.begin(), recent.end(), first_tok) != recent.end());
        const int32_t selected = repeats ? second : first;
        metrics.decode_sampling_ms += ms_since(ts0);

        if (selected == 0) break; // EOS

        // 3. 13-layer Codebook-MTP Audio Tower (9 residual codebooks)
        const int64_t pos = backbone.pos() - 1;
        const auto tt0 = Clock::now();
        double tower_samp_ms = 0.0;
        strata_tts::Drama3Frame next = tower.decode_frame(
            cur_hidden.data(), current, selected - 1, pos,
            opt.temperature, opt.top_k, opt.top_p, opt.greedy, rng, &tower_samp_ms);
        metrics.decode_tower_ms += (ms_since(tt0) - tower_samp_ms);
        metrics.decode_sampling_ms += tower_samp_ms;

        generated.push_back(next);
        recent.push_back(next[0]);
        if (recent.size() > 16) recent.pop_front();

        // Push frame to MiniMax-style async streaming codec immediately!
        frontend.push_frame(next);
        current = next;

        if (step + 1 >= max_frames) break;

        // 4. Advance 40-layer Hybrid MoE Backbone by 1 frame (Host-side embedding lookup -> GPU/CPU hybrid step)
        const auto tb0 = Clock::now();
        std::vector<strata_tts::Drama3Frame> one_frame = {current};
        backbone.embed_frames_host(one_frame, next_emb);
        backbone.step(next_emb.data(), cur_hidden.data());
        metrics.decode_backbone_ms += ms_since(tb0);
    }

    // Finish async codec stream & collect PCM
    auto pcm = frontend.finish_stream(&metrics.codec_total_ms, &metrics.codec_wait_tail_ms, &metrics.ttfa_ms);
    metrics.wall_ms = ms_since(t_gen0);
    metrics.generated_frames = (int64_t)generated.size();
    metrics.audio_duration_s = (double)pcm.size() / (double)cfg.sample_rate;
    metrics.tier = backbone.tier().stats();

    if (!opt.dump_profile_path.empty()) {
        if (backbone.tier().save_profile(opt.dump_profile_path)) {
            std::fprintf(stderr, "[strata-tts] saved STRP prewarm profile: %s\n", opt.dump_profile_path.c_str());
        }
    }

    if (!pcm.empty() && !opt.out_wav.empty()) {
        if (!strata_tts::Drama3FrontendAndCodec::write_wav(opt.out_wav, pcm, cfg.sample_rate)) {
            std::fprintf(stderr, "Failed to write WAV: %s\n", opt.out_wav.c_str());
            return 1;
        }
    }

    const double rtf = metrics.audio_duration_s > 0 ? (metrics.wall_ms / 1000.0) / metrics.audio_duration_s : 0.0;
    const double fps = metrics.wall_ms > 0 ? (double)metrics.generated_frames / (metrics.wall_ms / 1000.0) : 0.0;
    const int64_t tot_exp = metrics.tier.l1_gpu_hits + metrics.tier.l2_ram_hits + metrics.tier.l3_ssd_misses;
    const double l1_pct = tot_exp ? 100.0 * (double)metrics.tier.l1_gpu_hits / (double)tot_exp : 0.0;
    const double l2_pct = tot_exp ? 100.0 * (double)metrics.tier.l2_ram_hits / (double)tot_exp : 0.0;
    const double l3_pct = tot_exp ? 100.0 * (double)metrics.tier.l3_ssd_misses / (double)tot_exp : 0.0;

    std::printf(
        "\n==================== STRATA-TTS REPORT ====================\n"
        "Output WAV     : %s (%.2f s, %lld frames @ 21.53 Hz)\n"
        "VRAM Measured  : %.2f GiB total (dense=%.2f GiB, lm_head=%.1f MiB, tower=%.2f GiB, kv+gdn=%.1f MiB, L1_experts=%.2f GiB)\n"
        "RAM ExpertPool : %.2f GiB (L2 %d/256 slots/layer, L3 SSD=%s)\n"
        "Timing (ms)    : wall=%.1f ms | TTFA=%.1f ms | prefill=%.1f (bb=%.1f, tw=%.1f%s)\n"
        "Decode (ms)    : backbone=%.1f (%.2f ms/f) | lm_head=%.1f | tower=%.1f (%.2f ms/f) | sample=%.1f\n"
        "Codec (ms)     : total=%.1f ms on %s | tail_wait=%.1f ms (overlapped=%.1f%%)\n"
        "Throughput     : %.2f frames/s | RTF=%.3f (%.2fx realtime)\n"
        "Tiering Stats  : L1_GPU=%.1f%% (%lld) | L2_RAM=%.1f%% (%lld) | L3_SSD=%.1f%% (%lld, %.1f MiB in %.1f ms) | L1_swaps=%lld | CPU_ms=%.1f\n"
        "===========================================================\n",
        opt.out_wav.c_str(), metrics.audio_duration_s, (long long)metrics.generated_frames,
        (double)metrics.vram_total_measured_bytes / (1 << 30),
        (double)metrics.vram_backbone_dense_bytes / (1 << 30),
        (double)metrics.vram_lm_head_bytes / (1 << 20),
        (double)metrics.vram_tower_bytes / (1 << 30),
        (double)metrics.vram_kv_state_bytes / (1 << 20),
        (double)metrics.vram_expert_cache_bytes / (1 << 30),
        (double)metrics.ram_expert_pool_bytes / (1 << 30), opt.ram_slots,
        (opt.vram_slots < 256 && opt.ram_slots < 256) ? "ON" : "OFF",
        metrics.wall_ms, metrics.ttfa_ms,
        metrics.prefill_backbone_ms + metrics.prefill_tower_ms,
        metrics.prefill_backbone_ms, metrics.prefill_tower_ms,
        metrics.prefix_cache_hit ? ", CACHE HIT!" : "",
        metrics.decode_backbone_ms, metrics.generated_frames ? metrics.decode_backbone_ms / metrics.generated_frames : 0.0,
        metrics.decode_lm_head_ms,
        metrics.decode_tower_ms, metrics.generated_frames ? metrics.decode_tower_ms / metrics.generated_frames : 0.0,
        metrics.decode_sampling_ms,
        metrics.codec_total_ms, opt.codec_device.c_str(), metrics.codec_wait_tail_ms,
        metrics.codec_total_ms > 0 ? std::max(0.0, 100.0 * (1.0 - metrics.codec_wait_tail_ms / metrics.codec_total_ms)) : 0.0,
        fps, rtf, rtf > 0 ? 1.0 / rtf : 0.0,
        l1_pct, (long long)metrics.tier.l1_gpu_hits,
        l2_pct, (long long)metrics.tier.l2_ram_hits,
        l3_pct, (long long)metrics.tier.l3_ssd_misses,
        (double)metrics.tier.l3_ssd_bytes_read / (1 << 20), metrics.tier.l3_ssd_read_ms,
        (long long)metrics.tier.l1_swaps, metrics.tier.l2_cpu_compute_ms);

    return 0;
}
