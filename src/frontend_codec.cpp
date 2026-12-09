#include "strata_tts/frontend_codec.hpp"

#include "engine/community_models/fish_drama3/assets.h"
#include "engine/community_models/fish_drama3/prompt.h"
#include "engine/community_models/fish_drama3/tokenizer_text.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/fish_dac_codec_runtime.h"
#include "engine/framework/core/backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace strata_tts {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Drama3FrontendAndCodec::Impl {
    std::shared_ptr<const engine::models::fish_drama3::Drama3Assets> assets;
    std::unique_ptr<engine::models::fish_drama3::Drama3TextTokenizer> tokenizer;
    std::unique_ptr<engine::core::ExecutionContext> codec_exec;
    std::unique_ptr<engine::codecs::FishDacCodecRuntime> codec;
    bool use_gpu = false;

    // Async chunked streaming state (MiniMax-style low-TTFA pipeline)
    bool async_mode = true;
    int first_chunk = 4;
    int steady_chunk = 8;
    Clock::time_point gen_start;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Drama3Frame> queue;
    bool done = false;
    std::exception_ptr worker_err;
    std::thread worker;

    std::vector<float> pcm_out;
    double codec_total_ms = 0.0;
    double ttfa_ms = 0.0;
    bool got_first = false;

    void decode_chunk_internal(const std::vector<Drama3Frame>& chunk) {
        if (chunk.empty()) return;
        const auto t0 = Clock::now();
        engine::codecs::FishDacCodes codes;
        codes.codebooks = 10;
        codes.frames = (int64_t)chunk.size();
        codes.codes.resize(chunk.size() * 10);
        for (size_t book = 0; book < 10; ++book) {
            for (size_t f = 0; f < chunk.size(); ++f) {
                codes.codes[book * chunk.size() + f] = chunk[f][1 + book];
            }
        }
        auto buf = codec->decode_stream(codes);
        codec_total_ms += ms_since(t0);
        if (!got_first) {
            got_first = true;
            ttfa_ms = ms_since(gen_start);
        }
        pcm_out.insert(pcm_out.end(), buf.samples.begin(), buf.samples.end());
    }
};

Drama3FrontendAndCodec::Drama3FrontendAndCodec() : impl_(std::make_unique<Impl>()) {}

Drama3FrontendAndCodec::~Drama3FrontendAndCodec() {
    if (impl_ && impl_->worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->done = true;
        }
        impl_->cv.notify_all();
        impl_->worker.join();
    }
}

bool Drama3FrontendAndCodec::init(const EngineOptions& opt, std::string& err) {
    try {
        impl_->assets = engine::models::fish_drama3::load_drama3_assets(opt.model_path);
        impl_->tokenizer = std::make_unique<engine::models::fish_drama3::Drama3TextTokenizer>(impl_->assets->resources);

        engine::core::BackendConfig bcfg;
        impl_->use_gpu = (opt.codec_device == "gpu" || opt.codec_device == "cuda");
        bcfg.type = impl_->use_gpu ? engine::core::BackendType::Cuda : engine::core::BackendType::Cpu;
        // Dedicate threads for CPU codec without starving CPU MoE ExpertPool
        bcfg.threads = impl_->use_gpu ? 2 : std::max(4, opt.cpu_threads);
        impl_->codec_exec = std::make_unique<engine::core::ExecutionContext>(bcfg);

        engine::codecs::FishDacCodecRuntimeOptions copt;
        copt.weight_context_bytes = 16 * 1024 * 1024;
        copt.decoder_prepack_weights = true;
        copt.encoder_bf16_compute = impl_->use_gpu;
        copt.fused_snake = impl_->use_gpu;

        auto comp = engine::codecs::FishDacCodecComponent::load_from_tensor_source(
            impl_->assets->codec_weights, impl_->assets->codec, {},
            impl_->codec_exec->backend(), bcfg.type, copt);

        impl_->codec = std::make_unique<engine::codecs::FishDacCodecRuntime>(
            comp, bcfg, bcfg.threads, copt.graph_arena_bytes, false, 0);

        std::fprintf(stderr, "[strata-tts] Frontend+Codec ready: tokenizer=Drama3-BPE, codec=FishDAC-44.1kHz on %s (%d threads)\n",
                     impl_->use_gpu ? "CUDA" : "CPU (0 MiB VRAM)", bcfg.threads);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

std::vector<Drama3Frame> Drama3FrontendAndCodec::build_prompt(const std::string& text,
                                                              const std::string& ref_wav,
                                                              const std::string& ref_text,
                                                              int max_rows) {
    std::vector<engine::models::fish_drama3::Drama3Take> refs;
    if (!ref_wav.empty()) {
        auto wav = engine::audio::read_wav_f32(std::filesystem::path(ref_wav));
        engine::runtime::AudioBuffer audio;
        audio.sample_rate = wav.sample_rate;
        audio.channels = wav.channels;
        audio.samples = std::move(wav.samples);
        auto codes = impl_->codec->encode_codes(audio);
        impl_->codec->release_encode_graph();
        refs.push_back({ref_text, std::move(codes)});
    }
    auto prompt = engine::models::fish_drama3::build_drama3_prompt(
        *impl_->assets, *impl_->tokenizer, text, refs, {}, {}, (size_t)max_rows, nullptr);
    std::vector<Drama3Frame> out;
    out.reserve(prompt.size());
    for (const auto& f : prompt) out.push_back(f);
    return out;
}

void Drama3FrontendAndCodec::begin_stream(bool async_overlap, int first_chunk_frames, int steady_chunk_frames,
                                          Clock::time_point gen_start_time) {
    impl_->async_mode = async_overlap;
    impl_->first_chunk = std::max(1, first_chunk_frames);
    impl_->steady_chunk = std::max(1, steady_chunk_frames);
    impl_->gen_start = gen_start_time;
    impl_->pcm_out.clear();
    impl_->queue.clear();
    impl_->done = false;
    impl_->worker_err = nullptr;
    impl_->codec_total_ms = 0.0;
    impl_->ttfa_ms = 0.0;
    impl_->got_first = false;
    impl_->codec->reset_decode_stream();

    if (impl_->async_mode) {
        impl_->worker = std::thread([this] {
            try {
                std::vector<Drama3Frame> batch;
                bool first_sent = false;
                for (;;) {
                    const int target = first_sent ? impl_->steady_chunk : impl_->first_chunk;
                    batch.clear();
                    {
                        std::unique_lock<std::mutex> lk(impl_->mu);
                        impl_->cv.wait(lk, [&] {
                            return impl_->done || (int)impl_->queue.size() >= target;
                        });
                        if (impl_->queue.empty() && impl_->done) break;
                        const int take = std::min((int)impl_->queue.size(), target);
                        for (int i = 0; i < take; ++i) {
                            batch.push_back(impl_->queue.front());
                            impl_->queue.pop_front();
                        }
                    }
                    if (!batch.empty()) {
                        impl_->decode_chunk_internal(batch);
                        first_sent = true;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(impl_->mu);
                impl_->worker_err = std::current_exception();
            }
        });
    }
}

void Drama3FrontendAndCodec::push_frame(const Drama3Frame& frame) {
    if (impl_->async_mode) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->queue.push_back(frame);
        }
        impl_->cv.notify_one();
    } else {
        impl_->queue.push_back(frame);
    }
}

std::vector<float> Drama3FrontendAndCodec::finish_stream(double* codec_total_ms,
                                                         double* codec_tail_wait_ms,
                                                         double* ttfa_ms) {
    const auto t_wait0 = Clock::now();
    if (impl_->async_mode) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->done = true;
        }
        impl_->cv.notify_all();
        if (impl_->worker.joinable()) impl_->worker.join();
        if (impl_->worker_err) std::rethrow_exception(impl_->worker_err);
    } else {
        std::vector<Drama3Frame> all(impl_->queue.begin(), impl_->queue.end());
        impl_->queue.clear();
        if (!all.empty()) {
            const auto t0 = Clock::now();
            engine::codecs::FishDacCodes codes;
            codes.codebooks = 10;
            codes.frames = (int64_t)all.size();
            codes.codes.resize(all.size() * 10);
            for (size_t book = 0; book < 10; ++book) {
                for (size_t f = 0; f < all.size(); ++f) {
                    codes.codes[book * all.size() + f] = all[f][1 + book];
                }
            }
            auto buf = impl_->codec->decode_codes(codes);
            impl_->codec_total_ms = ms_since(t0);
            impl_->ttfa_ms = ms_since(impl_->gen_start);
            impl_->pcm_out = std::move(buf.samples);
        }
    }
    const double tail_ms = ms_since(t_wait0);
    if (codec_total_ms) *codec_total_ms = impl_->codec_total_ms;
    if (codec_tail_wait_ms) *codec_tail_wait_ms = tail_ms;
    if (ttfa_ms) *ttfa_ms = impl_->ttfa_ms;
    return std::move(impl_->pcm_out);
}

std::vector<float> Drama3FrontendAndCodec::decode_all_offline(const std::vector<Drama3Frame>& frames, double* codec_ms) {
    const auto t0 = Clock::now();
    engine::codecs::FishDacCodes codes;
    codes.codebooks = 10;
    codes.frames = (int64_t)frames.size();
    codes.codes.resize(frames.size() * 10);
    for (size_t book = 0; book < 10; ++book) {
        for (size_t f = 0; f < frames.size(); ++f) {
            codes.codes[book * frames.size() + f] = frames[f][1 + book];
        }
    }
    auto buf = impl_->codec->decode_codes(codes);
    if (codec_ms) *codec_ms = ms_since(t0);
    return buf.samples;
}

bool Drama3FrontendAndCodec::write_wav(const std::string& path, const std::vector<float>& pcm, int sample_rate) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size = 36 + data_bytes;
    const uint16_t audio_fmt = 1, channels = 1, bits = 16;
    const uint32_t sr = (uint32_t)sample_rate;
    const uint32_t byte_rate = sr * channels * (bits / 8);
    const uint16_t block_align = channels * (bits / 8);
    const uint32_t fmt_size = 16;

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVEfmt ", 8);
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sr), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_bytes), 4);

    std::vector<int16_t> s16(pcm.size());
    for (size_t i = 0; i < pcm.size(); ++i) {
        float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
        s16[i] = (int16_t)std::lrintf(v * 32767.0f);
    }
    out.write(reinterpret_cast<const char*>(s16.data()), (std::streamsize)data_bytes);
    return (bool)out;
}

} // namespace strata_tts
