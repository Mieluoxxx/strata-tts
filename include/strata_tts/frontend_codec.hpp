#pragma once

#include "strata_tts/types.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata_tts {

// Wraps Drama-3 Tokenizer, Reference Prompt Builder, and MiniMax-style Async Chunked Streaming Fish DAC Codec.
// Runs Codec on CPU by default (saving 1.29 GiB VRAM on 6GB GPUs) with asynchronous overlap behind AR decoding.
class Drama3FrontendAndCodec {
public:
    Drama3FrontendAndCodec();
    ~Drama3FrontendAndCodec();

    Drama3FrontendAndCodec(const Drama3FrontendAndCodec&) = delete;
    Drama3FrontendAndCodec& operator=(const Drama3FrontendAndCodec&) = delete;

    bool init(const EngineOptions& opt, std::string& err);

    // Build exact Drama-3 prompt frames (supports optional zero-shot voice cloning via ref_wav + ref_text).
    std::vector<Drama3Frame> build_prompt(const std::string& text, const std::string& ref_wav,
                                          const std::string& ref_text, int max_rows);

    // Start async chunked streaming codec worker (MiniMax-style low-TTFA chunking: first_chunk=4, steady=8).
    void begin_stream(bool async_overlap, int first_chunk_frames, int steady_chunk_frames,
                      std::chrono::steady_clock::time_point gen_start_time);

    // Push one generated 10-codebook frame from AR loop (non-blocking in async mode).
    void push_frame(const Drama3Frame& frame);

    // Flush remaining frames, join worker thread, and return concatenated 44.1 kHz float PCM.
    std::vector<float> finish_stream(double* codec_total_ms, double* codec_tail_wait_ms, double* ttfa_ms);

    // Offline batch decode (for comparison / fallback).
    std::vector<float> decode_all_offline(const std::vector<Drama3Frame>& frames, double* codec_ms);

    // Write 44.1 kHz mono 16-bit PCM WAV file.
    static bool write_wav(const std::string& path, const std::vector<float>& pcm, int sample_rate = 44100);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata_tts
