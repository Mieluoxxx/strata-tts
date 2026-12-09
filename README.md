# Strata-TTS

A high-performance, low-VRAM heterogeneous TTS inference engine for **Fish Audio Drama 3** (35B total / 3B active, 256-choose-8 Hybrid Gated DeltaNet + Full Attention MoE + 13-layer Codebook-MTP Audio Tower + 44.1 kHz Fish DAC), combining **Strata**, **MiniMax**, and **three-tier VRAM/RAM/NVMe SSD** acceleration techniques.

## Key Innovations

### 1. Strata-Inspired Heterogeneous MoE & Extreme VRAM Compression
- **In-Layer Hybrid GPU/CPU Execution (Zero Hot-Path PCIe Expert Transfers)**: L1 VRAM holds per-layer hot expert slots (`16..256` slots/layer). L1-miss experts are **never uploaded over PCIe** on the decode hot path; instead, only the 8 KB activation vector is sent to Strata's AVX2/AVX-512 `ExpertPool` for in-place RAM computation concurrently with GPU L1-hit experts and the Shared Expert.
- **Periodic Exponential-Decay Rebalancing & STRP Prewarm**: Hot experts are promoted every 32 steps; per-speaker/language rankings persist to SSD (`.strp`) so cold starts immediately reach high L1 hit rates.
- **Four-Cut VRAM Slimming**:
  - Host-side zero-VRAM lookup for `embed_tokens` + `codebook_embeddings` (**-709 MiB VRAM**, 8 KB DMA/step)
  - 4,097-row audio-only `lm_head` (`[EOS, semantic 0..4095]`, **8.5 MiB vs 549 MiB**)
  - Online FP16 -> `Q8_0` (W8A16) Audio Tower quantization at load (**2.12 GiB -> 1.13 GiB**, **27% faster** via DP4A MMVQ + CUDA Graph)
  - Chunked 128-frame prefill scratch budgeting (**~700 MiB** saved)

### 2. MiniMax-Inspired Hybrid State Management & Streaming Overlap
- **Hybrid Linear + Sparse Softmax State Checkpointing**: 30 Gated DeltaNet layers (constant-size recurrent state) + 10 Full Attention FP16 KV layers + 13 Audio Tower KV layers serialize to SSD (`.spfx`), cutting reference-audio voice cloning prefill from **2,382 ms -> 28.9 ms (82.4x speedup)**.
- **Async Chunked Streaming Codec Pipeline**: Fish DAC 44.1 kHz decoding runs on an independent worker thread / CUDA stream (`first_chunk=4` frames ~185 ms audio, steady `8` frames), hiding **85.7%–99.9%** of vocoder latency behind autoregressive generation.

### 3. True Three-Tier Storage (L1 VRAM + L2 Pinned RAM + L3 NVMe SSD)
- Configurable `--vram-slots` (L1) and `--ram-slots` (L2). When `--ram-slots < 256`, cold experts remain on NVMe SSD (L3) and are paged into L2 LRU slots via POSIX `pread` on demand.

---

## Measured Benchmarks

All numbers measured on the **same GPU (NVIDIA A800 80GB PCIe, exclusive), 8 CPU threads (Xeon Gold 5220), and identical `drama-3-backbone-8bit-experts-Q2_K.gguf` (15.88 GiB)** generating ~8.2–9.2 s of 44.1 kHz Chinese speech (audio frame rate **21.53 Hz**, real-time threshold **RTF < 1.0**):

| Engine / Profile | Measured VRAM | RAM Expert Pool | Backbone (ms/f) | Tower (ms/f) | Codec Overlap | Throughput | **End-to-End RTF** | L1 / L2 / L3 Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `audio.cpp` Full GPU | ~17+ GiB | 0 GiB | 9.44 ms | 4.04 ms | — | 54.6 fps | 0.351 (2.85x) | 100% GPU |
| `audio.cpp` Static 40L CPU | ~6.0+ GiB | ~10 GiB | 75.54 ms | 4.21 ms | — | 11.8 fps | 1.832 (0.55x) | 0% / 100% |
| `audio.cpp` Staged 16-slot PCIe | ~6.7 GiB | ~10 GiB | 43.51 ms | 4.02 ms | — | 16.7 fps | 1.292 (0.77x) | 41.9% (PCIe 7.36s) |
| `audio.cpp` Staged 32-slot PCIe | ~7.4 GiB | ~10 GiB | 36.09 ms | 4.03 ms | — | 19.2 fps | 1.119 (0.89x) | 55.3% (PCIe 5.88s) |
| `audio.cpp` Staged 16-slot SSD | ~6.7 GiB | ~0.6 GiB | ~230 ms | 4.0 ms | — | 4.19 fps | 5.140 (0.19x) | Sync SSD reads |
| **`strata-tts` T1 (16 slots)** | **4.73 GiB** | 9.84 GiB | **24.77 ms** | **3.71 ms** | **85.7%** | **28.85 fps** | **0.746 (1.34x)** | 32.4% / 67.6% / 0% |
| **`strata-tts` T2 (32 slots, 6GB GPU)** | **5.36 GiB** | 9.84 GiB | **15.19 ms** | **3.72 ms** | **94.3%** | **40.57 fps** | **0.531 (1.88x)** | 50.0% / 50.0% / 0% |
| **`strata-tts` T3 (64 slots, 8GB GPU)** | **6.61 GiB** | 9.84 GiB | **16.42 ms** | **3.85 ms** | **89.5%** | **39.62 fps** | **0.544 (1.84x)** | 69.2% / 30.8% / 0% |
| **`strata-tts` T4 (128 slots, 12GB GPU)** | **9.03 GiB** | 9.84 GiB | **12.62 ms** | **3.73 ms** | **87.1%** | **47.74 fps** | **0.451 (2.22x)** | 88.6% / 11.4% / 0% |
| **`strata-tts` T5 (256 slots, <16GB GPU)** | **13.93 GiB** | **0.00 GiB** | **9.93 ms** | **3.77 ms** | **90.7%** | **60.19 fps** | **0.358 (2.80x)** | 100% / 0% / 0% |
| **`strata-tts` T6 (3-Tier VRAM+RAM+SSD)** | **5.35 GiB** | **4.92 GiB** | 49.74 ms | 3.73 ms | 88.3% | **14.43 fps** | **1.493** | 48.7% / 39.6% / 11.7% |

### Zero-Shot Voice Cloning + SSD Prefix Cache (6.61 GiB VRAM, 8.22 s reference audio)
- **Cold miss**: Prefill `2,382.2 ms`, TTFA `2,803.5 ms`, RTF `0.983` (saves `.spfx` snapshot to SSD)
- **Warm SSD hit**: Prefill **`28.9 ms` (82.4x faster)**, TTFA **`747.6 ms` (3.75x lower)**, RTF **`0.631` (1.59x realtime)**, L1 GPU hit **`70.6%`**

> **Note on hardware scope**: Benchmarks above were measured on A800 + Xeon (8 threads). CUDA kernels compile cleanly for `sm_86` (RTX 3060); physical RTX 3060 6GB measurements are pending hardware testing.

---

## Project Layout

```text
strata-tts/
├── CMakeLists.txt
├── include/strata_tts/
│   ├── types.hpp           # Config, Frame, TierStats, RunMetrics
│   ├── gguf_drama3.hpp     # Zero-copy mmap Drama-3 GGUF parser + online Q8_0 quantizer
│   ├── expert_tier.hpp     # L1 VRAM + L2 Pinned RAM + L3 NVMe SSD manager + STRP
│   ├── backbone.hpp        # 40L Hybrid DeltaNet + FullAttn + MoE + 4097 audio LM head
│   ├── audio_tower.hpp     # 13L Codebook-MTP CUDA engine (W8A16 Q8_0 / FP16 + CUDA Graph)
│   └── frontend_codec.hpp  # Drama-3 BPE tokenizer, voice cloning, async streaming Fish DAC
└── src/
    ├── gguf_drama3.cpp
    ├── expert_tier.cpp
    ├── backbone.cu
    ├── audio_tower.cu
    ├── frontend_codec.cpp
    └── main.cpp
```

## Build

Requires pre-built static libraries from:
1. [Strata](https://github.com/Niko1221/Strata) (`libstrata_kernels.a`, `libstrata_pf_fp4.a`, `libstrata_kernels_cpu.a`, `libstrata_quant.a`, `libstrata_core.a`, built with `STRATA_ENABLE_CUDA=ON STRATA_NATIVE_EXPERTS=ON`)
2. [audio.cpp](https://github.com/0xShug0/audio.cpp) (`libengine_runtime.a` + `ggml`, built with `AUDIOCPP_MODEL_SET=custom AUDIOCPP_MODELS=fish_drama3 ENGINE_ENABLE_CUDA=ON`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86" \
  -DSTRATA_ROOT=/path/to/Strata \
  -DSTRATA_BUILD_DIR=/path/to/Strata/engine/build/sm86 \
  -DAUDIOCPP_ROOT=/path/to/audio.cpp \
  -DAUDIOCPP_BUILD_DIR=/path/to/audio.cpp/build-sm86
cmake --build build -j
```

## Quick Usage

Download a Drama-3 GGUF (e.g. `Jmica/Drama-3-GGUF` `drama-3-backbone-8bit-experts-Q2_K.gguf`), then run:

```bash
# 6 GB VRAM profile (~5.36 GiB VRAM, 32 L1 hot expert slots/layer)
./build/strata-tts \
  --model /path/to/drama-3-backbone-8bit-experts-Q2_K.gguf \
  --text "Hello! Running 35B MoE Drama 3 in under 6 GB of VRAM." \
  --vram-slots 32 --ram-slots 256 --cpu-threads 8 \
  --tower-q8 --codec-device gpu \
  --dump-profile speaker.strp \
  --out output_6gb.wav

# <16 GB full-VRAM profile (~13.93 GiB VRAM, 256 slots/layer)
./build/strata-tts \
  --model /path/to/drama-3-backbone-8bit-experts-Q2_K.gguf \
  --text "Full-VRAM real-time synthesis under 16 GB." \
  --vram-slots 256 --tower-q8 --codec-device gpu \
  --out output_14gb.wav

# Zero-shot voice cloning with SSD prefix snapshot caching
./build/strata-tts \
  --model /path/to/drama-3-backbone-8bit-experts-Q2_K.gguf \
  --ref-wav reference.wav --ref-text "Reference transcript." \
  --text "Cloned speech with 29 ms cached prefill." \
  --vram-slots 64 --cpu-threads 8 --tower-q8 --codec-device gpu \
  --load-profile speaker.strp --prefix-cache ./prefix_cache \
  --out cloned.wav

# Ultra-low RAM 3-tier mode (5.35 GiB VRAM + 4.92 GiB RAM + NVMe SSD paging)
./build/strata-tts \
  --model /path/to/drama-3-backbone-8bit-experts-Q2_K.gguf \
  --text "Three-tier heterogeneous execution across VRAM, RAM, and NVMe SSD." \
  --vram-slots 32 --ram-slots 128 --cpu-threads 8 \
  --tower-q8 --codec-device gpu \
  --out output_3tier.wav
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). Fish Audio Drama 3 weights are subject to the Fish Audio Community License v1.0.
