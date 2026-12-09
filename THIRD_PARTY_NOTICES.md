# Third-Party Notices & License Compliance

**Built with Fish Audio.**

Strata-TTS is an independent open-source inference engine released under the [MIT License](LICENSE). It is not officially affiliated with, sponsored by, or endorsed by Fish Audio (39 AI, INC.), Niko1221 / Strata, ShugoAI LLC / audio.cpp, or MiniMax.

Strata-TTS does **not** vendor third-party source code or redistribute model weights in this repository. When building or distributing compiled binaries, or when running third-party model weights, the following licenses and notices apply:

---

## 1. Strata (Build-Time Static Library Dependency)
- **Project**: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- **License**: MIT License
- **Copyright**: Copyright (c) 2026 Niko1221 and the Strata contributors
- **Usage**: Strata-TTS links against user-built Strata static libraries (`strata_kernels`, `strata_pf_fp4`, `strata_kernels_cpu`, `strata_quant`, `strata_core`) for CUDA/AVX2 quantized kernels and the CPU `ExpertPool`. If you distribute compiled binaries, preserve Strata's MIT copyright and permission notice.

## 2. audio.cpp (Build-Time Static Library Dependency)
- **Project**: [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp)
- **License**: Apache License, Version 2.0 ([https://www.apache.org/licenses/LICENSE-2.0](https://www.apache.org/licenses/LICENSE-2.0))
- **Copyright**: Copyright 2026 ShugoAI LLC
- **Usage**: Strata-TTS links against user-built `audio.cpp` static libraries (`libengine_runtime.a`, `ggml`, `sentencepiece`, `cJSON`, `libyaml`) for Drama-3 tokenization, prompt formatting, WAV I/O, and the Fish DAC 44.1 kHz codec.
- **Binary Distribution Note (Apache-2.0 Section 4)**: While Strata-TTS source code is MIT-licensed, any compiled binary linking `audio.cpp` must be distributed with a copy of the Apache License 2.0 and the attribution notice above (along with applicable notices for `ggml` [MIT], `sentencepiece` [Apache-2.0], `cJSON` [MIT], and `libyaml` [MIT]).

## 3. Fish Audio Drama 3 Model Weights (External User-Downloaded Weights)
- **Upstream Model**: [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3)
- **Community GGUF Conversions**:
  - [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) (256-expert Q2_K / Q3_K_S / Q4_K_S GGUFs)
  - [pentacoxian-dev/drama3-small-GGUF](https://huggingface.co/pentacoxian-dev/drama3-small-GGUF) (pruned 100/101/256-expert `IQ3_XXS` derivative)
- **License**: Fish Audio Community License, Version 1.0
- **Required Attribution Notice**:
  > These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.0. Copyright © 39 AI, INC. All Rights Reserved.
- **Mandatory Display Notice**: Products, services, documentation, or posts using Fish Audio Drama 3 or its derivatives must prominently display **"Built with Fish Audio"** and must not imply official sponsorship or endorsement by Fish Audio.
- **Usage Restrictions**: Commercial usage above the license threshold or offering a competing hosted TTS/API service requires a commercial license from [Fish Audio](https://fish.audio). Voice cloning must only be performed with prior consent of the speaker and must comply with all use restrictions in Section IV(b) of the Fish Audio Community License v1.0.
