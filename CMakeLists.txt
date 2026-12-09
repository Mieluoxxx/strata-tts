cmake_minimum_required(VERSION 3.24)
project(strata_tts LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

set(STRATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../Strata" CACHE PATH "Strata repo root")
set(STRATA_BUILD_DIR "${STRATA_ROOT}/engine/build/a800-q36" CACHE PATH "Compiled Strata engine build dir")
set(AUDIOCPP_ROOT "${STRATA_ROOT}/.exp/audio.cpp" CACHE PATH "audio.cpp source root")
set(AUDIOCPP_BUILD_DIR "${AUDIOCPP_ROOT}/build-a800" CACHE PATH "Compiled audio.cpp build dir")

add_executable(strata-tts
    src/gguf_drama3.cpp
    src/expert_tier.cpp
    src/backbone.cu
    src/audio_tower.cu
    src/frontend_codec.cpp
    src/main.cpp
)

target_include_directories(strata-tts PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${STRATA_ROOT}/engine/include"
    "${STRATA_ROOT}/engine/src"
    "${AUDIOCPP_ROOT}/include"
    "${AUDIOCPP_BUILD_DIR}/generated"
    "${AUDIOCPP_ROOT}/external/ggml/include"
)

target_compile_definitions(strata-tts PRIVATE
    STRATA_ENABLE_CUDA=1
    STRATA_OWN_CPU_QUANT=1
    STRATA_NATIVE_EXPERTS=1
    ENGINE_HAS_CUDA_ISTFT=1
    ENGINE_HAS_CUDA_RMVPE=1
    ENGINE_HAS_CUDA_TORCH_RANDOM=1
    GGML_USE_CPU=1
    GGML_USE_CUDA=1
)

target_compile_options(strata-tts PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
)

target_link_libraries(strata-tts PRIVATE
    # Strata CUDA & AVX2/AVX-512 native quantized kernels + CPU ExpertPool
    -Wl,--start-group
    "${STRATA_BUILD_DIR}/libstrata_kernels.a"
    "${STRATA_BUILD_DIR}/libstrata_pf_fp4.a"
    "${STRATA_BUILD_DIR}/libstrata_kernels_cpu.a"
    "${STRATA_BUILD_DIR}/libstrata_quant.a"
    "${STRATA_BUILD_DIR}/libstrata_core.a"
    -Wl,--end-group
    # audio.cpp Drama-3 Tokenizer, Prompt Builder & Fish DAC Codec (CPU & GPU backends)
    "${AUDIOCPP_BUILD_DIR}/libengine_runtime.a"
    "${AUDIOCPP_BUILD_DIR}/ggml/src/libggml.a"
    "${AUDIOCPP_BUILD_DIR}/ggml/src/libggml-cpu.a"
    "${AUDIOCPP_BUILD_DIR}/ggml/src/ggml-cuda/libggml-cuda.a"
    "${AUDIOCPP_BUILD_DIR}/ggml/src/libggml-base.a"
    "${AUDIOCPP_BUILD_DIR}/external/sentencepiece/src/libsentencepiece.a"
    "${AUDIOCPP_BUILD_DIR}/libcjson_vendor.a"
    "${AUDIOCPP_BUILD_DIR}/libyaml_vendor.a"
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    CUDA::cufft
    OpenMP::OpenMP_CXX
    Threads::Threads
    dl
    rt
    m
)
