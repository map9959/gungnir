cmake_minimum_required(VERSION 3.24)
project(gungnir LANGUAGES C CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_ARCHITECTURES gfx1151)

include(FetchContent)
find_package(Threads REQUIRED)

# actual-computer/toks: exact HF-ID C + AVX2/NEON tokenizer (Apache-2.0)
set(TOKS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TOKS_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
set(TOKS_WARNINGS OFF CACHE BOOL "" FORCE)
set(GUNGNIR_TOKS_SOURCE "" CACHE PATH "Optional local checkout of actual-computer/toks")
if(GUNGNIR_TOKS_SOURCE)
    set(toks_SOURCE_DIR "${GUNGNIR_TOKS_SOURCE}")
    add_subdirectory("${GUNGNIR_TOKS_SOURCE}" "${CMAKE_BINARY_DIR}/_deps/toks-build")
else()
    FetchContent_Declare(
        toks
        GIT_REPOSITORY https://github.com/actual-computer/toks.git
        GIT_TAG        v0.4.2
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(toks)
endif()

# Stage the notices from the actual tokenizer checkout for binary distribution.
foreach(notice IN ITEMS LICENSE NOTICE THIRD_PARTY_NOTICES.md)
    configure_file("${toks_SOURCE_DIR}/${notice}"
                   "${CMAKE_BINARY_DIR}/licenses/toks/${notice}" COPYONLY)
endforeach()

set(GUNGNIR_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gguf
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/src/decode
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mtp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill
    ${CMAKE_CURRENT_SOURCE_DIR}/src/quantization
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen4)

set(GUNGNIR_FLAGS -O3 -Wall -Wextra)

# Microbenchmark binary
add_executable(gungnir-m1 bench/m1.hip)
set_source_files_properties(bench/m1.hip PROPERTIES LANGUAGE HIP)
target_compile_options(gungnir-m1 PRIVATE ${GUNGNIR_FLAGS})

# Core M2/M3 single-token decode library & cooperative megakernel
add_library(gungnir_m2 SHARED
    src/decode/ops.hip
    src/decode/mixers.hip
    src/decode/hip_mixers.hip
    src/decode/hip_attention.hip
    src/decode/hip_f32.hip
    src/quantization/expert_q8.hip
    src/quantization/hip_quant.hip
    src/decode/megakernel.hip
    src/runtime/capi.hip)
target_include_directories(gungnir_m2 PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_compile_options(gungnir_m2 PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_m2 PRIVATE "LINKER:-Bsymbolic")

# Multi-row verification, replay, and quantized projection core
add_library(gungnir_m4 SHARED
    src/mtp/m4_verify.hip
    src/mtp/m4_replay.hip
    src/quantization/m4_quant.hip)
target_include_directories(gungnir_m4 PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_compile_options(gungnir_m4 PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_m4 PRIVATE "LINKER:-Bsymbolic")

# Speculative predictors (MTP + DFlash parallel block drafter)
add_library(gungnir_mtp SHARED
    src/mtp/mtp.hip
    src/mtp/dflash.hip)
target_include_directories(gungnir_mtp PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_mtp PRIVATE gungnir_m2 gungnir_m4)
target_compile_options(gungnir_mtp PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_mtp PRIVATE "LINKER:-Bsymbolic")

# Multi-row target trunk
add_library(gungnir_m4_trunk SHARED
    src/decode/m4_trunk.hip
    src/decode/m4_attention.hip)
target_include_directories(gungnir_m4_trunk PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_m4_trunk PRIVATE gungnir_m4 gungnir_m2)
target_compile_options(gungnir_m4_trunk PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_m4_trunk PRIVATE "LINKER:-Bsymbolic")

# Standalone prefill stack
add_library(gungnir_flash_attention SHARED src/prefill/flash_attention.hip)
target_include_directories(gungnir_flash_attention PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_compile_options(gungnir_flash_attention PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_flash_attention PRIVATE "LINKER:-Bsymbolic")

add_library(gungnir_prefill_gdn SHARED src/prefill/prefill_gdn.hip)
target_include_directories(gungnir_prefill_gdn PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_compile_options(gungnir_prefill_gdn PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_prefill_gdn PRIVATE "LINKER:-Bsymbolic")

add_library(gungnir_prefill SHARED src/prefill/prefill.hip)
target_include_directories(gungnir_prefill PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_prefill PRIVATE gungnir_flash_attention gungnir_prefill_gdn gungnir_m4_trunk gungnir_m4 gungnir_m2)
target_compile_options(gungnir_prefill PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_prefill PRIVATE "LINKER:-Bsymbolic")

# Standalone GGUF mmap loader + actual-computer/toks tokenizer
add_library(gungnir_gguf STATIC
    src/gguf/gguf.cpp
    src/qwen4/dflash2_gguf.cpp
    src/gguf/tokenizer.cpp)
target_include_directories(gungnir_gguf PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_gguf PUBLIC toks::toks)
target_compile_options(gungnir_gguf PRIVATE ${GUNGNIR_FLAGS})
set_target_properties(gungnir_gguf PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Qwen 4 (qwen4exp) standalone C++/HIP engine (HC, PLE/Engram, sigmoid GDN, QSA sparse indexer, MTP)
add_library(gungnir_qwen4 SHARED src/qwen4/qwen4_engine.hip)
target_include_directories(gungnir_qwen4 PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_qwen4 PUBLIC gungnir_gguf PRIVATE
    gungnir_flash_attention gungnir_prefill_gdn gungnir_m4_trunk gungnir_m4 gungnir_m2)
target_compile_options(gungnir_qwen4 PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_qwen4 PRIVATE "LINKER:-Bsymbolic")

# Standalone C++/HIP inference engine
add_library(gungnir_engine SHARED src/engine/engine.hip src/engine/batch.cpp)
target_link_libraries(gungnir_engine PRIVATE Threads::Threads)
target_include_directories(gungnir_engine PUBLIC ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir_engine PUBLIC gungnir_gguf PRIVATE
    gungnir_qwen4 gungnir_m2 gungnir_m4 gungnir_mtp gungnir_m4_trunk gungnir_prefill)
target_compile_options(gungnir_engine PRIVATE ${GUNGNIR_FLAGS})
target_link_options(gungnir_engine PRIVATE "LINKER:-Bsymbolic")

# Standalone ABBA benchmark / oracle CLI and OpenAI-compatible HTTP/SSE server
add_executable(gungnir-bench bench/gungnir_bench.cpp)
target_link_libraries(gungnir-bench PRIVATE gungnir_engine)
target_compile_options(gungnir-bench PRIVATE ${GUNGNIR_FLAGS})

# Manual Qwen4 verification sweep; requires the original model and four slots.
add_executable(gungnir-graph-cost EXCLUDE_FROM_ALL bench/graph_cost.hip)
target_compile_options(gungnir-graph-cost PRIVATE ${GUNGNIR_FLAGS})

add_executable(gungnir-verify-width EXCLUDE_FROM_ALL bench/verify_width.cpp)
target_link_libraries(gungnir-verify-width PRIVATE gungnir_engine)
target_compile_options(gungnir-verify-width PRIVATE ${GUNGNIR_FLAGS})

add_executable(gungnir-prefix-cost EXCLUDE_FROM_ALL bench/prefix_cost.cpp)
target_link_libraries(gungnir-prefix-cost PRIVATE gungnir_engine)
target_compile_options(gungnir-prefix-cost PRIVATE ${GUNGNIR_FLAGS})

add_executable(gungnir-quality EXCLUDE_FROM_ALL bench/quality.cpp)
target_compile_features(gungnir-quality PRIVATE cxx_std_20)
add_executable(gungnir-panel41 EXCLUDE_FROM_ALL bench/panel41.cpp)
target_compile_features(gungnir-panel41 PRIVATE cxx_std_17)
add_executable(gungnir-verification-cost EXCLUDE_FROM_ALL bench/verification_cost.cpp)
target_include_directories(gungnir-verification-cost PRIVATE src/qwen4)
target_compile_features(gungnir-verification-cost PRIVATE cxx_std_17)
add_executable(gungnir-prefix-boundaries EXCLUDE_FROM_ALL bench/prefix_boundaries.cpp)
target_link_libraries(gungnir-prefix-boundaries PRIVATE gungnir_engine)

add_executable(gungnir-prefix-check EXCLUDE_FROM_ALL bench/prefix_check.cpp)
target_link_libraries(gungnir-prefix-check PRIVATE gungnir_engine)
target_compile_options(gungnir-prefix-check PRIVATE ${GUNGNIR_FLAGS})

add_executable(gungnir-serve src/engine/server.cpp)
target_link_libraries(gungnir-serve PRIVATE gungnir_engine Threads::Threads)
target_compile_options(gungnir-serve PRIVATE ${GUNGNIR_FLAGS})

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(CB_CURL QUIET IMPORTED_TARGET libcurl)
    if(CB_CURL_FOUND)
        add_executable(gungnir-concurrent bench/gungnir_concurrent.cpp)
        target_compile_features(gungnir-concurrent PRIVATE cxx_std_20)
        target_link_libraries(gungnir-concurrent PRIVATE PkgConfig::CB_CURL Threads::Threads)
    endif()
endif()

# Requires a real GGUF; run explicitly under scripts/run_gpu.sh.
add_executable(gungnir-batch-test tests/batch_integration.cpp)
target_link_libraries(gungnir-batch-test PRIVATE gungnir_engine Threads::Threads)

add_executable(gungnir-forecast-test EXCLUDE_FROM_ALL tests/forecast_integration.cpp)
target_link_libraries(gungnir-forecast-test PRIVATE gungnir_engine)
target_compile_options(gungnir-forecast-test PRIVATE ${GUNGNIR_FLAGS})

enable_testing()

add_executable(gungnir-batch-queue-test tests/cpu/batch_queue_test.cpp src/engine/batch.cpp)
target_include_directories(gungnir-batch-queue-test PRIVATE ${GUNGNIR_INCLUDE_DIRS})
target_link_libraries(gungnir-batch-queue-test PRIVATE toks::toks Threads::Threads)
add_test(NAME batch-queue COMMAND gungnir-batch-queue-test)
set_tests_properties(batch-queue PROPERTIES TIMEOUT 15)

add_executable(gungnir-concurrent-window-test tests/concurrent_window.cpp)
target_compile_features(gungnir-concurrent-window-test PRIVATE cxx_std_20)
add_test(NAME concurrent-window COMMAND gungnir-concurrent-window-test)

add_executable(gungnir-ple-reader-test tests/ple_reader_test.cpp)
target_link_libraries(gungnir-ple-reader-test PRIVATE gungnir_gguf Threads::Threads)
add_test(NAME ple-reader COMMAND gungnir-ple-reader-test)

add_executable(gungnir-ple-metadata-test tests/cpu/ple_metadata_test.cpp)
target_link_libraries(gungnir-ple-metadata-test PRIVATE gungnir_gguf)
add_test(NAME ple-metadata COMMAND gungnir-ple-metadata-test)

if(TARGET gungnir-concurrent)
    add_executable(gungnir-concurrent-http-test tests/concurrent_http.cpp)
    target_compile_features(gungnir-concurrent-http-test PRIVATE cxx_std_20)
    target_link_libraries(gungnir-concurrent-http-test PRIVATE PkgConfig::CB_CURL Threads::Threads)
    add_test(NAME concurrent-http COMMAND gungnir-concurrent-http-test
             "${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/prompts/phase36-prompts.txt")
endif()

add_executable(gungnir-gguf-mapping-test tests/cpu/gguf_mapping_test.cpp)
target_link_libraries(gungnir-gguf-mapping-test PRIVATE gungnir_gguf)
add_test(NAME gguf-mapping COMMAND gungnir-gguf-mapping-test)

add_executable(gungnir-dflash2-gguf-test tests/cpu/dflash2_gguf_test.cpp)
target_link_libraries(gungnir-dflash2-gguf-test PRIVATE gungnir_gguf)
add_test(NAME dflash2-gguf COMMAND gungnir-dflash2-gguf-test
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu/dflash2_q8.header)

add_executable(gungnir-qwen4-reference tests/qwen4_reference.cpp)
target_link_libraries(gungnir-qwen4-reference PRIVATE gungnir_engine)

add_executable(qwen4-reference-test tests/cpu/qwen4_reference_test.cpp)
add_test(NAME qwen4-reference COMMAND qwen4-reference-test)

add_executable(memory-stats-test tests/cpu/memory_stats_test.cpp)
add_test(NAME memory-stats COMMAND memory-stats-test)

# Standalone GPU unit/operator test suite
function(gungnir_add_gpu_test name target source)
    add_executable(${target} ${source} ${ARGN})
    target_include_directories(${target} PRIVATE ${GUNGNIR_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/common)
    target_compile_options(${target} PRIVATE ${GUNGNIR_FLAGS})
    add_test(NAME ${name} COMMAND ${target})
endfunction()

gungnir_add_gpu_test(ops gungnir-ops-test tests/gpu/operators/ops_test.hip)
target_link_libraries(gungnir-ops-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(mixers gungnir-mixers-test tests/gpu/operators/mixers_test.hip)
target_link_libraries(gungnir-mixers-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(expert-q8 gungnir-expert-q8-test tests/gpu/quantization/expert_q8_test.hip)
target_link_libraries(gungnir-expert-q8-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(hip-quant gungnir-hip-quant-test tests/gpu/quantization/hip_quant_test.hip)
target_link_libraries(gungnir-hip-quant-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(hip-mixers gungnir-hip-mixers-test tests/gpu/operators/hip_mixers_test.hip)
target_link_libraries(gungnir-hip-mixers-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(hip-f32 gungnir-hip-f32-test tests/gpu/operators/hip_f32_test.hip)
target_link_libraries(gungnir-hip-f32-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(hip-attention gungnir-hip-attention-test tests/gpu/operators/hip_attention_test.hip)
target_link_libraries(gungnir-hip-attention-test PRIVATE gungnir_m2)

gungnir_add_gpu_test(megakernel gungnir-megakernel-test tests/gpu/decode/megakernel_test.hip
    src/decode/ops.hip src/decode/mixers.hip src/decode/hip_mixers.hip src/decode/hip_attention.hip
    src/decode/hip_f32.hip src/quantization/expert_q8.hip src/quantization/hip_quant.hip)

gungnir_add_gpu_test(cooperative-stream gungnir-cooperative-stream-test tests/gpu/runtime/cooperative_stream_test.hip)

gungnir_add_gpu_test(m4-verify gungnir-m4-verify-test tests/gpu/mtp/m4_verify_test.hip)
target_link_libraries(gungnir-m4-verify-test PRIVATE gungnir_m4)

gungnir_add_gpu_test(m4-replay gungnir-m4-replay-test tests/gpu/mtp/m4_replay_test.hip)
target_link_libraries(gungnir-m4-replay-test PRIVATE gungnir_m4 gungnir_m2)

gungnir_add_gpu_test(m4-quant gungnir-m4-quant-test tests/gpu/quantization/m4_quant_test.hip)
target_link_libraries(gungnir-m4-quant-test PRIVATE gungnir_m4 gungnir_m2)

gungnir_add_gpu_test(repack gungnir-repack-test tests/gpu/quantization/repack_test.hip)
target_link_libraries(gungnir-repack-test PRIVATE gungnir_m4 gungnir_m2)

gungnir_add_gpu_test(mtp gungnir-mtp-test tests/gpu/mtp/mtp_test.hip)
target_link_libraries(gungnir-mtp-test PRIVATE gungnir_m2 gungnir_m4)

gungnir_add_gpu_test(mtp-compiled gungnir-mtp-compiled-test tests/gpu/mtp/mtp_test.hip)
target_compile_definitions(gungnir-mtp-compiled-test PRIVATE
    GUNGNIR_COMPILED_MTP GUNGNIR_TEST_LIBRARY="$<TARGET_FILE:gungnir_mtp>")
target_link_libraries(gungnir-mtp-compiled-test PRIVATE gungnir_mtp gungnir_m4 gungnir_m2 ${CMAKE_DL_LIBS})

gungnir_add_gpu_test(mtp-head gungnir-mtp-head-test tests/gpu/mtp/mtp_head_test.hip)
target_link_libraries(gungnir-mtp-head-test PRIVATE gungnir_m4 gungnir_m2)

gungnir_add_gpu_test(m4-trunk gungnir-m4-trunk-test tests/gpu/decode/m4_trunk_test.hip)
target_link_libraries(gungnir-m4-trunk-test PRIVATE gungnir_m4_trunk gungnir_m4 gungnir_m2)

gungnir_add_gpu_test(m4-trunk-compiled gungnir-m4-trunk-compiled-test tests/gpu/decode/m4_trunk_test.hip)
target_compile_definitions(gungnir-m4-trunk-compiled-test PRIVATE
    GUNGNIR_COMPILED_TRUNK GUNGNIR_TEST_LIBRARY="$<TARGET_FILE:gungnir_m4_trunk>")
target_link_libraries(gungnir-m4-trunk-compiled-test PRIVATE gungnir_m4_trunk gungnir_m4 gungnir_m2 ${CMAKE_DL_LIBS})

foreach(component IN ITEMS attention norm dispatch)
    gungnir_add_gpu_test(m4-${component} gungnir-m4-${component}-test tests/gpu/decode/m4_${component}_test.hip)
    target_link_libraries(gungnir-m4-${component}-test PRIVATE gungnir_m4_trunk gungnir_m4 gungnir_m2)
endforeach()

gungnir_add_gpu_test(m4-attention-compiled gungnir-m4-attention-compiled-test tests/gpu/decode/m4_attention_test.hip)
target_compile_definitions(gungnir-m4-attention-compiled-test PRIVATE
    GUNGNIR_COMPILED_ATTENTION GUNGNIR_TEST_LIBRARY="$<TARGET_FILE:gungnir_m4_trunk>")
target_link_libraries(gungnir-m4-attention-compiled-test PRIVATE gungnir_m4_trunk gungnir_m4 gungnir_m2 ${CMAKE_DL_LIBS})

gungnir_add_gpu_test(prefill gungnir-prefill-test tests/gpu/prefill/prefill_test.hip)
gungnir_add_gpu_test(gdn-boundary gungnir-gdn-boundary-test tests/gpu/prefill/gdn_boundary_test.hip)
target_link_libraries(gungnir-gdn-boundary-test PRIVATE gungnir_prefill_gdn)
gungnir_add_gpu_test(flash-stride gungnir-flash-stride-test tests/gpu/prefill/flash_stride_test.hip)
target_link_libraries(gungnir-flash-stride-test PRIVATE gungnir_flash_attention)
target_compile_definitions(gungnir-prefill-test PRIVATE
    GUNGNIR_TEST_PREFILL_LIBRARY="$<TARGET_FILE:gungnir_prefill>")
target_link_libraries(gungnir-prefill-test PRIVATE gungnir_prefill gungnir_m4_trunk gungnir_m4 gungnir_m2 ${CMAKE_DL_LIBS})
set_target_properties(gungnir-prefill-test PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")

gungnir_add_gpu_test(prefill-wmma gungnir-prefill-wmma-test tests/gpu/prefill/prefill_wmma_test.hip)
target_link_libraries(gungnir-prefill-wmma-test PRIVATE gungnir_m2)

add_library(gungnir_npu STATIC
    src/npu/xdna_npu.cpp
)
target_include_directories(gungnir_npu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/npu
)

add_executable(gungnir-xdna-npu-test tests/cpu/xdna_npu_test.cpp)
target_link_libraries(gungnir-xdna-npu-test PRIVATE gungnir_npu)
add_test(NAME xdna-npu COMMAND gungnir-xdna-npu-test)

gungnir_add_gpu_test(dflash gungnir-dflash-test tests/gpu/mtp/dflash_test.hip)
target_link_libraries(gungnir-dflash-test PRIVATE gungnir_mtp gungnir_m2)

gungnir_add_gpu_test(qwen4-kernels gungnir-qwen4-kernels-test tests/gpu/qwen4/qwen4_kernels_test.hip)
gungnir_add_gpu_test(qwen4-q6k-head gungnir-qwen4-q6k-head-test tests/gpu/qwen4/q6k_head_test.hip)
gungnir_add_gpu_test(ple-cache gungnir-ple-cache-test tests/gpu/qwen4/ple_cache_test.hip)
gungnir_add_gpu_test(dflash2-kernels gungnir-dflash2-kernels-test tests/gpu/qwen4/dflash2_test.hip)
target_link_libraries(gungnir-qwen4-kernels-test PRIVATE gungnir_qwen4 gungnir_m4 gungnir_m2)

add_executable(gungnir-qwen4-depth-test tests/cpu/qwen4_depth_test.cpp)
target_include_directories(gungnir-qwen4-depth-test PRIVATE src/qwen4 src/engine)
add_test(NAME qwen4-depth COMMAND gungnir-qwen4-depth-test)

add_executable(gungnir-gguf-toks-test tests/gpu/e2e/gguf_toks_test.cpp)
target_link_libraries(gungnir-gguf-toks-test PRIVATE gungnir_gguf)
target_compile_options(gungnir-gguf-toks-test PRIVATE ${GUNGNIR_FLAGS})
add_test(NAME gguf-toks COMMAND gungnir-gguf-toks-test)
