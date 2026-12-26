llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

# the seams of chonk v3.0, see src/chonk/
file(GLOB LLAMA_CHONK_SOURCES CONFIGURE_DEPENDS "chonk/*.cpp")
list(APPEND LLAMA_CORE_SOURCES ${LLAMA_CHONK_SOURCES})
# next to the ones of licenses/, for llama licenses
license_add_file("strata" "${PROJECT_SOURCE_DIR}/docs/chonk/LICENSE-strata")

if (GGML_CUDA AND NOT GGML_BACKEND_DL)
    set_property(SOURCE llama-moe-cache.cpp APPEND PROPERTY COMPILE_DEFINITIONS CHONK_CUDA_SPARSE_DOWN)
endif()

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

if (LLAMA_BUILD_TESTS AND NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    set_property(SOURCE llama-moe-cache.cpp APPEND PROPERTY COMPILE_DEFINITIONS LLAMA_TEST_MOE_INPUTS)
endif()

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# Compile A03 multi-token FP32 MXFP4 cold-miss kernel with strict IEEE rounding (respecting GGML_AVX512 for portable AVX2 builds).
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i686|x86")
    if (GGML_AVX512)
        if (MSVC)
            set_source_files_properties(chonk/chonk-a03-avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:precise")
        else()
            set_source_files_properties(chonk/chonk-a03-avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma;-mf16c;-fno-fast-math")
        endif()
    else()
        if (MSVC)
            set_source_files_properties(chonk/chonk-a03-avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
        else()
            set_source_files_properties(chonk/chonk-a03-avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mno-avx512f;-mno-gfni;-fno-fast-math")
        endif()
    endif()
endif()

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
