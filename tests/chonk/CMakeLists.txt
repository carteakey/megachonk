# All chonk tests. tests/CMakeLists.txt only has the add_subdirectory line, so a lane of v3.0 adds its tests in a new
# file here, 2a.cmake to 2e.cmake and 3a.cmake, and changes nothing else.
# The functions llama_build, llama_test and llama_build_and_test come from ../CMakeLists.txt.

file(GLOB CHONK_LANES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/[0-9]*.cmake")
foreach(lane IN LISTS CHONK_LANES)
    include("${lane}")
endforeach()

# ---- Copies of upstream tests with chonk cases ----

# Replaces the only occurrence of find in the variable var. An upstream change of that line stops the configure step.
function(chonk_replace var find replace)
    string(FIND "${${var}}" "${find}" first)
    string(FIND "${${var}}" "${find}" last REVERSE)
    if (first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "tests/chonk: expected exactly one \"${find}\" in the upstream test")
    endif()
    string(REPLACE "${find}" "${replace}" text "${${var}}")
    set(${var} "${text}" PARENT_SCOPE)
endfunction()

function(chonk_read_test var source)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tests/${source}")
    file(READ "${PROJECT_SOURCE_DIR}/tests/${source}" text)
    set(${var} "${text}" PARENT_SCOPE)
endfunction()

function(chonk_write_test var name)
    set(path "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp")
    set(old "")
    if (EXISTS "${path}")
        file(READ "${path}" old)
    endif()
    if (NOT old STREQUAL "${${var}}")
        file(WRITE "${path}" "${${var}}")
    endif()
endfunction()

# ggml_gated_delta_product cases. Built only, like test-backend-ops.
chonk_read_test(src test-backend-ops.cpp)
chonk_replace(src "// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)"
    "#include \"chonk/test-chonk-backend-ops.inc\"\n\n// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)")
chonk_replace(src "            test_cases = make_test_cases_eval();" "            test_cases = chonk_test_cases_eval();")
chonk_replace(src "            test_cases = make_test_cases_perf();" "            test_cases = chonk_test_cases_perf();")
chonk_replace(src "static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {"
    "[[maybe_unused]] static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {")
chonk_write_test(src test-chonk-backend-ops)
llama_build("${CMAKE_CURRENT_BINARY_DIR}/test-chonk-backend-ops.cpp" LINK ggml Threads::Threads)
target_include_directories(test-chonk-backend-ops PRIVATE ${PROJECT_SOURCE_DIR}/tests)

# Lookups that find no slot to replace, and the host range of a copy
chonk_read_test(src test-moe-cache-ops.cpp)
chonk_replace(src "#include \"../src/llama-ext.h\""
    "#include \"../src/llama-ext.h\"\n#include \"../ggml/src/ggml-impl.h\"\n#include \"../ggml/src/ggml-cuda/chonk/moe-cache-validate.h\"")
chonk_replace(src "            GGML_ASSERT(v >= 0);" [=[
            if (v < 0) {
                // no slot to replace: the expert is not copied, its result is -1
                ggml_moe_cache_log_set(log(), n_hit + n_miss, e, -1);
                n_miss++;
                continue;
            }]=])
chonk_replace(src "            log()[3 + 2*(n_hit + n_miss) + 0] = e;\n" "")
chonk_replace(src "            log()[3 + 2*(n_hit + n_miss) + 1] = v;" "            ggml_moe_cache_log_set(log(), n_hit + n_miss, e, v);")
chonk_replace(src "            move(log()[3 + 2*k + 1], class_of(key));" [=[
            const int32_t s = ggml_moe_cache_log_slot(log(), k);
            if (s < 0) {
                continue;
            }
            move(s, class_of(key));]=])
chonk_replace(src "struct test_case {" "#include \"chonk/test-chonk-moe-cache-ops.inc\"\n\nstruct test_case {")
chonk_replace(src "    int n_fail = 0;" [=[
    int n_fail = 0;

    // without a device
    const std::vector<std::pair<const char *, bool (*)(std::string &)>> host_tests = {
        { "no_victim",  test_no_victim  },
        { "fill_range", test_fill_range },
    };
    for (const auto & [name, run] : host_tests) {
        std::string err;
        const bool ok = run(err);
        printf("%s: %s\n", name, ok ? "OK" : ("FAIL\n    " + err).c_str());
        (ok ? n_ok : n_fail)++;
    }]=])
chonk_write_test(src test-chonk-moe-cache-ops)
llama_build_and_test("${CMAKE_CURRENT_BINARY_DIR}/test-chonk-moe-cache-ops.cpp")
target_include_directories(test-chonk-moe-cache-ops PRIVATE ${PROJECT_SOURCE_DIR}/tests)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests use internal functions that a Windows llama.dll does not export
    llama_build_and_test(test-tekken-num3.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-chat-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat-parser PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat-parser PRIVATE server-context)

    # Every output of test-chat is also streamed with and without incremental parsing
    chonk_read_test(src test-chat.cpp)
    chonk_replace(src "#include \"chat.h\"" "#include \"chonk/chat-parity.h\"\n#include \"chat.h\"")
    chonk_replace(src "static std::string g_template_filter;"
        "static std::string g_template_filter;\n\nstatic chat_parity g_chat_parity;")
    chonk_replace(src "    // A response format must be enforced by an eager grammar" [=[
    if (!detailed_debug) {
        session_params.incremental = false;
        const common_chat_session full(tmpls, nullptr, tc.params, session_params);
        session_params.incremental = true;
        const common_chat_session incremental(tmpls, nullptr, tc.params, session_params);
        g_chat_parity.check(incremental, full, tokenized ? fake_input(input_tokens) : common_chat_input(tc.input));
    }

    // A response format must be enforced by an eager grammar]=])
    chonk_replace(src [=[        std::cout << "\n[chat] All tests passed!" << '\n';]=]
        [=[        std::cout << "\n[chat] Incremental parsing: " << g_chat_parity.summary() << '\n';
        std::cout << "\n[chat] All tests passed!" << '\n';]=])
    chonk_write_test(src test-chonk-chat-parity)
    llama_build_and_test("${CMAKE_CURRENT_BINARY_DIR}/test-chonk-chat-parity.cpp"  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chonk-chat-parity PRIVATE ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chonk-chat-parity PRIVATE server-context)
endif()

# ---- Tests of chonk code ----

# The seam headers of v3.0 (src/chonk/, common/chonk-draft-policy.h)
llama_build_and_test(test-chonk-seams.cpp LABEL main)
target_include_directories(test-chonk-seams PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Wave 0.2: PR #15 bounded whole-layer CUDA_Host copy planner and mixed-group helpers (CPU only)
llama_build_and_test(test-chonk-partial-pin.cpp LABEL main)
target_include_directories(test-chonk-partial-pin PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Wave A4 PSR: tail-only cache-steered routing policy (CPU only)
llama_build_and_test(test-chonk-psr.cpp LABEL main)
target_include_directories(test-chonk-psr PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Wave A1 Ostinato: skew-aware knapsack, SLOT_PINNED immunity across policies, online rebalance (CPU only)
set(OSTINATO_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(OSTINATO_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/expert-set.cpp)
endif()
llama_build_and_test(test-chonk-ostinato.cpp ${OSTINATO_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-ostinato PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
if (WIN32 AND BUILD_SHARED_LIBS)
    target_compile_definitions(test-chonk-ostinato PRIVATE CHONK_TEST_STANDALONE)
endif()

# Wave A2: footprint-aware DraftPolicy unit tests (CPU only, clock-free)
llama_build_and_test(test-chonk-aeons-budget.cpp LABEL main LINK ggml)
target_include_directories(test-chonk-aeons-budget PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/common)

llama_build_and_test(test-chonk-draft-policy-fp.cpp LABEL main)
target_include_directories(test-chonk-draft-policy-fp PRIVATE ${PROJECT_SOURCE_DIR}/common)

# Wave B1: Cycle-1 -> Cycle-2 LoopCarry unit tests (CPU only)
set(LOOP_CARRY_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(LOOP_CARRY_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/loop-carry.cpp)
endif()
llama_build_and_test(test-chonk-loop-carry.cpp ${LOOP_CARRY_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-loop-carry PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

# Wave C1: Unified dynamic per-expert HostTier unit tests (CPU only)
set(HOST_TIER_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(HOST_TIER_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/host-tier.cpp)
endif()
llama_build_and_test(test-chonk-host-tier.cpp ${HOST_TIER_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-host-tier PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

# v30-aeons Lane 2: Hybrid mult split, looped-layer slot weighting, MoE-CORE warm-seed, REAP+RTAQ trace (CPU only)
set(LANE2_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(LANE2_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/host-tier.cpp ${PROJECT_SOURCE_DIR}/src/chonk/expert-set.cpp)
endif()
llama_build_and_test(test-chonk-lane2.cpp ${LANE2_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-lane2 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
if (WIN32 AND BUILD_SHARED_LIBS)
    target_compile_definitions(test-chonk-lane2 PRIVATE CHONK_TEST_STANDALONE)
endif()

# Wave C2: Win11 IoRing v3 capability probe + direct-I/O read parity + Scan-Batch LRU tests (CPU only)
set(WAVE_C2_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(WAVE_C2_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/nvme-direct.cpp)
endif()
llama_build_and_test(test-chonk-wave-c2.cpp ${WAVE_C2_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-wave-c2 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
if (WIN32 AND BUILD_SHARED_LIBS)
    target_compile_definitions(test-chonk-wave-c2 PRIVATE CHONK_TEST_STANDALONE)
endif()

# Wave D2: LuckySpec CoPrune-Cost + H-OPT Belady eviction unit tests (CPU only)
set(COPRUNE_EXTRA_SOURCES)
if (WIN32 AND BUILD_SHARED_LIBS)
    set(COPRUNE_EXTRA_SOURCES ${PROJECT_SOURCE_DIR}/src/chonk/host-tier.cpp)
endif()
llama_build_and_test(test-chonk-coprune.cpp ${COPRUNE_EXTRA_SOURCES} LABEL main LINK llama ggml)
target_include_directories(test-chonk-coprune PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

# Lane 4: MXCode_2B (d=4, K=256, 2.0625 BPE) QBlock layout, pack/unpack, dequant, and GEMV tests (CPU only)
llama_build_and_test(test-chonk-mxcode2b.cpp LABEL main)
target_include_directories(test-chonk-mxcode2b PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Hy4.1-flash (hy_v4_flash): AEON stack, strict Engram exclusion, and DFlash target taps (CPU only)
llama_build_and_test(test-chonk-hy41.cpp LABEL main LINK llama ggml)
target_include_directories(test-chonk-hy41 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)

# v2.4 Lane C: ESE zero-atomic smem expert-grouped MMVQ compaction tests (CPU only)
llama_build_and_test(test-chonk-ese-compact.cpp LABEL main LINK ggml)
target_include_directories(test-chonk-ese-compact PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)

llama_build_and_test(test-chonk-args.cpp LABEL main)

# v2_c3: the target greedy argmax gate, CPU only (runs on Windows shared builds too)
llama_build_and_test(test-target-greedy-argmax.cpp LABEL behavior ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)

if (NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-cuda-graph-cache.cpp LABEL main LINK ggml)
endif()

# chonk: three grouped suites, see the usage comment in each file. The extra tests run one suite in its own process
# because the code under test caches its environment.
llama_build_and_test(test-chonk-core.cpp LABEL main) # llama-common for the argument parser
llama_build_and_test(test-chonk-prefill.cpp LABEL main LINK ggml)
llama_build_and_test(test-chonk-lmhead.cpp LABEL main LINK ggml)
llama_build_and_test(test-chonk-moespresso.cpp LABEL main)
set_tests_properties(test-chonk-moespresso PROPERTIES ENVIRONMENT "LLAMA_CHONK_ROUTE_BIAS=;LLAMA_MOE_CACHE_BIAS_LAYERS=")
if (NOT LLAMA_USE_SYSTEM_GGML)
    foreach(name IN ITEMS core prefill)
        target_compile_definitions(test-chonk-${name} PRIVATE CHONK_TEST_INTERNALS)
        target_include_directories(test-chonk-${name} PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
    endforeach()
    if (NOT BUILD_SHARED_LIBS)
        target_compile_definitions(test-chonk-core PRIVATE LLAMA_TEST_MOE_INPUTS)
    endif()
endif()
if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    target_compile_definitions(test-chonk-prefill PRIVATE CHONK_TEST_CPU)
endif()

# qwen4exp QSA index. A Windows llama.dll does not export the internal class, so its source is compiled in there.
if (GGML_CPU AND NOT GGML_BACKEND_DL AND NOT LLAMA_USE_SYSTEM_GGML)
    set(KPOOL_BANK_SOURCE)
    if (WIN32 AND BUILD_SHARED_LIBS)
        set(KPOOL_BANK_SOURCE ${PROJECT_SOURCE_DIR}/src/chonk/llama-kpool-bank.cpp)
    endif()
    llama_build_and_test(test-kpool-bank.cpp ${KPOOL_BANK_SOURCE} LABEL main LINK llama)
    target_include_directories(test-kpool-bank PRIVATE ${PROJECT_SOURCE_DIR}/src)

    set(KPOOL_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-kpool")
    file(MAKE_DIRECTORY "${KPOOL_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-kpool-model LABEL main
        ARGS -a "^qwen4exp$" -s 1 -o "${KPOOL_MODEL_DIR}")
    set_tests_properties(test-generate-kpool-model PROPERTIES FIXTURES_SETUP kpool-model)
    llama_test(test-kpool-bank NAME test-kpool-bank-model LABEL main
        ARGS --model "${KPOOL_MODEL_DIR}/qwen4exp-moe.gguf")
    set_tests_properties(test-kpool-bank-model PROPERTIES FIXTURES_REQUIRED kpool-model)
endif()

# Exact-zero ReLU^2 ffn_down: the kernel as src builds it, then its AVX-512 path, which skips itself on other CPUs.
if (NOT LLAMA_USE_SYSTEM_GGML AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    foreach(isa IN ITEMS avx2 avx512)
        if (MSVC)
            string(TOUPPER ${isa} arch)
            set(flags /arch:${arch} /fp:precise)
        elseif (isa STREQUAL avx512)
            set(flags -mavx512f -mavx512bw -mfma -mf16c -fno-fast-math)
        else()
            set(flags -mavx2 -mfma -mf16c -mno-avx512f -fno-fast-math)
        endif()
        add_library(chonk-a03-${isa} OBJECT ${PROJECT_SOURCE_DIR}/src/chonk/chonk-a03-avx512.cpp)
        target_compile_features(chonk-a03-${isa} PRIVATE cxx_std_17)
        target_compile_options(chonk-a03-${isa} PRIVATE ${flags})
        target_link_libraries(chonk-a03-${isa} PRIVATE ggml)
    endforeach()
    llama_build_and_test(test-chonk-relu2-fiddler.cpp $<TARGET_OBJECTS:chonk-a03-avx2> LABEL main LINK ggml)
    llama_build_and_test(test-chonk-relu2-fiddler.cpp $<TARGET_OBJECTS:chonk-a03-avx512>
        NAME test-chonk-relu2-fiddler-avx512 LABEL main LINK ggml)
endif()

llama_build_and_test(test-chonk-decode-turbo.cpp LABEL main)
target_include_directories(test-chonk-decode-turbo PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-chonk-decode-turbo PROPERTIES ENVIRONMENT
    "CHONK_SWEEP_64K=;CHONK_SUFFIX_PATTERNS=;CHONK_ADAPTIVE_MTP_DP=;CHONK_ADAPTIVE_MTP_DP_MIN=")

set(CHONK_PREFILL_ENV
    "CHONK_PP_SUPERBATCH_MAX=" "CHONK_SM120_MXFP4_W4A4=" "CHONK_SM120_MXFP4_W4A4_PREFILL_MIN="
    "CHONK_PREFILL_Q8_INT8_TC=0" "CHONK_PREFILL_Q8_MXFP8_TC=0")
set_tests_properties(test-chonk-prefill PROPERTIES ENVIRONMENT "${CHONK_PREFILL_ENV}")
function(chonk_prefill_mode name env)
    llama_test(test-chonk-prefill NAME test-chonk-prefill-${name} ARGS --only ${ARGN})
    # the last value of a variable wins
    set_tests_properties(test-chonk-prefill-${name} PROPERTIES ENVIRONMENT "${CHONK_PREFILL_ENV};${env}")
endfunction()
chonk_prefill_mode(q8-int8 "CHONK_PREFILL_Q8_INT8_TC=1" q8-prefill int8)
chonk_prefill_mode(q8-mx   "CHONK_PREFILL_Q8_MXFP8_TC=1" q8-prefill mx)
if (NOT LLAMA_USE_SYSTEM_GGML)
    chonk_prefill_mode(pp32k-threshold "CHONK_SM120_MXFP4_W4A4_PREFILL_MIN=64" pp32k-parity --prefill)
    chonk_prefill_mode(pp32k-global    "CHONK_SM120_MXFP4_W4A4=1" pp32k-parity --w4a4)
endif()

# The target lives in ggml/src/ggml-cuda, where the CUDA language is enabled.
if (TARGET test-chonk-gpu-sparse-down)
    llama_test(test-chonk-gpu-sparse-down NAME test-chonk-gpu-sparse-down)
    set_tests_properties(test-chonk-gpu-sparse-down PROPERTIES SKIP_RETURN_CODE 77)
endif()
if (TARGET test-chonk-cuda)
    llama_test(test-chonk-cuda NAME test-chonk-cuda-indexer ARGS --only indexer)
    llama_test(test-chonk-cuda NAME test-chonk-cuda-mxfp8 ARGS --only mxfp8)
    foreach(mode exact tf32 bf16)
        llama_test(test-chonk-cuda NAME test-chonk-cuda-gdp3-${mode} ARGS --only gdp3 ${mode})
    endforeach()
    set_tests_properties(test-chonk-cuda-indexer test-chonk-cuda-mxfp8
        test-chonk-cuda-gdp3-exact test-chonk-cuda-gdp3-tf32 test-chonk-cuda-gdp3-bf16 PROPERTIES SKIP_RETURN_CODE 77)
endif()

llama_build_and_test(test-draft-fit.cpp LABEL main) # llama-common for the fit

llama_build_and_test(test-chonk-dfly21.cpp LABEL main)
target_include_directories(test-chonk-dfly21 PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
set_tests_properties(test-chonk-dfly21 PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

# v2.4.0 Lane A: EOT-safe Suffix/PLD+ matcher + Self-Verifying Copy-Lock draft-skip (CPU only)
llama_build_and_test(test-chonk-suffix-anchor.cpp LABEL main)
target_include_directories(test-chonk-suffix-anchor PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
set_tests_properties(test-chonk-suffix-anchor PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

# v2.4.0 Hy4.1-flash fused CUDA ops CPU reference parity + short-context indexer bypass A/B test
llama_build_and_test(test-chonk-hy4-ops.cpp LABEL main)
target_include_directories(test-chonk-hy4-ops PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-chonk-hy4-ops PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

# v2.4.1 Lane 1: Lossless Startup Expert-Pool Seeding (CPU only)
llama_build_and_test(test-chonk-startup-seed.cpp LABEL main LINK ggml)
target_include_directories(test-chonk-startup-seed PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-chonk-startup-seed PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

# v2.4.1 Lane 3: NemoChonk-95B DFlash-2 (W=8 / full-block) contract, BF16 conv_base parity, selector prefix lattice
llama_build_and_test(test-chonk-dflash2-nemo.cpp LABEL main)
target_include_directories(test-chonk-dflash2-nemo PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/common)
set_tests_properties(test-chonk-dflash2-nemo PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

llama_build_and_test(test-chonk-issue7-fixes.cpp LABEL main)
target_include_directories(test-chonk-issue7-fixes PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-chonk-issue7-fixes PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;CHONK_HY4_SHORT_INDEXER_SKIP=1")
