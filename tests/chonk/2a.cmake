# Lane 2A: the expert key, store and set, and the MoE cache on top of them. The internals are not exported from a DLL.
if (NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-chonk-seams-2a.cpp LABEL main LINK llama)
    target_include_directories(test-chonk-seams-2a PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
