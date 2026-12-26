# Lane 2E: GLM-5.4 (glm-loop) with the MoE cache. The test wraps the CPU backend in a device, which needs internal symbols.
if (NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-chonk-glm-loop-2e.cpp LABEL main LINK llama)
    target_include_directories(test-chonk-glm-loop-2e PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
