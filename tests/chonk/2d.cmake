# Lane 2D: DeepSeek-V4.1-Flash on the seams. It uses internal functions of the llama library, so it needs a static build.
if (NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-chonk-deepseek41-2d.cpp LABEL main LINK llama)
    target_include_directories(test-chonk-deepseek41-2d PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
