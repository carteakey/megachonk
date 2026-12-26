if (NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-chonk-seams-2b.cpp LABEL main LINK llama)
    target_include_directories(test-chonk-seams-2b PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
