# Wave 3A: the route trace with its analyzer, direct I/O reads and GLM-5.4 (glm-loop) with an MTP layer. The test wraps the
# CPU backend in a device, which needs internal symbols.
if (NOT BUILD_SHARED_LIBS AND NOT LLAMA_USE_SYSTEM_GGML)
    llama_build_and_test(test-chonk-glm54-3a.cpp LABEL main LINK llama)
    target_include_directories(test-chonk-glm54-3a PRIVATE ${PROJECT_SOURCE_DIR}/src)
    find_package(Python3 COMPONENTS Interpreter)
    target_compile_definitions(test-chonk-glm54-3a PRIVATE
        CHONK_PYTHON="$<IF:$<BOOL:${Python3_Interpreter_FOUND}>,${Python3_EXECUTABLE},>"
        CHONK_ANALYZER="${PROJECT_SOURCE_DIR}/scripts/analyze_glm54_trace.py")
endif()
