# Lane 2C: chonk::DraftPolicy, the draft source and the verify width of a round
llama_build_and_test(test-chonk-seams-2c.cpp LABEL main)
target_include_directories(test-chonk-seams-2c PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(test-chonk-seams-2c PROPERTIES ENVIRONMENT
    "CHONK_SUFFIX_PATTERNS=;CHONK_ADAPTIVE_MTP_DP=;CHONK_ADAPTIVE_MTP_DP_MIN=;CHONK_DRAFT_COST_ROW=;CHONK_DRAFT_COST_STEP=")
