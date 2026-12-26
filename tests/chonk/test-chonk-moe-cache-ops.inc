// Included by the copy of test-moe-cache-ops.cpp that tests/chonk/CMakeLists.txt makes.

// a lookup in a full cache where no slot can be replaced, on the host reference: it uses the log helpers of the kernels
// the last use of every expert is after the clock, so the age that picks the slot is negative
static bool test_no_victim(std::string & err) {
    const int n_expert = 16;
    const int n_slots  = 4;
    const int n_used   = 4;
    cache_ref c(n_expert, 1, n_slots, 8, 16, n_used);

    c.assign(0, { 0, 1, 2, 3 }, 1);
    c.book(0);
    if (*c.n_filled() != n_slots) {
        err = "the cache is not full";
        return false;
    }
    for (int e = 0; e < n_slots; e++) {
        c.last_use[e] = c.clock[0] + 100;
    }

    // the log still has the slots of the first lookup
    const std::vector<int32_t> map  = c.map;
    const std::vector<int32_t> list(c.lru.data(), c.log());
    const std::vector<int32_t> res  = c.assign(0, { 8, 9, 10, 11 }, 1);
    for (int32_t v : res) {
        if (v != -1) {
            err = "the result has a slot or a copy";
            return false;
        }
    }
    if (c.log()[0] != 0 || c.log()[1] != n_used) {
        err = "wrong number of misses in the log";
        return false;
    }
    for (int k = 0; k < n_used; k++) {
        if (c.log()[3 + 2*k] != 8 + k || c.log()[3 + 2*k + 1] != -1) {
            err = "the log has the slot of an earlier lookup";
            return false;
        }
    }
    c.book(0);
    if (c.map != map || std::vector<int32_t>(c.lru.data(), c.log()) != list) {
        err = "the book op moved a slot";
        return false;
    }
    return true;
}

// the host memory that a copy can read: the rows of all the experts of its lookup, through the chain of the copies
static bool test_fill_range(std::string & err) {
    ggml_context_ptr ctx_ptr = make_context(16);
    ggml_context *   ctx     = ctx_ptr.get();

    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 1);
    ggml_tensor * st   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    ggml_tensor * crf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 300, 2);
    ggml_tensor * bank = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 10, 3, 6);
    ggml_tensor * args[] = { ids, st, st, crf, st, st, st };
    ggml_tensor * slots  = ggml_custom_4d(ctx, GGML_TYPE_I32, 4, 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
    const auto fill = [&](ggml_tensor * src) {
        return ggml_custom_inplace(ctx, src, &bank, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
    };
    ggml_tensor * fill_0 = fill(slots);
    ggml_tensor * fill_1 = fill(fill_0);
    ggml_tensor * alone  = fill(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 4));
    if (ggml_moe_cache_fill_n_expert(fill_0) != 300 || ggml_moe_cache_fill_n_expert(fill_1) != 300 || ggml_moe_cache_fill_n_expert(alone) != 0) {
        err = "wrong number of experts";
        return false;
    }

    const char mem[8] = {};
    const auto first_4 = [&](const char * p) { return p >= mem && p < mem + 4; };
    if (!ggml_moe_cache_host_range_mapped(mem, 4, first_4) || ggml_moe_cache_host_range_mapped(mem, 5, first_4) ||
            !ggml_moe_cache_host_range_mapped(mem, 0, first_4) || ggml_moe_cache_host_range_mapped(mem + 4, 0, first_4)) {
        err = "wrong result for a range that ends early or has no size";
        return false;
    }

    // the counter of the lru tensor is the odd element after the pairs of the log
    if (ggml_moe_cache_no_slot_index(100 + 2*8, 100) != -1 || ggml_moe_cache_no_slot_index(100 + 2*8 + 1, 100) != 116 ||
            ggml_moe_cache_no_slot_index(100, 100) != -1) {
        err = "wrong index of the counter";
        return false;
    }
    return true;
}
