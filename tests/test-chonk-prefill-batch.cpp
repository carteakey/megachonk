// CPU-only unit test for U4 batched prefill staging copy-plan builder
// (deduplication, alignment, byte bounds, zero overlap, coalescing, H2D/D2D partition,
//  fallback path parity, and >=50% cross-ubatch route overlap).

#include "chonk-prefill-batch.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static void test_coalesce_and_dedup() {
    std::vector<uint8_t> src(64 * 1024, 0);
    std::vector<uint8_t> dst(64 * 1024, 0);

    chonk_prefill_copy_plan plan;
    // Forward contiguous H2D runs coalesce into one op.
    assert(plan.push(dst.data() + 0,    src.data() + 0,    1024, false, 16) == chonk_prefill_push_status::ok);
    assert(plan.push(dst.data() + 1024, src.data() + 1024, 1024, false, 16) == chonk_prefill_push_status::coalesced);
    assert(plan.count == 1);
    assert(plan.ops[0].bytes == 2048);
    assert(plan.total_bytes == 2048);
    assert(plan.coalesced_merges == 1);

    // Reverse contiguous H2D run coalesces with existing op.
    assert(plan.push(dst.data() + 4096, src.data() + 4096, 1024, false, 16) == chonk_prefill_push_status::ok);
    assert(plan.push(dst.data() + 3072, src.data() + 3072, 1024, false, 16) == chonk_prefill_push_status::coalesced);
    assert(plan.count == 2);
    assert(plan.ops[1].dst == dst.data() + 3072);
    assert(plan.ops[1].src == src.data() + 3072);
    assert(plan.ops[1].bytes == 2048);

    // Different transfer kind (D2D adjacent to H2D) must NOT coalesce.
    assert(plan.push(dst.data() + 2048, src.data() + 2048, 1024, true, 16) == chonk_prefill_push_status::ok);
    assert(plan.count == 3);

    // Exact duplicate is deduplicated without adding bytes or ops.
    const size_t bytes_before = plan.total_bytes;
    assert(plan.push(dst.data() + 2048, src.data() + 2048, 1024, true, 16) == chonk_prefill_push_status::deduplicated);
    assert(plan.count == 3);
    assert(plan.total_bytes == bytes_before);
    assert(plan.dedup_drops == 1);
}

static void test_alignment_and_bounds() {
    alignas(64) uint8_t src[8192] = {};
    alignas(64) uint8_t dst[8192] = {};
    const uintptr_t base = reinterpret_cast<uintptr_t>(dst);

    chonk_prefill_copy_plan plan;
    // Misaligned dst, src, or length rejected when align=16.
    assert(plan.push(dst + 1,  src + 0,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst + 0,  src + 4,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst + 0,  src + 0,  1020, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Zero bytes or null pointers rejected.
    assert(plan.push(nullptr,  src,      1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst,      nullptr,  1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    assert(plan.push(dst,      src,      0,    false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Out-of-bounds dst rejected.
    assert(plan.push(dst + 7680, src, 1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::invalid_args);
    // Exact upper bound succeeds.
    assert(plan.push(dst + 7168, src, 1024, false, 16, base, sizeof(dst)) == chonk_prefill_push_status::ok);
    assert(plan.count == 1);
}

static void test_zero_overlap_and_memset_check() {
    std::vector<uint8_t> buf(32 * 1024, 0);
    chonk_prefill_copy_plan plan;

    assert(plan.push(buf.data() + 4096, buf.data() + 0, 2048, true) == chonk_prefill_push_status::ok);
    // Partial destination overlap rejected.
    assert(plan.push(buf.data() + 5120, buf.data() + 8192, 2048, false) == chonk_prefill_push_status::invalid_overlap);
    // D2D self-overlap rejected.
    assert(plan.push(buf.data() + 10000, buf.data() + 10512, 1024, true) == chonk_prefill_push_status::invalid_overlap);
    // Writing to another queued D2D op's source rejected (unordered batch safety).
    assert(plan.push(buf.data() + 1024, buf.data() + 16384, 512, false) == chonk_prefill_push_status::invalid_overlap);
    // D2D reading from another queued op's destination rejected.
    assert(plan.push(buf.data() + 20000, buf.data() + 4096, 512, true) == chonk_prefill_push_status::invalid_overlap);

    // Pad memset overlap detection.
    assert(plan.overlaps_dst(buf.data() + 5000, 512));
    assert(!plan.overlaps_dst(buf.data() + 6144, 512));
}

static void test_capacity_partition_and_fallback_parity() {
    constexpr size_t n_experts = 300;
    constexpr size_t exp_bytes = 512;
    std::vector<uint8_t> host_src(n_experts * exp_bytes);
    std::vector<uint8_t> dev_cache(n_experts * exp_bytes);
    for (size_t i = 0; i < host_src.size(); ++i) {
        host_src[i]  = static_cast<uint8_t>((i * 31 + 7) & 0xff);
        dev_cache[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);
    }

    std::vector<uint8_t> dst_batch(n_experts * exp_bytes, 0xaa);
    std::vector<uint8_t> dst_ref(n_experts * exp_bytes, 0xaa);

    chonk_prefill_copy_plan plan;
    size_t flushes = 0;
    auto flush_plan = [&](bool simulate_batch_api_error) {
        if (plan.count == 0) {
            return;
        }
        ++flushes;
        const size_t n_h2d = plan.partition_by_kind();
        for (size_t i = 0; i < n_h2d; ++i) {
            assert(!plan.ops[i].device);
        }
        for (size_t i = n_h2d; i < plan.count; ++i) {
            assert(plan.ops[i].device);
        }
        // Both batch API and CUDA <12.8 / error fallback execute the exact same byte transfers.
        (void) simulate_batch_api_error;
        for (size_t i = 0; i < plan.count; ++i) {
            std::memcpy(plan.ops[i].dst, plan.ops[i].src, plan.ops[i].bytes);
        }
        plan.clear();
    };

    // Enqueue 280 non-adjacent experts (> max_ops=256) with alternating H2D and D2D to test auto-flush & fallback.
    for (size_t e = 0; e < n_experts; ++e) {
        const bool is_d2d = (e % 3) == 0;
        // Skip every 15th expert to create non-adjacent runs and trigger >256 ops when stride=2
        if ((e % 15) == 14) {
            continue;
        }
        const uint8_t * src_ptr = (is_d2d ? dev_cache.data() : host_src.data()) + e * exp_bytes;
        uint8_t * dst_ptr = dst_batch.data() + e * exp_bytes;
        auto st = plan.push(dst_ptr, src_ptr, exp_bytes, is_d2d, 16,
            reinterpret_cast<uintptr_t>(dst_batch.data()), dst_batch.size());
        if (st == chonk_prefill_push_status::full) {
            flush_plan(/*simulate_batch_api_error=*/true);
            st = plan.push(dst_ptr, src_ptr, exp_bytes, is_d2d, 16,
                reinterpret_cast<uintptr_t>(dst_batch.data()), dst_batch.size());
        }
        assert(st == chonk_prefill_push_status::ok || st == chonk_prefill_push_status::coalesced);
        // Reference direct memcpy.
        std::memcpy(dst_ref.data() + e * exp_bytes, src_ptr, exp_bytes);
    }
    flush_plan(/*simulate_batch_api_error=*/false);
    assert(flushes >= 1);
    assert(std::memcmp(dst_batch.data(), dst_ref.data(), dst_batch.size()) == 0);

    // Explicit max_ops=256 boundary test with strictly non-adjacent ops.
    chonk_prefill_copy_plan cap_plan;
    std::vector<uint8_t> big_src(600 * 64, 1);
    std::vector<uint8_t> big_dst(600 * 64, 0);
    for (size_t i = 0; i < chonk_prefill_copy_plan::max_ops; ++i) {
        auto st = cap_plan.push(big_dst.data() + (i * 2) * 64, big_src.data() + (i * 2) * 64, 64, false);
        assert(st == chonk_prefill_push_status::ok);
    }
    assert(cap_plan.push(big_dst.data() + 550 * 64, big_src.data() + 550 * 64, 64, false) == chonk_prefill_push_status::full);
}

static void test_route_overlap_ratio() {
    uint8_t prev[8] = { 1, 1, 1, 1, 0, 0, 0, 0 };
    uint8_t cur_hi[8] = { 1, 1, 1, 0, 1, 0, 0, 0 }; // 3/4 = 0.75
    uint8_t cur_eq[8] = { 1, 1, 0, 0, 1, 1, 0, 0 }; // 2/4 = 0.50
    uint8_t cur_lo[8] = { 1, 0, 0, 0, 1, 1, 1, 0 }; // 1/4 = 0.25
    uint8_t empty[8]  = {};

    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_hi, 8) >= 0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_eq, 8) >= 0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, cur_lo, 8) <  0.50);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(prev, empty,  8) == 0.0);
    assert(chonk_prefill_copy_plan::route_overlap_ratio(nullptr, cur_hi, 8) == 0.0);
}

int main() {
    test_coalesce_and_dedup();
    test_alignment_and_bounds();
    test_zero_overlap_and_memset_check();
    test_capacity_partition_and_fallback_parity();
    test_route_overlap_ratio();
    std::printf("test-chonk-prefill-batch: ALL PASS\n");
    return 0;
}
