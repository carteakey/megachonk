// The seam headers of v3.0 compile together, and their value types keep the rules the lanes build on. No model, no GPU.

#include "chonk/chonk-ext.h"
#include "chonk/expert-key.h"
#include "chonk/expert-set.h"
#include "chonk/expert-store.h"
#include "chonk/visit-schedule.h"
#include "chonk-draft-policy.h"

#include <cstdio>
#include <set>
#include <type_traits>

#undef NDEBUG
#include <cassert>

using namespace chonk;

static void test_expert_key() {
    assert(!ExpertKey{}.valid());
    assert(!(ExpertKey{ 3, -1 }).valid());

    // every key maps to its own index and back, and no two keys share one
    const int32_t n_row = 106;
    const int32_t n_expert = 128;
    std::set<int32_t> seen;
    for (int32_t row = 0; row < n_row; ++row) {
        for (int32_t expert = 0; expert < n_expert; ++expert) {
            const ExpertKey key{ row, expert };
            assert(key.valid());
            assert(key.index(n_expert) == row*n_expert + expert);
            assert(ExpertKey::from_index(key.index(n_expert), n_expert) == key);
            assert(seen.insert(key.index(n_expert)).second);
        }
    }
    assert(seen.size() == size_t(n_row*n_expert));
    assert(!(ExpertKey{ 1, 2 } == ExpertKey{ 2, 1 }));
}

static void test_weight_identity() {
    // only the addresses are compared
    const char mem[4] = {};
    auto t = [&](int i) { return reinterpret_cast<const ggml_tensor *>(mem + i); };

    const WeightIdentity a{ 0, { t(0), t(1) }, { { t(2), nullptr } } };
    WeightIdentity b = a;
    assert(a == b);
    b.device = 1;
    assert(!(a == b));
    b = a;
    b.experts[1] = t(3);
    assert(!(a == b));
    b = a;
    b.scales[0][LLAMA_MOE_CACHE_SCALE_INPUT] = t(3);
    assert(!(a == b));
}

static void test_visit_schedule() {
    // layers 0..3, layer 0 is dense, layers 1 and 2 run twice
    VisitSchedule s;
    s.n_phys = 4;
    s.steps = {
        { 0, 0, 0, -1, false },
        { 1, 1, 0, -1, true  },
        { 2, 2, 0, -1, true  },
        { 1, 4, 1, -1, true  },
        { 2, 5, 1, -1, true  },
        { 3, 3, 0, -1, false },
    };
    assert(s.size() == 6 && !s.trivial());
    assert(s[3].phys_layer == 1 && s[3].kv_slot == 4);
    assert(s.next_moe(-1) == 1);
    assert(s.next_moe(2) == 3); // the next visit, not the next layer
    assert(s.next_moe(4) == -1);
    assert(s.next_moe(5) == -1);
    assert(s.visit_weight(0) == 1 && s.visit_weight(1) == 2 && s.visit_weight(7) == 0);

    s.steps.erase(s.steps.begin() + 3, s.steps.begin() + 5);
    assert(s.trivial());
}

static void test_draft_policy() {
    const DraftDecision d;
    assert(d.source == DraftSource::none && d.width == 0 && d.rows == 1);

    // observe takes the decision and the accepted count, so a time cannot be passed
    static_assert(std::is_same<decltype(&DraftPolicy::observe),
            void (DraftPolicy::*)(const DraftDecision &, int32_t)>::value, "observe has no time argument");

    draft_policy_begin_request(nullptr, 0);
}

int main() {
    assert(ExpertSet{}.n_expert == 0);

    test_expert_key();
    test_weight_identity();
    test_visit_schedule();
    test_draft_policy();

    printf("test-chonk-seams: all tests OK\n");
    return 0;
}
