// Self-contained C++17 CPU unit tests for chonk::LoopCarryConfig, CarryKey, and auto-budget sizing.

#include "chonk/loop-carry.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace chonk;

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(x) do { \
    ++n_checks; \
    if (!(x)) { \
        ++n_failed; \
        std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

namespace {

void set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    std::string old_val;
    bool        had_old = false;

    ScopedEnv(const char * key, const char * val) : name(key) {
        const char * prev = std::getenv(key);
        if (prev != nullptr) {
            had_old = true;
            old_val = prev;
        }
        set_env_var(key, val);
    }
    ~ScopedEnv() {
        set_env_var(name.c_str(), had_old ? old_val.c_str() : "");
    }
};

void test_env_config_and_budget() {
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "");
        ScopedEnv e2("CHONK_LOOP_CARRY_PINNED", "");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == 0);
        CHECK(cfg.pinned == true);
    }
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "0");
        ScopedEnv e2("CHONK_LOOP_CARRY_PINNED", "0");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == 0);
        CHECK(cfg.pinned == false);
    }
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "1024");
        ScopedEnv e2("CHONK_LOOP_CARRY_PINNED", "1");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == 1024);
        CHECK(cfg.pinned == true);
    }
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "auto");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == -1);
    }
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "notanumber");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == 0);
    }
    {
        ScopedEnv e1("CHONK_LOOP_CARRY_MIB", "-64");
        const LoopCarryConfig cfg = LoopCarryConfig::from_env();
        CHECK(cfg.budget_mib == 0);
    }

    // OOM-safe auto budget calculation
    std::vector<LoopCarry::RowDesc> rows;
    for (int32_t il = 36; il < 54; ++il) {
        rows.push_back({ il, 8 * 1024 * 1024, 3 * 1024 * 1024, 3 });
    }
    const size_t GiB = 1024ull * 1024ull * 1024ull;
    const size_t MiB = 1024ull * 1024ull;
    CHECK(LoopCarry::compute_auto_budget(rows, 8, 4 * GiB + 256 * MiB) == 0); // < 512 MiB usable after 4 GiB OS reserve
    const size_t b_16g = LoopCarry::compute_auto_budget(rows, 8, 16 * GiB);
    CHECK(b_16g >= 256 * MiB && b_16g <= 2048 * MiB);

    // CarryKey equality and hashing
    ggml_tensor ta = {};
    ggml_tensor tb = {};
    const CarryKey k1{ &ta, 7 };
    const CarryKey k2{ &ta, 7 };
    const CarryKey k3{ &tb, 7 };
    const CarryKey k4{ &ta, 8 };
    CHECK(k1 == k2);
    CHECK(!(k1 == k3));
    CHECK(!(k1 == k4));
    CarryKeyHash hasher;
    CHECK(hasher(k1) == hasher(k2));
}

} // namespace

int main() {
    test_env_config_and_budget();

    std::printf("test-chonk-loop-carry: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed != 0 ? 1 : 0;
}
