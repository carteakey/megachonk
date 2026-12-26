#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace chonk_tree {
// --spec-type appends to the default NONE sentinel.
template<class Type>
bool mtp_only(const std::vector<Type> & types, Type none, Type mtp) {
    bool found = false;
    for (auto t : types) {
        if (t == mtp) found = true;
        else if (t != none) return false;
    }
    return found;
}

inline bool eligible(int parallel, bool bypass, bool replay, bool pure, int remaining, int rs) {
    return parallel == 1 && !bypass && !replay && pure && remaining >= 2 && rs >= 3;
}

inline double margin(const char * enabled, const char * value) {
    if (!enabled || std::strcmp(enabled, "1") != 0) return -1;
    if (!value) return 0.5;
    char * end = nullptr;
    double v = std::strtod(value, &end);
    return end != value && *end == 0 && std::isfinite(v) && v >= 0 ? v : -1;
}
inline int width(double limit, int a, int b, float first, float second) {
    const double gap = double(first)-second;
    return a >= 0 && b >= 0 && a != b && std::isfinite(gap) && gap >= 0 && gap <= limit ? 4 : 3;
}
// sample() also advances the target sampler. Never sample an off-path row.
template<class Sample>
std::vector<int> verify(int a, int aa, int b, Sample sample) {
    const int first = sample(0);
    if (first == b) return { first, sample(3) };
    if (first != a) return { first };
    const int second = sample(1);
    if (second == aa) return { first, second, sample(2) };
    return { first, second };
}
} // namespace chonk_tree
