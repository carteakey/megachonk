#include "expert-key.h"

namespace chonk {

int32_t RowRegistry::add(int32_t il, WeightIdentity id) {
    auto & rows = owners[id.experts.empty() ? nullptr : id.experts[0]];
    for (const auto & [row, owner] : rows) {
        if (owner == id) {
            return row;
        }
    }
    rows.emplace_back(il, std::move(id));
    n_rows++;
    return il;
}

} // namespace chonk
