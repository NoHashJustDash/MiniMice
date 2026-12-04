// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/history.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace mm::search {

namespace {

// Zeroes a table made only of int16 entries (nested std::array or plain structs of int16).
template <typename Table>
void zero_table(Table& table) noexcept {
    static_assert(std::is_trivially_copyable_v<Table>);
    std::memset(&table, 0, sizeof(Table));
}

}  // namespace

HistoryTables::HistoryTables() {
    clear();
}

void HistoryTables::clear() noexcept {
    zero_table(quiet);
    zero_table(noisy);
    zero_table(continuation);
    zero_table(pawn_correction);
    zero_table(minor_correction);
    zero_table(non_pawn_correction);
    zero_table(cont_correction);
    zero_table(pawn_history);
    const auto fill = static_cast<std::int16_t>(params().sf_lp_fill);
    for (auto& ply : low_ply) {
        std::fill(ply.begin(), ply.end(), fill);
    }
    tt_move_history = 0;
    zero_table(sentinel_hist);
    zero_table(sentinel_corr);
}

}  // namespace mm::search
