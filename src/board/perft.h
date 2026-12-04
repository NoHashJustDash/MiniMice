// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "board/position.h"

namespace mm {

[[nodiscard]] std::uint64_t perft(Position& position, int depth);
[[nodiscard]] std::vector<std::pair<Move, std::uint64_t>> perft_divide(Position& position,
                                                                       int depth);

}  // namespace mm
