// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "board/position.h"

namespace mm {

// Technique: static exchange evaluation, swap algorithm, Chessprogramming wiki.
[[nodiscard]] bool see_at_least(const Position& position, Move move, int threshold) noexcept;

}  // namespace mm
