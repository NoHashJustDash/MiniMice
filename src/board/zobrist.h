// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "board/types.h"

namespace mm::zobrist {

namespace detail {

// 768 piece keys (colour, type, square), the side key, 256 castling keys (colour, side, rook
// square) and 64 en-passant keys. Defined in zobrist.cpp; the accessors below are inline so
// make_move pays one load per key instead of an out-of-line call.
inline constexpr std::size_t kKeyCount = 1089;
extern const std::array<std::uint64_t, kKeyCount> kKeys;

}  // namespace detail

[[nodiscard]] inline std::uint64_t piece(Color color, PieceType type, Square at) noexcept {
    assert(index(type) < 6 && at < 64);
    return detail::kKeys[index(color) * 384 + index(type) * 64 + at];
}

[[nodiscard]] inline std::uint64_t side() noexcept { return detail::kKeys[768]; }

[[nodiscard]] inline std::uint64_t castling(Color color, bool kingside, Square rook) noexcept {
    assert(rook < 64);
    return detail::kKeys[769 + index(color) * 128 + (kingside ? 64U : 0U) + rook];
}

[[nodiscard]] inline std::uint64_t en_passant(Square target) noexcept {
    assert(target < 64);
    return detail::kKeys[1025 + target];
}

}  // namespace mm::zobrist
