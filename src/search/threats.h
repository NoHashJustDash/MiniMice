// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <bit>

#include "board/attacks.h"
#include "board/position.h"
#include "board/types.h"

// Attack maps by piece class, used by threat-aware move ordering and by the style module.
//
// Technique: attack maps per attacker class ("threats") for move ordering and evaluation
// features, Chessprogramming wiki ("Attacks", "Move Ordering") and public engine release notes
// on threat-based ordering. The construction below is plain bitboard iteration over the
// attacker's pieces with the shared magic-bitboard tables (board/attacks.h).
namespace mm::search {

// Squares attacked by one side, split by the class of the attacking piece. Attacks are computed
// with the full board occupancy as blockers; a square occupied by a friendly piece of the
// attacker counts as attacked (it is defended).
struct Threats {
    Bitboard by_pawn = 0;   // attacked by the attacker's pawns
    Bitboard by_minor = 0;  // attacked by the attacker's knights and bishops
    Bitboard by_rook = 0;   // attacked by the attacker's rooks
    Bitboard all = 0;       // attacked by any attacker piece, queens and the king included
};

// The pawn, minor and rook classes of compute_threats() alone; `all` is left 0. For callers that
// need only the attacks by pieces of lesser value than a queen (the quiet ordering's escape
// bonus), it saves the queen and king attack lookups. Requires attacks::initialize().
[[nodiscard]] inline Threats compute_lesser_threats(const Position& pos, Color attacker) noexcept {
    const Bitboard occupied = pos.occupancy();
    Threats threats;

    // All pawns at once with shifts (square = 8 * rank + file, a1 = 0): the same set as the
    // union of attacks::pawn over the pawns. The file masks stop captures wrapping around the
    // board edge; shifts past rank 1 or 8 drop off the board as the table entries do.
    constexpr Bitboard kNotFileA = ~Bitboard{0x0101010101010101ULL};
    constexpr Bitboard kNotFileH = ~Bitboard{0x8080808080808080ULL};
    const Bitboard pawns = pos.pieces(attacker, PieceType::Pawn);
    threats.by_pawn = attacker == Color::White
                          ? ((pawns & kNotFileA) << 7U) | ((pawns & kNotFileH) << 9U)
                          : ((pawns & kNotFileA) >> 9U) | ((pawns & kNotFileH) >> 7U);

    Bitboard knights = pos.pieces(attacker, PieceType::Knight);
    while (knights != 0) {
        const auto from = static_cast<Square>(std::countr_zero(knights));
        knights &= knights - 1;
        threats.by_minor |= attacks::knight(from);
    }

    Bitboard bishops = pos.pieces(attacker, PieceType::Bishop);
    while (bishops != 0) {
        const auto from = static_cast<Square>(std::countr_zero(bishops));
        bishops &= bishops - 1;
        threats.by_minor |= attacks::bishop(from, occupied);
    }

    Bitboard rooks = pos.pieces(attacker, PieceType::Rook);
    while (rooks != 0) {
        const auto from = static_cast<Square>(std::countr_zero(rooks));
        rooks &= rooks - 1;
        threats.by_rook |= attacks::rook(from, occupied);
    }
    return threats;
}

// Threats of `attacker` in `pos`. Requires attacks::initialize() to have run.
[[nodiscard]] inline Threats compute_threats(const Position& pos, Color attacker) noexcept {
    const Bitboard occupied = pos.occupancy();
    Threats threats = compute_lesser_threats(pos, attacker);

    Bitboard by_queen = 0;
    Bitboard queens = pos.pieces(attacker, PieceType::Queen);
    while (queens != 0) {
        const auto from = static_cast<Square>(std::countr_zero(queens));
        queens &= queens - 1;
        by_queen |= attacks::queen(from, occupied);
    }

    const Bitboard kings = pos.pieces(attacker, PieceType::King);
    const Bitboard by_king =
        kings != 0 ? attacks::king(static_cast<Square>(std::countr_zero(kings))) : Bitboard{0};

    threats.all = threats.by_pawn | threats.by_minor | threats.by_rook | by_queen | by_king;
    return threats;
}

}  // namespace mm::search
