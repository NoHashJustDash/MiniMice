// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"

namespace mm::nnue {

// Pawn-pair features (MiniMice's own definition, docs/NET_V2.md section 6).
// Technique: pawn-pair inputs with a pawn-structure cache, own design (docs/NET_V2.md).
//
// Frame: squares are oriented for the perspective (rank flip for Black), then mirrored left to
// right when the perspective's king needs it. In this frame the perspective's own pawns move
// toward higher ranks and the enemy pawns toward lower ranks.
// A pair is an anchor pawn A and a partner pawn B at a fixed offset (df, dr) from A. Each pair
// class and offset is one slot of kPawnPairSlotTable:
//   0        own-own     (+1, 0)                       side by side
//   1, 2     own-own     (-1, +1), (+1, +1)            A supports B
//   3..7     own-own     (0, +1) .. (0, +5)            doubled
//   8        enemy-enemy (+1, 0)
//   9, 10    enemy-enemy (-1, -1), (+1, -1)
//   11..15   enemy-enemy (0, -1) .. (0, -5)
//   16..30   own-enemy   df in -1..+1, dr in 1..5; slot 16 + (df + 1) * 5 + (dr - 1)
// index = slot * 48 + (rank - 1) * 8 + file of the anchor, rank and file counted from 0 in the
// oriented frame. Lists are sorted ascending, without duplicates, at most 120 long.
struct PawnPairList {
    std::array<std::uint16_t, kMaxPawnPairFeatures> idx{};
    std::size_t size = 0;
};

enum class PawnSide : std::uint8_t { Own, Enemy };

struct PawnPairSlot {
    PawnSide anchor;
    PawnSide partner;
    std::int8_t df;  // partner file - anchor file, in the oriented frame
    std::int8_t dr;  // partner rank - anchor rank, in the oriented frame
};

// The one table that defines the pair set. Changing the pair set means changing this table.
extern const std::array<PawnPairSlot, kNumPawnPairSlots> kPawnPairSlotTable;

// The same features as one bitboard per slot: bit a of slot[s] is set when the pair of slot s
// with its anchor on square a (oriented frame, 8..55) is present; its feature index is
// s * 48 + (a - 8). Two positions' pair sets are compared slot by slot with plain bit operations.
struct PawnPairMasks {
    std::array<Bitboard, kNumPawnPairSlots> slot{};
};

// Pawn bitboards are in real board coordinates. `mirror` is
// king_needs_mirror(perspective, perspective's king square).
void compute_pawn_pair_masks(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                             bool mirror, PawnPairMasks& out) noexcept;

void compute_pawn_pair_features(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                                bool mirror, PawnPairList& out) noexcept;

void compute_pawn_pair_features(const Position& pos, Color perspective,
                                PawnPairList& out) noexcept;

}  // namespace mm::nnue
