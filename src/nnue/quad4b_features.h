// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"

namespace mm::nnue {

// Quad-4b band rows of one perspective (technique: four-quadrant bands with same-quadrant
// piece-pawn pair inputs, own design; exact definition in docs/QUAD4B_SPEC.md).
// These list functions are the REFERENCE: simple, obviously correct, used by the tests and by
// the from-scratch evaluation. The search uses the cached, summed path of quad4b_part.h, which
// must give the same sums.
//
// The rows are kept as four lists, one per quadrant; every row is in the list of the quadrant
// whose band it writes to (quad4b_row_quadrant). A row can occur more than once in a list (two
// knights with the same freedom row); it is then added once per occurrence. The order of the
// rows inside a list is not defined.
struct Quad4bRows {
    // Deliberately not initialised: only the first count[q] entries of rows[q] are defined.
    std::array<std::array<std::uint16_t, kQ4bMaxRowsPerQuadrant>, kQ4NumQuadrants> rows;
    std::array<std::uint16_t, kQ4NumQuadrants> count{};

    void clear() noexcept { count = {}; }

    void push(std::size_t quadrant, std::size_t row) noexcept {
        assert(quadrant < kQ4NumQuadrants && row < kQ4bRows);
        assert(count[quadrant] < kQ4bMaxRowsPerQuadrant);
        if (count[quadrant] >= kQ4bMaxRowsPerQuadrant) return;
        rows[quadrant][count[quadrant]++] = static_cast<std::uint16_t>(row);
    }
};

// APPENDS the rows that depend on the pawns only: the piece rows of every pawn (both colours),
// the structure rows and the pawn-space rows. The pawn bitboards are in real board coordinates;
// `mirror` is king_needs_mirror(perspective, the perspective's king square). The result depends
// on nothing but these four arguments (what makes the pawn part cacheable).
void quad4b_pawn_rows(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                      Quad4bRows& out) noexcept;

// APPENDS the rows of the pieces other than pawns: the piece row of every knight, bishop, rook,
// queen and king, the quadrant-local freedom row of every knight, bishop, rook and queen, and the
// pair rows. Every one of these rows depends only on the contents of the real quadrant it lies
// in and on the two mirror flags (what makes the quadrant part cacheable). Requires
// attacks::initialize().
void quad4b_piece_rows(const Position& pos, Color perspective, Quad4bRows& out) noexcept;

// Clears `out`, then appends the pawn rows and the piece rows: every band row of the position.
void quad4b_rows(const Position& pos, Color perspective, Quad4bRows& out) noexcept;

}  // namespace mm::nnue
