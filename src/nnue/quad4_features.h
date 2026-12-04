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

// Quad-4 aux rows of one perspective (technique: four-quadrant bands with same-quadrant
// piece-pawn pair inputs, own design; exact definition in docs/QUAD4_SPEC.md).
//
// Frame: a square is oriented for the perspective (orient_square: rank flip for Black) and then
// mirrored left to right (sq ^ 7) when the perspective's king needs it (king_needs_mirror). In
// this frame the perspective's own pawns move toward higher ranks. Colour 0 is the perspective's
// own side, colour 1 the other side.
//
// The rows are kept as four lists, one per quadrant; every row is in the list of the quadrant
// whose band it writes to (quad4_aux_row_quadrant). A row can occur more than once in a list
// (two knights with the same freedom row); it is then added once per occurrence. The order of
// the rows inside a list is not defined.
struct Quad4Rows {
    // Deliberately not initialised: only the first count[q] entries of rows[q] are defined.
    std::array<std::array<std::uint16_t, kQ4MaxRowsPerQuadrant>, kQ4NumQuadrants> rows;
    std::array<std::uint16_t, kQ4NumQuadrants> count{};

    void clear() noexcept { count = {}; }

    void push(std::size_t quadrant, std::size_t aux_row) noexcept {
        assert(quadrant < kQ4NumQuadrants && aux_row < kQ4AuxRows);
        assert(count[quadrant] < kQ4MaxRowsPerQuadrant);
        // Cannot happen with one piece per square (see kQ4MaxRowsPerQuadrant); a row beyond the
        // capacity is dropped rather than written out of bounds.
        if (count[quadrant] >= kQ4MaxRowsPerQuadrant) return;
        rows[quadrant][count[quadrant]++] = static_cast<std::uint16_t>(aux_row);
    }
};

// APPENDS the rows that depend on the pawns only: the structure rows and the pawn-space rows.
// The pawn bitboards are in real board coordinates; `mirror` is
// king_needs_mirror(perspective, the perspective's king square). The result depends on nothing
// but these four arguments, which is what makes the pawn part cacheable.
void quad4_pawn_rows(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                     Quad4Rows& out) noexcept;

// APPENDS the rows that depend on the pieces as well: the piece-freedom rows and the pair rows.
// Requires attacks::initialize().
void quad4_piece_rows(const Position& pos, Color perspective, Quad4Rows& out) noexcept;

// The same rows as quad4_piece_rows for both perspectives, in one pass: APPENDS White's rows to
// out[index(Color::White)] and Black's to out[index(Color::Black)]. The two perspectives share
// the attack sets, the free-square counts and the piece-pawn pairs; only the row numbers
// differ. This is the function the search uses. Requires attacks::initialize().
void quad4_piece_rows_both(const Position& pos, std::array<Quad4Rows, 2>& out) noexcept;

// Clears `out`, then appends the pawn rows and the piece rows: every aux row of the position.
void quad4_rows(const Position& pos, Color perspective, Quad4Rows& out) noexcept;

}  // namespace mm::nnue
