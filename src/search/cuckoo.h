// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "board/position.h"
#include "search/types.h"

// Repetition handling for the search.
//
// Technique: upcoming-repetition detection with a cuckoo-hashed table of reversible moves
// (M. N. J. van Kervinck's observation, formalised in "Cuckoo hashing for cycle detection in
// chess", Kannan et al.; the idea of hashing the zobrist difference of a position pair is
// described on the Chessprogramming wiki page "Repetitions"). A reversible, non-pawn move changes
// the position key by zobrist::piece(c,t,from) ^ zobrist::piece(c,t,to) ^ zobrist::side().
// Every such key difference of every non-pawn piece and every pair of squares the piece
// reaches on an empty board is stored in a cuckoo hash table. At a node, XOR-ing the current
// key with the key of an earlier position of the game or search path and finding the result in
// the table proves that one reversible move leads from one to the other.
namespace mm::search::cuckoo {

// Fills the table. Requires attacks::initialize(). Idempotent and thread-safe; called once from
// search::initialize() (which the CommandLoop constructor calls). Must run before the first
// has_upcoming_repetition().
void init();

// True if the side to move has a move that would repeat a position of the current game/search
// path in the sense of is_repetition_draw(): i.e. the position after that move would be scored
// as a draw. `ply` is the distance of `pos` from the search root (0 at the root). The move is
// only tested for geometric reversibility (right piece of the side to move, path clear); it
// need not be legal beyond that, which matches the technique's definition and is only used to
// raise alpha to the draw score. Looks back at most min(halfmove clock, plies since the last
// null move) plies. Pure function of `pos` after init(); thread-safe.
//
// Intended use (non-root node, not in check):
//   if (alpha < kScoreDraw && cuckoo::has_upcoming_repetition(pos, ply)) {
//       alpha = draw_score(...);  if (alpha >= beta) return alpha;
//   }
[[nodiscard]] bool has_upcoming_repetition(const Position& pos, int ply) noexcept;

}  // namespace mm::search::cuckoo

namespace mm::search {

// Technique: repetition detection in search, Chessprogramming wiki ("Repetitions"). A draw is
// declared on the FIRST repetition of a position that occurred after the search root (twofold
// inside the tree), and on the THIRD occurrence (twofold earlier) when the earlier occurrences
// are in the game history before the root. `ply` is the distance of `pos` from the root
// (0 at the root). Only positions with the same side to move are compared, never across a
// null move or an irreversible move (halfmove clock reset). Inline, allocation free.
[[nodiscard]] inline bool is_repetition_draw(const Position& pos, int ply) noexcept {
    const auto history = pos.state_history();
    const std::size_t last = history.size() - 1;
    const StateRecord& current = history[last];
    const int limit = std::min(current.halfmove, current.plies_since_null);
    int earlier_matches = 0;
    for (int back = 4; back <= limit && static_cast<std::size_t>(back) <= last; back += 2) {
        if (history[last - static_cast<std::size_t>(back)].key == current.key) {
            if (back <= ply) return true;
            if (++earlier_matches >= 2) return true;
        }
    }
    return false;
}

}  // namespace mm::search
