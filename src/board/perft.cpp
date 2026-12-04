// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/perft.h"

#include <cassert>

#include "board/movegen.h"

namespace mm {

// Technique: perft with depth-1 bulk counting, Chessprogramming wiki.
std::uint64_t perft(Position& position, int depth) {
    assert(depth >= 0);
    if (depth == 0) return 1;

    const MoveList moves = legal_moves(position);
    if (depth == 1) return static_cast<std::uint64_t>(moves.size());

    std::uint64_t nodes = 0;
    for (const Move move : moves) {
        position.make_move(move);
        nodes += perft(position, depth - 1);
        position.unmake_move(move);
    }
    return nodes;
}

std::vector<std::pair<Move, std::uint64_t>> perft_divide(Position& position, int depth) {
    assert(depth >= 1);
    const MoveList moves = legal_moves(position);
    std::vector<std::pair<Move, std::uint64_t>> result;
    result.reserve(moves.size());
    for (const Move move : moves) {
        position.make_move(move);
        const std::uint64_t count = perft(position, depth - 1);
        position.unmake_move(move);
        result.emplace_back(move, count);
    }
    return result;
}

}  // namespace mm
