// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "board/types.h"

namespace mm::search {

// The arguments of one UCI `go` command. Every field is "absent" unless the GUI sent it; the
// command parser (CommandLoop::handle_go) validates ranges and rejects malformed or duplicated
// arguments loudly, so consumers may assume: times >= 0 (milliseconds), movestogo >= 1,
// depth >= 1, nodes >= 1, mate >= 1, movetime >= 0.
struct SearchLimits {
    std::optional<std::int64_t> wtime;     // white's remaining time, ms
    std::optional<std::int64_t> btime;     // black's remaining time, ms
    std::optional<std::int64_t> winc;      // white's increment per move, ms
    std::optional<std::int64_t> binc;      // black's increment per move, ms
    std::optional<int> movestogo;          // moves until the next time control
    std::optional<int> depth;              // search at most this depth (plies)
    std::optional<std::uint64_t> nodes;    // search at most this many nodes (all threads)
    std::optional<std::int64_t> movetime;  // search exactly this long, ms
    std::optional<int> mate;               // stop when a mate in at most this many moves is found
    bool infinite = false;                 // search until `stop`
    bool ponder = false;                   // search in ponder mode until `ponderhit`/`stop`
    std::vector<Move> searchmoves;         // restrict the root; empty = all legal moves

    [[nodiscard]] std::optional<std::int64_t> time_for(Color color) const noexcept {
        return color == Color::White ? wtime : btime;
    }
    [[nodiscard]] std::optional<std::int64_t> inc_for(Color color) const noexcept {
        return color == Color::White ? winc : binc;
    }
};

}  // namespace mm::search
