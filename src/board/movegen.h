// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <string>
#include <string_view>

#include "board/position.h"
#include "util/result.h"

namespace mm {

struct AttackView {
    Bitboard occupied = 0;
    Bitboard removed = 0;
};

enum class GenStage : std::uint8_t { Noisy, Quiet, Evasions, All };

[[nodiscard]] Bitboard attackers_to(const Position& position, Square target, Color by,
                                    AttackView view) noexcept;
[[nodiscard]] Bitboard attackers_to(const Position& position, Square target, Color by) noexcept;
[[nodiscard]] bool is_attacked(const Position& position, Square target, Color by,
                               AttackView view) noexcept;
[[nodiscard]] bool is_attacked(const Position& position, Square target, Color by) noexcept;

// Generates pseudo-legal moves for the requested stage, appending to `out`.
void generate(const Position& position, GenStage stage, MoveList& out) noexcept;

// Tests whether a pseudo-legal move leaves the mover's king safe (no make/unmake).
[[nodiscard]] bool is_legal(const Position& position, Move move) noexcept;

// Tests whether a pseudo-legal, legal move gives check to the opponent, without making it:
// direct checks from the moved (or promoted) piece, discovered checks through the vacated
// squares (including the captured pawn of an en-passant capture) and castling (the rook's
// destination). Technique: check detection without make, Chessprogramming wiki.
[[nodiscard]] bool gives_check(const Position& position, Move move) noexcept;

// Validates an arbitrary 16-bit move encoding as pseudo-legal in `position`.
[[nodiscard]] bool is_pseudo_legal(const Position& position, Move move) noexcept;

[[nodiscard]] MoveList legal_moves(const Position& position) noexcept;

[[nodiscard]] Result<void> validate_uci_castling_mode(const Position& position, bool chess960);
[[nodiscard]] std::string move_to_uci(Move move, bool chess960 = false);
[[nodiscard]] Result<Move> parse_uci_move(const Position& position, std::string_view text,
                                          bool chess960 = false);

}  // namespace mm
