// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/see.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>

#include "board/attacks.h"

namespace mm {
namespace {

constexpr std::array<int, 7> kSeePieceValue = {
    109,    // Pawn
    403,    // Knight
    435,    // Bishop
    679,    // Rook
    1242,   // Queen
    20000,  // King (sentinel)
    0       // None
};

constexpr int piece_value(PieceType type) noexcept { return kSeePieceValue[index(type)]; }

// Finds the least valuable attacker of `color` in `candidates` and writes its square.
PieceType pop_least_valuable(const Position& position, Bitboard candidates, Color color,
                             Square& out_square) noexcept {
    for (const PieceType type : {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen, PieceType::King}) {
        const Bitboard subset = candidates & position.pieces(color, type);
        if (subset != 0) {
            out_square = static_cast<Square>(std::countr_zero(subset));
            return type;
        }
    }
    return PieceType::None;
}

}  // namespace

// Technique: static exchange evaluation, swap algorithm, Chessprogramming wiki.
bool see_at_least(const Position& position, Move move, int threshold) noexcept {
    if (move.kind() == MoveKind::Castle) {
        return 0 >= threshold;
    }

    const Square from = move.from();
    const Square to = move.to();
    const Color us = position.side_to_move();

    PieceType piece_on_target = position.piece_at(from).type;
    assert(piece_on_target != PieceType::None);

    int initial_gain = 0;
    if (move.kind() == MoveKind::EnPassant) {
        initial_gain = piece_value(PieceType::Pawn);
    } else {
        initial_gain = piece_value(position.piece_at(to).type);
    }

    if (move.is_promotion()) {
        initial_gain += piece_value(move.promotion()) - piece_value(PieceType::Pawn);
        piece_on_target = move.promotion();
    }

    // Bounds of the swap list below, so the common cases skip the attacker scan with the same
    // answer. The minimax pass only lowers gain[0] (gain[0] = min(gain[0], -gain[1])), so the
    // result is at most initial_gain. The first recapture can win at most the piece now on `to`
    // plus a pawn's promotion bonus, and the side that moved may stop there, so the result is at
    // least initial_gain minus that.
    if (initial_gain < threshold) return false;
    const bool promotion_square = rank_of(to) == 0 || rank_of(to) == 7;
    const int first_recapture_bound =
        piece_value(piece_on_target) +
        (promotion_square ? piece_value(PieceType::Queen) - piece_value(PieceType::Pawn) : 0);
    if (initial_gain - first_recapture_bound >= threshold) return true;

    std::array<int, 32> gain{};
    int depth = 0;
    gain[0] = initial_gain;

    Bitboard occupied = position.occupancy() ^ bit(from);
    if (move.kind() == MoveKind::EnPassant) {
        const auto ep_cap =
            static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
        occupied ^= bit(ep_cap);
    }

    const Bitboard diag_sliders = position.pieces(Color::White, PieceType::Bishop) |
                                  position.pieces(Color::Black, PieceType::Bishop) |
                                  position.pieces(Color::White, PieceType::Queen) |
                                  position.pieces(Color::Black, PieceType::Queen);
    const Bitboard orth_sliders = position.pieces(Color::White, PieceType::Rook) |
                                  position.pieces(Color::Black, PieceType::Rook) |
                                  position.pieces(Color::White, PieceType::Queen) |
                                  position.pieces(Color::Black, PieceType::Queen);

    Bitboard attackers =
        ((attacks::pawn(Color::Black, to) & position.pieces(Color::White, PieceType::Pawn)) |
         (attacks::pawn(Color::White, to) & position.pieces(Color::Black, PieceType::Pawn)) |
         (attacks::knight(to) & (position.pieces(Color::White, PieceType::Knight) |
                                 position.pieces(Color::Black, PieceType::Knight))) |
         (attacks::king(to) & (position.pieces(Color::White, PieceType::King) |
                               position.pieces(Color::Black, PieceType::King))) |
         (attacks::bishop(to, occupied) & diag_sliders) |
         (attacks::rook(to, occupied) & orth_sliders)) &
        occupied;

    Color stm = opposite(us);
    while (depth < 31) {
        const Bitboard my_attackers = attackers & position.occupancy(stm);
        if (my_attackers == 0) break;

        Square att_sq = kNoSquare;
        const PieceType att_type = pop_least_valuable(position, my_attackers, stm, att_sq);
        assert(att_type != PieceType::None);

        // If the king would capture while the opponent still attacks `to`, stop.
        if (att_type == PieceType::King && (attackers & position.occupancy(opposite(stm))) != 0) {
            break;
        }

        ++depth;
        const bool is_promo_recapture =
            (att_type == PieceType::Pawn && (rank_of(to) == 0 || rank_of(to) == 7));
        const int promo_bonus =
            is_promo_recapture ? (piece_value(PieceType::Queen) - piece_value(PieceType::Pawn)) : 0;
        gain[static_cast<std::size_t>(depth)] =
            piece_value(piece_on_target) + promo_bonus - gain[static_cast<std::size_t>(depth - 1)];

        occupied ^= bit(att_sq);
        if (att_type == PieceType::Pawn || att_type == PieceType::Bishop ||
            att_type == PieceType::Queen) {
            attackers |= attacks::bishop(to, occupied) & diag_sliders;
        }
        if (att_type == PieceType::Rook || att_type == PieceType::Queen) {
            attackers |= attacks::rook(to, occupied) & orth_sliders;
        }
        attackers &= occupied;

        piece_on_target = is_promo_recapture ? PieceType::Queen : att_type;
        stm = opposite(stm);
    }

    while (depth > 0) {
        --depth;
        gain[static_cast<std::size_t>(depth)] =
            -std::max(-gain[static_cast<std::size_t>(depth)],
                      gain[static_cast<std::size_t>(depth + 1)]);
    }

    return gain[0] >= threshold;
}

}  // namespace mm
