// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"
#include "board/types.h"
#include "search/cuckoo.h"
#include "search/params.h"
#include "search/search.h"
#include "search/types.h"

// Small inline helpers shared by search.cpp, search_main.cpp, search_qs.cpp and movepick.cpp.
// Everything here is pure (reads only its arguments) and thread-safe.
//
// Score classification (MiniMice has no tablebases, so "decisive" means "mate score"):
//   is_loss(s)     s <= -kScoreMateInMaxPly; TRUE for -kScoreInfinite, so "best is not a loss" is
//                  false before the first move of a node (the first move is never pruned);
//   is_win(s)      s >= kScoreMateInMaxPly and s != kScoreNone (true for +kScoreInfinite);
//   is_decisive(s) is_win(s) || is_loss(s); false for kScoreNone.
namespace mm::search {

[[nodiscard]] constexpr bool is_loss(Score score) noexcept { return score <= -kScoreMateInMaxPly; }
[[nodiscard]] constexpr bool is_win(Score score) noexcept {
    return score >= kScoreMateInMaxPly && score != kScoreNone;
}
[[nodiscard]] constexpr bool is_decisive(Score score) noexcept {
    return is_win(score) || is_loss(score);
}

// ---- Draws ------------------------------------------------------------------------------------

[[nodiscard]] inline bool has_legal_move(const Position& pos) noexcept {
    return !legal_moves(pos).empty();
}

// Value of a draw at a node: the plain draw score, jittered by +-1 from the node count when
// params().draw_jitter is on (draw_score() of types.h).
[[nodiscard]] inline Score draw_value(std::uint64_t node_count) noexcept {
    return draw_score(node_count, params().draw_jitter != 0);
}

// Immediate draws by rule: fifty-move rule (a checkmate on the hundredth ply still wins),
// insufficient material and repetition (is_repetition_draw of cuckoo.h). Writes the node score and
// returns true when one applies. `ply` is the distance of `pos` from the root.
[[nodiscard]] inline bool is_rule_draw(const Position& pos, int ply, std::uint64_t node_count,
                                       Score& score) noexcept {
    if (pos.is_rule50_draw()) {
        if (pos.in_check() && !has_legal_move(pos)) {
            score = mated_in(ply);
        } else {
            score = draw_value(node_count);
        }
        return true;
    }
    if (pos.insufficient_material() || is_repetition_draw(pos, ply)) {
        score = draw_value(node_count);
        return true;
    }
    return false;
}

// ---- Arithmetic -------------------------------------------------------------------------------

// Sum over all pieces of both colours of kPieceValue (pawn 109 ... queen 1242, king 0). This is
// the `material` of the static evaluation. The two colours' boards are disjoint, so one
// population count of their union counts both.
[[nodiscard]] inline int material(const Position& pos) noexcept {
    int total = 0;
    for (const PieceType type : {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen}) {
        const int count =
            std::popcount(pos.pieces(Color::White, type) | pos.pieces(Color::Black, type));
        total += count * piece_value(type);
    }
    return total;
}

// floor(log2(value)) for value >= 1; 0 for value <= 1. Used by the LMR and full-depth reduction
// formulas.
[[nodiscard]] constexpr int floor_log2(int value) noexcept {
    if (value <= 1) return 0;
    return static_cast<int>(std::bit_width(static_cast<unsigned>(value))) - 1;
}

// ---- The previous move ------------------------------------------------------------------------
// All predicates look at (ss - 1)->current_move and at pos.last_captured(), so `pos` must be the
// position of the node `ss` (the position AFTER the parent's move), and `ss` must be a node whose
// parent entry is valid (the pre-root entries hold Move::none()).

[[nodiscard]] constexpr bool is_real_move(Move move) noexcept {
    return move != Move::none() && move != Move::null();
}

// The parent made a real move (not a null move, not the root sentinel).
[[nodiscard]] inline bool prev_move_is_real(const Stack* ss) noexcept {
    return is_real_move((ss - 1)->current_move);
}

// The parent's move was a real capture (including en passant) or a promotion.
[[nodiscard]] inline bool prev_move_is_noisy(const Position& pos, const Stack* ss) noexcept {
    if (!prev_move_is_real(ss)) return false;
    return !pos.last_captured().empty() || (ss - 1)->current_move.is_promotion();
}

// The parent's move was real and neither a capture nor a promotion. A null or none move is
// neither quiet nor noisy.
[[nodiscard]] inline bool prev_move_is_quiet(const Position& pos, const Stack* ss) noexcept {
    return prev_move_is_real(ss) && !prev_move_is_noisy(pos, ss);
}

// The to-square of the parent's move when that move captured a piece, otherwise kNoSquare.
[[nodiscard]] inline Square recapture_square(const Position& pos, const Stack* ss) noexcept {
    if (!prev_move_is_real(ss) || pos.last_captured().empty()) return kNoSquare;
    return (ss - 1)->current_move.to();
}

// Raw evaluation of the node `ss` taken from its parent's when the parent made a null move
// (o2s_null_eval): the parent's raw evaluation negated plus `tempo`, kept clear of the
// mate-score range. Precondition: (ss - 1)->raw_eval is a real evaluation (not kScoreNone).
[[nodiscard]] inline Score null_move_child_raw_eval(const Stack* ss, int tempo) noexcept {
    constexpr Score kLimit = kScoreMateInMaxPly - 1;
    return std::clamp(-(ss - 1)->raw_eval + tempo, -kLimit, kLimit);
}

// ---- Structural keys --------------------------------------------------------------------------

// The piece types hashed by minor_key() of keys.h.
[[nodiscard]] constexpr bool is_minor_key_type(PieceType type) noexcept {
    return type == PieceType::Knight || type == PieceType::Bishop || type == PieceType::King;
}

// Technique: structural keys derived from the parent's (MiniMice's own scheme, no outside
// source). Each key of PositionKeys hashes the bitboards of a fixed set of piece types, so a key
// whose piece types the parent's move did not touch equals the parent's key, and only the touched
// keys are recomputed, with the functions of keys.h. The result equals compute_position_keys(pos)
// exactly. `pos` is the position of the node `ss`. Without a parent move (the root) everything is
// recomputed. Precondition: when the parent entry holds a move (real or null), its `keys` belong
// to the parent's position. The search and the quiescence search set their keys before making any
// move whose child is searched, and a re-search of the same node (singular, null-move
// verification, razoring, reverse qsearch) leaves the same values.
[[nodiscard]] inline PositionKeys node_position_keys(const Position& pos, const Stack* ss) noexcept {
    const Stack* const parent = ss - 1;
    const Move move = parent->current_move;
    if (move == Move::none()) return compute_position_keys(pos);
    PositionKeys keys = parent->keys;
    keys.stm = pos.side_to_move();
    if (move == Move::null()) return keys;

    const Piece moved = parent->moved_piece;
    const Color mover = moved.color;
    const Piece captured = pos.last_captured();  // a pawn for en passant, empty when none
    const bool captured_piece = !captured.empty() && captured.type != PieceType::Pawn;
    const bool promotion = move.is_promotion();

    if (moved.type == PieceType::Pawn || captured.type == PieceType::Pawn) {
        keys.pawn = pawn_key(pos);
    }
    // Castling moves the king (a minor-key type) and a rook of the mover: both keys below that
    // involve the mover are recomputed through the king.
    if (is_minor_key_type(moved.type) || is_minor_key_type(move.promotion()) ||
        (captured_piece && is_minor_key_type(captured.type))) {
        keys.minor = minor_key(pos);
    }
    if (moved.type != PieceType::Pawn || promotion) {
        keys.non_pawn[index(mover)] = non_pawn_key(pos, mover);
    }
    if (captured_piece) {
        const Color victim = opposite(mover);
        keys.non_pawn[index(victim)] = non_pawn_key(pos, victim);
    }
    return keys;
}

// ---- Checks -----------------------------------------------------------------------------------

// "Direct check": the moved piece (a promotion: the promoted piece) attacks the enemy
// king from the to-square through the current occupancy with the from-square removed. No
// discovered checks; castling is never a direct check. `pos` is the position BEFORE the move.
[[nodiscard]] inline bool is_direct_check(const Position& pos, Move move) noexcept {
    if (move.kind() == MoveKind::Castle) return false;
    const Piece moved = pos.piece_at(move.from());
    if (moved.empty()) return false;
    const Color us = pos.side_to_move();
    const Bitboard enemy_king = pos.pieces(opposite(us), PieceType::King);
    if (enemy_king == 0) return false;
    const PieceType type = move.is_promotion() ? move.promotion() : moved.type;
    const Bitboard occupied = pos.occupancy() & ~bit(move.from());
    const Square to = move.to();
    Bitboard attacked = 0;
    switch (type) {
        case PieceType::Pawn:
            attacked = attacks::pawn(us, to);
            break;
        case PieceType::Knight:
            attacked = attacks::knight(to);
            break;
        case PieceType::Bishop:
            attacked = attacks::bishop(to, occupied);
            break;
        case PieceType::Rook:
            attacked = attacks::rook(to, occupied);
            break;
        case PieceType::Queen:
            attacked = attacks::queen(to, occupied);
            break;
        default:
            break;
    }
    return (attacked & enemy_king) != 0;
}

}  // namespace mm::search
