// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>

#include "board/types.h"

// Basic vocabulary of the search: scores, bounds, node types, piece-to indices.
// Everything here is header-only, constexpr where possible, and free of dynamic initialisation.
namespace mm::search {

// A score is an int in the net's internal centipawn scale (a pawn is about 100). It is kept in
// a plain int in the search and narrowed to int16 only inside the transposition table.
using Score = int;

inline constexpr int kMaxPly = 246;  // Deepest ply a node may have (root is ply 0).
// Deepest iterative-deepening iteration (search depth of the root, in plies). Extensions can
// make a line longer than the iteration depth; the ply limit above stops those.
inline constexpr int kMaxDepth = 240;
inline constexpr int kDepthQs = 0;  // Depth stored in the TT for quiescence nodes.

inline constexpr Score kScoreZero = 0;
inline constexpr Score kScoreDraw = 0;
inline constexpr Score kScoreMate = 32000;      // Mate at the root (ply 0) would be +-kScoreMate.
inline constexpr Score kScoreInfinite = 32001;  // Window bound only; never a real score.
inline constexpr Score kScoreNone = 32002;      // "No score" marker; fits in int16.
// Scores at or beyond this magnitude (and not kScoreNone) are mate scores: the distance to
// mate in plies is kScoreMate - |score|.
inline constexpr Score kScoreMateInMaxPly = kScoreMate - kMaxPly;

static_assert(kScoreNone <= std::numeric_limits<std::int16_t>::max(),
              "TT stores scores as int16");
static_assert(kMaxPly < 255, "TT stores depth + 1 in a byte");

// Score of delivering mate on the ply-th ply from the root (ply >= 1 for a real mate).
[[nodiscard]] constexpr Score mate_in(int ply) noexcept { return kScoreMate - ply; }
// Score of being mated on the ply-th ply from the root.
[[nodiscard]] constexpr Score mated_in(int ply) noexcept { return -kScoreMate + ply; }

[[nodiscard]] constexpr bool is_win_mate_score(Score score) noexcept {
    return score >= kScoreMateInMaxPly && score <= kScoreMate;
}
[[nodiscard]] constexpr bool is_loss_mate_score(Score score) noexcept {
    return score <= -kScoreMateInMaxPly && score >= -kScoreMate;
}
[[nodiscard]] constexpr bool is_mate_score(Score score) noexcept {
    return is_win_mate_score(score) || is_loss_mate_score(score);
}

// Technique: mate scores relative to the node in the transposition table, Chessprogramming
// wiki ("Transposition Table" / mate scores). A mate score found at `ply` is stored as
// "mate distance from this node" so that it stays valid at any other ply.
[[nodiscard]] constexpr Score score_to_tt(Score score, int ply) noexcept {
    if (is_win_mate_score(score)) return score + ply;
    if (is_loss_mate_score(score)) return score - ply;
    return score;
}

// Inverse of score_to_tt for a node at `ply`. `rule50` is the halfmove clock of the node.
// A stored mate whose distance plus the clock reaches 100 plies cannot be delivered before the
// 50-move rule draws, so it is downgraded to the largest non-mate score of the same sign
// (Technique: 50-move-aware mate scores from the TT, Chessprogramming wiki forum discussion).
[[nodiscard]] constexpr Score score_from_tt(Score score, int ply, int rule50) noexcept {
    if (score == kScoreNone) return kScoreNone;
    if (is_win_mate_score(score)) {
        if (kScoreMate - score + rule50 >= 100) return kScoreMateInMaxPly - 1;
        return score - ply;
    }
    if (is_loss_mate_score(score)) {
        if (kScoreMate + score + rule50 >= 100) return -kScoreMateInMaxPly + 1;
        return score + ply;
    }
    return score;
}

// Draw score with optional jitter of +-1 chosen from the node count, so equal draws are not
// chosen blindly (Technique: draw randomisation, Chessprogramming wiki).
[[nodiscard]] constexpr Score draw_score(std::uint64_t nodes, bool jitter) noexcept {
    return jitter ? kScoreDraw + 1 - static_cast<Score>(nodes & 2U) : kScoreDraw;
}

// Bound of a score relative to the window it was searched in. Exact == Upper | Lower.
enum class Bound : std::uint8_t { None = 0, Upper = 1, Lower = 2, Exact = 3 };

[[nodiscard]] constexpr bool bound_has_lower(Bound bound) noexcept {
    return (static_cast<unsigned>(bound) & static_cast<unsigned>(Bound::Lower)) != 0;
}

// Compile-time node type used as a template tag of search<> and qsearch<>.
enum class NodeType : std::uint8_t { Root, PV, NonPV };

// ---- Piece / piece-to indexing --------------------------------------------------------------

inline constexpr int kNumPieceIndices = 12;  // White P N B R Q K = 0..5, black = 6..11
inline constexpr int kPieceToSize = kNumPieceIndices * 64;  // 768
inline constexpr int kNoPieceTo = -1;  // "no move was played here" (null move, root sentinel)

// Piece -> 0..11. Precondition: the piece is not empty.
[[nodiscard]] constexpr int piece_index(Piece piece) noexcept {
    assert(!piece.empty());
    return static_cast<int>(index(piece.color)) * 6 + static_cast<int>(index(piece.type));
}

// Index of (piece, destination square) in a PieceToHistory-style table: 0..767.
[[nodiscard]] constexpr int piece_to_index(Piece piece, Square to) noexcept {
    assert(to < 64);
    return piece_index(piece) * 64 + static_cast<int>(to);
}

// from * 64 + to; indexes butterfly and low-ply history. Ignores promotion piece and kind.
[[nodiscard]] constexpr int from_to_index(Move move) noexcept {
    return static_cast<int>(move.from()) * 64 + static_cast<int>(move.to());
}

// ---- Material values used by search heuristics ---------------------------------------------

// Pawn, Knight, Bishop, Rook, Queen, King, None. Consistent with board/see.cpp's table so SEE
// thresholds and ordering agree. Fixed constants, deliberately not tunable.
inline constexpr int kPieceValue[7] = {109, 403, 435, 679, 1242, 0, 0};

[[nodiscard]] constexpr int piece_value(PieceType type) noexcept {
    return kPieceValue[static_cast<int>(type)];
}

}  // namespace mm::search
