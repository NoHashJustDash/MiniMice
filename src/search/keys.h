// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>

#include "board/position.h"
#include "search/types.h"

// Cheap structural hashes of a position computed straight from its bitboards (Position keeps
// no incremental pawn/minor/non-pawn keys, and is not changed for them), plus a few small
// position predicates the search shares. All functions are pure and thread-safe.
namespace mm::search {

// 64-bit finaliser: two multiply/xor-shift rounds (Technique: multiplicative hashing with
// xor-shift avalanche, a standard integer-hash construction).
[[nodiscard]] constexpr std::uint64_t mix64(std::uint64_t value) noexcept {
    value ^= value >> 32U;
    value *= 0x9E3779B97F4A7C15ULL;
    value ^= value >> 29U;
    value *= 0xC2B2AE3D27D4EB4FULL;
    value ^= value >> 32U;
    return value;
}

// Folds one bitboard into a running hash. Order matters, so boards must always be folded in
// the same order.
[[nodiscard]] constexpr std::uint64_t hash_fold(std::uint64_t seed, Bitboard board) noexcept {
    return mix64(seed * 0x165667B19E3779F9ULL + board);
}

inline constexpr std::uint64_t kSeedPawnKey = 0x243F6A8885A308D3ULL;
inline constexpr std::uint64_t kSeedMinorKey = 0x13198A2E03707344ULL;
inline constexpr std::uint64_t kSeedNonPawnKey[2] = {0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL};

// Hash of both sides' pawn bitboards: identifies the pawn structure.
[[nodiscard]] inline std::uint64_t pawn_key(const Position& pos) noexcept {
    std::uint64_t key = kSeedPawnKey;
    key = hash_fold(key, pos.pieces(Color::White, PieceType::Pawn));
    key = hash_fold(key, pos.pieces(Color::Black, PieceType::Pawn));
    return key;
}

// Hash of knights, bishops and kings of both sides.
[[nodiscard]] inline std::uint64_t minor_key(const Position& pos) noexcept {
    std::uint64_t key = kSeedMinorKey;
    for (const PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::King}) {
        key = hash_fold(key, pos.pieces(Color::White, type));
        key = hash_fold(key, pos.pieces(Color::Black, type));
    }
    return key;
}

// Hash of one side's non-pawn pieces (knights, bishops, rooks, queens, king).
[[nodiscard]] inline std::uint64_t non_pawn_key(const Position& pos, Color color) noexcept {
    std::uint64_t key = kSeedNonPawnKey[index(color)];
    for (const PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                                 PieceType::Queen, PieceType::King}) {
        key = hash_fold(key, pos.pieces(color, type));
    }
    return key;
}

// All keys the history and correction tables need, computed once per node by the search and
// cached in Stack::keys.
struct PositionKeys {
    std::uint64_t pawn = 0;
    std::uint64_t minor = 0;
    std::array<std::uint64_t, 2> non_pawn{};  // indexed by the colour that owns the pieces
    Color stm = Color::White;                // side to move of the position
};

[[nodiscard]] inline PositionKeys compute_position_keys(const Position& pos) noexcept {
    PositionKeys keys;
    keys.pawn = pawn_key(pos);
    keys.minor = minor_key(pos);
    keys.non_pawn[0] = non_pawn_key(pos, Color::White);
    keys.non_pawn[1] = non_pawn_key(pos, Color::Black);
    keys.stm = pos.side_to_move();
    return keys;
}

// ---- Move / position predicates ---------------------------------------------------------------

// True for captures including en passant; false for castling (whose "to" square holds the
// mover's own rook) and for non-capturing promotions.
[[nodiscard]] inline bool is_capture(const Position& pos, Move move) noexcept {
    if (move.kind() == MoveKind::EnPassant) return true;
    if (move.kind() == MoveKind::Castle) return false;
    return !pos.piece_at(move.to()).empty();
}

// "Noisy" = capture or any promotion. The search classifies every move this way, for capture
// history and for the capture-vs-quiet split of history updates. (The MovePicker obeys the same
// rule: underpromotion pushes, which movegen emits in its quiet stage, are treated as noisy.)
[[nodiscard]] inline bool is_noisy(const Position& pos, Move move) noexcept {
    return move.is_promotion() || is_capture(pos, move);
}

// Type of the piece a move captures: Pawn for en passant, None for non-captures and castling.
[[nodiscard]] inline PieceType captured_type(const Position& pos, Move move) noexcept {
    if (move.kind() == MoveKind::EnPassant) return PieceType::Pawn;
    if (move.kind() == MoveKind::Castle) return PieceType::None;
    return pos.piece_at(move.to()).type;
}

// True if `color` owns any knight, bishop, rook or queen (the usual zugzwang guard).
[[nodiscard]] inline bool has_non_pawn_material(const Position& pos, Color color) noexcept {
    const Bitboard others = pos.occupancy(color) & ~pos.pieces(color, PieceType::Pawn) &
                            ~pos.pieces(color, PieceType::King);
    return others != 0;
}

}  // namespace mm::search
