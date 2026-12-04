// SPDX-License-Identifier: AGPL-3.0-or-later
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// The reference row lists of the Quad-4b bands. Everything here works in the VIEW frame of one
// perspective (rank flip for Black, file mirror when its king needs it), on plain bitboards, with
// no caches: these functions are what the cached search path of quad4b_part.cpp is checked
// against.
#include "nnue/quad4b_features.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "board/attacks.h"

namespace mm::nnue {

namespace {

constexpr Bitboard kFileA = 0x0101010101010101ULL;
constexpr Bitboard kFileH = 0x8080808080808080ULL;
// Ranks 2..7 (rank indices 1..6): the only squares that can hold a pawn.
constexpr Bitboard kPawnRanks = 0x00FFFFFFFFFFFF00ULL;
// Quadrant HK, HF, AK, AF as sets of view squares (indexed by quad4_quadrant).
constexpr std::array<Bitboard, kQ4NumQuadrants> kQuadMask = {
    0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL, 0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL};

// Technique: flipping a bitboard top to bottom (byte swap) and left to right (three delta swaps),
// Chessprogramming wiki ("Flipping Mirroring and Rotating").
constexpr Bitboard flip_ranks(Bitboard b) noexcept {
    b = ((b >> 8U) & 0x00FF00FF00FF00FFULL) | ((b & 0x00FF00FF00FF00FFULL) << 8U);
    b = ((b >> 16U) & 0x0000FFFF0000FFFFULL) | ((b & 0x0000FFFF0000FFFFULL) << 16U);
    return (b >> 32U) | (b << 32U);
}

constexpr Bitboard mirror_files(Bitboard b) noexcept {
    b = ((b >> 1U) & 0x5555555555555555ULL) | ((b & 0x5555555555555555ULL) << 1U);
    b = ((b >> 2U) & 0x3333333333333333ULL) | ((b & 0x3333333333333333ULL) << 2U);
    return ((b >> 4U) & 0x0F0F0F0F0F0F0F0FULL) | ((b & 0x0F0F0F0F0F0F0F0FULL) << 4U);
}

// Squares attacked by pawns moving up the board (`up`) or down it.
constexpr Bitboard pawn_attacks(bool up, Bitboard pawns) noexcept {
    return up ? (((pawns & ~kFileA) << 7U) | ((pawns & ~kFileH) << 9U))
              : (((pawns & ~kFileA) >> 9U) | ((pawns & ~kFileH) >> 7U));
}

// Every square at or above / at or below a set bit, on the same file.
constexpr Bitboard fill_up(Bitboard b) noexcept {
    b |= b << 8U;
    b |= b << 16U;
    return b | (b << 32U);
}

constexpr Bitboard fill_down(Bitboard b) noexcept {
    b |= b >> 8U;
    b |= b >> 16U;
    return b | (b >> 32U);
}

// The files beside every set bit, on the same rank.
constexpr Bitboard spread_files(Bitboard b) noexcept {
    return ((b << 1U) & ~kFileA) | ((b >> 1U) & ~kFileH);
}

constexpr std::size_t freedom_bucket(int count) noexcept {
    if (count <= 2) return static_cast<std::size_t>(count);
    if (count <= 4) return 3;
    if (count <= 7) return 4;
    return 5;
}

// The piece row of every piece in `pieces` (view squares) of view colour `colour` and kind
// `type`, each in the list of its own quadrant.
void push_piece_rows(Quad4bRows& out, Bitboard pieces, std::size_t colour,
                     std::size_t type) noexcept {
    while (pieces != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(pieces));
        pieces &= pieces - 1;
        out.push(quad4_quadrant(static_cast<Square>(sq)),
                 kQ4bPieceBase + colour * 384U + type * 64U + sq);
    }
}

void push_role(Quad4bRows& out, Bitboard pawns, std::size_t colour, std::size_t role) noexcept {
    while (pawns != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(pawns));
        pawns &= pawns - 1;
        out.push(quad4_quadrant(static_cast<Square>(sq)),
                 kQ4bStructBase + (colour * 48U + sq - 8U) * 7U + role);
    }
}

// Structure rows of the pawns `mine` (colour 0 moves up the view, colour 1 down it) against the
// pawns `theirs`. All bitboards are in the view frame and hold ranks 2..7 only. The roles are
// those of the Quad-4 net (docs/QUAD4_SPEC.md 3.1).
void structure_rows(Bitboard mine, Bitboard theirs, std::size_t colour, Quad4bRows& out) noexcept {
    const bool up = colour == 0;
    const Bitboard attacked_by_theirs = pawn_attacks(!up, theirs);

    const Bitboard supported = mine & pawn_attacks(up, mine);
    const Bitboard lever = mine & attacked_by_theirs;

    Bitboard rammed = 0;
    Bitboard enemy_ahead = 0;  // squares with an enemy pawn on a rank ahead, same file
    Bitboard own_ahead = 0;
    Bitboard front_attacked = 0;  // pawns whose front square an enemy pawn attacks
    Bitboard guard_files = 0;     // squares with an own pawn beside them on their rank or behind
    if (up) {
        rammed = mine & (theirs >> 8U);
        enemy_ahead = fill_down(theirs) >> 8U;
        own_ahead = fill_down(mine) >> 8U;
        front_attacked = attacked_by_theirs >> 8U;
        guard_files = spread_files(fill_up(mine));
    } else {
        rammed = mine & (theirs << 8U);
        enemy_ahead = fill_up(theirs) << 8U;
        own_ahead = fill_up(mine) << 8U;
        front_attacked = attacked_by_theirs << 8U;
        guard_files = spread_files(fill_down(mine));
    }

    const Bitboard passed = mine & ~(enemy_ahead | spread_files(enemy_ahead));
    const Bitboard own_files = fill_up(mine) | fill_down(mine);
    const Bitboard isolated = mine & ~spread_files(own_files);
    const Bitboard backward = mine & ~guard_files & front_attacked;
    const Bitboard doubled = mine & own_ahead;

    push_role(out, supported, colour, 0);
    push_role(out, rammed, colour, 1);
    push_role(out, lever, colour, 2);
    push_role(out, passed, colour, 3);
    push_role(out, isolated, colour, 4);
    push_role(out, backward, colour, 5);
    push_role(out, doubled, colour, 6);
}

}  // namespace

void quad4b_pawn_rows(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                      Quad4bRows& out) noexcept {
    Bitboard own = perspective == Color::White ? white_pawns : black_pawns;
    Bitboard enemy = perspective == Color::White ? black_pawns : white_pawns;
    if (perspective == Color::Black) {
        own = flip_ranks(own);
        enemy = flip_ranks(enemy);
    }
    if (mirror) {
        own = mirror_files(own);
        enemy = mirror_files(enemy);
    }
    own &= kPawnRanks;
    enemy &= kPawnRanks;

    // Piece rows of the pawns (kind 0).
    push_piece_rows(out, own, 0, 0);
    push_piece_rows(out, enemy, 1, 0);

    structure_rows(own, enemy, 0, out);
    structure_rows(enemy, own, 1, out);

    // Pawn space: state 0 = attacked by the own pawns only, 1 = by the enemy pawns only, 2 = both.
    const Bitboard by_own = pawn_attacks(true, own);
    const Bitboard by_enemy = pawn_attacks(false, enemy);
    Bitboard attacked = by_own | by_enemy;
    while (attacked != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(attacked));
        attacked &= attacked - 1;
        const Bitboard at = Bitboard{1} << sq;
        const std::size_t state = (by_own & at) == 0 ? 1U : ((by_enemy & at) == 0 ? 0U : 2U);
        out.push(quad4_quadrant(static_cast<Square>(sq)), kQ4bSpaceBase + sq * 3U + state);
    }
}

void quad4b_piece_rows(const Position& pos, Color perspective, Quad4bRows& out) noexcept {
    const Color other = opposite(perspective);
    const bool flip = perspective == Color::Black;
    const bool mirror = king_needs_mirror(perspective, pos.king_square(perspective));

    // Bitboards in the view frame, colour 0 = perspective. The view is a symmetry of the board
    // (rank flip, file mirror), so attack sets computed on view bitboards are the view of the
    // real attack sets, and the four quadrants are the same four square sets in both frames.
    std::array<std::array<Bitboard, 6>, 2> bb{};
    std::array<Bitboard, 2> occ{};
    for (std::size_t c = 0; c < 2; ++c) {
        const Color color = c == 0 ? perspective : other;
        for (std::size_t t = 0; t < 6; ++t) {
            Bitboard b = pos.pieces(color, static_cast<PieceType>(t));
            if (flip) b = flip_ranks(b);
            if (mirror) b = mirror_files(b);
            bb[c][t] = b;
            occ[c] |= b;
        }
    }
    const Bitboard all = occ[0] | occ[1];

    // Piece rows of the knights, bishops, rooks, queens and kings.
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t t = 1; t < 6; ++t) push_piece_rows(out, bb[c][t], c, t);
    }

    // Quadrant-local freedom of the knights, bishops, rooks and queens: attacked squares of the
    // piece's own quadrant that hold no piece of its colour and are not attacked by an enemy pawn
    // standing in that quadrant.
    for (std::size_t c = 0; c < 2; ++c) {
        const std::size_t enemy = c ^ 1U;
        const bool enemy_up = enemy == 0;  // colour 0 moves up the view
        for (std::size_t kind = 0; kind < 4; ++kind) {
            Bitboard pieces = bb[c][kind + 1];
            while (pieces != 0) {
                const auto sq = static_cast<unsigned>(std::countr_zero(pieces));
                pieces &= pieces - 1;
                const auto from = static_cast<Square>(sq);
                const std::size_t q = quad4_quadrant(from);
                const Bitboard quad = kQuadMask[q];
                const Bitboard enemy_pawn_att = pawn_attacks(enemy_up, bb[enemy][0] & quad);
                Bitboard reach = 0;
                switch (kind) {
                    case 0: reach = attacks::knight(from); break;
                    case 1: reach = attacks::bishop(from, all); break;
                    case 2: reach = attacks::rook(from, all); break;
                    default: reach = attacks::queen(from, all); break;
                }
                const int count = std::popcount(reach & quad & ~occ[c] & ~enemy_pawn_att);
                out.push(q, kQ4bFreeBase + ((kind * 2U + c) * 4U + q) * 6U +
                                freedom_bucket(count));
            }
        }
    }

    // Pair rows: knight, bishop, rook, queen or king with every pawn of its own quadrant.
    for (std::size_t q = 0; q < kQ4NumQuadrants; ++q) {
        // Pawns of the quadrant: colour and slot (local rank * 4 + file % 4).
        std::array<std::uint8_t, 16> pawn_colour{};
        std::array<std::uint8_t, 16> pawn_slot{};
        std::size_t pawn_count = 0;
        for (std::size_t pc = 0; pc < 2; ++pc) {
            Bitboard pawns = bb[pc][0] & kQuadMask[q] & kPawnRanks;
            while (pawns != 0) {
                const auto sq = static_cast<unsigned>(std::countr_zero(pawns));
                pawns &= pawns - 1;
                const unsigned rank = sq >> 3U;
                const unsigned local = rank < 4U ? rank - 1U : rank - 4U;
                pawn_colour[pawn_count] = static_cast<std::uint8_t>(pc);
                pawn_slot[pawn_count] = static_cast<std::uint8_t>(local * 4U + (sq & 3U));
                ++pawn_count;
            }
        }
        if (pawn_count == 0) continue;

        for (std::size_t c = 0; c < 2; ++c) {
            for (std::size_t kind = 0; kind < 5; ++kind) {
                Bitboard pieces = bb[c][kind + 1] & kQuadMask[q];
                while (pieces != 0) {
                    const auto sq = static_cast<unsigned>(std::countr_zero(pieces));
                    pieces &= pieces - 1;
                    const std::size_t cell = ((sq >> 3U) & 3U) * 4U + (sq & 3U);
                    for (std::size_t i = 0; i < pawn_count; ++i) {
                        const std::size_t row =
                            ((((q * 5U + kind) * 2U + c) * 2U +
                              static_cast<std::size_t>(pawn_colour[i])) * 16U + cell) * 12U +
                            static_cast<std::size_t>(pawn_slot[i]);
                        out.push(q, kQ4bPairBase + row);
                    }
                }
            }
        }
    }
}

void quad4b_rows(const Position& pos, Color perspective, Quad4bRows& out) noexcept {
    out.clear();
    const bool mirror = king_needs_mirror(perspective, pos.king_square(perspective));
    quad4b_pawn_rows(pos.pieces(Color::White, PieceType::Pawn),
                     pos.pieces(Color::Black, PieceType::Pawn), perspective, mirror, out);
    quad4b_piece_rows(pos, perspective, out);
}

}  // namespace mm::nnue
