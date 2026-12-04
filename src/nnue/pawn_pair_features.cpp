// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/pawn_pair_features.h"

#include <bit>

namespace mm::nnue {

namespace {

using SlotTable = std::array<PawnPairSlot, kNumPawnPairSlots>;

constexpr PawnPairSlot make_slot(PawnSide anchor, PawnSide partner, int df, int dr) noexcept {
    return PawnPairSlot{anchor, partner, static_cast<std::int8_t>(df),
                        static_cast<std::int8_t>(dr)};
}

constexpr SlotTable build_slot_table() noexcept {
    SlotTable t{};
    std::size_t n = 0;
    // Own-own: side by side, support, doubled.
    t[n++] = make_slot(PawnSide::Own, PawnSide::Own, +1, 0);
    t[n++] = make_slot(PawnSide::Own, PawnSide::Own, -1, +1);
    t[n++] = make_slot(PawnSide::Own, PawnSide::Own, +1, +1);
    for (int dr = 1; dr <= 5; ++dr) {
        t[n++] = make_slot(PawnSide::Own, PawnSide::Own, 0, dr);
    }
    // Enemy-enemy: the own-own slots flipped top to bottom.
    t[n++] = make_slot(PawnSide::Enemy, PawnSide::Enemy, +1, 0);
    t[n++] = make_slot(PawnSide::Enemy, PawnSide::Enemy, -1, -1);
    t[n++] = make_slot(PawnSide::Enemy, PawnSide::Enemy, +1, -1);
    for (int dr = 1; dr <= 5; ++dr) {
        t[n++] = make_slot(PawnSide::Enemy, PawnSide::Enemy, 0, -dr);
    }
    // Own-enemy: slot 16 + (df + 1) * 5 + (dr - 1).
    for (int df = -1; df <= 1; ++df) {
        for (int dr = 1; dr <= 5; ++dr) {
            t[n++] = make_slot(PawnSide::Own, PawnSide::Enemy, df, dr);
        }
    }
    return t;
}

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

// Ranks 2..7 (squares 8..55): the only squares that can hold an anchor pawn.
constexpr Bitboard kAnchorSquares = 0x00FFFFFFFFFFFF00ULL;
constexpr Bitboard kFileA = 0x0101010101010101ULL;
constexpr Bitboard kFileH = 0x8080808080808080ULL;

}  // namespace

const SlotTable kPawnPairSlotTable = build_slot_table();

void compute_pawn_pair_masks(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                             bool mirror, PawnPairMasks& out) noexcept {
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

    // The partner of anchor square a stands on a + shift, shift = dr * 8 + df. So the anchors
    // that have their partner are the anchor pawns ANDed with the partner pawns moved back by
    // shift. An anchor on the edge file cannot have a partner beyond it: without the file mask
    // the shift would wrap to the other edge of the next rank. A partner off the top or the
    // bottom is shifted out of the 64 bits by itself.
    for (std::size_t s = 0; s < kNumPawnPairSlots; ++s) {
        const PawnPairSlot& slot = kPawnPairSlotTable[s];
        const Bitboard partners = slot.partner == PawnSide::Own ? own : enemy;
        Bitboard anchors = (slot.anchor == PawnSide::Own ? own : enemy) & kAnchorSquares;
        if (slot.df > 0) {
            anchors &= ~kFileH;
        } else if (slot.df < 0) {
            anchors &= ~kFileA;
        }
        const int shift = slot.dr * 8 + slot.df;
        const Bitboard partner_at_anchor = shift >= 0 ? partners >> static_cast<unsigned>(shift)
                                                      : partners << static_cast<unsigned>(-shift);
        out.slot[s] = anchors & partner_at_anchor;
    }
}

void compute_pawn_pair_features(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                                bool mirror, PawnPairList& out) noexcept {
    PawnPairMasks masks;
    compute_pawn_pair_masks(white_pawns, black_pawns, perspective, mirror, masks);

    std::size_t n = 0;
    // Slots outside and anchor squares ascending inside give an ascending list with no sort.
    for (std::size_t s = 0; s < kNumPawnPairSlots; ++s) {
        Bitboard anchors = masks.slot[s];
        while (anchors != 0) {
            const auto sq = static_cast<std::size_t>(std::countr_zero(anchors));
            anchors &= anchors - 1;
            // A legal position has at most 120 pairs. A position with more than eight pawns a
            // side (possible in a hand-written FEN) could exceed the list: stop instead of
            // writing past it.
            if (n >= kMaxPawnPairFeatures) {
                out.size = n;
                return;
            }
            out.idx[n++] = static_cast<std::uint16_t>(s * kPawnSquares + (sq - 8));
        }
    }
    out.size = n;
}

void compute_pawn_pair_features(const Position& pos, Color perspective,
                                PawnPairList& out) noexcept {
    const bool mirror = king_needs_mirror(perspective, pos.king_square(perspective));
    compute_pawn_pair_features(pos.pieces(Color::White, PieceType::Pawn),
                               pos.pieces(Color::Black, PieceType::Pawn), perspective, mirror,
                               out);
}

}  // namespace mm::nnue
