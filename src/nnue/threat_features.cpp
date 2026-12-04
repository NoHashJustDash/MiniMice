// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/threat_features.h"

#include <bit>
#include <cassert>

#include "board/attacks.h"

namespace mm::nnue {

void compute_threat_features(const std::array<std::array<Bitboard, 6>, 2>& piece_bbs,
                             Color perspective, Square perspective_king_sq,
                             ThreatFeatureList& out) noexcept {
    // Per-square victim slot (0xFF = empty).
    std::array<std::uint8_t, 64> slot_at;
    slot_at.fill(0xFF);
    Bitboard occ = 0;
    for (std::size_t c = 0; c < 2; ++c) {
        const std::uint8_t base = (c == index(perspective)) ? 0 : 6;
        for (std::size_t t = 0; t < 6; ++t) {
            Bitboard bb = piece_bbs[c][t];
            occ |= bb;
            while (bb) {
                const auto sq = static_cast<Square>(std::countr_zero(bb));
                bb &= bb - 1;
                slot_at[sq] = static_cast<std::uint8_t>(base + t);
            }
        }
    }

    // Orientation XOR mask: rank flip for Black, file flip when the king needs mirroring.
    const unsigned flip = (perspective == Color::White ? 0U : 56U) ^
                          (king_needs_mirror(perspective, perspective_king_sq) ? 7U : 0U);

    std::size_t n = 0;
    for (std::size_t c = 0; c < 2; ++c) {
        const Color color = static_cast<Color>(c);
        const std::size_t base = (c == index(perspective)) ? 0 : 6;
        for (std::size_t t = 0; t < 6; ++t) {
            Bitboard bb = piece_bbs[c][t];
            const std::size_t a_slot = base + t;
            while (bb) {
                const auto from = static_cast<Square>(std::countr_zero(bb));
                bb &= bb - 1;
                Bitboard att;
                switch (t) {
                    case 0: att = attacks::pawn(color, from); break;
                    case 1: att = attacks::knight(from); break;
                    case 2: att = attacks::bishop(from, occ); break;
                    case 3: att = attacks::rook(from, occ); break;
                    case 4: att = attacks::queen(from, occ); break;
                    default: att = attacks::king(from); break;
                }
                att &= occ;
                assert(std::popcount(att) <= 8);
                while (att) {
                    const auto to = static_cast<Square>(std::countr_zero(att));
                    att &= att - 1;
                    assert(n < kMaxThreatFeatures);
                    out.idx[n++] = static_cast<std::uint16_t>(
                        (a_slot * 12U + slot_at[to]) * 64U + (static_cast<unsigned>(to) ^ flip));
                }
            }
        }
    }

    // Insertion sort (n is small, <= 256).
    for (std::size_t i = 1; i < n; ++i) {
        const std::uint16_t v = out.idx[i];
        std::size_t j = i;
        while (j > 0 && out.idx[j - 1] > v) {
            out.idx[j] = out.idx[j - 1];
            --j;
        }
        out.idx[j] = v;
    }
    out.size = n;
}

void compute_threat_features(const Position& pos, Color perspective,
                             ThreatFeatureList& out) noexcept {
    std::array<std::array<Bitboard, 6>, 2> bbs{};
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t t = 0; t < 6; ++t) {
            bbs[c][t] = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(t));
        }
    }
    compute_threat_features(bbs, perspective, pos.king_square(perspective), out);
}

void diff_threat_features(const ThreatFeatureList& before, const ThreatFeatureList& after,
                          ThreatFeatureList& added, ThreatFeatureList& removed) noexcept {
    added.size = 0;
    removed.size = 0;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < before.size && j < after.size) {
        const std::uint16_t a = before.idx[i];
        const std::uint16_t b = after.idx[j];
        if (a == b) {
            ++i;
            ++j;
        } else if (a < b) {
            removed.idx[removed.size++] = a;
            ++i;
        } else {
            added.idx[added.size++] = b;
            ++j;
        }
    }
    while (i < before.size) removed.idx[removed.size++] = before.idx[i++];
    while (j < after.size) added.idx[added.size++] = after.idx[j++];
}

}  // namespace mm::nnue
