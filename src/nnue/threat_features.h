// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"

namespace mm::nnue {

// Threat features (MiniMice's own definition).
// For every piece A on the board (any colour, kings included) and every square attacked by A
// that holds a piece V (any colour, kings included; defended own pieces count), one feature:
//   index = (slot(A) * 12 + slot(V)) * 64 + oriented(square of V)
// slot(): own pawn..king = 0..5, opponent pawn..king = 6..11 (same as kPieceSlots features).
// oriented(): orient_square() for the perspective, then the horizontal mirror (^7) when
// king_needs_mirror(perspective, perspective king square).
// Attacks: pawns hit their two capture squares, knights/kings their usual squares, sliders use
// the full board occupancy (first blocker included, no x-rays).
// Indices are in [0, kNumThreatFeatures); lists are sorted ascending
// and form a multiset: two attackers of the same slot that hit the same victim give the same
// index twice.
// Technique: threat-input NNUE features, public engine descriptions.
struct ThreatFeatureList {
    std::array<std::uint16_t, kMaxThreatFeatures> idx{};
    std::size_t size = 0;
};

void compute_threat_features(const Position& pos, Color perspective,
                             ThreatFeatureList& out) noexcept;

// piece_bbs[absolute colour][P,N,B,R,Q,K]
void compute_threat_features(const std::array<std::array<Bitboard, 6>, 2>& piece_bbs,
                             Color perspective, Square perspective_king_sq,
                             ThreatFeatureList& out) noexcept;

// Linear merge of two sorted lists: added = after \ before, removed = before \ after.
void diff_threat_features(const ThreatFeatureList& before, const ThreatFeatureList& after,
                          ThreatFeatureList& added, ThreatFeatureList& removed) noexcept;

}  // namespace mm::nnue
