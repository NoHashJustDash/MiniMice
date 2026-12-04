// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/pawn_pair_features.h"
#include "nnue/threat_features.h"

namespace mm::data {

// Capacity of the per-perspective extra feature lists (threat and pawn-pair inputs) in
// DecodedFeatures. Zero when the build has neither, so the default build keeps the original
// (small) DecodedFeatures layout.
inline constexpr std::size_t kExtraSlots = nnue::kMaxExtraFeatures;

inline constexpr std::array<char, 8> kDataMagic = {'M', 'M', 'D', 'A', 'T', 'A', '\0', '\0'};
inline constexpr std::uint32_t kDataVersion = 1;
inline constexpr std::int16_t kBt4QScale = 32000;
inline constexpr std::uint16_t kBt4ProbScale = 65000;

struct DatasetHeader {
    std::array<char, 8> magic = kDataMagic;
    std::uint32_t version = kDataVersion;
    std::uint32_t record_size = 32;
    std::uint64_t count = 0;
    std::uint64_t reserved = 0;
};
static_assert(sizeof(DatasetHeader) == 32);

// Compact 32-byte binary training record.
// Board is stored in absolute White/Black orientation (a1=0..h8=63).
// Piece nibbles for occupied squares in ascending bit-index order:
//   0..5  = White P, N, B, R, Q, K
//   6..11 = Black P, N, B, R, Q, K
struct PackedPosition {
    std::uint64_t occupancy = 0;
    std::array<std::uint8_t, 16> pieces{};
    std::uint8_t stm = 0;          // 0 = White, 1 = Black
    std::uint8_t game_result = 1;  // STM perspective: 0 = loss, 1 = draw, 2 = win
    std::int16_t bt4_q = 0;        // round((W - L) * 32000), STM perspective
    std::uint16_t bt4_w = 0;       // round(W * 65000), STM perspective
    std::uint16_t bt4_d = 0;       // round(D * 65000), STM perspective

    [[nodiscard]] float bt4_expected_score() const noexcept {
        // W + 0.5 * D = 0.5 * (1 + (W - L))
        const float q = static_cast<float>(bt4_q) / static_cast<float>(kBt4QScale);
        return std::clamp(0.5f * (1.0f + q), 0.0f, 1.0f);
    }

    [[nodiscard]] float game_score() const noexcept {
        return static_cast<float>(game_result) * 0.5f;
    }

    [[nodiscard]] float blended_target(float bt4_weight) const noexcept {
        return bt4_weight * bt4_expected_score() + (1.0f - bt4_weight) * game_score();
    }
};
static_assert(sizeof(PackedPosition) == 32);

struct DecodedFeatures {
    std::array<std::uint16_t, 32> stm_bucket{};
    std::array<std::uint16_t, 32> stm_shared{};
    std::array<std::uint16_t, 32> nstm_bucket{};
    std::array<std::uint16_t, 32> nstm_shared{};
    std::uint8_t count = 0;
    std::uint8_t stack = 0;
    // Extra feature indices per perspective (stm = side to move); filled only when
    // nnue::kExtraInputs. Extra feature x is net row kNumFeatures + x: the threat features come
    // first, then the pawn-pair features (kPawnPairExtraBase + f). Capacity is
    // nnue::kMaxExtraFeatures (0 in a build with neither).
    std::array<std::uint16_t, kExtraSlots> stm_extra{};
    std::array<std::uint16_t, kExtraSlots> nstm_extra{};
    std::uint16_t stm_extra_count = 0;
    std::uint16_t nstm_extra_count = 0;
};

[[nodiscard]] inline PackedPosition pack_bitboards(
    const std::array<std::array<Bitboard, 6>, 2>& piece_bbs, Color stm, std::uint8_t game_result,
    float bt4_w, float bt4_d, float bt4_l) noexcept {
    PackedPosition out{};
    out.stm = static_cast<std::uint8_t>(index(stm));
    out.game_result = game_result;

    const float w = std::clamp(bt4_w, 0.0f, 1.0f);
    const float d = std::clamp(bt4_d, 0.0f, 1.0f);
    const float l = std::clamp(bt4_l, 0.0f, 1.0f);
    const float q = std::clamp(w - l, -1.0f, 1.0f);
    out.bt4_q = static_cast<std::int16_t>(std::lround(q * static_cast<float>(kBt4QScale)));
    out.bt4_w = static_cast<std::uint16_t>(std::lround(w * static_cast<float>(kBt4ProbScale)));
    out.bt4_d = static_cast<std::uint16_t>(std::lround(d * static_cast<float>(kBt4ProbScale)));

    std::array<std::uint8_t, 64> sq_piece{};
    sq_piece.fill(0xffU);
    Bitboard occ = 0;
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t pt = 0; pt < 6; ++pt) {
            Bitboard bb = piece_bbs[c][pt];
            occ |= bb;
            const auto code = static_cast<std::uint8_t>(c * 6U + pt);
            while (bb != 0) {
                const auto sq = static_cast<Square>(std::countr_zero(bb));
                bb &= bb - 1;
                sq_piece[sq] = code;
            }
        }
    }

    out.occupancy = occ;
    std::size_t idx = 0;
    Bitboard rem = occ;
    while (rem != 0 && idx < 32) {
        const auto sq = static_cast<Square>(std::countr_zero(rem));
        rem &= rem - 1;
        const std::uint8_t nibble = sq_piece[sq] & 0x0fU;
        if ((idx & 1U) == 0U) {
            out.pieces[idx >> 1U] = nibble;
        } else {
            out.pieces[idx >> 1U] |= static_cast<std::uint8_t>(nibble << 4U);
        }
        ++idx;
    }
    return out;
}

[[nodiscard]] inline DecodedFeatures decode_features(const PackedPosition& pos) noexcept {
    DecodedFeatures out{};
    const Color stm = pos.stm == 0 ? Color::White : Color::Black;
    const Color nstm = opposite(stm);

    std::array<Square, 32> squares{};
    std::array<Color, 32> colors{};
    std::array<PieceType, 32> types{};
    Square white_king = kNoSquare;
    Square black_king = kNoSquare;

    Bitboard rem = pos.occupancy;
    std::size_t n = 0;
    while (rem != 0 && n < 32) {
        const auto sq = static_cast<Square>(std::countr_zero(rem));
        rem &= rem - 1;
        const std::uint8_t packed_byte = pos.pieces[n >> 1U];
        const std::uint8_t code =
            ((n & 1U) == 0U) ? (packed_byte & 0x0fU) : static_cast<std::uint8_t>(packed_byte >> 4U);
        const Color c = code < 6 ? Color::White : Color::Black;
        const auto pt = static_cast<PieceType>(code < 6 ? code : code - 6);
        squares[n] = sq;
        colors[n] = c;
        types[n] = pt;
        if (pt == PieceType::King) {
            if (c == Color::White)
                white_king = sq;
            else
                black_king = sq;
        }
        ++n;
    }

    assert(white_king < 64 && black_king < 64 && n >= 2 && n <= 32);
    const Square stm_king = stm == Color::White ? white_king : black_king;
    const Square nstm_king = nstm == Color::White ? white_king : black_king;

    out.count = static_cast<std::uint8_t>(n);
    out.stack = static_cast<std::uint8_t>(nnue::piece_count_stack(static_cast<int>(n)));
    for (std::size_t i = 0; i < n; ++i) {
        out.stm_bucket[i] = static_cast<std::uint16_t>(
            nnue::feature_index(stm, stm_king, colors[i], types[i], squares[i]));
        out.stm_shared[i] = static_cast<std::uint16_t>(
            nnue::shared_feature_index(stm, stm_king, colors[i], types[i], squares[i]));
        out.nstm_bucket[i] = static_cast<std::uint16_t>(
            nnue::feature_index(nstm, nstm_king, colors[i], types[i], squares[i]));
        out.nstm_shared[i] = static_cast<std::uint16_t>(
            nnue::shared_feature_index(nstm, nstm_king, colors[i], types[i], squares[i]));
    }

    if constexpr (nnue::kExtraInputs) {
        std::array<std::array<Bitboard, 6>, 2> piece_bbs{};
        for (std::size_t i = 0; i < n; ++i) {
            piece_bbs[index(colors[i])][index(types[i])] |= bit(squares[i]);
        }
        // Extra list of one perspective: the threat features first (when on), then the pawn-pair
        // features as kPawnPairExtraBase + f (when on). Both are ascending, so the list is too.
        // Default capture: in a build with neither input kind the body does not use piece_bbs,
        // and an explicit capture would be an unused-capture warning there.
        const auto fill = [&](Color perspective, Square king_sq,
                              std::array<std::uint16_t, kExtraSlots>& dst,
                              std::uint16_t& dst_count) noexcept {
            std::size_t m = 0;
            if constexpr (nnue::kThreatInputs) {
                nnue::ThreatFeatureList list{};
                nnue::compute_threat_features(piece_bbs, perspective, king_sq, list);
                m = std::min<std::size_t>(list.size, nnue::kMaxThreatFeatures);
                for (std::size_t k = 0; k < m; ++k) dst[k] = list.idx[k];
            }
            if constexpr (nnue::kPawnPairs) {
                nnue::PawnPairList pairs{};
                nnue::compute_pawn_pair_features(
                    piece_bbs[index(Color::White)][index(PieceType::Pawn)],
                    piece_bbs[index(Color::Black)][index(PieceType::Pawn)], perspective,
                    nnue::king_needs_mirror(perspective, king_sq), pairs);
                // "m == kExtraSlots", not "m < kExtraSlots": in a build without extra inputs the
                // capacity is 0 and nvcc reports "<" as a pointless unsigned comparison.
                for (std::size_t k = 0; k < pairs.size; ++k) {
                    if (m == kExtraSlots) break;
                    dst[m++] = static_cast<std::uint16_t>(nnue::kPawnPairExtraBase + pairs.idx[k]);
                }
            }
            dst_count = static_cast<std::uint16_t>(m);
        };
        fill(stm, stm_king, out.stm_extra, out.stm_extra_count);
        fill(nstm, nstm_king, out.nstm_extra, out.nstm_extra_count);
    }
    return out;
}

}  // namespace mm::data
