// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "board/position.h"
#include "board/types.h"
#include "util/result.h"
#include "util/sha256.h"

namespace mm::nnue {

// Technique: a second, much smaller net for clearly lopsided positions (public engine
// descriptions of dual nets). The large net stays for balanced positions.
//
// Architecture (MiniMice's own, fixed):
//   inputs   768 = piece slot (0..5 own P..K, 6..11 opponent P..K, relative to the perspective)
//                  * 64 + square oriented to the perspective (rank flip for Black).
//                  No king buckets, no mirroring.
//   FT       768 -> 128 int16 per perspective, plus a 128-entry int16 bias.
//   act      clipped ReLU to [0, QA], QA = 255.
//   output   raw = sum_j clip(acc_stm[j]) * w_out[j] + sum_j clip(acc_nstm[j]) * w_out[128 + j]
//                  + out_bias                           (int32, scale QA * QB)
//            cp  = raw * 400 / (QA * QB), QB = 64, in int64, division truncating toward zero.
//   There is no squared activation, so the output stage needs no extra division by QA.
// Float meaning: weights float, acc = bias + sum of rows (1.0 == QA), h = clamp(acc, 0, 1),
// y = out_bias + dot(h, w_out), cp = 400 * y; stored ft = round(w * QA), w_out = round(w * QB),
// out_bias = round(b * QA * QB).
//
// Overflow safety (enforced at load): |ft weight|, |ft bias| <= kSmallFtLimit so that the int16
// accumulator (at most 32 pieces + bias) never overflows; |w_out| <= kSmallOutLimit and
// |out_bias| <= kSmallBiasLimit so that the int32 sum never overflows.
inline constexpr std::size_t kSmallInputs = 768;
inline constexpr std::size_t kSmallHidden = 128;
inline constexpr std::int32_t kSmallQa = 255;
inline constexpr std::int32_t kSmallQb = 64;
inline constexpr std::int32_t kSmallOutputScale = 400;
inline constexpr std::uint32_t kSmallFormatVersion = 1;
inline constexpr std::int32_t kSmallFtLimit = 960;
inline constexpr std::int32_t kSmallOutLimit = 2047;
inline constexpr std::int32_t kSmallBiasLimit = 1 << 28;
inline constexpr std::size_t kSmallMaxPieces = 32;

// Feature index of one piece for one perspective.
[[nodiscard]] constexpr std::size_t small_feature_index(Color perspective, Color piece_color,
                                                        PieceType piece_type,
                                                        Square piece_sq) noexcept {
    const std::size_t slot = (piece_color == perspective ? 0U : 6U) + index(piece_type);
    const Square oriented =
        perspective == Color::White ? piece_sq : static_cast<Square>(piece_sq ^ 56U);
    return slot * 64U + oriented;
}

// Material imbalance in pawns: |sum(P=1, N=B=3, R=5, Q=9) white - same for black|.
[[nodiscard]] inline int small_net_material_imbalance(const Position& pos) noexcept {
    const auto value = [&](Color c) {
        return std::popcount(pos.pieces(c, PieceType::Pawn)) +
               3 * std::popcount(pos.pieces(c, PieceType::Knight)) +
               3 * std::popcount(pos.pieces(c, PieceType::Bishop)) +
               5 * std::popcount(pos.pieces(c, PieceType::Rook)) +
               9 * std::popcount(pos.pieces(c, PieceType::Queen));
    };
    const int diff = value(Color::White) - value(Color::Black);
    return diff < 0 ? -diff : diff;
}

struct SmallNet {
    // [kSmallInputs][kSmallHidden] row-major.
    std::vector<std::int16_t> ft_weights;
    std::array<std::int16_t, kSmallHidden> ft_bias{};
    // [0..127] multiplies the side to move's activations, [128..255] the other side's.
    std::array<std::int16_t, 2 * kSmallHidden> out_weights{};
    std::int32_t out_bias = 0;
    util::Sha256Digest payload_sha256{};

    SmallNet();

    // Evaluation in centipawns from the side to move's point of view, computed from scratch.
    // `us` / `them` are the feature indices of all pieces for the side to move's and the other
    // side's perspective (each list holds every piece once, at most 32 entries).
    [[nodiscard]] int evaluate_features(std::span<const std::uint16_t> us,
                                        std::span<const std::uint16_t> them) const noexcept;
    // Same for a position.
    [[nodiscard]] int evaluate(const Position& pos) const noexcept;

    [[nodiscard]] static Result<std::shared_ptr<const SmallNet>> load_from_bytes(
        std::span<const std::uint8_t> bytes);
    [[nodiscard]] static Result<std::shared_ptr<const SmallNet>> load_from_file(
        const std::string& path);

    // A complete .mmsmall file image (header, SHA-256 of the payload, payload).
    [[nodiscard]] std::vector<std::uint8_t> serialize() const;
    [[nodiscard]] Result<void> save_to_file(const std::string& path) const;

    // True when all weights obey the overflow limits above (checked on load and before export).
    [[nodiscard]] bool within_limits() const noexcept;
};

}  // namespace mm::nnue
