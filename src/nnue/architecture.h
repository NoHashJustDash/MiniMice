// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "board/types.h"

namespace mm::nnue {

// Technique: HalfKA-style king-bucketed NNUE with horizontal mirroring, pairwise
// clipped activation, PSQT shortcut, and multi-stack output layers, Chessprogramming wiki.
inline constexpr std::uint32_t kFormatVersionBaseline = 1;
inline constexpr std::size_t kNumKingBuckets = 10;
inline constexpr std::size_t kNumRefreshSlots = kNumKingBuckets * 2;  // bucket * 2 + mirror
inline constexpr std::size_t kPieceSlots = 12;  // own P..K (0..5), opp P..K (6..11)
inline constexpr std::size_t kFeaturesPerBucket = kPieceSlots * 64;   // 768
inline constexpr std::size_t kNumFeatures = kNumKingBuckets * kFeaturesPerBucket;  // 7680

// ---------------------------------------------------------------------------------------------
// Compile-time architecture options (CMake cache variables of the same names, passed to every
// target, including the per-ISA kernel libraries and the trainer, with add_compile_definitions).
// With all three at their defaults the architecture, the evaluation and the .mmnnue file format
// are exactly the original ones (format version 1).
//   MINIMICE_NET_FT_DIM  feature-transformer width per perspective: 1024 (default), 1536, 2048.
//   MINIMICE_NET_THREATS 1 adds threat input features (kNumThreatFeatures extra rows).
//   MINIMICE_NET_ROUTER  1 selects the output stack with a learned router instead of the piece
//                        count (the router reads the same activation bytes as the first layer).
//   MINIMICE_NET_PAWN_PAIRS 1 adds pawn-pair input features (kNumPawnPairFeatures extra rows,
//                        format version 3).
// ---------------------------------------------------------------------------------------------
#ifndef MINIMICE_NET_FT_DIM
#define MINIMICE_NET_FT_DIM 1024
#endif
#ifndef MINIMICE_NET_THREATS
#define MINIMICE_NET_THREATS 0
#endif
#ifndef MINIMICE_NET_ROUTER
#define MINIMICE_NET_ROUTER 0
#endif

inline constexpr std::size_t kFtDim = MINIMICE_NET_FT_DIM;
static_assert(kFtDim == 1024 || kFtDim == 1536 || kFtDim == 2048,
              "MINIMICE_NET_FT_DIM must be 1024, 1536 or 2048");
inline constexpr std::size_t kHalfFtDim = kFtDim / 2;   // per perspective after pairwise mul
inline constexpr std::size_t kActDim = kHalfFtDim * 2;  // combined (stm + nstm), equals kFtDim
// Every SIMD kernel walks the accumulator in blocks of up to 128 int16 lanes (AVX-512: four
// zmm registers) and the pairwise activation in blocks of 64 half-lanes; the sparse first layer
// handles 16 four-byte chunks per step. 1024, 1536 and 2048 all satisfy these.
static_assert(kFtDim % 128 == 0 && kHalfFtDim % 64 == 0 && kActDim % 64 == 0,
              "kernel loop blocking requires kFtDim to be a multiple of 128");

inline constexpr bool kThreatInputs = MINIMICE_NET_THREATS != 0;
inline constexpr bool kRouter = MINIMICE_NET_ROUTER != 0;
inline constexpr std::uint32_t kFormatVersionExtended = 2;

// Threat features (nnue/threat_features.h): (attacker slot * 12 + victim slot) * 64 + square.
inline constexpr std::size_t kNumThreatFeatures = 12 * 12 * 64;
inline constexpr std::size_t kMaxThreatFeatures = 256;

// Pawn-pair features (nnue/pawn_pair_features.h): slot * 48 + pawn square of the anchor pawn.
// Technique: pawn-pair inputs with a pawn-structure cache, own design (docs/NET_V2.md).
#ifndef MINIMICE_NET_PAWN_PAIRS
#define MINIMICE_NET_PAWN_PAIRS 0
#endif
inline constexpr bool kPawnPairs = MINIMICE_NET_PAWN_PAIRS != 0;
inline constexpr std::uint32_t kFormatVersionPawnPairs = 3;

inline constexpr std::size_t kNumPawnPairSlots = 31;
inline constexpr std::size_t kPawnSquares = 48;  // ranks 2..7: (rank - 1) * 8 + file
inline constexpr std::size_t kNumPawnPairFeatures = kNumPawnPairSlots * kPawnSquares;  // 1488
inline constexpr std::size_t kMaxPawnPairFeatures = 128;  // at most 28 + 28 + 64 = 120 active

// Pawn band: the pawn-pair rows feed only the first kPawnBandDim values of each
// perspective's input layer. Their weights outside the band are zero in every net.
inline constexpr std::size_t kPawnBandDim = 256;
static_assert(kPawnBandDim <= kFtDim && kPawnBandDim % 64 == 0,
              "the pawn band must fit in the input layer and be a multiple of 64");

// "Extra" inputs: the rows after the piece rows. Not bucketed, not factorised.
// Order: threat rows (if on), then pawn-pair rows (if on).
inline constexpr bool kExtraInputs = kThreatInputs || kPawnPairs;
inline constexpr std::size_t kPawnPairExtraBase = kThreatInputs ? kNumThreatFeatures : 0;
inline constexpr std::size_t kNumExtraFeatures =
    kPawnPairExtraBase + (kPawnPairs ? kNumPawnPairFeatures : 0);
inline constexpr std::size_t kMaxExtraFeatures =
    (kThreatInputs ? kMaxThreatFeatures : 0) + (kPawnPairs ? kMaxPawnPairFeatures : 0);
inline constexpr std::size_t kPawnPairRowBase = kNumFeatures + kPawnPairExtraBase;
// Rows of the feature transformer and PSQT tables: the piece features, then (threats only) the
// threat features, then (pawn pairs only) the pawn-pair features. Threat feature f is row
// kNumFeatures + f; pawn-pair feature f is row kPawnPairRowBase + f.
inline constexpr std::size_t kNumInputFeatures = kNumFeatures + kNumExtraFeatures;

// ---------------------------------------------------------------------------------------------
// Quad-4 net (MINIMICE_NET_QUAD4 = 1, format version 4). Technique: four-quadrant bands with
// same-quadrant piece-pawn pair inputs, own design (NET_QUAD4_SPEC.md in the planning documents;
// docs/QUAD4_SPEC.md for the engine side).
//
// The input layer of one perspective is still kFtDim = 1024 values, value i pairing with value
// i + 512, so the accumulator, every kernel and the output stacks are unchanged. The 1024 values
// are a 768-value trunk and four 64-value bands, one band per board quadrant:
//     [0, 384)      trunk values 0..383
//     [384, 512)    values 0..31 of band HK, HF, AK, AF (32 each): the "low band block"
//     [512, 896)    trunk values 384..767
//     [896, 1024)   values 32..63 of band HK, HF, AK, AF: the "high band block"
// A piece row (the kNumFeatures rows of ft_weights) feeds the trunk and the band of the quadrant
// its square lies in; its weights in the other three bands are zero in every net. The other
// rows ("aux rows": pawn structure, pawn space, piece freedom, piece-pawn pairs) feed one band
// only, so each is stored as 64 values (Network::q4_weights), not as a full row.
// The constants are defined in every build; only a kQuad4 build uses them at run time.
// ---------------------------------------------------------------------------------------------
#ifndef MINIMICE_NET_QUAD4
#define MINIMICE_NET_QUAD4 0
#endif
inline constexpr bool kQuad4 = MINIMICE_NET_QUAD4 != 0;
inline constexpr std::uint32_t kFormatVersionQuad4 = 4;
static_assert(!kQuad4 || (kFtDim == 1024 && !kThreatInputs && !kRouter && !kPawnPairs),
              "MINIMICE_NET_QUAD4 needs MINIMICE_NET_FT_DIM=1024 and no threats, router or "
              "pawn pairs");

inline constexpr std::size_t kQ4NumQuadrants = 4;  // HK = 0, HF = 1, AK = 2, AF = 3
inline constexpr std::size_t kQ4BandDim = 64;      // values of one band
inline constexpr std::size_t kQ4HalfBand = 32;     // band values per pairing half
inline constexpr std::size_t kQ4BandBlock = kQ4NumQuadrants * kQ4HalfBand;  // 128
inline constexpr std::size_t kQ4TrunkHalf = 384;
inline constexpr std::size_t kQ4BandLo = 384;  // first accumulator index of the low band block
inline constexpr std::size_t kQ4BandHi = 896;  // first accumulator index of the high band block

// Aux rows, numbered from 0 (aux row = band row of the specification - 7680).
inline constexpr std::size_t kQ4StructBase = 0;      // 672 pawn-structure rows
inline constexpr std::size_t kQ4SpaceBase = 672;     // 192 pawn-space rows
inline constexpr std::size_t kQ4FreeBase = 864;      // 192 piece-freedom rows
inline constexpr std::size_t kQ4PairBase = 1056;     // 15,360 piece-pawn pair rows
inline constexpr std::size_t kQ4AuxRows = 16416;
// Capacity of one quadrant's aux row list. A quadrant has 16 squares; with p pawns in it there
// are at most 7p structure rows, p(16 - p) pair rows, 16 space rows and 16 - p freedom rows:
// at most 153 rows, for any placement of one piece per square.
inline constexpr std::size_t kQ4MaxRowsPerQuadrant = 192;

// Quadrant of a square in the perspective's own orientation (own pawns move up, own king on
// files a-d): 2 * (rank >= 5th) + (file >= e).
[[nodiscard]] constexpr std::size_t quad4_quadrant(Square view_sq) noexcept {
    assert(view_sq < 64);
    return ((view_sq >> 5U) & 1U) * 2U + ((view_sq >> 2U) & 1U);
}

// Accumulator index of trunk value j (0..767) and of value k (0..63) of the band of quadrant q.
[[nodiscard]] constexpr std::size_t quad4_trunk_slot(std::size_t j) noexcept {
    assert(j < 2 * kQ4TrunkHalf);
    return j < kQ4TrunkHalf ? j : 512U + (j - kQ4TrunkHalf);
}
[[nodiscard]] constexpr std::size_t quad4_band_slot(std::size_t q, std::size_t k) noexcept {
    assert(q < kQ4NumQuadrants && k < kQ4BandDim);
    return k < kQ4HalfBand ? kQ4BandLo + q * kQ4HalfBand + k
                           : kQ4BandHi + q * kQ4HalfBand + (k - kQ4HalfBand);
}

// The quadrant whose band an aux row writes to (it is fixed by the row's index).
[[nodiscard]] constexpr std::size_t quad4_aux_row_quadrant(std::size_t aux_row) noexcept {
    assert(aux_row < kQ4AuxRows);
    if (aux_row < kQ4SpaceBase) {
        return quad4_quadrant(static_cast<Square>((aux_row / 7U) % 48U + 8U));
    }
    if (aux_row < kQ4FreeBase) {
        return quad4_quadrant(static_cast<Square>((aux_row - kQ4SpaceBase) / 3U));
    }
    if (aux_row < kQ4PairBase) return ((aux_row - kQ4FreeBase) / 6U) % 4U;
    return (aux_row - kQ4PairBase) / 3840U;
}

// ---------------------------------------------------------------------------------------------
// Quad-4b net (MINIMICE_NET_QUAD4B = 1 with MINIMICE_NET_QUAD4 = 0, format version 5).
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md). Same input-layer layout as Quad-4 (the quad4_* slot functions
// above apply), with three differences:
//   - the piece rows (ft_weights) feed the TRUNK only: kFtRowStride = 768 values per row, which
//     the update kernels map to accumulator spans [0, 384) and [512, 896) (kFtSpans);
//   - every band value comes from int8 "band rows" (Network::q4b_weights, 64 values each, no
//     PSQT): one per piece (not king-bucketed), pawn structure, pawn space, quadrant-local piece
//     freedom and piece-pawn pairs. The bands are not kept incrementally: they are written into
//     the accumulator's band slots at every evaluation, from two caches;
//   - the PSQT shortcut comes from the piece rows only (psqt_weights).
// ---------------------------------------------------------------------------------------------
#ifndef MINIMICE_NET_QUAD4B
#define MINIMICE_NET_QUAD4B 0
#endif
inline constexpr bool kQuad4b = MINIMICE_NET_QUAD4B != 0;
inline constexpr std::uint32_t kFormatVersionQuad4b = 5;
static_assert(!kQuad4b || (kFtDim == 1024 && !kThreatInputs && !kRouter && !kPawnPairs && !kQuad4),
              "MINIMICE_NET_QUAD4B needs MINIMICE_NET_FT_DIM=1024, MINIMICE_NET_QUAD4=0 and no "
              "threats, router or pawn pairs");

// Band rows, numbered from 0. Squares are view squares (orient_square, then ^ 7 when the
// perspective's king needs the mirror); colour 0 = the perspective's own side.
inline constexpr std::size_t kQ4bPieceBase = 0;     // 768: colour * 384 + type * 64 + square
inline constexpr std::size_t kQ4bStructBase = 768;  // 672: (colour * 48 + square - 8) * 7 + role
inline constexpr std::size_t kQ4bSpaceBase = 1440;  // 192: square * 3 + state
inline constexpr std::size_t kQ4bFreeBase = 1632;   // 192: ((kind * 2 + colour) * 4 + quadrant) * 6 + bucket
inline constexpr std::size_t kQ4bPairBase = 1824;   // 15,360: as kQ4PairBase
inline constexpr std::size_t kQ4bRows = 17184;
// Capacity of one quadrant's band-row list: 16 piece rows plus at most 153 others (see
// kQ4MaxRowsPerQuadrant), rounded up.
inline constexpr std::size_t kQ4bMaxRowsPerQuadrant = 192;

// The quadrant whose band a band row writes to (fixed by the row's index).
[[nodiscard]] constexpr std::size_t quad4b_row_quadrant(std::size_t row) noexcept {
    assert(row < kQ4bRows);
    if (row < kQ4bStructBase) return quad4_quadrant(static_cast<Square>(row % 64U));
    if (row < kQ4bSpaceBase) {
        return quad4_quadrant(static_cast<Square>(((row - kQ4bStructBase) / 7U) % 48U + 8U));
    }
    if (row < kQ4bFreeBase) return quad4_quadrant(static_cast<Square>((row - kQ4bSpaceBase) / 3U));
    if (row < kQ4bPairBase) return ((row - kQ4bFreeBase) / 6U) % 4U;
    return (row - kQ4bPairBase) / 3840U;
}

// Piece-row storage and the accumulator spans the update kernels touch. Every other build: one
// span, the whole row. Quad-4b: rows of 768 values; row values [0, 384) go to accumulator
// [0, 384) and row values [384, 768) to accumulator [512, 896) (quad4_trunk_slot). Every span
// length is a multiple of 128 (the kernels' block size); every span offset is 64-byte aligned.
struct FtSpan {
    std::size_t acc_offset;
    std::size_t row_offset;
    std::size_t length;
};
inline constexpr std::size_t kFtRowStride = kQuad4b ? 2 * kQ4TrunkHalf : kFtDim;
inline constexpr std::size_t kFtNumSpans = kQuad4b ? 2 : 1;
inline constexpr std::array<FtSpan, 2> kFtSpans =
    kQuad4b ? std::array<FtSpan, 2>{FtSpan{0, 0, kQ4TrunkHalf},
                                    FtSpan{512, kQ4TrunkHalf, kQ4TrunkHalf}}
            : std::array<FtSpan, 2>{FtSpan{0, 0, kFtDim}, FtSpan{0, 0, 0}};
static_assert(kFtSpans[0].length % 128 == 0 && kFtSpans[1].length % 128 == 0 &&
                  kFtSpans[1].acc_offset % 32 == 0 && kFtSpans[1].row_offset % 32 == 0,
              "spans must be whole kernel blocks on 64-byte boundaries");

inline constexpr std::size_t kNumStacks = 8;
inline constexpr std::size_t kL1Dim = 16;
inline constexpr std::size_t kL2Dim = 32;

// Quantization constants:
//   FT accumulator in int16 with QA = 255.
//   Pairwise activation: (clamp(a0, 0, 255) * clamp(a1, 0, 255)) >> 9 in [0, 127].
//   Because u in [0, 127] and int8 weights w in [-127, 127], 2 * 127 * 127 = 32258 < 32767,
//   so int16 pairwise dot products (_mm256_maddubs_epi16 / _mm512_maddubs_epi16) never saturate
//   and match int32 VNNI / scalar accumulation bit for bit.
inline constexpr std::int16_t kQa = 255;
inline constexpr int kActShift = 9;
inline constexpr std::int32_t kActMax = 127;
inline constexpr int kWeightShift = 6;  // QB = 64
inline constexpr std::int32_t kQb = 64;
inline constexpr std::int32_t kOutputScale = 400;
inline constexpr std::int32_t kPsqtScale = 64;

// Half-board (files 0..3 x ranks 0..7) mapping to 10 king buckets.
inline constexpr std::array<std::uint8_t, 32> kKingBucketMap = {
    0, 1, 2, 3,  // rank 0 (home rank): files a, b, c, d
    4, 4, 5, 5,  // rank 1: flank vs center
    6, 6, 7, 7,  // rank 2
    6, 6, 7, 7,  // rank 3
    8, 8, 9, 9,  // rank 4
    8, 8, 9, 9,  // rank 5
    8, 8, 9, 9,  // rank 6
    8, 8, 9, 9,  // rank 7
};

[[nodiscard]] constexpr Square orient_square(Color perspective, Square sq) noexcept {
    assert(sq < 64);
    return perspective == Color::White ? sq : static_cast<Square>(sq ^ 56U);
}

[[nodiscard]] constexpr bool king_needs_mirror(Color perspective, Square king_sq) noexcept {
    return file_of(orient_square(perspective, king_sq)) >= 4;
}

[[nodiscard]] constexpr std::size_t king_bucket(Color perspective, Square king_sq) noexcept {
    const Square oriented = orient_square(perspective, king_sq);
    const int f = file_of(oriented);
    const int mirrored_file = f >= 4 ? (7 - f) : f;
    const int r = rank_of(oriented);
    return kKingBucketMap[static_cast<std::size_t>(r * 4 + mirrored_file)];
}

[[nodiscard]] constexpr std::size_t refresh_slot(Color perspective, Square king_sq) noexcept {
    return king_bucket(perspective, king_sq) * 2U +
           (king_needs_mirror(perspective, king_sq) ? 1U : 0U);
}

[[nodiscard]] constexpr std::size_t shared_feature_index(Color perspective, Square king_sq,
                                                         Color piece_color, PieceType piece_type,
                                                         Square piece_sq) noexcept {
    assert(index(piece_type) < 6 && piece_sq < 64);
    Square psq = orient_square(perspective, piece_sq);
    if (king_needs_mirror(perspective, king_sq)) {
        psq = static_cast<Square>(psq ^ 7U);
    }
    const std::size_t slot = (piece_color == perspective ? 0U : 6U) + index(piece_type);
    return slot * 64U + psq;
}

[[nodiscard]] constexpr std::size_t feature_index(Color perspective, Square king_sq,
                                                  Color piece_color, PieceType piece_type,
                                                  Square piece_sq) noexcept {
    return king_bucket(perspective, king_sq) * kFeaturesPerBucket +
           shared_feature_index(perspective, king_sq, piece_color, piece_type, piece_sq);
}

// Baseline piece-count stack selector: maps 2..32 total pieces evenly into stacks 0..7.
[[nodiscard]] constexpr std::size_t piece_count_stack(int total_pieces) noexcept {
    assert(total_pieces >= 2 && total_pieces <= 32);
    return static_cast<std::size_t>((total_pieces - 1) / 4);
}

}  // namespace mm::nnue
