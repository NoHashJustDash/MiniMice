// SPDX-License-Identifier: AGPL-3.0-or-later
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

#include "nnue/kernels.h"

namespace mm::nnue {
namespace {

// 16 int16 lanes per ymm register; the accumulator kernels process four registers (64 lanes)
// per loop iteration so the loads of the four lanes are independent.
constexpr std::size_t kLanes = 16;
constexpr std::size_t kStep = 4 * kLanes;
static_assert(kFtDim % kStep == 0);

__m256i load_lane(const std::int16_t* ptr) noexcept {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr));
}

void store_lane(std::int16_t* ptr, __m256i value) noexcept {
    _mm256_store_si256(reinterpret_cast<__m256i*>(ptr), value);
}

// Feature-transformer spans (kFtSpans, architecture.h): the update kernels walk the kStep-lane
// blocks of every span, accumulator index a = acc_offset + i and row index r = row_offset + i,
// and never touch an accumulator lane outside the spans. The span is a compile-time constant in
// each instantiation, so a build with one span (every build but Quad-4b: {0, 0, kFtDim}, a == r)
// compiles to the single loop over the whole row it always was.
static_assert(kFtSpans[0].length % kStep == 0 && kFtSpans[1].length % kStep == 0,
              "every span is whole kernel blocks");

template <std::size_t S, class Block>
void for_span_blocks(const Block& block) noexcept {
    constexpr FtSpan span = kFtSpans[S];
    for (std::size_t i = 0; i < span.length; i += kStep) {
        block(span.acc_offset + i, span.row_offset + i);
    }
}

template <class Block>
void for_each_ft_block(const Block& block) noexcept {
    static_assert(kFtNumSpans == 1 || kFtNumSpans == 2, "one or two spans");
    for_span_blocks<0>(block);
    if constexpr (kFtNumSpans > 1) for_span_blocks<1>(block);
}

void ft_add_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w, std::size_t a,
                 std::size_t r) noexcept {
    store_lane(dst + a, _mm256_add_epi16(load_lane(src + a), load_lane(w + r)));
}

void ft_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w, std::size_t a,
                 std::size_t r) noexcept {
    store_lane(dst + a, _mm256_sub_epi16(load_lane(src + a), load_lane(w + r)));
}

void ft_add_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                     const std::int16_t* sub_w, std::size_t a, std::size_t r) noexcept {
    const __m256i sum = _mm256_add_epi16(load_lane(src + a), load_lane(add_w + r));
    store_lane(dst + a, _mm256_sub_epi16(sum, load_lane(sub_w + r)));
}

void ft_add_sub_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                         const std::int16_t* sub_w0, const std::int16_t* sub_w1, std::size_t a,
                         std::size_t r) noexcept {
    const __m256i sum = _mm256_add_epi16(load_lane(src + a), load_lane(add_w + r));
    const __m256i diff = _mm256_sub_epi16(sum, load_lane(sub_w0 + r));
    store_lane(dst + a, _mm256_sub_epi16(diff, load_lane(sub_w1 + r)));
}

void ft_add_add_sub_sub_lane(std::int16_t* dst, const std::int16_t* src,
                             const std::int16_t* add_w0, const std::int16_t* add_w1,
                             const std::int16_t* sub_w0, const std::int16_t* sub_w1,
                             std::size_t a, std::size_t r) noexcept {
    const __m256i adds = _mm256_add_epi16(load_lane(add_w0 + r), load_lane(add_w1 + r));
    const __m256i subs = _mm256_add_epi16(load_lane(sub_w0 + r), load_lane(sub_w1 + r));
    store_lane(dst + a, _mm256_sub_epi16(_mm256_add_epi16(load_lane(src + a), adds), subs));
}

void ft_add_avx2(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_lane(dst, src, w, a, r);
        ft_add_lane(dst, src, w, a + kLanes, r + kLanes);
        ft_add_lane(dst, src, w, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_lane(dst, src, w, a + 3 * kLanes, r + 3 * kLanes);
    });
}

void ft_sub_avx2(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_sub_lane(dst, src, w, a, r);
        ft_sub_lane(dst, src, w, a + kLanes, r + kLanes);
        ft_sub_lane(dst, src, w, a + 2 * kLanes, r + 2 * kLanes);
        ft_sub_lane(dst, src, w, a + 3 * kLanes, r + 3 * kLanes);
    });
}

// Technique: single-pass fused accumulator update, one load and one store per accumulator lane
// regardless of how many feature rows change (Chessprogramming wiki, "NNUE", efficiently
// updatable accumulator). Quiet move: 1 add, 1 sub.
void ft_add_sub_avx2(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                     const std::int16_t* sub_w) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_sub_lane(dst, src, add_w, sub_w, a, r);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + kLanes, r + kLanes);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + 3 * kLanes, r + 3 * kLanes);
    });
}

// Capture and en passant: 1 add, 2 subs.
void ft_add_sub_sub_avx2(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                         const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a, r);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + kLanes, r + kLanes);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + 3 * kLanes, r + 3 * kLanes);
    });
}

// Castling: 2 adds, 2 subs.
void ft_add_add_sub_sub_avx2(std::int16_t* dst, const std::int16_t* src,
                             const std::int16_t* add_w0, const std::int16_t* add_w1,
                             const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_add_sub_sub_lane(dst, src, add_w0, add_w1, sub_w0, sub_w1, a, r);
        ft_add_add_sub_sub_lane(dst, src, add_w0, add_w1, sub_w0, sub_w1, a + kLanes,
                                r + kLanes);
        ft_add_add_sub_sub_lane(dst, src, add_w0, add_w1, sub_w0, sub_w1, a + 2 * kLanes,
                                r + 2 * kLanes);
        ft_add_add_sub_sub_lane(dst, src, add_w0, add_w1, sub_w0, sub_w1, a + 3 * kLanes,
                                r + 3 * kLanes);
    });
}

// Pairwise product of 16 lanes before narrowing: (clamp(a, 0, 255) * clamp(b, 0, 255)) >> 9
// wherever that is non-zero, and a value <= 0 wherever it is zero. The caller narrows with
// packus_epi16, which saturates every value <= 0 to 0, so the bytes equal the scalar kernel's.
// a is clamped and shifted left by 7 (at most 255 * 128 = 32640, still a positive int16); b is
// only capped at 255. mulhi_epi16 keeps the high 16 bits of the exact 32-bit product, so for
// b >= 0 it is (a * 128 * b) >> 16 = (a * b) >> 9, at most 127; for b < 0 (clamped to 0 in the
// reference) the product is <= 0 and so is its high half. This saves the max with zero on b
// and turns the right shift after the multiply into a left shift before it.
// Technique: mulhi pairwise activation with packus saturation in place of the lower clamp,
// Chessprogramming wiki ("NNUE", pairwise multiplication).
static_assert(kActShift <= 16 && (static_cast<int>(kQa) << (16 - kActShift)) <= 32767,
              "the scaled clamped value must stay a positive int16");
__m256i pairwise_product_avx2(__m256i a, __m256i b, __m256i zero, __m256i qa) noexcept {
    const __m256i a_scaled =
        _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(a, zero), qa), 16 - kActShift);
    return _mm256_mulhi_epi16(a_scaled, _mm256_min_epi16(b, qa));
}

void activate_half_avx2(const std::int16_t* acc, std::uint8_t* out) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(kQa);

    for (std::size_t i = 0; i < kHalfFtDim; i += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m256i b0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + kHalfFtDim));
        const __m256i p0 = pairwise_product_avx2(a0, b0, zero, qa);

        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        const __m256i b1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i + 16 + kHalfFtDim));
        const __m256i p1 = pairwise_product_avx2(a1, b1, zero, qa);

        const __m256i packed = _mm256_packus_epi16(p0, p1);
        const __m256i ordered = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), ordered);
    }
}

void pairwise_activate_avx2(const std::int16_t* stm_acc, const std::int16_t* nstm_acc,
                            std::uint8_t* out) noexcept {
    activate_half_avx2(stm_acc, out);
    activate_half_avx2(nstm_acc, out + kHalfFtDim);
}

// For every 8-bit mask of non-zero dword lanes, the ascending lane numbers set in it (padded
// with zeros). Technique: lookup table of set-bit positions turns a movemask into a list of
// indices without a per-bit loop (Chessprogramming wiki, "Bitboards" bit-scan idiom applied to
// SIMD lane masks).
using NonzeroOffsets = std::array<std::array<std::uint8_t, 8>, 256>;

constexpr NonzeroOffsets make_nonzero_offsets() noexcept {
    NonzeroOffsets table{};
    for (std::size_t mask = 0; mask < 256; ++mask) {
        std::size_t next = 0;
        for (std::size_t lane = 0; lane < 8; ++lane) {
            if (((mask >> lane) & 1U) != 0) table[mask][next++] = static_cast<std::uint8_t>(lane);
        }
    }
    return table;
}

constexpr NonzeroOffsets kNonzeroOffsets = make_nonzero_offsets();

// Same bytes as activate_half_avx2; additionally, for each 32 output bytes (8 chunks) the
// chunk indices that hold a non-zero byte are appended to the list (cmpeq + movemask + table).
// Appending stores 8 entries at once, so at most 8 entries beyond the final count are written;
// the list capacity kInputChunks is never exceeded because each store starts at an index of at
// most the number of chunks already visited.
std::uint32_t activate_half_sparse_avx2(const std::int16_t* acc, std::uint8_t* out,
                                        __m256i chunk_base, std::uint32_t count,
                                        std::uint32_t* nonzero_chunks) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(kQa);
    const __m256i eight = _mm256_set1_epi32(8);

    for (std::size_t i = 0; i < kHalfFtDim; i += 32) {
        const __m256i p0 =
            pairwise_product_avx2(load_lane(acc + i), load_lane(acc + i + kHalfFtDim), zero, qa);
        const __m256i p1 = pairwise_product_avx2(
            load_lane(acc + i + kLanes), load_lane(acc + i + kLanes + kHalfFtDim), zero, qa);

        const __m256i packed = _mm256_packus_epi16(p0, p1);
        const __m256i ordered = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), ordered);

        const unsigned zero_lanes = static_cast<unsigned>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ordered, zero))));
        const unsigned nonzero_lanes = ~zero_lanes & 0xFFU;
        const __m256i offsets = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(kNonzeroOffsets[nonzero_lanes].data())));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(nonzero_chunks + count),
                            _mm256_add_epi32(offsets, chunk_base));
        count += static_cast<std::uint32_t>(std::popcount(nonzero_lanes));
        chunk_base = _mm256_add_epi32(chunk_base, eight);
    }
    return count;
}

std::uint32_t pairwise_activate_sparse_avx2(const std::int16_t* stm_acc,
                                            const std::int16_t* nstm_acc, std::uint8_t* out,
                                            std::uint32_t* nonzero_chunks) noexcept {
    // chunk_base is the index of the first chunk of each 32-byte group, broadcast to every lane:
    // the table offsets already hold each non-zero lane's position within the group.
    const std::uint32_t after_stm =
        activate_half_sparse_avx2(stm_acc, out, _mm256_setzero_si256(), 0, nonzero_chunks);
    const auto second_half_base = static_cast<int>(kHalfFtDim / 4);
    return activate_half_sparse_avx2(nstm_acc, out + kHalfFtDim,
                                     _mm256_set1_epi32(second_half_base), after_stm,
                                     nonzero_chunks);
}

std::int32_t hsum_epi32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

// Layer 2, eight outputs k..k+7 at once: the 16 input bytes `u` (broadcast to both halves)
// against two 16-byte weight rows per register, maddubs + madd to four partial sums per row,
// then three rounds of hadd_epi32 to one sum per row. After the hadds the lanes hold the rows in
// the order k, k+2, k+4, k+6, k+1, k+3, k+5, k+7; `order` restores k..k+7. Then the bias, the
// shift and the clamp to [0, 127], as int32 lanes. Integer sums are exact in any order, so each
// lane equals the scalar kernel's h2 value.
__m256i layer2_rows8_avx2(__m256i u, const StackWeights& stack, std::size_t k, __m256i ones16,
                          __m256i order) noexcept {
    const auto two_rows = [&](std::size_t row) noexcept {
        const __m256i w =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stack.w2[row].data()));
        return _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), ones16);
    };
    const __m256i s02 = _mm256_hadd_epi32(two_rows(k), two_rows(k + 2));
    const __m256i s46 = _mm256_hadd_epi32(two_rows(k + 4), two_rows(k + 6));
    const __m256i sums = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(s02, s46), order);
    const __m256i bias = _mm256_load_si256(reinterpret_cast<const __m256i*>(stack.b2.data() + k));
    const __m256i shifted = _mm256_srai_epi32(_mm256_add_epi32(sums, bias), kWeightShift);
    return _mm256_min_epi32(_mm256_max_epi32(shifted, _mm256_setzero_si256()),
                            _mm256_set1_epi32(kActMax));
}

// Layers 2 and 3 on the 16 clamped first-layer outputs: uint8 lanes 0..15 of `u`, repeated in
// both 128-bit halves.
std::int32_t eval_tail_avx2(__m256i u, const StackWeights& stack) noexcept {
    // Two consecutive rows of w2 are read as one 32-byte load.
    static_assert(sizeof(StackWeights::w2) == kL2Dim * kL1Dim && kL1Dim == 16 && kL2Dim == 32,
                  "layer 2 is 32 contiguous rows of 16 bytes");
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const __m256i g0 = layer2_rows8_avx2(u, stack, 0, ones16, order);
    const __m256i g1 = layer2_rows8_avx2(u, stack, 8, ones16, order);
    const __m256i g2 = layer2_rows8_avx2(u, stack, 16, ones16, order);
    const __m256i g3 = layer2_rows8_avx2(u, stack, 24, ones16, order);

    // Narrow the 32 int32 values (all in [0, 127], so both packs are exact) to bytes. The packs
    // work per 128-bit half, which leaves the 4-byte groups in the order 0, 8, 16, 24, 4, 12,
    // 20, 28 (first output of each group); the same dword permutation restores 0..31.
    const __m256i bytes =
        _mm256_packus_epi16(_mm256_packs_epi32(g0, g1), _mm256_packs_epi32(g2, g3));
    const __m256i u2 = _mm256_permutevar8x32_epi32(bytes, order);
    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stack.w3.data()));
    const __m256i prod3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u2, w3), ones16);
    return stack.b3 + hsum_epi32_256(prod3);
}

// Technique: AVX2 int8/uint8 quantized NNUE linear layers (maddubs_epi16 + madd_epi16),
// Chessprogramming wiki. Dense reference first layer.
std::int32_t eval_stack_avx2(const std::uint8_t* input, const StackWeights& stack) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);

    alignas(64) std::array<std::uint8_t, kL1Dim> h1{};
    for (std::size_t j = 0; j < kL1Dim; j += 4) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        const std::int8_t* w0 = stack.w1[j + 0].data();
        const std::int8_t* w1 = stack.w1[j + 1].data();
        const std::int8_t* w2 = stack.w1[j + 2].data();
        const std::int8_t* w3 = stack.w1[j + 3].data();

        for (std::size_t i = 0; i < kActDim; i += 32) {
            const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
            acc0 = _mm256_add_epi32(
                acc0, _mm256_madd_epi16(
                          _mm256_maddubs_epi16(
                              u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + i))),
                          ones16));
            acc1 = _mm256_add_epi32(
                acc1, _mm256_madd_epi16(
                          _mm256_maddubs_epi16(
                              u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + i))),
                          ones16));
            acc2 = _mm256_add_epi32(
                acc2, _mm256_madd_epi16(
                          _mm256_maddubs_epi16(
                              u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + i))),
                          ones16));
            acc3 = _mm256_add_epi32(
                acc3, _mm256_madd_epi16(
                          _mm256_maddubs_epi16(
                              u, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + i))),
                          ones16));
        }

        const std::array<std::int32_t, 4> sums = {
            stack.b1[j + 0] + hsum_epi32_256(acc0), stack.b1[j + 1] + hsum_epi32_256(acc1),
            stack.b1[j + 2] + hsum_epi32_256(acc2), stack.b1[j + 3] + hsum_epi32_256(acc3)};
        for (std::size_t r = 0; r < 4; ++r) {
            h1[j + r] = static_cast<std::uint8_t>(
                std::clamp<std::int32_t>(sums[r] >> kWeightShift, 0, kActMax));
        }
    }

    return eval_tail_avx2(
        _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(h1.data()))),
        stack);
}

__m256i broadcast_chunk(const std::uint8_t* chunk_bytes) noexcept {
    std::int32_t value = 0;
    std::memcpy(&value, chunk_bytes, sizeof(value));
    return _mm256_set1_epi32(value);
}

// Adds the dot product of one broadcast input chunk with one 64-byte weight column to the
// 16 outputs held in (lo = outputs 0..7, hi = outputs 8..15). maddubs sums byte pairs into
// int16 (at most 2 * 127 * 127 = 32258, no saturation), madd against ones sums int16 pairs
// into int32, so the result is the exact 4-term integer dot product.
void accumulate_chunk(__m256i& lo, __m256i& hi, __m256i input_chunk, const std::int8_t* column,
                      __m256i ones16) noexcept {
    const __m256i w_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(column));
    const __m256i w_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(column + 32));
    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_maddubs_epi16(input_chunk, w_lo), ones16));
    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_maddubs_epi16(input_chunk, w_hi), ones16));
}

// Sparse first layer: only the listed non-zero input chunks are visited, one 64-byte column of
// the derived layout each; two chunks per iteration into independent accumulator pairs.
std::int32_t eval_stack_sparse_avx2(const std::uint8_t* input,
                                    const std::uint32_t* nonzero_chunks, std::uint32_t count,
                                    const StackWeights& stack) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const std::int8_t* columns = stack.w1_cols.data();

    __m256i lo0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(stack.b1.data()));
    __m256i hi0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(stack.b1.data() + 8));
    __m256i lo1 = _mm256_setzero_si256();
    __m256i hi1 = _mm256_setzero_si256();

    std::uint32_t n = 0;
    for (; n + 2 <= count; n += 2) {
        const std::size_t c0 = nonzero_chunks[n];
        const std::size_t c1 = nonzero_chunks[n + 1];
        accumulate_chunk(lo0, hi0, broadcast_chunk(input + c0 * 4U), columns + c0 * 64U, ones16);
        accumulate_chunk(lo1, hi1, broadcast_chunk(input + c1 * 4U), columns + c1 * 64U, ones16);
    }
    if (n < count) {
        const std::size_t c0 = nonzero_chunks[n];
        accumulate_chunk(lo0, hi0, broadcast_chunk(input + c0 * 4U), columns + c0 * 64U, ones16);
    }

    const __m256i zero = _mm256_setzero_si256();
    const __m256i act_max = _mm256_set1_epi32(kActMax);
    const __m256i lo = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(lo0, lo1), kWeightShift), zero),
        act_max);
    const __m256i hi = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(hi0, hi1), kWeightShift), zero),
        act_max);

    // lo = outputs 0..7, hi = outputs 8..15 (int32, already in [0, 127]). packs_epi32 interleaves
    // 128-bit halves ([0..3 | 8..11] and [4..7 | 12..15]); packus_epi16 narrows to bytes and the
    // dword permutation puts the 16 bytes in output order in both 128-bit halves, the form
    // eval_tail_avx2 takes.
    const __m256i words = _mm256_packs_epi32(lo, hi);
    const __m256i bytes = _mm256_packus_epi16(words, words);
    const __m256i ordered =
        _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5));
    return eval_tail_avx2(ordered, stack);
}

constexpr KernelSet kAvx2Kernels{
    .ft_add = &ft_add_avx2,
    .ft_sub = &ft_sub_avx2,
    .ft_add_sub = &ft_add_sub_avx2,
    .pairwise_activate = &pairwise_activate_avx2,
    .eval_stack = &eval_stack_avx2,
    .ft_add_sub_sub = &ft_add_sub_sub_avx2,
    .ft_add_add_sub_sub = &ft_add_add_sub_sub_avx2,
    .pairwise_activate_sparse = &pairwise_activate_sparse_avx2,
    .eval_stack_sparse = &eval_stack_sparse_avx2,
    .route = &route_avx2,
};

}  // namespace

const KernelSet& avx2_kernels() noexcept { return kAvx2Kernels; }

}  // namespace mm::nnue
