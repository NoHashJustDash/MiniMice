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

// 32 int16 lanes per zmm register; the accumulator kernels process four registers (128 lanes)
// per loop iteration so the loads of the four lanes are independent.
constexpr std::size_t kLanes = 32;
constexpr std::size_t kStep = 4 * kLanes;
static_assert(kFtDim % kStep == 0);

__m512i load_lane(const std::int16_t* ptr) noexcept { return _mm512_load_si512(ptr); }

void store_lane(std::int16_t* ptr, __m512i value) noexcept { _mm512_store_si512(ptr, value); }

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
    store_lane(dst + a, _mm512_add_epi16(load_lane(src + a), load_lane(w + r)));
}

void ft_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w, std::size_t a,
                 std::size_t r) noexcept {
    store_lane(dst + a, _mm512_sub_epi16(load_lane(src + a), load_lane(w + r)));
}

void ft_add_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                     const std::int16_t* sub_w, std::size_t a, std::size_t r) noexcept {
    const __m512i sum = _mm512_add_epi16(load_lane(src + a), load_lane(add_w + r));
    store_lane(dst + a, _mm512_sub_epi16(sum, load_lane(sub_w + r)));
}

void ft_add_sub_sub_lane(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                         const std::int16_t* sub_w0, const std::int16_t* sub_w1, std::size_t a,
                         std::size_t r) noexcept {
    const __m512i sum = _mm512_add_epi16(load_lane(src + a), load_lane(add_w + r));
    const __m512i diff = _mm512_sub_epi16(sum, load_lane(sub_w0 + r));
    store_lane(dst + a, _mm512_sub_epi16(diff, load_lane(sub_w1 + r)));
}

void ft_add_add_sub_sub_lane(std::int16_t* dst, const std::int16_t* src,
                             const std::int16_t* add_w0, const std::int16_t* add_w1,
                             const std::int16_t* sub_w0, const std::int16_t* sub_w1,
                             std::size_t a, std::size_t r) noexcept {
    const __m512i adds = _mm512_add_epi16(load_lane(add_w0 + r), load_lane(add_w1 + r));
    const __m512i subs = _mm512_add_epi16(load_lane(sub_w0 + r), load_lane(sub_w1 + r));
    store_lane(dst + a, _mm512_sub_epi16(_mm512_add_epi16(load_lane(src + a), adds), subs));
}

void ft_add_avx512(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_lane(dst, src, w, a, r);
        ft_add_lane(dst, src, w, a + kLanes, r + kLanes);
        ft_add_lane(dst, src, w, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_lane(dst, src, w, a + 3 * kLanes, r + 3 * kLanes);
    });
}

void ft_sub_avx512(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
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
void ft_add_sub_avx512(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                       const std::int16_t* sub_w) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_sub_lane(dst, src, add_w, sub_w, a, r);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + kLanes, r + kLanes);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_sub_lane(dst, src, add_w, sub_w, a + 3 * kLanes, r + 3 * kLanes);
    });
}

// Capture and en passant: 1 add, 2 subs.
void ft_add_sub_sub_avx512(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                           const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept {
    for_each_ft_block([&](std::size_t a, std::size_t r) noexcept {
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a, r);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + kLanes, r + kLanes);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + 2 * kLanes, r + 2 * kLanes);
        ft_add_sub_sub_lane(dst, src, add_w, sub_w0, sub_w1, a + 3 * kLanes, r + 3 * kLanes);
    });
}

// Castling: 2 adds, 2 subs.
void ft_add_add_sub_sub_avx512(std::int16_t* dst, const std::int16_t* src,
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

void activate_half_avx512(const std::int16_t* acc, std::uint8_t* out) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(kQa);

    for (std::size_t i = 0; i < kHalfFtDim; i += 32) {
        __m512i a = _mm512_loadu_si512(acc + i);
        __m512i b = _mm512_loadu_si512(acc + i + kHalfFtDim);
        a = _mm512_min_epi16(_mm512_max_epi16(a, zero), qa);
        b = _mm512_min_epi16(_mm512_max_epi16(b, zero), qa);
        const __m512i prod = _mm512_srli_epi16(_mm512_mullo_epi16(a, b), kActShift);
        const __m256i narrowed = _mm512_cvtepi16_epi8(prod);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), narrowed);
    }
}

void pairwise_activate_avx512(const std::int16_t* stm_acc, const std::int16_t* nstm_acc,
                              std::uint8_t* out) noexcept {
    activate_half_avx512(stm_acc, out);
    activate_half_avx512(nstm_acc, out + kHalfFtDim);
}

// Pairwise product of 32 lanes before narrowing with packus_epi16: (clamp(a, 0, 255) *
// clamp(b, 0, 255)) >> 9 wherever that is non-zero, a value <= 0 wherever it is zero (packus
// saturates those to 0). a is clamped and shifted left by 7 (at most 32640); b is only capped at
// 255. mulhi_epi16 keeps the high half of the exact product: (a * 128 * b) >> 16 = (a * b) >> 9
// for b >= 0, and a value <= 0 for b < 0, where the reference clamps b to 0.
// Technique: mulhi pairwise activation with packus saturation in place of the lower clamp,
// Chessprogramming wiki ("NNUE", pairwise multiplication).
static_assert(kActShift <= 16 && (static_cast<int>(kQa) << (16 - kActShift)) <= 32767,
              "the scaled clamped value must stay a positive int16");
__m512i pairwise_product_avx512(__m512i a, __m512i b, __m512i zero, __m512i qa) noexcept {
    const __m512i a_scaled =
        _mm512_slli_epi16(_mm512_min_epi16(_mm512_max_epi16(a, zero), qa), 16 - kActShift);
    return _mm512_mulhi_epi16(a_scaled, _mm512_min_epi16(b, qa));
}

// Same bytes as activate_half_avx512, 64 output bytes (16 chunks) per iteration. In the
// same pass the 16-bit non-zero mask of the chunks (vptestmd) selects their indices out of a
// running index vector with a register compress, appended to the list. The compress result is
// stored as a full vector, so up to 16 entries beyond the final count are written; the list
// capacity kInputChunks is never exceeded because each store starts at an index of at most the
// number of chunks already visited.
// Technique: AVX-512 vpcompressd to build a list of non-zero lanes, Intel Intrinsics Guide.
std::uint32_t activate_half_sparse_avx512(const std::int16_t* acc, std::uint8_t* out,
                                          __m512i chunk_base, std::uint32_t count,
                                          std::uint32_t* nonzero_chunks) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(kQa);
    const __m512i sixteen = _mm512_set1_epi32(16);
    // packus_epi16 interleaves the two sources per 128-bit lane; this qword permutation
    // restores byte order.
    const __m512i restore = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);

    for (std::size_t i = 0; i < kHalfFtDim; i += 64) {
        const __m512i p0 =
            pairwise_product_avx512(load_lane(acc + i), load_lane(acc + i + kHalfFtDim), zero, qa);
        const __m512i p1 = pairwise_product_avx512(
            load_lane(acc + i + kLanes), load_lane(acc + i + kLanes + kHalfFtDim), zero, qa);

        const __m512i bytes = _mm512_permutexvar_epi64(restore, _mm512_packus_epi16(p0, p1));
        _mm512_store_si512(out + i, bytes);

        const __mmask16 nonzero = _mm512_test_epi32_mask(bytes, bytes);
        _mm512_storeu_si512(nonzero_chunks + count, _mm512_maskz_compress_epi32(nonzero, chunk_base));
        count += static_cast<std::uint32_t>(std::popcount(static_cast<std::uint32_t>(nonzero)));
        chunk_base = _mm512_add_epi32(chunk_base, sixteen);
    }
    return count;
}

__m512i chunk_iota() noexcept {
    return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

std::uint32_t pairwise_activate_sparse_avx512(const std::int16_t* stm_acc,
                                              const std::int16_t* nstm_acc, std::uint8_t* out,
                                              std::uint32_t* nonzero_chunks) noexcept {
    const std::uint32_t after_stm =
        activate_half_sparse_avx512(stm_acc, out, chunk_iota(), 0, nonzero_chunks);
    const auto second_half_base = static_cast<int>(kHalfFtDim / 4);
    return activate_half_sparse_avx512(
        nstm_acc, out + kHalfFtDim,
        _mm512_add_epi32(chunk_iota(), _mm512_set1_epi32(second_half_base)), after_stm,
        nonzero_chunks);
}

std::int32_t hsum_epi32_128(__m128i v) noexcept {
    __m128i sum = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

std::int32_t hsum_epi32_256(__m256i v) noexcept {
    return hsum_epi32_128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

// Layer 2, eight outputs k..k+7 at once: the 16 input bytes `u` (broadcast to both halves)
// against two 16-byte weight rows per register, maddubs + madd to four partial sums per row,
// then three rounds of hadd_epi32 to one sum per row. After the hadds the lanes hold the rows in
// the order k, k+2, k+4, k+6, k+1, k+3, k+5, k+7; `order` restores k..k+7. Then the bias, the
// shift and the clamp to [0, 127], as int32 lanes. Integer sums are exact in any order, so each
// lane equals the scalar kernel's h2 value.
__m256i layer2_rows8(__m256i u, const StackWeights& stack, std::size_t k, __m256i ones16,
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

// Layers 2 and 3 on the 16 clamped first-layer outputs (uint8 lanes of `u1`).
std::int32_t eval_tail_avx512(__m128i u1, const StackWeights& stack) noexcept {
    // Two consecutive rows of w2 are read as one 32-byte load.
    static_assert(sizeof(StackWeights::w2) == kL2Dim * kL1Dim && kL1Dim == 16 && kL2Dim == 32,
                  "layer 2 is 32 contiguous rows of 16 bytes");
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i u = _mm256_broadcastsi128_si256(u1);

    const __m256i g0 = layer2_rows8(u, stack, 0, ones16, order);
    const __m256i g1 = layer2_rows8(u, stack, 8, ones16, order);
    const __m256i g2 = layer2_rows8(u, stack, 16, ones16, order);
    const __m256i g3 = layer2_rows8(u, stack, 24, ones16, order);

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

// Technique: AVX-512F/BW int8/uint8 quantized NNUE linear layers, Chessprogramming wiki.
// Dense reference first layer.
std::int32_t eval_stack_avx512(const std::uint8_t* input, const StackWeights& stack) noexcept {
    const __m512i ones16 = _mm512_set1_epi16(1);

    alignas(64) std::array<std::uint8_t, kL1Dim> h1{};
    for (std::size_t j = 0; j < kL1Dim; j += 4) {
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();

        const std::int8_t* w0 = stack.w1[j + 0].data();
        const std::int8_t* w1 = stack.w1[j + 1].data();
        const std::int8_t* w2 = stack.w1[j + 2].data();
        const std::int8_t* w3 = stack.w1[j + 3].data();

        for (std::size_t i = 0; i < kActDim; i += 64) {
            const __m512i u = _mm512_loadu_si512(input + i);
            acc0 = _mm512_add_epi32(
                acc0, _mm512_madd_epi16(_mm512_maddubs_epi16(u, _mm512_loadu_si512(w0 + i)), ones16));
            acc1 = _mm512_add_epi32(
                acc1, _mm512_madd_epi16(_mm512_maddubs_epi16(u, _mm512_loadu_si512(w1 + i)), ones16));
            acc2 = _mm512_add_epi32(
                acc2, _mm512_madd_epi16(_mm512_maddubs_epi16(u, _mm512_loadu_si512(w2 + i)), ones16));
            acc3 = _mm512_add_epi32(
                acc3, _mm512_madd_epi16(_mm512_maddubs_epi16(u, _mm512_loadu_si512(w3 + i)), ones16));
        }

        const std::array<std::int32_t, 4> sums = {
            stack.b1[j + 0] + _mm512_reduce_add_epi32(acc0),
            stack.b1[j + 1] + _mm512_reduce_add_epi32(acc1),
            stack.b1[j + 2] + _mm512_reduce_add_epi32(acc2),
            stack.b1[j + 3] + _mm512_reduce_add_epi32(acc3)};
        for (std::size_t r = 0; r < 4; ++r) {
            h1[j + r] = static_cast<std::uint8_t>(
                std::clamp<std::int32_t>(sums[r] >> kWeightShift, 0, kActMax));
        }
    }

    return eval_tail_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h1.data())), stack);
}

__m512i broadcast_chunk(const std::uint8_t* chunk_bytes) noexcept {
    std::int32_t value = 0;
    std::memcpy(&value, chunk_bytes, sizeof(value));
    return _mm512_set1_epi32(value);
}

// Adds the dot product of one broadcast input chunk with one 64-byte weight column to the 16
// int32 outputs in `acc`. maddubs sums byte pairs into int16 (at most 2 * 127 * 127 = 32258,
// no saturation), madd against ones sums int16 pairs into int32: the exact 4-term dot product.
void accumulate_chunk(__m512i& acc, __m512i input_chunk, const std::int8_t* column,
                      __m512i ones16) noexcept {
    const __m512i weights = _mm512_load_si512(column);
    acc = _mm512_add_epi32(acc,
                           _mm512_madd_epi16(_mm512_maddubs_epi16(input_chunk, weights), ones16));
}

// Sparse first layer: only the listed non-zero input chunks are visited, one 64-byte column of
// the derived layout each, accumulated into four independent zmm registers of 16 outputs.
std::int32_t eval_stack_sparse_avx512(const std::uint8_t* input,
                                      const std::uint32_t* nonzero_chunks, std::uint32_t count,
                                      const StackWeights& stack) noexcept {
    const __m512i ones16 = _mm512_set1_epi16(1);
    const std::int8_t* columns = stack.w1_cols.data();

    __m512i acc0 = _mm512_load_si512(stack.b1.data());
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();

    std::uint32_t n = 0;
    for (; n + 4 <= count; n += 4) {
        const std::size_t c0 = nonzero_chunks[n];
        const std::size_t c1 = nonzero_chunks[n + 1];
        const std::size_t c2 = nonzero_chunks[n + 2];
        const std::size_t c3 = nonzero_chunks[n + 3];
        accumulate_chunk(acc0, broadcast_chunk(input + c0 * 4U), columns + c0 * 64U, ones16);
        accumulate_chunk(acc1, broadcast_chunk(input + c1 * 4U), columns + c1 * 64U, ones16);
        accumulate_chunk(acc2, broadcast_chunk(input + c2 * 4U), columns + c2 * 64U, ones16);
        accumulate_chunk(acc3, broadcast_chunk(input + c3 * 4U), columns + c3 * 64U, ones16);
    }
    for (; n < count; ++n) {
        const std::size_t c0 = nonzero_chunks[n];
        accumulate_chunk(acc0, broadcast_chunk(input + c0 * 4U), columns + c0 * 64U, ones16);
    }

    const __m512i sums = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    const __m512i clamped = _mm512_min_epi32(
        _mm512_max_epi32(_mm512_srai_epi32(sums, kWeightShift), _mm512_setzero_si512()),
        _mm512_set1_epi32(kActMax));
    return eval_tail_avx512(_mm512_cvtepi32_epi8(clamped), stack);
}

constexpr KernelSet kAvx512Kernels{
    .ft_add = &ft_add_avx512,
    .ft_sub = &ft_sub_avx512,
    .ft_add_sub = &ft_add_sub_avx512,
    .pairwise_activate = &pairwise_activate_avx512,
    .eval_stack = &eval_stack_avx512,
    .ft_add_sub_sub = &ft_add_sub_sub_avx512,
    .ft_add_add_sub_sub = &ft_add_add_sub_sub_avx512,
    .pairwise_activate_sparse = &pairwise_activate_sparse_avx512,
    .eval_stack_sparse = &eval_stack_sparse_avx512,
    .route = &route_avx2,
};

}  // namespace

const KernelSet& avx512_kernels() noexcept { return kAvx512Kernels; }

}  // namespace mm::nnue
