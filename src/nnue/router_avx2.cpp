// SPDX-License-Identifier: AGPL-3.0-or-later
#include <immintrin.h>

#include <array>
#include <cstdint>

#include "nnue/router.h"

namespace mm::nnue {
namespace {

std::int32_t hsum_epi32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

}  // namespace

// Technique: AVX2 int8/uint8 dot product (maddubs_epi16 + madd_epi16), public engine descriptions.
std::size_t route_avx2(const std::uint8_t* acts, const RouterWeights& rw) noexcept {
    static_assert(kActDim % 64 == 0, "router AVX2 kernel processes 64 bytes per step");
    const __m256i ones16 = _mm256_set1_epi16(1);
    std::array<std::int32_t, kNumStacks> logits{};
    for (std::size_t e = 0; e < kNumStacks; ++e) {
        const std::int8_t* w = rw.w[e].data();
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (std::size_t i = 0; i < kActDim; i += 64) {
            const __m256i u0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acts + i));
            const __m256i u1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acts + i + 32));
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, w0), ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, w1), ones16));
        }
        logits[e] = rw.b[e] + hsum_epi32_256(_mm256_add_epi32(acc0, acc1));
    }
    std::size_t best = 0;
    for (std::size_t e = 1; e < kNumStacks; ++e) {
        if (logits[e] > logits[best]) best = e;
    }
    return best;
}

}  // namespace mm::nnue
