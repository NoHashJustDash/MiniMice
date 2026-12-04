// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "nnue/architecture.h"

namespace mm::nnue {

// Technique: learned mixture-of-experts router, top-1 gating (public MoE descriptions).
//
// The router is a small integer linear layer that reads the same kActDim activation bytes
// (0..127) as the first stack layer and produces one logit per expert (kNumStacks). Exactly
// one expert (top-1, argmax, ties to the lowest index) is evaluated per position.
// Weights are quantised like the first stack layer: int8 weights on the same scale, int32
// bias on the same scale as that layer's bias. Argmax is invariant to the common scale, so no
// rescale is needed. Arithmetic is exact int32; the AVX2 path is bit-identical to scalar.
// Inputs are <= 127 so maddubs_epi16 pair sums (<= 2*127*127) cannot saturate int16.
struct RouterWeights {
    alignas(64) std::array<std::array<std::int8_t, kActDim>, kNumStacks> w{};
    alignas(64) std::array<std::int32_t, kNumStacks> b{};
};

// out[e] = b[e] + sum_i w[e][i] * acts[i]
void router_logits_scalar(const std::uint8_t* acts, const RouterWeights& rw,
                          std::array<std::int32_t, kNumStacks>& out) noexcept;

// Argmax of the logits, ties to the lowest index.
[[nodiscard]] std::size_t route_scalar(const std::uint8_t* acts, const RouterWeights& rw) noexcept;

// Identical results to route_scalar. Defined in router_avx2.cpp (AVX2 flags).
[[nodiscard]] std::size_t route_avx2(const std::uint8_t* acts, const RouterWeights& rw) noexcept;

}  // namespace mm::nnue
