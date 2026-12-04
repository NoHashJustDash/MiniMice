// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/router.h"

namespace mm::nnue {

void router_logits_scalar(const std::uint8_t* acts, const RouterWeights& rw,
                          std::array<std::int32_t, kNumStacks>& out) noexcept {
    for (std::size_t e = 0; e < kNumStacks; ++e) {
        std::int32_t sum = rw.b[e];
        for (std::size_t i = 0; i < kActDim; ++i) {
            sum += static_cast<std::int32_t>(rw.w[e][i]) * static_cast<std::int32_t>(acts[i]);
        }
        out[e] = sum;
    }
}

std::size_t route_scalar(const std::uint8_t* acts, const RouterWeights& rw) noexcept {
    std::array<std::int32_t, kNumStacks> logits{};
    router_logits_scalar(acts, rw, logits);
    std::size_t best = 0;
    for (std::size_t e = 1; e < kNumStacks; ++e) {
        if (logits[e] > logits[best]) best = e;  // strict: ties keep the lowest index
    }
    return best;
}

}  // namespace mm::nnue
