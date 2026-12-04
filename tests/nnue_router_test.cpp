// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "nnue/architecture.h"
#include "nnue/router.h"

namespace mm::test {
namespace {

using nnue::kActDim;
using nnue::kNumStacks;
using nnue::RouterWeights;

std::unique_ptr<RouterWeights> random_weights(std::mt19937_64& rng) {
    auto rw = std::make_unique<RouterWeights>();
    std::uniform_int_distribution<int> wd(-127, 127);
    std::uniform_int_distribution<int> bd(-100000, 100000);
    for (auto& row : rw->w) {
        for (auto& v : row) v = static_cast<std::int8_t>(wd(rng));
    }
    for (auto& v : rw->b) v = bd(rng);
    return rw;
}

std::vector<std::uint8_t> random_acts(std::mt19937_64& rng) {
    std::uniform_int_distribution<int> ad(0, 127);
    std::vector<std::uint8_t> acts(kActDim);
    for (auto& v : acts) v = static_cast<std::uint8_t>(ad(rng));
    return acts;
}

TEST(NnueRouterTest, LogitsMatchBruteForce) {
    std::mt19937_64 rng(0x5eed1234ULL);
    for (int iter = 0; iter < 50; ++iter) {
        const auto rw = random_weights(rng);
        const auto acts = random_acts(rng);
        std::array<std::int32_t, kNumStacks> out{};
        nnue::router_logits_scalar(acts.data(), *rw, out);
        for (std::size_t e = 0; e < kNumStacks; ++e) {
            std::int64_t expected = rw->b[e];
            for (std::size_t i = 0; i < kActDim; ++i) {
                expected += static_cast<std::int64_t>(rw->w[e][i]) * acts[i];
            }
            EXPECT_EQ(static_cast<std::int64_t>(out[e]), expected) << "iter " << iter << " e " << e;
        }
    }
}

TEST(NnueRouterTest, RouteIsArgmaxOfLogits) {
    std::mt19937_64 rng(0xabcdef01ULL);
    for (int iter = 0; iter < 200; ++iter) {
        const auto rw = random_weights(rng);
        const auto acts = random_acts(rng);
        std::array<std::int32_t, kNumStacks> out{};
        nnue::router_logits_scalar(acts.data(), *rw, out);
        std::size_t best = 0;
        for (std::size_t e = 1; e < kNumStacks; ++e) {
            if (out[e] > out[best]) best = e;
        }
        EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), best) << "iter " << iter;
    }
}

TEST(NnueRouterTest, TiesGoToLowestIndex) {
    const auto rw = std::make_unique<RouterWeights>();  // all zero weights and biases
    const std::vector<std::uint8_t> acts(kActDim, 100);
    EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), 0U);

    // Experts 3 and 5 tie for the maximum: expect 3.
    rw->b[3] = 50;
    rw->b[5] = 50;
    EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), 3U);

    // Make expert 5 strictly better.
    rw->b[5] = 51;
    EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), 5U);
}

TEST(NnueRouterTest, BiasShiftsRouting) {
    const auto rw = std::make_unique<RouterWeights>();
    const std::vector<std::uint8_t> acts(kActDim, 0);
    // With zero activations the logits equal the biases.
    for (std::size_t e = 0; e < kNumStacks; ++e) {
        std::fill(rw->b.begin(), rw->b.end(), 0);
        rw->b[e] = 7;
        std::array<std::int32_t, kNumStacks> out{};
        nnue::router_logits_scalar(acts.data(), *rw, out);
        EXPECT_EQ(out[e], 7);
        EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), e);
    }
}

TEST(NnueRouterTest, WeightsDriveRouting) {
    const auto rw = std::make_unique<RouterWeights>();
    std::vector<std::uint8_t> acts(kActDim, 0);
    acts[10] = 127;
    rw->w[6][10] = 1;
    EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), 6U);
    rw->w[2][10] = 2;
    EXPECT_EQ(nnue::route_scalar(acts.data(), *rw), 2U);
}

}  // namespace
}  // namespace mm::test
