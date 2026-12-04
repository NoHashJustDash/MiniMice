// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "board/attacks.h"
#include "board/position.h"
#include "nnue/small_net.h"

namespace mm::test {
namespace {

nnue::SmallNet make_net() {
    nnue::SmallNet net;
    std::uint32_t s = 12345;
    const auto next = [&s](int range) {
        s = s * 1664525U + 1013904223U;
        return static_cast<int>((s >> 8U) % static_cast<std::uint32_t>(2 * range + 1)) - range;
    };
    for (auto& w : net.ft_weights) w = static_cast<std::int16_t>(next(40));
    for (auto& b : net.ft_bias) b = static_cast<std::int16_t>(next(60) + 60);
    for (auto& w : net.out_weights) w = static_cast<std::int16_t>(next(30));
    net.out_bias = 500;
    return net;
}

TEST(SmallNetTest, RoundTripKeepsEvaluation) {
    attacks::initialize();
    const nnue::SmallNet net = make_net();
    auto loaded = nnue::SmallNet::load_from_bytes(net.serialize());
    ASSERT_TRUE(loaded) << loaded.error();
    for (const char* fen : {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                            "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1"}) {
        auto pos = Position::from_fen(fen);
        ASSERT_TRUE(pos) << pos.error();
        EXPECT_EQ(net.evaluate(pos.value()), loaded.value()->evaluate(pos.value()));
    }
}

TEST(SmallNetTest, CorruptPayloadIsRejected) {
    nnue::SmallNet net = make_net();
    std::vector<std::uint8_t> bytes = net.serialize();
    bytes[bytes.size() - 10] ^= 0x55;
    EXPECT_FALSE(nnue::SmallNet::load_from_bytes(bytes));
    bytes[0] = 'X';
    EXPECT_FALSE(nnue::SmallNet::load_from_bytes(bytes));
}

TEST(SmallNetTest, ImbalanceIsSymmetric) {
    attacks::initialize();
    // Queens off the e-file: a queen on e2/e7 would give check to the side not to move.
    auto a = Position::from_fen("4k3/8/8/8/8/8/Q7/4K3 w - - 0 1");
    auto b = Position::from_fen("4k3/q7/8/8/8/8/8/4K3 w - - 0 1");
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_EQ(nnue::small_net_material_imbalance(a.value()), 9);
    EXPECT_EQ(nnue::small_net_material_imbalance(b.value()), 9);
}

}  // namespace
}  // namespace mm::test
