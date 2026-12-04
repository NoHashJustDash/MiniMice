// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include "board/perft.h"
#include "board/position.h"
#include "fixture_loader.h"

namespace mm::test {
namespace {

void verify_fixture(const std::string& filename) {
    const auto cases = load_perft_fixture(filename);
    ASSERT_FALSE(cases.empty());

    for (const auto& entry : cases) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed) << "FEN failed: " << entry.fen << " (" << parsed.error() << ")";
        Position pos = std::move(parsed.value());
        for (const auto& [depth, expected] : entry.checks) {
            EXPECT_EQ(perft(pos, depth), expected)
                << "Fixture " << filename << ", FEN: " << entry.fen << ", depth " << depth;
        }
    }
}

TEST(BoardPerftTest, StandardSuiteExact) { verify_fixture("perft_standard.txt"); }

TEST(BoardPerftTest, Chess960SuiteExact) { verify_fixture("perft_chess960.txt"); }

}  // namespace
}  // namespace mm::test
