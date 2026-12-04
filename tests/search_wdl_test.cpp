// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "board/position.h"
#include "board/types.h"
#include "search/types.h"
#include "search/wdl.h"

namespace mm::test {
namespace {

using search::Score;

// The test assumes the usual model shape: a(m) is a cubic in x = clamp(m, 17, 78) / 58 with
// coefficients model.a[0..3] (highest power first). Adjust here if wdl.h defines it differently.
double model_a(const search::WdlModel& model, int material) {
    const double x = static_cast<double>(std::clamp(material, 17, 78)) / 58.0;
    return ((model.a[0] * x + model.a[1]) * x + model.a[2]) * x + model.a[3];
}

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

TEST(SearchWdlTest, StartPositionMaterialIs78) {
    const Position pos = parse(std::string(kStartFen));
    EXPECT_EQ(search::wdl_material(pos), 78);
}

TEST(SearchWdlTest, SumsToOneThousand) {
    for (const int material : {17, 30, 45, 60, 78}) {
        for (Score s = -1500; s <= 1500; s += 37) {
            const search::Wdl w = search::wdl_from_score(s, material);
            EXPECT_EQ(w.win + w.draw + w.loss, 1000) << "s=" << s << " m=" << material;
            EXPECT_GE(w.win, 0);
            EXPECT_GE(w.draw, 0);
            EXPECT_GE(w.loss, 0);
        }
    }
}

TEST(SearchWdlTest, SymmetricInScore) {
    for (const int material : {20, 40, 78}) {
        for (Score s = 0; s <= 1200; s += 43) {
            const search::Wdl pos = search::wdl_from_score(s, material);
            const search::Wdl neg = search::wdl_from_score(-s, material);
            // Allow one permille of rounding slack.
            EXPECT_LE(std::abs(pos.win - neg.loss), 1) << "s=" << s << " m=" << material;
            EXPECT_LE(std::abs(pos.loss - neg.win), 1) << "s=" << s << " m=" << material;
        }
    }
}

TEST(SearchWdlTest, WinMonotonicInScore) {
    for (const int material : {20, 50, 78}) {
        int previous = -1;
        for (Score s = -2000; s <= 2000; s += 25) {
            const int win = search::wdl_from_score(s, material).win;
            EXPECT_GE(win, previous) << "s=" << s << " m=" << material;
            previous = win;
        }
    }
}

TEST(SearchWdlTest, NormalizedCpIsHundredAtModelA) {
    for (const int material : {17, 30, 45, 60, 78}) {
        const double a = model_a(search::kDefaultWdlModel, material);
        const Score s = static_cast<Score>(std::lround(a));
        const int normalized = search::normalized_cp(s, material);
        EXPECT_LE(std::abs(normalized - 100), 1) << "m=" << material << " a=" << a;
    }
}

TEST(SearchWdlTest, NormalizedCpZeroAndSign) {
    EXPECT_EQ(search::normalized_cp(0, 78), 0);
    EXPECT_GT(search::normalized_cp(100, 78), 0);
    EXPECT_LT(search::normalized_cp(-100, 78), 0);
}

TEST(SearchWdlTest, MateScoresAreCertain) {
    for (const Score mate : {search::mate_in(1), search::mate_in(10), search::mate_in(100)}) {
        const search::Wdl win = search::wdl_from_score(mate, 60);
        EXPECT_EQ(win.win, 1000);
        EXPECT_EQ(win.draw, 0);
        EXPECT_EQ(win.loss, 0);
        EXPECT_EQ(search::normalized_cp(mate, 60), mate);

        const search::Wdl loss = search::wdl_from_score(-mate, 60);
        EXPECT_EQ(loss.win, 0);
        EXPECT_EQ(loss.draw, 0);
        EXPECT_EQ(loss.loss, 1000);
        EXPECT_EQ(search::normalized_cp(-mate, 60), -mate);
    }
}

}  // namespace
}  // namespace mm::test
