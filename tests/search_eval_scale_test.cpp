// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include "search/params.h"
#include "search/types.h"

namespace mm::test {
namespace {

// Sets eval_scale through the public params API and restores the descriptor default when it goes
// out of scope, so a failing test cannot leak the setting into other tests.
class EvalScaleGuard {
   public:
    EvalScaleGuard() { restore(); }
    ~EvalScaleGuard() { restore(); }
    EvalScaleGuard(const EvalScaleGuard&) = delete;
    EvalScaleGuard& operator=(const EvalScaleGuard&) = delete;

    static void set(int value) {
        const auto result = search::set_param("eval_scale", value);
        ASSERT_TRUE(result) << (result ? "" : result.error());
    }

   private:
    static void restore() {
        const search::ParamDescriptor* descriptor = search::find_param("eval_scale");
        if (descriptor != nullptr) {
            search::mutable_params().*(descriptor->member) = descriptor->default_value;
        }
    }
};

TEST(SearchEvalScaleTest, DefaultIs973) {
    const EvalScaleGuard guard;
    const search::ParamDescriptor* descriptor = search::find_param("eval_scale");
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->default_value, 973);
    EXPECT_EQ(search::params().eval_scale, 973);
}

TEST(SearchEvalScaleTest, DefaultScalesBy973Over1024) {
    const EvalScaleGuard guard;
    // raw * 973 / 1024, truncated toward zero.
    EXPECT_EQ(search::scale_net_eval(0), 0);
    EXPECT_EQ(search::scale_net_eval(1), 0);
    EXPECT_EQ(search::scale_net_eval(-1), 0);
    EXPECT_EQ(search::scale_net_eval(37), 35);
    EXPECT_EQ(search::scale_net_eval(-37), -35);
    EXPECT_EQ(search::scale_net_eval(200), 190);
    EXPECT_EQ(search::scale_net_eval(-201), -190);
    EXPECT_EQ(search::scale_net_eval(1000), 950);
    EXPECT_EQ(search::scale_net_eval(-1000), -950);
    EXPECT_EQ(search::scale_net_eval(1200), 1140);
    EXPECT_EQ(search::scale_net_eval(9000), 8551);
    EXPECT_EQ(search::scale_net_eval(20000), 19003);
    EXPECT_EQ(search::scale_net_eval(-20000), -19003);
}

TEST(SearchEvalScaleTest, ScaleOf1024IsIdentity) {
    const EvalScaleGuard guard;
    EvalScaleGuard::set(1024);
    for (const search::Score raw : {0, 1, -1, 37, -37, 200, -201, 1200, -1200, 9000, -9000, 20000,
                                    -20000, search::kScoreMateInMaxPly - 1,
                                    -(search::kScoreMateInMaxPly - 1)}) {
        EXPECT_EQ(search::scale_net_eval(raw), raw) << raw;
    }
}

TEST(SearchEvalScaleTest, HalfScaleTruncatesTowardZero) {
    const EvalScaleGuard guard;
    EvalScaleGuard::set(512);
    EXPECT_EQ(search::scale_net_eval(200), 100);
    EXPECT_EQ(search::scale_net_eval(-200), -100);
    EXPECT_EQ(search::scale_net_eval(201), 100);
    EXPECT_EQ(search::scale_net_eval(-201), -100);
    EXPECT_EQ(search::scale_net_eval(1), 0);
    EXPECT_EQ(search::scale_net_eval(-1), 0);
    EXPECT_EQ(search::scale_net_eval(0), 0);
}

TEST(SearchEvalScaleTest, ScaleBelowOneShrinksAndAboveOneGrows) {
    const EvalScaleGuard guard;
    EvalScaleGuard::set(2048);
    EXPECT_EQ(search::scale_net_eval(300), 600);
    EXPECT_EQ(search::scale_net_eval(-300), -600);
    EvalScaleGuard::set(256);
    EXPECT_EQ(search::scale_net_eval(400), 100);
    EXPECT_EQ(search::scale_net_eval(-400), -100);
}

TEST(SearchEvalScaleTest, LargeValuesClampBelowMateRange) {
    const EvalScaleGuard guard;
    const search::Score limit = search::kScoreMateInMaxPly - 1;
    EvalScaleGuard::set(2048);
    EXPECT_EQ(search::scale_net_eval(limit), limit);
    EXPECT_EQ(search::scale_net_eval(-limit), -limit);
    EXPECT_EQ(search::scale_net_eval(search::kScoreMateInMaxPly + 5000), limit);
    EXPECT_EQ(search::scale_net_eval(-(search::kScoreMateInMaxPly + 5000)), -limit);
    for (const search::Score raw : {limit / 2 + 1, -(limit / 2 + 1), limit, -limit}) {
        const search::Score scaled = search::scale_net_eval(raw);
        EXPECT_LE(scaled, limit) << raw;
        EXPECT_GE(scaled, -limit) << raw;
        EXPECT_FALSE(search::is_win_mate_score(scaled)) << raw;
        EXPECT_FALSE(search::is_loss_mate_score(scaled)) << raw;
    }
}

TEST(SearchEvalScaleTest, GuardRestoresTheDefault) {
    {
        const EvalScaleGuard guard;
        EvalScaleGuard::set(700);
        EXPECT_EQ(search::params().eval_scale, 700);
    }
    EXPECT_EQ(search::params().eval_scale, 973);
}

}  // namespace
}  // namespace mm::test
