// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Tests of search::TimeManager (profile 0 = Reckless-style allocation, profile 1 = Stockfish-style):
// over a grid of clock situations the limits it computes must respect the remaining time and the
// move overhead; known clocks give the documented limits; the soft-stop multiplier moves the stop
// time in the documented direction; depth one never ends a multi-move search.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "board/types.h"
#include "search/limits.h"
#include "search/params.h"
#include "search/timeman.h"
#include "search/types.h"

namespace mm::test {
namespace {

using search::SearchLimits;
using search::TimeManager;

constexpr std::array<std::int64_t, 12> kTimesMs = {50,    51,    75,     100,    500,    1000,
                                                    5000,  30000, 60000,  600000, 1800000, 3600000};
constexpr std::array<std::int64_t, 6> kIncrementsMs = {0, 1, 100, 1000, 5000, 10000};
constexpr std::array<int, 8> kMovesToGo = {1, 2, 3, 10, 25, 40, 59, 60};
constexpr std::array<int, 7> kOverheadsMs = {0, 1, 30, 49, 50, 100, 1000};
constexpr std::array<int, 8> kGamePlies = {0, 1, 20, 60, 100, 150, 200, 300};
constexpr std::array<Color, 2> kColors = {Color::White, Color::Black};

// Gives `us` the clock under test and the opponent a very different one, so a limit computed from
// the wrong side shows up.
SearchLimits make_clock_limits(Color us, std::int64_t time, std::int64_t inc,
                               std::optional<int> movestogo) {
    SearchLimits limits;
    const std::int64_t other_time = time * 7 + 12345;
    const std::int64_t other_inc = inc * 3 + 77;
    if (us == Color::White) {
        limits.wtime = time;
        limits.winc = inc;
        limits.btime = other_time;
        limits.binc = other_inc;
    } else {
        limits.btime = time;
        limits.binc = inc;
        limits.wtime = other_time;
        limits.winc = other_inc;
    }
    limits.movestogo = movestogo;
    return limits;
}

void expect_limits_within_clock(const TimeManager& manager, std::int64_t time, int overhead,
                                const std::string& context) {
    const std::int64_t available = std::max<std::int64_t>(1, time - overhead);
    EXPECT_TRUE(manager.use_time_limits()) << context;
    EXPECT_GE(manager.maximum_ms(), 1) << context;
    EXPECT_LE(manager.maximum_ms(), available) << context;
    EXPECT_GE(manager.optimum_ms(), 1) << context;
    EXPECT_LE(manager.optimum_ms(), manager.maximum_ms()) << context;
}

std::string describe(Color us, std::int64_t time, std::int64_t inc, std::optional<int> movestogo,
                     int overhead, int ply) {
    std::string text = us == Color::White ? "white" : "black";
    text += " time=" + std::to_string(time) + " inc=" + std::to_string(inc);
    text += " movestogo=" + (movestogo ? std::to_string(*movestogo) : std::string("none"));
    text += " overhead=" + std::to_string(overhead) + " ply=" + std::to_string(ply);
    return text;
}

TEST(TimeManagerTest, HardLimitNeverExceedsRemainingTimeMinusOverhead) {
    TimeManager manager;
    for (const Color us : kColors) {
        for (const std::int64_t time : kTimesMs) {
            for (const std::int64_t inc : kIncrementsMs) {
                for (const int overhead : kOverheadsMs) {
                    for (const int ply : kGamePlies) {
                        // No movestogo (sudden death / increment) ...
                        manager.init(make_clock_limits(us, time, inc, std::nullopt), us, ply,
                                     overhead);
                        expect_limits_within_clock(
                            manager, time, overhead,
                            describe(us, time, inc, std::nullopt, overhead, ply));
                        // ... and every movestogo value.
                        for (const int moves_to_go : kMovesToGo) {
                            manager.init(make_clock_limits(us, time, inc, moves_to_go), us, ply,
                                         overhead);
                            expect_limits_within_clock(
                                manager, time, overhead,
                                describe(us, time, inc, moves_to_go, overhead, ply));
                        }
                    }
                }
            }
        }
    }
}

TEST(TimeManagerTest, OverheadLargerThanClockStillGivesOneMillisecond) {
    TimeManager manager;
    for (const Color us : kColors) {
        manager.init(make_clock_limits(us, 50, 0, std::nullopt), us, 0, 1000);
        EXPECT_TRUE(manager.use_time_limits());
        EXPECT_EQ(manager.maximum_ms(), 1);
        EXPECT_EQ(manager.optimum_ms(), 1);

        manager.init(make_clock_limits(us, 0, 0, 1), us, 0, 0);
        EXPECT_TRUE(manager.use_time_limits());
        EXPECT_EQ(manager.maximum_ms(), 1);
        EXPECT_EQ(manager.optimum_ms(), 1);
    }
}

TEST(TimeManagerTest, MoreTimeNeverShrinksTheBudget) {
    TimeManager larger;
    for (const Color us : kColors) {
        for (const int ply : kGamePlies) {
            std::int64_t previous_maximum = 0;
            for (const std::int64_t time : kTimesMs) {
                larger.init(make_clock_limits(us, time, 0, std::nullopt), us, ply, 30);
                EXPECT_GE(larger.maximum_ms(), previous_maximum) << time << " ply " << ply;
                previous_maximum = larger.maximum_ms();
            }
        }
    }
}

TEST(TimeManagerTest, MovetimeUsesMovetimeMinusOverhead) {
    constexpr std::array<std::int64_t, 8> kMovetimes = {0, 1, 2, 30, 100, 1000, 60000, 3600000};
    TimeManager manager;
    for (const Color us : kColors) {
        for (const std::int64_t movetime : kMovetimes) {
            for (const int overhead : kOverheadsMs) {
                SearchLimits limits;
                limits.movetime = movetime;
                manager.init(limits, us, 0, overhead);
                const std::int64_t expected = std::max<std::int64_t>(1, movetime - overhead);
                EXPECT_TRUE(manager.use_time_limits());
                EXPECT_EQ(manager.optimum_ms(), expected) << movetime << " " << overhead;
                EXPECT_EQ(manager.maximum_ms(), expected) << movetime << " " << overhead;
            }
        }
    }
}

TEST(TimeManagerTest, MovetimeWinsOverClock) {
    TimeManager manager;
    SearchLimits limits = make_clock_limits(Color::White, 600000, 5000, 20);
    limits.movetime = 250;
    manager.init(limits, Color::White, 40, 50);
    EXPECT_TRUE(manager.use_time_limits());
    EXPECT_EQ(manager.optimum_ms(), 200);
    EXPECT_EQ(manager.maximum_ms(), 200);
}

TEST(TimeManagerTest, InfiniteSearchIsUnlimited) {
    TimeManager manager;
    for (const Color us : kColors) {
        SearchLimits bare;
        bare.infinite = true;
        manager.init(bare, us, 0, 30);
        EXPECT_FALSE(manager.use_time_limits());
        EXPECT_FALSE(manager.should_stop_hard());

        // `infinite` overrides a clock and a movetime sent in the same command.
        SearchLimits with_clock = make_clock_limits(us, 50, 0, 1);
        with_clock.infinite = true;
        with_clock.movetime = 1;
        manager.init(with_clock, us, 0, 0);
        EXPECT_FALSE(manager.use_time_limits());
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        EXPECT_FALSE(manager.should_stop_hard());
    }
}

TEST(TimeManagerTest, SearchesWithoutClockAreUnlimited) {
    TimeManager manager;
    for (const Color us : kColors) {
        SearchLimits depth_only;
        depth_only.depth = 12;
        manager.init(depth_only, us, 0, 30);
        EXPECT_FALSE(manager.use_time_limits());
        EXPECT_FALSE(manager.should_stop_hard());

        SearchLimits nodes_only;
        nodes_only.nodes = 100000;
        manager.init(nodes_only, us, 80, 0);
        EXPECT_FALSE(manager.use_time_limits());

        SearchLimits mate_only;
        mate_only.mate = 3;
        manager.init(mate_only, us, 80, 0);
        EXPECT_FALSE(manager.use_time_limits());

        // Only the opponent's clock was sent: this side has no budget.
        SearchLimits other_side_only;
        if (us == Color::White) {
            other_side_only.btime = 1000;
        } else {
            other_side_only.wtime = 1000;
        }
        manager.init(other_side_only, us, 0, 30);
        EXPECT_FALSE(manager.use_time_limits());
    }
}

TEST(TimeManagerTest, ReinitializingResetsEarlierLimits) {
    TimeManager manager;
    manager.init(make_clock_limits(Color::White, 1000, 0, std::nullopt), Color::White, 0, 0);
    ASSERT_TRUE(manager.use_time_limits());
    SearchLimits depth_only;
    depth_only.depth = 5;
    manager.init(depth_only, Color::White, 0, 0);
    EXPECT_FALSE(manager.use_time_limits());
}

TEST(TimeManagerTest, PonderLimitsStayWithinTheClock) {
    TimeManager manager;
    for (const std::int64_t time : kTimesMs) {
        for (const int overhead : kOverheadsMs) {
            SearchLimits limits = make_clock_limits(Color::White, time, 100, std::nullopt);
            limits.ponder = true;
            manager.init(limits, Color::White, 30, overhead);
            expect_limits_within_clock(manager, time, overhead,
                                       describe(Color::White, time, 100, std::nullopt, overhead, 30));
        }
    }
}

// Sets one search parameter through the public API; the destructor restores its descriptor
// default, so a failing test cannot leak the setting into other tests.
class ParamGuard {
   public:
    explicit ParamGuard(const char* name) : name_(name) { restore(); }
    ~ParamGuard() { restore(); }
    ParamGuard(const ParamGuard&) = delete;
    ParamGuard& operator=(const ParamGuard&) = delete;

    static void set(const char* name, int value) {
        const auto result = search::set_param(name, value);
        ASSERT_TRUE(result) << (result ? "" : result.error());
    }

   private:
    void restore() const {
        const search::ParamDescriptor* descriptor = search::find_param(name_);
        if (descriptor != nullptr) {
            search::mutable_params().*(descriptor->member) = descriptor->default_value;
        }
    }
    const char* name_;
};

const Move kBest = Move::make_normal(12, 28);

// Polls the budget clock until at least `target_ms` milliseconds have passed.
void wait_until_budget_ms(const TimeManager& manager, std::int64_t target_ms) {
    while (manager.budget_elapsed_ms() < target_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

TimeManager::IterationReport make_report(int depth, Move best, search::Score score,
                                         search::Score average, std::uint64_t best_nodes,
                                         std::uint64_t total_nodes, double changes,
                                         int legal_moves) {
    TimeManager::IterationReport report;
    report.depth = depth;
    report.best_move = best;
    report.score = score;
    report.average_score = average;
    report.best_move_nodes = best_nodes;
    report.total_nodes = total_nodes;
    report.best_move_changes = changes;
    report.legal_root_moves = legal_moves;
    return report;
}

// Profile 0 bounds with the default parameters:
//   soft = (0.024 + 0.042 * (1 - exp(-0.045 * fullmove))) * (time - overhead) + 0.75 * inc
//   hard = 0.742 * (time - overhead) + 0.75 * inc
// both capped at time - overhead, reduced by 15 ms, floored at 1; soft <= hard.
TEST(TimeManagerTest, ProfileZeroBoundsMatchTheFormulaForKnownClocks) {
    TimeManager manager;
    manager.new_game();

    // fullmove 1: soft = 1550.88 -> 1550, hard = 44520.
    manager.init(make_clock_limits(Color::White, 60000, 0, std::nullopt), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 1535);
    EXPECT_EQ(manager.maximum_ms(), 44505);

    // Game ply 40 is fullmove 21; an increment of 1000 adds 750 ms to both.
    manager.init(make_clock_limits(Color::Black, 60000, 1000, std::nullopt), Color::Black, 40, 0);
    EXPECT_EQ(manager.optimum_ms(), 3715);
    EXPECT_EQ(manager.maximum_ms(), 45255);

    // The overhead comes off the clock first: time 30000, overhead 30, inc 100, fullmove 31.
    manager.init(make_clock_limits(Color::White, 30000, 100, std::nullopt), Color::White, 60, 30);
    EXPECT_EQ(manager.optimum_ms(), 1726);
    EXPECT_EQ(manager.maximum_ms(), 22297);
}

TEST(TimeManagerTest, ProfileZeroMovesToGoUsesEqualShareAndFiveTimesThatForTheHardLimit) {
    TimeManager manager;
    manager.new_game();
    // 20 moves to go on 60 s: base = 3000; soft = base, hard = 5 * base, less the 15 ms reserve.
    manager.init(make_clock_limits(Color::White, 60000, 0, 20), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 2985);
    EXPECT_EQ(manager.maximum_ms(), 14985);

    // The increment is added to the base: base = 3000 + 0.75 * 2000 = 4500.
    manager.init(make_clock_limits(Color::White, 60000, 2000, 20), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 4485);
    EXPECT_EQ(manager.maximum_ms(), 22485);

    // One move to go on 1000 ms: both are capped at the 1000 ms available, then reduced by 15.
    manager.init(make_clock_limits(Color::White, 1000, 0, 1), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 985);
    EXPECT_EQ(manager.maximum_ms(), 985);
}

TEST(TimeManagerTest, ProfileZeroOptimumNeverExceedsMaximumOnTheWholeGrid) {
    TimeManager manager;
    manager.new_game();
    for (const Color us : kColors) {
        for (const std::int64_t time : kTimesMs) {
            for (const std::int64_t inc : kIncrementsMs) {
                for (const int ply : kGamePlies) {
                    manager.init(make_clock_limits(us, time, inc, std::nullopt), us, ply, 30);
                    EXPECT_LE(manager.optimum_ms(), manager.maximum_ms())
                        << describe(us, time, inc, std::nullopt, 30, ply);
                    EXPECT_GE(manager.optimum_ms(), 1);
                }
            }
        }
    }
}

TEST(TimeManagerTest, ProfileOneBoundsStayWithinTheClockOnTheWholeGrid) {
    const ParamGuard guard("tm_profile");
    ParamGuard::set("tm_profile", 1);
    TimeManager manager;
    manager.new_game();
    for (const Color us : kColors) {
        for (const std::int64_t time : kTimesMs) {
            for (const std::int64_t inc : kIncrementsMs) {
                for (const int overhead : {0, 30, 1000}) {
                    for (const int ply : {0, 40, 200}) {
                        manager.init(make_clock_limits(us, time, inc, std::nullopt), us, ply,
                                     overhead);
                        expect_limits_within_clock(
                            manager, time, overhead,
                            "profile 1 " + describe(us, time, inc, std::nullopt, overhead, ply));
                        for (const int moves_to_go : {1, 10, 40}) {
                            manager.init(make_clock_limits(us, time, inc, moves_to_go), us, ply,
                                         overhead);
                            expect_limits_within_clock(
                                manager, time, overhead,
                                "profile 1 " + describe(us, time, inc, moves_to_go, overhead, ply));
                        }
                    }
                }
            }
        }
    }
}

TEST(TimeManagerTest, ProfileOneLimitsWithPonderStayWithinTheClock) {
    const ParamGuard guard("tm_profile");
    ParamGuard::set("tm_profile", 1);
    TimeManager manager;
    manager.new_game();
    for (const std::int64_t time : kTimesMs) {
        SearchLimits limits = make_clock_limits(Color::White, time, 100, std::nullopt);
        limits.ponder = true;
        manager.init(limits, Color::White, 30, 30);
        expect_limits_within_clock(manager, time, 30,
                                   "profile 1 ponder " + std::to_string(time));
    }
}

TEST(TimeManagerTest, SoftLimitNeverExceedsHardLimitAndIsAlwaysAtLeastOne) {
    // A search that is already over its hard limit stops at the first allowed iteration, which
    // shows the soft limit is capped by the hard limit: with a 1 ms budget and 10 ms elapsed
    // every scaled soft limit (at most the hard limit) has been passed.
    constexpr std::array<search::Score, 4> kScores = {-300, 0, 25, 900};
    for (const search::Score first_score : kScores) {
        for (const search::Score second_score : kScores) {
            TimeManager manager;
            manager.new_game();
            SearchLimits limits;
            limits.movetime = 1;
            manager.init(limits, Color::White, 0, 0);
            ASSERT_EQ(manager.optimum_ms(), 1);
            ASSERT_EQ(manager.maximum_ms(), 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            ASSERT_TRUE(manager.should_stop_hard());

            EXPECT_TRUE(manager.end_iteration(
                make_report(2, kBest, first_score, search::kScoreNone, 100, 1000, 0.0, 30)));
            EXPECT_TRUE(manager.end_iteration(
                make_report(3, kBest, second_score, search::kScoreNone, 100, 1000, 0.0, 30)));
        }
    }
}

TEST(TimeManagerTest, DepthOneNeverStopsASearchWithSeveralLegalMoves) {
    constexpr std::array<search::Score, 3> kScores = {-500, 0, 700};
    for (const int legal_root_moves : {2, 5, 40}) {
        for (const search::Score score : kScores) {
            TimeManager manager;
            manager.new_game();
            SearchLimits limits;
            limits.movetime = 1;
            manager.init(limits, Color::White, 0, 0);
            // The hard limit has long passed, so only the depth-one rule can hold the search back.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            EXPECT_FALSE(manager.end_iteration(make_report(
                1, kBest, score, search::kScoreNone, 500, 1000, 0.0, legal_root_moves)))
                << "root moves " << legal_root_moves;
            EXPECT_TRUE(manager.end_iteration(make_report(
                2, kBest, score, search::kScoreNone, 500, 1000, 0.0, legal_root_moves)))
                << "root moves " << legal_root_moves;
        }
    }
}

TEST(TimeManagerTest, UnlimitedSearchNeverAsksToStop) {
    TimeManager manager;
    manager.new_game();
    SearchLimits limits;
    limits.infinite = true;
    manager.init(limits, Color::White, 0, 0);
    for (int depth = 1; depth <= 60; ++depth) {
        EXPECT_FALSE(manager.end_iteration(
            make_report(depth, kBest, depth % 2 == 0 ? 40 : -40, search::kScoreNone, 900, 1000,
                        0.0, depth % 3 == 0 ? 1 : 25)))
            << depth;
    }
}

TEST(TimeManagerTest, SingleLegalMoveStopsAsSoonAsItIsReported) {
    TimeManager manager;
    manager.new_game();
    // An hour on the clock: the elapsed time is nowhere near any soft limit.
    manager.init(make_clock_limits(Color::White, 3600000, 0, std::nullopt), Color::White, 0, 0);
    EXPECT_FALSE(manager.end_iteration(
        make_report(1, kBest, 10, search::kScoreNone, 10, 100, 0.0, 2)));
    EXPECT_FALSE(manager.end_iteration(
        make_report(2, kBest, 10, search::kScoreNone, 10, 100, 0.0, 2)));

    manager.init(make_clock_limits(Color::White, 3600000, 0, std::nullopt), Color::White, 0, 0);
    EXPECT_TRUE(manager.end_iteration(
        make_report(1, kBest, 10, search::kScoreNone, 10, 100, 0.0, 1)));
}

TEST(TimeManagerTest, ProfileOneCapsASingleLegalMoveAtItsFixedTime) {
    const ParamGuard guard("tm_profile");
    ParamGuard::set("tm_profile", 1);
    const std::int64_t cap = search::params().sf_tm_single_ms;
    TimeManager manager;
    manager.new_game();
    manager.init(make_clock_limits(Color::White, 3600000, 0, std::nullopt), Color::White, 0, 0);
    EXPECT_FALSE(manager.end_iteration(
        make_report(10, kBest, 10, search::kScoreNone, 10, 100, 0.0, 1)));
    wait_until_budget_ms(manager, cap + 1);
    EXPECT_TRUE(manager.end_iteration(
        make_report(11, kBest, 10, search::kScoreNone, 10, 100, 0.0, 1)));
}

TEST(TimeManagerTest, GenerousClockDoesNotStopAfterTheFirstIterations) {
    TimeManager manager;
    manager.new_game();
    manager.init(make_clock_limits(Color::Black, 3600000, 10000, std::nullopt), Color::Black, 20,
                 30);
    for (int depth = 1; depth <= 20; ++depth) {
        EXPECT_FALSE(manager.end_iteration(
            make_report(depth, kBest, 15, search::kScoreNone, 100, 1000, 0.0, 30)))
            << depth;
    }
    EXPECT_FALSE(manager.should_stop_hard());
}

// Soft-limit multiplier of profile 0. With movetime 1000 the optimum and
// the maximum are both 1000 ms, so the scaled soft limit is optimum * product, capped at 1000. The
// helper reports ten iterations of the same best move with the score equal to its running average
// (so the move and the evaluation are as stable as they can be) and then evaluates the decision at
// 345 ms of elapsed budget time.
//   nodes_factor      max(2.7168 - 2.2669 * best_nodes / total_nodes, 0.563)
//   pv_stability      max(1.25 - 0.05 * same-best iterations, 0.85)   (0.85 after nine)
//   eval_stability    max(1.2 - 0.04 * stable iterations, 0.88)       (0.88 after ten)
//   score_trend       clamp(0.8 + 0.05 * (previous best score - score), 0.8, 1.45), 1.0 when there
//                     is no previous search
//   move stability    1 + best_move_changes / 4
struct SoftStopScenario {
    bool previous_search = true;   // false: ucinewgame (new_game) before the search
    std::uint64_t best_nodes = 1000;
    double changes = 0.0;
};

bool soft_stop_at_345ms(const SoftStopScenario& scenario) {
    constexpr search::Score kScore = 50;
    TimeManager manager;
    manager.new_game();
    SearchLimits limits;
    limits.movetime = 1000;
    // A first search leaves its score behind as the previous search's score.
    manager.init(limits, Color::White, 0, 0);
    (void)manager.end_iteration(make_report(2, kBest, kScore, kScore, 1000, 1000, 0.0, 30));
    if (!scenario.previous_search) manager.new_game();
    manager.init(limits, Color::White, 0, 0);
    for (int depth = 1; depth <= 9; ++depth) {
        (void)manager.end_iteration(make_report(depth, kBest, kScore, kScore, scenario.best_nodes,
                                                1000, scenario.changes, 30));
    }
    wait_until_budget_ms(manager, 345);
    return manager.end_iteration(
        make_report(10, kBest, kScore, kScore, scenario.best_nodes, 1000, scenario.changes, 30));
}

TEST(TimeManagerTest, SoftStopMultiplierShrinksTheLimitForAStableSearch) {
    // 0.563 * 0.85 * 0.88 * 0.8 * 1.0 = 0.3369: the soft limit is 336.9 ms, already passed at 345.
    EXPECT_TRUE(soft_stop_at_345ms(SoftStopScenario{}));
}

TEST(TimeManagerTest, SoftStopMultiplierIsLargerWithoutAPreviousSearch) {
    // No previous score: score_trend is 1.0, so the soft limit is 0.4212 * 1000 = 421.2 ms, which
    // 345 ms has not reached.
    SoftStopScenario scenario;
    scenario.previous_search = false;
    EXPECT_FALSE(soft_stop_at_345ms(scenario));
}

TEST(TimeManagerTest, SoftStopMultiplierGrowsWhenTheBestMoveKeepsChanging) {
    // best_move_changes 8 gives a factor of 3, so the soft limit is capped at the 1000 ms maximum.
    SoftStopScenario scenario;
    scenario.changes = 8.0;
    EXPECT_FALSE(soft_stop_at_345ms(scenario));
}

TEST(TimeManagerTest, SoftStopMultiplierGrowsWhenTheBestMoveGetsLittleOfTheEffort) {
    // A best move with no nodes of its own: nodes_factor 2.7168 instead of 0.563.
    SoftStopScenario scenario;
    scenario.best_nodes = 0;
    EXPECT_FALSE(soft_stop_at_345ms(scenario));
}

TEST(TimeManagerTest, SoftStopNeverPassesTheMaximum) {
    // Whatever the multiplier, the search stops once the maximum is reached.
    TimeManager manager;
    manager.new_game();
    SearchLimits limits;
    limits.movetime = 60;
    manager.init(limits, Color::White, 0, 0);
    for (int depth = 1; depth <= 5; ++depth) {
        (void)manager.end_iteration(make_report(depth, kBest, 0,
                                                search::kScoreNone, 0, 1000, 20.0, 30));
    }
    wait_until_budget_ms(manager, 60);
    EXPECT_TRUE(manager.end_iteration(
        make_report(6, kBest, 0, search::kScoreNone, 0, 1000, 20.0, 30)));
}

// ---- o2o_ switches: off by default, and off means exactly the old limits ----------------------

// Limits of a grid of clocks (with and without movestogo), in a fixed order.
std::vector<std::int64_t> grid_limits() {
    std::vector<std::int64_t> out;
    TimeManager manager;
    manager.new_game();
    for (const Color us : kColors) {
        for (const std::int64_t time : kTimesMs) {
            for (const std::int64_t inc : {std::int64_t{0}, std::int64_t{100}, std::int64_t{5000}}) {
                for (const int ply : {0, 40, 200}) {
                    manager.init(make_clock_limits(us, time, inc, std::nullopt), us, ply, 30);
                    out.push_back(manager.optimum_ms());
                    out.push_back(manager.maximum_ms());
                    for (const int moves_to_go : kMovesToGo) {
                        manager.init(make_clock_limits(us, time, inc, moves_to_go), us, ply, 30);
                        out.push_back(manager.optimum_ms());
                        out.push_back(manager.maximum_ms());
                    }
                }
            }
        }
    }
    return out;
}

TEST(TimeManagerTest, NewTimeSwitchesAreOffByDefault) {
    EXPECT_EQ(search::params().o2o_tm_mtg_cap, 0);
    EXPECT_EQ(search::params().o2o_tm_movetime_full, 0);
}

TEST(TimeManagerTest, MovesToGoCapOffIgnoresItsShare) {
    const ParamGuard guard("o2o_tm_mtg_hard_pct");
    const std::vector<std::int64_t> reference = grid_limits();
    ParamGuard::set("o2o_tm_mtg_hard_pct", 20);
    EXPECT_EQ(grid_limits(), reference);
    ParamGuard::set("o2o_tm_mtg_hard_pct", 100);
    EXPECT_EQ(grid_limits(), reference);
}

TEST(TimeManagerTest, MovesToGoCapLimitsTheHardLimitBeforeTheLastMove) {
    const ParamGuard guard("o2o_tm_mtg_cap");
    TimeManager manager;
    manager.new_game();
    // Off: 5 moves to go on 60 s gives base 12000 and hard min(5 * 12000, 60000) - 15.
    manager.init(make_clock_limits(Color::White, 60000, 0, 5), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 11985);
    EXPECT_EQ(manager.maximum_ms(), 59985);

    // On: hard is at most 60% of the clock, 36000 - 15; the optimum is unchanged.
    ParamGuard::set("o2o_tm_mtg_cap", 1);
    manager.init(make_clock_limits(Color::White, 60000, 0, 5), Color::White, 0, 0);
    EXPECT_EQ(manager.optimum_ms(), 11985);
    EXPECT_EQ(manager.maximum_ms(), 35985);

    // The last move before the control may still use everything.
    manager.init(make_clock_limits(Color::White, 1000, 0, 1), Color::White, 0, 0);
    EXPECT_EQ(manager.maximum_ms(), 985);

    // The limits stay within the clock on the whole grid.
    for (const Color us : kColors) {
        for (const std::int64_t time : kTimesMs) {
            for (const std::int64_t inc : kIncrementsMs) {
                for (const int moves_to_go : kMovesToGo) {
                    manager.init(make_clock_limits(us, time, inc, moves_to_go), us, 40, 30);
                    expect_limits_within_clock(
                        manager, time, 30, "mtg cap " + describe(us, time, inc, moves_to_go, 30, 40));
                }
            }
        }
    }
}

TEST(TimeManagerTest, MovetimeFullSwitchNeverChangesTheLimits) {
    const ParamGuard guard("o2o_tm_movetime_full");
    const std::vector<std::int64_t> reference = grid_limits();
    ParamGuard::set("o2o_tm_movetime_full", 1);
    // The switch acts only in end_iteration: the limits themselves are the same either way.
    EXPECT_EQ(grid_limits(), reference);
}

TEST(TimeManagerTest, MovetimeFullSwitchStopsOnlyAtTheMovetime) {
    const ParamGuard guard("o2o_tm_movetime_full");
    const ParamGuard profile_guard("tm_profile");
    // Off: the stable search of SoftStopMultiplierShrinksTheLimitForAStableSearch stops early.
    EXPECT_TRUE(soft_stop_at_345ms(SoftStopScenario{}));
    // On: it does not, with either profile.
    ParamGuard::set("o2o_tm_movetime_full", 1);
    EXPECT_FALSE(soft_stop_at_345ms(SoftStopScenario{}));
    ParamGuard::set("tm_profile", 1);
    EXPECT_FALSE(soft_stop_at_345ms(SoftStopScenario{}));
    ParamGuard::set("tm_profile", 0);

    // One legal move still stops at once.
    TimeManager manager;
    manager.new_game();
    SearchLimits limits;
    limits.movetime = 1000;
    manager.init(limits, Color::White, 0, 0);
    EXPECT_TRUE(
        manager.end_iteration(make_report(1, kBest, 10, search::kScoreNone, 10, 100, 0.0, 1)));

    // A clock search keeps its soft limit: past the maximum it stops.
    manager.init(make_clock_limits(Color::White, 100, 0, std::nullopt), Color::White, 0, 0);
    wait_until_budget_ms(manager, manager.maximum_ms());
    EXPECT_TRUE(
        manager.end_iteration(make_report(2, kBest, 10, search::kScoreNone, 10, 100, 0.0, 30)));
}

// restart_clock() (called on ponderhit) restarts only the budget clock; elapsed_ms() keeps
// counting from the start of the search, so reported time and nps stay correct.
TEST(TimeManagerTest, RestartClockResetsOnlyTheBudgetClock) {
    TimeManager manager;
    manager.init(make_clock_limits(Color::White, 60000, 0, std::nullopt), Color::White, 0, 0);
    EXPECT_GE(manager.elapsed_ms(), 0);
    EXPECT_LT(manager.elapsed_ms(), 1000);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_GE(manager.elapsed_ms(), 25);
    EXPECT_GE(manager.budget_elapsed_ms(), 25);
    manager.restart_clock();
    EXPECT_LT(manager.budget_elapsed_ms(), 25);
    EXPECT_GE(manager.elapsed_ms(), 25);
}

}  // namespace
}  // namespace mm::test
