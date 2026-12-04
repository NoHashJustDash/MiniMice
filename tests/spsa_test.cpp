// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tools/spsa/match_runner.h"
#include "tools/spsa/spsa.h"

namespace mm::test {
namespace {

using tools::spsa::EngineOption;
using tools::spsa::MatchConfig;
using tools::spsa::ParamSpec;
using tools::spsa::Perturbation;
using tools::spsa::Schedule;
using tools::spsa::State;

constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;

// Reference splitmix64 from the contract; the test re-derives the perturbation signs with it.
std::uint64_t splitmix64(std::uint64_t& x) {
    x += kGolden;
    std::uint64_t z = x;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

std::string valid_line(const std::string& name) {
    return name + ", int, 5, 0, 10, 1, 0.01\n";
}

bool contains(const std::string& text, std::string_view needle) {
    return text.find(needle) != std::string::npos;
}

ParamSpec make_spec(const std::string& name, bool is_int, double start, double min, double max,
                    double c_end, double r_end) {
    ParamSpec spec;
    spec.name = name;
    spec.is_int = is_int;
    spec.start = start;
    spec.min = min;
    spec.max = max;
    spec.c_end = c_end;
    spec.r_end = r_end;
    return spec;
}

// Wide ranges so ordinary steps never touch a bound, plus one narrow int parameter.
std::vector<ParamSpec> sample_params() {
    return {
        make_spec("x", true, 500.0, 0.0, 1000.0, 2.0, 0.002),
        make_spec("y", false, 0.5, 0.0, 1.0, 0.1, 0.002),
        make_spec("z", true, 1.5, 0.0, 3.0, 5.0, 0.002),
        make_spec("w", true, 120.0, 0.0, 1000.0, 4.0, 0.002),
    };
}

Schedule sample_schedule() {
    Schedule schedule;
    schedule.iterations = 100;
    return schedule;
}

// ---- parse_param_file -------------------------------------------------------------------------

TEST(SpsaTest, ParseParamFileAcceptsCommentsAndBlankLines) {
    const std::string text =
        "# tuning set\n"
        "\n"
        "  lmr_quiet_base , int, 105, -100, 300, 10, 0.002\n"
        "   # indented comment\n"
        "lmr_div,float,2.15,1.0,5.0,0.1,0.005\n"
        "\n";
    const auto parsed = tools::spsa::parse_param_file(text);
    ASSERT_TRUE(parsed) << (parsed ? "" : parsed.error());
    const std::vector<ParamSpec>& specs = parsed.value();
    ASSERT_EQ(specs.size(), 2U);

    EXPECT_EQ(specs[0].name, "lmr_quiet_base");
    EXPECT_TRUE(specs[0].is_int);
    EXPECT_DOUBLE_EQ(specs[0].start, 105.0);
    EXPECT_DOUBLE_EQ(specs[0].min, -100.0);
    EXPECT_DOUBLE_EQ(specs[0].max, 300.0);
    EXPECT_DOUBLE_EQ(specs[0].c_end, 10.0);
    EXPECT_DOUBLE_EQ(specs[0].r_end, 0.002);

    EXPECT_EQ(specs[1].name, "lmr_div");
    EXPECT_FALSE(specs[1].is_int);
    EXPECT_DOUBLE_EQ(specs[1].start, 2.15);
    EXPECT_DOUBLE_EQ(specs[1].min, 1.0);
    EXPECT_DOUBLE_EQ(specs[1].max, 5.0);
    EXPECT_DOUBLE_EQ(specs[1].c_end, 0.1);
    EXPECT_DOUBLE_EQ(specs[1].r_end, 0.005);
}

void expect_parse_error(const std::string& text, int line, const char* what) {
    const auto parsed = tools::spsa::parse_param_file(text);
    ASSERT_FALSE(parsed) << what << ": expected a failure";
    EXPECT_TRUE(contains(parsed.error(), std::to_string(line)))
        << what << ": the error must name line " << line << ", got: " << parsed.error();
}

TEST(SpsaTest, ParseParamFileRejectsEachMalformedLineWithItsNumber) {
    const std::string head = valid_line("a") + "# note\n";  // lines 1 and 2
    expect_parse_error(head + "b, int, 5, 0, 10, 1\n", 3, "too few fields");
    expect_parse_error(head + "b, int, 5, 0, 10, 1, 0.01, 7\n", 3, "too many fields");
    expect_parse_error(head + "b, long, 5, 0, 10, 1, 0.01\n", 3, "unknown type");
    expect_parse_error(head + "b, int, five, 0, 10, 1, 0.01\n", 3, "non-numeric start");
    expect_parse_error(head + "b, int, 5, 0, 10, 1, abc\n", 3, "non-numeric r_end");
    expect_parse_error(head + "b, int, 5, 10, 0, 1, 0.01\n", 3, "min > max");
    expect_parse_error(head + "b, int, 50, 0, 10, 1, 0.01\n", 3, "start above max");
    expect_parse_error(head + "b, int, -5, 0, 10, 1, 0.01\n", 3, "start below min");
    expect_parse_error(head + "b, int, 5, 0, 10, 0, 0.01\n", 3, "c_end zero");
    expect_parse_error(head + "b, int, 5, 0, 10, -1, 0.01\n", 3, "c_end negative");
    expect_parse_error(head + "b, int, 5, 0, 10, 1, 0\n", 3, "r_end zero");
    expect_parse_error(head + "b, int, 5, 0, 10, 1, -0.5\n", 3, "r_end negative");
    expect_parse_error(head + valid_line("b") + valid_line("a"), 4, "duplicate name");
}

TEST(SpsaTest, ParseParamFileRejectsAnEmptyFile) {
    EXPECT_FALSE(tools::spsa::parse_param_file(""));
    EXPECT_FALSE(tools::spsa::parse_param_file("\n\n"));
    EXPECT_FALSE(tools::spsa::parse_param_file("# only a comment\n   \n# another\n"));
}

// ---- Schedule ---------------------------------------------------------------------------------

TEST(SpsaTest, ScheduleMatchesHandComputedValues) {
    const ParamSpec spec = make_spec("p", true, 50.0, 0.0, 100.0, 2.0, 0.002);
    const Schedule schedule = sample_schedule();
    const double n = 100.0;
    const double big_a = schedule.a_ratio * n;
    const double c = spec.c_end * std::pow(n, schedule.gamma);
    const double a_end = spec.r_end * spec.c_end * spec.c_end;
    const double a = a_end * std::pow(big_a + n, schedule.alpha);

    for (const int k : {0, 1, 10, 57, 99}) {
        const double expected_c = c / std::pow(static_cast<double>(k) + 1.0, schedule.gamma);
        const double expected_a = a / std::pow(big_a + static_cast<double>(k) + 1.0, schedule.alpha);
        EXPECT_NEAR(tools::spsa::c_at(spec, schedule, k), expected_c, 1e-9) << k;
        EXPECT_NEAR(tools::spsa::a_at(spec, schedule, k), expected_a, 1e-9) << k;
    }

    // At the last iteration the gains reach the configured end values.
    EXPECT_NEAR(tools::spsa::c_at(spec, schedule, schedule.iterations - 1),
                spec.c_end * std::pow(n / n, schedule.gamma), 1e-9);
    EXPECT_NEAR(tools::spsa::a_at(spec, schedule, schedule.iterations - 1),
                a_end * std::pow((big_a + n) / (big_a + n), schedule.alpha), 1e-9);
}

TEST(SpsaTest, ScheduleDecreasesOverTheRun) {
    const ParamSpec spec = make_spec("p", true, 50.0, 0.0, 100.0, 2.0, 0.002);
    const Schedule schedule = sample_schedule();
    for (int k = 1; k < schedule.iterations; ++k) {
        EXPECT_LT(tools::spsa::c_at(spec, schedule, k), tools::spsa::c_at(spec, schedule, k - 1));
        EXPECT_LT(tools::spsa::a_at(spec, schedule, k), tools::spsa::a_at(spec, schedule, k - 1));
    }
}

// ---- Perturbation -----------------------------------------------------------------------------

TEST(SpsaTest, InitialStateStartsAtTheStartValues) {
    const std::vector<ParamSpec> params = sample_params();
    const State state = tools::spsa::initial_state(params, 777);
    EXPECT_EQ(state.iteration, 0);
    EXPECT_EQ(state.seed, 777U);
    ASSERT_EQ(state.theta.size(), params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        EXPECT_DOUBLE_EQ(state.theta[i], params[i].start);
    }
}

TEST(SpsaTest, PerturbIsDeterministicAndSignsFollowSplitmix) {
    const std::vector<ParamSpec> params = sample_params();
    const Schedule schedule = sample_schedule();
    State state = tools::spsa::initial_state(params, 12345);
    state.iteration = 7;

    const Perturbation first = tools::spsa::perturb(params, state, schedule);
    const Perturbation second = tools::spsa::perturb(params, state, schedule);
    EXPECT_EQ(first.sign, second.sign);
    EXPECT_EQ(first.plus, second.plus);
    EXPECT_EQ(first.minus, second.minus);

    ASSERT_EQ(first.sign.size(), params.size());
    ASSERT_EQ(first.plus.size(), params.size());
    ASSERT_EQ(first.minus.size(), params.size());

    std::uint64_t rng = state.seed ^ (kGolden * static_cast<std::uint64_t>(state.iteration + 1));
    for (std::size_t i = 0; i < params.size(); ++i) {
        const int expected_sign = (splitmix64(rng) & 1U) != 0U ? 1 : -1;
        EXPECT_EQ(first.sign[i], expected_sign) << params[i].name;
    }
}

TEST(SpsaTest, PerturbClampsAndRoundsIntegerParameters) {
    const std::vector<ParamSpec> params = sample_params();
    const Schedule schedule = sample_schedule();
    for (const int iteration : {0, 1, 2, 9, 40}) {
        State state = tools::spsa::initial_state(params, 99);
        state.iteration = iteration;
        const Perturbation pert = tools::spsa::perturb(params, state, schedule);
        for (std::size_t i = 0; i < params.size(); ++i) {
            const ParamSpec& spec = params[i];
            EXPECT_TRUE(pert.sign[i] == 1 || pert.sign[i] == -1) << spec.name;
            EXPECT_GE(pert.plus[i], spec.min) << spec.name;
            EXPECT_LE(pert.plus[i], spec.max) << spec.name;
            EXPECT_GE(pert.minus[i], spec.min) << spec.name;
            EXPECT_LE(pert.minus[i], spec.max) << spec.name;

            const double c_k = tools::spsa::c_at(spec, schedule, iteration);
            const double delta = c_k * static_cast<double>(pert.sign[i]);
            double expected_plus = std::clamp(state.theta[i] + delta, spec.min, spec.max);
            double expected_minus = std::clamp(state.theta[i] - delta, spec.min, spec.max);
            if (spec.is_int) {
                expected_plus = std::clamp(std::round(expected_plus), spec.min, spec.max);
                expected_minus = std::clamp(std::round(expected_minus), spec.min, spec.max);
                EXPECT_DOUBLE_EQ(pert.plus[i], std::round(pert.plus[i])) << spec.name;
                EXPECT_DOUBLE_EQ(pert.minus[i], std::round(pert.minus[i])) << spec.name;
            }
            EXPECT_NEAR(pert.plus[i], expected_plus, 1e-9) << spec.name;
            EXPECT_NEAR(pert.minus[i], expected_minus, 1e-9) << spec.name;
        }
    }
}

TEST(SpsaTest, PerturbOfNarrowParameterHitsBothBounds) {
    // "z" has a step far larger than its range [0, 3]: one side is always max, the other min.
    const std::vector<ParamSpec> params = {make_spec("z", true, 0.0, 0.0, 3.0, 5.0, 0.002)};
    const Schedule schedule = sample_schedule();
    for (int iteration = 0; iteration < 8; ++iteration) {
        State state = tools::spsa::initial_state(params, 5);
        state.iteration = iteration;
        const Perturbation pert = tools::spsa::perturb(params, state, schedule);
        const double expected_plus = pert.sign[0] > 0 ? 3.0 : 0.0;
        const double expected_minus = pert.sign[0] > 0 ? 0.0 : 3.0;
        EXPECT_DOUBLE_EQ(pert.plus[0], expected_plus) << iteration;
        EXPECT_DOUBLE_EQ(pert.minus[0], expected_minus) << iteration;
    }
}

TEST(SpsaTest, DifferentSeedsGiveDifferentSigns) {
    std::vector<ParamSpec> params;
    for (int i = 0; i < 32; ++i) {
        params.push_back(make_spec("p" + std::to_string(i), true, 500.0, 0.0, 1000.0, 2.0, 0.002));
    }
    const Schedule schedule = sample_schedule();
    const Perturbation a = tools::spsa::perturb(params, tools::spsa::initial_state(params, 1), schedule);
    const Perturbation b = tools::spsa::perturb(params, tools::spsa::initial_state(params, 2), schedule);
    EXPECT_NE(a.sign, b.sign);
}

// ---- apply_result -----------------------------------------------------------------------------

TEST(SpsaTest, ApplyResultMovesThetaTowardThePlusEngineOnAWin) {
    const std::vector<ParamSpec> params = sample_params();
    const Schedule schedule = sample_schedule();
    State state = tools::spsa::initial_state(params, 31337);
    const State before = state;
    const Perturbation pert = tools::spsa::perturb(params, state, schedule);
    const double result = 10.0;
    tools::spsa::apply_result(params, state, schedule, pert, result);

    EXPECT_EQ(state.iteration, before.iteration + 1);
    EXPECT_EQ(state.seed, before.seed);
    ASSERT_EQ(state.theta.size(), params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        const ParamSpec& spec = params[i];
        const double a_k = tools::spsa::a_at(spec, schedule, before.iteration);
        const double c_k = tools::spsa::c_at(spec, schedule, before.iteration);
        const double expected = std::clamp(
            before.theta[i] + a_k * result * static_cast<double>(pert.sign[i]) / c_k, spec.min,
            spec.max);
        EXPECT_NEAR(state.theta[i], expected, 1e-9) << spec.name;
        if (pert.sign[i] > 0) {
            EXPECT_GT(state.theta[i], before.theta[i]) << spec.name;
        } else {
            EXPECT_LT(state.theta[i], before.theta[i]) << spec.name;
        }
    }
}

TEST(SpsaTest, ApplyResultMovesThetaAwayFromThePlusEngineOnALoss) {
    const std::vector<ParamSpec> params = sample_params();
    const Schedule schedule = sample_schedule();
    State state = tools::spsa::initial_state(params, 31337);
    const State before = state;
    const Perturbation pert = tools::spsa::perturb(params, state, schedule);
    tools::spsa::apply_result(params, state, schedule, pert, -10.0);

    EXPECT_EQ(state.iteration, before.iteration + 1);
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (pert.sign[i] > 0) {
            EXPECT_LT(state.theta[i], before.theta[i]) << params[i].name;
        } else {
            EXPECT_GT(state.theta[i], before.theta[i]) << params[i].name;
        }
    }
}

TEST(SpsaTest, ApplyResultOfZeroLeavesThetaAndClampsHugeResults) {
    const std::vector<ParamSpec> params = sample_params();
    const Schedule schedule = sample_schedule();
    {
        State state = tools::spsa::initial_state(params, 4);
        const State before = state;
        const Perturbation pert = tools::spsa::perturb(params, state, schedule);
        tools::spsa::apply_result(params, state, schedule, pert, 0.0);
        EXPECT_EQ(state.iteration, 1);
        for (std::size_t i = 0; i < params.size(); ++i) {
            EXPECT_NEAR(state.theta[i], before.theta[i], 1e-12) << params[i].name;
        }
    }
    {
        State state = tools::spsa::initial_state(params, 4);
        const Perturbation pert = tools::spsa::perturb(params, state, schedule);
        tools::spsa::apply_result(params, state, schedule, pert, 1.0e9);
        for (std::size_t i = 0; i < params.size(); ++i) {
            const double bound = pert.sign[i] > 0 ? params[i].max : params[i].min;
            EXPECT_DOUBLE_EQ(state.theta[i], bound) << params[i].name;
        }
    }
    {
        State state = tools::spsa::initial_state(params, 4);
        const Perturbation pert = tools::spsa::perturb(params, state, schedule);
        tools::spsa::apply_result(params, state, schedule, pert, -1.0e9);
        for (std::size_t i = 0; i < params.size(); ++i) {
            const double bound = pert.sign[i] > 0 ? params[i].min : params[i].max;
            EXPECT_DOUBLE_EQ(state.theta[i], bound) << params[i].name;
        }
    }
}

// ---- State text format ------------------------------------------------------------------------

TEST(SpsaTest, StateRoundTripsThroughText) {
    const std::vector<ParamSpec> params = sample_params();
    State state = tools::spsa::initial_state(params, 0xFEDCBA9876543210ULL);
    state.iteration = 42;
    state.theta = {512.25, 0.375, 1.5, 98.125};

    const std::string text = tools::spsa::serialize_state(params, state);
    EXPECT_TRUE(contains(text, "iteration 42"));
    EXPECT_TRUE(contains(text, "theta x 512.250000"));

    const auto parsed = tools::spsa::parse_state(text, params);
    ASSERT_TRUE(parsed) << (parsed ? "" : parsed.error());
    EXPECT_EQ(parsed.value().iteration, 42);
    EXPECT_EQ(parsed.value().seed, 0xFEDCBA9876543210ULL);
    ASSERT_EQ(parsed.value().theta.size(), params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        EXPECT_NEAR(parsed.value().theta[i], state.theta[i], 1e-6) << params[i].name;
    }
}

TEST(SpsaTest, ParseStateRejectsMismatchedOrBrokenText) {
    const std::vector<ParamSpec> params = sample_params();
    State state = tools::spsa::initial_state(params, 9);
    state.iteration = 3;
    const std::string good = tools::spsa::serialize_state(params, state);
    ASSERT_TRUE(tools::spsa::parse_state(good, params));

    // A different parameter set (renamed) must be refused.
    std::vector<ParamSpec> renamed = params;
    renamed[1].name = "other";
    EXPECT_FALSE(tools::spsa::parse_state(good, renamed));

    // Same names in a different order must be refused.
    std::vector<ParamSpec> swapped = params;
    std::swap(swapped[0], swapped[1]);
    EXPECT_FALSE(tools::spsa::parse_state(good, swapped));

    // A parameter missing from the parameter list (or extra in the text) must be refused.
    std::vector<ParamSpec> shorter = params;
    shorter.pop_back();
    EXPECT_FALSE(tools::spsa::parse_state(good, shorter));

    // A line that does not parse must be refused.
    EXPECT_FALSE(tools::spsa::parse_state("iteration three\nseed 9\n", params));
    EXPECT_FALSE(tools::spsa::parse_state("", params));
}

TEST(SpsaTest, FormatValuesRoundsIntegersAndPrintsSixDecimalsForFloats) {
    const std::vector<ParamSpec> params = {
        make_spec("alpha", true, 110.0, 0.0, 200.0, 1.0, 0.01),
        make_spec("beta", false, 0.25, 0.0, 1.0, 0.1, 0.01),
        make_spec("gamma", true, 7.0, 0.0, 10.0, 1.0, 0.01),
    };
    const std::string text = tools::spsa::format_values(params, {109.6, 0.25, 6.4});
    EXPECT_TRUE(contains(text, "alpha=110")) << text;
    EXPECT_FALSE(contains(text, "alpha=109")) << text;
    EXPECT_TRUE(contains(text, "beta=0.250000")) << text;
    EXPECT_TRUE(contains(text, "gamma=6")) << text;
    EXPECT_FALSE(contains(text, "gamma=6.")) << text;
}

// ---- Match runner -----------------------------------------------------------------------------

TEST(SpsaMatchRunnerTest, ParsesTheLastGamesLine) {
    const std::string text =
        "Started game 1 of 400\n"
        "Games: 200, Wins: 60, Losses: 40, Draws: 100, Points: 110.0 (55.00 %)\n"
        "Finished game 201\n"
        "Games: 400, Wins: 134, Losses: 59, Draws: 207, Points: 237.5 (59.38 %)\n"
        "Finished match\n";
    const auto parsed = tools::spsa::parse_fastchess_output(text);
    ASSERT_TRUE(parsed) << (parsed ? "" : parsed.error());
    EXPECT_EQ(parsed.value().wins, 134);
    EXPECT_EQ(parsed.value().losses, 59);
    EXPECT_EQ(parsed.value().draws, 207);
}

TEST(SpsaMatchRunnerTest, RejectsTextWithoutASummaryOrWithInconsistentTotals) {
    EXPECT_FALSE(tools::spsa::parse_fastchess_output(""));
    EXPECT_FALSE(tools::spsa::parse_fastchess_output("Started game 1 of 400\nFinished match\n"));
    EXPECT_FALSE(tools::spsa::parse_fastchess_output("Games: lots, Wins: 1, Losses: 1, Draws: 1\n"));
    // 10 + 5 + 5 != 30.
    EXPECT_FALSE(tools::spsa::parse_fastchess_output(
        "Games: 30, Wins: 10, Losses: 5, Draws: 5, Points: 12.5 (41.67 %)\n"));
}

TEST(SpsaMatchRunnerTest, BuildsTheFastchessCommand) {
    MatchConfig cfg;
    cfg.fastchess = "fastchess";
    cfg.engine = "minimice";
    cfg.eval_file = "net.mmnnue";
    cfg.book = "book.epd";
    cfg.book_format = "epd";
    cfg.tc = "8+0.08";
    cfg.hash_mb = 16;
    cfg.threads = 1;
    cfg.concurrency = 2;
    cfg.pairs = 8;
    cfg.fixed_options.push_back(EngineOption{"Ponder", "false"});

    const std::vector<EngineOption> plus = {{"lmr_quiet_base", "110"}, {"rfp_d_mul", "80"}};
    const std::vector<EngineOption> minus = {{"lmr_quiet_base", "100"}, {"rfp_d_mul", "90"}};
    const std::string command =
        tools::spsa::build_fastchess_command(cfg, plus, minus, 42, "match.log");

    EXPECT_TRUE(contains(command, "-rounds 8 -games 2 -repeat")) << command;
    EXPECT_TRUE(contains(command, "name=plus")) << command;
    EXPECT_TRUE(contains(command, "name=minus")) << command;
    EXPECT_TRUE(contains(command, "option.lmr_quiet_base=110")) << command;
    EXPECT_TRUE(contains(command, "option.lmr_quiet_base=100")) << command;
    EXPECT_TRUE(contains(command, "option.rfp_d_mul=80")) << command;
    EXPECT_TRUE(contains(command, "option.EvalFile=net.mmnnue")) << command;
    EXPECT_TRUE(contains(command, "tc=8+0.08")) << command;
    EXPECT_TRUE(contains(command, "option.Hash=16")) << command;
    EXPECT_TRUE(contains(command, "option.Ponder=false")) << command;
    EXPECT_TRUE(contains(command, "-concurrency 2")) << command;
    EXPECT_TRUE(contains(command, "-srand 42")) << command;
    EXPECT_TRUE(contains(command, "match.log")) << command;
}

TEST(SpsaMatchRunnerTest, OmitsEvalFileWhenEmptyAndQuotesPathsWithSpaces) {
    MatchConfig cfg;
    cfg.fastchess = "fastchess";
    cfg.engine = "my engine";
    cfg.eval_file = "";
    cfg.book = "book.epd";
    cfg.pairs = 4;
    const std::vector<EngineOption> options = {{"lmr_quiet_base", "105"}};
    const std::string command =
        tools::spsa::build_fastchess_command(cfg, options, options, 1, "match.log");
    EXPECT_FALSE(contains(command, "EvalFile")) << command;
    EXPECT_TRUE(contains(command, "\"my engine\"")) << command;
    EXPECT_TRUE(contains(command, "-rounds 4 -games 2 -repeat")) << command;
}

}  // namespace
}  // namespace mm::test
