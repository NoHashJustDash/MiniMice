// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tools/pgnstats/pgn_stats.h"

namespace mm::test {
namespace {

using tools::pgnstats::EngineStats;
using tools::pgnstats::GameRecord;
using tools::pgnstats::MoveComment;
using tools::pgnstats::Report;

// ---- parse_move_comment -----------------------------------------------------------------------

TEST(PgnStatsTest, CommentBook) {
    const std::optional<MoveComment> comment = tools::pgnstats::parse_move_comment("book");
    ASSERT_TRUE(comment.has_value());
    EXPECT_TRUE(comment->book);
    EXPECT_FALSE(comment->has_eval);
    EXPECT_FALSE(comment->mate);
}

TEST(PgnStatsTest, CommentWithPositiveEval) {
    const auto comment = tools::pgnstats::parse_move_comment("+0.36/12 0.240s");
    ASSERT_TRUE(comment.has_value());
    EXPECT_FALSE(comment->book);
    EXPECT_TRUE(comment->has_eval);
    EXPECT_FALSE(comment->mate);
    EXPECT_NEAR(comment->eval_pawns, 0.36, 1e-9);
    EXPECT_EQ(comment->depth, 12);
    EXPECT_NEAR(comment->seconds, 0.240, 1e-9);
}

TEST(PgnStatsTest, CommentWithNegativeEval) {
    const auto comment = tools::pgnstats::parse_move_comment("-0.29/17 0.596s");
    ASSERT_TRUE(comment.has_value());
    EXPECT_TRUE(comment->has_eval);
    EXPECT_FALSE(comment->mate);
    EXPECT_NEAR(comment->eval_pawns, -0.29, 1e-9);
    EXPECT_EQ(comment->depth, 17);
    EXPECT_NEAR(comment->seconds, 0.596, 1e-9);
}

TEST(PgnStatsTest, CommentWithUnsignedZeroEval) {
    const auto comment = tools::pgnstats::parse_move_comment("0.00/21 0.368s");
    ASSERT_TRUE(comment.has_value());
    EXPECT_TRUE(comment->has_eval);
    EXPECT_FALSE(comment->mate);
    EXPECT_NEAR(comment->eval_pawns, 0.0, 1e-9);
    EXPECT_EQ(comment->depth, 21);
    EXPECT_NEAR(comment->seconds, 0.368, 1e-9);
}

TEST(PgnStatsTest, CommentWithMateScores) {
    const auto winning = tools::pgnstats::parse_move_comment("+M3/127 0.004s");
    ASSERT_TRUE(winning.has_value());
    EXPECT_TRUE(winning->has_eval);
    EXPECT_TRUE(winning->mate);
    EXPECT_EQ(winning->mate_in, 3);
    EXPECT_NEAR(winning->eval_pawns, 100.0, 1e-9);
    EXPECT_EQ(winning->depth, 127);
    EXPECT_NEAR(winning->seconds, 0.004, 1e-9);

    const auto losing = tools::pgnstats::parse_move_comment("-M2/4 0.000s");
    ASSERT_TRUE(losing.has_value());
    EXPECT_TRUE(losing->has_eval);
    EXPECT_TRUE(losing->mate);
    EXPECT_EQ(losing->mate_in, -2);
    EXPECT_NEAR(losing->eval_pawns, -100.0, 1e-9);
    EXPECT_EQ(losing->depth, 4);
    EXPECT_NEAR(losing->seconds, 0.0, 1e-9);
}

TEST(PgnStatsTest, CommentWithTerminationSuffix) {
    const auto comment = tools::pgnstats::parse_move_comment("+M1/127 0.003s, White mates");
    ASSERT_TRUE(comment.has_value());
    EXPECT_TRUE(comment->mate);
    EXPECT_EQ(comment->mate_in, 1);
    EXPECT_EQ(comment->depth, 127);
    EXPECT_NEAR(comment->seconds, 0.003, 1e-9);
}

TEST(PgnStatsTest, GarbageCommentIsNullopt) {
    EXPECT_FALSE(tools::pgnstats::parse_move_comment("").has_value());
    EXPECT_FALSE(tools::pgnstats::parse_move_comment("hello world").has_value());
    EXPECT_FALSE(tools::pgnstats::parse_move_comment("+0.36").has_value());
    EXPECT_FALSE(tools::pgnstats::parse_move_comment("+0.36/twelve 0.240s").has_value());
    EXPECT_FALSE(tools::pgnstats::parse_move_comment("12/0.3").has_value());
}

// ---- parse_pgn --------------------------------------------------------------------------------

constexpr std::string_view kTwoGamePgn = R"PGN([Event "Test match"]
[Site "?"]
[White "plus"]
[Black "minus"]
[Result "1-0"]
[Termination "normal"]

1. e4 {book} e5 {book} 2. Qh5 {+0.30/12 0.100s} Nc6 {-0.25/15 0.200s} 3. Qxf7#
{+M1/127 0.003s, White mates} 1-0

[Event "Test match"]
[Site "?"]
[White "minus"]
[Black "plus"]
[Result "1/2-1/2"]
[PlyCount "4"]
[Termination "adjudication"]

1. d4 {0.00/20 0.100s} d5 {0.00/21 0.110s} 2. c4 {+0.05/19 0.120s} c6 {0.00/22 0.130s}
1/2-1/2
)PGN";

TEST(PgnStatsTest, ParsesATwoGameFile) {
    const auto parsed = tools::pgnstats::parse_pgn(kTwoGamePgn);
    ASSERT_TRUE(parsed) << (parsed ? "" : parsed.error());
    const std::vector<GameRecord>& games = parsed.value();
    ASSERT_EQ(games.size(), 2U);

    const GameRecord& first = games[0];
    EXPECT_EQ(first.white, "plus");
    EXPECT_EQ(first.black, "minus");
    EXPECT_EQ(first.result, "1-0");
    EXPECT_EQ(first.plies, 5);
    EXPECT_EQ(first.termination, "White mates");
    ASSERT_EQ(first.moves.size(), 5U);
    EXPECT_TRUE(first.moves[0].book);
    EXPECT_TRUE(first.moves[1].book);
    EXPECT_FALSE(first.moves[2].book);
    EXPECT_TRUE(first.moves[2].has_eval);
    EXPECT_NEAR(first.moves[2].eval_pawns, 0.30, 1e-9);
    EXPECT_EQ(first.moves[2].depth, 12);
    EXPECT_NEAR(first.moves[3].eval_pawns, -0.25, 1e-9);
    EXPECT_EQ(first.moves[3].depth, 15);
    EXPECT_TRUE(first.moves[4].mate);
    EXPECT_EQ(first.moves[4].mate_in, 1);

    const GameRecord& second = games[1];
    EXPECT_EQ(second.white, "minus");
    EXPECT_EQ(second.black, "plus");
    EXPECT_EQ(second.result, "1/2-1/2");
    EXPECT_EQ(second.plies, 4);
    EXPECT_EQ(second.termination, "adjudication");
    ASSERT_EQ(second.moves.size(), 4U);
    EXPECT_FALSE(second.moves[0].book);
    EXPECT_NEAR(second.moves[2].eval_pawns, 0.05, 1e-9);
    EXPECT_EQ(second.moves[2].depth, 19);
    EXPECT_NEAR(second.moves[3].seconds, 0.130, 1e-9);
}

TEST(PgnStatsTest, EmptyInputGivesNoGames) {
    const auto parsed = tools::pgnstats::parse_pgn("");
    if (parsed) {
        EXPECT_TRUE(parsed.value().empty());
    }
}

// ---- analyse ----------------------------------------------------------------------------------

MoveComment search_move(double eval_pawns, int depth, double seconds) {
    MoveComment comment;
    comment.has_eval = true;
    comment.eval_pawns = eval_pawns;
    comment.depth = depth;
    comment.seconds = seconds;
    return comment;
}

GameRecord make_game(const std::string& white, const std::string& black, const std::string& result,
                     const std::string& termination, std::vector<MoveComment> moves) {
    GameRecord game;
    game.white = white;
    game.black = black;
    game.result = result;
    game.termination = termination;
    game.plies = static_cast<int>(moves.size());
    game.moves = std::move(moves);
    return game;
}

// Game A: "plus" (White) beats "minus". Game B: a draw with "minus" as White.
// Evals are from the mover's view, in pawns.
std::vector<GameRecord> tiny_sample() {
    std::vector<GameRecord> games;
    games.push_back(make_game("plus", "minus", "1-0", "White mates",
                              {search_move(0.50, 10, 0.1), search_move(-0.40, 12, 0.2),
                               search_move(0.60, 14, 0.3), search_move(-0.70, 16, 0.4)}));
    games.push_back(make_game("minus", "plus", "1/2-1/2", "Draw by 3-fold repetition",
                              {search_move(0.00, 8, 0.1), search_move(0.50, 10, 0.1),
                               search_move(-0.50, 9, 0.1)}));
    return games;
}

const EngineStats* find_engine(const Report& report, std::string_view name) {
    for (const EngineStats& engine : report.engines) {
        if (engine.name == name) return &engine;
    }
    return nullptr;
}

TEST(PgnStatsTest, AnalyseCountsResultsAndMeanDepth) {
    const Report report = tools::pgnstats::analyse(tiny_sample(), "plus");
    EXPECT_EQ(report.games, 2);
    EXPECT_NEAR(report.mean_plies, 3.5, 1e-9);
    EXPECT_EQ(report.focus, "plus");
    ASSERT_EQ(report.engines.size(), 2U);
    EXPECT_EQ(report.engines[0].name, "plus");
    EXPECT_EQ(report.engines[1].name, "minus");

    const EngineStats* plus = find_engine(report, "plus");
    const EngineStats* minus = find_engine(report, "minus");
    ASSERT_NE(plus, nullptr);
    ASSERT_NE(minus, nullptr);

    EXPECT_EQ(plus->wins, 1);
    EXPECT_EQ(plus->losses, 0);
    EXPECT_EQ(plus->draws, 1);
    EXPECT_EQ(minus->wins, 0);
    EXPECT_EQ(minus->losses, 1);
    EXPECT_EQ(minus->draws, 1);

    // plus searched at depths 10, 14 (game A) and 10 (game B); minus at 12, 16, 8 and 9.
    EXPECT_EQ(plus->moves, 3U);
    EXPECT_EQ(minus->moves, 4U);
    EXPECT_NEAR(plus->mean_depth, (10.0 + 14.0 + 10.0) / 3.0, 1e-9);
    EXPECT_NEAR(minus->mean_depth, (12.0 + 16.0 + 8.0 + 9.0) / 4.0, 1e-9);
    EXPECT_NEAR(plus->mean_seconds, (0.1 + 0.3 + 0.1) / 3.0, 1e-9);
    EXPECT_NEAR(minus->mean_seconds, (0.2 + 0.4 + 0.1 + 0.1) / 4.0, 1e-9);
}

TEST(PgnStatsTest, AnalyseEvalRatioAndTerminations) {
    const Report report = tools::pgnstats::analyse(tiny_sample(), "plus");
    // Pairs (plus move, minus reply): A ply 1-2: 0.50 / 0.40 = 1.25; A ply 3-4: 0.60 / 0.70;
    // B ply 2-3: 0.50 / 0.50 = 1.0. The median of {0.857.., 1.0, 1.25} is 1.0.
    EXPECT_EQ(report.eval_ratio_samples, 3U);
    EXPECT_NEAR(report.eval_ratio_median, 1.0, 1e-9);

    // The focus engine won game A and drew game B, where "minus" never reached +1.5.
    EXPECT_EQ(report.decisive_games, 0);

    ASSERT_EQ(report.terminations.size(), 2U);
    int total = 0;
    for (const auto& entry : report.terminations) {
        total += entry.second;
    }
    EXPECT_EQ(total, 2);
}

TEST(PgnStatsTest, FormatReportMentionsTheEngines) {
    const Report report = tools::pgnstats::analyse(tiny_sample(), "plus");
    const std::string text = tools::pgnstats::format_report(report);
    EXPECT_FALSE(text.empty());
    EXPECT_NE(text.find("plus"), std::string::npos);
    EXPECT_NE(text.find("minus"), std::string::npos);
}

}  // namespace
}  // namespace mm::test
