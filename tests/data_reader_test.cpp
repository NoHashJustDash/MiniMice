// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "data/lc0_reader.h"
#include "data/packed_position.h"
#include "util/config.h"

namespace mm::test {
namespace {

TEST(ConfigTest, ParsesKeyValueAndRejectsMalformed) {
    auto cfg = util::Config::parse_text(R"(
        # comment line
        shard_dir = /data/shards
        threads = 6
        lr = 0.001
        flag = true
    )");
    ASSERT_TRUE(cfg) << cfg.error();
    EXPECT_EQ(cfg.value().require_string("shard_dir").value(), "/data/shards");
    EXPECT_EQ(cfg.value().require_int("threads").value(), 6);
    EXPECT_NEAR(cfg.value().require_double("lr").value(), 0.001, 1e-12);
    EXPECT_TRUE(cfg.value().require_bool("flag").value());
    EXPECT_FALSE(cfg.value().require_string("missing"));

    EXPECT_FALSE(util::Config::parse_text("no_equals_sign"));
    EXPECT_FALSE(util::Config::parse_text("a = 1\na = 2\n"));
    EXPECT_FALSE(util::Config::parse_text("= value"));
}

TEST(DataReaderTest, PackedPositionRoundTripAndFeatures) {
    std::array<std::array<Bitboard, 6>, 2> bbs{};
    bbs[index(Color::White)][index(PieceType::King)] = bit(square(4, 0));
    bbs[index(Color::White)][index(PieceType::Pawn)] = bit(square(4, 3));
    bbs[index(Color::Black)][index(PieceType::King)] = bit(square(4, 7));
    bbs[index(Color::Black)][index(PieceType::Rook)] = bit(square(0, 7));

    const data::PackedPosition packed =
        data::pack_bitboards(bbs, Color::White, 2, 0.70f, 0.20f, 0.10f);
    EXPECT_EQ(std::popcount(packed.occupancy), 4);
    EXPECT_EQ(packed.stm, 0);
    EXPECT_EQ(packed.game_result, 2);
    EXPECT_NEAR(packed.bt4_expected_score(), 0.80f, 1e-3f);
    EXPECT_NEAR(packed.blended_target(0.5f), 0.90f, 1e-3f);

    const data::DecodedFeatures feats = data::decode_features(packed);
    EXPECT_EQ(feats.count, 4);
    EXPECT_EQ(feats.stack, nnue::piece_count_stack(4));
}

TEST(DataReaderTest, MatchesPythonReaderFixture) {
    const std::string sample_dir = std::string{MINIMICE_TEST_DATA_DIR} + "/lc0_sample";
    const std::string tar_path = sample_dir + "/sample_shard.tar";
    const std::string fixture_path = std::string{MINIMICE_TEST_DATA_DIR} + "/lc0_reader_fixture.txt";

    struct ExpectedRow {
        std::string game;
        std::size_t ply = 0;
        int stm = 0;
        int piece_count = 0;
        int game_res = 0;
        float w = 0.0f;
        float d = 0.0f;
        float l = 0.0f;
        int top_idx = 0;
    };

    std::ifstream in(fixture_path);
    ASSERT_TRUE(in) << "Failed to open " << fixture_path;
    std::vector<ExpectedRow> expected;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        ExpectedRow row;
        ASSERT_TRUE(ss >> row.game >> row.ply >> row.stm >> row.piece_count >> row.game_res >>
                    row.w >> row.d >> row.l >> row.top_idx);
        expected.push_back(std::move(row));
    }
    ASSERT_EQ(expected.size(), 5U);

    std::vector<data::SampledRecord> actual;
    auto stats_res = data::stream_labelled_shard(
        tar_path, sample_dir, "sample_shard.tar",
        [&](const data::SampledRecord& rec) { actual.push_back(rec); });
    ASSERT_TRUE(stats_res) << stats_res.error();

    const auto& stats = stats_res.value();
    EXPECT_EQ(stats.games_read, 2U);
    EXPECT_EQ(stats.games_excluded, 1U);
    EXPECT_EQ(stats.positions_total, 5U);
    EXPECT_EQ(stats.dropped_in_check, 1U);
    EXPECT_EQ(stats.dropped_tactical, 2U);  // capture + knight promotion
    EXPECT_EQ(stats.kept, 2U);

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& exp = expected[i];
        const auto& got = actual[i];
        EXPECT_EQ(got.game_name, exp.game);
        EXPECT_EQ(got.ply_index, exp.ply);
        EXPECT_EQ(static_cast<int>(got.packed.stm), exp.stm);
        EXPECT_EQ(std::popcount(got.packed.occupancy), exp.piece_count);
        EXPECT_EQ(static_cast<int>(got.packed.game_result), exp.game_res);
        EXPECT_EQ(static_cast<int>(got.bt4_top_move_idx), exp.top_idx);

        const float exp_score = 0.5f * (1.0f + (exp.w - exp.l));
        EXPECT_NEAR(got.packed.bt4_expected_score(), exp_score, 1e-3f);
    }

    // Verify exact filter classifications per ply.
    EXPECT_FALSE(actual[0].in_check);
    EXPECT_FALSE(actual[0].top_move_is_tactical);
    EXPECT_FALSE(actual[1].in_check);
    EXPECT_FALSE(actual[1].top_move_is_tactical);
    EXPECT_FALSE(actual[2].in_check);
    EXPECT_TRUE(actual[2].top_move_is_tactical);  // pawn capture
    EXPECT_TRUE(actual[3].in_check);              // rook check on e1
    EXPECT_FALSE(actual[4].in_check);
    EXPECT_TRUE(actual[4].top_move_is_tactical);  // plain 4-char knight promotion
}

}  // namespace
}  // namespace mm::test
