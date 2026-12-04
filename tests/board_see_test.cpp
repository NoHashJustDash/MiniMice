// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include "board/movegen.h"
#include "board/position.h"
#include "board/see.h"

namespace mm::test {
namespace {

// SEE piece values: P=109, N=403, B=435, R=679, Q=1242 (the same table as search/types.h).

Move require_move(const Position& pos, std::string_view uci) {
    auto parsed = parse_uci_move(pos, uci, false);
    EXPECT_TRUE(parsed) << uci << ": " << (parsed ? "" : parsed.error());
    return parsed ? parsed.value() : Move::none();
}

TEST(BoardSeeTest, PawnCapturesUndefendedKnight) {
    // White pawn d4 captures undefended black knight on e5. Net gain = +N(403).
    auto parsed = Position::from_fen("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "d4e5");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 403));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 404));
}

TEST(BoardSeeTest, QueenCapturesDefendedPawn) {
    // White queen d1 captures black pawn d5 defended by black pawn c6.
    // Gain: +P(109) - Q(1242) = -1133.
    auto parsed = Position::from_fen("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "d1d5");
    EXPECT_FALSE(see_at_least(parsed.value(), move, 0));
    EXPECT_TRUE(see_at_least(parsed.value(), move, -1133));
    EXPECT_FALSE(see_at_least(parsed.value(), move, -1132));
}

TEST(BoardSeeTest, RookCaptureWithXRayBattery) {
    // White rooks on d2 and d1; black rooks on d5 and d7.
    // White Rd2xd5 (+679), Black Rd7xd5 (-679), White x-ray Rd1xd5 (+679). Net gain = +679.
    auto parsed = Position::from_fen("4k3/3r4/8/3r4/8/8/3R4/3RK3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "d2d5");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 679));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 680));
}

TEST(BoardSeeTest, EnPassantCaptureDefendedByRook) {
    // White pawn e5 captures black pawn d5 en passant onto d6; black rook d8 recaptures on d6.
    // Gain: +P(109) - P(109) = 0.
    auto parsed = Position::from_fen("3rk3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "e5d6");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 0));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 1));
}

TEST(BoardSeeTest, CapturePromotionDefendedByRook) {
    // White pawn e7 captures black rook d8 promoting to queen; black rook a8 recaptures d8.
    // Gain: +R(679) + (Q(1242) - P(109)) - Q(1242) = +570.
    auto parsed = Position::from_fen("r2r2k1/4P3/8/8/8/8/8/4K3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "e7d8q");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 570));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 571));
}

TEST(BoardSeeTest, EqualKnightTrade) {
    // White knight c3 captures black knight e4 defended by black pawn f5.
    // Gain: +N(403) - N(403) = 0.
    auto parsed = Position::from_fen("4k3/8/8/5p2/4n3/2N5/8/4K3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "c3e4");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 0));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 1));
}

TEST(BoardSeeTest, KnightTakesDefendedBishopWinsTheDifference) {
    // White knight c3 captures black bishop e4 defended by black pawn f5.
    // Gain: +B(435) - N(403) = +32; this separates the knight and bishop values.
    auto parsed = Position::from_fen("4k3/8/8/5p2/4b3/2N5/8/4K3 w - - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "c3e4");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 32));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 33));
}

TEST(BoardSeeTest, CastlingScoresZero) {
    // Castling has SEE value 0.
    auto parsed = Position::from_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
    ASSERT_TRUE(parsed);
    const Move move = require_move(parsed.value(), "e1g1");
    EXPECT_TRUE(see_at_least(parsed.value(), move, 0));
    EXPECT_FALSE(see_at_least(parsed.value(), move, 1));
}

TEST(BoardSeeTest, RecapturePromotionInSwapSequence) {
    // Black rook a8 captures white bishop d8; white pawn e7 recaptures promoting to queen.
    // Black gain: +B(435) - R(679) - (Q(1242) - P(109)) = -1377.
    auto unrecaptured = Position::from_fen("r2B2k1/4P3/8/8/8/8/8/4K3 b - - 0 1");
    ASSERT_TRUE(unrecaptured);
    const Move move1 = require_move(unrecaptured.value(), "a8d8");
    EXPECT_TRUE(see_at_least(unrecaptured.value(), move1, -1377));
    EXPECT_FALSE(see_at_least(unrecaptured.value(), move1, -1376));

    // With a second black rook on c8: Rc8xBd8 (+435), e7xd8=Q (-679 - 1133), Ra8xQd8 (+1242).
    // Black net gain = 435 - 679 - 1133 + 1242 = -135.
    auto recaptured = Position::from_fen("r1rB2k1/4P3/8/8/8/8/8/4K3 b - - 0 1");
    ASSERT_TRUE(recaptured);
    const Move move2 = require_move(recaptured.value(), "c8d8");
    EXPECT_TRUE(see_at_least(recaptured.value(), move2, -135));
    EXPECT_FALSE(see_at_least(recaptured.value(), move2, -134));
}

}  // namespace
}  // namespace mm::test
