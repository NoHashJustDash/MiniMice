// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "search/cuckoo.h"

namespace mm::test {
namespace {

Position parse_or_throw(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) {
        throw std::runtime_error("bad FEN in test: " + fen + " (" + parsed.error() + ")");
    }
    return std::move(parsed.value());
}

Position make_start() { return parse_or_throw(std::string{kStartFen}); }

void play(Position& pos, std::initializer_list<std::string_view> moves) {
    for (const std::string_view text : moves) {
        auto parsed = parse_uci_move(pos, text, false);
        if (!parsed) {
            throw std::runtime_error("bad move in test: " + std::string{text} + " in " +
                                     pos.fen(false));
        }
        pos.make_move(parsed.value());
    }
}

class SearchCuckooTest : public ::testing::Test {
   protected:
    void SetUp() override { search::cuckoo::init(); }
};

TEST_F(SearchCuckooTest, InitIsIdempotent) {
    search::cuckoo::init();
    search::cuckoo::init();
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "f3g1"});
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, KnightShuffleRepeatsTheStartPosition) {
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "f3g1"});
    // Black to move; Ng8 would recreate the start position three plies back.
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 3));

    // Confirm with the real move: the resulting position is a repetition draw for the search.
    play(pos, {"f6g8"});
    EXPECT_TRUE(search::is_repetition_draw(pos, 4));
}

TEST_F(SearchCuckooTest, FalseBeforeTheShuffleIsComplete) {
    Position pos = make_start();
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 0));
    play(pos, {"g1f3"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 1));
    play(pos, {"g8f6"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 2));
}

TEST_F(SearchCuckooTest, FalseWhenNoSingleMoveRepeatsAPosition) {
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "b1c3"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, EarlierPositionBeforeTheRootNeedsAnotherOccurrence) {
    // One cycle only: the repeated position lies before the search root (ply 0 to 2), so a
    // draw would need a third occurrence and the function must say false.
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "f3g1"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 0));
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 1));
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 2));
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, SecondCycleRepeatsEvenForAPositionBeforeTheRoot) {
    // The start position occurred twice already (plies 0 and 4); a third occurrence is a draw
    // even though both lie before the root.
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"});
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 0));
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 2));
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 7));
}

TEST_F(SearchCuckooTest, WhiteToMoveCanRepeatAfterAFullCycle) {
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "f3g1", "f6g8"});
    // Back at the start position; Nf3 would recreate the position after the first move.
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 4));
    EXPECT_TRUE(search::is_repetition_draw(pos, 4));
}

TEST_F(SearchCuckooTest, WorksAcrossAnEarlierIrreversibleMove) {
    Position pos = make_start();
    play(pos, {"e2e4", "e7e5", "g1f3", "g8f6", "f3g1"});
    // Black's Ng8 repeats the position after 1.e4 e5 (three plies back); the pawn moves are
    // before that position and do not matter.
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 5));
}

TEST_F(SearchCuckooTest, NotAcrossAnIrreversibleMove) {
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6", "e2e4", "f6g8"});
    // The pawn move reset the halfmove clock: nothing before it can be repeated any more.
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 4));
}

TEST_F(SearchCuckooTest, FalseWhenTheRepeatingMoveIsBlocked) {
    // The rook goes a3-a1 while the black knight is away from a2, and the knight comes back, so
    // the position two plies later differs from the earlier one only by the rook; the
    // reversing move Ra1-a3 would have to pass through the knight on a2.
    Position pos = parse_or_throw("4k3/8/8/8/8/R7/n7/4K3 b - - 0 1");
    play(pos, {"a2c3", "a3a1", "c3a2"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, TrueWhenTheSameManoeuvreIsNotBlocked) {
    Position pos = parse_or_throw("4k3/8/8/8/8/R7/7n/4K3 b - - 0 1");
    play(pos, {"h2g4", "a3a1", "g4h2"});
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, BishopShuffleAlongADiagonal) {
    // Black knight out, white bishop h6-c1, black knight back: Bc1-h6 repeats the start.
    Position pos = parse_or_throw("4k3/8/7B/8/8/8/8/4K2n b - - 0 1");
    play(pos, {"h1g3", "h6c1", "g3h1"});
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, BishopShuffleBlockedOnTheDiagonal) {
    // The black knight leaves e3 so that the bishop can pass, then returns to e3: the reversing
    // move Bc1-h6 would have to cross the knight.
    Position pos = parse_or_throw("4k3/8/7B/8/8/4n3/8/4K3 b - - 0 1");
    play(pos, {"e3c4", "h6c1", "c4e3"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

TEST_F(SearchCuckooTest, CastlingRightsDifferenceNeverMatches) {
    // The same rook shuffle with castling rights: after Rg1 Rg8 Rh1 the board of the start
    // position could be recreated by Rh8, but the rights differ, so the keys differ.
    Position with_rights = parse_or_throw("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    play(with_rights, {"h1g1", "h8g8", "g1h1"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(with_rights, 3));

    Position without_rights = parse_or_throw("r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1");
    play(without_rights, {"h1g1", "h8g8", "g1h1"});
    EXPECT_TRUE(search::cuckoo::has_upcoming_repetition(without_rights, 3));
}

TEST_F(SearchCuckooTest, QueenSideCastlingRightsDifferenceNeverMatches) {
    Position with_rights = parse_or_throw("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    play(with_rights, {"a1b1", "a8b8", "b1a1"});
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(with_rights, 3));
}

TEST_F(SearchCuckooTest, FalseAfterANullMove) {
    Position pos = make_start();
    play(pos, {"g1f3", "g8f6"});
    pos.make_null_move();
    // Black to move after a null move: no position before the null move can be repeated.
    EXPECT_FALSE(search::cuckoo::has_upcoming_repetition(pos, 3));
}

// ---- Randomised agreement with is_repetition_draw -----------------------------------------

[[nodiscard]] bool is_shuffle_move(const Position& pos, Move move) {
    if (move.kind() != MoveKind::Normal) return false;
    if (!pos.piece_at(move.to()).empty()) return false;
    const PieceType type = pos.piece_at(move.from()).type;
    return type == PieceType::Knight || type == PieceType::Bishop || type == PieceType::Queen;
}

// Walks random knight/bishop/queen shuffles (no pawn moves, captures, castling rights or king
// and rook moves). In this setting every position that has_upcoming_repetition() reports
// corresponds to a LEGAL reversible move, so the function must agree exactly with "some legal
// shuffle move leads to a position for which is_repetition_draw() holds".
TEST_F(SearchCuckooTest, AgreesWithRepetitionDrawOnRandomShuffleWalks) {
    const std::vector<std::string> starts = {
        "1n2k1n1/pppppppp/8/8/8/8/PPPPPPPP/1N2K1N1 w - - 0 1",
        "2b1kb2/8/8/8/8/8/8/2B1KB2 w - - 0 1",
        "3qk3/8/8/8/8/8/8/3QK3 w - - 0 1",
        "1n2k3/8/8/8/8/8/8/1N2K1N1 w - - 0 1",
    };
    std::mt19937_64 rng(0x63756b6f6f746573ULL);
    std::size_t positives = 0;
    std::size_t positions = 0;

    for (const std::string& start : starts) {
        for (int walk = 0; walk < 25; ++walk) {
            Position pos = parse_or_throw(start);
            for (int ply = 0; ply < 60; ++ply) {
                std::vector<Move> shuffles;
                const MoveList legal = legal_moves(pos);
                for (const Move move : legal) {
                    if (is_shuffle_move(pos, move)) shuffles.push_back(move);
                }
                if (shuffles.empty()) break;

                // Several root distances: the actual one, the root at the start and a middle
                // value, to exercise both the "after root" and the "needs older" branches.
                const std::array<int, 3> plies = {ply, 0, ply / 2};
                std::array<bool, 3> truth = {false, false, false};
                for (const Move move : shuffles) {
                    Position child = pos;
                    child.make_move(move);
                    for (std::size_t i = 0; i < plies.size(); ++i) {
                        if (search::is_repetition_draw(child, plies[i] + 1)) truth[i] = true;
                    }
                }
                for (std::size_t i = 0; i < plies.size(); ++i) {
                    EXPECT_EQ(search::cuckoo::has_upcoming_repetition(pos, plies[i]), truth[i])
                        << pos.fen(false) << " ply " << plies[i];
                    if (truth[i]) ++positives;
                }
                ++positions;
                if (HasFailure()) return;

                pos.make_move(shuffles[static_cast<std::size_t>(rng() % shuffles.size())]);
            }
        }
    }
    EXPECT_GT(positions, 1000U);
    EXPECT_GT(positives, 50U);
}

}  // namespace
}  // namespace mm::test
