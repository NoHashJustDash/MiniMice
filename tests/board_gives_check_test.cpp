// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "fixture_loader.h"

// Tests for mm::gives_check(const Position&, Move). The ground truth is always the slow and
// obviously correct route: make the move, ask in_check(), unmake the move.
namespace mm::test {
namespace {

Position parse_or_throw(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) {
        throw std::runtime_error("bad FEN in test: " + fen + " (" + parsed.error() + ")");
    }
    return std::move(parsed.value());
}

bool made_move_gives_check(Position& pos, Move move) {
    pos.make_move(move);
    const bool check = pos.in_check();
    pos.unmake_move(move);
    return check;
}

struct Tally {
    std::size_t moves = 0;
    std::size_t checking_moves = 0;
};

// Compares gives_check with the ground truth for every legal move of `original`.
void verify_all_moves(const Position& original, Tally& tally) {
    Position work = original;
    const MoveList moves = legal_moves(original);
    for (const Move move : moves) {
        const std::uint64_t key_before = original.key();
        const bool expected = made_move_gives_check(work, move);
        const bool actual = mm::gives_check(original, move);
        EXPECT_EQ(actual, expected)
            << "FEN " << original.fen(true) << " move " << move_to_uci(move, true);
        EXPECT_EQ(original.key(), key_before)
            << "gives_check changed the position: " << original.fen(true);
        ++tally.moves;
        if (expected) ++tally.checking_moves;
    }
}

// Verifies the position and every position one legal move away from it.
void verify_two_plies(const Position& root, Tally& tally) {
    verify_all_moves(root, tally);
    Position work = root;
    const MoveList moves = legal_moves(root);
    for (const Move move : moves) {
        work.make_move(move);
        verify_all_moves(work, tally);
        work.unmake_move(move);
    }
}

std::vector<Position> random_playouts(const std::vector<std::string>& fens, int games,
                                      int max_plies, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Position> out;
    for (const std::string& fen : fens) {
        for (int game = 0; game < games; ++game) {
            Position pos = parse_or_throw(fen);
            for (int ply = 0; ply < max_plies; ++ply) {
                out.push_back(pos);
                const MoveList moves = legal_moves(pos);
                if (moves.empty()) break;
                pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
            }
        }
    }
    return out;
}

Move find_castle(const Position& pos, Square rook_square) {
    const MoveList moves = legal_moves(pos);
    for (const Move move : moves) {
        if (move.kind() == MoveKind::Castle && move.to() == rook_square) return move;
    }
    throw std::runtime_error("castling move not found in " + pos.fen(true));
}

Move find_move(const Position& pos, Square from, Square to, PieceType promotion) {
    const MoveList moves = legal_moves(pos);
    for (const Move move : moves) {
        if (move.from() == from && move.to() == to && move.kind() != MoveKind::Castle &&
            move.promotion() == promotion) {
            return move;
        }
    }
    throw std::runtime_error("move not found in " + pos.fen(true));
}

// Asserts both the expected answer and agreement with the ground truth.
void expect_check(const Position& pos, Move move, bool expected) {
    Position work = pos;
    EXPECT_EQ(made_move_gives_check(work, move), expected)
        << "ground truth differs from the test expectation: " << pos.fen(true) << " "
        << move_to_uci(move, true);
    EXPECT_EQ(mm::gives_check(pos, move), expected)
        << pos.fen(true) << " " << move_to_uci(move, true);
}

const std::vector<std::string>& standard_fens() {
    static const std::vector<std::string> fens = [] {
        std::vector<std::string> out;
        for (const auto& entry : load_perft_fixture("perft_standard.txt")) out.push_back(entry.fen);
        return out;
    }();
    return fens;
}

const std::vector<std::string>& chess960_fens() {
    static const std::vector<std::string> fens = [] {
        std::vector<std::string> out;
        for (const auto& entry : load_perft_fixture("perft_chess960.txt")) out.push_back(entry.fen);
        return out;
    }();
    return fens;
}

const std::vector<std::string>& curated_fens() {
    static const std::vector<std::string> fens = {
        "8/3k4/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "8/8/8/RPp4k/8/8/8/4K3 w - c6 0 1",
        "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "8/8/8/8/3pP3/8/8/K6k b - e3 0 1",
        "7k/P7/8/8/8/8/8/K7 w - - 0 1",
        "8/2P1k3/8/8/8/8/8/K7 w - - 0 1",
        "1n2k3/2P5/8/8/8/8/8/K7 w - - 0 1",
        "n7/RP5k/8/8/8/8/8/K7 w - - 0 1",
        "k7/8/8/8/8/8/p7/7K b - - 0 1",
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
        "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "5k2/8/8/8/8/8/8/R5KR w HA - 0 1",
        "3k4/8/8/8/8/8/8/R5KR w HA - 0 1",
        "4k3/8/8/8/8/8/4N3/4R1K1 w - - 0 1",
        "4k3/8/8/8/8/8/8/1RK3Rr w - - 0 1",
        "4r1k1/8/8/8/8/8/4B3/4K3 b - - 0 1",
    };
    return fens;
}

TEST(BoardGivesCheckTest, MatchesMakeUnmakeOnPerftSuites) {
    Tally tally;
    for (const std::string& fen : standard_fens()) verify_two_plies(parse_or_throw(fen), tally);
    for (const std::string& fen : chess960_fens()) verify_two_plies(parse_or_throw(fen), tally);
    EXPECT_GT(tally.moves, 8000U);
    EXPECT_GT(tally.checking_moves, 100U);
}

TEST(BoardGivesCheckTest, MatchesMakeUnmakeOnCuratedPositions) {
    Tally tally;
    for (const std::string& fen : curated_fens()) verify_two_plies(parse_or_throw(fen), tally);
    EXPECT_GT(tally.checking_moves, 20U);
}

TEST(BoardGivesCheckTest, MatchesMakeUnmakeOnRandomPlayoutsStandard) {
    std::vector<std::string> fens = standard_fens();
    fens.insert(fens.end(), curated_fens().begin(), curated_fens().end());
    const std::vector<Position> positions = random_playouts(fens, 10, 70, 0x6769766573636863ULL);
    Tally tally;
    for (const Position& pos : positions) {
        verify_all_moves(pos, tally);
        if (HasFailure()) return;
    }
    EXPECT_GT(positions.size(), 1000U);
    EXPECT_GT(tally.checking_moves, 500U);
}

TEST(BoardGivesCheckTest, MatchesMakeUnmakeOnRandomPlayoutsChess960) {
    const std::vector<Position> positions =
        random_playouts(chess960_fens(), 12, 80, 0x3936306368657373ULL);
    Tally tally;
    std::size_t castles = 0;
    for (const Position& pos : positions) {
        verify_all_moves(pos, tally);
        if (HasFailure()) return;
        const MoveList moves = legal_moves(pos);
        for (const Move move : moves) {
            if (move.kind() == MoveKind::Castle) ++castles;
        }
    }
    EXPECT_GT(tally.checking_moves, 500U);
    EXPECT_GT(castles, 0U);
}

TEST(BoardGivesCheckTest, EnPassantDirectCheck) {
    const Position pos = parse_or_throw("8/3k4/8/3Pp3/8/8/8/4K3 w - e6 0 1");
    expect_check(pos, find_move(pos, square(3, 4), square(4, 5), PieceType::None), true);
}

TEST(BoardGivesCheckTest, EnPassantDiscoveredCheckAlongTheRank) {
    // bxc6 e.p. removes both pawns from the fifth rank and opens the rook on a5 to the king.
    const Position pos = parse_or_throw("8/8/8/RPp4k/8/8/8/4K3 w - c6 0 1");
    expect_check(pos, find_move(pos, square(1, 4), square(2, 5), PieceType::None), true);
}

TEST(BoardGivesCheckTest, EnPassantWithoutCheck) {
    const Position pos = parse_or_throw("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1");
    expect_check(pos, find_move(pos, square(3, 4), square(4, 5), PieceType::None), false);
}

TEST(BoardGivesCheckTest, EnPassantByBlackGivesCheck) {
    // Black pawn d4 takes e3 e.p.; the pawn on e3 attacks d2 and f2: the white king stands on f2.
    const Position pos = parse_or_throw("4k3/8/8/8/3pP3/8/5K2/8 b - e3 0 1");
    expect_check(pos, find_move(pos, square(3, 3), square(4, 2), PieceType::None), true);
}

TEST(BoardGivesCheckTest, PromotionWithCheck) {
    const Position pos = parse_or_throw("7k/P7/8/8/8/8/8/K7 w - - 0 1");
    const Square from = square(0, 6);
    const Square to = square(0, 7);
    expect_check(pos, find_move(pos, from, to, PieceType::Queen), true);
    expect_check(pos, find_move(pos, from, to, PieceType::Rook), true);
    expect_check(pos, find_move(pos, from, to, PieceType::Bishop), false);
    expect_check(pos, find_move(pos, from, to, PieceType::Knight), false);
}

TEST(BoardGivesCheckTest, KnightPromotionWithCheck) {
    const Position pos = parse_or_throw("8/2P1k3/8/8/8/8/8/K7 w - - 0 1");
    const Square from = square(2, 6);
    const Square to = square(2, 7);
    expect_check(pos, find_move(pos, from, to, PieceType::Knight), true);
    expect_check(pos, find_move(pos, from, to, PieceType::Queen), false);
}

TEST(BoardGivesCheckTest, CapturePromotionWithCheck) {
    const Position pos = parse_or_throw("1n2k3/2P5/8/8/8/8/8/K7 w - - 0 1");
    expect_check(pos, find_move(pos, square(2, 6), square(1, 7), PieceType::Queen), true);
    expect_check(pos, find_move(pos, square(2, 6), square(1, 7), PieceType::Knight), false);
}

TEST(BoardGivesCheckTest, PromotionPushDiscoversCheck) {
    // The b-pawn leaves the seventh rank, so the rook on a7 checks the king on h7, whatever the
    // promotion piece is.
    const Position pos = parse_or_throw("n7/RP5k/8/8/8/8/8/K7 w - - 0 1");
    expect_check(pos, find_move(pos, square(1, 6), square(1, 7), PieceType::Knight), true);
    expect_check(pos, find_move(pos, square(1, 6), square(1, 7), PieceType::Bishop), true);
}

TEST(BoardGivesCheckTest, BlackPromotionWithCheck) {
    // a1=Q+ along the first rank to the king on h1 is blocked by nothing.
    const Position pos = parse_or_throw("k7/8/8/8/8/8/p7/7K b - - 0 1");
    expect_check(pos, find_move(pos, square(0, 1), square(0, 0), PieceType::Queen), true);
    expect_check(pos, find_move(pos, square(0, 1), square(0, 0), PieceType::Knight), false);
}

TEST(BoardGivesCheckTest, CastlingGivesCheckThroughTheRook) {
    const Position kingside = parse_or_throw("5k2/8/8/8/8/8/8/4K2R w K - 0 1");
    expect_check(kingside, find_castle(kingside, square(7, 0)), true);

    const Position queenside = parse_or_throw("3k4/8/8/8/8/8/8/R3K3 w Q - 0 1");
    expect_check(queenside, find_castle(queenside, square(0, 0)), true);

    const Position quiet = parse_or_throw("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
    expect_check(quiet, find_castle(quiet, square(7, 0)), false);
    expect_check(quiet, find_castle(quiet, square(0, 0)), false);
}

TEST(BoardGivesCheckTest, BlackCastlingGivesCheck) {
    const Position pos = parse_or_throw("r3k2r/8/8/8/8/8/8/5K2 b kq - 0 1");
    expect_check(pos, find_castle(pos, square(7, 7)), true);
    expect_check(pos, find_castle(pos, square(0, 7)), false);
}

TEST(BoardGivesCheckTest, Chess960CastlingWithKingStayingOnItsSquare) {
    // King g1, rooks a1 and h1: kingside castling leaves the king on g1 and puts the rook on f1.
    const Position pos = parse_or_throw("5k2/8/8/8/8/8/8/R5KR w HA - 0 1");
    expect_check(pos, find_castle(pos, square(7, 0)), true);
    expect_check(pos, find_castle(pos, square(0, 0)), false);
}

TEST(BoardGivesCheckTest, Chess960QueensideCastlingGivesCheck) {
    const Position pos = parse_or_throw("3k4/8/8/8/8/8/8/R5KR w HA - 0 1");
    expect_check(pos, find_castle(pos, square(0, 0)), true);
    expect_check(pos, find_castle(pos, square(7, 0)), false);
}

TEST(BoardGivesCheckTest, DiscoveredCheckByANormalMove) {
    const Position pos = parse_or_throw("4k3/8/8/8/8/8/4N3/4R1K1 w - - 0 1");
    expect_check(pos, find_move(pos, square(4, 1), square(2, 2), PieceType::None), true);
    Tally tally;
    verify_all_moves(pos, tally);
    EXPECT_EQ(tally.checking_moves, 5U);
}

TEST(BoardGivesCheckTest, QuietKingMoveNeverChecksBareKings) {
    const Position pos = parse_or_throw("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const MoveList moves = legal_moves(pos);
    ASSERT_FALSE(moves.empty());
    for (const Move move : moves) {
        EXPECT_FALSE(mm::gives_check(pos, move)) << move_to_uci(move, false);
    }
}

}  // namespace
}  // namespace mm::test
