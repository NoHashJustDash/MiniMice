// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "cli/command_loop.h"

namespace mm::test {
namespace {

TEST(CliTest, PerftStartposDepth3) {
    std::ostringstream out;
    cli::CommandLoop loop(out);

    EXPECT_EQ(loop.execute("position startpos"), cli::CommandLoop::Status::Continue);
    EXPECT_EQ(loop.execute("perft 3"), cli::CommandLoop::Status::Continue);

    const std::string output = out.str();
    EXPECT_NE(output.find("e2e4: 600\n"), std::string::npos);
    EXPECT_NE(output.find("Nodes searched: 8902\n"), std::string::npos);
}

TEST(CliTest, ErrorsFailLoudlyWithCriticalPrefix) {
    const auto expect_fail = [](std::string_view line, std::string_view expected_prefix) {
        std::ostringstream out;
        cli::CommandLoop loop(out);
        EXPECT_EQ(loop.execute(line), cli::CommandLoop::Status::Failed) << line;
        const std::string text = out.str();
        EXPECT_EQ(text.rfind(expected_prefix, 0), 0U)
            << "Line: " << line << "\nOutput: " << text;
    };

    expect_fail("frobnicate", "info string CRITICAL ERROR frobnicate: ");
    expect_fail("position fen 8/8/8/8/8/8/8/8 w - - 0 1",
                "info string CRITICAL ERROR position: ");
    expect_fail("position startpos moves e2e5", "info string CRITICAL ERROR position: ");
    expect_fail("perft 0", "info string CRITICAL ERROR perft: ");
    expect_fail("perft x", "info string CRITICAL ERROR perft: ");
    expect_fail("setoption name UCI_Chess960 value maybe",
                "info string CRITICAL ERROR setoption: ");
    expect_fail(
        "position fen bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        "info string CRITICAL ERROR position: ");
    expect_fail("position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0",
                "info string CRITICAL ERROR position: ");
    expect_fail("position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 moves e2e4",
                "info string CRITICAL ERROR position: ");
}

TEST(CliTest, PositionFenFourFieldWithAndWithoutMoves) {
    std::ostringstream out;
    cli::CommandLoop loop(out);

    EXPECT_EQ(
        loop.execute(
            "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -"),
        cli::CommandLoop::Status::Continue);
    EXPECT_EQ(loop.position().halfmove_clock(), 0);
    EXPECT_EQ(loop.position().fullmove_number(), 1);

    EXPECT_EQ(loop.execute(
                  "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - moves e2e4 "
                  "e7e5"),
              cli::CommandLoop::Status::Continue);
    EXPECT_EQ(loop.position().piece_at(square(4, 3)),
              (Piece{.type = PieceType::Pawn, .color = Color::White}));
    EXPECT_EQ(loop.position().piece_at(square(4, 4)),
              (Piece{.type = PieceType::Pawn, .color = Color::Black}));
    EXPECT_EQ(loop.position().fullmove_number(), 2);
}

TEST(CliTest, Chess960PositionAndCastlingMove) {
    std::ostringstream out;
    cli::CommandLoop loop(out);

    EXPECT_EQ(loop.execute("setoption name UCI_Chess960 value true"),
              cli::CommandLoop::Status::Continue);
    EXPECT_TRUE(loop.chess960());

    // White king e1, queenside rook b1 (nonstandard Chess960 castling e1b1).
    EXPECT_EQ(
        loop.execute("position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/1R2K2R w HBha - 0 1 moves e1b1"),
        cli::CommandLoop::Status::Continue);
    EXPECT_EQ(loop.position().piece_at(square(2, 0)),
              (Piece{.type = PieceType::King, .color = Color::White}));
    EXPECT_EQ(loop.position().piece_at(square(3, 0)),
              (Piece{.type = PieceType::Rook, .color = Color::White}));
}

TEST(CliTest, QuitReturnsQuitStatus) {
    std::ostringstream out;
    cli::CommandLoop loop(out);
    EXPECT_EQ(loop.execute("quit"), cli::CommandLoop::Status::Quit);
}

}  // namespace
}  // namespace mm::test
