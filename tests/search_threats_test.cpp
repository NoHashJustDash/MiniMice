// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"
#include "fixture_loader.h"
#include "search/threats.h"

namespace mm::test {
namespace {

constexpr std::array<Color, 2> kColors = {Color::White, Color::Black};

// Ground truth built square by square: a square belongs to a field when at least one attacker
// of the matching piece kind attacks it (attackers_to is the engine's own geometric reference).
search::Threats brute_force_threats(const Position& pos, Color attacker) {
    search::Threats expected;
    const Bitboard pawns = pos.pieces(attacker, PieceType::Pawn);
    const Bitboard minors =
        pos.pieces(attacker, PieceType::Knight) | pos.pieces(attacker, PieceType::Bishop);
    const Bitboard rooks = pos.pieces(attacker, PieceType::Rook);
    for (Square target = 0; target < 64; ++target) {
        const Bitboard attackers = attackers_to(pos, target, attacker);
        if ((attackers & pawns) != 0) expected.by_pawn |= bit(target);
        if ((attackers & minors) != 0) expected.by_minor |= bit(target);
        if ((attackers & rooks) != 0) expected.by_rook |= bit(target);
        if (attackers != 0) expected.all |= bit(target);
        EXPECT_EQ(attackers != 0, is_attacked(pos, target, attacker));
    }
    return expected;
}

void expect_threats_match(const Position& pos, const std::string& context) {
    for (const Color attacker : kColors) {
        const search::Threats expected = brute_force_threats(pos, attacker);
        const search::Threats actual = search::compute_threats(pos, attacker);
        const std::string where =
            context + " attacker=" + (attacker == Color::White ? "white" : "black") +
            " fen=" + pos.fen();
        EXPECT_EQ(actual.by_pawn, expected.by_pawn) << where;
        EXPECT_EQ(actual.by_minor, expected.by_minor) << where;
        EXPECT_EQ(actual.by_rook, expected.by_rook) << where;
        EXPECT_EQ(actual.all, expected.all) << where;
        EXPECT_EQ(actual.by_pawn & ~actual.all, Bitboard{0}) << where;
        EXPECT_EQ(actual.by_minor & ~actual.all, Bitboard{0}) << where;
        EXPECT_EQ(actual.by_rook & ~actual.all, Bitboard{0}) << where;
        // compute_lesser_threats: the same three classes, `all` left 0.
        const search::Threats lesser = search::compute_lesser_threats(pos, attacker);
        EXPECT_EQ(lesser.by_pawn, expected.by_pawn) << where;
        EXPECT_EQ(lesser.by_minor, expected.by_minor) << where;
        EXPECT_EQ(lesser.by_rook, expected.by_rook) << where;
        EXPECT_EQ(lesser.all, Bitboard{0}) << where;
    }
}

Position parse_or_fail(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << "FEN failed: " << fen;
    return std::move(parsed.value());
}

void check_fixture(const std::string& filename) {
    const auto cases = load_perft_fixture(filename);
    ASSERT_FALSE(cases.empty());
    for (const auto& entry : cases) {
        const Position pos = parse_or_fail(entry.fen);
        expect_threats_match(pos, filename);
    }
}

std::uint64_t next_random(std::uint64_t& state) {
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return state;
}

void check_playouts(const std::string& filename, std::uint64_t seed) {
    const auto cases = load_perft_fixture(filename);
    ASSERT_FALSE(cases.empty());
    std::uint64_t state = seed;
    constexpr int kPliesPerGame = 40;
    for (const auto& entry : cases) {
        Position pos = parse_or_fail(entry.fen);
        for (int ply = 0; ply < kPliesPerGame; ++ply) {
            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[static_cast<std::size_t>(next_random(state) % moves.size())]);
            expect_threats_match(pos, "playout " + filename + " ply " + std::to_string(ply));
        }
    }
}

TEST(SearchThreatsTest, MatchesBruteForceOnStandardPerftSuite) {
    check_fixture("perft_standard.txt");
}

TEST(SearchThreatsTest, MatchesBruteForceOnChess960Positions) {
    check_fixture("perft_chess960.txt");
}

TEST(SearchThreatsTest, MatchesBruteForceOnRandomStandardPlayouts) {
    check_playouts("perft_standard.txt", 0x9E3779B97F4A7C15ULL);
}

TEST(SearchThreatsTest, MatchesBruteForceOnRandomChess960Playouts) {
    check_playouts("perft_chess960.txt", 0xD1B54A32D192ED03ULL);
}

TEST(SearchThreatsTest, StartPositionKnownValues) {
    const Position pos = parse_or_fail(std::string{kStartFen});
    const search::Threats white = search::compute_threats(pos, Color::White);
    // White pawns attack every square of rank 3 (bits 16..23).
    EXPECT_EQ(white.by_pawn, Bitboard{0x0000000000FF0000ULL});
    EXPECT_NE(white.by_minor, Bitboard{0});
    EXPECT_NE(white.by_rook, Bitboard{0});
    const search::Threats black = search::compute_threats(pos, Color::Black);
    EXPECT_EQ(black.by_pawn, Bitboard{0x0000FF0000000000ULL});
}

TEST(SearchThreatsTest, FieldsAreSubsetsOfAll) {
    const auto cases = load_perft_fixture("perft_standard.txt");
    ASSERT_FALSE(cases.empty());
    for (const auto& entry : cases) {
        const Position pos = parse_or_fail(entry.fen);
        for (const Color attacker : kColors) {
            const search::Threats threats = search::compute_threats(pos, attacker);
            EXPECT_EQ(threats.by_pawn & ~threats.all, Bitboard{0}) << entry.fen;
            EXPECT_EQ(threats.by_minor & ~threats.all, Bitboard{0}) << entry.fen;
            EXPECT_EQ(threats.by_rook & ~threats.all, Bitboard{0}) << entry.fen;
        }
    }
}

TEST(SearchThreatsTest, LoneKingsGiveOnlyKingAttacks) {
    const Position pos = parse_or_fail("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    for (const Color attacker : kColors) {
        const search::Threats threats = search::compute_threats(pos, attacker);
        EXPECT_EQ(threats.by_pawn, Bitboard{0});
        EXPECT_EQ(threats.by_minor, Bitboard{0});
        EXPECT_EQ(threats.by_rook, Bitboard{0});
        EXPECT_EQ(threats.all, attacks::king(pos.king_square(attacker)));
    }
}

TEST(SearchThreatsTest, QueenAndKingOnlyCountInAll) {
    const Position pos = parse_or_fail("4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1");
    const search::Threats threats = search::compute_threats(pos, Color::White);
    EXPECT_EQ(threats.by_pawn, Bitboard{0});
    EXPECT_EQ(threats.by_minor, Bitboard{0});
    EXPECT_EQ(threats.by_rook, Bitboard{0});
    constexpr Square kQueenSquare = 27;  // d4
    const Bitboard expected = attacks::queen(kQueenSquare, pos.occupancy()) |
                              attacks::king(pos.king_square(Color::White));
    EXPECT_EQ(threats.all, expected);
}

}  // namespace
}  // namespace mm::test
