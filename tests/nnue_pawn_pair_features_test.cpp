// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/pawn_pair_features.h"

namespace mm::test {
namespace {

using nnue::PawnPairList;
using nnue::PawnSide;
using Indices = std::vector<std::uint16_t>;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

Indices to_vector(const PawnPairList& list) {
    return {list.idx.begin(), list.idx.begin() + static_cast<std::ptrdiff_t>(list.size)};
}

PawnPairList compute(const Position& pos, Color perspective) {
    PawnPairList list;
    nnue::compute_pawn_pair_features(pos, perspective, list);
    return list;
}

Indices features_of(const std::string& fen, Color perspective) {
    return to_vector(compute(parse(fen), perspective));
}

char swap_case(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (std::isupper(u) != 0) return static_cast<char>(std::tolower(u));
    if (std::islower(u) != 0) return static_cast<char>(std::toupper(u));
    return c;
}

// Mirrors a FEN top to bottom and swaps the colours (a colour-flipped position).
std::string flip_fen(const std::string& fen) {
    std::istringstream in(fen);
    std::string board, side, castling, ep, rest;
    in >> board >> side >> castling >> ep;
    std::getline(in, rest);

    std::vector<std::string> ranks;
    std::stringstream bs(board);
    for (std::string r; std::getline(bs, r, '/');) ranks.push_back(r);
    std::reverse(ranks.begin(), ranks.end());
    std::string out_board;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        for (const char c : ranks[i]) out_board.push_back(swap_case(c));
        if (i + 1 < ranks.size()) out_board.push_back('/');
    }
    std::string out_castling;
    for (const char c : castling) out_castling.push_back(swap_case(c));
    std::string out_ep = ep;
    if (ep != "-" && ep.size() == 2) {
        out_ep[1] = static_cast<char>('1' + ('8' - ep[1]));
    }
    return out_board + (side == "w" ? " b " : " w ") + out_castling + " " + out_ep + rest;
}

const char* const kFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/8/8/8/3N4/8/8/4K3 w - - 0 1",
    "r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P1B2/2P1PN2/PP3PPP/RN1QKB1R b KQkq - 0 7",
    "6k1/5pp1/p3p2p/1p1pP3/3P1P2/P1P3P1/6KP/8 w - - 0 1",
};

// ---------------------------------------------------------------------------------------------
// Hand-computed positions. Kings on c1 and c8 unless stated, so no mirror applies.
// ---------------------------------------------------------------------------------------------

TEST(NnuePawnPairFeaturesTest, SideBySide) {
    // White d4, e4: slot 0, anchor d4 -> (4 - 1) * 8 + 3 = 27 - 8 = 19.
    const std::string fen = "2k5/8/8/8/3PP3/8/8/2K5 w - - 0 1";
    EXPECT_EQ(features_of(fen, Color::White), Indices({19}));
    // Black's view: the pawns are enemy pawns, slot 8 -> 8 * 48 + 27 = 411.
    EXPECT_EQ(features_of(fen, Color::Black), Indices({411}));
}

TEST(NnuePawnPairFeaturesTest, Support) {
    // White c3, d4: anchor c3 supports d4 at (+1, +1): slot 2, 2 * 48 + 10 = 106.
    EXPECT_EQ(features_of("2k5/8/8/8/3P4/2P5/8/2K5 w - - 0 1", Color::White), Indices({106}));
}

TEST(NnuePawnPairFeaturesTest, Doubled) {
    // White c3, c5: partner two ranks ahead is slot 4, 4 * 48 + 10 = 202.
    EXPECT_EQ(features_of("2k5/8/8/2P5/8/2P5/8/2K5 w - - 0 1", Color::White), Indices({202}));
}

TEST(NnuePawnPairFeaturesTest, Ram) {
    // White e4, black e5: slot 21, 21 * 48 + 20 = 1028 from both sides.
    const std::string fen = "2k5/8/8/4p3/4P3/8/8/2K5 w - - 0 1";
    EXPECT_EQ(features_of(fen, Color::White), Indices({1028}));
    EXPECT_EQ(features_of(fen, Color::Black), Indices({1028}));
}

TEST(NnuePawnPairFeaturesTest, Lever) {
    // White d4, black e5: slot 26 (df +1, dr +1), 26 * 48 + 19 = 1267.
    EXPECT_EQ(features_of("2k5/8/8/4p3/3P4/8/8/2K5 w - - 0 1", Color::White), Indices({1267}));
}

TEST(NnuePawnPairFeaturesTest, PassedPawnHasNoPair) {
    EXPECT_TRUE(features_of("2k5/7p/8/P7/8/8/8/2K5 w - - 0 1", Color::White).empty());
}

TEST(NnuePawnPairFeaturesTest, TwoFilesApartIsNoPair) {
    EXPECT_TRUE(features_of("2k5/8/5p2/8/3P4/8/8/2K5 w - - 0 1", Color::White).empty());
}

TEST(NnuePawnPairFeaturesTest, SameRankEnemyIsNoPair) {
    EXPECT_TRUE(features_of("2k5/8/8/8/3Pp3/8/8/2K5 w - - 0 1", Color::White).empty());
}

TEST(NnuePawnPairFeaturesTest, MirrorFollowsKing) {
    // White b4, c4 with the king on c1: anchor b4 = 3 * 8 + 1 - 8 = 17 (slot 0).
    EXPECT_EQ(features_of("2k5/8/8/8/1PP5/8/8/2K5 w - - 0 1", Color::White), Indices({17}));
    // King on g1: files are mirrored, so b4 -> g4 and c4 -> f4; the anchor is f4 = 21.
    EXPECT_EQ(features_of("2k5/8/8/8/1PP5/8/8/6K1 w - - 0 1", Color::White), Indices({21}));
}

// ---------------------------------------------------------------------------------------------
// Properties.
// ---------------------------------------------------------------------------------------------

TEST(NnuePawnPairFeaturesTest, ColourFlipGivesSameListForOtherSide) {
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        const Position flipped = parse(flip_fen(fen));
        EXPECT_EQ(to_vector(compute(pos, Color::White)), to_vector(compute(flipped, Color::Black)))
            << fen;
        EXPECT_EQ(to_vector(compute(pos, Color::Black)), to_vector(compute(flipped, Color::White)))
            << fen;
    }
}

TEST(NnuePawnPairFeaturesTest, ListsAreSortedUniqueAndBounded) {
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
    std::size_t positions = 0;
    std::size_t game = 0;
    while (positions < 2000) {
        Position pos = parse(kFens[game % std::size(kFens)]);
        ++game;
        for (int ply = 0; ply < 160 && positions < 2000; ++ply) {
            for (const Color perspective : {Color::White, Color::Black}) {
                const PawnPairList list = compute(pos, perspective);
                EXPECT_LE(list.size, std::size_t{120});
                for (std::size_t i = 0; i < list.size; ++i) {
                    EXPECT_LT(list.idx[i], nnue::kNumPawnPairFeatures);
                    if (i > 0) {
                        EXPECT_LT(list.idx[i - 1], list.idx[i]) << pos.fen() << " at " << i;
                    }
                }
            }
            ++positions;
            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
        }
    }
    EXPECT_GE(positions, std::size_t{2000});
}

TEST(NnuePawnPairFeaturesTest, SlotTableMatchesSpec) {
    const auto& t = nnue::kPawnPairSlotTable;
    EXPECT_TRUE(t[0].anchor == PawnSide::Own && t[0].partner == PawnSide::Own);
    EXPECT_EQ(static_cast<int>(t[0].df), 1);
    EXPECT_EQ(static_cast<int>(t[0].dr), 0);

    EXPECT_TRUE(t[21].anchor == PawnSide::Own && t[21].partner == PawnSide::Enemy);
    EXPECT_EQ(static_cast<int>(t[21].df), 0);
    EXPECT_EQ(static_cast<int>(t[21].dr), 1);

    EXPECT_TRUE(t[30].anchor == PawnSide::Own && t[30].partner == PawnSide::Enemy);
    EXPECT_EQ(static_cast<int>(t[30].df), 1);
    EXPECT_EQ(static_cast<int>(t[30].dr), 5);

    EXPECT_TRUE(t[15].anchor == PawnSide::Enemy && t[15].partner == PawnSide::Enemy);
    EXPECT_EQ(static_cast<int>(t[15].df), 0);
    EXPECT_EQ(static_cast<int>(t[15].dr), -5);

    // Every own-enemy slot follows slot = 16 + (df + 1) * 5 + (dr - 1).
    for (std::size_t s = 16; s < nnue::kNumPawnPairSlots; ++s) {
        const int expected = 16 + (t[s].df + 1) * 5 + (t[s].dr - 1);
        EXPECT_EQ(static_cast<int>(s), expected) << "slot " << s;
    }
}

}  // namespace
}  // namespace mm::test
