// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/threat_features.h"

namespace mm::test {
namespace {

using nnue::ThreatFeatureList;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

std::vector<std::uint16_t> to_vector(const ThreatFeatureList& list) {
    return {list.idx.begin(), list.idx.begin() + static_cast<std::ptrdiff_t>(list.size)};
}

ThreatFeatureList compute(const Position& pos, Color perspective) {
    ThreatFeatureList list;
    nnue::compute_threat_features(pos, perspective, list);
    return list;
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
};

TEST(NnueThreatFeaturesTest, ListsAreSortedAndInRange) {
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            const ThreatFeatureList list = compute(pos, perspective);
            EXPECT_LE(list.size, nnue::kMaxThreatFeatures) << fen;
            for (std::size_t i = 0; i < list.size; ++i) {
                EXPECT_LT(list.idx[i], nnue::kNumThreatFeatures) << fen;
                // A multiset: two identical attackers of one victim give the same index twice.
                if (i > 0) {
                    EXPECT_LE(list.idx[i - 1], list.idx[i]) << fen << " at " << i;
                }
            }
        }
    }
}

TEST(NnueThreatFeaturesTest, ColourFlippedMirrorGivesSameListForOppositePerspective) {
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        const Position flipped = parse(flip_fen(fen));
        EXPECT_EQ(to_vector(compute(pos, Color::White)), to_vector(compute(flipped, Color::Black)))
            << fen;
        EXPECT_EQ(to_vector(compute(pos, Color::Black)), to_vector(compute(flipped, Color::White)))
            << fen;
    }
}

TEST(NnueThreatFeaturesTest, TwoDistantKingsHaveNoThreats) {
    const Position pos = parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    EXPECT_EQ(compute(pos, Color::White).size, 0U);
    EXPECT_EQ(compute(pos, Color::Black).size, 0U);
}

TEST(NnueThreatFeaturesTest, KnightAttackingRookHasExpectedIndex) {
    // White Nd4 attacks black Rf5; both kings on the d-file so no horizontal mirror applies.
    const Position pos = parse("3k4/8/8/5r2/3N4/8/8/3K4 w - - 0 1");

    const ThreatFeatureList white = compute(pos, Color::White);
    // attacker slot 1 (own knight), victim slot 9 (opponent rook), f5 = square 37.
    const auto expected_white = static_cast<std::uint16_t>((1 * 12 + 9) * 64 + 37);
    EXPECT_NE(std::find(white.idx.begin(), white.idx.begin() + static_cast<std::ptrdiff_t>(white.size),
                        expected_white),
              white.idx.begin() + static_cast<std::ptrdiff_t>(white.size));
    EXPECT_EQ(white.size, 1U);

    const ThreatFeatureList black = compute(pos, Color::Black);
    // attacker slot 7 (opponent knight), victim slot 3 (own rook), f5 oriented = 37 ^ 56 = 29.
    const auto expected_black = static_cast<std::uint16_t>((7 * 12 + 3) * 64 + 29);
    EXPECT_NE(std::find(black.idx.begin(), black.idx.begin() + static_cast<std::ptrdiff_t>(black.size),
                        expected_black),
              black.idx.begin() + static_cast<std::ptrdiff_t>(black.size));
    EXPECT_EQ(black.size, 1U);
}

// Applies the diff to before: (before minus removed) plus added, sorted.
std::vector<std::uint16_t> apply_diff(const ThreatFeatureList& before, const ThreatFeatureList& added,
                                      const ThreatFeatureList& removed) {
    std::vector<std::uint16_t> out = to_vector(before);
    for (const std::uint16_t r : to_vector(removed)) {
        const auto it = std::find(out.begin(), out.end(), r);
        EXPECT_NE(it, out.end()) << "removed feature not in before: " << r;
        if (it != out.end()) out.erase(it);
    }
    for (const std::uint16_t a : to_vector(added)) out.push_back(a);
    std::sort(out.begin(), out.end());
    return out;
}

TEST(NnueThreatFeaturesTest, DiffAppliedToBeforeGivesAfter) {
    const std::size_t count = std::size(kFens);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            const Position a = parse(kFens[i]);
            const Position b = parse(kFens[j]);
            for (const Color perspective : {Color::White, Color::Black}) {
                const ThreatFeatureList before = compute(a, perspective);
                const ThreatFeatureList after = compute(b, perspective);
                ThreatFeatureList added;
                ThreatFeatureList removed;
                nnue::diff_threat_features(before, after, added, removed);
                EXPECT_EQ(apply_diff(before, added, removed), to_vector(after)) << i << "->" << j;
                if (i == j) {
                    EXPECT_EQ(added.size, 0U);
                    EXPECT_EQ(removed.size, 0U);
                }
            }
        }
    }
}

}  // namespace
}  // namespace mm::test
