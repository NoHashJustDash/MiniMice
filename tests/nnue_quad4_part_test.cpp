// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "nnue/architecture.h"
#include "nnue/network.h"
#include "nnue/quad4_features.h"
#include "nnue/quad4_part.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
//
// Tests of the Quad-4 parts, the band add functions and the pawn cache. Those that read the aux
// rows skip themselves in other builds; the zero-part test runs in the other builds only.
namespace mm::test {
namespace {

using nnue::Quad4Part;
using nnue::Quad4PawnCache;
using nnue::Quad4Rows;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

bool mirror_of(const Position& pos, Color c) {
    return nnue::king_needs_mirror(c, pos.king_square(c));
}

bool same_part(const Quad4Part& a, const Quad4Part& b) {
    return a.values == b.values && a.psqt == b.psqt;
}

std::int16_t wrap16(int value) {
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(value));
}

// An independent sum of aux rows, written from the contract.
Quad4Part reference_sum(const std::vector<std::size_t>& rows, const nnue::Network& net) {
    Quad4Part part;
    for (const std::size_t row : rows) {
        const std::size_t q = nnue::quad4_aux_row_quadrant(row);
        const std::int16_t* w = net.q4_row(row);
        for (std::size_t i = 0; i < 32; ++i) {
            part.values[32 * q + i] = wrap16(static_cast<int>(part.values[32 * q + i]) +
                                             static_cast<int>(w[i]));
            part.values[128 + 32 * q + i] = wrap16(
                static_cast<int>(part.values[128 + 32 * q + i]) + static_cast<int>(w[32 + i]));
        }
        const std::int32_t* p = net.q4_psqt_row(row);
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) part.psqt[s] += p[s];
    }
    return part;
}

Quad4Rows to_rows(const std::vector<std::size_t>& rows) {
    Quad4Rows list{};
    list.clear();
    for (const std::size_t row : rows) list.push(nnue::quad4_aux_row_quadrant(row), row);
    return list;
}

const char* const kFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
};

Quad4Part patterned_part(std::size_t seed) {
    Quad4Part part;
    for (std::size_t i = 0; i < part.values.size(); ++i) {
        part.values[i] = static_cast<std::int16_t>(1 + (i * 37U + seed * 101U) % 1000U);
    }
    return part;
}

TEST(NnueQuad4PartTest, AddRowsEqualsIndependentSum) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x4a11ce5ULL);
    std::mt19937 rng(0x600DF00DU);

    std::vector<std::size_t> chosen;
    for (int i = 0; i < 40; ++i) chosen.push_back(rng() % nnue::kQ4AuxRows);
    // The same row twice, in the list of its quadrant: it is added twice.
    chosen.push_back(chosen[0]);
    chosen.push_back(chosen[0]);
    // One row of each family, so that every quadrant and base is touched.
    chosen.push_back(nnue::kQ4StructBase + 5);
    chosen.push_back(nnue::kQ4SpaceBase + 100);
    chosen.push_back(nnue::kQ4FreeBase + 77);
    chosen.push_back(nnue::kQ4PairBase + 9000);

    const Quad4Part expected = reference_sum(chosen, *net);

    Quad4Part got;
    nnue::quad4_part_add_rows(to_rows(chosen), *net, got);
    EXPECT_TRUE(same_part(got, expected));

    // The order of the rows does not matter.
    std::vector<std::size_t> reversed = chosen;
    std::reverse(reversed.begin(), reversed.end());
    Quad4Part got_reversed;
    nnue::quad4_part_add_rows(to_rows(reversed), *net, got_reversed);
    EXPECT_TRUE(same_part(got_reversed, expected));

    // It adds to what is there and does not clear first.
    Quad4Part twice = got;
    nnue::quad4_part_add_rows(to_rows(chosen), *net, twice);
    std::vector<std::size_t> doubled = chosen;
    doubled.insert(doubled.end(), chosen.begin(), chosen.end());
    EXPECT_TRUE(same_part(twice, reference_sum(doubled, *net)));

    // An empty list changes nothing.
    Quad4Part unchanged = got;
    Quad4Rows empty{};
    empty.clear();
    nnue::quad4_part_add_rows(empty, *net, unchanged);
    EXPECT_TRUE(same_part(unchanged, got));
}

TEST(NnueQuad4PartTest, PositionPartEqualsPawnPartPlusPieceRows) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x70517105ULL);
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        for (const Color c : {Color::White, Color::Black}) {
            Quad4Part built;
            nnue::quad4_pawn_part(pos.pieces(Color::White, PieceType::Pawn),
                                  pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c),
                                  *net, built);
            Quad4Rows piece_rows{};
            piece_rows.clear();
            nnue::quad4_piece_rows(pos, c, piece_rows);
            nnue::quad4_part_add_rows(piece_rows, *net, built);

            Quad4Part position_part;
            nnue::quad4_position_part(pos, c, *net, position_part);
            EXPECT_TRUE(same_part(built, position_part)) << fen << " perspective " << index(c);

            // quad4_position_part builds from zero: a dirty output does not leak through.
            Quad4Part dirty = patterned_part(3);
            dirty.psqt.fill(12345);
            nnue::quad4_position_part(pos, c, *net, dirty);
            EXPECT_TRUE(same_part(dirty, position_part)) << fen << " perspective " << index(c);

            // The same sum written from the full row list.
            Quad4Rows all{};
            nnue::quad4_rows(pos, c, all);
            Quad4Part from_all;
            nnue::quad4_part_add_rows(all, *net, from_all);
            EXPECT_TRUE(same_part(from_all, position_part)) << fen << " perspective " << index(c);
        }
    }
}

// The FEN list plus positions from seeded random legal playouts (both sides to move), plus
// positions with a king on files e-h for White, for Black and for both.
std::vector<std::string> fused_test_fens() {
    std::vector<std::string> fens(std::begin(kFens), std::end(kFens));
    fens.push_back("4k3/pppp4/8/8/8/8/4PPPP/4K3 w - - 0 1");   // both kings on file e
    fens.push_back("r3k3/pppp4/8/8/8/8/PPPP4/4K1NR w - - 0 1");  // White king e, Black king e
    fens.push_back("3k4/pppp1ppp/8/8/8/8/PPPPPPPP/R3K2R b - - 0 1");  // White e, Black d
    fens.push_back("2k5/ppp5/8/3n4/3N4/8/PPP2PPP/1R4K1 w - - 0 1");  // White g, Black c
    fens.push_back("6k1/ppp2ppp/3b4/8/8/3B4/PPP5/2K5 b - - 0 1");   // White c, Black g
    const std::array<std::string, 3> starts = {
        std::string{kFens[0]}, std::string{kFens[1]},
        std::string{"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"}};
    std::mt19937_64 rng(0xF05EDULL);
    std::size_t added = 0;
    for (std::size_t game = 0; added < 300; ++game) {
        Position pos = parse(starts[game % starts.size()]);
        for (int ply = 0; ply < 90; ++ply) {
            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
            // Every third ply, so that both sides to move are sampled.
            if (ply % 3 == 1) {
                fens.push_back(pos.fen());
                ++added;
            }
        }
    }
    return fens;
}

TEST(NnueQuad4PartTest, FusedPieceRowsEqualRowListsAndPositionPart) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xF05ED001ULL);
    bool white_king_east = false;
    bool black_king_east = false;
    bool both_kings_east = false;
    std::size_t black_to_move = 0;
    std::size_t white_to_move = 0;
    for (const std::string& fen : fused_test_fens()) {
        const Position pos = parse(fen);
        const bool we = mirror_of(pos, Color::White);
        const bool be = mirror_of(pos, Color::Black);
        white_king_east = white_king_east || we;
        black_king_east = black_king_east || be;
        both_kings_east = both_kings_east || (we && be);
        if (pos.side_to_move() == Color::Black) ++black_to_move; else ++white_to_move;

        std::array<Quad4Rows, 2> rows;
        rows[0].clear();
        rows[1].clear();
        nnue::quad4_piece_rows_both(pos, rows);

        std::array<Quad4Part, 2> pawn_parts;
        for (const Color c : {Color::White, Color::Black}) {
            nnue::quad4_pawn_part(pos.pieces(Color::White, PieceType::Pawn),
                                  pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c),
                                  *net, pawn_parts[index(c)]);
        }

        // Starting from zero.
        std::array<Quad4Part, 2> expected{};
        std::array<Quad4Part, 2> fused{};
        for (std::size_t p = 0; p < 2; ++p) nnue::quad4_part_add_rows(rows[p], *net, expected[p]);
        nnue::quad4_add_piece_rows_both(pos, *net, fused);
        for (std::size_t p = 0; p < 2; ++p) {
            EXPECT_TRUE(same_part(fused[p], expected[p])) << fen << " from zero, perspective " << p;
        }

        // Starting from the pawn parts: it adds and does not clear.
        std::array<Quad4Part, 2> expected_p = pawn_parts;
        std::array<Quad4Part, 2> fused_p = pawn_parts;
        for (std::size_t p = 0; p < 2; ++p) nnue::quad4_part_add_rows(rows[p], *net, expected_p[p]);
        nnue::quad4_add_piece_rows_both(pos, *net, fused_p);
        for (std::size_t p = 0; p < 2; ++p) {
            EXPECT_TRUE(same_part(fused_p[p], expected_p[p]))
                << fen << " from pawn part, perspective " << p;
            Quad4Part position_part;
            nnue::quad4_position_part(pos, p == 0 ? Color::White : Color::Black, *net,
                                      position_part);
            EXPECT_TRUE(same_part(fused_p[p], position_part))
                << fen << " vs position part, perspective " << p;
        }
    }
    EXPECT_TRUE(white_king_east);
    EXPECT_TRUE(black_king_east);
    EXPECT_TRUE(both_kings_east);
    EXPECT_GT(white_to_move, 0U);
    EXPECT_GT(black_to_move, 0U);
}

// Runs the four-argument function with `cache` and the three-argument one over every position,
// from zero and from a pawn part, and expects the same two parts. Returns how many positions
// were checked.
std::size_t check_pair_cache_equal(const std::vector<std::string>& fens, const nnue::Network& net,
                                   nnue::Quad4PairCache& cache, const char* label) {
    std::size_t checked = 0;
    for (const std::string& fen : fens) {
        const Position pos = parse(fen);
        std::array<Quad4Part, 2> plain{};
        std::array<Quad4Part, 2> cached{};
        nnue::quad4_add_piece_rows_both(pos, net, plain);
        nnue::quad4_add_piece_rows_both(pos, net, cached, &cache);
        for (std::size_t p = 0; p < 2; ++p) {
            EXPECT_TRUE(same_part(cached[p], plain[p]))
                << label << ": " << fen << " from zero, perspective " << p;
        }

        // It adds and does not clear.
        std::array<Quad4Part, 2> plain_p{};
        for (const Color c : {Color::White, Color::Black}) {
            nnue::quad4_pawn_part(pos.pieces(Color::White, PieceType::Pawn),
                                  pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c),
                                  net, plain_p[index(c)]);
        }
        std::array<Quad4Part, 2> cached_p = plain_p;
        nnue::quad4_add_piece_rows_both(pos, net, plain_p);
        nnue::quad4_add_piece_rows_both(pos, net, cached_p, &cache);
        for (std::size_t p = 0; p < 2; ++p) {
            EXPECT_TRUE(same_part(cached_p[p], plain_p[p]))
                << label << ": " << fen << " from pawn part, perspective " << p;
        }
        ++checked;
    }
    return checked;
}

TEST(NnueQuad4PartTest, PairCacheGivesTheSamePartsAndHitsOnTheSecondPass) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xF05ED001ULL);
    const std::vector<std::string> fens = fused_test_fens();

    // One cache object across all positions and both passes.
    nnue::Quad4PairCache cache;
    EXPECT_EQ(cache.entries(), nnue::kDefaultQuad4PairCacheEntries);
    EXPECT_EQ(check_pair_cache_equal(fens, *net, cache, "first pass"), fens.size());
    const std::uint64_t probes_first = cache.probes();
    const std::uint64_t hits_first = cache.hits();
    EXPECT_GT(probes_first, 0U);
    EXPECT_LE(hits_first, probes_first);

    // The second pass sees the same quadrants again: the hits must grow.
    EXPECT_EQ(check_pair_cache_equal(fens, *net, cache, "second pass"), fens.size());
    EXPECT_GT(cache.probes(), probes_first);
    EXPECT_GT(cache.hits(), hits_first);

    cache.reset_counters();
    EXPECT_EQ(cache.probes(), 0U);
    EXPECT_EQ(cache.hits(), 0U);
}

TEST(NnueQuad4PartTest, PairCacheWithOneEntryStillGivesTheSameParts) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xF05ED001ULL);
    const std::vector<std::string> fens = fused_test_fens();

    // Every lookup replaces the one entry.
    nnue::Quad4PairCache tiny(1);
    EXPECT_EQ(tiny.entries(), 1U);
    EXPECT_EQ(check_pair_cache_equal(fens, *net, tiny, "one entry"), fens.size());
    EXPECT_GT(tiny.probes(), 0U);
}

TEST(NnueQuad4PartTest, PairCacheAfterClearMissesFirstAndFollowsTheNewNet) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xF05ED001ULL);
    const auto other = nnue::Network::make_test_random(0xF05ED002ULL);
    const std::vector<std::string> fens = fused_test_fens();

    nnue::Quad4PairCache cache;
    check_pair_cache_equal(fens, *net, cache, "before clear");
    ASSERT_GT(cache.hits() + cache.probes(), 0U);

    // After clear() the entries are gone: a position that probes the cache misses at first.
    // clear() keeps the counters, so measure the difference.
    cache.clear();
    const Position pos = parse(kFens[1]);  // pawns and pieces in several quadrants
    std::array<Quad4Part, 2> parts{};
    const std::uint64_t probes_before = cache.probes();
    const std::uint64_t hits_before = cache.hits();
    nnue::quad4_add_piece_rows_both(pos, *net, parts, &cache);
    EXPECT_GT(cache.probes(), probes_before);
    EXPECT_EQ(cache.hits(), hits_before) << "the first lookups after clear() must all miss";

    // A second net after clear(): its own results, not the first net's.
    cache.clear();
    check_pair_cache_equal(fens, *other, cache, "second net");
    std::array<Quad4Part, 2> with_cache{};
    std::array<Quad4Part, 2> without{};
    nnue::quad4_add_piece_rows_both(pos, *other, with_cache, &cache);
    nnue::quad4_add_piece_rows_both(pos, *other, without);
    for (std::size_t p = 0; p < 2; ++p) {
        EXPECT_TRUE(same_part(with_cache[p], without[p])) << "second net, perspective " << p;
    }
}

TEST(NnueQuad4PartTest, PairCacheKeyZeroNeverHitsAndRealKeysDo) {
    // Needs no net: runs in every build.
    nnue::Quad4PairCache cache(4);
    bool hit = true;
    cache.prefetch(0, 5);
    (void)cache.find_or_claim(0, 5, hit);
    EXPECT_FALSE(hit);
    (void)cache.find_or_claim(0, 5, hit);
    EXPECT_FALSE(hit) << "key0 == 0 marks an empty slot and must never hit";

    cache.prefetch(7, 5);
    (void)cache.find_or_claim(7, 5, hit);
    EXPECT_FALSE(hit);
    (void)cache.find_or_claim(7, 5, hit);
    EXPECT_TRUE(hit);
    (void)cache.find_or_claim(7, 6, hit);  // another key1 replaces or misses, never hits
    EXPECT_FALSE(hit);
    EXPECT_EQ(cache.probes(), 5U);

    cache.clear();
    (void)cache.find_or_claim(7, 6, hit);
    EXPECT_FALSE(hit) << "clear() forgets every key";
}

TEST(NnueQuad4PartTest, BuildPartsEqualsPositionPartAndProbesLikeTheSeparateCalls) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xB0117A47ULL);
    const std::vector<std::string> fens = fused_test_fens();

    // Default sizes (hits on the second pass) and the smallest sizes (every probe evicts).
    for (const bool tiny : {false, true}) {
        Quad4PawnCache pawn_cache = tiny ? Quad4PawnCache(2) : Quad4PawnCache();
        nnue::Quad4PairCache pair_cache = tiny ? nnue::Quad4PairCache(1) : nnue::Quad4PairCache();
        // The separate calls, on caches of their own, as the reference for the counters.
        Quad4PawnCache ref_pawn_cache = tiny ? Quad4PawnCache(2) : Quad4PawnCache();
        nnue::Quad4PairCache ref_pair_cache =
            tiny ? nnue::Quad4PairCache(1) : nnue::Quad4PairCache();

        for (int pass = 0; pass < 2; ++pass) {
            for (const std::string& fen : fens) {
                const Position pos = parse(fen);
                std::array<Quad4Part, 2> parts;
                parts[0] = patterned_part(8);  // overwritten, not added to
                parts[1] = patterned_part(9);
                // A prefetch has no effect on the results or the counters (checked below).
                nnue::quad4_prefetch(pos, pawn_cache, pair_cache);
                nnue::quad4_build_parts(pos, *net, pawn_cache, pair_cache, parts);

                const Bitboard white = pos.pieces(Color::White, PieceType::Pawn);
                const Bitboard black = pos.pieces(Color::Black, PieceType::Pawn);
                std::array<Quad4Part, 2> separate = {
                    ref_pawn_cache.probe(white, black, Color::White, mirror_of(pos, Color::White),
                                         *net),
                    ref_pawn_cache.probe(white, black, Color::Black, mirror_of(pos, Color::Black),
                                         *net)};
                nnue::quad4_add_piece_rows_both(pos, *net, separate, &ref_pair_cache);

                for (const Color c : {Color::White, Color::Black}) {
                    Quad4Part expected;
                    nnue::quad4_position_part(pos, c, *net, expected);
                    EXPECT_TRUE(same_part(parts[index(c)], expected))
                        << fen << " pass " << pass << " tiny " << tiny << " perspective "
                        << index(c);
                    EXPECT_TRUE(same_part(separate[index(c)], expected))
                        << fen << " separate calls, perspective " << index(c);
                }
            }
        }
        EXPECT_EQ(pawn_cache.probes(), ref_pawn_cache.probes());
        EXPECT_EQ(pawn_cache.hits(), ref_pawn_cache.hits());
        EXPECT_EQ(pair_cache.probes(), ref_pair_cache.probes());
        EXPECT_EQ(pair_cache.hits(), ref_pair_cache.hits());
        EXPECT_EQ(pawn_cache.probes(), 4U * fens.size());
        if (!tiny) {
            EXPECT_GT(pair_cache.hits(), 0U);
        }
    }
}

TEST(NnueQuad4PartTest, BuildPartsGivesZeroPartsWithoutQuad4) {
    if constexpr (nnue::kQuad4) GTEST_SKIP() << "builds without Quad-4 only";
    const auto net = nnue::Network::make_test_random(0xB0117A48ULL);
    const Position pos = parse(kFens[1]);
    Quad4PawnCache pawn_cache(16);
    nnue::Quad4PairCache pair_cache(16);
    std::array<Quad4Part, 2> parts = {patterned_part(10), patterned_part(11)};
    nnue::quad4_prefetch(pos, pawn_cache, pair_cache);
    nnue::quad4_build_parts(pos, *net, pawn_cache, pair_cache, parts);
    EXPECT_TRUE(same_part(parts[0], Quad4Part{}));
    EXPECT_TRUE(same_part(parts[1], Quad4Part{}));
}

TEST(NnueQuad4PartTest, BandReplaceEqualsAddSubThenCopy) {
    // Needs no net: runs in every build.
    std::mt19937 rng(0x5EB1ACEU);
    std::array<std::int16_t, nnue::kFtDim> half{};
    for (std::int16_t& v : half) v = static_cast<std::int16_t>(rng() & 0xFFFFU);
    Quad4Part in_half;
    Quad4Part wanted;
    for (std::size_t i = 0; i < in_half.values.size(); ++i) {
        in_half.values[i] = static_cast<std::int16_t>(rng() & 0xFFFFU);
        wanted.values[i] = static_cast<std::int16_t>(rng() & 0xFFFFU);
    }
    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        in_half.psqt[s] = static_cast<std::int32_t>(rng() % 100000U) - 50000;
        wanted.psqt[s] = static_cast<std::int32_t>(rng() % 100000U) - 50000;
    }

    std::array<std::int16_t, nnue::kFtDim> expected = half;
    nnue::quad4_band_add_sub(expected.data(), wanted, in_half);

    std::array<std::int16_t, nnue::kFtDim> got = half;
    Quad4Part held = in_half;
    nnue::quad4_band_replace(got.data(), held, wanted);
    EXPECT_TRUE(got == expected);
    EXPECT_TRUE(same_part(held, wanted));

    // Replacing a part with itself changes nothing.
    std::array<std::int16_t, nnue::kFtDim> same = got;
    nnue::quad4_band_replace(same.data(), held, held);
    EXPECT_TRUE(same == got);
    EXPECT_TRUE(same_part(held, wanted));
}

TEST(NnueQuad4PartTest, BandAddChangesOnlyTheBandBlocks) {
    // Needs no net: runs in every build.
    std::mt19937 rng(0xBADC0DEU);
    std::array<std::int16_t, nnue::kFtDim> half{};
    for (std::int16_t& v : half) v = static_cast<std::int16_t>(rng() & 0xFFFFU);
    const Quad4Part add = patterned_part(1);

    std::array<std::int16_t, nnue::kFtDim> got = half;
    nnue::quad4_band_add(got.data(), add);

    std::size_t changed = 0;
    for (std::size_t idx = 0; idx < nnue::kFtDim; ++idx) {
        std::int16_t expect = half[idx];
        if (idx >= nnue::kQ4BandLo && idx < nnue::kQ4BandLo + 128) {
            expect = wrap16(static_cast<int>(half[idx]) +
                            static_cast<int>(add.values[idx - nnue::kQ4BandLo]));
        } else if (idx >= nnue::kQ4BandHi && idx < nnue::kQ4BandHi + 128) {
            expect = wrap16(static_cast<int>(half[idx]) +
                            static_cast<int>(add.values[128 + idx - nnue::kQ4BandHi]));
        }
        EXPECT_EQ(got[idx], expect) << "index " << idx;
        if (got[idx] != half[idx]) ++changed;
    }
    // Every added value is in 1..1000, so each of the 256 band values changes.
    EXPECT_EQ(changed, 256U);
}

TEST(NnueQuad4PartTest, BandAddSubEqualsAddThenRemoveWithWrap) {
    std::array<std::int16_t, nnue::kFtDim> half{};
    for (std::size_t i = 0; i < half.size(); ++i) {
        half[i] = static_cast<std::int16_t>(32767 - static_cast<int>(i % 200U));
    }
    Quad4Part add;
    Quad4Part sub;
    for (std::size_t i = 0; i < add.values.size(); ++i) {
        // Large values of both signs, so that the sums leave the int16 range in both directions.
        add.values[i] = static_cast<std::int16_t>(32000 - static_cast<int>(i % 300U));
        sub.values[i] = static_cast<std::int16_t>(-32000 + static_cast<int>(i % 250U));
    }

    std::array<std::int16_t, nnue::kFtDim> got = half;
    nnue::quad4_band_add_sub(got.data(), add, sub);

    // Add a, then remove b, in 32-bit arithmetic, reduced to int16 at the end.
    for (std::size_t idx = 0; idx < nnue::kFtDim; ++idx) {
        int expect = half[idx];
        if (idx >= nnue::kQ4BandLo && idx < nnue::kQ4BandLo + 128) {
            const std::size_t i = idx - nnue::kQ4BandLo;
            expect = expect + static_cast<int>(add.values[i]) - static_cast<int>(sub.values[i]);
        } else if (idx >= nnue::kQ4BandHi && idx < nnue::kQ4BandHi + 128) {
            const std::size_t i = 128 + idx - nnue::kQ4BandHi;
            expect = expect + static_cast<int>(add.values[i]) - static_cast<int>(sub.values[i]);
        }
        EXPECT_EQ(got[idx], wrap16(expect)) << "index " << idx;
    }

    // And it equals band_add of `add` followed by the removal of `sub`.
    std::array<std::int16_t, nnue::kFtDim> stepwise = half;
    nnue::quad4_band_add(stepwise.data(), add);
    for (std::size_t i = 0; i < 128; ++i) {
        stepwise[nnue::kQ4BandLo + i] = wrap16(static_cast<int>(stepwise[nnue::kQ4BandLo + i]) -
                                               static_cast<int>(sub.values[i]));
        stepwise[nnue::kQ4BandHi + i] = wrap16(static_cast<int>(stepwise[nnue::kQ4BandHi + i]) -
                                               static_cast<int>(sub.values[128 + i]));
    }
    EXPECT_TRUE(got == stepwise);

    // Swapping a part for itself changes nothing.
    std::array<std::int16_t, nnue::kFtDim> same = half;
    nnue::quad4_band_add_sub(same.data(), add, add);
    EXPECT_TRUE(same == half);
}

// The reference pawn part: the row lists of quad4_pawn_rows (left in `rows`) summed by
// quad4_part_add_rows from zero.
Quad4Part pawn_part_from_rows(Bitboard white, Bitboard black, Color c, bool mirror,
                              const nnue::Network& net, Quad4Rows& rows) {
    rows.clear();
    nnue::quad4_pawn_rows(white, black, c, mirror, rows);
    Quad4Part part;
    nnue::quad4_part_add_rows(rows, net, part);
    return part;
}

TEST(NnueQuad4PartTest, FusedPawnPartEqualsRowLists) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xFA57BA5EULL);
    constexpr Bitboard kMiddleRanks = 0x00FFFFFFFFFFFF00ULL;

    // Pawn structures as (White's pawns, Black's pawns).
    std::vector<std::pair<Bitboard, Bitboard>> structures;
    structures.emplace_back(0, 0);
    structures.emplace_back(0x000000000000FF00ULL, 0x00FF000000000000ULL);  // start position
    structures.emplace_back(kMiddleRanks, 0);
    structures.emplace_back(0, kMiddleRanks);
    structures.emplace_back(0x0000FF00FF00FF00ULL, 0x00FF00FF00FF0000ULL);  // alternating ranks
    structures.emplace_back(0x0055555555555500ULL, 0x00AAAAAAAAAAAA00ULL);  // alternating files
    structures.emplace_back(0x00AAAAAAAAAAAA00ULL, 0x0055555555555500ULL);

    // Random pawn sets on ranks 2..7 of several densities, the colours apart.
    std::mt19937_64 rng(0xFA57BA5EULL);
    for (int i = 0; i < 3000; ++i) {
        Bitboard white = rng() & kMiddleRanks;
        Bitboard black = rng() & kMiddleRanks;
        for (int k = 0; k < i % 4; ++k) {
            white &= rng();
            black &= rng();
        }
        black &= ~white;
        structures.emplace_back(white, black);
    }
    // A few with bits on ranks 1 and 8 as well: both ways ignore those squares.
    for (int i = 0; i < 50; ++i) {
        const Bitboard white = rng() & rng();
        structures.emplace_back(white, rng() & rng() & ~white);
    }
    // The pawn structures of playout positions.
    for (const std::string& fen : fused_test_fens()) {
        const Position pos = parse(fen);
        structures.emplace_back(pos.pieces(Color::White, PieceType::Pawn),
                                pos.pieces(Color::Black, PieceType::Pawn));
    }

    // Every role of both colours and every space state must occur in the reference rows, so
    // that the comparison covers each of them.
    std::array<std::array<bool, 7>, 2> role_seen{};
    std::array<bool, 3> state_seen{};
    std::size_t checked = 0;
    std::size_t failures = 0;
    Quad4Rows rows{};
    for (const auto& [white, black] : structures) {
        for (const Color c : {Color::White, Color::Black}) {
            for (const bool mirror : {false, true}) {
                const Quad4Part expected = pawn_part_from_rows(white, black, c, mirror, *net, rows);
                for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                    const std::size_t n = rows.count[q];
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t row = rows.rows[q][i];
                        if (row < nnue::kQ4SpaceBase) {
                            const std::size_t struct_row = row - nnue::kQ4StructBase;
                            role_seen[struct_row / 7U / 48U][struct_row % 7U] = true;
                        } else if (row < nnue::kQ4FreeBase) {
                            state_seen[(row - nnue::kQ4SpaceBase) % 3U] = true;
                        } else {
                            ADD_FAILURE() << "quad4_pawn_rows gave a non-pawn row " << row;
                        }
                    }
                }

                // A dirty output: quad4_pawn_part must overwrite every value.
                Quad4Part got = patterned_part(checked % 7U);
                got.psqt.fill(-4321);
                nnue::quad4_pawn_part(white, black, c, mirror, *net, got);
                ++checked;
                if (!same_part(got, expected)) {
                    ++failures;
                    if (failures <= 5) {
                        ADD_FAILURE() << "white pawns " << white << " black pawns " << black
                                      << " perspective " << index(c) << " mirror " << mirror;
                    }
                }
            }
        }
    }
    EXPECT_EQ(failures, 0U) << "of " << checked << " pawn parts";
    EXPECT_EQ(checked, 4U * structures.size());
    for (std::size_t colour = 0; colour < 2; ++colour) {
        for (std::size_t role = 0; role < 7; ++role) {
            EXPECT_TRUE(role_seen[colour][role]) << "colour " << colour << " role " << role;
        }
    }
    for (std::size_t state = 0; state < 3; ++state) {
        EXPECT_TRUE(state_seen[state]) << "space state " << state;
    }
}

TEST(NnueQuad4PartTest, CacheReturnsPawnPartOnMissesAndHits) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xCAC4E001ULL);
    Quad4PawnCache cache(64);
    std::uint64_t probes = 0;
    std::uint64_t hits = 0;
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        const Bitboard white = pos.pieces(Color::White, PieceType::Pawn);
        const Bitboard black = pos.pieces(Color::Black, PieceType::Pawn);
        for (const Color c : {Color::White, Color::Black}) {
            Quad4Part expected;
            nnue::quad4_pawn_part(white, black, c, mirror_of(pos, c), *net, expected);

            cache.clear();  // keeps the counters
            const Quad4Part miss = cache.probe(white, black, c, mirror_of(pos, c), *net);
            ++probes;
            EXPECT_TRUE(same_part(miss, expected)) << fen << " perspective " << index(c);
            EXPECT_EQ(cache.probes(), probes);
            EXPECT_EQ(cache.hits(), hits);

            const Quad4Part hit = cache.probe(white, black, c, mirror_of(pos, c), *net);
            ++probes;
            ++hits;
            EXPECT_TRUE(same_part(hit, expected)) << fen << " perspective " << index(c);
            EXPECT_EQ(cache.probes(), probes);
            EXPECT_EQ(cache.hits(), hits);
        }
    }
    EXPECT_EQ(cache.entries(), 64U);
}

TEST(NnueQuad4PartTest, CacheNeverAnswersForAnotherIdentity) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xCAC4E002ULL);
    Quad4PawnCache cache(2);  // one slot per perspective: every probe evicts the last one
    EXPECT_EQ(cache.entries(), 2U);
    std::mt19937_64 rng(0x1D3A71CULL);
    constexpr Bitboard kMiddleRanks = 0x00FFFFFFFFFFFF00ULL;
    for (int i = 0; i < 400; ++i) {
        const Bitboard white = rng() & rng() & kMiddleRanks;
        const Bitboard black = rng() & rng() & kMiddleRanks & ~white;
        const Color c = (rng() & 1U) != 0 ? Color::Black : Color::White;
        const bool mirror = (rng() & 1U) != 0;
        Quad4Part expected;
        nnue::quad4_pawn_part(white, black, c, mirror, *net, expected);
        const Quad4Part got = cache.probe(white, black, c, mirror, *net);
        ASSERT_TRUE(same_part(got, expected)) << "probe " << i;
    }
    EXPECT_EQ(cache.probes(), 400U);
}

TEST(NnueQuad4PartTest, CacheKeepsPerspectivesApart) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xCAC4E003ULL);
    const Bitboard white = bit(square(1, 3)) | bit(square(2, 3)) | bit(square(5, 4));
    const Bitboard black = bit(square(6, 5)) | bit(square(3, 6));
    Quad4PawnCache cache(16);

    const Quad4Part as_white = cache.probe(white, black, Color::White, false, *net);
    const Quad4Part as_black = cache.probe(white, black, Color::Black, false, *net);
    EXPECT_EQ(cache.probes(), 2U);
    EXPECT_EQ(cache.hits(), 0U);
    EXPECT_FALSE(same_part(as_white, as_black));

    Quad4Part expected_white;
    Quad4Part expected_black;
    nnue::quad4_pawn_part(white, black, Color::White, false, *net, expected_white);
    nnue::quad4_pawn_part(white, black, Color::Black, false, *net, expected_black);
    EXPECT_TRUE(same_part(as_white, expected_white));
    EXPECT_TRUE(same_part(as_black, expected_black));

    // Both are still there: neither evicted the other.
    EXPECT_TRUE(same_part(cache.probe(white, black, Color::White, false, *net), expected_white));
    EXPECT_TRUE(same_part(cache.probe(white, black, Color::Black, false, *net), expected_black));
    EXPECT_EQ(cache.probes(), 4U);
    EXPECT_EQ(cache.hits(), 2U);
}

TEST(NnueQuad4PartTest, CacheTellsMirrorApartAndPawnlessFromEmptySlot) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xCAC4E004ULL);
    const Bitboard white = bit(square(1, 3)) | bit(square(2, 3));  // b4, c4

    {
        Quad4PawnCache cache(16);
        const Quad4Part plain = cache.probe(white, 0, Color::White, false, *net);
        const Quad4Part mirrored = cache.probe(white, 0, Color::White, true, *net);
        EXPECT_EQ(cache.probes(), 2U);
        EXPECT_EQ(cache.hits(), 0U);
        EXPECT_FALSE(same_part(plain, mirrored));
        Quad4Part expected_plain;
        Quad4Part expected_mirrored;
        nnue::quad4_pawn_part(white, 0, Color::White, false, *net, expected_plain);
        nnue::quad4_pawn_part(white, 0, Color::White, true, *net, expected_mirrored);
        EXPECT_TRUE(same_part(plain, expected_plain));
        EXPECT_TRUE(same_part(mirrored, expected_mirrored));
    }
    {
        // An empty slot looks like "no pawns, White, no mirror": it must still be a miss.
        Quad4PawnCache cache(16);
        const Quad4Part first = cache.probe(0, 0, Color::White, false, *net);
        EXPECT_EQ(cache.probes(), 1U);
        EXPECT_EQ(cache.hits(), 0U);
        for (const std::int16_t v : first.values) ASSERT_EQ(v, 0);
        for (const std::int32_t v : first.psqt) ASSERT_EQ(v, 0);
        const Quad4Part second = cache.probe(0, 0, Color::White, false, *net);
        EXPECT_EQ(cache.probes(), 2U);
        EXPECT_EQ(cache.hits(), 1U);
        EXPECT_TRUE(same_part(first, second));
    }
}

TEST(NnueQuad4PartTest, CacheForgetsAfterClearAndResetsCounters) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xCAC4E005ULL);
    const Bitboard white = bit(square(3, 3)) | bit(square(4, 3));  // d4, e4
    Quad4PawnCache cache(16);

    (void)cache.probe(white, 0, Color::White, false, *net);
    cache.clear();
    (void)cache.probe(white, 0, Color::White, false, *net);
    EXPECT_EQ(cache.probes(), 2U);
    EXPECT_EQ(cache.hits(), 0U);

    (void)cache.probe(white, 0, Color::White, false, *net);
    EXPECT_EQ(cache.hits(), 1U);
    cache.reset_counters();
    EXPECT_EQ(cache.probes(), 0U);
    EXPECT_EQ(cache.hits(), 0U);

    // reset_counters keeps the entries.
    (void)cache.probe(white, 0, Color::White, false, *net);
    EXPECT_EQ(cache.probes(), 1U);
    EXPECT_EQ(cache.hits(), 1U);
}

TEST(NnueQuad4PartTest, PartBuildersGiveZeroPartsWithoutQuad4) {
    if constexpr (nnue::kQuad4) GTEST_SKIP() << "builds without Quad-4 only";
    const auto net = nnue::Network::make_test_random(0xCAC4E006ULL);
    const Position pos = parse(kFens[1]);
    for (const Color c : {Color::White, Color::Black}) {
        Quad4Part dirty = patterned_part(5);
        dirty.psqt.fill(777);
        nnue::quad4_pawn_part(pos.pieces(Color::White, PieceType::Pawn),
                              pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c),
                              *net, dirty);
        EXPECT_TRUE(same_part(dirty, Quad4Part{}));

        dirty = patterned_part(6);
        dirty.psqt.fill(888);
        nnue::quad4_position_part(pos, c, *net, dirty);
        EXPECT_TRUE(same_part(dirty, Quad4Part{}));
    }

    Quad4PawnCache cache(16);
    const Quad4Part from_cache =
        cache.probe(pos.pieces(Color::White, PieceType::Pawn),
                    pos.pieces(Color::Black, PieceType::Pawn), Color::White,
                    mirror_of(pos, Color::White), *net);
    EXPECT_TRUE(same_part(from_cache, Quad4Part{}));

    Quad4Part untouched = patterned_part(7);
    const Quad4Part before = untouched;
    Quad4Rows empty{};
    empty.clear();
    nnue::quad4_part_add_rows(empty, *net, untouched);
    EXPECT_TRUE(same_part(untouched, before));
}

}  // namespace
}  // namespace mm::test
