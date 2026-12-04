// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "nnue/architecture.h"
#include "nnue/network.h"
#include "nnue/quad4b_features.h"
#include "nnue/quad4b_part.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// Tests of the Quad-4b band sums, the two caches and the search path quad4b_write_bands. Those
// that read the band rows skip themselves outside a Quad-4b build; the cache-key tests need no
// net and run everywhere; the "does nothing" tests run outside a Quad-4b build only.
namespace mm::test {
namespace {

using nnue::Quad4bBand;
using nnue::Quad4bPawnCache;
using nnue::Quad4bQuadCache;
using nnue::Quad4bRows;
using Half = std::array<std::int16_t, nnue::kFtDim>;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

bool mirror_of(const Position& pos, Color c) {
    return nnue::king_needs_mirror(c, pos.king_square(c));
}

std::int16_t wrap16(int value) {
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(value));
}

// An independent sum of band rows, written from the contract: value k of the band of quadrant q
// lives at quad4_band_slot(q, k) - kQ4BandLo (k < 32) or 128 + quad4_band_slot(q, k) - kQ4BandHi.
std::size_t band_index(std::size_t q, std::size_t k) {
    const std::size_t slot = nnue::quad4_band_slot(q, k);
    return k < nnue::kQ4HalfBand ? slot - nnue::kQ4BandLo : 128U + (slot - nnue::kQ4BandHi);
}

Quad4bBand reference_sum(const std::vector<std::size_t>& rows, const nnue::Network& net,
                         Quad4bBand band = {}) {
    for (const std::size_t row : rows) {
        const std::size_t q = nnue::quad4b_row_quadrant(row);
        const std::int8_t* w = net.q4b_row(row);
        for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
            std::int16_t& v = band[band_index(q, k)];
            v = wrap16(static_cast<int>(v) + static_cast<int>(w[k]));
        }
    }
    return band;
}

Quad4bRows to_rows(const std::vector<std::size_t>& rows) {
    Quad4bRows list{};
    list.clear();
    for (const std::size_t row : rows) list.push(nnue::quad4b_row_quadrant(row), row);
    return list;
}

std::vector<std::size_t> flatten(const Quad4bRows& rows) {
    std::vector<std::size_t> out;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) out.push_back(rows.rows[q][i]);
    }
    return out;
}

// The band biases (ft_bias at the band slots) in band-block order.
Quad4bBand band_bias(const nnue::Network& net) {
    Quad4bBand bias{};
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
            bias[band_index(q, k)] = net.ft_bias[nnue::quad4_band_slot(q, k)];
        }
    }
    return bias;
}

// The pawn part as the pawn cache holds it (the band biases plus the pawn rows), from the
// reference lists and the plain sum.
Quad4bBand pawn_part_reference(Bitboard white, Bitboard black, Color c, bool mirror,
                               const nnue::Network& net) {
    Quad4bRows rows{};
    rows.clear();
    nnue::quad4b_pawn_rows(white, black, c, mirror, rows);
    Quad4bBand band = band_bias(net);
    nnue::quad4b_add_rows(rows, net, band);
    return band;
}

const char* const kFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    "k7/8/8/8/2pQ4/8/8/K7 w - - 0 1",
    // Promoted pieces: nine queens; three knights, three bishops and three rooks in one quadrant.
    "qqqqqqqq/q7/7k/8/8/8/PP6/K7 w - - 0 1",
    "4k3/8/8/8/8/NNN5/BBB5/RRR1K3 w - - 0 1",
};

// The board of `pos` square by square: '.' for an empty square, else the FEN letter.
std::array<char, 64> board_of(const Position& pos) {
    constexpr std::array<char, 6> kWhite = {'P', 'N', 'B', 'R', 'Q', 'K'};
    constexpr std::array<char, 6> kBlack = {'p', 'n', 'b', 'r', 'q', 'k'};
    std::array<char, 64> board{};
    for (unsigned s = 0; s < 64; ++s) {
        const Piece piece = pos.piece_at(static_cast<Square>(s));
        if (piece.empty()) {
            board[s] = '.';
        } else {
            board[s] = (piece.color == Color::White ? kWhite : kBlack)[index(piece.type)];
        }
    }
    return board;
}

// The FEN of a board given square by square (board_of), with no castling or en passant.
std::string board_fen(const std::array<char, 64>& board, char side) {
    std::string out;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const char c = board[static_cast<std::size_t>(rank * 8 + file)];
            if (c == '.') {
                ++empty;
                continue;
            }
            if (empty > 0) out.push_back(static_cast<char>('0' + empty));
            empty = 0;
            out.push_back(c);
        }
        if (empty > 0) out.push_back(static_cast<char>('0' + empty));
        if (rank > 0) out.push_back('/');
    }
    out.push_back(' ');
    out.push_back(side);
    out += " - - 0 1";
    return out;
}

// The FEN list, positions with the kings on either wing, and positions from seeded random legal
// playouts (both sides to move).
std::vector<std::string> test_fens() {
    std::vector<std::string> fens(std::begin(kFens), std::end(kFens));
    fens.push_back("4k3/pppp4/8/8/8/8/4PPPP/4K3 w - - 0 1");
    fens.push_back("r3k3/pppp4/8/8/8/8/PPPP4/4K1NR w - - 0 1");
    fens.push_back("3k4/pppp1ppp/8/8/8/8/PPPPPPPP/R3K2R b - - 0 1");
    fens.push_back("2k5/ppp5/8/3n4/3N4/8/PPP2PPP/1R4K1 w - - 0 1");
    fens.push_back("6k1/ppp2ppp/3b4/8/8/3B4/PPP5/2K5 b - - 0 1");
    const std::array<std::string, 3> starts = {
        std::string{kFens[0]}, std::string{kFens[1]},
        std::string{"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"}};
    std::mt19937_64 rng(0x4B0A4D02ULL);
    std::size_t added = 0;
    for (std::size_t game = 0; added < 300; ++game) {
        Position pos = parse(starts[game % starts.size()]);
        for (int ply = 0; ply < 90; ++ply) {
            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
            if (ply % 3 == 1) {
                fens.push_back(pos.fen());
                ++added;
            }
        }
    }
    return fens;
}

// The two accumulator halves expected after quad4b_write_bands: `before` with every band slot
// replaced by the reference band of that perspective.
Half with_bands(const Half& before, const Quad4bBand& band) {
    Half out = before;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
            out[nnue::quad4_band_slot(q, k)] = band[band_index(q, k)];
        }
    }
    return out;
}

Half random_half(std::mt19937& rng) {
    Half half{};
    for (std::int16_t& v : half) v = static_cast<std::int16_t>(rng() & 0xFFFFU);
    return half;
}

// How many quadrant lookups quad4b_write_bands makes: one per real quadrant holding a knight,
// bishop, rook, queen or king.
std::uint64_t quadrants_with_pieces(const Position& pos) {
    Bitboard pieces = 0;
    for (const Color c : {Color::White, Color::Black}) {
        for (const PieceType t : {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                                  PieceType::Queen, PieceType::King}) {
            pieces |= pos.pieces(c, t);
        }
    }
    constexpr std::array<Bitboard, 4> kBlocks = {0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
                                                 0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL};
    std::uint64_t n = 0;
    for (const Bitboard block : kBlocks) {
        if ((pieces & block) != 0) ++n;
    }
    return n;
}

TEST(NnueQuad4bPartTest, AddRowsEqualsIndependentSum) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0A11CEULL);
    std::mt19937 rng(0x4B600DU);

    std::vector<std::size_t> chosen;
    for (int i = 0; i < 60; ++i) chosen.push_back(rng() % nnue::kQ4bRows);
    // The same row three times: it is added three times.
    chosen.push_back(chosen[0]);
    chosen.push_back(chosen[0]);
    // One row of each group, so that every base is touched.
    chosen.push_back(nnue::kQ4bPieceBase + 700);
    chosen.push_back(nnue::kQ4bStructBase + 5);
    chosen.push_back(nnue::kQ4bSpaceBase + 100);
    chosen.push_back(nnue::kQ4bFreeBase + 77);
    chosen.push_back(nnue::kQ4bPairBase + 9000);

    const Quad4bBand expected = reference_sum(chosen, *net);
    Quad4bBand got{};
    nnue::quad4b_add_rows(to_rows(chosen), *net, got);
    EXPECT_TRUE(got == expected);

    // The order of the rows does not matter.
    std::vector<std::size_t> reversed = chosen;
    std::reverse(reversed.begin(), reversed.end());
    Quad4bBand got_reversed{};
    nnue::quad4b_add_rows(to_rows(reversed), *net, got_reversed);
    EXPECT_TRUE(got_reversed == expected);

    // It adds to what is there and does not clear first.
    Quad4bBand twice = got;
    nnue::quad4b_add_rows(to_rows(chosen), *net, twice);
    EXPECT_TRUE(twice == reference_sum(chosen, *net, expected));

    // An empty list changes nothing.
    Quad4bBand unchanged = got;
    Quad4bRows empty{};
    empty.clear();
    nnue::quad4b_add_rows(empty, *net, unchanged);
    EXPECT_TRUE(unchanged == got);
}

TEST(NnueQuad4bPartTest, AddRowsWrapsLikeInt16) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0A11CFULL);
    // Start near both ends of the int16 range and add one row 500 times: the sums leave the
    // range and must wrap exactly as int16 arithmetic modulo 2^16.
    Quad4bBand start{};
    for (std::size_t i = 0; i < start.size(); ++i) {
        start[i] = static_cast<std::int16_t>(i % 2 == 0 ? 32700 : -32700);
    }
    // Four calls of 125 rows: one quadrant list holds at most kQ4bMaxRowsPerQuadrant rows.
    static_assert(125 <= nnue::kQ4bMaxRowsPerQuadrant, "a chunk must fit in one list");
    const std::vector<std::size_t> rows(500, nnue::kQ4bPairBase + 4321);
    Quad4bBand got = start;
    for (std::size_t first = 0; first < rows.size(); first += 125) {
        const auto begin = rows.begin() + static_cast<std::ptrdiff_t>(first);
        nnue::quad4b_add_rows(to_rows(std::vector<std::size_t>(begin, begin + 125)), *net, got);
    }
    EXPECT_TRUE(got == reference_sum(rows, *net, start));
}

TEST(NnueQuad4bPartTest, BandReferenceIsBiasPlusEveryRow) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0AB1A5ULL);
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        for (const Color c : {Color::White, Color::Black}) {
            Quad4bRows rows{};
            nnue::quad4b_rows(pos, c, rows);
            const Quad4bBand expected = reference_sum(flatten(rows), *net, band_bias(*net));
            EXPECT_TRUE(nnue::quad4b_band_reference(pos, c, *net) == expected)
                << fen << " perspective " << index(c);
        }
    }
}

// Runs quad4b_write_bands over every position with the given caches and checks both halves
// against the reference (band slots) and against their old contents (every other slot). Also
// checks the probe counts. Returns how many positions were checked.
std::size_t check_write_bands(const std::vector<std::string>& fens, const nnue::Network& net,
                              Quad4bPawnCache& pawn_cache, Quad4bQuadCache& quad_cache,
                              std::mt19937& rng, const char* label) {
    std::size_t checked = 0;
    for (const std::string& fen : fens) {
        const Position pos = parse(fen);
        const Half white_before = random_half(rng);
        const Half black_before = random_half(rng);
        Half white = white_before;
        Half black = black_before;

        const std::uint64_t pawn_probes = pawn_cache.probes();
        const std::uint64_t quad_probes = quad_cache.probes();
        nnue::quad4b_write_bands(pos, net, pawn_cache, quad_cache, white.data(), black.data());
        EXPECT_EQ(pawn_cache.probes() - pawn_probes, 2U) << label << ": " << fen;
        EXPECT_EQ(quad_cache.probes() - quad_probes, quadrants_with_pieces(pos))
            << label << ": " << fen;

        const Half white_expected =
            with_bands(white_before, nnue::quad4b_band_reference(pos, Color::White, net));
        const Half black_expected =
            with_bands(black_before, nnue::quad4b_band_reference(pos, Color::Black, net));
        EXPECT_TRUE(white == white_expected) << label << ": " << fen << " White's half";
        EXPECT_TRUE(black == black_expected) << label << ": " << fen << " Black's half";

        // Writing again over the written halves gives the same halves (the bands are overwritten,
        // not added to).
        nnue::quad4b_write_bands(pos, net, pawn_cache, quad_cache, white.data(), black.data());
        EXPECT_TRUE(white == white_expected) << label << ": " << fen << " White's half, again";
        EXPECT_TRUE(black == black_expected) << label << ": " << fen << " Black's half, again";
        ++checked;
    }
    return checked;
}

TEST(NnueQuad4bPartTest, WriteBandsEqualsReferenceWithDefaultCaches) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0AFA57ULL);
    const std::vector<std::string> fens = test_fens();
    std::mt19937 rng(0x4B0A0001U);

    Quad4bPawnCache pawn_cache;
    Quad4bQuadCache quad_cache;
    EXPECT_EQ(pawn_cache.entries(), nnue::kDefaultQuad4bPawnCacheEntries);
    EXPECT_EQ(quad_cache.entries(), nnue::kDefaultQuad4bQuadCacheEntries);

    // Two passes over the same positions with the same caches: the second one hits.
    EXPECT_EQ(check_write_bands(fens, *net, pawn_cache, quad_cache, rng, "first pass"),
              fens.size());
    const std::uint64_t pawn_hits = pawn_cache.hits();
    const std::uint64_t quad_hits = quad_cache.hits();
    EXPECT_EQ(check_write_bands(fens, *net, pawn_cache, quad_cache, rng, "second pass"),
              fens.size());
    EXPECT_GT(pawn_cache.hits(), pawn_hits);
    EXPECT_GT(quad_cache.hits(), quad_hits);
    EXPECT_LE(pawn_cache.hits(), pawn_cache.probes());
    EXPECT_LE(quad_cache.hits(), quad_cache.probes());

    pawn_cache.reset_counters();
    quad_cache.reset_counters();
    EXPECT_EQ(pawn_cache.probes(), 0U);
    EXPECT_EQ(pawn_cache.hits(), 0U);
    EXPECT_EQ(quad_cache.probes(), 0U);
    EXPECT_EQ(quad_cache.hits(), 0U);
}

TEST(NnueQuad4bPartTest, WriteBandsEqualsReferenceWithSmallestCaches) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0AFA58ULL);
    const std::vector<std::string> fens = test_fens();
    std::mt19937 rng(0x4B0A0002U);

    // One pawn entry per perspective and one quadrant entry: the quadrants of one call evict each
    // other, so every entry must be used before the next lookup.
    Quad4bPawnCache pawn_cache(2);
    Quad4bQuadCache quad_cache(1);
    EXPECT_EQ(pawn_cache.entries(), 2U);
    EXPECT_EQ(quad_cache.entries(), 1U);
    for (int pass = 0; pass < 2; ++pass) {
        EXPECT_EQ(check_write_bands(fens, *net, pawn_cache, quad_cache, rng,
                                    pass == 0 ? "smallest, first pass" : "smallest, second pass"),
                  fens.size());
    }
    // The repeated call on each position finds both pawn entries.
    EXPECT_GT(pawn_cache.hits(), 0U);
}

TEST(NnueQuad4bPartTest, CachesFollowANewNetAfterClear) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0A0C01ULL);
    const auto other = nnue::Network::make_test_random(0x4B0A0C02ULL);
    const std::vector<std::string> fens = test_fens();
    std::mt19937 rng(0x4B0A0003U);

    Quad4bPawnCache pawn_cache;
    Quad4bQuadCache quad_cache;
    check_write_bands(fens, *net, pawn_cache, quad_cache, rng, "first net");

    // After clear() every lookup misses at first (clear() keeps the counters).
    pawn_cache.clear();
    quad_cache.clear();
    const Position pos = parse(kFens[1]);
    Half white{};
    Half black{};
    const std::uint64_t pawn_hits = pawn_cache.hits();
    const std::uint64_t quad_hits = quad_cache.hits();
    nnue::quad4b_write_bands(pos, *other, pawn_cache, quad_cache, white.data(), black.data());
    EXPECT_EQ(pawn_cache.hits(), pawn_hits) << "the first pawn lookups after clear() must miss";
    EXPECT_EQ(quad_cache.hits(), quad_hits) << "the first quadrant lookups after clear() must miss";

    // The second net's results, not the first one's.
    check_write_bands(fens, *other, pawn_cache, quad_cache, rng, "second net");
}

TEST(NnueQuad4bPartTest, PawnCacheReturnsThePawnPartOnMissesAndHits) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA01ULL);
    Quad4bPawnCache cache(64);
    std::uint64_t probes = 0;
    std::uint64_t hits = 0;
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        const Bitboard white = pos.pieces(Color::White, PieceType::Pawn);
        const Bitboard black = pos.pieces(Color::Black, PieceType::Pawn);
        for (const Color c : {Color::White, Color::Black}) {
            const Quad4bBand expected =
                pawn_part_reference(white, black, c, mirror_of(pos, c), *net);

            cache.clear();  // keeps the counters
            const Quad4bBand miss = cache.probe(white, black, c, mirror_of(pos, c), *net);
            ++probes;
            EXPECT_TRUE(miss == expected) << fen << " perspective " << index(c);
            EXPECT_EQ(cache.probes(), probes);
            EXPECT_EQ(cache.hits(), hits);

            const Quad4bBand hit = cache.probe(white, black, c, mirror_of(pos, c), *net);
            ++probes;
            ++hits;
            EXPECT_TRUE(hit == expected) << fen << " perspective " << index(c);
            EXPECT_EQ(cache.probes(), probes);
            EXPECT_EQ(cache.hits(), hits);
        }
    }
    EXPECT_EQ(cache.entries(), 64U);
}

TEST(NnueQuad4bPartTest, PawnCacheNeverAnswersForAnotherIdentity) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA02ULL);
    Quad4bPawnCache cache(2);  // one slot per perspective: every new identity evicts the last one
    std::mt19937_64 rng(0x4B0A1D3AULL);
    constexpr Bitboard kMiddleRanks = 0x00FFFFFFFFFFFF00ULL;
    for (int i = 0; i < 400; ++i) {
        const Bitboard white = rng() & rng() & kMiddleRanks;
        const Bitboard black = rng() & rng() & kMiddleRanks & ~white;
        const Color c = (rng() & 1U) != 0 ? Color::Black : Color::White;
        const bool mirror = (rng() & 1U) != 0;
        const Quad4bBand expected = pawn_part_reference(white, black, c, mirror, *net);
        const Quad4bBand got = cache.probe(white, black, c, mirror, *net);
        ASSERT_TRUE(got == expected) << "probe " << i;
    }
    EXPECT_EQ(cache.probes(), 400U);
}

// The miss path builds the pawn part fused (no row lists): it must equal the list reference for
// pawn structures of every density, both perspectives and both mirror flags.
TEST(NnueQuad4bPartTest, FusedPawnPartEqualsRowLists) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA0FULL);
    Quad4bPawnCache cache(2);  // one slot per perspective: every probe below is a miss
    std::mt19937_64 rng(0x4B0AF05EULL);
    constexpr Bitboard kMiddleRanks = 0x00FFFFFFFFFFFF00ULL;
    std::size_t checked = 0;
    for (int density = 0; density < 4; ++density) {
        for (int i = 0; i < 1000; ++i) {
            Bitboard white = rng() & kMiddleRanks;
            Bitboard black = rng() & kMiddleRanks;
            for (int d = 0; d < density; ++d) {
                white &= rng();
                black &= rng();
            }
            black &= ~white;
            const Color c = (i & 1) != 0 ? Color::Black : Color::White;
            const bool mirror = (i & 2) != 0;
            cache.clear();
            const Quad4bBand got = cache.probe(white, black, c, mirror, *net);
            ASSERT_TRUE(got == pawn_part_reference(white, black, c, mirror, *net))
                << "density " << density << " structure " << i;
            ++checked;
        }
    }
    EXPECT_EQ(cache.hits(), 0U);
    EXPECT_EQ(checked, 4000U);
}

TEST(NnueQuad4bPartTest, PawnCacheKeepsPerspectivesAndMirrorApart) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA03ULL);
    const Bitboard white = bit(square(1, 3)) | bit(square(2, 3)) | bit(square(5, 4));
    const Bitboard black = bit(square(6, 5)) | bit(square(3, 6));
    Quad4bPawnCache cache(16);

    const Quad4bBand as_white = cache.probe(white, black, Color::White, false, *net);
    const Quad4bBand as_black = cache.probe(white, black, Color::Black, false, *net);
    const Quad4bBand mirrored = cache.probe(white, black, Color::White, true, *net);
    EXPECT_EQ(cache.probes(), 3U);
    EXPECT_EQ(cache.hits(), 0U);
    EXPECT_FALSE(as_white == as_black);
    EXPECT_FALSE(as_white == mirrored);
    EXPECT_TRUE(as_white == pawn_part_reference(white, black, Color::White, false, *net));
    EXPECT_TRUE(as_black == pawn_part_reference(white, black, Color::Black, false, *net));
    EXPECT_TRUE(mirrored == pawn_part_reference(white, black, Color::White, true, *net));
}

TEST(NnueQuad4bPartTest, PawnCacheEmptySlotIsAMissAndClearForgets) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA04ULL);
    {
        // An empty slot holds the identity words 0 and 0, close to "no pawns, White, no mirror":
        // the first probe of that identity must still be a miss.
        Quad4bPawnCache cache(16);
        const Quad4bBand first = cache.probe(0, 0, Color::White, false, *net);
        EXPECT_EQ(cache.probes(), 1U);
        EXPECT_EQ(cache.hits(), 0U);
        EXPECT_TRUE(first == band_bias(*net)) << "no pawns: the part is the biases alone";
        const Quad4bBand second = cache.probe(0, 0, Color::White, false, *net);
        EXPECT_EQ(cache.hits(), 1U);
        EXPECT_TRUE(first == second);
    }
    {
        const Bitboard white = bit(square(3, 3)) | bit(square(4, 3));  // d4, e4
        Quad4bPawnCache cache(16);
        (void)cache.probe(white, 0, Color::White, false, *net);
        cache.clear();
        (void)cache.probe(white, 0, Color::White, false, *net);
        EXPECT_EQ(cache.probes(), 2U);
        EXPECT_EQ(cache.hits(), 0U);
        (void)cache.probe(white, 0, Color::White, false, *net);
        EXPECT_EQ(cache.hits(), 1U);
        cache.reset_counters();
        // reset_counters keeps the entries.
        (void)cache.probe(white, 0, Color::White, false, *net);
        EXPECT_EQ(cache.probes(), 1U);
        EXPECT_EQ(cache.hits(), 1U);
    }
}

TEST(NnueQuad4bPartTest, QuadCacheKeysAndSizes) {
    // Needs no net: runs in every build.
    EXPECT_EQ(Quad4bQuadCache(0).entries(), 1U);
    EXPECT_EQ(Quad4bQuadCache(5).entries(), 8U);
    EXPECT_EQ(Quad4bPawnCache(0).entries(), 2U);
    EXPECT_EQ(Quad4bPawnCache(5).entries(), 8U);

    constexpr std::uint64_t kValid = std::uint64_t{1} << 44U;  // set in every real key
    Quad4bQuadCache cache(4);
    bool hit = true;

    // A fresh slot is empty: even the all-zero key misses, and a word 1 of 0 never hits.
    cache.prefetch(0, 0);
    (void)cache.find_or_claim(0, 0, hit);
    EXPECT_FALSE(hit);
    (void)cache.find_or_claim(0, 0, hit);
    EXPECT_FALSE(hit) << "word 1 == 0 marks an empty slot and must never hit";

    // A real key (bit 44 set) misses once, then hits; another word 1 never hits.
    cache.prefetch(0, kValid);
    (void)cache.find_or_claim(0, kValid, hit);
    EXPECT_FALSE(hit);
    Quad4bQuadCache::Entry& claimed = cache.find_or_claim(0, kValid, hit);
    EXPECT_TRUE(hit) << "a key with word 0 == 0 is still a real key";
    claimed.sums[0].values[3] = 77;
    Quad4bQuadCache::Entry& again = cache.find_or_claim(0, kValid, hit);
    EXPECT_TRUE(hit);
    EXPECT_EQ(again.sums[0].values[3], 77);
    (void)cache.find_or_claim(0, kValid | 1U, hit);
    EXPECT_FALSE(hit);
    EXPECT_EQ(cache.probes(), 6U);
    EXPECT_EQ(cache.hits(), 2U);

    (void)cache.find_or_claim(5, kValid | 2U, hit);
    EXPECT_FALSE(hit);
    (void)cache.find_or_claim(5, kValid | 2U, hit);
    EXPECT_TRUE(hit);
    cache.clear();
    (void)cache.find_or_claim(5, kValid | 2U, hit);
    EXPECT_FALSE(hit) << "clear() forgets every key";
    cache.reset_counters();
    EXPECT_EQ(cache.probes(), 0U);
    EXPECT_EQ(cache.hits(), 0U);

    // The slot-taking calls are the same lookups: find_or_claim_at(slot_of(key)) finds what
    // find_or_claim stored, and the other way round.
    const std::uint64_t key0 = 0x0123456789ABCDEFULL;
    const std::uint64_t key1 = kValid | 0x77U;
    const std::size_t slot = cache.slot_of(key0, key1);
    EXPECT_LT(slot, cache.entries());
    cache.prefetch_slot(slot);
    Quad4bQuadCache::Entry& stored = cache.find_or_claim(key0, key1, hit);
    EXPECT_FALSE(hit);
    stored.sums[1].values[5] = -9;
    Quad4bQuadCache::Entry& found = cache.find_or_claim_at(slot, key0, key1, hit);
    EXPECT_TRUE(hit);
    EXPECT_EQ(&found, &stored);
    EXPECT_EQ(found.sums[1].values[5], -9);
    (void)cache.find_or_claim_at(cache.slot_of(key0, key1 + 1U), key0, key1 + 1U, hit);
    EXPECT_FALSE(hit);
    (void)cache.find_or_claim_at(cache.slot_of(key0, key1 + 1U), key0, key1 + 1U, hit);
    EXPECT_TRUE(hit);
    (void)cache.find_or_claim(key0, key1 + 1U, hit);
    EXPECT_TRUE(hit);
}

// The pawn cache tells apart identities that differ in one pawn, in the mirror flag, or by the
// two colours swapped; pawns on ranks 1 and 8 do not count (no part reads them). With one slot
// per perspective every probe below compares against the last identity of its perspective.
TEST(NnueQuad4bPartTest, PawnCacheIdentityIsExact) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0ACA05ULL);
    const Bitboard a = bit(square(0, 1)) | bit(square(3, 3));  // a2, d4
    const Bitboard b = bit(square(4, 6)) | bit(square(1, 5));  // e7, b6
    const Bitboard a1 = bit(square(0, 0));
    const Bitboard h8 = bit(square(7, 7));
    struct Probe {
        Bitboard white;
        Bitboard black;
        bool mirror;
        bool hit;
    };
    const std::array<Probe, 12> probes = {{
        {0, 0, false, false},
        {0, 0, false, true},
        {0, 0, true, false},
        {a, b, true, false},
        {a, b, false, false},
        {b, a, false, false},
        {a, b, false, false},
        {a | bit(square(2, 2)), b, false, false},
        {a, b | bit(square(2, 2)), false, false},
        {a | a1, b | h8, false, false},  // ranks 1 and 8 ignored: (a, b), not the last one
        {a | h8, b | a1, false, true},   // ranks 1 and 8 ignored: (a, b) again
        {a, b, false, true},
    }};
    for (const Color c : {Color::White, Color::Black}) {
        Quad4bPawnCache cache(2);
        for (std::size_t i = 0; i < probes.size(); ++i) {
            const Probe& p = probes[i];
            const std::uint64_t hits = cache.hits();
            const Quad4bBand got = cache.probe(p.white, p.black, c, p.mirror, *net);
            EXPECT_EQ(cache.hits() - hits, p.hit ? 1U : 0U)
                << "probe " << i << " perspective " << index(c);
            ASSERT_TRUE(got == pawn_part_reference(p.white, p.black, c, p.mirror, *net))
                << "probe " << i << " perspective " << index(c);
        }
    }
}

// Quadrant keys: positions that differ from each other in one thing inside one quadrant (a
// piece's colour, kind or square, a pawn, or a king crossing the mirror line, which changes the
// view of every other quadrant), evaluated one after the other with shared caches. A key that
// missed a difference would hit the other position's entry and give its sums.
TEST(NnueQuad4bPartTest, QuadrantKeysTellEveryChangeApart) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0A0E01ULL);
    std::vector<std::string> fens = {
        // Quadrant a1-d4 unchanged while White's, then Black's, mirror flag changes.
        "4k3/8/8/3K4/8/8/1N6/8 w - - 0 1",
        "4k3/8/8/4K3/8/8/1N6/8 w - - 0 1",
        "3k4/8/8/4K3/8/8/1N6/8 w - - 0 1",
        "4k3/8/8/4K3/8/8/1N6/8 w - - 0 1",
        // One piece of quadrant a1-d4: colour, kind, square; a pawn beside it of either colour.
        "4k3/8/8/8/8/8/1N6/7K w - - 0 1",
        "4k3/8/8/8/8/8/1n6/7K w - - 0 1",
        "4k3/8/8/8/8/8/1B6/7K w - - 0 1",
        "4k3/8/8/8/8/8/2N5/7K w - - 0 1",
        "4k3/8/8/8/8/1P6/1N6/7K w - - 0 1",
        "4k3/8/8/8/8/1p6/1N6/7K w - - 0 1",
        "4k3/8/8/8/8/8/1N6/7K w - - 0 1",
    };

    // Random single changes of the test positions: one square emptied or given another piece,
    // or a king moved to an empty square. Changes that make an illegal position are skipped.
    constexpr std::array<char, 10> kPieces = {'P', 'N', 'B', 'R', 'Q', 'p', 'n', 'b', 'r', 'q'};
    std::mt19937_64 rng(0x4B0A0E02ULL);
    const std::vector<std::string> bases = test_fens();
    std::size_t changed_count = 0;
    for (std::size_t i = 0; i < bases.size(); i += 2) {
        const Position base = parse(bases[i]);
        const char side = base.side_to_move() == Color::White ? 'w' : 'b';
        const std::array<char, 64> board = board_of(base);
        fens.push_back(board_fen(board, side));
        for (int m = 0; m < 6; ++m) {
            std::array<char, 64> changed = board;
            const auto sq = static_cast<std::size_t>(rng() % 64U);
            const char now = changed[sq];
            if (now == 'K' || now == 'k') {
                const auto to = static_cast<std::size_t>(rng() % 64U);
                if (changed[to] != '.') continue;
                changed[to] = now;
                changed[sq] = '.';
            } else {
                const auto pick = static_cast<std::size_t>(rng() % (kPieces.size() + 1U));
                char put = pick < kPieces.size() ? kPieces[pick] : '.';
                const std::size_t rank = sq / 8U;
                if ((put == 'P' || put == 'p') && (rank == 0 || rank == 7)) put = '.';
                if (put == now) continue;
                changed[sq] = put;
            }
            const std::string fen = board_fen(changed, side);
            if (!Position::from_fen(fen)) continue;
            fens.push_back(fen);
            ++changed_count;
        }
    }
    EXPECT_GT(changed_count, 100U);

    Quad4bPawnCache pawn_cache;
    Quad4bQuadCache quad_cache;
    std::mt19937 half_rng(0x4B0A0E03U);
    EXPECT_EQ(check_write_bands(fens, *net, pawn_cache, quad_cache, half_rng, "single changes"),
              fens.size());
    EXPECT_GT(quad_cache.hits(), 0U);
}

TEST(NnueQuad4bPartTest, WriteBandsDoesNothingWithoutQuad4b) {
    if constexpr (nnue::kQuad4b) GTEST_SKIP() << "builds without Quad-4b only";
    const auto net = nnue::Network::make_test_random(0x4B0A0D01ULL);
    std::mt19937 rng(0x4B0A0004U);
    const Position pos = parse(kFens[1]);
    Quad4bPawnCache pawn_cache(16);
    Quad4bQuadCache quad_cache(16);
    const Half white_before = random_half(rng);
    const Half black_before = random_half(rng);
    Half white = white_before;
    Half black = black_before;
    nnue::quad4b_write_bands(pos, *net, pawn_cache, quad_cache, white.data(), black.data());
    EXPECT_TRUE(white == white_before);
    EXPECT_TRUE(black == black_before);

    // The pawn cache gives zero parts; the reference band is the bias alone.
    const Quad4bBand part = pawn_cache.probe(pos.pieces(Color::White, PieceType::Pawn),
                                             pos.pieces(Color::Black, PieceType::Pawn),
                                             Color::White, mirror_of(pos, Color::White), *net);
    EXPECT_TRUE(part == Quad4bBand{});
    const Quad4bBand bias = band_bias(*net);
    EXPECT_TRUE(nnue::quad4b_band_reference(pos, Color::Black, *net) == bias);

    // quad4b_add_rows reads nothing and changes nothing.
    Quad4bRows rows{};
    nnue::quad4b_rows(pos, Color::White, rows);
    Quad4bBand untouched = bias;
    nnue::quad4b_add_rows(rows, *net, untouched);
    EXPECT_TRUE(untouched == bias);
}

}  // namespace
}  // namespace mm::test
