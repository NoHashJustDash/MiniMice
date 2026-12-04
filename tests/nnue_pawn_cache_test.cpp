// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <iterator>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "nnue/accumulator.h"
#include "nnue/architecture.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "nnue/pawn_cache.h"
#include "nnue/pawn_pair_features.h"
#include "platform/cpu_features.h"

// Tests of the pawn part and the pawn cache. They apply to pawn-pair builds only (other builds
// have no pawn-pair rows): each test starts by skipping itself there.
namespace mm::test {
namespace {

using nnue::PawnCache;
using nnue::PawnPart;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

bool mirror_of(const Position& pos, Color c) {
    return nnue::king_needs_mirror(c, pos.king_square(c));
}

PawnPart scratch_part(const Position& pos, Color c, const nnue::Network& net,
                      const nnue::KernelSet& kernels) {
    PawnPart part;
    nnue::compute_pawn_part(pos.pieces(Color::White, PieceType::Pawn),
                            pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c), net,
                            kernels, part);
    return part;
}

PawnPart scratch_part_bb(Bitboard white, Bitboard black, Color c, bool mirror,
                         const nnue::Network& net, const nnue::KernelSet& kernels) {
    PawnPart part;
    nnue::compute_pawn_part(white, black, c, mirror, net, kernels, part);
    return part;
}

bool same_part(const PawnPart& a, const PawnPart& b) {
    return a.values == b.values && a.psqt == b.psqt;
}

std::vector<std::pair<std::string, const nnue::KernelSet*>> all_kernel_sets() {
    const cpu::Features features = cpu::detect();
    std::vector<std::pair<std::string, const nnue::KernelSet*>> sets;
    sets.emplace_back("scalar", &nnue::scalar_kernels());
    sets.emplace_back("AVX2", &nnue::avx2_kernels());
    if (features.avx512f && features.avx512bw && features.os_zmm) {
        sets.emplace_back("AVX-512", &nnue::avx512_kernels());
        if (features.avx512vnni) {
            sets.emplace_back("AVX-512 VNNI", &nnue::avx512vnni_kernels());
        }
    }
    return sets;
}

const char* const kFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
};

TEST(NnuePawnCacheTest, PawnPartMatchesManualRowSum) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x1357924680ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const char* const fens[] = {kFens[0], kFens[1], kFens[2]};
    for (const char* fen : fens) {
        const Position pos = parse(fen);
        for (const Color c : {Color::White, Color::Black}) {
            nnue::PawnPairList list;
            nnue::compute_pawn_pair_features(pos, c, list);
            EXPECT_GT(list.size, 0U) << fen;

            std::array<std::int16_t, nnue::kPawnBandDim> values{};
            std::array<std::int32_t, nnue::kNumStacks> psqt{};
            for (std::size_t i = 0; i < list.size; ++i) {
                const std::size_t row = nnue::kPawnPairRowBase + list.idx[i];
                const std::int16_t* w = net->ft_row(row);
                for (std::size_t j = 0; j < nnue::kPawnBandDim; ++j) {
                    values[j] = static_cast<std::int16_t>(
                        static_cast<std::uint16_t>(values[j]) + static_cast<std::uint16_t>(w[j]));
                }
                const std::int32_t* p = net->psqt_row(row);
                for (std::size_t s = 0; s < nnue::kNumStacks; ++s) psqt[s] += p[s];
            }

            const PawnPart part = scratch_part(pos, c, *net, kernels);
            EXPECT_TRUE(part.values == values) << fen << " perspective " << index(c);
            EXPECT_TRUE(part.psqt == psqt) << fen << " perspective " << index(c);
        }
    }
}

TEST(NnuePawnCacheTest, BandAddSubMatchesScalar) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    std::mt19937 rng(0xBA4D1234U);
    constexpr std::size_t n = nnue::kPawnBandDim;
    const std::int16_t specials[] = {INT16_MIN, INT16_MAX, 0, 1, -1, 32766, -32767};
    for (int round = 0; round < 200; ++round) {
        std::array<std::int16_t, n> dst{};
        std::array<std::int16_t, n> add{};
        std::array<std::int16_t, n> sub{};
        const auto draw = [&]() {
            if (rng() % 3 == 0) return specials[rng() % std::size(specials)];
            return static_cast<std::int16_t>(static_cast<std::uint16_t>(rng() & 0xFFFFU));
        };
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = draw();
            add[i] = draw();
            sub[i] = draw();
        }

        std::array<std::int16_t, n> expect_add = dst;
        std::array<std::int16_t, n> expect_add_sub = dst;
        for (std::size_t i = 0; i < n; ++i) {
            expect_add[i] = static_cast<std::int16_t>(
                static_cast<std::uint16_t>(static_cast<std::uint16_t>(dst[i]) +
                                           static_cast<std::uint16_t>(add[i])));
            expect_add_sub[i] = static_cast<std::int16_t>(
                static_cast<std::uint16_t>(static_cast<std::uint16_t>(dst[i]) +
                                           static_cast<std::uint16_t>(add[i]) -
                                           static_cast<std::uint16_t>(sub[i])));
        }

        std::array<std::int16_t, n> got_add = dst;
        nnue::pawn_band_add(got_add.data(), add.data());
        EXPECT_TRUE(got_add == expect_add) << "round " << round;

        std::array<std::int16_t, n> got_add_sub = dst;
        nnue::pawn_band_add_sub(got_add_sub.data(), add.data(), sub.data());
        EXPECT_TRUE(got_add_sub == expect_add_sub) << "round " << round;
    }
}

TEST(NnuePawnCacheTest, CacheEqualsScratchOnPlayouts) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x2468ace013579ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    PawnCache cache(8);  // tiny on purpose, so that entries are overwritten
    std::mt19937_64 rng(0xC0FFEE1234ULL);

    const char* const starts[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        // A pawn one step from promotion for each side, white to move.
        "4k3/1P1p4/8/2p5/8/8/PP1P2pp/4K3 w - - 0 1",
        // En passant is possible on the first move.
        "4k3/pp3p2/8/2pPP3/8/8/PP3PPP/4K3 w - c6 0 1",
    };

    std::size_t checked = 0;
    for (const char* start : starts) {
        for (int game = 0; game < 16; ++game) {
            Position pos = parse(start);
            for (int ply = 0; ply < 80; ++ply) {
                for (const Color c : {Color::White, Color::Black}) {
                    const PawnPart& cached = cache.probe(
                        pos.pieces(Color::White, PieceType::Pawn),
                        pos.pieces(Color::Black, PieceType::Pawn), c, mirror_of(pos, c), *net,
                        kernels);
                    const PawnPart expected = scratch_part(pos, c, *net, kernels);
                    ASSERT_TRUE(same_part(cached, expected))
                        << pos.fen() << " perspective " << index(c);
                }
                ++checked;
                const MoveList moves = legal_moves(pos);
                if (moves.empty()) break;
                pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
            }
        }
    }
    EXPECT_GE(checked, 2000U);
    EXPECT_GT(cache.hits(), 0U);
    EXPECT_EQ(cache.probes(), checked * 2U);
}

// A part built from the previous position's part (adding and removing only the rows of the pairs
// that changed) equals the part built from scratch, along whole games, including promotions and
// en passant. A base for the same pawns and an empty base are covered as well.
TEST(NnuePawnCacheTest, PartFromBaseEqualsScratch) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x13572468ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    std::mt19937_64 rng(0xBEEF5EEDULL);

    const char* const starts[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "4k3/1P1p4/8/2p5/8/8/PP1P2pp/4K3 w - - 0 1",
        "4k3/pp3p2/8/2pPP3/8/8/PP3PPP/4K3 w - c6 0 1",
    };

    std::size_t checked = 0;
    std::size_t pawn_changes = 0;
    for (const char* start : starts) {
        for (int game = 0; game < 12; ++game) {
            Position pos = parse(start);
            for (const Color c : {Color::White, Color::Black}) {
                // Empty base: the same as from scratch.
                PawnPart from_nothing;
                nnue::compute_pawn_part_from(nnue::PawnPartBase{},
                                             pos.pieces(Color::White, PieceType::Pawn),
                                             pos.pieces(Color::Black, PieceType::Pawn), c,
                                             mirror_of(pos, c), *net, from_nothing);
                ASSERT_TRUE(same_part(from_nothing, scratch_part(pos, c, *net, kernels)));
            }
            for (int ply = 0; ply < 80; ++ply) {
                const MoveList moves = legal_moves(pos);
                if (moves.empty()) break;
                const Bitboard white_before = pos.pieces(Color::White, PieceType::Pawn);
                const Bitboard black_before = pos.pieces(Color::Black, PieceType::Pawn);
                const std::array<bool, 2> mirror_before = {mirror_of(pos, Color::White),
                                                           mirror_of(pos, Color::Black)};
                const std::array<PawnPart, 2> part_before = {
                    scratch_part(pos, Color::White, *net, kernels),
                    scratch_part(pos, Color::Black, *net, kernels)};
                pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
                const Bitboard white_after = pos.pieces(Color::White, PieceType::Pawn);
                const Bitboard black_after = pos.pieces(Color::Black, PieceType::Pawn);
                if (white_after != white_before || black_after != black_before) ++pawn_changes;
                for (const Color c : {Color::White, Color::Black}) {
                    // A base is only valid for the same mirror.
                    if (mirror_of(pos, c) != mirror_before[index(c)]) continue;
                    nnue::PawnPartBase base;
                    base.part = &part_before[index(c)];
                    base.white_pawns = white_before;
                    base.black_pawns = black_before;
                    PawnPart built;
                    nnue::compute_pawn_part_from(base, white_after, black_after, c,
                                                 mirror_of(pos, c), *net, built);
                    ASSERT_TRUE(same_part(built, scratch_part(pos, c, *net, kernels)))
                        << pos.fen() << " perspective " << index(c);
                    ++checked;
                }
            }
        }
    }
    EXPECT_GE(checked, 2000U);
    EXPECT_GE(pawn_changes, 200U);
}

TEST(NnuePawnCacheTest, PawnlessPositionIsMissThenHit) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(11);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Position pos = parse("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    PawnCache cache(16);

    const PawnPart first =
        cache.probe(0, 0, Color::White, mirror_of(pos, Color::White), *net, kernels);
    EXPECT_EQ(cache.probes(), 1U);
    EXPECT_EQ(cache.hits(), 0U);
    for (const std::int16_t v : first.values) ASSERT_EQ(v, 0);
    for (const std::int32_t v : first.psqt) ASSERT_EQ(v, 0);

    const PawnPart& second =
        cache.probe(0, 0, Color::White, mirror_of(pos, Color::White), *net, kernels);
    EXPECT_EQ(cache.probes(), 2U);
    EXPECT_EQ(cache.hits(), 1U);
    EXPECT_TRUE(same_part(first, second));
}

TEST(NnuePawnCacheTest, SamePawnsDifferentMirrorAreDifferentEntries) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(12);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Bitboard white = bit(square(1, 3)) | bit(square(2, 3));  // b4, c4
    PawnCache cache(16);

    const PawnPart plain = cache.probe(white, 0, Color::White, false, *net, kernels);
    const PawnPart mirrored = cache.probe(white, 0, Color::White, true, *net, kernels);
    EXPECT_EQ(cache.probes(), 2U);
    EXPECT_EQ(cache.hits(), 0U);
    EXPECT_FALSE(same_part(plain, mirrored));
    EXPECT_TRUE(same_part(plain, scratch_part_bb(white, 0, Color::White, false, *net, kernels)));
    EXPECT_TRUE(same_part(mirrored, scratch_part_bb(white, 0, Color::White, true, *net, kernels)));
}

TEST(NnuePawnCacheTest, ClearForgetsEntries) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(13);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Bitboard white = bit(square(3, 3)) | bit(square(4, 3));  // d4, e4
    PawnCache cache(16);

    (void)cache.probe(white, 0, Color::White, false, *net, kernels);
    cache.clear();
    (void)cache.probe(white, 0, Color::White, false, *net, kernels);
    EXPECT_EQ(cache.probes(), 2U);
    EXPECT_EQ(cache.hits(), 0U);

    (void)cache.probe(white, 0, Color::White, false, *net, kernels);
    EXPECT_EQ(cache.hits(), 1U);
    cache.reset_counters();
    EXPECT_EQ(cache.probes(), 0U);
    EXPECT_EQ(cache.hits(), 0U);
}

TEST(NnuePawnCacheTest, EvaluateWithBandInAccumulatorEqualsNullParts) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0xabcdef12ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    PawnCache cache(64);
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        nnue::Accumulator acc;
        nnue::refresh_from_scratch(pos, *net, kernels, acc);

        const PawnPart white = cache.probe(pos.pieces(Color::White, PieceType::Pawn),
                                           pos.pieces(Color::Black, PieceType::Pawn),
                                           Color::White, mirror_of(pos, Color::White), *net,
                                           kernels);
        const PawnPart black = cache.probe(pos.pieces(Color::White, PieceType::Pawn),
                                           pos.pieces(Color::Black, PieceType::Pawn),
                                           Color::Black, mirror_of(pos, Color::Black), *net,
                                           kernels);
        // The caller adds the band into a copy of the piece accumulator.
        nnue::Accumulator with_band = acc;
        nnue::pawn_band_add(with_band.values[index(Color::White)].data(), white.values.data());
        nnue::pawn_band_add(with_band.values[index(Color::Black)].data(), black.values.data());
        const nnue::EvalResult cached = nnue::evaluate_accumulator(
            pos, with_band, nullptr, std::array<const PawnPart*, 2>{&white, &black}, *net,
            kernels);
        const nnue::EvalResult null_parts = nnue::evaluate_accumulator(
            pos, acc, nullptr, std::array<const PawnPart*, 2>{nullptr, nullptr}, *net, kernels);
        const nnue::EvalResult plain = nnue::evaluate_position(pos, *net, kernels);
        EXPECT_EQ(cached.score_cp, null_parts.score_cp) << fen;
        EXPECT_EQ(cached.stack_index, null_parts.stack_index) << fen;
        EXPECT_EQ(cached.score_cp, plain.score_cp) << fen;
        EXPECT_EQ(cached.stack_index, plain.stack_index) << fen;
    }
}

TEST(NnuePawnCacheTest, KernelSetsAgree) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x5eed5eedULL);
    const auto sets = all_kernel_sets();
    for (const char* fen : kFens) {
        const Position pos = parse(fen);
        const nnue::EvalResult reference = nnue::evaluate_position(pos, *net, *sets[0].second);
        for (const auto& [name, kernels] : sets) {
            const nnue::EvalResult got = nnue::evaluate_position(pos, *net, *kernels);
            EXPECT_EQ(got.score_cp, reference.score_cp) << name << " " << fen;
            EXPECT_EQ(got.stack_index, reference.stack_index) << name << " " << fen;
        }
    }
}

}  // namespace
}  // namespace mm::test
