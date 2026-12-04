// SPDX-License-Identifier: AGPL-3.0-or-later
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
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
#include "nnue/quad4b_features.h"
#include "nnue/quad4b_part.h"
#include "platform/cpu_features.h"

// Tests of the Quad-4b accumulator and evaluation. They apply to Quad-4b builds only: each test
// starts by skipping itself elsewhere. The references are built here with plain loops from the
// feature rows, the band rows of quad4b_rows and the dense scalar kernels, so they share nothing
// with the engine's span kernels, its band caches or its band writer.
namespace mm::test {
namespace {

using NamedKernels = std::pair<std::string, const nnue::KernelSet*>;

std::vector<NamedKernels> all_kernel_sets() {
    const cpu::Features features = cpu::detect();
    std::vector<NamedKernels> sets;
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

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

std::int16_t wrap_add(std::int16_t a, std::int16_t b) {
    return static_cast<std::int16_t>(
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(a) + static_cast<std::uint16_t>(b)));
}

// True for the accumulator values of the two band blocks.
bool is_band_slot(std::size_t i) {
    return (i >= nnue::kQ4BandLo && i < nnue::kQ4BandLo + nnue::kQ4BandBlock) ||
           (i >= nnue::kQ4BandHi && i < nnue::kQ4BandHi + nnue::kQ4BandBlock);
}

// Both kings on files e to h, Black to move, promotions, pawnless endings, king and pawn
// endings, and the usual busy middlegames.
const char* const kStartFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
    "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
    "4k3/8/8/8/8/8/8/4K2Q b - - 0 1",
    "5k2/8/8/8/8/8/8/5K2 b - - 0 1",
    "6k1/8/8/8/8/8/8/6K1 w - - 0 1",
    "4k3/1P1p4/8/2p5/8/8/PP1P2pp/4K3 w - - 0 1",
    "4k3/1P1p4/8/2p5/8/8/PP1P2pp/4K3 b - - 0 1",
    "7k/P6P/8/8/8/8/p6p/K7 w - - 0 1",
    "5rk1/4P1pp/8/8/8/8/3p1PPP/5RK1 b - - 0 1",
    "4k3/pp3p2/8/2pPP3/8/8/PP3PPP/4K3 w - c6 0 1",
    "6k1/5p2/6p1/7p/7P/6P1/5P2/6K1 b - - 0 1",
    "2r3k1/pp3ppp/4p3/3pP3/3P4/P1R5/1P3PPP/6K1 w - - 0 1",
    "2b3k1/pp1n1ppp/2p1p3/3pP3/3P4/2PB1N2/PP4PP/1K6 w - - 0 1",
    "4k3/8/8/8/N7/8/8/1N1K4 w - - 0 1",
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
};

// The start positions plus random playouts from some of them.
std::vector<std::string> test_fens() {
    std::vector<std::string> fens;
    for (const char* fen : kStartFens) fens.emplace_back(fen);
    std::mt19937_64 rng(0x51AD4EE2ULL);
    for (const std::size_t start : {std::size_t{0}, std::size_t{2}, std::size_t{11}, std::size_t{13}}) {
        for (int game = 0; game < 3; ++game) {
            Position pos = parse(kStartFens[start]);
            for (int ply = 0; ply < 40; ++ply) {
                const MoveList moves = legal_moves(pos);
                if (moves.empty()) break;
                pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
                if (ply % 5 == 4) fens.push_back(pos.fen());
            }
        }
    }
    return fens;
}

// One half built with plain loops: bias in every slot, then each piece row's trunk value t
// added at accumulator value quad4_trunk_slot(t); the PSQT sum of the piece rows.
struct HalfReference {
    std::array<std::int16_t, nnue::kFtDim> values{};
    std::array<std::int32_t, nnue::kNumStacks> psqt{};
};

HalfReference reference_half(const Position& pos, Color perspective, const nnue::Network& net) {
    HalfReference half;
    half.values = net.ft_bias;
    const Square ksq = pos.king_square(perspective);
    for (const Color color : {Color::White, Color::Black}) {
        for (std::size_t pt_idx = 0; pt_idx < 6; ++pt_idx) {
            const auto pt = static_cast<PieceType>(pt_idx);
            Bitboard bb = pos.pieces(color, pt);
            while (bb != 0) {
                const auto sq = static_cast<Square>(std::countr_zero(bb));
                bb &= bb - 1;
                const std::size_t feat = nnue::feature_index(perspective, ksq, color, pt, sq);
                const std::int16_t* row = net.ft_row(feat);
                for (std::size_t t = 0; t < 2 * nnue::kQ4TrunkHalf; ++t) {
                    std::int16_t& slot = half.values[nnue::quad4_trunk_slot(t)];
                    slot = wrap_add(slot, row[t]);
                }
                const std::int32_t* p = net.psqt_row(feat);
                for (std::size_t s = 0; s < nnue::kNumStacks; ++s) half.psqt[s] += p[s];
            }
        }
    }
    return half;
}

// The reference evaluation. `with_band_rows` false leaves the band rows out (the band slots
// hold the band biases alone), to show that they matter. Uses only the scalar kernels' dense
// path; the PSQT comes from the piece rows only.
nnue::EvalResult reference_eval(const Position& pos, const nnue::Network& net,
                                bool with_band_rows) {
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    nnue::Accumulator acc;
    for (const Color c : {Color::White, Color::Black}) {
        const HalfReference half = reference_half(pos, c, net);
        acc.values[index(c)] = half.values;
        acc.psqt[index(c)] = half.psqt;
        if (!with_band_rows) continue;
        nnue::Quad4bRows rows;
        nnue::quad4b_rows(pos, c, rows);
        for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
            for (std::size_t i = 0; i < rows.count[q]; ++i) {
                const std::size_t row = rows.rows[q][i];
                EXPECT_EQ(nnue::quad4b_row_quadrant(row), q);
                const std::int8_t* w = net.q4b_row(row);
                for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
                    std::int16_t& slot = acc.values[index(c)][nnue::quad4_band_slot(q, k)];
                    slot = wrap_add(slot, static_cast<std::int16_t>(w[k]));
                }
            }
        }
    }

    const Color stm = pos.side_to_move();
    const Color nstm = opposite(stm);
    alignas(64) std::array<std::uint8_t, nnue::kActDim> activated{};
    scalar.pairwise_activate(acc.values[index(stm)].data(), acc.values[index(nstm)].data(),
                             activated.data());
    const std::size_t stack_idx = nnue::piece_count_stack(std::popcount(pos.occupancy()));
    const std::int32_t nn_raw = scalar.eval_stack(activated.data(), net.stacks[stack_idx]);
    const std::int64_t nn_cp =
        (static_cast<std::int64_t>(nn_raw) * nnue::kOutputScale) / (nnue::kActMax * nnue::kQb);
    const std::int32_t psqt_diff =
        (acc.psqt[index(stm)][stack_idx] - acc.psqt[index(nstm)][stack_idx]) / 2;
    const std::int64_t psqt_cp = psqt_diff / nnue::kPsqtScale;
    return nnue::EvalResult{.score_cp = static_cast<int>(nn_cp + psqt_cp),
                            .stack_index = static_cast<int>(stack_idx)};
}

// Fills the band slots of both halves with values unrelated to the position.
void scramble_band_slots(nnue::Accumulator& acc, std::mt19937_64& rng) {
    for (auto& half : acc.values) {
        for (std::size_t i = 0; i < nnue::kFtDim; ++i) {
            if (is_band_slot(i)) {
                half[i] = static_cast<std::int16_t>(static_cast<int>(rng() % 4001U) - 2000);
            }
        }
    }
}

TEST(NnueQuad4bEvalTest, AccumulatorFromScratchHoldsBandBiasesAndTrunkSums) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0001ULL);
    const auto sets = all_kernel_sets();
    for (const std::string& fen : test_fens()) {
        const Position pos = parse(fen);
        for (const auto& [name, kernels] : sets) {
            nnue::Accumulator acc;
            nnue::refresh_from_scratch(pos, *net, *kernels, acc);
            for (const Color c : {Color::White, Color::Black}) {
                const HalfReference half = reference_half(pos, c, *net);
                ASSERT_EQ(acc.values[index(c)], half.values) << name << " " << fen;
                ASSERT_EQ(acc.psqt[index(c)], half.psqt) << name << " " << fen;
            }
        }
    }
}

// The refresh cache gives the same halves, band biases included, whatever was refreshed before.
TEST(NnueQuad4bEvalTest, RefreshCacheMatchesScratch) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0002ULL);
    for (const auto& [name, kernels] : all_kernel_sets()) {
        nnue::RefreshCache cache;
        cache.reset(*net);
        for (const std::string& fen : test_fens()) {
            const Position pos = parse(fen);
            nnue::Accumulator from_cache;
            cache.refresh_perspective(Color::White, pos, *net, *kernels, from_cache);
            cache.refresh_perspective(Color::Black, pos, *net, *kernels, from_cache);
            nnue::Accumulator scratch;
            nnue::refresh_from_scratch(pos, *net, *kernels, scratch);
            ASSERT_EQ(from_cache.values, scratch.values) << name << " " << fen;
            ASSERT_EQ(from_cache.psqt, scratch.psqt) << name << " " << fen;
        }
    }
}

// An incremental update writes the trunk spans only: the band slots of the destination keep
// what they held, and the trunk and PSQT equal the child's scratch accumulator.
TEST(NnueQuad4bEvalTest, DeltaUpdateWritesTrunkOnly) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0003ULL);
    constexpr std::int16_t kSentinel = 0x1234;
    std::size_t checked = 0;
    for (const auto& [name, kernels] : all_kernel_sets()) {
        for (const char* fen : kStartFens) {
            Position pos = parse(fen);
            nnue::Accumulator parent;
            nnue::refresh_from_scratch(pos, *net, *kernels, parent);
            for (const Move move : legal_moves(pos)) {
                const Piece moved = pos.piece_at(move.from());
                pos.make_move(move);
                const nnue::MoveDelta delta =
                    nnue::make_move_delta(pos, move, moved, pos.last_captured());
                nnue::Accumulator scratch;
                nnue::refresh_from_scratch(pos, *net, *kernels, scratch);
                for (const Color c : {Color::White, Color::Black}) {
                    if (delta.refresh[index(c)]) continue;
                    nnue::Accumulator child;
                    for (auto& half : child.values) half.fill(kSentinel);
                    nnue::apply_delta_to_perspective(delta, c, *net, *kernels, parent, child);
                    for (std::size_t i = 0; i < nnue::kFtDim; ++i) {
                        const std::int16_t want =
                            is_band_slot(i) ? kSentinel : scratch.values[index(c)][i];
                        ASSERT_EQ(child.values[index(c)][i], want)
                            << name << " value " << i << " after " << move_to_uci(move)
                            << " on " << fen;
                    }
                    ASSERT_EQ(child.psqt[index(c)], scratch.psqt[index(c)]) << name << " " << fen;
                    ++checked;
                }
                pos.unmake_move(move);
            }
        }
    }
    EXPECT_GT(checked, 200U);
}

TEST(NnueQuad4bEvalTest, EvaluatePositionMatchesReference) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0004ULL);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    const std::vector<std::string> fens = test_fens();
    EXPECT_GE(fens.size(), 40U);
    for (const std::string& fen : fens) {
        const Position pos = parse(fen);
        const nnue::EvalResult expected = reference_eval(pos, *net, true);
        const nnue::EvalResult got = nnue::evaluate_position(pos, *net, scalar);
        EXPECT_EQ(got.score_cp, expected.score_cp) << fen;
        EXPECT_EQ(got.stack_index, expected.stack_index) << fen;
    }
}

TEST(NnueQuad4bEvalTest, EveryKernelSetGivesTheScalarScore) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0005ULL);
    const auto sets = all_kernel_sets();
    for (const std::string& fen : test_fens()) {
        const Position pos = parse(fen);
        const nnue::EvalResult reference = nnue::evaluate_position(pos, *net, *sets[0].second);
        for (const auto& [name, kernels] : sets) {
            const nnue::EvalResult got = nnue::evaluate_position(pos, *net, *kernels);
            EXPECT_EQ(got.score_cp, reference.score_cp) << name << " " << fen;
            EXPECT_EQ(got.stack_index, reference.stack_index) << name << " " << fen;
        }
    }
}

// The evaluate_accumulator overloads read the trunk of their accumulator only: whatever the band
// slots hold, they give evaluate_position's result.
TEST(NnueQuad4bEvalTest, OverloadsIgnoreTheBandSlotsOfTheirInput) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0006ULL);
    std::mt19937_64 rng(0x4B06ULL);
    for (const auto& [name, kernels] : all_kernel_sets()) {
        for (const std::string& fen : test_fens()) {
            const Position pos = parse(fen);
            const nnue::EvalResult expected = nnue::evaluate_position(pos, *net, *kernels);
            nnue::Accumulator acc;
            nnue::refresh_from_scratch(pos, *net, *kernels, acc);
            scramble_band_slots(acc, rng);
            const nnue::EvalResult a = nnue::evaluate_accumulator(pos, acc, *net, *kernels);
            const nnue::EvalResult b =
                nnue::evaluate_accumulator(pos, acc, nullptr, *net, *kernels);
            const nnue::EvalResult c = nnue::evaluate_accumulator(
                pos, acc, nullptr, std::array<const nnue::PawnPart*, 2>{nullptr, nullptr}, *net,
                *kernels);
            for (const nnue::EvalResult& got : {a, b, c}) {
                EXPECT_EQ(got.score_cp, expected.score_cp) << name << " " << fen;
                EXPECT_EQ(got.stack_index, expected.stack_index) << name << " " << fen;
            }
        }
    }
}

// The search's path: an accumulator whose band slots were written by quad4b_write_bands (over
// scrambled values, with default and smallest caches, twice so that the second pass hits),
// evaluated as it is by evaluate_accumulator_quad4b, gives evaluate_position's result, and its
// band slots equal quad4b_band_reference.
TEST(NnueQuad4bEvalTest, WrittenBandsGiveTheSameScore) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x4B0007ULL);
    std::mt19937_64 rng(0x4B07ULL);
    const std::vector<std::string> fens = test_fens();
    for (const bool tiny : {false, true}) {
        for (const auto& [name, kernels] : all_kernel_sets()) {
            nnue::Quad4bPawnCache pawn_cache = tiny ? nnue::Quad4bPawnCache(2)
                                                    : nnue::Quad4bPawnCache();
            nnue::Quad4bQuadCache quad_cache = tiny ? nnue::Quad4bQuadCache(1)
                                                    : nnue::Quad4bQuadCache();
            for (int pass = 0; pass < 2; ++pass) {
                for (const std::string& fen : fens) {
                    const Position pos = parse(fen);
                    nnue::Accumulator acc;
                    nnue::refresh_from_scratch(pos, *net, *kernels, acc);
                    const nnue::Accumulator trunk = acc;
                    scramble_band_slots(acc, rng);
                    nnue::quad4b_write_bands(pos, *net, pawn_cache, quad_cache,
                                             acc.values[index(Color::White)].data(),
                                             acc.values[index(Color::Black)].data());
                    for (const Color c : {Color::White, Color::Black}) {
                        const nnue::Quad4bBand band = nnue::quad4b_band_reference(pos, c, *net);
                        for (std::size_t i = 0; i < nnue::kQ4BandBlock; ++i) {
                            ASSERT_EQ(acc.values[index(c)][nnue::kQ4BandLo + i], band[i])
                                << name << " tiny " << tiny << " pass " << pass << " " << fen;
                            ASSERT_EQ(acc.values[index(c)][nnue::kQ4BandHi + i],
                                      band[nnue::kQ4BandBlock + i])
                                << name << " tiny " << tiny << " pass " << pass << " " << fen;
                        }
                        for (std::size_t i = 0; i < nnue::kFtDim; ++i) {
                            if (is_band_slot(i)) continue;
                            ASSERT_EQ(acc.values[index(c)][i], trunk.values[index(c)][i])
                                << name << " trunk value " << i << " changed on " << fen;
                        }
                    }
                    const nnue::EvalResult direct =
                        nnue::evaluate_accumulator_quad4b(pos, acc, *net, *kernels);
                    const nnue::EvalResult expected =
                        nnue::evaluate_position(pos, *net, *kernels);
                    EXPECT_EQ(direct.score_cp, expected.score_cp) << name << " " << fen;
                    EXPECT_EQ(direct.stack_index, expected.stack_index) << name << " " << fen;
                }
            }
            EXPECT_GT(pawn_cache.hits(), 0U) << name << " tiny " << tiny;
        }
    }
}

// The band weights reach the score: two different random nets both agree with their own
// reference, they disagree with each other, and leaving the band rows out of the reference no
// longer matches the engine.
TEST(NnueQuad4bEvalTest, BandWeightsAreUsedAndTrackedByTheReference) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net_a = nnue::Network::make_test_random(303);
    const auto net_b = nnue::Network::make_test_random(404);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::size_t differ_between_nets = 0;
    std::size_t differ_without_bands = 0;
    for (const std::string& fen : test_fens()) {
        const Position pos = parse(fen);
        const nnue::EvalResult got_a = nnue::evaluate_position(pos, *net_a, scalar);
        const nnue::EvalResult got_b = nnue::evaluate_position(pos, *net_b, scalar);
        EXPECT_EQ(got_a.score_cp, reference_eval(pos, *net_a, true).score_cp) << fen;
        EXPECT_EQ(got_b.score_cp, reference_eval(pos, *net_b, true).score_cp) << fen;
        if (got_a.score_cp != got_b.score_cp) ++differ_between_nets;
        if (got_a.score_cp != reference_eval(pos, *net_a, false).score_cp) {
            ++differ_without_bands;
        }
    }
    EXPECT_GT(differ_between_nets, 0U);
    EXPECT_GT(differ_without_bands, 0U);
}

}  // namespace
}  // namespace mm::test
