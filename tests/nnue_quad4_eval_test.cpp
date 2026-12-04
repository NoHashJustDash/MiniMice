// SPDX-License-Identifier: AGPL-3.0-or-later
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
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
#include "nnue/quad4_features.h"
#include "nnue/quad4_part.h"
#include "platform/cpu_features.h"

// Tests of the Quad-4 evaluation. They apply to Quad-4 builds only: each test starts by skipping
// itself elsewhere. The reference is built here from the rows of quad4_rows and the dense scalar
// kernels, so it shares nothing with the engine's part code or its band-add loops.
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
};

// The start positions plus a few random playouts from some of them.
std::vector<std::string> test_fens() {
    std::vector<std::string> fens;
    for (const char* fen : kStartFens) fens.emplace_back(fen);
    std::mt19937_64 rng(0x51AD4EE1ULL);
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

// The reference evaluation. `with_aux` false leaves the aux rows out (used to show that they
// matter). Uses only the scalar kernels' dense path.
nnue::EvalResult reference_eval(const Position& pos, const nnue::Network& net, bool with_aux) {
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    nnue::Accumulator acc;
    nnue::refresh_from_scratch(pos, net, scalar, acc);

    if (with_aux) {
        for (const Color c : {Color::White, Color::Black}) {
            nnue::Quad4Rows rows;
            nnue::quad4_rows(pos, c, rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                for (std::size_t i = 0; i < rows.count[q]; ++i) {
                    const std::size_t row = rows.rows[q][i];
                    EXPECT_EQ(nnue::quad4_aux_row_quadrant(row), q);
                    const std::int16_t* w = net.q4_row(row);
                    for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
                        std::int16_t& slot = acc.values[index(c)][nnue::quad4_band_slot(q, k)];
                        slot = wrap_add(slot, w[k]);
                    }
                    const std::int32_t* p = net.q4_psqt_row(row);
                    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
                        acc.psqt[index(c)][s] += p[s];
                    }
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

TEST(NnueQuad4EvalTest, EvaluatePositionMatchesReference) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x7A11D0C5ULL);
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

TEST(NnueQuad4EvalTest, EveryKernelSetGivesTheScalarScore) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x0DDBA11ULL);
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

TEST(NnueQuad4EvalTest, PartsAlreadyInAccumulatorGiveTheSameScore) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0xBADC0FFEULL);
    for (const auto& [name, kernels] : all_kernel_sets()) {
        for (const std::string& fen : test_fens()) {
            const Position pos = parse(fen);
            nnue::Accumulator acc;
            nnue::refresh_from_scratch(pos, *net, *kernels, acc);
            nnue::Quad4Part white_part;
            nnue::Quad4Part black_part;
            nnue::quad4_position_part(pos, Color::White, *net, white_part);
            nnue::quad4_position_part(pos, Color::Black, *net, black_part);
            nnue::quad4_band_add(acc.values[index(Color::White)].data(), white_part);
            nnue::quad4_band_add(acc.values[index(Color::Black)].data(), black_part);
            const nnue::EvalResult direct = nnue::evaluate_accumulator_quad4(
                pos, acc, white_part, black_part, *net, *kernels);
            const nnue::EvalResult expected = nnue::evaluate_position(pos, *net, *kernels);
            EXPECT_EQ(direct.score_cp, expected.score_cp) << name << " " << fen;
            EXPECT_EQ(direct.stack_index, expected.stack_index) << name << " " << fen;
        }
    }
}

// The aux weights reach the score: two different random nets both agree with their own
// reference, they disagree with each other, and leaving the aux rows out of the reference no
// longer matches the engine.
TEST(NnueQuad4EvalTest, AuxWeightsAreUsedAndTrackedByTheReference) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net_a = nnue::Network::make_test_random(101);
    const auto net_b = nnue::Network::make_test_random(202);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::size_t differ_between_nets = 0;
    std::size_t differ_without_aux = 0;
    for (const std::string& fen : test_fens()) {
        const Position pos = parse(fen);
        const nnue::EvalResult got_a = nnue::evaluate_position(pos, *net_a, scalar);
        const nnue::EvalResult got_b = nnue::evaluate_position(pos, *net_b, scalar);
        EXPECT_EQ(got_a.score_cp, reference_eval(pos, *net_a, true).score_cp) << fen;
        EXPECT_EQ(got_b.score_cp, reference_eval(pos, *net_b, true).score_cp) << fen;
        if (got_a.score_cp != got_b.score_cp) ++differ_between_nets;
        if (got_a.score_cp != reference_eval(pos, *net_a, false).score_cp) ++differ_without_aux;
    }
    EXPECT_GT(differ_between_nets, 0U);
    EXPECT_GT(differ_without_aux, 0U);
}

}  // namespace
}  // namespace mm::test
