// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "cli/command_loop.h"
#include "fixture_loader.h"
#include "nnue/accumulator.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"

namespace mm::test {
namespace {

TEST(NnueTest, BinaryRoundTripAndCorruptionDetection) {
    const auto net = nnue::Network::make_test_random(0x123456789abcdef0ULL);
    const std::vector<std::uint8_t> bytes = net->serialize();

    auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_TRUE(loaded) << loaded.error();
    EXPECT_EQ(loaded.value()->payload_sha256, net->payload_sha256);

    // Flip a payload byte -> SHA-256 must fail loudly.
    std::vector<std::uint8_t> flipped = bytes;
    flipped.back() ^= 0x01U;
    auto bad_sha = nnue::Network::load_from_bytes(flipped);
    EXPECT_FALSE(bad_sha);

    // Bad magic.
    std::vector<std::uint8_t> bad_magic = bytes;
    bad_magic[0] = 'X';
    EXPECT_FALSE(nnue::Network::load_from_bytes(bad_magic));

    // Bad version.
    std::vector<std::uint8_t> bad_ver = bytes;
    bad_ver[8] = 99;
    EXPECT_FALSE(nnue::Network::load_from_bytes(bad_ver));

    // Truncated buffer.
    EXPECT_FALSE(nnue::Network::load_from_bytes(
        std::span<const std::uint8_t>{bytes.data(), bytes.size() - 1}));
}

TEST(NnueTest, SimdMatchesScalarBitForBit) {
    const auto net = nnue::Network::make_test_random(0xcafebabe01020304ULL);
    const cpu::Features features = cpu::detect();
    const auto& scalar = nnue::scalar_kernels();

    std::vector<std::pair<std::string, const nnue::KernelSet*>> simd_paths;
    simd_paths.emplace_back("AVX2", &nnue::avx2_kernels());
    if (features.avx512f && features.avx512bw && features.os_zmm) {
        simd_paths.emplace_back("AVX-512", &nnue::avx512_kernels());
        if (features.avx512vnni) {
            simd_paths.emplace_back("AVX-512 VNNI", &nnue::avx512vnni_kernels());
        }
    }

    const auto check_position = [&](const Position& pos) {
        nnue::Accumulator acc_scalar;
        nnue::refresh_from_scratch(pos, *net, scalar, acc_scalar);
        const nnue::EvalResult ref = nnue::evaluate_accumulator(pos, acc_scalar, *net, scalar);

        for (const auto& [name, kernels] : simd_paths) {
            nnue::Accumulator acc_simd;
            nnue::refresh_from_scratch(pos, *net, *kernels, acc_simd);
            ASSERT_EQ(acc_simd.values, acc_scalar.values) << name << " FT mismatch on " << pos.fen();
            ASSERT_EQ(acc_simd.psqt, acc_scalar.psqt) << name << " PSQT mismatch on " << pos.fen();

            const nnue::EvalResult got = nnue::evaluate_accumulator(pos, acc_simd, *net, *kernels);
            ASSERT_EQ(got.score_cp, ref.score_cp) << name << " score mismatch on " << pos.fen();
            ASSERT_EQ(got.stack_index, ref.stack_index) << name << " stack mismatch";
        }
    };

    for (const auto& entry : load_perft_fixture("perft_standard.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        Position pos = std::move(parsed.value());
        check_position(pos);
        for (const Move move : legal_moves(pos)) {
            pos.make_move(move);
            check_position(pos);
            pos.unmake_move(move);
        }
    }
    for (const auto& entry : load_perft_fixture("perft_chess960.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        check_position(parsed.value());
    }
}

void walk_incremental_check(Position& pos, int depth, const nnue::Network& net,
                            const nnue::KernelSet& kernels, nnue::RefreshCache& cache,
                            const nnue::Accumulator& cur_acc) {
    nnue::Accumulator scratch;
    nnue::refresh_from_scratch(pos, net, kernels, scratch);
    ASSERT_EQ(cur_acc.values, scratch.values) << "Incremental FT mismatch on " << pos.fen(true);
    ASSERT_EQ(cur_acc.psqt, scratch.psqt) << "Incremental PSQT mismatch on " << pos.fen(true);

    if (depth == 0) return;

    for (const Move move : legal_moves(pos)) {
        const Piece moved = pos.piece_at(move.from());
        pos.make_move(move);
        // The search's path: the move's delta for each perspective, or a refresh through the
        // cache for a perspective whose king changed (bucket, mirror). The destination starts out
        // holding values unrelated to the position, so every slot the update writes is checked.
        const nnue::MoveDelta delta = nnue::make_move_delta(pos, move, moved, pos.last_captured());
        nnue::Accumulator next_acc;
        for (auto& half : next_acc.values) half.fill(static_cast<std::int16_t>(0x5A5A));
        for (auto& half : next_acc.psqt) half.fill(-12345);
        for (const Color perspective : {Color::White, Color::Black}) {
            const std::size_t p = index(perspective);
            if (delta.refresh[p]) {
                cache.refresh_perspective(perspective, pos, net, kernels, next_acc);
                continue;
            }
            nnue::apply_delta_to_perspective(delta, perspective, net, kernels, cur_acc, next_acc);
            if constexpr (nnue::kQuad4b) {
                // A delta writes the trunk spans only; the band slots keep the parent's, which
                // hold the band biases as in a scratch accumulator.
                std::copy_n(cur_acc.values[p].data() + nnue::kQ4BandLo, nnue::kQ4BandBlock,
                            next_acc.values[p].data() + nnue::kQ4BandLo);
                std::copy_n(cur_acc.values[p].data() + nnue::kQ4BandHi, nnue::kQ4BandBlock,
                            next_acc.values[p].data() + nnue::kQ4BandHi);
            }
        }
        walk_incremental_check(pos, depth - 1, net, kernels, cache, next_acc);
        pos.unmake_move(move);
    }
}

TEST(NnueTest, IncrementalAndRefreshCacheMatchScratch) {
    const auto net = nnue::Network::make_test_random(0xfeedfacedeadbeefULL);
    const auto& kernels = nnue::kernels_for_path(cpu::best_path(cpu::detect()));
    nnue::RefreshCache cache;
    cache.reset(*net);

    // Positions exercising king bucket transitions, horizontal mirror flips,
    // castling (standard and Chess960), promotions, and en passant.
    const std::vector<std::string> fens = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    };

    for (const auto& fen : fens) {
        auto parsed = Position::from_fen(fen);
        ASSERT_TRUE(parsed) << fen;
        Position pos = std::move(parsed.value());
        nnue::Accumulator root_acc;
        cache.refresh_perspective(Color::White, pos, *net, kernels, root_acc);
        cache.refresh_perspective(Color::Black, pos, *net, kernels, root_acc);
        walk_incremental_check(pos, 2, *net, kernels, cache, root_acc);
    }
}

TEST(NnueTest, CliEvalFailsWithoutNetAndPrintsWithNet) {
    {
        std::ostringstream out;
        cli::CommandLoop loop(out);
        EXPECT_EQ(loop.execute("eval"), cli::CommandLoop::Status::Failed);
        EXPECT_EQ(out.str().rfind("info string CRITICAL ERROR eval: no network loaded", 0), 0U);
    }
    {
        std::ostringstream out;
        cli::CommandLoop loop(out, cpu::best_path(cpu::detect()));
        loop.set_network(nnue::Network::make_test_random(42));
        EXPECT_EQ(loop.execute("eval"), cli::CommandLoop::Status::Continue);
        EXPECT_NE(out.str().find("eval: "), std::string::npos);
        // The start position has 32 pieces: piece-count stack 7. A router picks its own expert.
        if constexpr (nnue::kRouter) {
            EXPECT_NE(out.str().find("(expert "), std::string::npos);
        } else {
            // The text before the bracket depends on eval_scale (search/params.h).
            EXPECT_NE(out.str().find("(expert 7)\n"), std::string::npos);
        }
    }
}

}  // namespace
}  // namespace mm::test
