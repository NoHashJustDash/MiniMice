// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "board/position.h"
#include "data/packed_position.h"
#include "nnue/architecture.h"
#include "trainer/model_cpu.h"
#include "trainer/model_cuda.h"

namespace mm::test {
namespace {

data::PackedPosition pack_fen(std::string_view fen, std::uint8_t res, float w, float d, float l) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed);
    const Position& pos = parsed.value();
    std::array<std::array<Bitboard, 6>, 2> bbs{};
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t pt = 0; pt < 6; ++pt) {
            bbs[c][pt] = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt));
        }
    }
    return data::pack_bitboards(bbs, pos.side_to_move(), res, w, d, l);
}

TEST(TrainerGpuTest, GpuForwardBackwardAndStepMatchCpuReference) {
    auto cpu_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& cpu = *cpu_storage;
    cpu.initialize(0x9988776655443322ULL);

    trainer::CudaTrainer gpu;
    auto init_res = gpu.initialize(64);
    ASSERT_TRUE(init_res) << init_res.error();
    ASSERT_TRUE(gpu.upload_from_cpu(cpu));

    const std::vector<data::PackedPosition> positions = {
        pack_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, 0.55f, 0.35f,
                 0.10f),
        pack_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 0.40f,
                 0.40f, 0.20f),
        pack_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 0, 0.15f, 0.30f, 0.55f),
        pack_fen("4k3/8/8/3pP3/8/8/8/4K3 b - - 0 1", 2, 0.70f, 0.20f, 0.10f),
    };

    trainer::SparseBatch batch;
    for (const auto& p : positions) {
        batch.features.push_back(data::decode_features(p));
        batch.targets.push_back(p.blended_target(0.75f));
    }

    if constexpr (nnue::kPawnPairs) {
        // The test positions have pawn pairs (the start position alone has 7 side-by-side
        // pairs per side), so the extra-row path of the GPU kernels is really exercised.
        bool any_extra = false;
        for (const auto& f : batch.features) {
            any_extra = any_extra || f.stm_extra_count > 0;
        }
        EXPECT_TRUE(any_extra) << "pawn-pair build: no sample has an extra feature";
    }

    auto cpu_grads_storage =std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
    trainer::TrainerGrads& cpu_grads = *cpu_grads_storage;
    const float cpu_loss = cpu.forward_backward(batch, cpu_grads, true);

    auto gpu_loss_res = gpu.forward_backward(batch, true);
    ASSERT_TRUE(gpu_loss_res) << gpu_loss_res.error();
    EXPECT_NEAR(gpu_loss_res.value(), cpu_loss, 1e-4f);

    auto gpu_grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
    trainer::TrainerGrads& gpu_grads = *gpu_grads_storage;
    ASSERT_TRUE(gpu.download_grads(gpu_grads));

    EXPECT_EQ(gpu_grads.touched_shared, cpu_grads.touched_shared);
    EXPECT_EQ(gpu_grads.touched_bucket, cpu_grads.touched_bucket);
    if constexpr (nnue::kExtraInputs) {
        EXPECT_EQ(gpu_grads.touched_extra, cpu_grads.touched_extra);
    }

    for (std::size_t i = 0; i < cpu_grads.grad.ft_bias.size(); ++i) {
        EXPECT_NEAR(gpu_grads.grad.ft_bias[i], cpu_grads.grad.ft_bias[i], 1e-4f);
    }
    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        EXPECT_NEAR(gpu_grads.grad.stacks[s].b3, cpu_grads.grad.stacks[s].b3, 1e-4f);
        for (std::size_t i = 0; i < cpu_grads.grad.stacks[s].w3.size(); ++i) {
            EXPECT_NEAR(gpu_grads.grad.stacks[s].w3[i], cpu_grads.grad.stacks[s].w3[i], 1e-4f);
        }
    }

    trainer::TrainerConfig cfg;
    cpu.adamw_step(cpu_grads, 1e-3f, cfg);
    ASSERT_TRUE(gpu.adamw_step(1e-3f, cfg));

    auto gpu_after_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& gpu_after = *gpu_after_storage;
    ASSERT_TRUE(gpu.download_to_cpu(gpu_after));
    EXPECT_EQ(gpu_after.step(), cpu.step());
    for (std::size_t i = 0; i < cpu.params().ft_bias.size(); ++i) {
        EXPECT_NEAR(gpu_after.params().ft_bias[i], cpu.params().ft_bias[i], 1e-4f);
    }

    if constexpr (nnue::kExtraInputs) {
        // Extra rows (threat and pawn-pair inputs): after one step the whole table agrees
        // between the GPU and the CPU trainer. The rows start at zero and the first AdamW step
        // moves a weight by about the learning rate in the direction of its gradient, so a
        // weight that only one of the two trainers updates (a different pawn band, a missed
        // row) differs by about 1e-3 here.
        const auto& g = gpu_after.params().ft_extra_w;
        const auto& c = cpu.params().ft_extra_w;
        ASSERT_EQ(g.size(), c.size());
        std::size_t mismatches = 0;
        std::size_t updated = 0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (c[i] != 0.0f) ++updated;
            if (std::fabs(g[i] - c[i]) > 1e-4f) ++mismatches;
        }
        EXPECT_EQ(mismatches, 0U) << "extra-row weights differ between GPU and CPU";
        EXPECT_GT(updated, 0U) << "the batch did not update any extra row";
    }

    if constexpr (nnue::kPawnPairs) {
        // Pawn band: after the step every pawn-pair row is exactly zero outside the band (the
        // kernels neither read nor update those values), and the band itself did train.
        const auto& w = gpu_after.params().ft_extra_w;
        ASSERT_EQ(w.size(), nnue::kNumExtraFeatures * nnue::kFtDim);
        bool band_nonzero = false;
        std::size_t outside_nonzero = 0;
        for (std::size_t x = nnue::kPawnPairExtraBase; x < nnue::kNumExtraFeatures; ++x) {
            for (std::size_t i = 0; i < nnue::kFtDim; ++i) {
                const float v = w[x * nnue::kFtDim + i];
                if (i < nnue::kPawnBandDim) {
                    band_nonzero = band_nonzero || v != 0.0f;
                } else if (v != 0.0f) {
                    ++outside_nonzero;
                }
            }
        }
        EXPECT_EQ(outside_nonzero, 0U) << "pawn-pair weights outside the band must stay zero";
        EXPECT_TRUE(band_nonzero) << "no pawn-pair weight inside the band was updated";
    }
}

}  // namespace
}  // namespace mm::test
