// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "board/position.h"
#include "data/packed_position.h"
#include "trainer/data_loader.h"
#include "trainer/model_cpu.h"

namespace mm::test {
namespace {

data::PackedPosition pack_from_fen(std::string_view fen, std::uint8_t res, float w, float d,
                                   float l) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    const Position& pos = parsed.value();
    std::array<std::array<Bitboard, 6>, 2> bbs{};
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t pt = 0; pt < 6; ++pt) {
            bbs[c][pt] = pos.pieces(static_cast<Color>(c), static_cast<PieceType>(pt));
        }
    }
    return data::pack_bitboards(bbs, pos.side_to_move(), res, w, d, l);
}

std::vector<data::PackedPosition> sample_positions() {
    return {
        pack_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, 0.55f, 0.35f,
                      0.10f),
        pack_from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1,
                      0.40f, 0.40f, 0.20f),
        pack_from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 0, 0.15f, 0.30f, 0.55f),
        pack_from_fen("4k3/8/8/3pP3/8/8/8/4K3 b - - 0 1", 2, 0.70f, 0.20f, 0.10f),
    };
}

// True when any of the first n entries is at or above base. The base is a parameter, not a
// constant, so a build whose base is 0 raises no always-true comparison warning.
[[maybe_unused]] bool any_at_or_above(const std::uint16_t* v, std::size_t n,
                                      std::size_t base) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (v[i] >= base) return true;
    }
    return false;
}

// Last of the first n entries, or the largest size_t value when n is 0.
[[maybe_unused]] std::size_t last_entry(const std::uint16_t* v, std::size_t n) noexcept {
    return n == 0 ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(v[n - 1]);
}

trainer::SparseBatch make_batch(const std::vector<data::PackedPosition>& positions) {
    trainer::SparseBatch batch;
    for (const auto& p : positions) {
        batch.features.push_back(data::decode_features(p));
        batch.targets.push_back(p.blended_target(0.75f));
    }
    return batch;
}

TEST(TrainerCpuTest, AnalyticalGradientsMatchFiniteDifferences) {
    // With the router, training uses soft routing and forward_eval hard routing, so this
    // check (numerical loss from forward_eval) does not apply; RouterGradients... covers it.
    if constexpr (nnue::kRouter) GTEST_SKIP() << "router build: see RouterGradientsMatchFiniteDifferences";
    auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& trainer = *trainer_storage;
    trainer.initialize(0x1122334455667788ULL);

    const auto positions = sample_positions();
    const trainer::SparseBatch batch = make_batch(positions);

    auto grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
    trainer::TrainerGrads& grads = *grads_storage;
    (void)trainer.forward_backward(batch, grads, /*use_qat=*/false);

    const auto eval_loss = [&]() -> double {
        double sum = 0.0;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const float score = trainer.forward_eval(batch.features[i], /*use_qat=*/false);
            const float max_z = score > 0.0f ? score : 0.0f;
            sum += static_cast<double>(max_z - score * batch.targets[i] +
                                       std::log1p(std::exp(-std::abs(score))));
        }
        return sum / static_cast<double>(batch.size());
    };

    const auto check_param = [&](float& param, float analytic, const char* name) {
        constexpr float kEps = 1e-3f;
        const float orig = param;
        param = orig + kEps;
        const double l_plus = eval_loss();
        param = orig - kEps;
        const double l_minus = eval_loss();
        param = orig;
        const double numerical = (l_plus - l_minus) / (2.0 * static_cast<double>(kEps));
        EXPECT_NEAR(static_cast<double>(analytic), numerical, 5e-3) << name;
    };

    const auto& f0 = batch.features[0];
    const std::size_t s0 = f0.stack;
    const std::size_t sb = f0.stm_bucket[0];
    const std::size_t ss = f0.stm_shared[0];

    check_param(trainer.params().ft_shared_w[ss * nnue::kFtDim + 7],
                grads.grad.ft_shared_w[ss * nnue::kFtDim + 7], "ft_shared_w");
    check_param(trainer.params().ft_bucket_w[sb * nnue::kFtDim + 7],
                grads.grad.ft_bucket_w[sb * nnue::kFtDim + 7], "ft_bucket_w");
    check_param(trainer.params().ft_bias[7], grads.grad.ft_bias[7], "ft_bias");
    check_param(trainer.params().psqt_shared_w[ss * nnue::kNumStacks + s0],
                grads.grad.psqt_shared_w[ss * nnue::kNumStacks + s0], "psqt_shared_w");
    check_param(trainer.params().psqt_bucket_w[sb * nnue::kNumStacks + s0],
                grads.grad.psqt_bucket_w[sb * nnue::kNumStacks + s0], "psqt_bucket_w");
    check_param(trainer.params().stacks[s0].w1[3 * nnue::kActDim + 11],
                grads.grad.stacks[s0].w1[3 * nnue::kActDim + 11], "w1");
    check_param(trainer.params().stacks[s0].b1[3], grads.grad.stacks[s0].b1[3], "b1");
    check_param(trainer.params().stacks[s0].w2[5 * nnue::kL1Dim + 3],
                grads.grad.stacks[s0].w2[5 * nnue::kL1Dim + 3], "w2");
    check_param(trainer.params().stacks[s0].b2[5], grads.grad.stacks[s0].b2[5], "b2");
    check_param(trainer.params().stacks[s0].w3[5], grads.grad.stacks[s0].w3[5], "w3");
    check_param(trainer.params().stacks[s0].b3, grads.grad.stacks[s0].b3, "b3");
}

// Router builds: the soft-routed training loss (main loss + load-balancing auxiliary loss) has
// the gradients forward_backward reports. The numerical loss comes from forward_backward itself.
TEST(TrainerCpuTest, RouterGradientsMatchFiniteDifferences) {
    if constexpr (!nnue::kRouter) {
        GTEST_SKIP() << "router builds only";
    } else {
        auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        trainer::CpuTrainer& trainer = *trainer_storage;
        trainer.initialize(0x5566778899aabbccULL);
        // Spread the router logits so that a 1e-3 step never changes an argmax (the auxiliary
        // loss counts argmaxes as constants).
        for (float& w : trainer.params().router_w) w *= 30.0f;

        const auto positions = sample_positions();
        const trainer::SparseBatch batch = make_batch(positions);

        const auto loss_of = [&](trainer::TrainerGrads& g) -> double {
            float aux = 0.0f;
            trainer::RouterTrainOpts opts;
            opts.temp = 0.7f;
            opts.aux_weight = 0.05f;
            opts.aux_loss_out = &aux;
            const float main_loss = trainer.forward_backward(batch, g, /*use_qat=*/false, opts);
            return static_cast<double>(main_loss) + static_cast<double>(aux);
        };

        auto grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
        trainer::TrainerGrads& grads = *grads_storage;
        grads.clear_zero();
        (void)loss_of(grads);

        const auto check_param = [&](float& param, float analytic, const char* name) {
            constexpr float kEps = 1e-3f;
            const float orig = param;
            auto scratch_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
            trainer::TrainerGrads& scratch = *scratch_storage;
            param = orig + kEps;
            scratch.clear_zero();
            const double l_plus = loss_of(scratch);
            param = orig - kEps;
            scratch.clear_zero();
            const double l_minus = loss_of(scratch);
            param = orig;
            const double numerical = (l_plus - l_minus) / (2.0 * static_cast<double>(kEps));
            EXPECT_NEAR(static_cast<double>(analytic), numerical, 5e-3) << name;
        };

        auto& p = trainer.params();
        const auto& g = grads.grad;
        for (std::size_t e : {std::size_t{0}, std::size_t{3}, std::size_t{7}}) {
            check_param(p.router_w[e * nnue::kActDim + 11], g.router_w[e * nnue::kActDim + 11],
                        "router_w");
            check_param(p.router_b[e], g.router_b[e], "router_b");
            check_param(p.stacks[e].b3, g.stacks[e].b3, "b3");
            check_param(p.stacks[e].w1[2 * nnue::kActDim + 5], g.stacks[e].w1[2 * nnue::kActDim + 5],
                        "w1");
        }
        const std::size_t ss = batch.features[0].stm_shared[0];
        check_param(p.ft_bias[7], g.ft_bias[7], "ft_bias");
        check_param(p.ft_shared_w[ss * nnue::kFtDim + 7], g.ft_shared_w[ss * nnue::kFtDim + 7],
                    "ft_shared_w");
        check_param(p.psqt_shared_w[ss * nnue::kNumStacks + 2],
                    g.psqt_shared_w[ss * nnue::kNumStacks + 2], "psqt_shared_w");
    }
}

TEST(TrainerCpuTest, CheckpointResumeIsExact) {
    const auto positions = sample_positions();
    const trainer::SparseBatch batch = make_batch(positions);
    trainer::TrainerConfig cfg;
    cfg.lr = 1e-3f;
    cfg.warmup_steps = 2;
    cfg.total_steps = 10;

    auto unbroken_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& unbroken = *unbroken_storage;
    unbroken.initialize(0xabcdef123456ULL);
    auto grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
    trainer::TrainerGrads& grads = *grads_storage;

    const std::filesystem::path ckpt_path =
        std::filesystem::temp_directory_path() / "minimice_test_resume.mmckpt";

    float unbroken_final_loss = 0.0f;
    for (int step = 0; step < 5; ++step) {
        const float lr = trainer::CpuTrainer::schedule_lr(unbroken.step(), cfg);
        unbroken_final_loss = unbroken.forward_backward(batch, grads, true);
        unbroken.adamw_step(grads, lr, cfg);
        if (step == 1) {
            auto saved = unbroken.save_checkpoint(ckpt_path.string());
            ASSERT_TRUE(saved) << saved.error();
        }
    }

    auto resumed_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& resumed = *resumed_storage;
    auto loaded = resumed.load_checkpoint(ckpt_path.string());
    ASSERT_TRUE(loaded) << loaded.error();
    EXPECT_EQ(resumed.step(), 2U);

    float resumed_final_loss = 0.0f;
    for (int step = 2; step < 5; ++step) {
        const float lr = trainer::CpuTrainer::schedule_lr(resumed.step(), cfg);
        resumed_final_loss = resumed.forward_backward(batch, grads, true);
        resumed.adamw_step(grads, lr, cfg);
    }

    EXPECT_EQ(resumed.step(), unbroken.step());
    EXPECT_EQ(resumed_final_loss, unbroken_final_loss);
    EXPECT_EQ(resumed.params().ft_shared_w, unbroken.params().ft_shared_w);
    EXPECT_EQ(resumed.params().ft_bucket_w, unbroken.params().ft_bucket_w);
    EXPECT_EQ(resumed.params().ft_bias, unbroken.params().ft_bias);
    EXPECT_EQ(resumed.params().stacks[0].w1, unbroken.params().stacks[0].w1);
    EXPECT_EQ(resumed.adam_m().ft_shared_w, unbroken.adam_m().ft_shared_w);
    EXPECT_EQ(resumed.adam_v().ft_shared_w, unbroken.adam_v().ft_shared_w);

    std::error_code ec;
    std::filesystem::remove(ckpt_path, ec);
}

TEST(TrainerCpuTest, ExportVerificationPassesAndDeletesOnFailure) {
    // The C++ trainer writes piece rows of the original layout, which a Quad-4 build refuses
    // and which do not fit a Quad-4b build's 768-value piece rows (and it has no band rows).
    if constexpr (nnue::kQuad4) GTEST_SKIP() << "the C++ trainer does not train Quad-4 nets";
    if constexpr (nnue::kQuad4b) GTEST_SKIP() << "the C++ trainer does not train Quad-4b nets";
    auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
    trainer::CpuTrainer& trainer = *trainer_storage;
    trainer.initialize(0x55aa55aaULL);
    const auto positions = sample_positions();

    const std::filesystem::path ok_path =
        std::filesystem::temp_directory_path() / "minimice_test_export_ok.mmnnue";
    const std::filesystem::path fail_path =
        std::filesystem::temp_directory_path() / "minimice_test_export_fail.mmnnue";

    // A pawn-pair build must exercise pawn-pair rows here: at least one held-out position has a
    // pawn-pair feature (the extra entries at or above kPawnPairExtraBase).
    if constexpr (nnue::kPawnPairs) {
        bool any_pair = false;
        for (const auto& p : positions) {
            const data::DecodedFeatures f = data::decode_features(p);
            any_pair = any_pair ||
                       any_at_or_above(f.stm_extra.data(), f.stm_extra_count,
                                       nnue::kPawnPairExtraBase) ||
                       any_at_or_above(f.nstm_extra.data(), f.nstm_extra_count,
                                       nnue::kPawnPairExtraBase);
        }
        EXPECT_TRUE(any_pair);
    }

    auto ok_res = trainer.export_and_verify(ok_path.string(), positions, 10.0f, 5.0f);
    ASSERT_TRUE(ok_res) << ok_res.error();
    EXPECT_TRUE(std::filesystem::exists(ok_path));
    EXPECT_LE(ok_res.value().max_abs_err_cp, 10.0f);

    // Impossible tolerance must fail loudly AND delete the output file.
    auto fail_res = trainer.export_and_verify(fail_path.string(), positions, 0.0f, 0.0f);
    EXPECT_FALSE(fail_res);
    EXPECT_FALSE(std::filesystem::exists(fail_path));

    std::error_code ec;
    std::filesystem::remove(ok_path, ec);
}

TEST(TrainerCpuTest, DecodeProducesPawnPairFeatures) {
    if constexpr (!nnue::kPawnPairs) {
        GTEST_SKIP() << "pawn-pair build only";
    } else {
        // White pawns d4 and e4, kings c1 and c8 (no mirror), White to move: one side-by-side pair
        // in each perspective. The pawn-pair entries come last in the extra list.
        const data::PackedPosition packed =
            pack_from_fen("2k5/8/8/8/3PP3/8/8/2K5 w - - 0 1", 1, 0.3f, 0.4f, 0.3f);
        const data::DecodedFeatures f = data::decode_features(packed);
        ASSERT_GT(f.stm_extra_count, 0U);
        ASSERT_GT(f.nstm_extra_count, 0U);
        EXPECT_EQ(last_entry(f.stm_extra.data(), f.stm_extra_count),
                  nnue::kPawnPairExtraBase + 19U);
        EXPECT_EQ(last_entry(f.nstm_extra.data(), f.nstm_extra_count),
                  nnue::kPawnPairExtraBase + 411U);
        if constexpr (!nnue::kThreatInputs) {
            EXPECT_EQ(f.stm_extra_count, 1U);
            EXPECT_EQ(f.nstm_extra_count, 1U);
        }
    }
}

// Pawn-pair rows are extra rows: their analytic gradients (feature rows and PSQT rows) match
// central finite differences of the loss.
TEST(TrainerCpuTest, PawnPairGradientsMatchFiniteDifferences) {
    if constexpr (!nnue::kPawnPairs) {
        GTEST_SKIP() << "pawn-pair build only";
    } else if constexpr (nnue::kRouter) {
        GTEST_SKIP() << "router build: soft routing in training, hard routing in forward_eval";
    } else {
        auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        trainer::CpuTrainer& trainer = *trainer_storage;
        trainer.initialize(0x2468ace013579bdfULL);

        const auto positions = sample_positions();
        const trainer::SparseBatch batch = make_batch(positions);

        auto grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
        trainer::TrainerGrads& grads = *grads_storage;
        (void)trainer.forward_backward(batch, grads, /*use_qat=*/false);

        const auto eval_loss = [&]() -> double {
            double sum = 0.0;
            for (std::size_t i = 0; i < batch.size(); ++i) {
                const float score = trainer.forward_eval(batch.features[i], /*use_qat=*/false);
                const float max_z = score > 0.0f ? score : 0.0f;
                sum += static_cast<double>(max_z - score * batch.targets[i] +
                                           std::log1p(std::exp(-std::abs(score))));
            }
            return sum / static_cast<double>(batch.size());
        };

        const auto check_param = [&](float& param, float analytic, const char* name) {
            constexpr float kEps = 1e-3f;
            const float orig = param;
            param = orig + kEps;
            const double l_plus = eval_loss();
            param = orig - kEps;
            const double l_minus = eval_loss();
            param = orig;
            const double numerical = (l_plus - l_minus) / (2.0 * static_cast<double>(kEps));
            EXPECT_NEAR(static_cast<double>(analytic), numerical, 5e-3) << name;
        };

        std::set<std::pair<std::size_t, std::size_t>> ft_done;
        std::set<std::pair<std::size_t, std::size_t>> psqt_done;
        std::size_t ft_checked = 0;
        std::size_t psqt_checked = 0;
        constexpr std::size_t kWantFt = 24;
        constexpr std::size_t kWantPsqt = 8;

        for (const auto& f : batch.features) {
            for (int side = 0; side < 2; ++side) {
                const std::uint16_t* list = side == 0 ? f.stm_extra.data() : f.nstm_extra.data();
                const std::size_t count = side == 0 ? f.stm_extra_count : f.nstm_extra_count;
                for (std::size_t i = 0; i < count; ++i) {
                    const std::size_t x = list[i];
                    // Pawn-pair rows only (the extra rows from kPawnPairExtraBase on).
                    if (!any_at_or_above(list + i, 1, nnue::kPawnPairExtraBase)) continue;

                    // Up to two feature entries per row, spread over the width, with a gradient
                    // that is not zero (a zero gradient from a clamped neuron proves little).
                    // Only indices inside the pawn band: the row has no weight outside it.
                    std::size_t taken = 0;
                    std::size_t h = (x * 131U) % nnue::kPawnBandDim;
                    for (std::size_t tries = 0;
                         tries < nnue::kPawnBandDim && taken < 2 && ft_checked < kWantFt;
                         ++tries) {
                        const std::size_t at = x * nnue::kFtDim + h;
                        if (std::abs(grads.grad.ft_extra_w[at]) > 1e-5f &&
                            ft_done.insert({x, h}).second) {
                            check_param(trainer.params().ft_extra_w[at], grads.grad.ft_extra_w[at],
                                        "ft_extra_w");
                            ++taken;
                            ++ft_checked;
                        }
                        h = (h + 61U) % nnue::kPawnBandDim;
                    }

                    const std::size_t s = f.stack;
                    const std::size_t pat = x * nnue::kNumStacks + s;
                    if (psqt_checked < kWantPsqt && psqt_done.insert({x, s}).second) {
                        check_param(trainer.params().psqt_extra_w[pat], grads.grad.psqt_extra_w[pat],
                                    "psqt_extra_w");
                        ++psqt_checked;
                    }
                }
            }
        }
        EXPECT_GE(ft_checked, 20U);
        EXPECT_EQ(psqt_checked, kWantPsqt);
    }
}

// Pawn-pair rows train only the first kPawnBandDim values: after optimiser steps every weight of
// a pawn-pair row at an index of kPawnBandDim or more is exactly 0.0f, while the band moves.
TEST(TrainerCpuTest, PawnPairWeightsOutsideBandStayZero) {
    if constexpr (!nnue::kPawnPairs) {
        GTEST_SKIP() << "pawn-pair build only";
    } else {
        auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        trainer::CpuTrainer& trainer = *trainer_storage;
        trainer.initialize(0x0f1e2d3c4b5a6978ULL);

        const auto positions = sample_positions();
        const trainer::SparseBatch batch = make_batch(positions);
        trainer::TrainerConfig cfg;
        cfg.lr = 1e-2f;

        auto grads_storage = std::make_unique<trainer::TrainerGrads>();  // large: heap, not stack
        trainer::TrainerGrads& grads = *grads_storage;
        for (int step = 0; step < 20; ++step) {
            (void)trainer.forward_backward(batch, grads, /*use_qat=*/false);
            trainer.adamw_step(grads, cfg.lr, cfg);
        }

        const auto& w = trainer.params().ft_extra_w;
        std::size_t nonzero_outside = 0;
        std::size_t nonzero_inside = 0;
        for (std::size_t r = nnue::kPawnPairExtraBase; r < nnue::kNumExtraFeatures; ++r) {
            for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
                const bool nonzero = w[r * nnue::kFtDim + h] != 0.0f;
                if (h < nnue::kPawnBandDim) {
                    if (nonzero) ++nonzero_inside;
                } else if (nonzero) {
                    ++nonzero_outside;
                }
            }
        }
        EXPECT_EQ(nonzero_outside, 0U);
        EXPECT_GT(nonzero_inside, 0U);
    }
}

TEST(TrainerCpuTest, CheckpointOfOtherArchitectureIsRefused) {
    if constexpr (!nnue::kPawnPairs) {
        GTEST_SKIP() << "pawn-pair build only";
    } else {
        auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        trainer::CpuTrainer& trainer = *trainer_storage;
        trainer.initialize(0x13572468ULL);

        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / "minimice_test_other_arch.mmckpt";
        auto saved = trainer.save_checkpoint(path.string());
        ASSERT_TRUE(saved) << saved.error();

        // The file is: 8 bytes of magic, the version, then the architecture fields ft_dim,
        // threat_inputs, router, num_threat_features and pawn_pairs (4 bytes each). Set the last
        // one to 0, as if another build had written the file.
        constexpr std::streamoff kPawnPairsOffset = 8 + 4 + 4 * 4;
        {
            std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(file.is_open());
            file.seekp(kPawnPairsOffset);
            const std::uint32_t zero = 0;
            file.write(reinterpret_cast<const char*>(&zero), sizeof(zero));
            file.flush();
            ASSERT_TRUE(static_cast<bool>(file));
        }

        auto other_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        auto loaded = other_storage->load_checkpoint(path.string());
        ASSERT_FALSE(loaded);
        EXPECT_NE(loaded.error().find("pawn_pairs"), std::string::npos) << loaded.error();

        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

// A build without pawn pairs refuses a version 3 checkpoint by field name.
TEST(TrainerCpuTest, PawnPairCheckpointIsRefusedByOtherBuilds) {
    if constexpr (nnue::kPawnPairs) {
        GTEST_SKIP() << "builds without pawn pairs only";
    } else {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / "minimice_test_v3_header.mmckpt";
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(out.is_open());
            const std::array<char, 8> magic = {'M', 'M', 'C', 'K', 'P', 'T', '\0', '\0'};
            const std::uint32_t version = 3;
            const std::array<std::uint32_t, 5> arch = {
                static_cast<std::uint32_t>(nnue::kFtDim),
                nnue::kThreatInputs ? 1U : 0U,
                nnue::kRouter ? 1U : 0U,
                static_cast<std::uint32_t>(nnue::kThreatInputs ? nnue::kNumThreatFeatures : 0U),
                1U};
            out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));
            out.write(reinterpret_cast<const char*>(arch.data()),
                      static_cast<std::streamsize>(arch.size() * sizeof(std::uint32_t)));
        }

        auto trainer_storage = std::make_unique<trainer::CpuTrainer>();  // large: heap, not stack
        auto loaded = trainer_storage->load_checkpoint(path.string());
        ASSERT_FALSE(loaded);
        EXPECT_NE(loaded.error().find("pawn_pairs"), std::string::npos) << loaded.error();

        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

TEST(TrainerCpuTest, DatasetLoaderRoundTrip) {
    const auto positions = sample_positions();
    const std::filesystem::path data_path =
        std::filesystem::temp_directory_path() / "minimice_test_dataset.mmdata";

    {
        std::ofstream out(data_path, std::ios::binary | std::ios::trunc);
        data::DatasetHeader hdr{};
        hdr.count = positions.size() * 4U;
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        for (int rep = 0; rep < 4; ++rep) {
            out.write(reinterpret_cast<const char*>(positions.data()),
                      static_cast<std::streamsize>(positions.size() * sizeof(data::PackedPosition)));
        }
    }

    trainer::DatasetLoader loader;
    trainer::DatasetLoader::Options opts;
    opts.path = data_path.string();
    opts.batch_size = 4;
    opts.shuffle_capacity = 8;
    opts.prefetch_batches = 2;
    opts.cycle = false;
    auto started = loader.start(opts);
    ASSERT_TRUE(started) << started.error();

    trainer::SparseBatch batch;
    std::size_t batches = 0;
    while (loader.next_batch(batch)) {
        EXPECT_EQ(batch.size(), 4U);
        ++batches;
    }
    EXPECT_EQ(batches, 4U);
    EXPECT_TRUE(loader.error().empty());

    std::error_code ec;
    std::filesystem::remove(data_path, ec);
}

}  // namespace
}  // namespace mm::test
