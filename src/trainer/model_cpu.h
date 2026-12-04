// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "data/packed_position.h"
#include "nnue/architecture.h"
#include "nnue/network.h"
#include "util/result.h"

namespace mm::trainer {

struct TrainerConfig {
    float lr = 1e-3f;
    float lr_min = 1e-5f;
    std::uint64_t warmup_steps = 500;
    std::uint64_t total_steps = 50000;
    float weight_decay = 1e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float bt4_weight = 0.75f;
    std::size_t batch_size = 16384;
    std::uint64_t seed = 0x4d696e694d696365ULL;
    // Learned router (only used when nnue::kRouter): auxiliary load-balance weight and the
    // softmax temperature, annealed linearly from start to end over total_steps.
    float router_aux_weight = 0.01f;
    float router_temp_start = 1.0f;
    float router_temp_end = 0.1f;
};

// Per-call router training options for CpuTrainer::forward_backward (ignored unless
// nnue::kRouter). Build one per step with CpuTrainer::router_opts(step, cfg).
struct RouterTrainOpts {
    float temp = 1.0f;
    float aux_weight = 0.01f;
    float* aux_loss_out = nullptr;  // optional: receives the (weighted) auxiliary loss value
};

struct SparseBatch {
    std::vector<data::DecodedFeatures> features;
    std::vector<float> targets;

    void clear() {
        features.clear();
        targets.clear();
    }
    [[nodiscard]] std::size_t size() const noexcept { return features.size(); }
};

struct StackParams {
    std::array<float, nnue::kL1Dim * nnue::kActDim> w1{};
    std::array<float, nnue::kL1Dim> b1{};
    std::array<float, nnue::kL2Dim * nnue::kL1Dim> w2{};
    std::array<float, nnue::kL2Dim> b2{};
    std::array<float, nnue::kL2Dim> w3{};
    float b3 = 0.0f;
};

struct TrainerParams {
    // Shared across king buckets during training and folded into 7680 features at export.
    std::vector<float> ft_shared_w;   // [kFeaturesPerBucket * kFtDim]
    std::vector<float> ft_bucket_w;   // [kNumFeatures * kFtDim]
    std::array<float, nnue::kFtDim> ft_bias{};
    std::vector<float> psqt_shared_w;  // [kFeaturesPerBucket * kNumStacks]
    std::vector<float> psqt_bucket_w;  // [kNumFeatures * kNumStacks]
    // Extra inputs (empty unless nnue::kExtraInputs): the threat rows, then the pawn-pair rows.
    // Not factorised. Extra feature x is row kNumFeatures + x of the network's FT / PSQT tables.
    std::vector<float> ft_extra_w;    // [kNumExtraFeatures * kFtDim]
    std::vector<float> psqt_extra_w;  // [kNumExtraFeatures * kNumStacks]
    std::array<StackParams, nnue::kNumStacks> stacks{};
    // Learned router (empty / unused unless nnue::kRouter).
    std::vector<float> router_w;  // [kNumStacks * kActDim]
    std::array<float, nnue::kNumStacks> router_b{};

    TrainerParams();
};

struct TrainerGrads {
    TrainerParams grad;
    std::array<std::uint8_t, nnue::kFeaturesPerBucket> touched_shared{};
    std::array<std::uint8_t, nnue::kNumFeatures> touched_bucket{};
    // [kNumExtraFeatures] when nnue::kExtraInputs, else empty.
    std::vector<std::uint8_t> touched_extra = std::vector<std::uint8_t>(nnue::kNumExtraFeatures, 0);

    void clear_zero();
};

struct ExportStats {
    float max_abs_err_cp = 0.0f;
    float mean_abs_err_cp = 0.0f;
    std::size_t checked_positions = 0;
    // Router builds: positions where the integer router picked another expert than the float
    // router (the error above is measured with the integer router's expert on both sides).
    std::size_t router_flips = 0;
};

// Router builds: an export fails when more than this share of the checked positions route to a
// different expert in the integer engine than in the float trainer.
inline constexpr double kMaxRouterFlipRate = 0.05;

// Plain C++ CPU reference trainer for MiniMice baseline NNUE (8 piece-count stacks).
// Used by unit tests, CI, and GPU-vs-CPU agreement verification.
class CpuTrainer {
   public:
    CpuTrainer();

    void initialize(std::uint64_t seed);

    [[nodiscard]] float forward_eval(const data::DecodedFeatures& feats,
                                     bool use_qat = true) const noexcept;

    // router: temperature / aux weight for the learned router (nnue::kRouter only); the
    // defaults (temp 1, aux 0.01) are ignored when kRouter is off.
    [[nodiscard]] float forward_backward(const SparseBatch& batch, TrainerGrads& grads,
                                         bool use_qat = true,
                                         const RouterTrainOpts& router = RouterTrainOpts{}) const;

    // Router temperature at a step: linear router_temp_start -> router_temp_end over
    // total_steps (clamped).
    [[nodiscard]] static float router_temperature(std::uint64_t step,
                                                  const TrainerConfig& cfg) noexcept;
    [[nodiscard]] static RouterTrainOpts router_opts(std::uint64_t step,
                                                     const TrainerConfig& cfg) noexcept;

    void adamw_step(const TrainerGrads& grads, float lr, const TrainerConfig& cfg);

    [[nodiscard]] static float schedule_lr(std::uint64_t step, const TrainerConfig& cfg) noexcept;

    [[nodiscard]] Result<void> save_checkpoint(const std::string& path) const;
    [[nodiscard]] Result<void> load_checkpoint(const std::string& path);

    [[nodiscard]] std::shared_ptr<const nnue::Network> build_quantized_network() const;

    // Exports quantized .mmnnue and verifies integer engine output matches trainer float eval
    // on held_out positions within bounds; deletes output file and fails loudly on mismatch.
    [[nodiscard]] Result<ExportStats> export_and_verify(
        const std::string& output_path, const std::vector<data::PackedPosition>& held_out,
        float max_abs_err_cp, float mean_abs_err_cp) const;

    [[nodiscard]] TrainerParams& params() noexcept { return params_; }
    [[nodiscard]] const TrainerParams& params() const noexcept { return params_; }
    [[nodiscard]] TrainerParams& adam_m() noexcept { return m_; }
    [[nodiscard]] const TrainerParams& adam_m() const noexcept { return m_; }
    [[nodiscard]] TrainerParams& adam_v() noexcept { return v_; }
    [[nodiscard]] const TrainerParams& adam_v() const noexcept { return v_; }
    [[nodiscard]] std::uint64_t step() const noexcept { return step_; }
    void set_step(std::uint64_t s) noexcept { step_ = s; }

   private:
    TrainerParams params_;
    TrainerParams m_;
    TrainerParams v_;
    std::uint64_t step_ = 0;
    std::uint64_t rng_state_ = 0;
};

}  // namespace mm::trainer
