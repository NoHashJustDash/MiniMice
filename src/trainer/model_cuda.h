// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "trainer/model_cpu.h"
#include "util/result.h"

namespace mm::trainer {

// CUDA GPU trainer matching CpuTrainer forward/backward/AdamW semantics.
// Compiled only when the CUDA toolkit is available (MINIMICE_ENABLE_CUDA=ON).
class CudaTrainer {
   public:
    CudaTrainer();
    ~CudaTrainer();

    CudaTrainer(const CudaTrainer&) = delete;
    CudaTrainer& operator=(const CudaTrainer&) = delete;

    // cfg (optional) supplies the router settings (aux weight, temperature schedule,
    // total_steps); they are also refreshed by forward_backward(cfg) and adamw_step(cfg).
    [[nodiscard]] Result<void> initialize(std::size_t max_batch_size,
                                          const TrainerConfig* cfg = nullptr);
    [[nodiscard]] Result<void> upload_from_cpu(const CpuTrainer& cpu);
    [[nodiscard]] Result<void> download_to_cpu(CpuTrainer& cpu) const;

    // Runs forward + backward (filling GPU gradients) and returns mean batch loss.
    // step drives the router temperature schedule (0 = use the GPU optimizer step count);
    // cfg (optional) overrides the stored router settings. Both are ignored without the router.
    [[nodiscard]] Result<float> forward_backward(const SparseBatch& batch, bool use_qat = true,
                                                 std::uint64_t step = 0,
                                                 const TrainerConfig* cfg = nullptr);

    // Copies GPU gradients to host TrainerGrads (used by GPU-vs-CPU agreement tests).
    [[nodiscard]] Result<void> download_grads(TrainerGrads& grads) const;

    // Runs sparse touched-row FT/PSQT + dense stack AdamW update and clears gradients.
    [[nodiscard]] Result<void> adamw_step(float lr, const TrainerConfig& cfg);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mm::trainer
