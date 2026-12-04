// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <memory>

#include "board/position.h"
#include "nnue/accumulator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "nnue/pawn_cache.h"
#include "nnue/quad4_part.h"
#include "platform/cpu_features.h"

namespace mm::nnue {

struct EvalResult {
    int score_cp = 0;
    int stack_index = 0;
};

// Without a threat accumulator argument, a kThreatInputs build computes the threat part from
// `position` from scratch (default builds have no threat part at all).
[[nodiscard]] EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                              const Network& net,
                                              const KernelSet& kernels) noexcept;

// `threat` is the threat accumulator of `position` (computed), or nullptr to build it from
// scratch. Ignored when !kThreatInputs.
[[nodiscard]] EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                              const ThreatAccumulator* threat, const Network& net,
                                              const KernelSet& kernels) noexcept;

// As above, plus the pawn-pair parts of `position`, indexed by index(Color). Only read when
// kPawnPairs. Both entries null or both non-null.
//  - Non-null: the caller has ALREADY added each part's band values (the first kPawnBandDim
//    values) into the band of `acc.values[c]`; the evaluator adds only the parts' PSQT sums.
//  - Null: `acc` holds piece inputs only; the evaluator computes the parts from scratch, adds
//    their band values into its local copy before the activation, and adds their PSQT sums.
[[nodiscard]] EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                              const ThreatAccumulator* threat,
                                              std::array<const PawnPart*, 2> pawn,
                                              const Network& net,
                                              const KernelSet& kernels) noexcept;

// Quad-4 (kQuad4 builds only; must not be called in any other build).
// `acc` holds, per perspective, the piece inputs PLUS the Quad-4 part of `position` for that
// perspective: the caller has already added white_part into acc.values[index(Color::White)] and
// black_part into acc.values[index(Color::Black)] with quad4_band_add. The evaluator runs the
// activation on `acc` as it is and adds the PSQT sums of the two parts to acc.psqt.
//
// The three evaluate_accumulator overloads above, in a kQuad4 build, take an `acc` that holds
// piece inputs ONLY: they build both parts from scratch (quad4_position_part), add them in a
// local copy and then evaluate as this function does. So evaluate_position() is the reference
// for every cached or incremental path.
[[nodiscard]] EvalResult evaluate_accumulator_quad4(const Position& position,
                                                    const Accumulator& acc,
                                                    const Quad4Part& white_part,
                                                    const Quad4Part& black_part,
                                                    const Network& net,
                                                    const KernelSet& kernels) noexcept;

// Quad-4b (kQuad4b builds only; must not be called in any other build).
// `acc` holds, per perspective, the trunk (piece rows) in its trunk slots AND the complete band
// values of `position` in its band slots (quad4b_write_bands). The evaluator runs the activation
// on `acc` as it is; the PSQT sums are acc.psqt alone (band rows have no PSQT).
//
// The three evaluate_accumulator overloads above, in a kQuad4b build, take an `acc` whose band
// slots may hold anything (only the trunk is read): they write the band values from scratch
// (quad4b_band_reference) into a local copy and then evaluate as this function does. So
// evaluate_position() is the reference for every cached path.
[[nodiscard]] EvalResult evaluate_accumulator_quad4b(const Position& position,
                                                     const Accumulator& acc, const Network& net,
                                                     const KernelSet& kernels) noexcept;

[[nodiscard]] EvalResult evaluate_position(const Position& position, const Network& net,
                                           const KernelSet& kernels) noexcept;

class Evaluator {
   public:
    explicit Evaluator(cpu::SimdPath path);

    void set_network(std::shared_ptr<const Network> net) noexcept { net_ = std::move(net); }
    [[nodiscard]] bool has_network() const noexcept { return net_ != nullptr; }

    [[nodiscard]] EvalResult evaluate(const Position& position) const noexcept;

   private:
    const KernelSet* kernels_ = nullptr;
    std::shared_ptr<const Network> net_;
};

}  // namespace mm::nnue
