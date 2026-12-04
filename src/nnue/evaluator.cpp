// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/evaluator.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>

#include "nnue/quad4b_part.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md; Quad-4b: docs/QUAD4B_SPEC.md).
namespace mm::nnue {
namespace {

// `threat` is only read when kThreatInputs (and must then be non-null and computed). `pawn` is
// only read when kPawnPairs (and must then hold two non-null parts). `band_in_acc` says whether
// `acc` already contains the band values of the pawn parts (the search adds them itself); if not,
// they are added here, into the local buffer, before the activation. The PSQT sums of the parts
// are added in both cases.
EvalResult evaluate_impl(const Position& position, const Accumulator& acc,
                         const ThreatAccumulator* threat, std::array<const PawnPart*, 2> pawn,
                         [[maybe_unused]] bool band_in_acc, const Network& net,
                         const KernelSet& kernels,
                         [[maybe_unused]] std::array<const Quad4Part*, 2> quad4 = {}) noexcept {
    const Color stm = position.side_to_move();
    const Color nstm = opposite(stm);

    const std::int16_t* stm_acc = acc.values[index(stm)].data();
    const std::int16_t* nstm_acc = acc.values[index(nstm)].data();

    // Threat and pawn-pair inputs: the feature-transformer output is the piece accumulator plus
    // the threat accumulator plus the pawn band (int16 wrapping add, the same in every kernel
    // set), formed before the pairwise activation. Left uninitialised: the kernels write all of
    // it (or, for the pawn band without threats, a full copy of the accumulator is made first).
    alignas(64) std::array<std::array<std::int16_t, kFtDim>, 2> combined;
    (void)combined;
    (void)threat;
    (void)pawn;
    if constexpr (kThreatInputs) {
        assert(threat != nullptr && threat->computed);
        kernels.ft_add(combined[0].data(), stm_acc, threat->values[index(stm)].data());
        kernels.ft_add(combined[1].data(), nstm_acc, threat->values[index(nstm)].data());
        stm_acc = combined[0].data();
        nstm_acc = combined[1].data();
    }
    [[maybe_unused]] const PawnPart* stm_pawn = nullptr;
    [[maybe_unused]] const PawnPart* nstm_pawn = nullptr;
    if constexpr (kPawnPairs) {
        stm_pawn = pawn[index(stm)];
        nstm_pawn = pawn[index(nstm)];
        assert(stm_pawn != nullptr && nstm_pawn != nullptr);
        if (!band_in_acc) {
            if constexpr (!kThreatInputs) {
                // No threat sum in the buffer yet: copy the accumulator values in full.
                std::copy_n(stm_acc, kFtDim, combined[0].data());
                std::copy_n(nstm_acc, kFtDim, combined[1].data());
                stm_acc = combined[0].data();
                nstm_acc = combined[1].data();
            }
            // With threats, stm_acc and nstm_acc already point at the buffer.
            pawn_band_add(combined[0].data(), stm_pawn->values.data());
            pawn_band_add(combined[1].data(), nstm_pawn->values.data());
        }
    }

    // Technique: sparse first layer. The pairwise activation records which 4-byte chunks of its
    // output are non-zero (about 90% are zero with a trained net) and the first layer visits only
    // those; the result equals the dense layer exactly. The buffers are deliberately left
    // uninitialised: the kernels write the whole activation and the first `active` list entries.
    assert(net.has_derived_layout());
    alignas(64) std::array<std::uint8_t, kActDim> activated;
    alignas(64) std::array<std::uint32_t, kInputChunks> active_chunks;
    const std::uint32_t active =
        kernels.pairwise_activate_sparse(stm_acc, nstm_acc, activated.data(), active_chunks.data());

    // Output stack: the learned router's argmax over the activation bytes, or the piece count.
    std::size_t stack_idx = 0;
    if constexpr (kRouter) {
        stack_idx = kernels.route(activated.data(), net.router);
    } else {
        const int total_pieces = std::popcount(position.occupancy());
        stack_idx = piece_count_stack(total_pieces);
    }
    assert(stack_idx < kNumStacks);

    const std::int32_t nn_raw = kernels.eval_stack_sparse(activated.data(), active_chunks.data(),
                                                          active, net.stacks[stack_idx]);
    const std::int64_t nn_cp =
        (static_cast<std::int64_t>(nn_raw) * kOutputScale) / (kActMax * kQb);

    std::int32_t psqt_stm_sum = acc.psqt[index(stm)][stack_idx];
    std::int32_t psqt_nstm_sum = acc.psqt[index(nstm)][stack_idx];
    if constexpr (kThreatInputs) {
        psqt_stm_sum += threat->psqt[index(stm)][stack_idx];
        psqt_nstm_sum += threat->psqt[index(nstm)][stack_idx];
    }
    if constexpr (kPawnPairs) {
        psqt_stm_sum += stm_pawn->psqt[stack_idx];
        psqt_nstm_sum += nstm_pawn->psqt[stack_idx];
    }
    if constexpr (kQuad4) {
        // The band values of the parts are already in `acc`; only their PSQT sums are added here.
        assert(quad4[index(stm)] != nullptr && quad4[index(nstm)] != nullptr);
        psqt_stm_sum += quad4[index(stm)]->psqt[stack_idx];
        psqt_nstm_sum += quad4[index(nstm)]->psqt[stack_idx];
    }
    const std::int32_t psqt_diff = (psqt_stm_sum - psqt_nstm_sum) / 2;
    const std::int64_t psqt_cp = psqt_diff / kPsqtScale;

    return EvalResult{
        .score_cp = static_cast<int>(nn_cp + psqt_cp),
        .stack_index = static_cast<int>(stack_idx),
    };
}

// Resolves a null threat accumulator; `pawn` is already resolved. (Not used by Quad-4 builds.)
[[maybe_unused]] EvalResult evaluate_resolved_pawn(const Position& position, const Accumulator& acc,
                                  const ThreatAccumulator* threat,
                                  std::array<const PawnPart*, 2> pawn, bool band_in_acc,
                                  const Network& net, const KernelSet& kernels) noexcept {
    if constexpr (kThreatInputs) {
        if (threat == nullptr) {
            ThreatAccumulator scratch;
            threat_refresh_from_scratch(position, net, kernels, scratch);
            return evaluate_impl(position, acc, &scratch, pawn, band_in_acc, net, kernels);
        }
    }
    return evaluate_impl(position, acc, threat, pawn, band_in_acc, net, kernels);
}

}  // namespace

EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                const ThreatAccumulator* threat,
                                std::array<const PawnPart*, 2> pawn, const Network& net,
                                const KernelSet& kernels) noexcept {
    if constexpr (kQuad4) {
        // `acc` holds piece inputs only: build both parts from scratch, add their bands into a
        // local copy and evaluate that. `threat` and `pawn` do not exist in a Quad-4 net.
        (void)threat;
        (void)pawn;
        Quad4Part white_part;
        Quad4Part black_part;
        quad4_position_part(position, Color::White, net, white_part);
        quad4_position_part(position, Color::Black, net, black_part);
        Accumulator local = acc;
        quad4_band_add(local.values[index(Color::White)].data(), white_part);
        quad4_band_add(local.values[index(Color::Black)].data(), black_part);
        return evaluate_accumulator_quad4(position, local, white_part, black_part, net, kernels);
    } else if constexpr (kQuad4b) {
        // Only the trunk of `acc` is read: the complete band values of both perspectives are
        // computed from scratch (the reference) and written over the band slots of a local copy.
        // `threat` and `pawn` do not exist in a Quad-4b net.
        (void)threat;
        (void)pawn;
        Accumulator local = acc;
        for (const Color perspective : {Color::White, Color::Black}) {
            const Quad4bBand band = quad4b_band_reference(position, perspective, net);
            std::int16_t* half = local.values[index(perspective)].data();
            std::copy_n(band.data(), kQ4BandBlock, half + kQ4BandLo);
            std::copy_n(band.data() + kQ4BandBlock, kQ4BandBlock, half + kQ4BandHi);
        }
        return evaluate_accumulator_quad4b(position, local, net, kernels);
    } else {
        if constexpr (kPawnPairs) {
            if (pawn[0] == nullptr || pawn[1] == nullptr) {
                // Build the missing parts from scratch into local storage that outlives the call.
                std::array<PawnPart, 2> local;
                const Bitboard white_pawns = position.pieces(Color::White, PieceType::Pawn);
                const Bitboard black_pawns = position.pieces(Color::Black, PieceType::Pawn);
                for (const Color c : {Color::White, Color::Black}) {
                    if (pawn[index(c)] == nullptr) {
                        compute_pawn_part(white_pawns, black_pawns, c,
                                          king_needs_mirror(c, position.king_square(c)), net,
                                          kernels, local[index(c)]);
                        pawn[index(c)] = &local[index(c)];
                    }
                }
                // The local parts are not in `acc`: the band is added in the local buffer.
                return evaluate_resolved_pawn(position, acc, threat, pawn, false, net, kernels);
            }
        }
        // Non-null parts: the caller has already added their band values into `acc`.
        return evaluate_resolved_pawn(position, acc, threat, pawn, true, net, kernels);
    }
}

EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                const ThreatAccumulator* threat, const Network& net,
                                const KernelSet& kernels) noexcept {
    return evaluate_accumulator(position, acc, threat,
                                std::array<const PawnPart*, 2>{nullptr, nullptr}, net, kernels);
}

EvalResult evaluate_accumulator(const Position& position, const Accumulator& acc,
                                const Network& net, const KernelSet& kernels) noexcept {
    return evaluate_accumulator(position, acc, nullptr, net, kernels);
}

EvalResult evaluate_accumulator_quad4(const Position& position, const Accumulator& acc,
                                      const Quad4Part& white_part, const Quad4Part& black_part,
                                      const Network& net, const KernelSet& kernels) noexcept {
    if constexpr (kQuad4) {
        // The parts are already in `acc`; evaluate it as it is, with no copy.
        return evaluate_impl(position, acc, nullptr,
                             std::array<const PawnPart*, 2>{nullptr, nullptr}, true, net, kernels,
                             std::array<const Quad4Part*, 2>{&white_part, &black_part});
    } else {
        // Not a Quad-4 build: there are no parts. Evaluate the piece inputs alone.
        assert(kQuad4);
        (void)white_part;
        (void)black_part;
        return evaluate_accumulator(position, acc, nullptr, net, kernels);
    }
}

EvalResult evaluate_accumulator_quad4b(const Position& position, const Accumulator& acc,
                                       const Network& net, const KernelSet& kernels) noexcept {
    if constexpr (kQuad4b) {
        // The bands are already in `acc`; evaluate it as it is, with no copy. Band rows have no
        // PSQT, so the PSQT sums are acc.psqt alone (kQuad4 is false: no part is added).
        return evaluate_impl(position, acc, nullptr,
                             std::array<const PawnPart*, 2>{nullptr, nullptr}, true, net, kernels);
    } else {
        // Not a Quad-4b build: there are no bands. Evaluate the accumulator as the build defines.
        assert(kQuad4b);
        return evaluate_accumulator(position, acc, nullptr, net, kernels);
    }
}

EvalResult evaluate_position(const Position& position, const Network& net,
                             const KernelSet& kernels) noexcept {
    Accumulator acc;
    refresh_from_scratch(position, net, kernels, acc);
    return evaluate_accumulator(position, acc, nullptr, net, kernels);
}

Evaluator::Evaluator(cpu::SimdPath path) : kernels_(&kernels_for_path(path)) {}

EvalResult Evaluator::evaluate(const Position& position) const noexcept {
    assert(net_ != nullptr);
    return evaluate_position(position, *net_, *kernels_);
}

}  // namespace mm::nnue
