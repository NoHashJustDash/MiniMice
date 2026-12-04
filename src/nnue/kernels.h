// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>

#include "nnue/architecture.h"
#include "nnue/network.h"
#include "nnue/router.h"
#include "platform/cpu_features.h"

namespace mm::nnue {

// One implementation of every NNUE inner loop for one instruction set.
//
// Alignment contract: every int16 accumulator / feature-row pointer and every uint8 activation
// pointer passed to a kernel is 64-byte aligned (Accumulator, RefreshCache entries,
// Network::ft_row and the activation buffers all are). The SIMD kernels use aligned loads and
// stores, so a violation faults instead of silently running slow. dst may equal src.
struct KernelSet {
    // dst = src + w, dst = src - w, dst = src + add_w - sub_w (quiet move: 1 add, 1 sub).
    void (*ft_add)(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept;
    void (*ft_sub)(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept;
    void (*ft_add_sub)(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                       const std::int16_t* sub_w) noexcept;
    void (*pairwise_activate)(const std::int16_t* stm_acc, const std::int16_t* nstm_acc,
                              std::uint8_t* out) noexcept;
    // Dense reference first layer plus the two remaining layers. Reads StackWeights::w1.
    std::int32_t (*eval_stack)(const std::uint8_t* input, const StackWeights& stack) noexcept;

    // dst = src + add_w - sub_w0 - sub_w1 (capture, en passant: 1 add, 2 subs).
    void (*ft_add_sub_sub)(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                           const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept;
    // dst = src + add_w0 + add_w1 - sub_w0 - sub_w1 (castling: 2 adds, 2 subs).
    void (*ft_add_add_sub_sub)(std::int16_t* dst, const std::int16_t* src,
                               const std::int16_t* add_w0, const std::int16_t* add_w1,
                               const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept;

    // Same activation as pairwise_activate, and in the same pass writes the ascending indices
    // (0..kInputChunks-1) of the 4-byte chunks of `out` that are not all zero into
    // nonzero_chunks (capacity kInputChunks, need not be initialised; only the first returned
    // count entries are defined). Returns that count.
    std::uint32_t (*pairwise_activate_sparse)(const std::int16_t* stm_acc,
                                              const std::int16_t* nstm_acc, std::uint8_t* out,
                                              std::uint32_t* nonzero_chunks) noexcept;
    // Same result as eval_stack for an `input` whose non-zero chunks are exactly the listed
    // `count` chunks: the first layer only visits those chunks, using the derived layout
    // StackWeights::w1_cols (Network::has_derived_layout() must be true).
    std::int32_t (*eval_stack_sparse)(const std::uint8_t* input,
                                      const std::uint32_t* nonzero_chunks, std::uint32_t count,
                                      const StackWeights& stack) noexcept;

    // Learned router (kRouter builds only, but always populated): index of the output stack for
    // the activation bytes `acts` (kActDim bytes, the same vector the first layer reads).
    // Argmax of the router logits, ties to the lowest index; every implementation returns the
    // same index. The scalar set uses route_scalar, every SIMD set route_avx2.
    std::size_t (*route)(const std::uint8_t* acts, const RouterWeights& router) noexcept;
};

[[nodiscard]] const KernelSet& scalar_kernels() noexcept;
[[nodiscard]] const KernelSet& avx2_kernels() noexcept;
[[nodiscard]] const KernelSet& avx512_kernels() noexcept;
[[nodiscard]] const KernelSet& avx512vnni_kernels() noexcept;

[[nodiscard]] inline const KernelSet& kernels_for_path(cpu::SimdPath path) noexcept {
    switch (path) {
        case cpu::SimdPath::Avx2:
            return avx2_kernels();
        case cpu::SimdPath::Avx512:
            return avx512_kernels();
        case cpu::SimdPath::Avx512Vnni:
            return avx512vnni_kernels();
    }
    return avx2_kernels();
}

}  // namespace mm::nnue
