// SPDX-License-Identifier: AGPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cstdint>

#include "nnue/kernels.h"

namespace mm::nnue {
namespace {

// Feature-transformer updates. Every kernel walks the kFtNumSpans spans of kFtSpans
// (architecture.h): lane i of span s reads accumulator index s.acc_offset + i of src, row index
// s.row_offset + i of each weight row, and writes accumulator index s.acc_offset + i of dst.
// Accumulator lanes outside the spans are never written. Every build but Quad-4b has the single
// span {0, 0, kFtDim}, the whole row.

void ft_add_scalar(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
    for (std::size_t s = 0; s < kFtNumSpans; ++s) {
        const FtSpan& span = kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            const std::size_t a = span.acc_offset + i;
            const std::size_t r = span.row_offset + i;
            dst[a] = static_cast<std::int16_t>(src[a] + w[r]);
        }
    }
}

void ft_sub_scalar(std::int16_t* dst, const std::int16_t* src, const std::int16_t* w) noexcept {
    for (std::size_t s = 0; s < kFtNumSpans; ++s) {
        const FtSpan& span = kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            const std::size_t a = span.acc_offset + i;
            const std::size_t r = span.row_offset + i;
            dst[a] = static_cast<std::int16_t>(src[a] - w[r]);
        }
    }
}

void ft_add_sub_scalar(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                       const std::int16_t* sub_w) noexcept {
    for (std::size_t s = 0; s < kFtNumSpans; ++s) {
        const FtSpan& span = kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            const std::size_t a = span.acc_offset + i;
            const std::size_t r = span.row_offset + i;
            dst[a] = static_cast<std::int16_t>(src[a] + add_w[r] - sub_w[r]);
        }
    }
}

void ft_add_sub_sub_scalar(std::int16_t* dst, const std::int16_t* src, const std::int16_t* add_w,
                           const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept {
    for (std::size_t s = 0; s < kFtNumSpans; ++s) {
        const FtSpan& span = kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            const std::size_t a = span.acc_offset + i;
            const std::size_t r = span.row_offset + i;
            dst[a] = static_cast<std::int16_t>(src[a] + add_w[r] - sub_w0[r] - sub_w1[r]);
        }
    }
}

void ft_add_add_sub_sub_scalar(std::int16_t* dst, const std::int16_t* src,
                               const std::int16_t* add_w0, const std::int16_t* add_w1,
                               const std::int16_t* sub_w0, const std::int16_t* sub_w1) noexcept {
    for (std::size_t s = 0; s < kFtNumSpans; ++s) {
        const FtSpan& span = kFtSpans[s];
        for (std::size_t i = 0; i < span.length; ++i) {
            const std::size_t a = span.acc_offset + i;
            const std::size_t r = span.row_offset + i;
            dst[a] = static_cast<std::int16_t>(src[a] + add_w0[r] + add_w1[r] - sub_w0[r] -
                                               sub_w1[r]);
        }
    }
}

void activate_half_scalar(const std::int16_t* acc, std::uint8_t* out) noexcept {
    for (std::size_t i = 0; i < kHalfFtDim; ++i) {
        const std::int32_t a = std::clamp<std::int32_t>(acc[i], 0, kQa);
        const std::int32_t b = std::clamp<std::int32_t>(acc[i + kHalfFtDim], 0, kQa);
        out[i] = static_cast<std::uint8_t>((a * b) >> kActShift);
    }
}

void pairwise_activate_scalar(const std::int16_t* stm_acc, const std::int16_t* nstm_acc,
                              std::uint8_t* out) noexcept {
    activate_half_scalar(stm_acc, out);
    activate_half_scalar(nstm_acc, out + kHalfFtDim);
}

// Reference for the sparse activation: dense activation, then a plain scan for non-zero chunks.
std::uint32_t pairwise_activate_sparse_scalar(const std::int16_t* stm_acc,
                                              const std::int16_t* nstm_acc, std::uint8_t* out,
                                              std::uint32_t* nonzero_chunks) noexcept {
    pairwise_activate_scalar(stm_acc, nstm_acc, out);
    std::uint32_t count = 0;
    for (std::size_t chunk = 0; chunk < kInputChunks; ++chunk) {
        const std::uint8_t* bytes = out + chunk * 4U;
        if ((bytes[0] | bytes[1] | bytes[2] | bytes[3]) != 0) {
            nonzero_chunks[count++] = static_cast<std::uint32_t>(chunk);
        }
    }
    return count;
}

// Layers 2 and 3 on the 16 clamped first-layer outputs.
std::int32_t eval_tail_scalar(const std::array<std::uint8_t, kL1Dim>& h1,
                              const StackWeights& stack) noexcept {
    std::array<std::uint8_t, kL2Dim> h2{};
    for (std::size_t k = 0; k < kL2Dim; ++k) {
        std::int32_t sum = stack.b2[k];
        for (std::size_t j = 0; j < kL1Dim; ++j) {
            sum += static_cast<std::int32_t>(h1[j]) * static_cast<std::int32_t>(stack.w2[k][j]);
        }
        h2[k] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(sum >> kWeightShift, 0, kActMax));
    }

    std::int32_t sum3 = stack.b3;
    for (std::size_t k = 0; k < kL2Dim; ++k) {
        sum3 += static_cast<std::int32_t>(h2[k]) * static_cast<std::int32_t>(stack.w3[k]);
    }
    return sum3;
}

std::int32_t eval_stack_scalar(const std::uint8_t* input, const StackWeights& stack) noexcept {
    std::array<std::uint8_t, kL1Dim> h1{};
    for (std::size_t j = 0; j < kL1Dim; ++j) {
        std::int32_t sum = stack.b1[j];
        for (std::size_t i = 0; i < kActDim; ++i) {
            sum += static_cast<std::int32_t>(input[i]) * static_cast<std::int32_t>(stack.w1[j][i]);
        }
        h1[j] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(sum >> kWeightShift, 0, kActMax));
    }
    return eval_tail_scalar(h1, stack);
}

// Sparse first layer over the derived column layout: only the listed chunks contribute (an
// all-zero chunk adds exactly 0), so the integer result equals the dense one.
std::int32_t eval_stack_sparse_scalar(const std::uint8_t* input,
                                      const std::uint32_t* nonzero_chunks, std::uint32_t count,
                                      const StackWeights& stack) noexcept {
    std::array<std::int32_t, kL1Dim> sums{};
    for (std::size_t j = 0; j < kL1Dim; ++j) sums[j] = stack.b1[j];

    for (std::uint32_t n = 0; n < count; ++n) {
        const std::size_t chunk = nonzero_chunks[n];
        for (std::size_t j = 0; j < kL1Dim; ++j) {
            for (std::size_t b = 0; b < 4; ++b) {
                sums[j] += static_cast<std::int32_t>(input[chunk * 4U + b]) *
                           static_cast<std::int32_t>(
                               stack.w1_cols[StackWeights::w1_col_index(chunk, j, b)]);
            }
        }
    }

    std::array<std::uint8_t, kL1Dim> h1{};
    for (std::size_t j = 0; j < kL1Dim; ++j) {
        h1[j] = static_cast<std::uint8_t>(std::clamp<std::int32_t>(sums[j] >> kWeightShift, 0, kActMax));
    }
    return eval_tail_scalar(h1, stack);
}

constexpr KernelSet kScalarKernels{
    .ft_add = &ft_add_scalar,
    .ft_sub = &ft_sub_scalar,
    .ft_add_sub = &ft_add_sub_scalar,
    .pairwise_activate = &pairwise_activate_scalar,
    .eval_stack = &eval_stack_scalar,
    .ft_add_sub_sub = &ft_add_sub_sub_scalar,
    .ft_add_add_sub_sub = &ft_add_add_sub_sub_scalar,
    .pairwise_activate_sparse = &pairwise_activate_sparse_scalar,
    .eval_stack_sparse = &eval_stack_sparse_scalar,
    .route = &route_scalar,
};

}  // namespace

const KernelSet& scalar_kernels() noexcept { return kScalarKernels; }

}  // namespace mm::nnue
