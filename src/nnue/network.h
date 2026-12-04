// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "nnue/architecture.h"
#include "nnue/router.h"
#include "util/result.h"
#include "util/sha256.h"

namespace mm::nnue {

// Number of 4-byte chunks in the first hidden layer's uint8 input (1,024 bytes).
inline constexpr std::size_t kInputChunks = kActDim / 4;

// Blocks of at least kLargeBlockBytes (the feature-transformer table, about 15 MB, or 11.8 MB in
// a Quad-4b build, and the Quad-4 aux table, about 2.1 MB) are read at scattered rows on every
// move. They are placed on a kLargeBlockAlignment boundary: 2 MiB on Linux, where the block is
// also marked for transparent huge pages before it is first touched (fewer TLB misses), and 4 KiB
// elsewhere. With either, no 2,048-byte feature-transformer row or 128-byte aux row crosses a
// 4 KiB page boundary; of the 1,536-byte Quad-4b rows, two in eight do (rows 2 and 5 of every
// 12 KiB), which only huge pages avoid.
inline constexpr std::size_t kLargeBlockBytes = std::size_t{2} << 20U;
#if defined(__linux__)
inline constexpr std::size_t kLargeBlockAlignment = std::size_t{2} << 20U;
#else
inline constexpr std::size_t kLargeBlockAlignment = 4096;
#endif

// Marks [ptr, ptr + bytes) for transparent huge pages where the system supports it (Linux:
// madvise(MADV_HUGEPAGE)); does nothing elsewhere. A hint only: a refusal is ignored and the
// memory's contents and use are unchanged. `ptr` must be kLargeBlockAlignment aligned.
void advise_huge_pages(void* ptr, std::size_t bytes) noexcept;

// Minimal over-aligned allocator so that std::vector storage starts on a cache-line boundary.
// Technique: aligned operator new (C++17), used so every feature-transformer row is 64-byte
// aligned and SIMD kernels never split a load across two cache lines.
template <class T, std::size_t Alignment>
class AlignedAllocator {
   public:
    using value_type = T;
    using is_always_equal = std::true_type;

    template <class U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    AlignedAllocator() noexcept = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>& /*other*/) noexcept {}

    // Alignment actually used for a block of `bytes`: Alignment, or kLargeBlockAlignment for a
    // large block. allocate and deallocate both derive it from the size, so they always agree.
    [[nodiscard]] static constexpr std::size_t alignment_for(std::size_t bytes) noexcept {
        return bytes >= kLargeBlockBytes && Alignment < kLargeBlockAlignment ? kLargeBlockAlignment
                                                                             : Alignment;
    }

    [[nodiscard]] T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        const std::size_t bytes = count * sizeof(T);
        const std::size_t alignment = alignment_for(bytes);
        void* ptr = ::operator new(bytes, std::align_val_t{alignment});
        if (alignment == kLargeBlockAlignment) advise_huge_pages(ptr, bytes);
        return static_cast<T*>(ptr);
    }

    void deallocate(T* ptr, std::size_t count) noexcept {
        ::operator delete(ptr, std::align_val_t{alignment_for(count * sizeof(T))});
    }
};

template <class T, class U, std::size_t Alignment>
[[nodiscard]] bool operator==(const AlignedAllocator<T, Alignment>& /*lhs*/,
                              const AlignedAllocator<U, Alignment>& /*rhs*/) noexcept {
    return true;
}

struct alignas(64) StackWeights {
    alignas(64) std::array<std::array<std::int8_t, kActDim>, kL1Dim> w1{};
    alignas(64) std::array<std::int32_t, kL1Dim> b1{};
    alignas(64) std::array<std::array<std::int8_t, kL1Dim>, kL2Dim> w2{};
    alignas(64) std::array<std::int32_t, kL2Dim> b2{};
    alignas(64) std::array<std::int8_t, kL2Dim> w3{};
    std::int32_t b3 = 0;

    // DERIVED, never serialized: w1 in chunk-major ("column-major") order for the sparse first
    // layer, built by Network::build_derived_layout(). For input chunk c (input bytes 4c..4c+3)
    // there is one 64-byte column holding, for every output j, the four weights that multiply
    // that chunk:  w1_cols[w1_col_index(c, j, b)] == w1[j][4 * c + b]. One column is exactly
    // the second operand of one AVX-512 vpdpbusd (16 int32 lanes, 4 bytes each).
    alignas(64) std::array<std::int8_t, kActDim * kL1Dim> w1_cols{};

    [[nodiscard]] static constexpr std::size_t w1_col_index(std::size_t chunk, std::size_t out,
                                                            std::size_t byte) noexcept {
        return (chunk * kL1Dim + out) * 4U + byte;
    }
};

struct alignas(64) Network {
    // Feature transformer: [kNumInputFeatures][kFtRowStride], stored flat row-major (piece rows,
    // then threat rows when kThreatInputs, then pawn-pair rows when kPawnPairs, starting at row
    // kPawnPairRowBase). kFtRowStride is kFtDim in every build but Quad-4b (768, the trunk).
    // Storage and therefore every row (kFtRowStride * 2 bytes, a multiple of 64) starts on a
    // 64-byte boundary.
    std::vector<std::int16_t, AlignedAllocator<std::int16_t, 64>> ft_weights;
    alignas(64) std::array<std::int16_t, kFtDim> ft_bias{};

    // PSQT shortcut weights: [kNumInputFeatures][kNumStacks], stored flat row-major, with the
    // same row order as ft_weights (piece rows, threat rows, pawn-pair rows). 64-byte aligned
    // storage, so no 32-byte row crosses a cache line (the default allocator only guarantees
    // 16 bytes, at which every second row can cross one: a second cache miss for that row).
    // size = kNumInputFeatures * kNumStacks
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> psqt_weights;

    // Quad-4 aux rows (kQuad4 builds; both vectors are EMPTY in every other build, and nothing
    // may read them there). q4_weights is [kQ4AuxRows][kQ4BandDim] int16, flat row-major, each
    // row 64-byte aligned: values 0..31 feed the low band block, values 32..63 the high band
    // block of the row's quadrant (quad4_aux_row_quadrant). q4_psqt is [kQ4AuxRows][kNumStacks],
    // 64-byte aligned like psqt_weights, so each 32-byte row lies within one cache line.
    std::vector<std::int16_t, AlignedAllocator<std::int16_t, 64>> q4_weights;
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, 64>> q4_psqt;

    // Quad-4b band rows (kQuad4b builds; EMPTY in every other build, and nothing may read it
    // there): [kQ4bRows][kQ4BandDim] int8, flat row-major, each row 64 bytes on a 64-byte
    // boundary (one cache line): values 0..31 feed the low band block, values 32..63 the high
    // band block of the row's quadrant (quad4b_row_quadrant). No PSQT. In a kQuad4b build the
    // piece rows of ft_weights are kFtRowStride = 768 values (trunk only).
    std::vector<std::int8_t, AlignedAllocator<std::int8_t, 64>> q4b_weights;

    std::array<StackWeights, kNumStacks> stacks{};
    // Learned router (used and serialized only when kRouter; always present so that code can be
    // written with if constexpr). int8 weights on the scale of the first stack layer.
    RouterWeights router{};
    util::Sha256Digest payload_sha256{};

    Network();

    // Row `feature` of the feature transformer: kFtRowStride values (kFtDim in every build but
    // Quad-4b, where it is the 768 trunk values; see kFtSpans).
    [[nodiscard]] const std::int16_t* ft_row(std::size_t feature) const noexcept {
        return ft_weights.data() + feature * kFtRowStride;
    }

    [[nodiscard]] const std::int32_t* psqt_row(std::size_t feature) const noexcept {
        return psqt_weights.data() + feature * kNumStacks;
    }

    // kQuad4 builds only.
    [[nodiscard]] const std::int16_t* q4_row(std::size_t aux_row) const noexcept {
        return q4_weights.data() + aux_row * kQ4BandDim;
    }
    [[nodiscard]] const std::int32_t* q4_psqt_row(std::size_t aux_row) const noexcept {
        return q4_psqt.data() + aux_row * kNumStacks;
    }

    // kQuad4b builds only.
    [[nodiscard]] const std::int8_t* q4b_row(std::size_t band_row) const noexcept {
        return q4b_weights.data() + band_row * kQ4BandDim;
    }

    // Fills StackWeights::w1_cols of every stack from w1 and marks the layout ready. Called by
    // load_from_bytes (and therefore by make_test_random); a Network assembled by hand (the
    // trainer's quantizer) must call it before it is used with the sparse kernels.
    void build_derived_layout() noexcept;
    [[nodiscard]] bool has_derived_layout() const noexcept { return derived_layout_ready_; }

    [[nodiscard]] static Result<std::shared_ptr<const Network>> load_from_bytes(
        std::span<const std::uint8_t> bytes);
    [[nodiscard]] static Result<std::shared_ptr<const Network>> load_from_file(
        const std::string& path);

    [[nodiscard]] std::vector<std::uint8_t> serialize() const;

    // Deterministic random test-only network (never shipped as a trained net). It is produced
    // by serializing and re-loading, so it carries the derived layout like any loaded net.
    [[nodiscard]] static std::shared_ptr<const Network> make_test_random(std::uint64_t seed);

   private:
    bool derived_layout_ready_ = false;
};

// Returns the build-time embedded network bytes, or an empty span if none was embedded.
[[nodiscard]] std::span<const std::uint8_t> embedded_network_bytes() noexcept;

}  // namespace mm::nnue
