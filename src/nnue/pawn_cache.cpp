// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/pawn_cache.h"

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "nnue/pawn_pair_features.h"

namespace mm::nnue {
namespace {

// Slot hash (only picks a slot; a hit is decided by an exact identity match).
[[nodiscard]] std::uint64_t mix(Bitboard white_pawns, Bitboard black_pawns, bool mirror) noexcept {
    std::uint64_t h = white_pawns * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29U;
    h += black_pawns * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 32U;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= mirror ? 0x5851F42D4C957F2DULL : 0ULL;
    h ^= h >> 31U;
    return h;
}

// dst -= sub over the band, int16 wrapping.
[[maybe_unused]] void pawn_band_sub(std::int16_t* dst, const std::int16_t* sub) noexcept {
    for (std::size_t i = 0; i < kPawnBandDim; ++i) {
        const auto diff = static_cast<std::uint16_t>(static_cast<std::uint16_t>(dst[i]) -
                                                     static_cast<std::uint16_t>(sub[i]));
        dst[i] = static_cast<std::int16_t>(diff);
    }
}

}  // namespace

void pawn_band_add(std::int16_t* dst, const std::int16_t* add) noexcept {
    for (std::size_t i = 0; i < kPawnBandDim; ++i) {
        const auto sum = static_cast<std::uint16_t>(static_cast<std::uint16_t>(dst[i]) +
                                                    static_cast<std::uint16_t>(add[i]));
        dst[i] = static_cast<std::int16_t>(sum);
    }
}

void pawn_band_add_sub(std::int16_t* dst, const std::int16_t* add,
                       const std::int16_t* sub) noexcept {
    for (std::size_t i = 0; i < kPawnBandDim; ++i) {
        const auto sum = static_cast<std::uint16_t>(static_cast<std::uint16_t>(dst[i]) +
                                                    static_cast<std::uint16_t>(add[i]) -
                                                    static_cast<std::uint16_t>(sub[i]));
        dst[i] = static_cast<std::int16_t>(sum);
    }
}

void compute_pawn_part(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                       const Network& net, const KernelSet& kernels, PawnPart& out) noexcept {
    (void)kernels;  // the band is summed with plain loops, in every kernel set
    out.values.fill(0);
    out.psqt.fill(0);
    if constexpr (kPawnPairs) {
        PawnPairList list;
        compute_pawn_pair_features(white_pawns, black_pawns, perspective, mirror, list);
        std::int16_t* values = out.values.data();
        for (std::size_t i = 0; i < list.size; ++i) {
            const std::size_t row = kPawnPairRowBase + list.idx[i];
            pawn_band_add(values, net.ft_row(row));
            const std::int32_t* psqt_row = net.psqt_row(row);
            for (std::size_t s = 0; s < kNumStacks; ++s) out.psqt[s] += psqt_row[s];
        }
    } else {
        // No pawn-pair rows exist in this build: nothing may be read.
        (void)white_pawns;
        (void)black_pawns;
        (void)perspective;
        (void)mirror;
        (void)net;
    }
}

void compute_pawn_part_from(const PawnPartBase& base, Bitboard white_pawns, Bitboard black_pawns,
                            Color perspective, bool mirror, const Network& net,
                            PawnPart& out) noexcept {
    if constexpr (kPawnPairs) {
        PawnPairMasks to;
        compute_pawn_pair_masks(white_pawns, black_pawns, perspective, mirror, to);
        PawnPairMasks from;  // all empty: building from `from` is building from scratch
        int scratch_rows = 0;
        for (const Bitboard anchors : to.slot) scratch_rows += std::popcount(anchors);
        bool use_base = false;
        if (base.part != nullptr) {
            assert(base.part != &out);
            compute_pawn_pair_masks(base.white_pawns, base.black_pawns, perspective, mirror, from);
            int changed_rows = 0;
            for (std::size_t s = 0; s < kNumPawnPairSlots; ++s) {
                changed_rows += std::popcount(from.slot[s] ^ to.slot[s]);
            }
            use_base = changed_rows < scratch_rows;
        }
        if (use_base) {
            out = *base.part;
        } else {
            from = PawnPairMasks{};
            out.values.fill(0);
            out.psqt.fill(0);
        }

        std::int16_t* values = out.values.data();
        for (std::size_t s = 0; s < kNumPawnPairSlots; ++s) {
            Bitboard added = to.slot[s] & ~from.slot[s];
            while (added != 0) {
                const auto sq = static_cast<std::size_t>(std::countr_zero(added));
                added &= added - 1;
                const std::size_t row = kPawnPairRowBase + s * kPawnSquares + (sq - 8);
                pawn_band_add(values, net.ft_row(row));
                const std::int32_t* psqt_row = net.psqt_row(row);
                for (std::size_t k = 0; k < kNumStacks; ++k) out.psqt[k] += psqt_row[k];
            }
            Bitboard removed = from.slot[s] & ~to.slot[s];
            while (removed != 0) {
                const auto sq = static_cast<std::size_t>(std::countr_zero(removed));
                removed &= removed - 1;
                const std::size_t row = kPawnPairRowBase + s * kPawnSquares + (sq - 8);
                pawn_band_sub(values, net.ft_row(row));
                const std::int32_t* psqt_row = net.psqt_row(row);
                for (std::size_t k = 0; k < kNumStacks; ++k) out.psqt[k] -= psqt_row[k];
            }
        }
    } else {
        // No pawn-pair rows exist in this build: nothing may be read.
        (void)base;
        (void)white_pawns;
        (void)black_pawns;
        (void)perspective;
        (void)mirror;
        (void)net;
        out.values.fill(0);
        out.psqt.fill(0);
    }
}

PawnCache::PawnCache(std::size_t entries) {
    // At least two entries so that each perspective has a half of at least one.
    const std::size_t total = std::bit_ceil(entries < 2 ? std::size_t{2} : entries);
    table_.resize(total);
    half_mask_ = total / 2 - 1;
}

void PawnCache::clear() noexcept {
    for (Entry& entry : table_) {
        entry.valid = false;
    }
}

void PawnCache::reset_counters() noexcept {
    probes_ = 0;
    hits_ = 0;
}

const PawnPart& PawnCache::probe(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                                 bool mirror, const Network& net, const KernelSet& kernels,
                                 const PawnPartBase& base) noexcept {
    (void)kernels;
    ++probes_;
    const std::size_t half = (half_mask_ + 1) * index(perspective);
    const std::size_t slot =
        half + static_cast<std::size_t>(mix(white_pawns, black_pawns, mirror) & half_mask_);
    assert(slot < table_.size());
    Entry& entry = table_[slot];
    if (entry.valid && entry.white_pawns == white_pawns && entry.black_pawns == black_pawns &&
        entry.perspective == perspective && entry.mirror == mirror) {
        ++hits_;
        return entry.part;
    }
    compute_pawn_part_from(base, white_pawns, black_pawns, perspective, mirror, net, entry.part);
    entry.white_pawns = white_pawns;
    entry.black_pawns = black_pawns;
    entry.perspective = perspective;
    entry.mirror = mirror;
    entry.valid = true;
    return entry.part;
}

}  // namespace mm::nnue
