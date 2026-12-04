// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/kernels.h"
#include "nnue/network.h"

namespace mm::nnue {

// Technique: pawn-pair inputs with a pawn-structure cache, own design (docs/NET_V2.md).

// The pawn-pair part of one perspective: the sum of the first kPawnBandDim values of the weight
// rows of its active pawn-pair features (int16, wrapping add; the weights outside the band are
// zero in every net) and the sum of their PSQT rows.
struct alignas(64) PawnPart {
    alignas(64) std::array<std::int16_t, kPawnBandDim> values{};
    std::array<std::int32_t, kNumStacks> psqt{};
};

// int16 wrapping, over kPawnBandDim values. Plain loops, the same result on every CPU.
void pawn_band_add(std::int16_t* dst, const std::int16_t* add) noexcept;  // dst += add
void pawn_band_add_sub(std::int16_t* dst, const std::int16_t* add,
                       const std::int16_t* sub) noexcept;  // dst += add - sub

// Builds `out` from scratch for one perspective. The pawn bitboards are in real board
// coordinates; `mirror` is king_needs_mirror(perspective, that perspective's king square).
// Requires kPawnPairs: in other builds `out` is set to zero (no pawn-pair row is read).
void compute_pawn_part(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                       const Network& net, const KernelSet& kernels, PawnPart& out) noexcept;

// A known part of another pawn structure, for the same perspective and the same mirror. It lets
// a new part be built from it by adding and removing only the rows of the pairs that differ
// (usually a handful after one move), which is much cheaper than summing every active row.
struct PawnPartBase {
    const PawnPart* part = nullptr;  // null: no base, build from scratch
    Bitboard white_pawns = 0;
    Bitboard black_pawns = 0;
};

// Builds `out` for one perspective, from `base` when that is the cheaper way (fewer rows to add
// and remove than there are active rows), else from scratch. The result is identical either way
// (int16 wrapping sums do not depend on the order). `out` must not alias `*base.part`.
// Requires kPawnPairs: in other builds `out` is set to zero.
void compute_pawn_part_from(const PawnPartBase& base, Bitboard white_pawns, Bitboard black_pawns,
                            Color perspective, bool mirror, const Network& net,
                            PawnPart& out) noexcept;

// About 2.6 MB per thread. Measured on 2026-11-29 (bench 11, one thread): from 1,024 to 65,536
// entries the hit rate rises from 69% to 87% but the speed stays within 3%, because a miss is
// cheap (see compute_pawn_part_from). So the table is kept small.
inline constexpr std::size_t kDefaultPawnCacheEntries = 4096;

// A per-thread cache of pawn parts. An entry is identified exactly by (white pawns, black pawns,
// perspective, mirror) plus a valid flag; a hash of the identity only picks the slot, so a hit
// is never the result of a different identity. The valid flag is needed because a cleared entry
// (two empty bitboards) would otherwise look like a pawnless position.
//
// The table is split in two halves, one per perspective: a probe for White only ever replaces
// entries of the White half, and one for Black only entries of the Black half, so the two parts
// returned for one evaluation (one per perspective) cannot invalidate each other.
//
// The contents depend only on the net: the owner must clear() when the net changes.
class PawnCache {
   public:
    explicit PawnCache(std::size_t entries = kDefaultPawnCacheEntries);  // rounded up to 2^n

    void clear() noexcept;  // forgets every entry; keeps the counters
    void reset_counters() noexcept;

    // The part for this identity. Computes and stores it on a miss (always-replace). The
    // reference is valid until the next probe() for the same perspective, or clear().
    // `base` (optional) is a known part for the same perspective and mirror that a miss may
    // build from (see compute_pawn_part_from); it must not point into this cache.
    [[nodiscard]] const PawnPart& probe(Bitboard white_pawns, Bitboard black_pawns,
                                        Color perspective, bool mirror, const Network& net,
                                        const KernelSet& kernels,
                                        const PawnPartBase& base = PawnPartBase{}) noexcept;

    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::size_t entries() const noexcept { return table_.size(); }

   private:
    struct alignas(64) Entry {
        Bitboard white_pawns = 0;
        Bitboard black_pawns = 0;
        Color perspective = Color::White;
        bool mirror = false;
        bool valid = false;
        PawnPart part{};
    };

    std::vector<Entry> table_;
    std::size_t half_mask_ = 0;  // entries per perspective half, minus one
    std::uint64_t probes_ = 0;
    std::uint64_t hits_ = 0;
};

}  // namespace mm::nnue
