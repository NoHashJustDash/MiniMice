// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/network.h"
#include "nnue/quad4_features.h"

namespace mm::nnue {

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).

// The sum of the weight rows of a set of aux rows, for one perspective.
// values[0 .. 128) is the low band block (accumulator values kQ4BandLo .. kQ4BandLo + 127):
// quadrant q owns values[32q .. 32q + 32), fed by weights 0..31 of each of its rows.
// values[128 .. 256) is the high band block (accumulator values kQ4BandHi ..): quadrant q owns
// values[128 + 32q .. 128 + 32q + 32), fed by weights 32..63 of each of its rows.
// All sums are int16 with wrapping; psqt is the plain int32 sum of the rows' PSQT values.
struct alignas(64) Quad4Part {
    alignas(64) std::array<std::int16_t, 2 * kQ4BandBlock> values{};
    std::array<std::int32_t, kNumStacks> psqt{};
};

// Adds every row of `rows` (once per occurrence) to `part`. Does not clear `part` first.
// Requires a kQuad4 build (reads Network::q4_weights and q4_psqt).
void quad4_part_add_rows(const Quad4Rows& rows, const Network& net, Quad4Part& part) noexcept;

// Adds the sums of the piece-dependent rows (piece freedom and pair rows) of `pos` to
// parts[index(Color::White)] and parts[index(Color::Black)], for the two perspectives. Exactly
// the result of quad4_piece_rows_both followed by quad4_part_add_rows for each perspective, but
// the weights are summed while the rows are generated, quadrant by quadrant, with no row lists.
// This is the function the search uses. Does not clear `parts` first. Requires a kQuad4 build
// (does nothing otherwise) and attacks::initialize().
void quad4_add_piece_rows_both(const Position& pos, const Network& net,
                               std::array<Quad4Part, 2>& parts) noexcept;

// `out` = the sum of the pawn-only rows (quad4_pawn_rows), built from zero.
// Exactly the result of quad4_pawn_rows followed by quad4_part_add_rows on a zero part, but the
// weights are summed while the rows are generated, quadrant by quadrant, with no row lists (this
// is the pawn-cache miss path).
void quad4_pawn_part(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                     const Network& net, Quad4Part& out) noexcept;

// `out` = the sum of every aux row of `pos` for `perspective` (quad4_rows), built from zero.
// This is the reference: any cached or combined way of building a part must equal it exactly.
void quad4_position_part(const Position& pos, Color perspective, const Network& net,
                         Quad4Part& out) noexcept;

// Adds / swaps a part in one perspective's accumulator half (`half` points at kFtDim values):
//   half[kQ4BandLo + i] += add.values[i]              (- sub.values[i])
//   half[kQ4BandHi + i] += add.values[128 + i]        (- sub.values[128 + i])     for i < 128
// int16 wrapping, the same result on every CPU. `half` must not overlap the parts.
void quad4_band_add(std::int16_t* half, const Quad4Part& add) noexcept;
void quad4_band_add_sub(std::int16_t* half, const Quad4Part& add, const Quad4Part& sub) noexcept;

// Swaps the part held in a half for `wanted` in one pass: the same result as
// quad4_band_add_sub(half, wanted, in_half) followed by in_half = wanted. `in_half` may be
// `wanted` itself (then nothing changes); `half` must not overlap either part.
void quad4_band_replace(std::int16_t* half, Quad4Part& in_half, const Quad4Part& wanted) noexcept;

inline constexpr std::size_t kDefaultQuad4PawnCacheEntries = 4096;

// A per-thread cache of pawn parts (quad4_pawn_part). An entry is identified exactly by (white
// pawns, black pawns, perspective, mirror) plus a valid flag; a hash of the identity only picks
// the slot, so a hit is never the result of a different identity. The table is split in two
// halves, one per perspective, so the two parts of one evaluation cannot evict each other.
// The contents depend only on the net: the owner must clear() when the net changes.
class Quad4PawnCache {
   public:
    explicit Quad4PawnCache(std::size_t entries = kDefaultQuad4PawnCacheEntries);  // up to 2^n

    void clear() noexcept;  // forgets every entry; keeps the counters
    void reset_counters() noexcept;

    // The pawn part for this identity; computed and stored on a miss (always replace). The
    // reference is valid until the next probe() for the same perspective, or clear().
    [[nodiscard]] const Quad4Part& probe(Bitboard white_pawns, Bitboard black_pawns,
                                         Color perspective, bool mirror,
                                         const Network& net) noexcept;

    // Hints the CPU to load the entry that probe() with the same arguments reads. No other
    // effect: the counters and the contents stay as they are.
    void prefetch(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                  bool mirror) const noexcept;

    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::size_t entries() const noexcept { return table_.size(); }

   private:
    [[nodiscard]] std::size_t slot_of(Bitboard white_pawns, Bitboard black_pawns,
                                      Color perspective, bool mirror) const noexcept;

    struct alignas(64) Entry {
        Bitboard white_pawns = 0;
        Bitboard black_pawns = 0;
        Color perspective = Color::White;
        bool mirror = false;
        bool valid = false;
        Quad4Part part{};
    };

    std::vector<Entry> table_;
    std::size_t half_mask_ = 0;  // entries per perspective half, minus one
    std::uint64_t probes_ = 0;
    std::uint64_t hits_ = 0;
};

inline constexpr std::size_t kDefaultQuad4PairCacheEntries = 8192;

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
//
// A per-thread cache of the pair-row sums of one board quadrant, for both perspectives. An entry
// is identified EXACTLY by the contents of the quadrant's 16 squares, the quadrant and the two
// mirror flags (see the key below); a hash only picks the slot, so a hit is never the result of
// a different identity. Always replace. The contents depend only on the net: the owner must
// clear() when the net changes.
//
// Key, two 64-bit words: word 0 holds the 16-bit occupancy of the quadrant of the pawns,
// knights, bishops and rooks (both colours together), 16 bits each. Word 1 holds the same for
// the queens (bits 0..15), the kings (16..31) and White's pieces (32..47), then the real
// quadrant number (bits 48..49), White's mirror flag (bit 50) and Black's mirror flag (bit 51).
// That is everything the pair rows of the quadrant depend on, for both perspectives.
//
// Layout: the keys are kept in their own compact table (16 bytes per slot, 4 slots per cache
// line), the sums in a second table of exactly five aligned cache lines per slot, so a lookup
// reads one key line and, on a hit, five sum lines with no vector load split across two lines.
// A stored key0 of 0 marks an empty slot; a real key0 is never 0 (it holds the occupancy of the
// quadrant's pawns, and the cache is only used for a quadrant that has one). A lookup with
// key0 == 0 is always a miss, which is still correct.
class Quad4PairCache {
   public:
    // The sums of the pair rows of the quadrant for one perspective. values[0 .. 32) is what is
    // added to the quadrant's low half band, values[32 .. 64) to its high half band (the same
    // layout as one row of the net); psqt is the plain int32 sum of the rows' PSQT values.
    struct alignas(32) Sums {
        std::array<std::int16_t, 2 * kQ4HalfBand> values{};
        std::array<std::int32_t, kNumStacks> psqt{};
    };

    struct alignas(64) Entry {
        std::array<Sums, 2> sums{};  // per perspective: [0] White's, [1] Black's
    };

    explicit Quad4PairCache(std::size_t entries = kDefaultQuad4PairCacheEntries);  // rounded up

    void clear() noexcept;  // forgets every entry; keeps the counters
    void reset_counters() noexcept;

    // Looks the key up (one probe). On a hit it returns the entry and sets `hit`. On a miss the
    // slot is claimed (always replace): its key is stored, and the CALLER must fill both `sums`
    // before the next lookup. The reference is valid until the next find_or_claim() or clear().
    [[nodiscard]] Entry& find_or_claim(std::uint64_t key0, std::uint64_t key1,
                                       bool& hit) noexcept;

    // Hints the CPU to load the key and the sums that find_or_claim() with the same key reads.
    // No other effect: the counters and the contents stay as they are.
    void prefetch(std::uint64_t key0, std::uint64_t key1) const noexcept;

    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::size_t entries() const noexcept { return table_.size(); }

   private:
    [[nodiscard]] std::size_t slot_of(std::uint64_t key0, std::uint64_t key1) const noexcept;

    std::vector<Entry> table_;
    std::vector<std::array<std::uint64_t, 2>> keys_;  // per slot; key0 == 0: empty
    std::size_t mask_ = 0;  // entries - 1 (a power of two)
    std::uint64_t probes_ = 0;
    std::uint64_t hits_ = 0;
};

// As quad4_add_piece_rows_both(pos, net, parts), using `pair_cache` for the pair rows when it is
// not null. Same result with or without the cache.
void quad4_add_piece_rows_both(const Position& pos, const Network& net,
                               std::array<Quad4Part, 2>& parts,
                               Quad4PairCache* pair_cache) noexcept;

// The two wanted parts of an evaluation in one call: parts[index(c)] = the pawn part of
// perspective c from `pawn_cache` plus its piece-dependent rows (quad4_add_piece_rows_both with
// `pair_cache`), so each equals quad4_position_part(pos, c, net). Overwrites `parts`. The same
// probes as two probe() calls and one quad4_add_piece_rows_both call (the counters move alike),
// but every cache entry is prefetched before the first one is read. In a build without Quad-4
// both parts are zero. Requires attacks::initialize().
void quad4_build_parts(const Position& pos, const Network& net, Quad4PawnCache& pawn_cache,
                       Quad4PairCache& pair_cache, std::array<Quad4Part, 2>& parts) noexcept;

// Hints the CPU to load every pawn-cache and pair-cache entry that quad4_build_parts(pos, ...)
// will read, with no other effect. For use right after a move is made, as the transposition
// table is prefetched, so that the loads overlap the work done before the evaluation. Does
// nothing in a build without Quad-4.
void quad4_prefetch(const Position& pos, const Quad4PawnCache& pawn_cache,
                    const Quad4PairCache& pair_cache) noexcept;

}  // namespace mm::nnue
