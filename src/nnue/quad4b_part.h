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
#include "nnue/quad4b_features.h"

namespace mm::nnue {

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// Band layout used by every array of 256 values below ("band-block order"): values[0 .. 128) is
// the low band block (accumulator values kQ4BandLo .. kQ4BandLo + 127): quadrant q owns
// values[32q .. 32q + 32), fed by weights 0..31 of each of its rows; values[128 .. 256) is the
// high band block (accumulator values kQ4BandHi ..): quadrant q owns values[128 + 32q ..
// 128 + 32q + 32), fed by weights 32..63. Every sum is int16 with wrapping (int8 weights sign-
// extended); the order of the rows never matters.
using Quad4bBand = std::array<std::int16_t, 2 * kQ4BandBlock>;

// The sum of the band rows of `rows` (once per occurrence), added to `band`. Requires a kQuad4b
// build (reads Network::q4b_weights; does nothing otherwise).
void quad4b_add_rows(const Quad4bRows& rows, const Network& net, Quad4bBand& band) noexcept;

// REFERENCE: the complete band values of `pos` for `perspective`: the band biases (ft_bias at the
// band slots) plus every band row (quad4b_rows). Any cached way of writing the bands must give
// exactly these values.
[[nodiscard]] Quad4bBand quad4b_band_reference(const Position& pos, Color perspective,
                                               const Network& net) noexcept;

inline constexpr std::size_t kDefaultQuad4bPawnCacheEntries = 4096;

// Per-thread cache of pawn parts: the band biases (ft_bias at the band slots) plus the sum of
// the pawn rows (quad4b_pawn_rows), in band-block order. In a build without Quad-4b a part is
// all zero. An entry is identified exactly by (white pawns, black pawns, perspective, mirror); a
// hash of the identity only picks the slot. One half of the table per perspective. Always
// replace. The contents depend only on the net: the owner must clear() when the net changes.
//
// Layout: the parts (512 bytes, eight whole cache lines each) in one table and the identities
// (16 bytes each) in a separate, small one. The identity of a slot: word 0 = White's pawns on
// ranks 2..7 | mirror << 1 | 1, word 1 = Black's pawns on ranks 2..7; the perspective is the
// half of the table. Rank 1 holds no pawn, so bits 0 and 1 are free; bit 0 is set in every used
// slot, and a stored word 0 of 0 is an empty slot. Pawns on ranks 1 and 8 do not change a part
// (quad4b_pawn_rows ignores them), so leaving them out of the identity is exact.
class Quad4bPawnCache {
   public:
    explicit Quad4bPawnCache(std::size_t entries = kDefaultQuad4bPawnCacheEntries);  // up to 2^n

    void clear() noexcept;  // forgets every entry; keeps the counters
    void reset_counters() noexcept;

    // The pawn part for this identity, computed and stored on a miss. The reference is valid
    // until the next probe() for the same perspective, or clear().
    [[nodiscard]] const Quad4bBand& probe(Bitboard white_pawns, Bitboard black_pawns,
                                          Color perspective, bool mirror,
                                          const Network& net) noexcept;
    // Hints the CPU to load the entry probe() with the same identity reads; no other effect.
    void prefetch(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                  bool mirror) const noexcept;

    // The same two operations with the slot computed once by the caller: `slot` must be
    // slot_of() of the same identity.
    [[nodiscard]] std::size_t slot_of(Bitboard white_pawns, Bitboard black_pawns,
                                      Color perspective, bool mirror) const noexcept;
    void prefetch_slot(std::size_t slot) const noexcept;
    [[nodiscard]] const Quad4bBand& probe_at(std::size_t slot, Bitboard white_pawns,
                                             Bitboard black_pawns, Color perspective, bool mirror,
                                             const Network& net) noexcept;

    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::size_t entries() const noexcept { return parts_.size(); }

   private:
    struct alignas(64) Part {
        Quad4bBand values{};
    };
    static_assert(sizeof(Part) == 512, "a pawn part is eight whole cache lines");

    std::vector<Part> parts_;
    std::vector<std::array<std::uint64_t, 2>> keys_;  // per slot; word 0 == 0: empty
    std::size_t half_mask_ = 0;  // entries per perspective half, minus one
    std::uint64_t probes_ = 0;
    std::uint64_t hits_ = 0;
};

inline constexpr std::size_t kDefaultQuad4bQuadCacheEntries = 8192;

// Per-thread cache of quadrant parts: for one real quadrant, the sums of its piece rows other
// than pawns, its freedom rows and its pair rows (quad4b_piece_rows restricted to that
// quadrant), for both perspectives. Identified EXACTLY by the key below; a hash only picks the
// slot. Always replace. Depends only on the net: the owner must clear() when the net changes.
//
// Layout: the sums (256 bytes, four whole cache lines each) in one table and the keys (16 bytes
// each) in a separate, small one.
//
// Key, two 64-bit words, made of 32-bit halves that each hold two of the quadrant's 16-square
// sets (both colours together unless named), one set in the low nibble of each of four bytes and
// the other in the high nibble (the quadrant's four squares of a rank fill one nibble, the
// lowest rank in the lowest byte): word 0 = (pawns, knights) | (bishops, rooks) << 32; word 1 =
// (queens, kings) | (White's pieces, flags) << 32, where the flags fill the high nibbles left
// free by White's pieces: real quadrant << 4 | White's mirror flag << 6 | Black's mirror flag
// << 7 | 1 << 12. So bit 44 of word 1 is set in every real key; a slot whose stored word 1 is 0
// is empty.
class Quad4bQuadCache {
   public:
    // The quadrant's sums for one perspective: values[0 .. 32) go to its low half band,
    // values[32 .. 64) to its high half band (the layout of one band row).
    struct alignas(64) Sums {
        std::array<std::int16_t, kQ4BandDim> values{};
    };
    struct alignas(64) Entry {
        std::array<Sums, 2> sums{};  // [0] White's perspective, [1] Black's
    };

    explicit Quad4bQuadCache(std::size_t entries = kDefaultQuad4bQuadCacheEntries);  // rounded up

    void clear() noexcept;  // forgets every entry; keeps the counters
    void reset_counters() noexcept;

    // One probe. On a hit returns the entry and sets `hit`. On a miss the slot is claimed (its
    // key is stored) and the CALLER must fill both `sums` before the next lookup. The reference
    // is valid until the next find_or_claim() or clear().
    [[nodiscard]] Entry& find_or_claim(std::uint64_t key0, std::uint64_t key1, bool& hit) noexcept;
    void prefetch(std::uint64_t key0, std::uint64_t key1) const noexcept;

    // The same two operations with the slot computed once by the caller: `slot` must be
    // slot_of() of the same key.
    [[nodiscard]] std::size_t slot_of(std::uint64_t key0, std::uint64_t key1) const noexcept;
    void prefetch_slot(std::size_t slot) const noexcept;
    [[nodiscard]] Entry& find_or_claim_at(std::size_t slot, std::uint64_t key0, std::uint64_t key1,
                                          bool& hit) noexcept;

    [[nodiscard]] std::uint64_t probes() const noexcept { return probes_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] std::size_t entries() const noexcept { return table_.size(); }

   private:
    static_assert(sizeof(Entry) == 256, "a quadrant entry is four whole cache lines");

    std::vector<Entry> table_;
    std::vector<std::array<std::uint64_t, 2>> keys_;  // per slot; word 1 == 0: empty
    std::size_t mask_ = 0;
    std::uint64_t probes_ = 0;
    std::uint64_t hits_ = 0;
};

// THE SEARCH PATH. Writes the complete band values of `pos` into the band slots of both
// accumulator halves (`white_half` = Accumulator::values[White].data(), `black_half` likewise;
// each points at kFtDim values): for each perspective and quadrant, the pawn part with the band
// biases (from `pawn_cache`) plus, when the real quadrant holds a piece other than a pawn, the
// quadrant part (from `quad_cache`). Overwrites the band slots, touches nothing else. The
// result equals quad4b_band_reference for both perspectives, bit for bit. Every cache entry is
// prefetched before the first is read. Requires a kQuad4b build (does nothing otherwise) and
// attacks::initialize().
void quad4b_write_bands(const Position& pos, const Network& net, Quad4bPawnCache& pawn_cache,
                        Quad4bQuadCache& quad_cache, std::int16_t* white_half,
                        std::int16_t* black_half) noexcept;

}  // namespace mm::nnue
