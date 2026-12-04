// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "board/position.h"
#include "nnue/architecture.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "nnue/threat_features.h"

namespace mm::nnue {

// Quad-4b builds (kQuad4b): the feature rows feed the trunk spans of kFtSpans only. Every function
// below that builds a half from the position (refresh_from_scratch, RefreshCache) leaves the band
// biases (ft_bias) in its band slots; the incremental apply_delta_to_perspective does not touch
// them (see there). The complete band values are written over the band slots at evaluation
// (quad4b_write_bands, or the reference in the evaluator), so nothing ever reads band slots that
// were left alone.
struct alignas(64) Accumulator {
    alignas(64) std::array<std::array<std::int16_t, kFtDim>, 2> values{};
    alignas(64) std::array<std::array<std::int32_t, kNumStacks>, 2> psqt{};
};

// ---------------------------------------------------------------------------------------------
// Threat accumulator (kThreatInputs builds). A separate, bias-free sum of the feature rows of
// the threat features of one position, per perspective, kept next to the piece accumulator. It
// is never touched by the piece-feature updates below: it is brought up to date from ANY
// earlier threat accumulator by diffing the two sorted feature lists (no intermediate
// positions are needed), or built from zero. `lists` holds the lists it was built from.
// The feature-transformer output is piece accumulator + threat accumulator (int16, wrapping
// add, identical in every kernel set); the PSQT shortcut is piece psqt + threat psqt.
// ---------------------------------------------------------------------------------------------
struct alignas(64) ThreatAccumulator {
    alignas(64) std::array<std::array<std::int16_t, kFtDim>, 2> values{};
    alignas(64) std::array<std::array<std::int32_t, kNumStacks>, 2> psqt{};
    std::array<ThreatFeatureList, 2> lists{};
    bool computed = false;
};

// Builds `out` for `pos` from scratch (sets computed).
void threat_refresh_from_scratch(const Position& pos, const Network& net, const KernelSet& kernels,
                                 ThreatAccumulator& out) noexcept;

// Builds `out` for `pos` from `ancestor` (computed; may be any earlier position's threat
// accumulator; may not alias `out`) by applying the difference of the feature lists.
void threat_update_from(const Position& pos, const Network& net, const KernelSet& kernels,
                        const ThreatAccumulator& ancestor, ThreatAccumulator& out) noexcept;

// Technique: accumulator refresh cache (Finny table), Chessprogramming wiki.
// Caches the last board state seen in each (king_bucket, mirror) slot per perspective
// so king bucket transitions only apply changed pieces rather than rebuilding from scratch.
class RefreshCache {
   public:
    void reset(const Network& net);

    void refresh_perspective(Color perspective, const Position& position, const Network& net,
                             const KernelSet& kernels, Accumulator& out);

   private:
    struct Entry {
        std::array<std::array<Bitboard, 6>, 2> pieces{};
        alignas(64) std::array<std::int16_t, kFtDim> acc{};
        alignas(64) std::array<std::int32_t, kNumStacks> psqt{};
    };

    std::array<std::array<Entry, kNumRefreshSlots>, 2> entries_{};
    bool initialized_ = false;
};

// Computes an accumulator from scratch (used for validation and root setup).
void refresh_from_scratch(const Position& position, const Network& net, const KernelSet& kernels,
                          Accumulator& out) noexcept;

// ---------------------------------------------------------------------------------------------
// Search-side incremental updates (lazy accumulators).
//
// The search cannot hold the position before and after a move at the same time, and its
// accumulators are computed lazily (only when a node actually evaluates), so a single move may
// have to be applied several plies after it was made. MoveDelta records everything needed to
// apply one move to an accumulator without any Position: which (colour, type, square) pieces
// appeared and disappeared, where both kings stand afterwards, and which perspectives need a
// refresh because their king changed (bucket, mirror) slot.
// ---------------------------------------------------------------------------------------------

struct PieceChange {
    Color color = Color::White;
    PieceType type = PieceType::None;
    Square sq = kNoSquare;
};

struct MoveDelta {
    // At most two pieces appear (castling: king + rook) and at most two disappear
    // (capture, en passant, castling).
    std::array<PieceChange, 2> added{};
    std::array<PieceChange, 2> removed{};
    std::uint8_t num_added = 0;
    std::uint8_t num_removed = 0;
    // King square of each colour AFTER the move, indexed by Color.
    std::array<Square, 2> king_after{kNoSquare, kNoSquare};
    // refresh[p] is true when the perspective-p king moved to a different (bucket, mirror)
    // slot, so the incremental delta is invalid for that perspective and the accumulator half
    // must be rebuilt from the position (through the RefreshCache).
    std::array<bool, 2> refresh{false, false};
};

// Builds the delta of `move`. `after` is the position immediately after make_move; `moved` is
// the piece that stood on move.from() before the move (the pawn for a promotion, the king for
// castling); `captured` is after.last_captured() (the removed pawn for en passant, empty
// otherwise). Pure function of its arguments; no accumulator is touched.
[[nodiscard]] MoveDelta make_move_delta(const Position& after, Move move, Piece moved,
                                        Piece captured) noexcept;

// Applies `delta` to ONE perspective: next.values[p] / next.psqt[p] become prev.values[p] /
// prev.psqt[p] plus the delta (prev and next may not alias). The other half of `next` is not
// touched, which lets the caller keep per-perspective validity. Precondition:
// !delta.refresh[index(perspective)]. A MoveDelta with no changes (a null move) copies the half.
// The shapes make_move_delta produces (1 add + 1 sub, 1 add + 2 subs, 2 adds + 2 subs) each run
// one fused kernel (KernelSet::ft_add_sub, ft_add_sub_sub, ft_add_add_sub_sub) that reads the
// source half once and writes the destination half once.
// kQuad4b builds: the kernels write the trunk spans only, so the band slots of next.values[p]
// keep whatever they held (a null move copies the whole half, band slots included). The search
// overwrites them at evaluation.
void apply_delta_to_perspective(const MoveDelta& delta, Color perspective, const Network& net,
                                const KernelSet& kernels, const Accumulator& prev,
                                Accumulator& next) noexcept;

}  // namespace mm::nnue
