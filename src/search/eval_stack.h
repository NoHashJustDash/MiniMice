// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "board/position.h"
#include "nnue/accumulator.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#if MINIMICE_NET_PAWN_PAIRS
#include "nnue/pawn_cache.h"
#endif
#if MINIMICE_NET_QUAD4
#include "nnue/architecture.h"
#include "nnue/quad4_features.h"
#include "nnue/quad4_part.h"
#endif
#if MINIMICE_NET_QUAD4B
#include "nnue/quad4b_part.h"
#endif
#include "search/params.h"
#include "search/types.h"

namespace mm::search {

// Number of accumulator entries: the root plus one per ply, plus slack for null moves and the
// singular re-search.
inline constexpr std::size_t kEvalStackSize = static_cast<std::size_t>(kMaxPly) + 4U;

// Per-thread NNUE evaluation stack with lazy incremental accumulators.
//
// Technique: incremental ("efficiently updatable") accumulator updates with lazy evaluation and
// an accumulator refresh cache for king-bucket changes, Chessprogramming wiki ("NNUE",
// "Accumulator Refresh Table").
//
// Entry i of the stack belongs to the position after the i-th move of the current line; entry 0
// is the root. on_make/on_null push an entry that only RECORDS what changed (a MoveDelta); no
// accumulator work happens until evaluate() is called, and a line of moves that never evaluates
// costs nothing. evaluate() brings each perspective of the top entry up to date from the nearest
// valid ancestor by applying the recorded deltas, or rebuilds that perspective from the
// current position through the RefreshCache when a king changed bucket/mirror on the way.
// Validity is tracked per perspective because the two halves of an accumulator are independent.
//
// Drive protocol (Worker::do_move / do_null_move and their undo counterparts are the only
// callers):
//     const Piece moved = pos.piece_at(move.from());   // before make_move
//     pos.make_move(move);
//     eval_stack.on_make(pos, move, moved, pos.last_captured());
//     ... search the child; the child may call eval_stack.evaluate(pos) ...
//     eval_stack.on_unmake();
//     pos.unmake_move(move);
// and for a null move: pos.make_null_move(); eval_stack.on_null(); ... on_unmake();
// pos.unmake_null_move(). Pushes and pops must be strictly nested and mirror the Position.
//
// Not thread-safe; one EvalStack per Worker. Heap-sized (about 1 MiB), so a Worker lives behind
// a unique_ptr.
class EvalStack {
   public:
    EvalStack();

    // Binds the network and kernel set (both must outlive the stack; they are owned by the
    // SharedState). Must be called before reset().
    void set_network(const nnue::Network& net, const nnue::KernelSet& kernels) noexcept;

    // Starts a new search at `root`: empties the stack, resets the RefreshCache and computes
    // entry 0 for both perspectives from `root`.
    void reset(const Position& root);

    // Pushes the entry for a move. `after` is the position right after make_move; `moved` is
    // the piece that stood on move.from() before the move; `captured` is after.last_captured().
    // Cheap: builds a MoveDelta (nnue::make_move_delta) and marks both perspectives invalid.
    void on_make(const Position& after, Move move, Piece moved, Piece captured) noexcept;

    // Pushes the entry for a null move: no features change; its accumulator equals its
    // parent's (implementations may alias or copy lazily).
    void on_null() noexcept;

    // Pops the top entry.
    void on_unmake() noexcept;

    // Raw network evaluation of `pos`, which must be the position of the top entry, from the
    // side to move's point of view (nnue::evaluate_accumulator). The result's score_cp is NOT
    // corrected, scaled or clamped: see Worker::static_eval_of() (search.cpp).
    // Must not be called while the side to move is in check (search never evaluates then).
    [[nodiscard]] nnue::EvalResult evaluate(const Position& pos) noexcept;

    [[nodiscard]] std::size_t depth() const noexcept { return top_; }

    // Pawn-pair inputs: the per-thread pawn-structure cache (technique: pawn-pair inputs with a
    // pawn-structure cache, own design, docs/NET_V2.md). reset() does NOT clear it, because the
    // sums stay valid between searches for the same net; the Worker clears it when the net
    // changes (SharedState::network_generation). All four do nothing / return 0 without pawn
    // pairs. The cache is only probed when the pawn structure or the mirror differs from the
    // part already in the entry's band (see Entry::PawnBand), so the counters count those
    // probes, not evaluations.
    void clear_pawn_cache() noexcept;
    void reset_pawn_cache_counters() noexcept;
    [[nodiscard]] std::uint64_t pawn_cache_probes() const noexcept;
    [[nodiscard]] std::uint64_t pawn_cache_hits() const noexcept;

    // Quad-4 builds also keep a per-thread cache of the piece-pawn pair-row sums of a quadrant.
    // Like the pawn cache it depends only on the net: clear_pawn_cache() clears it and
    // reset_pawn_cache_counters() resets its counters. These two return 0 without Quad-4 or
    // Quad-4b.
    //
    // Quad-4b builds keep the two caches of nnue/quad4b_part.h: the pawn-part cache (the "pawn"
    // functions above act on it) and the quadrant-part cache (the "pair" functions act on it).
    // Both are probed only when an entry's bands are written, i.e. at most once per entry
    // between pushes and never for a null-move entry that takes its parent's bands (see
    // Entry::bands), so the counters count those writes' probes.
    [[nodiscard]] std::uint64_t pair_cache_probes() const noexcept;
    [[nodiscard]] std::uint64_t pair_cache_hits() const noexcept;

   private:
    struct Entry {
        nnue::Accumulator acc;
        nnue::MoveDelta delta;          // what produced this entry (empty for entry 0 / null)
        std::array<bool, 2> valid{};    // acc half of that perspective is up to date
#if MINIMICE_NET_THREATS
        // Threat inputs: per-ply threat accumulator, computed lazily at evaluation from the
        // nearest computed ancestor by diffing the threat feature lists (computed == false on
        // push). Only present in threat builds (it is several KiB per entry).
        nnue::ThreatAccumulator threat;
#endif
#if MINIMICE_NET_PAWN_PAIRS
        // Pawn-pair inputs, the pawn band. The first kPawnBandDim values of `acc.values[p]`
        // carry the piece inputs PLUS the values of one pawn part. `included` says which part
        // (nullptr: none, the band holds piece inputs only) and the identity (both pawn
        // bitboards and the mirror flag) that part belongs to.
        //
        // Invariant, per perspective: whenever valid[p] is true, band(acc.values[p]) ==
        // piece inputs + values(*included) (or piece inputs alone when included == nullptr),
        // and white_pawns / black_pawns / mirror are the identity of *included. `included` is
        // written at the moment valid[p] becomes true (inherited from the entry below when a
        // delta is applied, nullptr after a refresh or reset) and is never read while
        // valid[p] is false, so a value left over from an earlier occupant of the slot is
        // harmless. evaluate() then swaps the part for the one of the evaluated position when
        // the identities differ.
        //
        // Lifetime: `included` never points into the PawnCache (a later probe replaces cache
        // entries). It points at pawn_own of this entry or of an entry below it. pawn_own[p]
        // of entry i is written only inside evaluate() while entry i is the top entry, and the
        // pointer to it can only be held by entries >= i. Entries above i are popped before i
        // is the top again, and a slot reused by on_make() has valid[] reset, so its old
        // `included` is not read. So while any entry holding a pointer to pawn_own of entry i
        // is on the stack, entry i itself is below it and untouched. This also covers an
        // entry made valid only as an intermediate step of a replay: its children can only be
        // derived while it is below them, and it is evaluated (the only time it may write its
        // own pawn_own) after they are gone.
        struct PawnBand {
            const nnue::PawnPart* included = nullptr;
            Bitboard white_pawns = 0;
            Bitboard black_pawns = 0;
            bool mirror = false;
        };
        std::array<PawnBand, 2> pawn{};
        std::array<nnue::PawnPart, 2> pawn_own{};
#endif
#if MINIMICE_NET_QUAD4
        // Quad-4 bands. The two band blocks of `acc.values[p]` carry the piece inputs PLUS
        // entries_[q4_src[p]].q4[p] when q4_in[p] is true, or the piece inputs alone when it is
        // false.
        //
        // Invariant, per perspective: whenever valid[p] is true, the band blocks of
        // acc.values[p] hold exactly that, and q4_src[p] <= the index of this entry. q4_in[p] is
        // cleared by reset() and by every refresh (a refresh writes piece inputs only), and
        // q4_in[p] and q4_src[p] are copied from entry k - 1 when a delta (or a null move) is
        // applied from it, because the delta rewrites the whole half from the parent's and
        // touches piece rows only. Neither is read while q4_in[p] is false. evaluate() swaps the
        // part for the one of the evaluated position, which it builds in this entry's own q4[p],
        // and sets q4_in[p] and q4_src[p] = this entry. So the part is copied once per
        // evaluation, not once per replayed ply.
        //
        // Lifetime: q4[p] of entry i is written only inside evaluate() while entry i is the top
        // entry, and only entries >= i can hold q4_src[p] == i. Entries above i are popped before
        // i is the top again, and a slot reused by on_make() / on_null() has valid[] reset, so
        // its old q4_src is not read. So while an entry refers to entry i's part, entry i is on
        // the stack below it and its part is untouched. When the top entry already refers to its
        // own part (it was evaluated before), that part is of this very position: rebuilding it
        // gives the same values and the bands need no change.
        // Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
        // (docs/QUAD4_SPEC.md).
        std::array<nnue::Quad4Part, 2> q4{};
        std::array<bool, 2> q4_in{};
        std::array<std::size_t, 2> q4_src{};
#endif
#if MINIMICE_NET_QUAD4B
        // Quad-4b bands. The update kernels write only the trunk spans of acc, and the bands are
        // not kept incrementally: evaluate() writes the complete band values of the position
        // over the band slots of both halves (nnue::quad4b_write_bands) unless both bands[] are
        // already true, and then sets both.
        //
        // Invariant, per perspective: whenever bands[p] is true, valid[p] is true and the band
        // slots of acc.values[p] hold exactly the band values of this entry's position for p.
        // bands[] is cleared by reset(), on_make() and on_null() (which also clear valid[]).
        // Nothing rewrites the band slots of a half while its bands[p] is true: a refresh or a
        // null-move copy writes whole halves, but only into a half that is not valid; a delta
        // writes the trunk spans only, and only into the entry above.
        // A null move changes no piece, so its position has its parent's bands: the null-move
        // copy (a whole half, band slots included) sets bands[p] to the parent's bands[p], and a
        // null-move child of an evaluated entry needs no band write at all.
        // Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
        // (docs/QUAD4B_SPEC.md).
        std::array<bool, 2> bands{};
#endif
    };

    // Brings perspective `p` of the top entry up to date (see class comment).
    void ensure_perspective(Color perspective, const Position& pos) noexcept;
#if MINIMICE_NET_PAWN_PAIRS
    // Makes the band of perspective `p` of the top entry hold the pawn part of `pos` (see
    // Entry::PawnBand). Precondition: the half is valid.
    void ensure_pawn_band(Color perspective, const Position& pos) noexcept;
#endif
#if MINIMICE_NET_QUAD4
    // Makes the bands of both perspectives of the top entry hold the Quad-4 part of `pos` (see
    // Entry::q4). Precondition: both halves are valid.
    void ensure_quad4_parts(const Position& pos) noexcept;
#endif
#if MINIMICE_NET_THREATS
    // Brings the threat accumulator of the top entry up to date.
    void ensure_threats(const Position& pos) noexcept;
#endif

    std::vector<Entry> entries_;
    nnue::RefreshCache cache_;
#if MINIMICE_NET_PAWN_PAIRS
    nnue::PawnCache pawn_cache_;
#endif
#if MINIMICE_NET_QUAD4
    nnue::Quad4PawnCache q4_pawn_cache_;
    nnue::Quad4PairCache q4_pair_cache_;  // pair-row sums per quadrant; depends only on the net
#endif
#if MINIMICE_NET_QUAD4B
    nnue::Quad4bPawnCache q4b_pawn_cache_;  // pawn parts; depends only on the net
    nnue::Quad4bQuadCache q4b_quad_cache_;  // quadrant parts; depends only on the net
#endif
    const nnue::Network* net_ = nullptr;
    const nnue::KernelSet* kernels_ = nullptr;
    std::size_t top_ = 0;
};

}  // namespace mm::search
