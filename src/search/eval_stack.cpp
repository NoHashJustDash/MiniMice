// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/eval_stack.h"

#include <cassert>

namespace mm::search {

EvalStack::EvalStack() : entries_(kEvalStackSize) {}

void EvalStack::set_network(const nnue::Network& net, const nnue::KernelSet& kernels) noexcept {
    net_ = &net;
    kernels_ = &kernels;
}

void EvalStack::reset(const Position& root) {
    assert(net_ != nullptr && kernels_ != nullptr);
    top_ = 0;
    cache_.reset(*net_);
    Entry& entry = entries_[0];
    entry.delta = nnue::MoveDelta{};
    for (const Color perspective : {Color::White, Color::Black}) {
        cache_.refresh_perspective(perspective, root, *net_, *kernels_, entry.acc);
        entry.valid[index(perspective)] = true;
    }
#if MINIMICE_NET_THREATS
    nnue::threat_refresh_from_scratch(root, *net_, *kernels_, entry.threat);
#endif
#if MINIMICE_NET_PAWN_PAIRS
    // A refresh gives piece inputs only: the band of entry 0 holds no pawn part yet. The first
    // evaluate() adds it.
    entry.pawn = {};
#endif
#if MINIMICE_NET_QUAD4
    // Same for the Quad-4 bands: piece inputs only until the first evaluate().
    entry.q4_in = {false, false};
#endif
#if MINIMICE_NET_QUAD4B
    // The refresh left the band biases in the band slots; the first evaluate() writes the bands.
    entry.bands = {false, false};
#endif
}

void EvalStack::on_make(const Position& after, Move move, Piece moved,
                        Piece captured) noexcept {
    assert(top_ + 1 < entries_.size());
    Entry& entry = entries_[++top_];
    entry.delta = nnue::make_move_delta(after, move, moved, captured);
    entry.valid = {false, false};
#if MINIMICE_NET_THREATS
    entry.threat.computed = false;
#endif
#if MINIMICE_NET_PAWN_PAIRS
    // Not read while valid is false; cleared only so that no stale pointer is left around.
    entry.pawn[0].included = nullptr;
    entry.pawn[1].included = nullptr;
#endif
#if MINIMICE_NET_QUAD4B
    entry.bands = {false, false};  // the band slots hold an earlier occupant's bands, if any
#endif
}

void EvalStack::on_null() noexcept {
    assert(top_ + 1 < entries_.size());
    Entry& entry = entries_[++top_];
    entry.delta = nnue::MoveDelta{};
    entry.valid = {false, false};
#if MINIMICE_NET_THREATS
    entry.threat.computed = false;
#endif
#if MINIMICE_NET_PAWN_PAIRS
    entry.pawn[0].included = nullptr;
    entry.pawn[1].included = nullptr;
#endif
#if MINIMICE_NET_QUAD4B
    entry.bands = {false, false};  // set from the parent's when the half is copied
#endif
}

void EvalStack::on_unmake() noexcept {
    assert(top_ > 0);
    --top_;
}

void EvalStack::ensure_perspective(Color perspective, const Position& pos) noexcept {
    const std::size_t p_idx = index(perspective);
    if (entries_[top_].valid[p_idx]) return;

    // Nearest ancestor whose half is up to date (entry 0 is always valid after reset()).
    std::size_t base = top_;
    while (!entries_[base].valid[p_idx]) {
        assert(base > 0);
        --base;
    }

    bool needs_refresh = false;
    for (std::size_t k = base + 1; k <= top_; ++k) {
        if (entries_[k].delta.refresh[p_idx]) {
            needs_refresh = true;
            break;
        }
    }

    if (needs_refresh) {
        // A king changed (bucket, mirror) slot somewhere on the way: the recorded deltas are
        // not applicable, so rebuild this half from the current position via the cache.
#if MINIMICE_NET_QUAD4B
        // The refresh copies a whole half, band slots included: allowed only while the half's
        // bands are not in use (always so here: the half is not valid). They stay not in use.
        assert(!entries_[top_].bands[p_idx]);
#endif
        cache_.refresh_perspective(perspective, pos, *net_, *kernels_, entries_[top_].acc);
        entries_[top_].valid[p_idx] = true;
#if MINIMICE_NET_PAWN_PAIRS
        // The refresh wrote piece inputs only: no pawn part is in the band.
        entries_[top_].pawn[p_idx] = Entry::PawnBand{};
#endif
#if MINIMICE_NET_QUAD4
        // The refresh wrote piece inputs only: no Quad-4 part is in the bands.
        entries_[top_].q4_in[p_idx] = false;
#endif
        return;
    }

    for (std::size_t k = base + 1; k <= top_; ++k) {
#if MINIMICE_NET_QUAD4B
        // A null move copies the whole half, band slots included (a delta writes the trunk
        // spans only): entry k's bands must not be in use (always so: its half is not valid).
        assert(!entries_[k].bands[p_idx]);
#endif
        nnue::apply_delta_to_perspective(entries_[k].delta, perspective, *net_, *kernels_,
                                         entries_[k - 1].acc, entries_[k].acc);
        entries_[k].valid[p_idx] = true;
#if MINIMICE_NET_QUAD4B
        // A delta without changes (a null move) copied the whole half, band slots included, and
        // a null move leaves every piece where it is: entry k has exactly the bands of entry
        // k - 1 (valid here: the base, or made valid one step earlier in this loop).
        const nnue::MoveDelta& delta = entries_[k].delta;
        if (delta.num_added == 0 && delta.num_removed == 0) {
            entries_[k].bands[p_idx] = entries_[k - 1].bands[p_idx];
        }
#endif
#if MINIMICE_NET_PAWN_PAIRS
        // The delta changes piece rows only (a null move copies the half), so the band of
        // entry k still contains exactly the part that entry k - 1 had in it. Entry k - 1 is
        // valid here: it is the base, or was made valid one step earlier in this loop.
        entries_[k].pawn[p_idx] = entries_[k - 1].pawn[p_idx];
#endif
#if MINIMICE_NET_QUAD4
        // The delta (or null move) rewrote the half from the parent's and changed piece rows
        // only, so the bands of entry k hold what entry k - 1 had in them: the same part, which
        // stays where it is (see Entry::q4).
        entries_[k].q4_in[p_idx] = entries_[k - 1].q4_in[p_idx];
        entries_[k].q4_src[p_idx] = entries_[k - 1].q4_src[p_idx];
#endif
    }
}

#if MINIMICE_NET_QUAD4
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
void EvalStack::ensure_quad4_parts(const Position& pos) noexcept {
    Entry& top = entries_[top_];
    assert(top.valid[0] && top.valid[1]);

    // A perspective whose bands already hold this entry's own part was evaluated before at this
    // entry, i.e. for this very position (the children's updates write only the entries above).
    // When both do, there is nothing to do.
    const std::array<bool, 2> own = {top.q4_in[0] && top.q4_src[0] == top_,
                                     top.q4_in[1] && top.q4_src[1] == top_};
    if (own[0] && own[1]) return;

    // The wanted parts: the cached pawn part plus the piece rows, built straight into this
    // entry's q4 by one call that prefetches every cache entry before it reads the first. The
    // parts being replaced belong to entries below this one (q4_src < top_ when not own), so
    // this does not overwrite them. An own part is rebuilt with the same values (the parts are a
    // function of the position alone), so its bands are left as they are.
    nnue::quad4_build_parts(pos, *net_, q4_pawn_cache_, q4_pair_cache_, top.q4);

    // Swap each wanted part into the bands: add it, and remove the part that is in them (if any).
    for (std::size_t p_idx = 0; p_idx < 2; ++p_idx) {
        if (own[p_idx]) continue;
        std::int16_t* half = top.acc.values[p_idx].data();
        if (top.q4_in[p_idx]) {
            assert(top.q4_src[p_idx] < top_);
            nnue::quad4_band_add_sub(half, top.q4[p_idx], entries_[top.q4_src[p_idx]].q4[p_idx]);
        } else {
            nnue::quad4_band_add(half, top.q4[p_idx]);
        }
        top.q4_in[p_idx] = true;
        top.q4_src[p_idx] = top_;
    }
}
#endif

#if MINIMICE_NET_THREATS
// Technique: threat accumulator rebuilt from the nearest computed ancestor by diffing the two
// feature lists, so the plies in between need not be replayed (public engine descriptions of
// threat inputs).
void EvalStack::ensure_threats(const Position& pos) noexcept {
    Entry& top = entries_[top_];
    if (top.threat.computed) return;

    std::size_t base = top_;
    while (base > 0) {
        --base;
        if (entries_[base].threat.computed) {
            nnue::threat_update_from(pos, *net_, *kernels_, entries_[base].threat, top.threat);
            return;
        }
    }
    nnue::threat_refresh_from_scratch(pos, *net_, *kernels_, top.threat);
}
#endif

#if MINIMICE_NET_PAWN_PAIRS
// Technique: pawn-pair inputs with a pawn-structure cache, own design (docs/NET_V2.md).
void EvalStack::ensure_pawn_band(Color perspective, const Position& pos) noexcept {
    const std::size_t p_idx = index(perspective);
    Entry& top = entries_[top_];
    Entry::PawnBand& band = top.pawn[p_idx];
    assert(top.valid[p_idx]);

    const Bitboard white_pawns = pos.pieces(Color::White, PieceType::Pawn);
    const Bitboard black_pawns = pos.pieces(Color::Black, PieceType::Pawn);
    const bool mirror = nnue::king_needs_mirror(perspective, pos.king_square(perspective));

    // The band already holds the part of exactly this pawn structure and mirror (no pawn moved
    // or was captured since, and the king stayed on its half): nothing to do.
    if (band.included != nullptr && band.white_pawns == white_pawns &&
        band.black_pawns == black_pawns && band.mirror == mirror) {
        return;
    }

    // Fetch the wanted part. The cache reference is valid only until the next probe for this
    // perspective, so it is used and copied at once and never stored.
    // On a cache miss the part can be built from the one already in the band, when that one is
    // for the same mirror: only the rows of the pairs that changed are added and removed.
    nnue::PawnPartBase base;
    if (band.included != nullptr && band.mirror == mirror) {
        base.part = band.included;
        base.white_pawns = band.white_pawns;
        base.black_pawns = band.black_pawns;
    }
    const nnue::PawnPart& wanted = pawn_cache_.probe(white_pawns, black_pawns, perspective, mirror,
                                                     *net_, *kernels_, base);

    // Swap the parts in the band: add the wanted one, remove the old one (if any). The old part
    // is read here, before pawn_own is overwritten below.
    std::int16_t* values = top.acc.values[p_idx].data();
    if (band.included != nullptr) {
        nnue::pawn_band_add_sub(values, wanted.values.data(), band.included->values.data());
    } else {
        nnue::pawn_band_add(values, wanted.values.data());
    }

    // Keep a copy that this entry owns (see Entry::PawnBand for why its storage is stable).
    top.pawn_own[p_idx] = wanted;
    band.included = &top.pawn_own[p_idx];
    band.white_pawns = white_pawns;
    band.black_pawns = black_pawns;
    band.mirror = mirror;
}
#endif

void EvalStack::clear_pawn_cache() noexcept {
#if MINIMICE_NET_PAWN_PAIRS
    pawn_cache_.clear();
#endif
#if MINIMICE_NET_QUAD4
    q4_pawn_cache_.clear();
    q4_pair_cache_.clear();  // like the pawn cache, its sums depend only on the net
#endif
#if MINIMICE_NET_QUAD4B
    q4b_pawn_cache_.clear();
    q4b_quad_cache_.clear();  // like the pawn cache, its sums depend only on the net
#endif
}

void EvalStack::reset_pawn_cache_counters() noexcept {
#if MINIMICE_NET_PAWN_PAIRS
    pawn_cache_.reset_counters();
#endif
#if MINIMICE_NET_QUAD4
    q4_pawn_cache_.reset_counters();
    q4_pair_cache_.reset_counters();
#endif
#if MINIMICE_NET_QUAD4B
    q4b_pawn_cache_.reset_counters();
    q4b_quad_cache_.reset_counters();
#endif
}

std::uint64_t EvalStack::pair_cache_probes() const noexcept {
#if MINIMICE_NET_QUAD4
    return q4_pair_cache_.probes();
#elif MINIMICE_NET_QUAD4B
    return q4b_quad_cache_.probes();
#else
    return 0;
#endif
}

std::uint64_t EvalStack::pair_cache_hits() const noexcept {
#if MINIMICE_NET_QUAD4
    return q4_pair_cache_.hits();
#elif MINIMICE_NET_QUAD4B
    return q4b_quad_cache_.hits();
#else
    return 0;
#endif
}

std::uint64_t EvalStack::pawn_cache_probes() const noexcept {
#if MINIMICE_NET_PAWN_PAIRS
    return pawn_cache_.probes();
#elif MINIMICE_NET_QUAD4
    return q4_pawn_cache_.probes();
#elif MINIMICE_NET_QUAD4B
    return q4b_pawn_cache_.probes();
#else
    return 0;
#endif
}

std::uint64_t EvalStack::pawn_cache_hits() const noexcept {
#if MINIMICE_NET_PAWN_PAIRS
    return pawn_cache_.hits();
#elif MINIMICE_NET_QUAD4
    return q4_pawn_cache_.hits();
#elif MINIMICE_NET_QUAD4B
    return q4b_pawn_cache_.hits();
#else
    return 0;
#endif
}

nnue::EvalResult EvalStack::evaluate(const Position& pos) noexcept {
    assert(net_ != nullptr && kernels_ != nullptr);
#if MINIMICE_NET_QUAD4B
    // When the bands will be written below, the two pawn-cache entries that write reads are
    // requested now, so that their loads overlap the trunk updates instead of following them.
    // A hint only: nothing is read or changed.
    if (!entries_[top_].bands[0] || !entries_[top_].bands[1]) {
        const Bitboard white_pawns = pos.pieces(Color::White, PieceType::Pawn);
        const Bitboard black_pawns = pos.pieces(Color::Black, PieceType::Pawn);
        for (const Color perspective : {Color::White, Color::Black}) {
            q4b_pawn_cache_.prefetch(white_pawns, black_pawns, perspective,
                                     nnue::king_needs_mirror(perspective,
                                                             pos.king_square(perspective)));
        }
    }
#endif
    ensure_perspective(Color::White, pos);
    ensure_perspective(Color::Black, pos);
#if MINIMICE_NET_QUAD4B
    // Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
    // (docs/QUAD4B_SPEC.md). Both halves are valid now (their trunks are up to date);
    // their band slots are written once per entry, after which a repeated evaluation of the same
    // entry (the parent again after a child, a re-search) reuses them as they are. A null-move
    // entry whose halves were copied from an entry with bands has them already (Entry::bands).
    Entry& top = entries_[top_];
    if (!top.bands[0] || !top.bands[1]) {
        nnue::quad4b_write_bands(pos, *net_, q4b_pawn_cache_, q4b_quad_cache_,
                                 top.acc.values[index(Color::White)].data(),
                                 top.acc.values[index(Color::Black)].data());
        top.bands = {true, true};
    }
    return nnue::evaluate_accumulator_quad4b(pos, top.acc, *net_, *kernels_);
#elif MINIMICE_NET_QUAD4
    ensure_quad4_parts(pos);
    // Both parts are now in the bands of acc; the evaluator adds only their PSQT sums.
    return nnue::evaluate_accumulator_quad4(pos, entries_[top_].acc, entries_[top_].q4[0],
                                            entries_[top_].q4[1], *net_, *kernels_);
#elif MINIMICE_NET_PAWN_PAIRS
    ensure_pawn_band(Color::White, pos);
    ensure_pawn_band(Color::Black, pos);
    const nnue::ThreatAccumulator* threat = nullptr;
#if MINIMICE_NET_THREATS
    ensure_threats(pos);
    threat = &entries_[top_].threat;
#endif
    // Both parts are now non-null and already added into the bands of acc.
    assert(entries_[top_].pawn[0].included != nullptr &&
           entries_[top_].pawn[1].included != nullptr);
    return nnue::evaluate_accumulator(
        pos, entries_[top_].acc, threat,
        {entries_[top_].pawn[0].included, entries_[top_].pawn[1].included}, *net_, *kernels_);
#elif MINIMICE_NET_THREATS
    ensure_threats(pos);
    return nnue::evaluate_accumulator(pos, entries_[top_].acc, &entries_[top_].threat, *net_,
                                      *kernels_);
#else
    return nnue::evaluate_accumulator(pos, entries_[top_].acc, *net_, *kernels_);
#endif
}

}  // namespace mm::search
