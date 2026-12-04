// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/accumulator.h"

#include <algorithm>
#include <bit>
#include <cassert>

namespace mm::nnue {
namespace {

void add_psqt(std::array<std::int32_t, kNumStacks>& dst, const std::int32_t* row) noexcept {
    for (std::size_t s = 0; s < kNumStacks; ++s) dst[s] += row[s];
}

void sub_psqt(std::array<std::int32_t, kNumStacks>& dst, const std::int32_t* row) noexcept {
    for (std::size_t s = 0; s < kNumStacks; ++s) dst[s] -= row[s];
}

using PsqtHalf = std::array<std::int32_t, kNumStacks>;

// dst = src + a - r  (quiet move)
void psqt_add_sub(PsqtHalf& dst, const PsqtHalf& src, const std::int32_t* a,
                  const std::int32_t* r) noexcept {
    for (std::size_t s = 0; s < kNumStacks; ++s) dst[s] = src[s] + a[s] - r[s];
}

// dst = src + a - r0 - r1  (capture, en passant)
void psqt_add_sub_sub(PsqtHalf& dst, const PsqtHalf& src, const std::int32_t* a,
                      const std::int32_t* r0, const std::int32_t* r1) noexcept {
    for (std::size_t s = 0; s < kNumStacks; ++s) dst[s] = src[s] + a[s] - r0[s] - r1[s];
}

// dst = src + a0 + a1 - r0 - r1  (castling)
void psqt_add_add_sub_sub(PsqtHalf& dst, const PsqtHalf& src, const std::int32_t* a0,
                          const std::int32_t* a1, const std::int32_t* r0,
                          const std::int32_t* r1) noexcept {
    for (std::size_t s = 0; s < kNumStacks; ++s) {
        dst[s] = src[s] + a0[s] + a1[s] - r0[s] - r1[s];
    }
}

}  // namespace

void RefreshCache::reset(const Network& net) {
    // The whole bias, band slots included. In a kQuad4b build the kernels below never touch the
    // band slots of an entry, so they keep the band biases and every refresh copies them out.
    for (auto& side_entries : entries_) {
        for (auto& entry : side_entries) {
            entry.pieces = {};
            entry.acc = net.ft_bias;
            entry.psqt = {};
        }
    }
    initialized_ = true;
}

void RefreshCache::refresh_perspective(Color perspective, const Position& position,
                                       const Network& net, const KernelSet& kernels,
                                       Accumulator& out) {
    assert(initialized_);
    const Square ksq = position.king_square(perspective);
    const std::size_t p_idx = index(perspective);
    const std::size_t slot = refresh_slot(perspective, ksq);
    Entry& entry = entries_[p_idx][slot];

    std::array<std::size_t, 32> added{};
    std::array<std::size_t, 32> removed{};
    std::size_t n_add = 0;
    std::size_t n_sub = 0;

    for (const Color color : {Color::White, Color::Black}) {
        const std::size_t c_idx = index(color);
        for (std::size_t pt_idx = 0; pt_idx < 6; ++pt_idx) {
            const auto pt = static_cast<PieceType>(pt_idx);
            const Bitboard current = position.pieces(color, pt);
            const Bitboard cached = entry.pieces[c_idx][pt_idx];
            Bitboard to_remove = cached & ~current;
            Bitboard to_add = current & ~cached;
            while (to_remove != 0) {
                const auto sq = static_cast<Square>(std::countr_zero(to_remove));
                to_remove &= to_remove - 1;
                removed[n_sub++] = feature_index(perspective, ksq, color, pt, sq);
            }
            while (to_add != 0) {
                const auto sq = static_cast<Square>(std::countr_zero(to_add));
                to_add &= to_add - 1;
                added[n_add++] = feature_index(perspective, ksq, color, pt, sq);
            }
            entry.pieces[c_idx][pt_idx] = current;
        }
    }

    // Apply the rows with the widest fused kernels first, so the entry is read and written once
    // per two to four rows instead of once per row. int16 sums wrap and int32 PSQT sums do not
    // overflow, so the result does not depend on how the rows are grouped.
    std::int16_t* acc = entry.acc.data();
    std::size_t a = 0;
    std::size_t r = 0;
    while (n_add - a >= 2 && n_sub - r >= 2) {
        kernels.ft_add_add_sub_sub(acc, acc, net.ft_row(added[a]), net.ft_row(added[a + 1]),
                                   net.ft_row(removed[r]), net.ft_row(removed[r + 1]));
        add_psqt(entry.psqt, net.psqt_row(added[a]));
        add_psqt(entry.psqt, net.psqt_row(added[a + 1]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r + 1]));
        a += 2;
        r += 2;
    }
    while (a < n_add && n_sub - r >= 2) {
        kernels.ft_add_sub_sub(acc, acc, net.ft_row(added[a]), net.ft_row(removed[r]),
                               net.ft_row(removed[r + 1]));
        add_psqt(entry.psqt, net.psqt_row(added[a]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r + 1]));
        a += 1;
        r += 2;
    }
    while (a < n_add && r < n_sub) {
        kernels.ft_add_sub(acc, acc, net.ft_row(added[a]), net.ft_row(removed[r]));
        add_psqt(entry.psqt, net.psqt_row(added[a]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r]));
        ++a;
        ++r;
    }
    for (; a < n_add; ++a) {
        kernels.ft_add(acc, acc, net.ft_row(added[a]));
        add_psqt(entry.psqt, net.psqt_row(added[a]));
    }
    for (; r < n_sub; ++r) {
        kernels.ft_sub(acc, acc, net.ft_row(removed[r]));
        sub_psqt(entry.psqt, net.psqt_row(removed[r]));
    }

    out.values[p_idx] = entry.acc;
    out.psqt[p_idx] = entry.psqt;
}

void refresh_from_scratch(const Position& position, const Network& net, const KernelSet& kernels,
                          Accumulator& out) noexcept {
    for (const Color perspective : {Color::White, Color::Black}) {
        const std::size_t p_idx = index(perspective);
        const Square ksq = position.king_square(perspective);
        // Every slot starts at its bias; the piece rows then go into the trunk spans (in a
        // kQuad4b build the band slots keep the band biases).
        out.values[p_idx] = net.ft_bias;
        out.psqt[p_idx] = {};

        for (const Color color : {Color::White, Color::Black}) {
            for (std::size_t pt_idx = 0; pt_idx < 6; ++pt_idx) {
                const auto pt = static_cast<PieceType>(pt_idx);
                Bitboard bb = position.pieces(color, pt);
                while (bb != 0) {
                    const auto sq = static_cast<Square>(std::countr_zero(bb));
                    bb &= bb - 1;
                    const std::size_t feat = feature_index(perspective, ksq, color, pt, sq);
                    kernels.ft_add(out.values[p_idx].data(), out.values[p_idx].data(),
                                   net.ft_row(feat));
                    add_psqt(out.psqt[p_idx], net.psqt_row(feat));
                }
            }
        }
    }
}

// Technique: incremental accumulator updates driven by a recorded move delta (lazy updates),
// Chessprogramming wiki ("NNUE").
MoveDelta make_move_delta(const Position& after, Move move, Piece moved,
                          Piece captured) noexcept {
    MoveDelta delta;
    const Color them = after.side_to_move();
    const Color us = opposite(them);
    const Square from = move.from();
    const Square to = move.to();
    assert(!moved.empty() && moved.color == us);

    const auto add = [&delta](Color color, PieceType type, Square sq) noexcept {
        delta.added[delta.num_added++] = PieceChange{color, type, sq};
    };
    const auto remove = [&delta](Color color, PieceType type, Square sq) noexcept {
        delta.removed[delta.num_removed++] = PieceChange{color, type, sq};
    };

    switch (move.kind()) {
        case MoveKind::Castle: {
            const bool kingside = file_of(to) > file_of(from);
            const int rank = us == Color::White ? 0 : 7;
            const Square king_to = square(kingside ? 6 : 2, rank);
            const Square rook_to = square(kingside ? 5 : 3, rank);
            remove(us, PieceType::King, from);
            remove(us, PieceType::Rook, to);
            add(us, PieceType::King, king_to);
            add(us, PieceType::Rook, rook_to);
            break;
        }
        case MoveKind::EnPassant: {
            const auto cap_sq =
                static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
            remove(us, PieceType::Pawn, from);
            remove(them, PieceType::Pawn, cap_sq);
            add(us, PieceType::Pawn, to);
            break;
        }
        case MoveKind::Promotion: {
            remove(us, PieceType::Pawn, from);
            if (!captured.empty()) remove(them, captured.type, to);
            add(us, move.promotion(), to);
            break;
        }
        case MoveKind::Normal: {
            remove(us, moved.type, from);
            if (!captured.empty()) remove(them, captured.type, to);
            add(us, moved.type, to);
            break;
        }
    }

    delta.king_after[index(Color::White)] = after.king_square(Color::White);
    delta.king_after[index(Color::Black)] = after.king_square(Color::Black);
    if (moved.type == PieceType::King) {
        delta.refresh[index(us)] =
            refresh_slot(us, from) != refresh_slot(us, delta.king_after[index(us)]);
    }
    return delta;
}

void apply_delta_to_perspective(const MoveDelta& delta, Color perspective, const Network& net,
                                const KernelSet& kernels, const Accumulator& prev,
                                Accumulator& next) noexcept {
    const std::size_t p_idx = index(perspective);
    assert(!delta.refresh[p_idx]);
    const Square ksq = delta.king_after[p_idx];

    const auto feature = [&](const PieceChange& change) noexcept {
        return feature_index(perspective, ksq, change.color, change.type, change.sq);
    };

    const std::int16_t* src = prev.values[p_idx].data();
    std::int16_t* dst = next.values[p_idx].data();
    const PsqtHalf& src_psqt = prev.psqt[p_idx];
    PsqtHalf& dst_psqt = next.psqt[p_idx];

    // Technique: one straight-line fused kernel per move shape (every accumulator lane is
    // loaded once and stored once however many rows change), Chessprogramming wiki, "NNUE".
    // make_move_delta only produces these shapes; the row pointers go straight to the kernel.
    if (delta.num_added == 1 && delta.num_removed == 1) {  // quiet move, promotion
        const std::size_t add_feat = feature(delta.added[0]);
        const std::size_t sub_feat = feature(delta.removed[0]);
        kernels.ft_add_sub(dst, src, net.ft_row(add_feat), net.ft_row(sub_feat));
        psqt_add_sub(dst_psqt, src_psqt, net.psqt_row(add_feat), net.psqt_row(sub_feat));
        return;
    }
    if (delta.num_added == 1 && delta.num_removed == 2) {  // capture, en passant
        const std::size_t add_feat = feature(delta.added[0]);
        const std::size_t sub_feat0 = feature(delta.removed[0]);
        const std::size_t sub_feat1 = feature(delta.removed[1]);
        kernels.ft_add_sub_sub(dst, src, net.ft_row(add_feat), net.ft_row(sub_feat0),
                               net.ft_row(sub_feat1));
        psqt_add_sub_sub(dst_psqt, src_psqt, net.psqt_row(add_feat), net.psqt_row(sub_feat0),
                         net.psqt_row(sub_feat1));
        return;
    }
    if (delta.num_added == 2 && delta.num_removed == 2) {  // castling
        const std::size_t add_feat0 = feature(delta.added[0]);
        const std::size_t add_feat1 = feature(delta.added[1]);
        const std::size_t sub_feat0 = feature(delta.removed[0]);
        const std::size_t sub_feat1 = feature(delta.removed[1]);
        kernels.ft_add_add_sub_sub(dst, src, net.ft_row(add_feat0), net.ft_row(add_feat1),
                                   net.ft_row(sub_feat0), net.ft_row(sub_feat1));
        psqt_add_add_sub_sub(dst_psqt, src_psqt, net.psqt_row(add_feat0), net.psqt_row(add_feat1),
                             net.psqt_row(sub_feat0), net.psqt_row(sub_feat1));
        return;
    }
    if (delta.num_added == 0 && delta.num_removed == 0) {  // null move: the half is unchanged
        next.values[p_idx] = prev.values[p_idx];
        dst_psqt = src_psqt;
        return;
    }

    // Any other shape (a hand-built MoveDelta; never produced by make_move_delta): chain the
    // single-row kernels.
    dst_psqt = src_psqt;
    const std::size_t pairs = std::min<std::size_t>(delta.num_added, delta.num_removed);
    for (std::size_t i = 0; i < pairs; ++i) {
        const std::size_t add_feat = feature(delta.added[i]);
        const std::size_t sub_feat = feature(delta.removed[i]);
        kernels.ft_add_sub(dst, src, net.ft_row(add_feat), net.ft_row(sub_feat));
        add_psqt(next.psqt[p_idx], net.psqt_row(add_feat));
        sub_psqt(next.psqt[p_idx], net.psqt_row(sub_feat));
        src = dst;
    }
    for (std::size_t a = pairs; a < delta.num_added; ++a) {
        const std::size_t add_feat = feature(delta.added[a]);
        kernels.ft_add(dst, src, net.ft_row(add_feat));
        add_psqt(next.psqt[p_idx], net.psqt_row(add_feat));
        src = dst;
    }
    for (std::size_t r = pairs; r < delta.num_removed; ++r) {
        const std::size_t sub_feat = feature(delta.removed[r]);
        kernels.ft_sub(dst, src, net.ft_row(sub_feat));
        sub_psqt(next.psqt[p_idx], net.psqt_row(sub_feat));
        src = dst;
    }
}

// ---------------------------------------------------------------------------------------------
// Threat accumulator (kThreatInputs builds). Threat feature f is feature-transformer row
// kNumFeatures + f.
// Technique: threat-input NNUE with a feature-set diff against any earlier position, public
// engine descriptions.
// ---------------------------------------------------------------------------------------------

namespace {

[[nodiscard]] std::size_t threat_row(std::uint16_t feature) noexcept {
    assert(feature < kNumThreatFeatures);
    return kNumFeatures + feature;
}

}  // namespace

void threat_refresh_from_scratch(const Position& pos, const Network& net, const KernelSet& kernels,
                                 ThreatAccumulator& out) noexcept {
    for (const Color perspective : {Color::White, Color::Black}) {
        const std::size_t p_idx = index(perspective);
        compute_threat_features(pos, perspective, out.lists[p_idx]);
        std::int16_t* values = out.values[p_idx].data();
        out.values[p_idx].fill(0);
        out.psqt[p_idx] = {};
        const ThreatFeatureList& list = out.lists[p_idx];
        for (std::size_t i = 0; i < list.size; ++i) {
            const std::size_t row = threat_row(list.idx[i]);
            kernels.ft_add(values, values, net.ft_row(row));
            add_psqt(out.psqt[p_idx], net.psqt_row(row));
        }
    }
    out.computed = true;
}

void threat_update_from(const Position& pos, const Network& net, const KernelSet& kernels,
                        const ThreatAccumulator& ancestor, ThreatAccumulator& out) noexcept {
    assert(ancestor.computed && &ancestor != &out);
    ThreatFeatureList added;
    ThreatFeatureList removed;
    for (const Color perspective : {Color::White, Color::Black}) {
        const std::size_t p_idx = index(perspective);
        compute_threat_features(pos, perspective, out.lists[p_idx]);
        diff_threat_features(ancestor.lists[p_idx], out.lists[p_idx], added, removed);

        const std::int16_t* src = ancestor.values[p_idx].data();
        std::int16_t* dst = out.values[p_idx].data();
        PsqtHalf& psqt = out.psqt[p_idx];
        psqt = ancestor.psqt[p_idx];

        // First operation reads the ancestor, the rest accumulate in place; no change at all
        // is a plain copy. Add/sub pairs run through the fused two-row kernel.
        const std::int16_t* cur = src;
        const std::size_t pairs = std::min(added.size, removed.size);
        for (std::size_t i = 0; i < pairs; ++i) {
            const std::size_t add_row = threat_row(added.idx[i]);
            const std::size_t sub_row = threat_row(removed.idx[i]);
            kernels.ft_add_sub(dst, cur, net.ft_row(add_row), net.ft_row(sub_row));
            add_psqt(psqt, net.psqt_row(add_row));
            sub_psqt(psqt, net.psqt_row(sub_row));
            cur = dst;
        }
        for (std::size_t i = pairs; i < added.size; ++i) {
            const std::size_t add_row = threat_row(added.idx[i]);
            kernels.ft_add(dst, cur, net.ft_row(add_row));
            add_psqt(psqt, net.psqt_row(add_row));
            cur = dst;
        }
        for (std::size_t i = pairs; i < removed.size; ++i) {
            const std::size_t sub_row = threat_row(removed.idx[i]);
            kernels.ft_sub(dst, cur, net.ft_row(sub_row));
            sub_psqt(psqt, net.psqt_row(sub_row));
            cur = dst;
        }
        if (cur == src) out.values[p_idx] = ancestor.values[p_idx];
    }
    out.computed = true;
}

}  // namespace mm::nnue
