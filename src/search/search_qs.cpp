// SPDX-License-Identifier: AGPL-3.0-or-later
#include <algorithm>
#include <cstddef>

#include "board/movegen.h"
#include "board/see.h"
#include "search/cuckoo.h"
#include "search/params.h"
#include "search/search.h"
#include "search/search_helpers.h"

// Quiescence search: Worker::qsearch<NT>, following Reckless 0.9.0.
namespace mm::search {

// Technique: quiescence search with stand-pat, SEE pruning, move-count and futility pruning,
// evasions in check, softened fail-high scores and a "reverse qsearch" (a depth-1 main search
// when the TT move is quiet), as in Reckless 0.9.0.
template <NodeType NT>
Score Worker::qsearch(Stack* ss, Score alpha, Score beta) {
    static_assert(NT != NodeType::Root, "quiescence search is never a root node");
    constexpr bool kPv = NT == NodeType::PV;

    const SearchParams& p = params();
    Position& pos = pos_;
    const int ply = ss->ply;

    ss->best_move = Move::none();
    ss->reduction = 0;
    ss->move_count = 0;
    if constexpr (kPv) pv_lines_[static_cast<std::size_t>(ply)].length = 0;

    if (stop_requested()) return kScoreZero;
    count_stat(&SearchStats::qs_nodes);
    sel_depth_ = std::max(sel_depth_, ply);

    const bool in_check = pos.in_check();
    ss->in_check = in_check;

    Score draw = kScoreZero;
    if (is_rule_draw(pos, ply, nodes(), draw)) return draw;
    if (ply >= kMaxPly) {
        if (in_check) return draw_value(nodes());
        ss->keys = compute_position_keys(pos);
        const Score limit_raw = evaluate_raw(pos);
        return static_eval_of(ss, limit_raw, correction_value_of(ss));
    }

    // Technique: upcoming repetition detection with a cuckoo table, see cuckoo.h.
    if (!in_check && alpha < kScoreDraw && pos.halfmove_clock() >= 3 &&
        cuckoo::has_upcoming_repetition(pos, ply)) {
        alpha = draw_value(nodes());
        if (alpha >= beta) return alpha;
    }

    const TtProbe tt = shared_.tt.probe(pos.key(), ply, pos.halfmove_clock());
    Move tt_move = Move::none();
    if (tt.hit && tt.move != Move::none() && is_pseudo_legal(pos, tt.move)) tt_move = tt.move;
    ss->tt_move = tt_move;
    ss->tt_pv = kPv || (tt.hit && tt.pv);

    // Technique: transposition table cutoff in quiescence (PV nodes too unless the score is
    // decisive), as in Reckless 0.9.0.
    if (tt.hit && tt.score != kScoreNone && pos.halfmove_clock() < p.ttcut_rule50_max &&
        (tt.bound == Bound::Exact || (tt.bound == Bound::Lower && tt.score >= beta) ||
         (tt.bound == Bound::Upper && tt.score <= alpha)) &&
        !(kPv && is_decisive(tt.score))) {
        count_stat(&SearchStats::qs_tt_cutoffs);
        return tt.score;
    }

    // Technique: reverse qsearch, a depth-1 main search at a non-PV node whose TT move is quiet
    // and whose bound is not a pure upper bound (never nested), as in Reckless 0.9.0 (written
    // from a prose description).
    if constexpr (!kPv) {
        if (!reverse_qsearch_ && tt.hit && tt_move != Move::none() && !is_noisy(pos, tt_move) &&
            tt.bound != Bound::Upper) {
            reverse_qsearch_ = true;
            const Score reverse_score = search<NodeType::NonPV>(ss, alpha, beta, 1, true);
            reverse_qsearch_ = false;
            return reverse_score;
        }
    }

    // The keys are needed from here on (correction, move ordering); the TT cutoff and the reverse
    // qsearch (which sets its own) return before. A node that returns early searches no child, so
    // nothing reads its entry's keys or threats.
    ss->keys = node_position_keys(pos, ss);

    Score best_score = -kScoreInfinite;
    if (in_check) {
        ss->raw_eval = kScoreNone;
        ss->static_eval = kScoreNone;
    } else {
        Score raw = kScoreNone;
        if (tt.hit && tt.eval != kScoreNone) {
            raw = tt.eval;
        } else if (p.o2s_null_eval != 0 && (ss - 1)->current_move == Move::null() &&
                   (ss - 1)->raw_eval != kScoreNone) {
            // The null-move child's evaluation from its parent's, as in search() (o2s_null_eval).
            raw = null_move_child_raw_eval(ss, p.o2s_null_eval_tempo);
        } else {
            raw = evaluate_raw(pos);
        }
        ss->raw_eval = raw;
        ss->static_eval = static_eval_of(ss, raw, correction_value_of(ss));
        best_score = ss->static_eval;
        if (tt.hit && tt.score != kScoreNone && !(kPv && is_decisive(tt.score)) &&
            (tt.bound == Bound::Exact || (tt.bound == Bound::Lower && tt.score > best_score) ||
             (tt.bound == Bound::Upper && tt.score < best_score))) {
            best_score = tt.score;
        }

        // Technique: stand pat with a softened fail high, as in Reckless 0.9.0 (written from a
        // prose description).
        if (best_score >= beta) {
            Score returned = best_score;
            if (!is_decisive(best_score) && !is_decisive(beta)) {
                returned = beta + (best_score - beta) / p.qs_standpat_div;
            }
            if (!tt.hit) {
                tt.writer.save(pos.key(), returned, ply, ss->tt_pv, Bound::Lower, kDepthQs,
                               Move::none(), ss->raw_eval, false);
            }
            count_stat(&SearchStats::qs_stand_pat_cutoffs);
            return returned;
        }
        alpha = std::max(alpha, best_score);
    }

    // The threats are read only by the move loop, so a stand-pat cutoff skips them. The picker
    // takes the threat classes, so it does not compute them again when it scores evasions.
    const Threats node_threats = compute_threats(pos, opposite(pos.side_to_move()));
    ss->threats = node_threats.all;
    MovePicker picker(pos, arena_, tt_move, *history_, cont_refs(ss), ss->keys.pawn, node_threats);
    const Square recapture = recapture_square(pos, ss);
    Move best_move = Move::none();
    int move_count = 0;

    for (;;) {
        // Quiets (evasions that do not capture) only while in check and still losing.
        const bool skip_quiets = !(in_check && is_loss(best_score));
        const Move move = picker.next_move(skip_quiets);
        if (move == Move::none()) break;
        if (!is_legal(pos, move)) continue;
        ++move_count;
        ss->move_count = move_count;

        if (!is_loss(best_score)) {
            const bool is_recapture = move.to() == recapture;
            // Technique: quiescence move-count cut-off, as in Reckless 0.9.0 (written from a
            // prose description).
            if constexpr (!kPv) {
                if (move_count >= p.qs_mc_limit && !is_recapture && !is_direct_check(pos, move)) {
                    break;
                }
            }
            // Technique: quiescence futility pruning of captures that cannot reach alpha, as in
            // Reckless 0.9.0.
            if (!in_check && !is_recapture &&
                best_score + p.qs_fut_victim * piece_value(captured_type(pos, move)) /
                                 p.qs_fut_victim_div +
                        p.qs_fut_base <=
                    alpha &&
                !see_at_least(pos, move, p.qs_fut_see)) {
                continue;
            }
            // Technique: SEE pruning of losing captures in quiescence, as in Reckless 0.9.0
            //.
            if (!see_at_least(pos, move, -p.qs_see_margin)) continue;
        }

        do_move(ss, move);
        const Score value = -qsearch<NT>(ss + 1, -beta, -alpha);
        undo_move(ss, move);
        if (should_stop()) return kScoreZero;

        if (value > best_score) {
            best_score = value;
            if (value > alpha) {
                best_move = move;
                if constexpr (kPv) update_pv(ply, move);
                if (value >= beta) break;
                alpha = value;
            }
        }
    }

    if (in_check && move_count == 0) return mated_in(ply);

    // Technique: softened fail high at the end of the node, as in Reckless 0.9.0 (written from a
    // prose description).
    if (best_score >= beta && !is_decisive(best_score) && !is_decisive(beta)) {
        best_score = (best_score + beta) / p.qs_final_div;
    }

    ss->best_move = best_move;
    const Bound bound = best_score >= beta ? Bound::Lower : Bound::Upper;
    tt.writer.save(pos.key(), best_score, ply, ss->tt_pv, bound, kDepthQs, best_move,
                   ss->raw_eval, false);
    return best_score;
}

template Score Worker::qsearch<NodeType::PV>(Stack*, Score, Score);
template Score Worker::qsearch<NodeType::NonPV>(Stack*, Score, Score);

}  // namespace mm::search
