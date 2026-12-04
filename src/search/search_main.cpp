// SPDX-License-Identifier: AGPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>

#include "board/movegen.h"
#include "board/see.h"
#include "search/cuckoo.h"
#include "search/history.h"
#include "search/movepick.h"
#include "search/params.h"
#include "search/search.h"
#include "search/search_helpers.h"
#include "search/threats.h"

// The main search, Worker::search<NT>, following Reckless 0.9.0 with optional Stockfish 19
// extensions behind params().sf_* switches (all off by default).
namespace mm::search {

namespace {

// Fixed-point unit of the 1/1024 ply reductions and of the history scaling written "/1024" in
// the notes.
constexpr int kUnit = 1024;
// Divisor of the improvement term of the full-depth reduction (item 19 writes improvement/128).
constexpr int kFdsImprovementDiv = 128;

[[nodiscard]] constexpr int flag(bool value) noexcept { return value ? 1 : 0; }

[[nodiscard]] constexpr bool is_knight_or_better(PieceType type) noexcept {
    return type == PieceType::Knight || type == PieceType::Bishop || type == PieceType::Rook ||
           type == PieceType::Queen;
}

// Bound rule of the transposition-table cutoff (item 2): an exact entry always cuts, an upper
// bound needs score <= alpha and (not a cut node or depth beyond the gate), a lower bound needs
// score >= beta and (a cut node or depth beyond the gate).
[[nodiscard]] bool tt_bound_allows_cutoff(const TtProbe& tt, Score alpha, Score beta, int depth,
                                          bool cut_node, int gate) noexcept {
    if (tt.bound == Bound::Exact) return true;
    if (tt.bound == Bound::Upper) return tt.score <= alpha && (!cut_node || depth > gate);
    if (tt.bound == Bound::Lower) return tt.score >= beta && (cut_node || depth > gate);
    return false;
}

// Technique: shuffling test guarding the singular search, as in Stockfish 19 (written from a
// prose description). A quiet move, with the fifty-move clock and the null-move distance past
// their limits, deep enough in the tree, whose from-square is the to-square of our move two
// plies ago whose from-square is the to-square of our move four plies ago.
[[nodiscard]] bool is_shuffling_move(const Position& pos, const Stack* ss, Move move,
                                     const SearchParams& p) noexcept {
    if (is_noisy(pos, move)) return false;
    const auto history = pos.state_history();
    if (history.back().halfmove < p.sf_shuffle_rule50) return false;
    if (history.back().plies_since_null < p.sf_shuffle_null_plies) return false;
    if (ss->ply < p.sf_shuffle_min_ply) return false;
    const Move own_two = (ss - 2)->current_move;
    const Move own_four = (ss - 4)->current_move;
    if (!is_real_move(own_two) || !is_real_move(own_four)) return false;
    return move.from() == own_two.to() && own_two.from() == own_four.to();
}

}  // namespace

// Technique: negamax alpha-beta with principal variation search and fail-soft scoring, as in
// Reckless 0.9.0.
template <NodeType NT>
Score Worker::search(Stack* ss, Score alpha, Score beta, int depth, bool cut_node) {
    constexpr bool kRoot = NT == NodeType::Root;
    constexpr bool kPv = NT != NodeType::NonPV;
    constexpr NodeType kQsType = kPv ? NodeType::PV : NodeType::NonPV;

    // ---- Item 1: node entry ----
    ss->best_move = Move::none();
    // Technique: quiescence search at the horizon, as in Reckless 0.9.0.
    if (depth <= 0) return qsearch<kQsType>(ss, alpha, beta);
    depth = std::min(depth, kMaxDepth);

    const SearchParams& p = params();
    Position& pos = pos_;
    const int ply = ss->ply;
    [[maybe_unused]] const Move excluded = ss->excluded_move;
    const bool singular = excluded != Move::none();
    const Color us = pos.side_to_move();

    if constexpr (kPv) pv_lines_[static_cast<std::size_t>(ply)].length = 0;
    if (stop_requested()) return kScoreZero;
    count_stat(&SearchStats::main_nodes);
    sel_depth_ = std::max(sel_depth_, ply);
    const bool in_check = pos.in_check();
    ss->in_check = in_check;

    if constexpr (!kRoot) {
        if (!singular) {
            Score draw = kScoreZero;
            if (is_rule_draw(pos, ply, nodes(), draw)) return draw;
        }
        if (ply >= kMaxPly) {
            if (in_check) return draw_value(nodes());
            ss->keys = compute_position_keys(pos);
            const Score limit_raw = evaluate_raw(pos);
            return static_eval_of(ss, limit_raw, correction_value_of(ss));
        }
        // Technique: mate distance pruning, as in Reckless 0.9.0.
        alpha = std::max(alpha, mated_in(ply));
        beta = std::min(beta, mate_in(ply + 1));
        if (alpha >= beta) return alpha;
        // Technique: upcoming repetition detection with a cuckoo table (cuckoo.h), as in
        // Reckless 0.9.0.
        if (!singular && !in_check && alpha < kScoreDraw && pos.halfmove_clock() >= 3 &&
            cuckoo::has_upcoming_repetition(pos, ply)) {
            alpha = draw_value(nodes());
            if (alpha >= beta) return alpha;
        }
    }

    // ---- Item 5 (stack bookkeeping) ----
    if (!singular) {
        ss->move_count = 0;
        ss->reduction = 0;
        (ss + 2)->cutoff_cnt = 0;
    }
    // The node's keys are computed once, right after the transposition-table cutoff (the static
    // evaluation's correction needs them); its threats only once something reads them: the
    // reverse futility test when its result depends on them, ProbCut, the singular re-search and
    // the move loop. The cutoff's history bonus prepares both first. Until its threats are
    // computed the node searches no child after a real move, so no child reads them (a null-move
    // child reads only the parent's keys; razoring's quiescence call and the null-move
    // verification search at this entry compute their own). A singular re-search keeps the
    // outer node's values. The threat classes (node_threats) are kept for the move picker, which
    // would otherwise compute the pawn, minor and rook classes again; a singular re-search has
    // only the union on the stack and lets the picker compute them.
    bool node_keys_ready = singular;
    bool node_threats_ready = singular;
    Threats node_threats{};
    const auto prepare_node_keys = [&]() {
        if (node_keys_ready) return;
        ss->keys = node_position_keys(pos, ss);
        node_keys_ready = true;
    };
    const auto prepare_node_threats = [&]() {
        if (node_threats_ready) return;
        node_threats = compute_threats(pos, opposite(us));
        ss->threats = node_threats.all;
        node_threats_ready = true;
    };

    // ---- Item 2: transposition table ----
    // A singular re-search probes read-only and keeps the outer node's tt fields.
    TtProbe tt = shared_.tt.probe(pos.key(), ply, pos.halfmove_clock());
    Move tt_move = Move::none();
    bool tt_pv = false;
    if (singular) {
        tt_move = ss->tt_move;
        tt_pv = ss->tt_pv;
    } else {
        count_stat(&SearchStats::tt_probes);
        if (tt.hit) count_stat(&SearchStats::tt_hits);
        if constexpr (kRoot) {
            tt_move = root_moves_[pv_index_].move;
        } else if (tt.hit && tt.move != Move::none() && is_pseudo_legal(pos, tt.move)) {
            tt_move = tt.move;
        }
        tt_pv = kPv || (tt.hit && tt.pv);
        ss->tt_move = tt_move;
        ss->tt_pv = tt_pv;
    }
    const bool tt_valid = tt.score != kScoreNone;

    // Technique: transposition table cutoff with the bound rule and the quiet-move history
    // bonus, as in Reckless 0.9.0.
    if constexpr (!kPv) {
        if (!singular && tt.hit && tt_valid && tt.depth > depth - flag(tt.score < beta)) {
            if (tt_bound_allows_cutoff(tt, alpha, beta, depth, cut_node, p.ttcut_depth_gate)) {
                if (tt_move != Move::none() && !is_noisy(pos, tt_move) && tt.score >= beta &&
                    prev_move_is_real(ss) && (ss - 1)->move_count < p.ttcut_parent_mc) {
                    prepare_node_keys();
                    prepare_node_threats();
                    const Piece tt_piece = pos.piece_at(tt_move.from());
                    update_quiet_history(ss, tt_move, tt_piece, ttcut_quiet_bonus(depth));
                    update_continuation(ss, piece_to_index(tt_piece, tt_move.to()),
                                        ttcut_cont_bonus(depth));
                }
                if (pos.halfmove_clock() < p.ttcut_rule50_max) {
                    bool accept = true;
                    // Technique: verification of a transposition-table cutoff by probing the
                    // child, as in Stockfish 19.
                    if (p.sf_tt_cutoff_verify != 0 && depth >= p.sf_ttv_min_depth &&
                        pos.halfmove_clock() < p.sf_ttv_rule50 && tt_move != Move::none() &&
                        is_legal(pos, tt_move) && !is_decisive(tt.score)) {
                        do_move(ss, tt_move);
                        const TtProbe child = shared_.tt.probe(pos.key(), ply + 1,
                                                               pos.halfmove_clock());
                        undo_move(ss, tt_move);
                        if (child.hit && child.score != kScoreNone) {
                            accept = (tt.score >= beta && -child.score >= beta) ||
                                     (tt.score <= alpha && -child.score <= alpha);
                        }
                    }
                    if (accept) {
                        count_stat(&SearchStats::tt_cutoffs);
                        return tt.score;
                    }
                }
            } else if (p.sf_tt_aging != 0 && depth > p.sf_tta_mismatch_depth) {
                // Technique: penalising a stored entry whose bound did not fit, as in Stockfish
                // 19.
                tt.writer.penalize(p.sf_tta_penalty);
            }
        }
    }

    prepare_node_keys();

    // ---- Items 3 and 4: correction and static evaluation ----
    // Technique: correction history of the static evaluation, as in Reckless 0.9.0 (written from
    // a prose description).
    const int correction = correction_value_of(ss);
    Score eval = kScoreNone;
    if (singular) {
        eval = ss->static_eval;
    } else if (in_check) {
        ss->raw_eval = kScoreNone;
        ss->static_eval = kScoreNone;
    } else {
        Score raw = kScoreNone;
        if (tt.hit && tt.eval != kScoreNone) {
            raw = tt.eval;
        } else if (p.o2s_null_eval != 0 && (ss - 1)->current_move == Move::null() &&
                   (ss - 1)->raw_eval != kScoreNone) {
            // Technique: the static evaluation after a null move taken from the parent's,
            // negated, plus a tempo bonus (a long-standing engine technique, e.g. early
            // Stockfish versions; written from that description).
            raw = null_move_child_raw_eval(ss, p.o2s_null_eval_tempo);
        } else {
            raw = evaluate_raw(pos);
        }
        if (!tt.hit) {
            tt.writer.save(pos.key(), kScoreDraw, ply, false, Bound::None, 0, Move::none(), raw);
        }
        ss->raw_eval = raw;
        ss->static_eval = static_eval_of(ss, raw, correction);
        eval = ss->static_eval;
    }
    [[maybe_unused]] Score estimated_score = eval;
    if (!in_check) {
        if (!singular && tt.hit && tt_valid &&
            (tt.bound == Bound::Exact || (tt.bound == Bound::Lower && tt.score > eval) ||
             (tt.bound == Bound::Upper && tt.score < eval))) {
            estimated_score = tt.score;
        }
    } else if (tt.hit && tt_valid && !is_decisive(tt.score) &&
               (tt.bound == Bound::Exact || (tt.bound == Bound::Lower && tt.score >= beta) ||
                (tt.bound == Bound::Upper && tt.score <= alpha))) {
        // In check a usable TT score replaces both values, and the stack eval with them unless
        // o2s_fix_check_stack_eval keeps the stack entry at kScoreNone (as for every node in
        // check).
        eval = tt.score;
        estimated_score = tt.score;
        if (!singular && p.o2s_fix_check_stack_eval == 0) ss->static_eval = eval;
    }

    // ---- Item 6: eval-difference history ----
    // Technique: eval-difference history on the parent's quiet move, as in Reckless 0.9.0
    //.
    if constexpr (!kRoot) {
        if (!singular && !in_check && prev_move_is_quiet(pos, ss) &&
            (ss - 1)->static_eval != kScoreNone) {
            update_quiet_history(ss - 1, (ss - 1)->current_move, (ss - 1)->moved_piece,
                                 eval_difference_bonus(eval, (ss - 1)->static_eval));
        }
    }

    // ---- Item 7: hindsight depth adjustment ----
    // Technique: hindsight depth adjustment from the parent's reduction, as in Reckless 0.9.0
    //.
    if constexpr (!kRoot) {
        if (!singular && !in_check && (ss - 1)->static_eval != kScoreNone) {
            const int eval_sum = eval + (ss - 1)->static_eval;
            if ((ss - 1)->reduction >= p.hs_ext_min_reduction && eval_sum < 0) {
                depth += 1;
            } else if (!tt_pv && depth >= p.hs_red_min_depth && (ss - 1)->reduction > 0 &&
                       eval_sum > p.hs_red_margin) {
                depth -= 1;
            }
        }
    }

    // ---- Item 8: potential singularity ----
    [[maybe_unused]] const bool potential_singularity =
        depth >= p.se_min_depth + flag(tt_pv) && tt.hit && tt.depth >= depth - p.se_tt_depth_margin &&
        tt.bound != Bound::Upper && tt_valid && !is_decisive(tt.score);

    // ---- Item 9: improvement ----
    int improvement = 0;
    if (!in_check) {
        Score earlier = (ss - 2)->static_eval;
        if (earlier == kScoreNone) earlier = (ss - 4)->static_eval;
        if (earlier != kScoreNone) improvement = eval - earlier;
    }
    const bool improving = improvement > 0;

    // Technique: internal iterative reduction without a TT move, as in Stockfish 19 (written
    // from a prose description).
    if (p.sf_iir != 0 && !singular && (kPv || cut_node) && depth >= p.sf_iir_min_depth &&
        tt_move == Move::none()) {
        depth -= p.sf_iir_reduction;
    }

    // The square of a recapture (the parent's capture), read before any move is made here.
    [[maybe_unused]] const Square recapture_sq = recapture_square(pos, ss);

    // ---- Items 10-13: non-PV pruning ----
    if constexpr (!kPv) {
        {
            // Technique: razoring into the quiescence search, as in Reckless 0.9.0 (written from
            // a prose description).
            // o2s_fix_razor_singular: not in a singular re-search, whose quiescence call would
            // search the excluded move and rewrite this node's stack entry.
            if (!in_check && estimated_score != kScoreNone &&
                (p.o2s_fix_razor_singular == 0 || !singular) &&
                estimated_score < alpha - p.razor_base - p.razor_mul * depth * depth &&
                alpha < p.razor_alpha_max) {
                count_stat(&SearchStats::razor_cutoffs);
                return qsearch<NodeType::NonPV>(ss, alpha, beta);
            }

            // Technique: reverse futility pruning, as in Reckless 0.9.0.
            // o2s_fix_rfp_in_check: not in check (estimated_score is a TT score there).
            if (!tt_pv && !singular && estimated_score != kScoreNone && estimated_score >= beta &&
                (p.o2s_fix_rfp_in_check == 0 || !in_check) && !is_loss(beta) &&
                !is_win(estimated_score)) {
                // The margin without its "no piece of ours attacked" term. That term needs the
                // threats, which are computed only when the test result depends on them.
                const int rfp_base_margin =
                    p.rfp_dsq_mul * depth * depth / p.rfp_dsq_div + p.rfp_d_mul * depth -
                    p.rfp_improving * flag(improving) +
                    p.rfp_corr_mul * std::abs(correction) / p.rfp_corr_div +
                    p.rfp_depth1 * flag(depth == 1);
                const int rfp_noattack_margin = rfp_base_margin - p.rfp_noattack;
                bool rfp_cut =
                    estimated_score >= beta + std::max(rfp_base_margin, rfp_noattack_margin);
                if (!rfp_cut &&
                    estimated_score >= beta + std::min(rfp_base_margin, rfp_noattack_margin)) {
                    bool nothing_attacked = false;
                    if (!in_check) {
                        prepare_node_threats();
                        nothing_attacked = (pos.occupancy(us) & ss->threats) == 0;
                    }
                    rfp_cut = estimated_score >=
                              beta + (nothing_attacked ? rfp_noattack_margin : rfp_base_margin);
                }
                if (rfp_cut) {
                    count_stat(&SearchStats::rfp_cutoffs);
                    return beta + (estimated_score - beta) / p.rfp_blend_div;
                }
            }

            // Technique: null move pruning with verification, as in Reckless 0.9.0 (written
            // from a prose description).
            const bool tt_big_capture =
                tt.hit && tt.bound == Bound::Lower && tt_move != Move::none() &&
                is_capture(pos, tt_move) && is_knight_or_better(captured_type(pos, tt_move));
            // o2s_nmp_all_nodes: at every non-PV node, not only at cut nodes.
            if ((cut_node || p.o2s_nmp_all_nodes != 0) && !in_check && !singular &&
                !potential_singularity &&
                estimated_score >= beta &&
                estimated_score >= eval &&
                eval >= beta - p.nmp_depth_mul * depth + p.nmp_ttpv * flag(tt_pv) -
                            p.nmp_impr_mul * improvement / p.nmp_impr_div + p.nmp_base &&
                ply >= nmp_min_ply_ && prev_move_is_real(ss) && has_non_pawn_material(pos, us) &&
                !is_loss(beta) && !tt_big_capture) {
                const int null_r =
                    (p.nmp_r_base + p.nmp_r_depth * depth +
                     p.nmp_r_diff_mul * std::clamp(estimated_score - beta, 0, p.nmp_r_diff_max) /
                         p.nmp_r_diff_div) /
                    p.nmp_r_div;
                count_stat(&SearchStats::nmp_tries);
                do_null_move(ss);
                const Score null_score =
                    -search<NodeType::NonPV>(ss + 1, -beta, -beta + 1, depth - null_r, false);
                undo_null_move(ss);
                if (should_stop()) return kScoreZero;
                if (null_score >= beta && !is_win(null_score)) {
                    if (nmp_min_ply_ != 0 || depth < p.nmp_verify_depth) {
                        count_stat(&SearchStats::nmp_cutoffs);
                        return null_score;
                    }
                    // Verification search at the same node with null moves disabled below. It
                    // rewrites this node's stack entry; o2s_fix_nmp_verify restores the entry
                    // afterwards (the node may go on to ProbCut and its move loop).
                    const Stack saved_entry = *ss;
                    const int saved_min_ply = nmp_min_ply_;
                    nmp_min_ply_ = ply + p.nmp_verify_mul * (depth - null_r) / p.nmp_verify_div;
                    const Score verified =
                        search<NodeType::NonPV>(ss, beta - 1, beta, depth - null_r, false);
                    nmp_min_ply_ = saved_min_ply;
                    if (p.o2s_fix_nmp_verify != 0) *ss = saved_entry;
                    if (should_stop()) return kScoreZero;
                    if (verified >= beta) {
                        count_stat(&SearchStats::nmp_cutoffs);
                        return null_score;
                    }
                }
            }

            // Technique: ProbCut with a quiescence pre-check and an adaptive reduced search, as
            // in Reckless 0.9.0.
            const Score probcut_beta = beta + p.pc_margin - p.pc_improving * flag(improving);
            if (cut_node && !in_check && !is_decisive(beta) &&
                (!tt_valid || (tt.score >= probcut_beta && !is_decisive(tt.score))) &&
                (tt_move == Move::none() || is_noisy(pos, tt_move))) {
                prepare_node_threats();
                MovePicker pc_picker(pos, arena_, tt_move, probcut_beta - eval, *history_,
                                     ss->threats);
                for (Move pc_move = pc_picker.next_move(); pc_move != Move::none();
                     pc_move = pc_picker.next_move()) {
                    if (pc_move == excluded || !is_legal(pos, pc_move)) continue;
                    do_move(ss, pc_move);
                    Score pc_score =
                        -qsearch<NodeType::NonPV>(ss + 1, -probcut_beta, -probcut_beta + 1);
                    const int pc_base = std::max(depth - p.pc_depth_sub, 0);
                    int pc_depth =
                        std::clamp(pc_base - (pc_score - probcut_beta) / p.pc_div, 0, pc_base);
                    Score pc_effective_beta = probcut_beta;
                    if (pc_score >= probcut_beta && pc_depth > 0 && !should_stop()) {
                        const Score adjusted_beta =
                            probcut_beta + p.pc_adjust * (pc_base - pc_depth);
                        pc_score = -search<NodeType::NonPV>(ss + 1, -adjusted_beta,
                                                            -adjusted_beta + 1, pc_depth, false);
                        if (pc_score < adjusted_beta && adjusted_beta > probcut_beta &&
                            !should_stop()) {
                            pc_depth = pc_base;
                            pc_score = -search<NodeType::NonPV>(
                                ss + 1, -probcut_beta, -probcut_beta + 1, pc_depth, false);
                        } else {
                            pc_effective_beta = adjusted_beta;
                        }
                    }
                    undo_move(ss, pc_move);
                    if (should_stop()) return kScoreZero;
                    if (pc_score >= pc_effective_beta) {
                        tt.writer.save(pos.key(), pc_score, ply, tt_pv, Bound::Lower, pc_depth + 1,
                                       pc_move, ss->raw_eval);
                        if (!is_decisive(pc_score)) {
                            count_stat(&SearchStats::probcut_cutoffs);
                            return pc_score - (pc_effective_beta - beta);
                        }
                    }
                }
            }
        }
    }

    // ---- Small ProbCut (also reached in check) ----
    // Technique: small ProbCut on a deep TT lower bound far above beta, as in Stockfish 19
    //.
    if constexpr (!kRoot) {
        if (p.sf_small_probcut != 0 && !singular && tt.hit && bound_has_lower(tt.bound) &&
            tt.depth >= depth - p.sf_spc_depth_margin && tt_valid &&
            tt.score >= beta + p.sf_spc_margin && !is_decisive(tt.score) && !is_decisive(beta)) {
            return beta + p.sf_spc_margin;
        }
    }

    // ---- Item 14: singular extension, before the move loop ----
    int extension = 0;
    if constexpr (!kRoot) {
        if (!singular && tt_move != Move::none()) {
            const bool shuffling = p.sf_shuffle_guard != 0 && is_shuffling_move(pos, ss, tt_move, p);
            if (potential_singularity && ply < p.se_ply_mult * root_depth_ && !shuffling) {
                // Technique: singular extension with double and triple margins, multi-cut and
                // negative extensions, as in Reckless 0.9.0.
                const Score singular_beta = tt.score - depth - depth * flag(tt_pv && !kPv);
                const int singular_depth = (depth - 1) / 2;
                count_stat(&SearchStats::singular_tries);
                prepare_node_threats();  // the re-search keeps and reads this node's threats
                ss->excluded_move = tt_move;
                const Score singular_score = search<NodeType::NonPV>(
                    ss, singular_beta - 1, singular_beta, singular_depth, cut_node);
                ss->excluded_move = Move::none();
                // The re-search wrote these fields of this node; restore them.
                ss->move_count = 0;
                ss->reduction = 0;
                ss->best_move = Move::none();
                if (should_stop()) return kScoreZero;
                if (singular_score < singular_beta) {
                    const int quiet_tt = flag(!is_noisy(pos, tt_move));
                    int double_margin = p.se_double_pv * flag(kPv) - p.se_double_quiet * quiet_tt -
                                        p.se_double_corr * std::abs(correction) / p.se_corr_div;
                    const int triple_margin = p.se_triple_pv * flag(kPv) -
                                              p.se_triple_quiet * quiet_tt -
                                              p.se_triple_corr * std::abs(correction) /
                                                  p.se_corr_div +
                                              p.se_triple_base;
                    // Technique: TT-move history lowering the double margin, as in Stockfish 19
                    //.
                    if (p.sf_ttmove_history != 0) {
                        double_margin -= p.sf_ttmh_double_mul * tt_move_history_get(*history_) /
                                         p.sf_ttmh_double_div;
                    }
                    extension = 1 + flag(singular_score < singular_beta - double_margin) +
                                flag(singular_score < singular_beta - triple_margin);
                    count_stat(&SearchStats::singular_extensions);
                } else if (singular_score >= beta && !is_decisive(singular_score)) {
                    count_stat(&SearchStats::multicut_cutoffs);
                    if (p.sf_ttmove_history != 0) {
                        tt_move_history_update(*history_,
                                               -(p.sf_ttmh_mc_base + p.sf_ttmh_mc_depth * depth));
                    }
                    return (singular_score * singular_depth + beta) / (singular_depth + 1);
                } else if (tt.score >= beta) {
                    extension = -p.se_neg_ext;
                    count_stat(&SearchStats::negative_extensions);
                } else if (cut_node) {
                    extension = -p.se_neg_ext_cut;
                    count_stat(&SearchStats::negative_extensions);
                }
            } else {
                // Technique: extension of a PV node's TT-move recapture, as in Reckless 0.9.0
                //.
                if constexpr (kPv) {
                    if (is_capture(pos, tt_move) && tt_move.to() == recapture_sq) extension = 1;
                }
            }
        }
    }

    // ---- Item 15 onwards: the move loop ----
    prepare_node_threats();
    const ContHistRefs refs = cont_refs(ss);
    [[maybe_unused]] std::optional<MovePicker> picker;
    if constexpr (!kRoot) {
        if (singular) {
            picker.emplace(pos, arena_, tt_move, ply, *history_, refs, ss->keys.pawn, ss->threats);
        } else {
            picker.emplace(pos, arena_, tt_move, ply, *history_, refs, ss->keys.pawn, node_threats);
        }
    }
    [[maybe_unused]] std::size_t root_cursor = pv_index_;

    Score best_score = -kScoreInfinite;
    Move best_move = Move::none();
    bool best_researched = false;
    int move_count = 0;
    int alpha_raises = 0;
    [[maybe_unused]] bool skip_quiets = false;
    std::array<Move, kMaxTriedMoves> quiets_tried{};
    std::array<Move, kMaxTriedMoves> noisy_tried{};
    std::size_t quiet_count = 0;
    std::size_t noisy_count = 0;

    // The late move pruning limit of item 16 depends only on the node's improvement and depth,
    // so it is computed here and again only when the move loop lowers the depth.
    [[maybe_unused]] const auto late_move_limit = [&]() -> int {
        const int adj = std::clamp(improvement, p.lmp_adj_min, p.lmp_adj_max);
        return (p.lmp_base + p.lmp_lin * adj / p.lmp_adj_div +
                (p.lmp_quad + p.lmp_quad_lin * adj / p.lmp_adj_div) * depth * depth) /
               p.lmp_div;
    };
    [[maybe_unused]] int lmp_limit = 0;
    if constexpr (!kRoot) lmp_limit = late_move_limit();

    // o2s_lmr_tt_capture: whether the TT move is noisy (only computed with the switch on).
    const bool tt_move_noisy =
        p.o2s_lmr_tt_capture != 0 && tt_move != Move::none() && is_noisy(pos, tt_move);

    for (;;) {
        Move move = Move::none();
        if constexpr (kRoot) {
            if (root_cursor >= root_moves_.size()) break;
            move = root_moves_[root_cursor++].move;
        } else {
            move = picker->next_move(skip_quiets);
            if (move == Move::none()) break;
            if (move == excluded) continue;
            if (!is_legal(pos, move)) continue;
        }

        ++move_count;
        ss->move_count = move_count;

        const bool noisy = is_noisy(pos, move);
        const Piece moved = pos.piece_at(move.from());
        const PieceType victim = captured_type(pos, move);
        const bool is_cap = victim != PieceType::None;
        const int piece_to = piece_to_index(moved, move.to());

        // Item 15: the history value of the move.
        const int history =
            noisy ? noisy_history_get(*history_, moved, move, victim, ss->threats)
                  : quiet_history_get(*history_, us, move, ss->threats) +
                        cont_history_get(refs, 1, piece_to) + cont_history_get(refs, 2, piece_to);

        // Item 17: the depth of the child. The extension of item 14 applies in full to the first
        // move; later moves get one ply when it was positive.
        const int move_extension = move_count == 1 ? extension : flag(extension > 0);
        int new_depth = depth - 1 + move_extension;

        // Reduction of a full-depth zero-window search of this move (also used by capture futility).
        const auto full_depth_reduction = [&]() -> int {
            int fr = p.fds_log_mul * floor_log2(move_count) * floor_log2(depth);
            fr -= p.fds_mc_mul * move_count;
            fr -= p.fds_corr_mul * std::abs(correction) / kUnit;
            if (noisy) {
                fr += p.fds_noisy_base - p.fds_noisy_hist * history / kUnit;
            } else {
                fr += p.fds_quiet_base - p.fds_quiet_hist * history / kUnit;
            }
            if (tt_pv) fr -= p.fds_ttpv_base + p.fds_ttpv_depth * flag(tt.depth >= depth);
            if (!tt_pv && cut_node) {
                fr += p.fds_cut_base + p.fds_cut_no_ttmove * flag(tt_move == Move::none());
            }
            if (!improving) {
                fr += std::min(p.fds_noimp_base - p.fds_noimp_mul * improvement / kFdsImprovementDiv,
                               p.fds_noimp_max);
            }
            if ((ss + 1)->cutoff_cnt > p.fds_child_cutoff_thresh) fr += p.fds_child_cutoff;
            if (move == tt_move) fr -= p.fds_ttmove;
            if constexpr (!kPv) {
                if ((ss - 1)->reduction > fr + p.fds_parent_red_margin) fr += p.fds_parent_red_add;
            }
            return fr;
        };

        // ---- Item 16: move pruning ----
        if constexpr (!kRoot) {
            if (!is_loss(best_score)) {
                // Technique: late move pruning, as in Reckless 0.9.0.
                if (!in_check) {
                    if (move_count >= lmp_limit && !skip_quiets) {
                        skip_quiets = true;
                        count_stat(&SearchStats::lmp_skips);
                    }
                }

                // Technique: futility pruning of quiet moves, as in Reckless 0.9.0 (written from
                // a prose description).
                if (!noisy && !in_check && depth < p.fp_max_depth) {
                    const int fut_value = eval + p.fp_depth_mul * depth +
                                          p.fp_hist_mul * history / p.fp_hist_div +
                                          p.fp_alpha_bonus * flag(eval >= alpha) + p.fp_base;
                    if (fut_value <= alpha && !is_direct_check(pos, move)) {
                        if (best_score < fut_value && !is_decisive(fut_value)) best_score = fut_value;
                        skip_quiets = true;
                        count_stat(&SearchStats::futility_prunes);
                        continue;
                    }
                }

                // Technique: history pruning of quiet moves at low depth (Chessprogramming wiki,
                // "History Leaf Pruning"; written from that description). o2s_hist_prune.
                if (p.o2s_hist_prune != 0 && !noisy && !in_check && depth <= p.o2s_hp_max_depth &&
                    history < -p.o2s_hp_mul * depth && !is_direct_check(pos, move)) {
                    count_stat(&SearchStats::futility_prunes);
                    continue;
                }

                // Technique: futility pruning in the bad-noisy stage, as in Reckless 0.9.0
                //.
                if (noisy && !in_check && depth < p.bnfp_max_depth &&
                    picker->stage() == MovePicker::Stage::BadNoisy) {
                    const int bad_value = eval + p.bnfp_depth_mul * depth +
                                          p.bnfp_hist_mul * history / p.bnfp_hist_div +
                                          p.bnfp_victim_mul * piece_value(victim) /
                                              p.bnfp_victim_div +
                                          p.bnfp_base;
                    if (bad_value <= alpha && !is_direct_check(pos, move)) {
                        if (best_score < bad_value && !is_decisive(bad_value)) best_score = bad_value;
                        count_stat(&SearchStats::futility_prunes);
                        break;
                    }
                }

                // Technique: capture futility pruning, as in Stockfish 19.
                if (p.sf_capture_futility != 0 && noisy && !in_check && !gives_check(pos, move)) {
                    const int cf_depth = new_depth - full_depth_reduction() / kUnit;
                    if (cf_depth < p.sf_cf_max_lmr_depth &&
                        eval + p.sf_cf_base + p.sf_cf_lmr * cf_depth + piece_value(victim) +
                                p.sf_cf_hist * history / p.sf_cf_hist_div <=
                            alpha) {
                        count_stat(&SearchStats::futility_prunes);
                        continue;
                    }
                }

                // Technique: SEE pruning with depth- and history-dependent thresholds, as in
                // Reckless 0.9.0.
                const int see_threshold =
                    noisy ? std::min(p.see_n_dsq * depth * depth + p.see_n_d * depth +
                                         p.see_n_hist * history / kUnit + p.see_n_base,
                                     0)
                          : std::min(p.see_q_dsq * depth * depth + p.see_q_d * depth +
                                         p.see_q_hist * history / kUnit + p.see_q_base,
                                     0);
                if (!see_at_least(pos, move, see_threshold)) {
                    count_stat(noisy ? &SearchStats::see_prunes_noisy
                                     : &SearchStats::see_prunes_quiet);
                    continue;
                }
            }
        }

        // ---- Make the move and search it ----
        // Whether the move gives check is needed only by the reduction below, and must be taken
        // before the move is made; moves pruned above or searched without it skip the test.
        const bool late_move = depth >= p.lmr_min_depth && move_count >= p.lmr_min_move_count;
        const bool gives = late_move && gives_check(pos, move);
        // The root's per-move node count (the atomic counter is read at the root only).
        [[maybe_unused]] std::uint64_t nodes_before = 0;
        if constexpr (kRoot) nodes_before = nodes();
        do_move(ss, move);

        Score value = -kScoreInfinite;
        int search_count = 0;

        if (late_move) {
            // Item 18. Technique: late move reductions with a deeper/shallower re-search, as in
            // Reckless 0.9.0.
            int r = p.lmr_log_mul * floor_log2(move_count) * floor_log2(depth);
            r -= p.lmr_mc_mul * move_count;
            r -= p.lmr_corr_mul * std::abs(correction) / p.lmr_corr_div;
            r += p.lmr_alpha_raises * alpha_raises;
            if (noisy) {
                r += p.lmr_noisy_base - p.lmr_noisy_hist * history / kUnit;
            } else {
                r += p.lmr_quiet_base - p.lmr_quiet_hist * history / kUnit;
            }
            if constexpr (kPv) {
                r -= p.lmr_pv_base + p.lmr_pv_delta * (beta - alpha) / root_delta_;
            }
            if (tt_pv) {
                r -= p.lmr_ttpv_base + p.lmr_ttpv_alpha * flag(tt_valid && tt.score > alpha) +
                     p.lmr_ttpv_depth * flag(tt.depth >= depth);
            }
            if (is_cap && move.to() == recapture_sq) r -= p.lmr_recapture;
            if (!tt_pv && cut_node) {
                r += p.lmr_cut_base + p.lmr_cut_no_ttmove * flag(tt_move == Move::none());
            }
            if (!improving) {
                r += std::min(p.lmr_noimp_base - p.lmr_noimp_mul * improvement / p.lmr_noimp_div,
                              p.lmr_noimp_max);
            }
            if (gives) r -= p.lmr_check;
            if ((ss + 1)->cutoff_cnt > p.lmr_child_cutoff_thresh) r += p.lmr_child_cutoff;
            if (tt_valid && tt.score < alpha) r += p.lmr_tt_below_alpha;
            // Technique: a larger reduction of quiet moves when the TT move is a capture or
            // promotion (a common refinement of late move reductions in open engines; written
            // from that general description). o2s_lmr_tt_capture.
            if (tt_move_noisy && !noisy) r += p.o2s_lmr_ttcap;
            if constexpr (!kPv) {
                if ((ss - 1)->reduction > r + p.lmr_parent_red_margin) r += p.lmr_parent_red_add;
            }

            int reduced = std::max(
                1, std::min(new_depth - r / kUnit,
                            new_depth + 1 + flag(r < p.lmr_extra_r && move_count <= p.lmr_extra_mc)));
            if constexpr (kPv) reduced += p.lmr_pv_depth;

            count_stat(&SearchStats::lmr_searches);
            count_stat(&SearchStats::lmr_reduction_sum_1024,
                       static_cast<std::uint64_t>(std::max(0, r)));
            ss->reduction = r;
            value = -search<NodeType::NonPV>(ss + 1, -(alpha + 1), -alpha, reduced, true);
            ++search_count;
            ss->reduction = 0;
            const Score lmr_value = value;

            if (lmr_value > alpha && !should_stop()) {
                if constexpr (!kRoot) {
                    const bool deeper =
                        value > best_score + p.lmr_deeper_margin + p.lmr_deeper_mul * reduced;
                    const bool shallower = value < best_score + p.lmr_shallower_margin + reduced;
                    new_depth += flag(deeper) - flag(shallower);
                }
                if (new_depth > reduced) {
                    count_stat(&SearchStats::lmr_researches);
                    value = -search<NodeType::NonPV>(ss + 1, -(alpha + 1), -alpha, new_depth,
                                                     !cut_node);
                    ++search_count;
                }
                // Technique: continuation-history bonus after a successful reduced search, as
                // in Stockfish 19.
                if (p.sf_cont_six_plies != 0 && !should_stop()) {
                    update_continuation(ss, piece_to, p.sf_cont_lmr_bonus);
                }
            }
        } else {
            // Item 19: full-depth zero-window search with its own reduction (every move of a
            // non-PV node, every move but the first of a PV node).
            bool zero_window = true;
            if constexpr (kPv) zero_window = move_count > 1;
            if (zero_window) {
                const int full_r = full_depth_reduction();
                const int zero_window_depth =
                    new_depth - flag(full_r >= p.fds_thresh1) -
                    flag(full_r >= p.fds_thresh2 && new_depth >= p.fds_thresh2_min_depth);
                value = -search<NodeType::NonPV>(ss + 1, -(alpha + 1), -alpha, zero_window_depth,
                                                 !cut_node);
                ++search_count;
            }
        }

        // Item 20. Technique: principal variation search, as in Reckless 0.9.0 (written from a
        // prose description).
        if constexpr (kPv) {
            if (move_count == 1 || value > alpha) {
                if (move == tt_move && tt.depth > p.fds_ttmove_tt_depth &&
                    root_depth_ > p.fds_ttmove_root_depth) {
                    new_depth = std::max(new_depth, 1);
                }
                value = -search<NodeType::PV>(ss + 1, -beta, -alpha, new_depth, false);
                ++search_count;
            }
        }

        undo_move(ss, move);
        if (should_stop()) return kScoreZero;

        // Root bookkeeping: per-move statistics, score, PV and best-move changes.
        if constexpr (kRoot) {
            RootMove& root_move = root_moves_[root_cursor - 1];
            root_move.nodes += nodes() - nodes_before;
            if (move_count == 1 || value > alpha) {
                root_move.score = value;
                root_move.searched_depth = root_depth_;
                root_move.score_lowerbound = value >= beta;
                root_move.score_upperbound = value <= alpha;
                root_move.sel_depth = sel_depth_;
                root_move.pv.clear();
                root_move.pv.push_back(move);
                const PvLine& child_line = pv_lines_[1];
                for (int i = 0; i < child_line.length; ++i) {
                    root_move.pv.push_back(child_line.moves[static_cast<std::size_t>(i)]);
                }
                if (pv_index_ == 0 && move_count > 1 && value > alpha) best_move_changes_ += 1.0;
            } else {
                root_move.score = -kScoreInfinite;
                root_move.searched_depth = root_depth_;
            }
        }

        // Item 21: best-move update.
        if (value > best_score) {
            best_score = value;
            if (value > alpha) {
                best_move = move;
                best_researched = search_count > 1;
                if constexpr (kPv) update_pv(ply, move);
                if (value >= beta) {
                    if (!singular) ss->cutoff_cnt += 1;
                    count_stat(&SearchStats::beta_cutoffs);
                    if (move_count == 1) count_stat(&SearchStats::first_move_cutoffs);
                    count_stat(&SearchStats::cutoff_move_index_sum,
                               static_cast<std::uint64_t>(move_count));
                    break;
                }
                alpha = value;
                if (!is_decisive(value)) ++alpha_raises;
                // Technique: shallower search of the remaining moves after an alpha raise, as in
                // Stockfish 19.
                if constexpr (!kRoot) {
                    if (p.sf_alpha_raise_depth != 0 && depth > p.sf_ar_min_depth &&
                        depth < p.sf_ar_max_depth && !is_decisive(value)) {
                        depth = std::max(1, depth - p.sf_ar_reduction);
                        lmp_limit = late_move_limit();
                    }
                }
            }
        } else if constexpr (!kRoot) {
            // Technique: tie breaking by an equal-scoring move at the end of the iteration, as
            // in Stockfish 19.
            if (p.sf_tie_break != 0 && value == best_score && best_move != Move::none() &&
                move != best_move && ply + p.sf_tie_ply >= root_depth_ &&
                (nodes() & static_cast<std::uint64_t>(p.sf_tie_mask)) == 0 &&
                !is_decisive(value)) {
                best_move = move;
            }
        }

        // A move that did not become the final best move goes to its tried list.
        if (move != best_move) {
            if (noisy) {
                if (noisy_count < kMaxTriedMoves) noisy_tried[noisy_count++] = move;
            } else if (quiet_count < kMaxTriedMoves) {
                quiets_tried[quiet_count++] = move;
            }
        }
    }

    // ---- Item 22: no moves ----
    if (move_count == 0) {
        if (singular) return -kScoreMateInMaxPly + 1;
        best_score = in_check ? mated_in(ply) : draw_value(nodes());
    }

    // ---- Items 23 and 24: statistics ----
    // o2s_fix_singular_stats and o2s_fix_singular_pcm: a singular re-search (whose best move was
    // excluded and whose fail low is the expected outcome) updates neither.
    if (best_move != Move::none()) {
        if (p.o2s_fix_singular_stats == 0 || !singular) {
            update_best_move_stats(
                ss,
                BestMoveInfo{best_move, depth, cut_node, kPv, best_score >= beta, best_researched},
                std::span<const Move>(quiets_tried.data(), quiet_count),
                std::span<const Move>(noisy_tried.data(), noisy_count));
        }
    } else if (!kRoot) {
        // Technique: prior-countermove bonus after a fail low, as in Reckless 0.9.0 (written
        // from a prose description).
        if (p.o2s_fix_singular_pcm == 0 || !singular) {
            update_prior_countermove(ss, depth, best_score);
        }
    }

    // ---- Item 25: tt_pv propagation, fail-high softening, TT write ----
    const Bound bound = best_score >= beta                        ? Bound::Lower
                        : (kPv && best_move != Move::none()) ? Bound::Exact
                                                              : Bound::Upper;
    const bool tt_pv_write =
        tt_pv || (bound == Bound::Upper && move_count > 2 && (ss - 1)->tt_pv);

    // Technique: softening of a fail-high score toward beta, as in Reckless 0.9.0 (written from
    // a prose description).
    if constexpr (!kRoot) {
        if (best_score >= beta && !is_decisive(best_score) && !is_decisive(beta)) {
            best_score = (best_score * depth + beta) / (depth + 1);
        }
    }

    ss->best_move = best_move;

    if (!singular && !(kRoot && pv_index_ > 0)) {
        tt.writer.save(pos.key(), best_score, ply, tt_pv_write, bound, depth, best_move,
                       ss->raw_eval, kPv);
    }

    // ---- Item 26: correction history update ----
    // Technique: correction history update from quiet, bound-consistent results, as in
    // Reckless 0.9.0. o2s_fix_singular_corr: not in a
    // singular re-search.
    if (!in_check && eval != kScoreNone && (p.o2s_fix_singular_corr == 0 || !singular) &&
        (best_move == Move::none() || !is_noisy(pos, best_move)) &&
        !(bound == Bound::Lower && best_score <= eval) &&
        !(bound == Bound::Upper && best_score >= eval)) {
        update_correction_history(ss, correction_bonus(depth, best_score, eval));
    }

    return best_score;
}

template Score Worker::search<NodeType::Root>(Stack*, Score, Score, int, bool);
template Score Worker::search<NodeType::PV>(Stack*, Score, Score, int, bool);
template Score Worker::search<NodeType::NonPV>(Stack*, Score, Score, int, bool);

}  // namespace mm::search
