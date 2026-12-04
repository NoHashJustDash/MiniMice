// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>

#include "search/types.h"
#include "util/result.h"

// Every tunable search constant lives here, in ONE struct, so SPSA (milestone M7) can tune
// them from UCI options later. Rules for all search modules:
//   * Pruning depths and margins, reduction coefficients, extension margins, history bonus
//     coefficients, move-ordering weights, aspiration and time-management factors are read
//     from params() and nowhere else. No magic numbers for those in the .cpp files.
//   * Structural constants (table sizes, kMaxPly, the node interval between clock checks) are
//     NOT parameters; they are named constexpr constants in the header of their module.
//   * params() returns the process-wide parameter block. It is written only while no search is
//     running (UCI setoption, tuner) and read concurrently by all search threads, so a write
//     must never overlap a search (the reductions are computed inline from integer log2).
//
// Units used by the parameters:
//   cp           internal centipawns (a pawn is about 100)
//   pct          percent (100 = 1.0)
//   x1000/x1024  fixed point
//   "ply1024"    reductions in 1/1024 of a ply (an LMR reduction of 1024 is one ply)
namespace mm::search {

// X(name, default, min, max). Written with /* */ comments only, because a // comment would
// swallow the line-continuation backslash.
#define MM_SEARCH_PARAM_LIST(X)                                                                   \
    /* Sign convention: every formula below is a SUM of its terms; a term the notes subtract is shown with a minus sign and its parameter holds the positive magnitude, unless the comment says "signed". */ \
    /* Units: scores in internal units (a pawn is about 109), reductions in 1/1024 ply, x1000 / x100000 = fixed point. */ \
    /* ==== eval_: evaluation scaling kept from the old list ==== */ \
    /* eval = eval * (den - halfmove) / den; halfmove is clamped to 0..100. */ \
    X(eval_rule50_denominator, 200, 100, 400) \
    /* Net output is multiplied by eval_scale / 1024 (973 brings the 400-scale net output to the 380 scale of the constants). */ \
    X(eval_scale, 973, 256, 2048) \
    /* ==== asp_: aspiration windows ==== */ \
    /* delta = asp_delta_base + avg^2 / asp_delta_score_div (avg = running mean of completed scores). */ \
    X(asp_delta_base, 13, 1, 64) \
    X(asp_delta_score_div, 23660, 4000, 100000) \
    /* Fail low: beta = (asp_fl_beta_weight*alpha + beta) / (asp_fl_beta_weight + 1). */ \
    X(asp_fl_beta_weight, 3, 1, 15) \
    /* Fail low: delta += asp_fl_widen*delta / asp_widen_div. */ \
    X(asp_fl_widen, 27, 0, 256) \
    /* Fail high: delta += asp_fh_widen*delta / asp_widen_div. */ \
    X(asp_fh_widen, 63, 0, 256) \
    X(asp_widen_div, 128, 16, 1024) \
    /* Fail high: the re-search depth reduction grows by this many plies (re-search depth = max(1, depth - reduction)). */ \
    X(asp_fh_reduction, 1, 0, 4) \
    /* ==== ev_: static evaluation and optimism ==== */ \
    /* eval = (raw*(ev_mat_base + material) + optimism*(ev_opt_base + material)) / ev_div. */ \
    X(ev_mat_base, 21061, 1000, 100000) \
    X(ev_opt_base, 1519, 0, 100000) \
    X(ev_div, 26556, 1000, 100000) \
    /* optimism = ev_opt_mul * a / (|a| + ev_opt_div), a = mean of the shared and the thread's running average. */ \
    X(ev_opt_mul, 169, 0, 512) \
    X(ev_opt_div, 187, 1, 1024) \
    /* ==== corr_: correction history, 4.2 items 3 and 26 ==== */ \
    /* correction_value = (pawn + minor + nonpawn[white] + nonpawn[black] + contcorr[ply-2] + contcorr[ply-4]) / corr_div. */ \
    X(corr_div, 77, 1, 512) \
    /* update bonus = clamp(corr_bonus_mul*depth*(best - eval)/corr_bonus_div, corr_bonus_min, corr_bonus_max); corr_bonus_min is signed. */ \
    X(corr_bonus_mul, 142, 1, 1024) \
    X(corr_bonus_div, 128, 1, 1024) \
    X(corr_bonus_min, -4923, -16000, -256) \
    X(corr_bonus_max, 3072, 256, 16000) \
    /* ==== ttcut_: transposition-table cutoff, 4.2 item 2 ==== */ \
    /* Upper bound needs (not cut node or depth > ttcut_depth_gate); lower bound needs (cut node or depth > ttcut_depth_gate). */ \
    X(ttcut_depth_gate, 5, 0, 20) \
    /* Quiet TT move cutoff, tt_score >= beta, parent move_count < ttcut_parent_mc: quiet history bonus min(ttcut_q_mul*depth - ttcut_q_sub, ttcut_q_max). */ \
    X(ttcut_parent_mc, 4, 1, 16) \
    X(ttcut_q_mul, 185, 0, 1024) \
    X(ttcut_q_sub, 81, 0, 1024) \
    X(ttcut_q_max, 1806, 0, 8000) \
    /* Same cutoff: continuation bonus min(ttcut_c_mul*depth - ttcut_c_sub, ttcut_c_max). */ \
    X(ttcut_c_mul, 108, 0, 1024) \
    X(ttcut_c_sub, 56, 0, 1024) \
    X(ttcut_c_max, 1365, 0, 8000) \
    /* Return the TT cutoff only when halfmove clock < ttcut_rule50_max. */ \
    X(ttcut_rule50_max, 90, 20, 100) \
    /* ==== edh_: eval-difference history, item 6 ==== */ \
    /* bonus = clamp(edh_mul * -(eval + parent_eval) / edh_div, edh_min, edh_max); edh_min is signed. */ \
    X(edh_mul, 819, 0, 4096) \
    X(edh_div, 128, 1, 1024) \
    X(edh_min, -124, -4096, 0) \
    X(edh_max, 312, 0, 4096) \
    /* ==== hs_: hindsight depth adjustment, item 7 ==== */ \
    /* parent reduction >= hs_ext_min_reduction and eval + parent_eval < 0: depth + 1. */ \
    X(hs_ext_min_reduction, 2247, 0, 8192) \
    /* not tt_pv, depth >= hs_red_min_depth, parent reduction > 0, eval + parent_eval > hs_red_margin: depth - 1. */ \
    X(hs_red_min_depth, 2, 1, 12) \
    X(hs_red_margin, 59, 0, 512) \
    /* ==== razor_: razoring, item 10 ==== */ \
    /* estimated_score < alpha - razor_base - razor_mul*depth^2 and alpha < razor_alpha_max: qsearch. */ \
    X(razor_base, 299, 0, 2000) \
    X(razor_mul, 252, 0, 2000) \
    X(razor_alpha_max, 2048, 0, 8192) \
    /* ==== rfp_: reverse futility, item 11 ==== */ \
    /* margin = rfp_dsq_mul*depth^2/rfp_dsq_div + rfp_d_mul*depth - rfp_improving*improving + rfp_corr_mul*|correction|/rfp_corr_div + rfp_depth1*(depth == 1) - rfp_noattack*(no piece of ours attacked and not in check). */ \
    X(rfp_dsq_mul, 1125, 0, 8192) \
    X(rfp_dsq_div, 128, 1, 1024) \
    X(rfp_d_mul, 26, 0, 512) \
    X(rfp_improving, 77, 0, 512) \
    X(rfp_corr_mul, 519, 0, 4096) \
    X(rfp_corr_div, 1024, 1, 4096) \
    X(rfp_depth1, 32, 0, 512) \
    X(rfp_noattack, 64, 0, 512) \
    /* Return beta + (estimated_score - beta) / rfp_blend_div. */ \
    X(rfp_blend_div, 3, 1, 8) \
    /* ==== nmp_: null move, item 12 ==== */ \
    /* Condition: eval >= beta - nmp_depth_mul*depth + nmp_ttpv*tt_pv - nmp_impr_mul*improvement/nmp_impr_div + nmp_base. */ \
    X(nmp_depth_mul, 9, 0, 64) \
    X(nmp_ttpv, 126, 0, 1024) \
    X(nmp_impr_mul, 128, 0, 1024) \
    X(nmp_impr_div, 1024, 1, 4096) \
    X(nmp_base, 286, 0, 2048) \
    /* R = (nmp_r_base + nmp_r_depth*depth + nmp_r_diff_mul*clamp(estimated_score - beta, 0, nmp_r_diff_max)/nmp_r_diff_div) / nmp_r_div. */ \
    X(nmp_r_base, 5154, 1024, 16384) \
    X(nmp_r_depth, 271, 0, 1024) \
    X(nmp_r_diff_mul, 535, 0, 4096) \
    X(nmp_r_diff_max, 1073, 0, 8192) \
    X(nmp_r_diff_div, 128, 1, 1024) \
    X(nmp_r_div, 1024, 1, 4096) \
    /* Verification search at depth >= nmp_verify_depth with nmp_min_ply = ply + nmp_verify_mul*(depth - R)/nmp_verify_div. */ \
    X(nmp_verify_depth, 16, 4, 64) \
    X(nmp_verify_mul, 3, 1, 8) \
    X(nmp_verify_div, 4, 1, 8) \
    /* ==== pc_: ProbCut, item 13 ==== */ \
    /* probcut_beta = beta + pc_margin - pc_improving*improving. */ \
    X(pc_margin, 269, 0, 1024) \
    X(pc_improving, 72, 0, 512) \
    /* base = max(depth - pc_depth_sub, 0); probcut_depth = clamp(base - (score - probcut_beta)/pc_div, 0, base); adjusted_beta = probcut_beta + pc_adjust*(base - probcut_depth). */ \
    X(pc_depth_sub, 4, 0, 8) \
    X(pc_div, 295, 1, 2048) \
    X(pc_adjust, 282, 0, 2048) \
    /* ==== se_: singular extensions, item 14 ==== */ \
    /* potential_singularity = depth >= se_min_depth + tt_pv, tt_depth >= depth - se_tt_depth_margin; extension only when ply < se_ply_mult*root_depth. */ \
    X(se_min_depth, 5, 2, 16) \
    X(se_tt_depth_margin, 3, 0, 8) \
    X(se_ply_mult, 2, 1, 4) \
    /* double margin = se_double_pv*PV - se_double_quiet*(TT move quiet) - se_double_corr*|correction|/se_corr_div. */ \
    X(se_double_pv, 200, 0, 1024) \
    X(se_double_quiet, 16, 0, 512) \
    X(se_double_corr, 16, 0, 512) \
    /* triple margin = se_triple_pv*PV - se_triple_quiet*(TT move quiet) - se_triple_corr*|correction|/se_corr_div + se_triple_base. */ \
    X(se_triple_pv, 288, 0, 1024) \
    X(se_triple_quiet, 16, 0, 512) \
    X(se_triple_corr, 16, 0, 512) \
    X(se_triple_base, 32, 0, 512) \
    X(se_corr_div, 128, 1, 1024) \
    /* Negative extensions: tt_score >= beta gives -se_neg_ext; otherwise cut node gives -se_neg_ext_cut (both stored as positive magnitudes). */ \
    X(se_neg_ext, 2, 0, 4) \
    X(se_neg_ext_cut, 2, 0, 4) \
    /* ==== lmp_: late move pruning, item 16 ==== */ \
    /* limit = (lmp_base + lmp_lin*adj/lmp_adj_div + (lmp_quad + lmp_quad_lin*adj/lmp_adj_div)*depth^2) / lmp_div, adj = clamp(improvement, lmp_adj_min, lmp_adj_max); lmp_adj_min is signed. */ \
    X(lmp_base, 2515, 0, 16384) \
    X(lmp_lin, 130, 0, 1024) \
    X(lmp_quad, 946, 0, 8192) \
    X(lmp_quad_lin, 79, 0, 1024) \
    X(lmp_adj_div, 16, 1, 128) \
    X(lmp_div, 1024, 1, 4096) \
    X(lmp_adj_min, -100, -512, 0) \
    X(lmp_adj_max, 218, 0, 1024) \
    /* ==== fp_: quiet futility, item 16 ==== */ \
    /* value = eval + fp_depth_mul*depth + fp_hist_mul*history/fp_hist_div + fp_alpha_bonus*(eval >= alpha) + fp_base (fp_base is signed); applies at depth < fp_max_depth. */ \
    X(fp_depth_mul, 88, 0, 512) \
    X(fp_hist_mul, 63, 0, 512) \
    X(fp_hist_div, 1024, 1, 4096) \
    X(fp_alpha_bonus, 88, 0, 512) \
    X(fp_base, -114, -1024, 1024) \
    X(fp_max_depth, 14, 1, 32) \
    /* ==== bnfp_: bad-noisy futility, item 16 ==== */ \
    /* value = eval + bnfp_depth_mul*depth + bnfp_hist_mul*history/bnfp_hist_div + bnfp_victim_mul*victim/bnfp_victim_div + bnfp_base (bnfp_base is signed); applies at depth < bnfp_max_depth. */ \
    X(bnfp_depth_mul, 71, 0, 512) \
    X(bnfp_hist_mul, 69, 0, 512) \
    X(bnfp_hist_div, 1024, 1, 4096) \
    X(bnfp_victim_mul, 81, 0, 512) \
    X(bnfp_victim_div, 1024, 1, 4096) \
    X(bnfp_base, 25, -512, 512) \
    X(bnfp_max_depth, 12, 1, 32) \
    /* ==== see_: SEE pruning thresholds, item 16 (all signed, exactly as written in the sum) ==== */ \
    /* quiet threshold = min(see_q_dsq*depth^2 + see_q_d*depth + see_q_hist*history/1024 + see_q_base, 0). */ \
    X(see_q_dsq, -16, -128, 0) \
    X(see_q_d, 52, 0, 256) \
    X(see_q_hist, -21, -128, 0) \
    X(see_q_base, 22, -256, 256) \
    /* noisy threshold = min(see_n_dsq*depth^2 + see_n_d*depth + see_n_hist*history/1024 + see_n_base, 0). */ \
    X(see_n_dsq, -8, -128, 0) \
    X(see_n_d, -36, -256, 0) \
    X(see_n_hist, -32, -128, 0) \
    X(see_n_base, 11, -256, 256) \
    /* ==== lmr_: late move reductions (ply1024), items 18 and 20 ==== */ \
    /* Applies at depth >= lmr_min_depth and move_count >= lmr_min_move_count. */ \
    X(lmr_min_depth, 2, 1, 8) \
    X(lmr_min_move_count, 2, 1, 8) \
    /* r = lmr_log_mul*floor(log2(move_count))*floor(log2(depth)) - lmr_mc_mul*move_count - lmr_corr_mul*|correction|/lmr_corr_div + lmr_alpha_raises*alpha_raises. */ \
    X(lmr_log_mul, 250, 0, 1024) \
    X(lmr_mc_mul, 65, 0, 512) \
    X(lmr_corr_mul, 3183, 0, 16384) \
    X(lmr_corr_div, 1024, 1, 4096) \
    X(lmr_alpha_raises, 1300, 0, 8192) \
    /* quiet: r += lmr_quiet_base - lmr_quiet_hist*history/1024; noisy: r += lmr_noisy_base - lmr_noisy_hist*history/1024. */ \
    X(lmr_quiet_base, 1972, 0, 8192) \
    X(lmr_quiet_hist, 154, 0, 1024) \
    X(lmr_noisy_base, 1452, 0, 8192) \
    X(lmr_noisy_hist, 109, 0, 1024) \
    /* PV node: r -= lmr_pv_base + lmr_pv_delta*(beta - alpha)/root_delta. */ \
    X(lmr_pv_base, 411, 0, 4096) \
    X(lmr_pv_delta, 421, 0, 4096) \
    /* tt_pv: r -= lmr_ttpv_base + lmr_ttpv_alpha*(tt_score > alpha) + lmr_ttpv_depth*(tt_depth >= depth). */ \
    X(lmr_ttpv_base, 371, 0, 4096) \
    X(lmr_ttpv_alpha, 656, 0, 4096) \
    X(lmr_ttpv_depth, 824, 0, 4096) \
    /* capture on the recapture square: r -= lmr_recapture. */ \
    X(lmr_recapture, 910, 0, 4096) \
    /* not tt_pv and cut node: r += lmr_cut_base + lmr_cut_no_ttmove*(no TT move). */ \
    X(lmr_cut_base, 1762, 0, 8192) \
    X(lmr_cut_no_ttmove, 2116, 0, 8192) \
    /* not improving: r += min(lmr_noimp_base - lmr_noimp_mul*improvement/lmr_noimp_div, lmr_noimp_max). */ \
    X(lmr_noimp_base, 438, 0, 4096) \
    X(lmr_noimp_mul, 279, 0, 2048) \
    X(lmr_noimp_div, 128, 1, 1024) \
    X(lmr_noimp_max, 1288, 0, 8192) \
    /* gives check: r -= lmr_check. */ \
    X(lmr_check, 966, 0, 4096) \
    /* (ply+1).cutoff_count > lmr_child_cutoff_thresh: r += lmr_child_cutoff. */ \
    X(lmr_child_cutoff_thresh, 2, 0, 16) \
    X(lmr_child_cutoff, 1604, 0, 8192) \
    /* tt_score valid and < alpha: r += lmr_tt_below_alpha. */ \
    X(lmr_tt_below_alpha, 600, 0, 4096) \
    /* non-PV and parent reduction > r + lmr_parent_red_margin: r += lmr_parent_red_add. */ \
    X(lmr_parent_red_margin, 512, 0, 4096) \
    X(lmr_parent_red_add, 128, 0, 4096) \
    /* reduced = clamp(new_depth - r/1024, 1, new_depth + 1 + (r < lmr_extra_r and move_count <= lmr_extra_mc)) + lmr_pv_depth*PV; lmr_extra_r is signed. */ \
    X(lmr_extra_r, -3072, -16384, 0) \
    X(lmr_extra_mc, 3, 1, 16) \
    X(lmr_pv_depth, 2, 0, 4) \
    /* After score > alpha (not root): new_depth += (score > best + lmr_deeper_margin + lmr_deeper_mul*reduced); new_depth -= (score < best + lmr_shallower_margin + reduced). */ \
    X(lmr_deeper_margin, 50, 0, 512) \
    X(lmr_deeper_mul, 4, 0, 16) \
    X(lmr_shallower_margin, 5, 0, 512) \
    /* ==== fds_: full-depth zero-window search reductions (ply1024), items 19 and 20 ==== */ \
    /* r = fds_log_mul*floor(log2(move_count))*floor(log2(depth)) - fds_mc_mul*move_count - fds_corr_mul*|correction|/1024. */ \
    X(fds_log_mul, 238, 0, 1024) \
    X(fds_mc_mul, 57, 0, 512) \
    X(fds_corr_mul, 2513, 0, 16384) \
    /* quiet: r += fds_quiet_base - fds_quiet_hist*history/1024; noisy: r += fds_noisy_base - fds_noisy_hist*history/1024. */ \
    X(fds_quiet_base, 1427, 0, 8192) \
    X(fds_quiet_hist, 158, 0, 1024) \
    X(fds_noisy_base, 1098, 0, 8192) \
    X(fds_noisy_hist, 65, 0, 1024) \
    /* tt_pv: r -= fds_ttpv_base + fds_ttpv_depth*(tt_depth >= depth). */ \
    X(fds_ttpv_base, 897, 0, 4096) \
    X(fds_ttpv_depth, 1127, 0, 4096) \
    /* not tt_pv and cut node: r += fds_cut_base + fds_cut_no_ttmove*(no TT move). */ \
    X(fds_cut_base, 1450, 0, 8192) \
    X(fds_cut_no_ttmove, 2200, 0, 8192) \
    /* not improving: r += min(fds_noimp_base - fds_noimp_mul*improvement/128, fds_noimp_max). */ \
    X(fds_noimp_base, 454, 0, 4096) \
    X(fds_noimp_mul, 254, 0, 2048) \
    X(fds_noimp_max, 1368, 0, 8192) \
    /* (ply+1).cutoff_count > fds_child_cutoff_thresh: r += fds_child_cutoff. */ \
    X(fds_child_cutoff_thresh, 2, 0, 16) \
    X(fds_child_cutoff, 1452, 0, 8192) \
    /* the move is the TT move: r -= fds_ttmove. */ \
    X(fds_ttmove, 3316, 0, 16384) \
    /* parent reduction > r + fds_parent_red_margin: r += fds_parent_red_add. */ \
    X(fds_parent_red_margin, 512, 0, 4096) \
    X(fds_parent_red_add, 128, 0, 4096) \
    /* search depth = new_depth - (r >= fds_thresh1) - (r >= fds_thresh2 and new_depth >= fds_thresh2_min_depth). */ \
    X(fds_thresh1, 3072, 1024, 16384) \
    X(fds_thresh2, 5687, 1024, 16384) \
    X(fds_thresh2_min_depth, 3, 1, 8) \
    /* PV search: the TT move with tt_depth > fds_ttmove_tt_depth at root_depth > fds_ttmove_root_depth keeps new_depth >= 1. */ \
    X(fds_ttmove_tt_depth, 1, 0, 8) \
    X(fds_ttmove_root_depth, 8, 0, 32) \
    /* ==== hist_: history bonus and malus formulas, item 23 ==== */ \
    /* noisy bonus = min(hist_nb_mul*depth, hist_nb_max) - hist_nb_sub - hist_nb_cut*cut_node. */ \
    X(hist_nb_mul, 106, 0, 1024) \
    X(hist_nb_max, 808, 0, 8192) \
    X(hist_nb_sub, 54, 0, 1024) \
    X(hist_nb_cut, 80, 0, 1024) \
    /* noisy malus = min(hist_nm_mul*depth, hist_nm_max) - hist_nm_sub - hist_nm_tried*(noisy moves tried). */ \
    X(hist_nm_mul, 164, 0, 1024) \
    X(hist_nm_max, 1329, 0, 8192) \
    X(hist_nm_sub, 52, 0, 1024) \
    X(hist_nm_tried, 23, 0, 256) \
    /* quiet bonus = min(hist_qb_mul*depth, hist_qb_max) - hist_qb_sub - hist_qb_cut*cut_node. */ \
    X(hist_qb_mul, 172, 0, 1024) \
    X(hist_qb_max, 1459, 0, 8192) \
    X(hist_qb_sub, 78, 0, 1024) \
    X(hist_qb_cut, 54, 0, 1024) \
    /* quiet malus = min(hist_qm_mul*depth, hist_qm_max) - hist_qm_sub - hist_qm_tried*(quiets tried). */ \
    X(hist_qm_mul, 144, 0, 1024) \
    X(hist_qm_max, 1064, 0, 8192) \
    X(hist_qm_sub, 45, 0, 1024) \
    X(hist_qm_tried, 39, 0, 256) \
    /* continuation bonus = min(hist_cb_mul*depth, hist_cb_max) - hist_cb_sub - hist_cb_cut*cut_node. */ \
    X(hist_cb_mul, 108, 0, 1024) \
    X(hist_cb_max, 977, 0, 8192) \
    X(hist_cb_sub, 67, 0, 1024) \
    X(hist_cb_cut, 52, 0, 1024) \
    /* continuation malus = min(hist_cm_mul*depth, hist_cm_max) - hist_cm_sub - hist_cm_tried*(quiets tried). */ \
    X(hist_cm_mul, 352, 0, 2048) \
    X(hist_cm_max, 868, 0, 8192) \
    X(hist_cm_sub, 47, 0, 1024) \
    X(hist_cm_tried, 19, 0, 256) \
    /* parent move quiet and its first move: parent continuation histories get -min(hist_pf_mul*depth - hist_pf_sub, hist_pf_max). */ \
    X(hist_pf_mul, 86, 0, 1024) \
    X(hist_pf_sub, 60, 0, 1024) \
    X(hist_pf_max, 771, 0, 8192) \
    /* best move quiet, failed high, needed more than one search: continuation bonus min(hist_re_mul*depth - hist_re_sub, hist_re_max). */ \
    X(hist_re_mul, 201, 0, 1024) \
    X(hist_re_sub, 86, 0, 1024) \
    X(hist_re_max, 1634, 0, 8192) \
    /* ==== pcm_: prior-countermove bonus on a fail low, item 24 ==== */ \
    /* factor = pcm_base + pcm_depth*(depth > pcm_depth_thresh) + pcm_mc*(parent move_count > pcm_mc_thresh) + pcm_ttmove*(parent move was its TT move) + pcm_eval*(not in check and best <= min(eval, raw) - pcm_eval_margin) + pcm_parent*(parent eval valid and best <= -parent_eval - pcm_parent_margin). */ \
    X(pcm_base, 95, 0, 1024) \
    X(pcm_depth, 156, 0, 1024) \
    X(pcm_depth_thresh, 5, 0, 16) \
    X(pcm_mc, 215, 0, 1024) \
    X(pcm_mc_thresh, 8, 0, 32) \
    X(pcm_ttmove, 113, 0, 1024) \
    X(pcm_eval, 156, 0, 1024) \
    X(pcm_eval_margin, 96, 0, 512) \
    X(pcm_parent, 317, 0, 1024) \
    X(pcm_parent_margin, 120, 0, 512) \
    /* parent quiet-history bonus = factor * min(pcm_bonus_mul*depth - pcm_bonus_sub, pcm_bonus_max) / pcm_bonus_div. */ \
    X(pcm_bonus_mul, 153, 0, 1024) \
    X(pcm_bonus_sub, 34, 0, 1024) \
    X(pcm_bonus_max, 2474, 0, 8192) \
    X(pcm_bonus_div, 128, 1, 1024) \
    /* continuation entry [ply-2 table][parent piece, to] gets min(pcm_cont_mul*depth - pcm_cont_sub, pcm_cont_max). */ \
    X(pcm_cont_mul, 156, 0, 1024) \
    X(pcm_cont_sub, 38, 0, 1024) \
    X(pcm_cont_max, 1169, 0, 8192) \
    /* parent move noisy: its noisy history gets +pcm_noisy. */ \
    X(pcm_noisy, 60, 0, 1024) \
    /* ==== qs_: quiescence search, 4.3 ==== */ \
    /* Stand-pat cutoff returns beta + (best - beta)/qs_standpat_div; a final fail high returns (best + beta)/qs_final_div. */ \
    X(qs_standpat_div, 3, 1, 8) \
    X(qs_final_div, 2, 1, 8) \
    /* Non-PV, not a recapture, move_count >= qs_mc_limit and not a direct check: break. */ \
    X(qs_mc_limit, 3, 1, 16) \
    /* Not in check, not a recapture, best + qs_fut_victim*victim/qs_fut_victim_div + qs_fut_base <= alpha and SEE < qs_fut_see: skip. */ \
    X(qs_fut_victim, 42, 0, 512) \
    X(qs_fut_victim_div, 128, 1, 1024) \
    X(qs_fut_base, 104, 0, 1024) \
    X(qs_fut_see, 1, -8, 8) \
    /* SEE < -qs_see_margin: skip. */ \
    X(qs_see_margin, 81, 0, 512) \
    /* ==== mp_: move picker, 4.5 ==== */ \
    /* Noisy score = mp_victim_mul*victim_value + noisy history; good when SEE >= -score/mp_noisy_see_div + mp_noisy_see_add. */ \
    X(mp_victim_mul, 16, 0, 128) \
    X(mp_noisy_see_div, 46, 1, 512) \
    X(mp_noisy_see_add, 109, 0, 1024) \
    /* Quiet escape bonus: queen attacked by a rook or less / rook attacked by a minor or pawn / minor attacked by a pawn. */ \
    X(mp_esc_queen, 20000, 0, 40000) \
    X(mp_esc_rook, 10000, 0, 40000) \
    X(mp_esc_minor, 4000, 0, 40000) \
    /* Quiet direct-check bonus. */ \
    X(mp_check_bonus, 10000, 0, 40000) \
    /* ==== tt_: transposition-table replacement ==== */ \
    /* Victim on a miss = lowest depth8 - tt_age_weight*age (age in generations). */ \
    X(tt_age_weight, 4, 1, 32) \
    /* A same-position write is skipped when not forced and new_depth + tt_replace_depth_margin + 2*pv <= old_depth and same generation. */ \
    X(tt_replace_depth_margin, 4, 0, 12) \
    /* ==== tm_: time management, 4.1 (profile 0 = Reckless, 1 = Stockfish) ==== */ \
    /* 0 = Reckless bounds and soft-stop multiplier; 1 = Stockfish allocation and stop rule. */ \
    X(tm_profile, 0, 0, 1) \
    /* nodes_factor = max(tm_nodes_base - tm_nodes_mul*bestMoveNodes/totalNodes, tm_nodes_min); all x10000. */ \
    X(tm_nodes_base, 27168, 10000, 50000) \
    X(tm_nodes_mul, 22669, 0, 50000) \
    X(tm_nodes_min, 5630, 1000, 10000) \
    /* pv_stability = max(tm_pvstab_base - tm_pvstab_step*(iterations with the same best move), tm_pvstab_min); all x1000. */ \
    X(tm_pvstab_base, 1250, 500, 3000) \
    X(tm_pvstab_step, 50, 0, 200) \
    X(tm_pvstab_min, 850, 300, 2000) \
    /* eval_stability = max(tm_evalstab_base - tm_evalstab_step*(iterations with |score - avg| < tm_evalstab_window), tm_evalstab_min); base, step, min x1000. */ \
    X(tm_evalstab_base, 1200, 500, 3000) \
    X(tm_evalstab_step, 40, 0, 200) \
    X(tm_evalstab_min, 880, 300, 2000) \
    X(tm_evalstab_window, 12, 1, 100) \
    /* score_trend = clamp(tm_trend_base + tm_trend_step*(previous best score - score), tm_trend_min, tm_trend_max), all x1000 (step per score unit). */ \
    X(tm_trend_base, 800, 300, 2000) \
    X(tm_trend_step, 50, 0, 200) \
    X(tm_trend_min, 800, 300, 2000) \
    X(tm_trend_max, 1450, 800, 4000) \
    /* best_move_stability = 1 + bestMoveChanges/tm_bmchange_div (changes halve each iteration). */ \
    X(tm_bmchange_div, 4, 1, 16) \
    /* Increment clock: soft = (tm_soft_base + tm_soft_slope*(1 - exp(-tm_soft_decay*fullmove)))*(time - overhead) + tm_inc_pct*inc; soft_base, soft_slope, soft_decay x1000, tm_inc_pct percent. */ \
    X(tm_soft_base, 24, 1, 200) \
    X(tm_soft_slope, 42, 0, 200) \
    X(tm_soft_decay, 45, 1, 500) \
    X(tm_inc_pct, 75, 0, 200) \
    /* hard = (tm_hard_pct/1000)*(time - overhead) + tm_inc_pct*inc; both capped at time - overhead, then minus tm_reserve_ms. */ \
    X(tm_hard_pct, 742, 100, 1000) \
    X(tm_reserve_ms, 15, 0, 500) \
    /* Moves-to-go: base = time/moves + tm_inc_pct*inc; soft = base; hard = tm_mtg_hard_mult*base. */ \
    X(tm_mtg_hard_mult, 5, 1, 20) \
    /* ==== o2o_: optimisation pass 2, ordering, table, time (every switch is 0 = off by default) ==== */ \
    /* Quiet ordering: a queen, rook, knight or bishop moving TO a square attacked by a lesser enemy piece (the escape-bonus classes) gets -o2o_mp_to_queen / -o2o_mp_to_rook / -o2o_mp_to_minor instead of its escape bonus. */ \
    X(o2o_mp_to_danger, 0, 0, 1) \
    X(o2o_mp_to_queen, 20000, 0, 40000) \
    X(o2o_mp_to_rook, 10000, 0, 40000) \
    X(o2o_mp_to_minor, 4000, 0, 40000) \
    /* Quiet ordering: a pawn, knight, bishop or rook whose to-square attacks a more valuable enemy piece (pawn: N, B, R, Q; knight, bishop: R, Q; rook: Q) gets +o2o_mp_attack_value, unless the to-square is in the lesser-attacker map of its type (knight, bishop: enemy pawns; rook: enemy pawns and minors). */ \
    X(o2o_mp_attack, 0, 0, 1) \
    X(o2o_mp_attack_value, 6000, 0, 40000) \
    /* History: the bonus and malus magnitudes of hist_* (noisy, quiet, continuation) are floored at 0, so a malus never rewards and a bonus never punishes. */ \
    X(o2o_hist_sign_floor, 0, 0, 1) \
    /* TT: a write that the skip rule drops still stores its (non-none) best move in the entry of the same position. */ \
    X(o2o_tt_move_on_skip, 0, 0, 1) \
    /* Profile 0, movestogo > 1: the hard limit is at most o2o_tm_mtg_hard_pct percent of (time - overhead), before the reserve. */ \
    X(o2o_tm_mtg_cap, 0, 0, 1) \
    X(o2o_tm_mtg_hard_pct, 60, 20, 100) \
    /* go movetime: the soft limit never stops the search (one legal move still stops at once); the movetime itself stops it. */ \
    X(o2o_tm_movetime_full, 0, 0, 1) \
    /* ==== sf_: Stockfish 19 extras (every switch is 0 = off by default) ==== */ \
    /* IIR: PV or cut node, depth >= sf_iir_min_depth, no TT move: depth -= sf_iir_reduction. */ \
    X(sf_iir, 0, 0, 1) \
    X(sf_iir_min_depth, 6, 1, 20) \
    X(sf_iir_reduction, 1, 1, 4) \
    /* small ProbCut: TT lower bound, tt_depth >= depth - sf_spc_depth_margin, tt_score >= beta + sf_spc_margin: return beta + sf_spc_margin. */ \
    X(sf_small_probcut, 0, 0, 1) \
    X(sf_spc_margin, 428, 0, 2048) \
    X(sf_spc_depth_margin, 4, 0, 16) \
    /* TT cutoff verification: at depth >= sf_ttv_min_depth probe the child before returning; applies while halfmove < sf_ttv_rule50. */ \
    X(sf_tt_cutoff_verify, 0, 0, 1) \
    X(sf_ttv_min_depth, 7, 1, 30) \
    X(sf_ttv_rule50, 96, 20, 100) \
    /* J.4 capture futility: not a check, lmr_depth < sf_cf_max_lmr_depth, eval + sf_cf_base + sf_cf_lmr*lmr_depth + victim + sf_cf_hist*noisy_history/sf_cf_hist_div <= alpha: skip. */ \
    X(sf_capture_futility, 0, 0, 1) \
    X(sf_cf_max_lmr_depth, 8, 1, 30) \
    X(sf_cf_base, 234, 0, 1024) \
    X(sf_cf_lmr, 247, 0, 1024) \
    X(sf_cf_hist, 134, 0, 1024) \
    X(sf_cf_hist_div, 1024, 1, 4096) \
    /* shuffle guard: quiet move, rule50 >= sf_shuffle_rule50, >= sf_shuffle_null_plies plies since a null move, ply >= sf_shuffle_min_ply, from-square chain over the last two own moves: no singular search. */ \
    X(sf_shuffle_guard, 0, 0, 1) \
    X(sf_shuffle_rule50, 10, 0, 100) \
    X(sf_shuffle_null_plies, 6, 0, 30) \
    X(sf_shuffle_min_ply, 20, 0, 100) \
    /* J.6 TT-move history: the double margin loses sf_ttmh_double_mul*tt_move_history/sf_ttmh_double_div. */ \
    X(sf_ttmove_history, 0, 0, 1) \
    X(sf_ttmh_double_mul, 1175, 0, 8192) \
    X(sf_ttmh_double_div, 114178, 1, 1000000) \
    /* Multi-cut: tt_move_history gets -(sf_ttmh_mc_base + sf_ttmh_mc_depth*depth). Non-PV stats: tt_move_history gets +sf_ttmh_good if best == TT move, else -sf_ttmh_bad. */ \
    X(sf_ttmh_mc_base, 421, 0, 2048) \
    X(sf_ttmh_mc_depth, 110, 0, 1024) \
    X(sf_ttmh_good, 918, 0, 4096) \
    X(sf_ttmh_bad, 747, 0, 4096) \
    /* tie break: a move EQUAL to the best replaces it at ply + sf_tie_ply >= root_depth when (nodes & sf_tie_mask) == 0. */ \
    X(sf_tie_break, 0, 0, 1) \
    X(sf_tie_mask, 14, 0, 255) \
    X(sf_tie_ply, 2, 0, 8) \
    /* alpha-raise depth: after an alpha raise at sf_ar_min_depth < depth < sf_ar_max_depth (non-decisive score), depth -= sf_ar_reduction. */ \
    X(sf_alpha_raise_depth, 0, 0, 1) \
    X(sf_ar_min_depth, 3, 0, 16) \
    X(sf_ar_max_depth, 12, 2, 40) \
    X(sf_ar_reduction, 3, 1, 6) \
    /* J.9 pawn history: quiet ordering score += sf_ph_mul*pawn_history; updated with bonus*(bonus > sf_ph_thresh ? sf_ph_pos : sf_ph_neg)/1024; sf_ph_thresh is signed. */ \
    X(sf_pawn_history, 0, 0, 1) \
    X(sf_ph_mul, 2, 0, 8) \
    X(sf_ph_pos, 1104, 0, 4096) \
    X(sf_ph_neg, 459, 0, 4096) \
    X(sf_ph_thresh, -4, -64, 64) \
    /* J.9 low-ply history: quiet ordering score += sf_lp_mul*low_ply_history/(1 + ply) for ply < kLowPlyCount; updated with bonus*sf_lp_upd/1024; cleared to sf_lp_fill. */ \
    X(sf_low_ply_history, 0, 0, 1) \
    X(sf_lp_mul, 8, 0, 32) \
    X(sf_lp_upd, 712, 0, 4096) \
    X(sf_lp_fill, 102, 0, 1024) \
    /* J.10 six-ply continuation update: with b = bonus*sf_cont_scale/1024, the entry of ply k (1..6) gets b*sf_cont_w<k>*sf_cont_m<count>/65536 + sf_cont_ply_bonus*(k <= 2), where count = number of earlier entries of this update that were already positive. */ \
    X(sf_cont_six_plies, 0, 0, 1) \
    X(sf_cont_scale, 750, 0, 4096) \
    X(sf_cont_w1, 520, 0, 2048) \
    X(sf_cont_w2, 390, 0, 2048) \
    X(sf_cont_w3, 145, 0, 2048) \
    X(sf_cont_w4, 251, 0, 2048) \
    X(sf_cont_w5, 66, 0, 2048) \
    X(sf_cont_w6, 209, 0, 2048) \
    X(sf_cont_m0, 94, 0, 256) \
    X(sf_cont_m1, 103, 0, 256) \
    X(sf_cont_m2, 110, 0, 256) \
    X(sf_cont_m3, 106, 0, 256) \
    X(sf_cont_m4, 119, 0, 256) \
    X(sf_cont_m5, 126, 0, 256) \
    X(sf_cont_m6, 121, 0, 256) \
    X(sf_cont_ply_bonus, 73, 0, 512) \
    /* After an LMR re-search that raised alpha, the move's continuation histories get +sf_cont_lmr_bonus (always positive). */ \
    X(sf_cont_lmr_bonus, 1334, 0, 4096) \
    /* TT aging: entries of depth >= sf_tta_min_depth that are not exact and hold a decisive score lose sf_tta_drop depth on a skipped write; a bound-mismatch cutoff at depth > sf_tta_mismatch_depth penalizes the entry by sf_tta_penalty. */ \
    X(sf_tt_aging, 0, 0, 1) \
    X(sf_tta_min_depth, 5, 1, 30) \
    X(sf_tta_drop, 1, 1, 4) \
    X(sf_tta_mismatch_depth, 5, 1, 30) \
    X(sf_tta_penalty, 1, 1, 4) \
    /* ==== sf_tm_: Stockfish time constants (used when tm_profile = 1); fixed point as noted per entry ==== */ \
    /* mtg = sf_tm_mtg (without movestogo); timeLeft = time + inc*(mtg-1) - overhead*(2+mtg). */ \
    X(sf_tm_mtg, 50, 10, 100) \
    /* originalTimeAdjust = (sf_tm_adj_mul*log10(timeLeft) - sf_tm_adj_sub) / 10000, both x10000. */ \
    X(sf_tm_adj_mul, 3272, 0, 20000) \
    X(sf_tm_adj_sub, 4141, 0, 20000) \
    /* optConstant = min(sf_tm_optc_base + sf_tm_optc_mul*log10(time/1000), sf_tm_optc_max) / 1e8; all x1e8. */ \
    X(sf_tm_optc_base, 298690, 0, 2000000) \
    X(sf_tm_optc_mul, 33554, 0, 2000000) \
    X(sf_tm_optc_max, 490500, 0, 5000000) \
    /* maxConstant = max(sf_tm_maxc_base + sf_tm_maxc_mul*log10(time/1000), sf_tm_maxc_min) / 1e5; all x1e5. */ \
    X(sf_tm_maxc_base, 337440, 0, 2000000) \
    X(sf_tm_maxc_mul, 306080, 0, 2000000) \
    X(sf_tm_maxc_min, 314410, 0, 2000000) \
    /* optScale = min(sf_tm_opt_base + (ply + sf_tm_ply_off)^sf_tm_ply_exp * optConstant, sf_tm_opt_cap*time/timeLeft) * originalTimeAdjust; opt_base x1e6, ply_off x1e5, ply_exp x1e5, opt_cap x1e5. */ \
    X(sf_tm_opt_base, 12112, 0, 1000000) \
    X(sf_tm_ply_off, 322713, 0, 2000000) \
    X(sf_tm_ply_exp, 46866, 0, 200000) \
    X(sf_tm_opt_cap, 19404, 0, 100000) \
    /* maxScale = min(sf_tm_maxs_cap, maxConstant + ply/sf_tm_maxs_ply_div); maximum = max(optimum, min(sf_tm_max_time*time - overhead, maxScale*optimum)); maxs_cap x1e5, maxs_ply_div x1000, max_time x1e5. */ \
    X(sf_tm_maxs_cap, 687300, 0, 2000000) \
    X(sf_tm_maxs_ply_div, 12352, 1000, 100000) \
    X(sf_tm_max_time, 80970, 0, 100000) \
    /* With movestogo: optScale = min((sf_tm_mtg_opt + ply/sf_tm_mtg_ply_div)/mtg, sf_tm_mtg_opt*time/timeLeft), maxScale = sf_tm_mtg_max_base + sf_tm_mtg_max_mul*mtg; opt x1e5, ply_div x100, max_base x1e5, max_mul x1e5. */ \
    X(sf_tm_mtg_opt, 88000, 0, 200000) \
    X(sf_tm_mtg_ply_div, 11640, 100, 100000) \
    X(sf_tm_mtg_max_base, 130000, 0, 500000) \
    X(sf_tm_mtg_max_mul, 11000, 0, 100000) \
    /* Ponder on: optimum += optimum*sf_tm_ponder_pct/100. */ \
    X(sf_tm_ponder_pct, 25, 0, 200) \
    /* fallingEval = clamp((sf_tm_fall_base + sf_tm_fall_prev*(prevAvgScore - best) + sf_tm_fall_iter*(iterValue[i] - best))/10000, sf_tm_fall_min/1000, sf_tm_fall_max/1000); base, prev, iter x100 (1148 = 11.48), min, max x1000. */ \
    X(sf_tm_fall_base, 1148, 0, 10000) \
    X(sf_tm_fall_prev, 230, 0, 2000) \
    X(sf_tm_fall_iter, 110, 0, 2000) \
    X(sf_tm_fall_min, 576, 100, 2000) \
    X(sf_tm_fall_max, 1728, 500, 4000) \
    /* timeReduction = clamp(lerp(rootDepth - lastBestMoveDepth; sf_tm_tr_x0/100 .. sf_tm_tr_x1/100 -> sf_tm_tr_y0/1000 .. sf_tm_tr_y1/1000), sf_tm_tr_min/1000, sf_tm_tr_max/1000). */ \
    X(sf_tm_tr_x0, 496, 0, 5000) \
    X(sf_tm_tr_x1, 1879, 0, 5000) \
    X(sf_tm_tr_y0, 639, 100, 4000) \
    X(sf_tm_tr_y1, 1712, 100, 4000) \
    X(sf_tm_tr_min, 629, 100, 4000) \
    X(sf_tm_tr_max, 1544, 100, 4000) \
    /* reduction = (sf_tm_red_num + previousTimeReduction)/(sf_tm_red_den*timeReduction); both x1000. */ \
    X(sf_tm_red_num, 1468, 0, 10000) \
    X(sf_tm_red_den, 2284, 100, 10000) \
    /* bestMoveInstability = (sf_tm_inst_base + sf_tm_inst_mul*totBestMoveChanges/threads)/1000; both x1000. */ \
    X(sf_tm_inst_base, 1077, 0, 5000) \
    X(sf_tm_inst_mul, 2229, 0, 10000) \
    /* highBestMoveEffort = clamp(lerp(effort*100000/nodes; sf_tm_eff_x0 .. sf_tm_eff_x1 -> sf_tm_eff_y0/1000 .. sf_tm_eff_y1/1000), sf_tm_eff_min/1000, sf_tm_eff_max/1000). */ \
    X(sf_tm_eff_x0, 75800, 0, 100000) \
    X(sf_tm_eff_x1, 104510, 0, 200000) \
    X(sf_tm_eff_y0, 969, 100, 2000) \
    X(sf_tm_eff_y1, 714, 100, 2000) \
    X(sf_tm_eff_min, 693, 100, 2000) \
    X(sf_tm_eff_max, 838, 100, 2000) \
    /* One legal move: total time capped at sf_tm_single_ms. */ \
    X(sf_tm_single_ms, 500, 0, 5000) \
    /* ==== o2s_: optimisation pass 2, search (every switch is 0 = off by default) ==== */ \
    /* Fix: no razoring inside a singular re-search (its quiescence call ignores the excluded move and rewrites the node's stack entry). */ \
    X(o2s_fix_razor_singular, 0, 0, 1) \
    /* Fix: the null-move verification search leaves the node's stack entry as it found it. */ \
    X(o2s_fix_nmp_verify, 0, 0, 1) \
    /* Fix: no reverse futility pruning in check. */ \
    X(o2s_fix_rfp_in_check, 0, 0, 1) \
    /* Fix: in check the stack entry keeps static_eval = none; a usable TT score replaces only the node's own eval. */ \
    X(o2s_fix_check_stack_eval, 0, 0, 1) \
    /* Fix: a singular re-search that fails low gives no prior-countermove bonus to the parent's move. */ \
    X(o2s_fix_singular_pcm, 0, 0, 1) \
    /* Fix: a singular re-search does not update the histories of its best move and tried moves. */ \
    X(o2s_fix_singular_stats, 0, 0, 1) \
    /* Fix: a singular re-search does not update the correction history. */ \
    X(o2s_fix_singular_corr, 0, 0, 1) \
    /* Quiet history pruning: not in check, quiet, not a direct check, depth <= o2s_hp_max_depth and history < -o2s_hp_mul*depth: skip the move. */ \
    X(o2s_hist_prune, 0, 0, 1) \
    X(o2s_hp_max_depth, 4, 1, 16) \
    X(o2s_hp_mul, 3000, 0, 16384) \
    /* Null-move child: without a TT eval, raw eval = -(parent raw eval) + o2s_null_eval_tempo instead of a net evaluation. */ \
    X(o2s_null_eval, 0, 0, 1) \
    X(o2s_null_eval_tempo, 20, -100, 200) \
    /* LMR of a quiet move when the TT move is noisy: r += o2s_lmr_ttcap. */ \
    X(o2s_lmr_tt_capture, 0, 0, 1) \
    X(o2s_lmr_ttcap, 1024, 0, 4096) \
    /* Null move at every non-PV node, not only at cut nodes. */ \
    X(o2s_nmp_all_nodes, 0, 0, 1) \
    /* ==== kept unchanged ==== */ \
    /* Vote weight of a thread = (score - min_score + offset) * completed_depth. */ \
    X(smp_vote_offset, 14, 0, 100) \
    /* 1 = draw scores jitter by +-1 (draw_score()). */ \
    X(draw_jitter, 1, 0, 1) \
    /* 1 = use the small net (EvalFileSmall) when the material imbalance is large enough. */ \
    X(use_small_net, 0, 0, 1) \
    /* Material imbalance in pawns (P=1, N=B=3, R=5, Q=9) from which the small net is used. */ \
    X(small_net_threshold, 7, 3, 20) \
    /* ---- end of the parameter list ---- */

struct SearchParams {
#define MM_DECLARE_PARAM(name, def, lo, hi) int name = def;
    MM_SEARCH_PARAM_LIST(MM_DECLARE_PARAM)
#undef MM_DECLARE_PARAM
};

struct ParamDescriptor {
    std::string_view name;
    int SearchParams::*member;
    int default_value;
    int min_value;
    int max_value;
};

// One descriptor per parameter, in declaration order. SPSA and the UCI layer iterate this.
#define MM_DESCRIBE_PARAM(name, def, lo, hi) {#name, &SearchParams::name, def, lo, hi},
inline constexpr ParamDescriptor kParamDescriptors[] = {
    MM_SEARCH_PARAM_LIST(MM_DESCRIBE_PARAM)};
#undef MM_DESCRIBE_PARAM

inline constexpr std::size_t kParamCount = std::size(kParamDescriptors);

// ---- Global parameter block -----------------------------------------------------------------
//
// Two build modes. By default the block is a writable global (UCI setoption in tuning builds,
// the tests, the tools). With MINIMICE_CONST_PARAMS defined the block is a constexpr object
// holding the defaults: every params().x folds to its default at compile time, and a switch at
// 0 compiles to nothing. In that mode mutable_params() is deleted (a caller that writes
// parameters must be guarded by #if !defined(MINIMICE_CONST_PARAMS)) and set_param accepts
// only the default value. The macro must be defined for every translation unit that includes
// this header (a PUBLIC definition of the search library), because params() is an inline
// function. A tuning build needs writable parameters, so the two macros exclude each other.
#if defined(MINIMICE_TUNING) && defined(MINIMICE_CONST_PARAMS)
#error "MINIMICE_TUNING and MINIMICE_CONST_PARAMS cannot be combined: tuning needs writable search parameters"
#endif

#if defined(MINIMICE_CONST_PARAMS)
inline constexpr SearchParams kConstSearchParams{};

// Not constexpr on purpose: the optimiser folds every read of the constexpr block, while the
// conditions written with it stay non-constant expressions for the front end (no "conditional
// expression is constant" warnings).
[[nodiscard]] inline const SearchParams& params() noexcept { return kConstSearchParams; }
// Deleted: the parameters are compile-time constants in this build.
SearchParams& mutable_params() noexcept = delete;
#else
// Constant-initialised (no dynamic initialisation before CPU verification).
inline SearchParams g_search_params{};

[[nodiscard]] inline const SearchParams& params() noexcept { return g_search_params; }
// For the tuner and setoption only; never while a search runs.
[[nodiscard]] inline SearchParams& mutable_params() noexcept { return g_search_params; }
#endif

// Scales the raw NNUE output (cp) by params().eval_scale / 1024. Identity only at 1024; the default is 973.
// Truncates toward zero and stays clear of the mate-score range.
[[nodiscard]] inline Score scale_net_eval(Score raw) noexcept {
    const int scale = params().eval_scale;
    if (scale == 1024) return raw;
    const std::int64_t scaled = static_cast<std::int64_t>(raw) * scale / 1024;
    const std::int64_t limit = static_cast<std::int64_t>(kScoreMateInMaxPly) - 1;
    return static_cast<Score>(std::clamp(scaled, -limit, limit));
}

[[nodiscard]] inline const ParamDescriptor* find_param(std::string_view name) noexcept {
    for (const ParamDescriptor& descriptor : kParamDescriptors) {
        if (descriptor.name.size() != name.size()) continue;
        bool same = true;
        for (std::size_t i = 0; i < name.size(); ++i) {
            const auto lhs = static_cast<unsigned char>(descriptor.name[i]);
            const auto rhs = static_cast<unsigned char>(name[i]);
            const auto lower = [](unsigned char c) {
                return static_cast<unsigned char>(c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c);
            };
            if (lower(lhs) != lower(rhs)) {
                same = false;
                break;
            }
        }
        if (same) return &descriptor;
    }
    return nullptr;
}

// Sets one parameter by (case-insensitive) name. Fails loudly on an unknown name or a value
// outside [min, max]. With MINIMICE_CONST_PARAMS it also fails on any value other than the
// parameter's default (which it accepts and leaves in place).
[[nodiscard]] inline Result<void> set_param(std::string_view name, int value) {
    const ParamDescriptor* descriptor = find_param(name);
    if (descriptor == nullptr) {
        return Result<void>::fail("unknown search parameter '" + std::string(name) + "'");
    }
    if (value < descriptor->min_value || value > descriptor->max_value) {
        return Result<void>::fail("parameter '" + std::string(descriptor->name) +
                                  "' expects a value between " +
                                  std::to_string(descriptor->min_value) + " and " +
                                  std::to_string(descriptor->max_value));
    }
#if defined(MINIMICE_CONST_PARAMS)
    if (value != descriptor->default_value) {
        return Result<void>::fail("parameter '" + std::string(descriptor->name) +
                                  "' is a compile-time constant in this build "
                                  "(MINIMICE_CONST_PARAMS); only its default " +
                                  std::to_string(descriptor->default_value) + " is accepted");
    }
#else
    g_search_params.*(descriptor->member) = value;
#endif
    return Result<void>::ok();
}

}  // namespace mm::search
