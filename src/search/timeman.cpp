// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/timeman.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "search/params.h"

namespace mm::search {

namespace {

[[nodiscard]] std::int64_t now_ticks() noexcept {
    return static_cast<std::int64_t>(TimeManager::Clock::now().time_since_epoch().count());
}

[[nodiscard]] std::int64_t ms_since(std::int64_t start_ticks) noexcept {
    const TimeManager::Clock::duration delta{
        static_cast<TimeManager::Clock::rep>(now_ticks() - start_ticks)};
    const std::int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(delta).count();
    return std::max<std::int64_t>(0, ms);
}

[[nodiscard]] double dbl(int value) noexcept { return static_cast<double>(value); }

// Linear interpolation (and extrapolation) of x from [x0, x1] onto [y0, y1].
[[nodiscard]] double lerp_range(double x, double x0, double x1, double y0, double y1) noexcept {
    if (x1 == x0) return y0;
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
}

// Truncates a millisecond amount computed in floating point (negative and NaN give 0).
[[nodiscard]] std::int64_t to_ms(double value) noexcept {
    if (!(value > 0.0)) return 0;
    constexpr double kHuge = 4.0e18;
    return static_cast<std::int64_t>(std::min(value, kHuge));
}

}  // namespace

void TimeManager::new_game() noexcept {
    carried_score_ = kScoreNone;
    previous_score_ = kScoreNone;
    carried_average_ = kScoreNone;
    previous_average_ = kScoreNone;
    previous_time_reduction_ = 1.0;
    original_time_adjust_ = -1.0;
}

void TimeManager::init(const SearchLimits& limits, Color us, int game_ply,
                       int move_overhead_ms) noexcept {
    const SearchParams& p = params();
    const std::int64_t overhead = std::max<std::int64_t>(0, move_overhead_ms);

    previous_score_ = carried_score_;
    previous_average_ = carried_average_;

    prev_best_ = Move::none();
    same_best_count_ = 0;
    eval_stable_count_ = 0;
    last_best_move_depth_ = 0;
    iterations_ = 0;
    iter_values_.fill(0);
    time_limited_ = false;
    fixed_movetime_ = false;
    optimum_ms_ = 0;
    maximum_ms_ = 0;

    if (!limits.infinite) {
        if (limits.movetime.has_value()) {
            // Fixed time per move: use all of it, minus the GUI/transport overhead.
            const std::int64_t budget = std::max<std::int64_t>(1, *limits.movetime - overhead);
            optimum_ms_ = budget;
            maximum_ms_ = budget;
            time_limited_ = true;
            fixed_movetime_ = true;
        } else if (const auto remaining = limits.time_for(us); remaining.has_value()) {
            const std::int64_t time = std::max<std::int64_t>(1, *remaining);
            const std::int64_t inc = limits.inc_for(us).value_or(0);
            const std::int64_t avail = std::max<std::int64_t>(1, time - overhead);
            const double avail_d = static_cast<double>(avail);
            const double inc_d = static_cast<double>(inc);

            if (p.tm_profile == 0) {
                // Technique: time bounds from the clock, as in Reckless 0.9.0 (written from a
                // prose description).
                const double inc_part = dbl(p.tm_inc_pct) / 100.0 * inc_d;
                double soft = 0.0;
                double hard = 0.0;
                if (limits.movestogo.has_value()) {
                    const double mtg = static_cast<double>(std::max(1, *limits.movestogo));
                    const double base = avail_d / mtg + inc_part;
                    soft = base;
                    hard = dbl(p.tm_mtg_hard_mult) * base;
                    // A move that is not the last before the time control leaves time for the
                    // others: the hard limit is capped at a share of the clock.
                    if (p.o2o_tm_mtg_cap != 0 && *limits.movestogo > 1) {
                        hard = std::min(hard, dbl(p.o2o_tm_mtg_hard_pct) / 100.0 * avail_d);
                    }
                } else {
                    const double fullmove = static_cast<double>(game_ply / 2 + 1);
                    const double fraction =
                        dbl(p.tm_soft_base) / 1000.0 +
                        dbl(p.tm_soft_slope) / 1000.0 *
                            (1.0 - std::exp(-dbl(p.tm_soft_decay) / 1000.0 * fullmove));
                    soft = fraction * avail_d + inc_part;
                    hard = dbl(p.tm_hard_pct) / 1000.0 * avail_d + inc_part;
                }
                soft = std::min(soft, avail_d) - dbl(p.tm_reserve_ms);
                hard = std::min(hard, avail_d) - dbl(p.tm_reserve_ms);
                const std::int64_t hard_ms = std::max<std::int64_t>(1, to_ms(hard));
                const std::int64_t soft_ms = std::max<std::int64_t>(1, to_ms(soft));
                optimum_ms_ = std::min(soft_ms, hard_ms);
                maximum_ms_ = hard_ms;
            } else {
                // Technique: time allocation from the clock, as in Stockfish 19 (written from a
                // prose description).
                const double time_d = static_cast<double>(time);
                const double overhead_d = static_cast<double>(overhead);
                const double ply = static_cast<double>(game_ply);
                const bool has_mtg = limits.movestogo.has_value();

                std::int64_t mtg = p.sf_tm_mtg;
                if (has_mtg) {
                    mtg = std::min<std::int64_t>(*limits.movestogo, p.sf_tm_mtg);
                } else if (time < 1000) {
                    mtg = time * p.sf_tm_mtg / 1000;
                }
                mtg = std::max<std::int64_t>(1, mtg);
                const double mtg_d = static_cast<double>(mtg);

                const double time_left =
                    std::max(1.0, time_d + inc_d * (mtg_d - 1.0) - overhead_d * (2.0 + mtg_d));

                if (original_time_adjust_ < 0.0) {
                    original_time_adjust_ = dbl(p.sf_tm_adj_mul) / 1.0e4 * std::log10(time_left) -
                                            dbl(p.sf_tm_adj_sub) / 1.0e4;
                }

                double opt_scale = 0.0;
                double max_scale = 0.0;
                if (!has_mtg) {
                    const double time_s = time_d / 1000.0;
                    const double opt_constant =
                        std::min(dbl(p.sf_tm_optc_base) / 1.0e8 +
                                     dbl(p.sf_tm_optc_mul) / 1.0e8 * std::log10(time_s),
                                 dbl(p.sf_tm_optc_max) / 1.0e8);
                    const double max_constant =
                        std::max(dbl(p.sf_tm_maxc_base) / 1.0e5 +
                                     dbl(p.sf_tm_maxc_mul) / 1.0e5 * std::log10(time_s),
                                 dbl(p.sf_tm_maxc_min) / 1.0e5);
                    opt_scale = std::min(dbl(p.sf_tm_opt_base) / 1.0e6 +
                                             std::pow(ply + dbl(p.sf_tm_ply_off) / 1.0e5,
                                                      dbl(p.sf_tm_ply_exp) / 1.0e5) *
                                                 opt_constant,
                                         dbl(p.sf_tm_opt_cap) / 1.0e5 * time_d / time_left) *
                                original_time_adjust_;
                    max_scale = std::min(dbl(p.sf_tm_maxs_cap) / 1.0e5,
                                         max_constant + ply / (dbl(p.sf_tm_maxs_ply_div) / 1.0e3));
                } else {
                    opt_scale = std::min(
                        (dbl(p.sf_tm_mtg_opt) / 1.0e5 + ply / (dbl(p.sf_tm_mtg_ply_div) / 1.0e2)) /
                            mtg_d,
                        dbl(p.sf_tm_mtg_opt) / 1.0e5 * time_d / time_left);
                    max_scale = dbl(p.sf_tm_mtg_max_base) / 1.0e5 +
                                dbl(p.sf_tm_mtg_max_mul) / 1.0e5 * mtg_d;
                }

                double optimum = opt_scale * time_left;
                const double maximum =
                    std::max(optimum, std::min(dbl(p.sf_tm_max_time) / 1.0e5 * time_d - overhead_d,
                                               max_scale * optimum));
                if (limits.ponder) optimum += optimum * dbl(p.sf_tm_ponder_pct) / 100.0;

                const std::int64_t cap = std::max<std::int64_t>(1, time - overhead);
                const std::int64_t max_ms = std::clamp<std::int64_t>(to_ms(maximum), 1, cap);
                const std::int64_t opt_ms = std::clamp<std::int64_t>(to_ms(optimum), 1, cap);
                maximum_ms_ = max_ms;
                optimum_ms_ = std::min(opt_ms, max_ms);
            }
            time_limited_ = true;
        }
    }

    const std::int64_t now = now_ticks();
    search_start_ticks_.store(now, std::memory_order_relaxed);
    start_ticks_.store(now, std::memory_order_relaxed);
}

void TimeManager::restart_clock() noexcept {
    start_ticks_.store(now_ticks(), std::memory_order_relaxed);
}

std::int64_t TimeManager::elapsed_ms() const noexcept {
    return ms_since(search_start_ticks_.load(std::memory_order_relaxed));
}

std::int64_t TimeManager::budget_elapsed_ms() const noexcept {
    return ms_since(start_ticks_.load(std::memory_order_relaxed));
}

bool TimeManager::end_iteration(const IterationReport& report) noexcept {
    const SearchParams& p = params();

    // Iteration state, always updated.
    const bool first = prev_best_ == Move::none();
    const bool changed = first || !(report.best_move == prev_best_);
    same_best_count_ = changed ? 0 : same_best_count_ + 1;
    if (changed) last_best_move_depth_ = report.depth;
    const bool score_valid = report.score != kScoreNone;
    const bool average_valid = report.average_score != kScoreNone;
    if (score_valid && average_valid &&
        std::abs(report.score - report.average_score) < p.tm_evalstab_window) {
        ++eval_stable_count_;
    } else {
        eval_stable_count_ = 0;
    }
    prev_best_ = report.best_move;
    carried_score_ = report.score;
    carried_average_ = report.average_score;

    if (!time_limited_) return false;

    const bool single_move = report.legal_root_moves == 1;
    // go movetime asks for that much time: only the hard limit (the movetime) ends the search.
    if (p.o2o_tm_movetime_full != 0 && fixed_movetime_ && !single_move) return false;
    if (p.tm_profile == 0) {
        if (single_move) return true;
        if (report.depth <= 1) return false;

        // Technique: soft-limit multiplier from node share, best-move and eval stability, score
        // trend and best-move changes, as in Reckless 0.9.0.
        const double ratio = report.total_nodes == 0
                                 ? 0.0
                                 : static_cast<double>(report.best_move_nodes) /
                                       static_cast<double>(report.total_nodes);
        const double nodes_factor =
            std::max(dbl(p.tm_nodes_base) / 1.0e4 - dbl(p.tm_nodes_mul) / 1.0e4 * ratio,
                     dbl(p.tm_nodes_min) / 1.0e4);
        const double pv_stability =
            std::max(dbl(p.tm_pvstab_base) / 1.0e3 -
                         dbl(p.tm_pvstab_step) / 1.0e3 * static_cast<double>(same_best_count_),
                     dbl(p.tm_pvstab_min) / 1.0e3);
        const double eval_stability = std::max(
            dbl(p.tm_evalstab_base) / 1.0e3 -
                dbl(p.tm_evalstab_step) / 1.0e3 * static_cast<double>(eval_stable_count_),
            dbl(p.tm_evalstab_min) / 1.0e3);
        double score_trend = 1.0;
        if (previous_score_ != kScoreNone && score_valid) {
            score_trend = std::clamp(
                dbl(p.tm_trend_base) / 1.0e3 +
                    dbl(p.tm_trend_step) / 1.0e3 *
                        static_cast<double>(previous_score_ - report.score),
                dbl(p.tm_trend_min) / 1.0e3, dbl(p.tm_trend_max) / 1.0e3);
        }
        const double best_move_stability =
            1.0 + report.best_move_changes / dbl(std::max(1, p.tm_bmchange_div));

        const double soft = static_cast<double>(optimum_ms_) * nodes_factor * pv_stability *
                            eval_stability * score_trend * best_move_stability;
        const double capped = std::min(soft, static_cast<double>(maximum_ms_));
        return static_cast<double>(budget_elapsed_ms()) >= capped;
    }

    if (!single_move && report.depth <= 1) return false;

    // Technique: soft-limit total from falling eval, best-move depth, instability and effort, as
    // in Stockfish 19.
    const Score score = score_valid ? report.score : 0;
    const double score_d = static_cast<double>(score);
    const double prev_avg =
        previous_average_ != kScoreNone ? static_cast<double>(previous_average_) : score_d;
    const std::size_t slot = static_cast<std::size_t>(iterations_) % iter_values_.size();
    if (iterations_ == 0) {
        iter_values_.fill(previous_average_ != kScoreNone ? previous_average_ : score);
    }
    const double old_value = static_cast<double>(iter_values_[slot]);
    const double falling_eval =
        std::clamp((dbl(p.sf_tm_fall_base) / 100.0 +
                    dbl(p.sf_tm_fall_prev) / 100.0 * (prev_avg - score_d) +
                    dbl(p.sf_tm_fall_iter) / 100.0 * (old_value - score_d)) /
                       100.0,
                   dbl(p.sf_tm_fall_min) / 1.0e3, dbl(p.sf_tm_fall_max) / 1.0e3);
    iter_values_[slot] = score;
    ++iterations_;

    const double time_reduction = std::clamp(
        lerp_range(static_cast<double>(report.depth - last_best_move_depth_),
                   dbl(p.sf_tm_tr_x0) / 100.0, dbl(p.sf_tm_tr_x1) / 100.0,
                   dbl(p.sf_tm_tr_y0) / 1.0e3, dbl(p.sf_tm_tr_y1) / 1.0e3),
        dbl(p.sf_tm_tr_min) / 1.0e3, dbl(p.sf_tm_tr_max) / 1.0e3);
    const double reduction = (dbl(p.sf_tm_red_num) / 1.0e3 + previous_time_reduction_) /
                             (dbl(p.sf_tm_red_den) / 1.0e3 * time_reduction);
    const double instability =
        dbl(p.sf_tm_inst_base) / 1.0e3 + dbl(p.sf_tm_inst_mul) / 1.0e3 * report.best_move_changes /
                                             static_cast<double>(std::max(1, report.thread_count));
    const double effort = static_cast<double>(report.best_move_nodes) * 100000.0 /
                          static_cast<double>(std::max<std::uint64_t>(1, report.total_nodes));
    const double high_effort =
        std::clamp(lerp_range(effort, dbl(p.sf_tm_eff_x0), dbl(p.sf_tm_eff_x1),
                              dbl(p.sf_tm_eff_y0) / 1.0e3, dbl(p.sf_tm_eff_y1) / 1.0e3),
                   dbl(p.sf_tm_eff_min) / 1.0e3, dbl(p.sf_tm_eff_max) / 1.0e3);

    double total = static_cast<double>(optimum_ms_) * falling_eval * reduction * instability *
                   high_effort;
    previous_time_reduction_ = time_reduction;
    if (single_move) total = std::min(total, dbl(p.sf_tm_single_ms));

    const double limit = std::min(total, static_cast<double>(maximum_ms_));
    return static_cast<double>(budget_elapsed_ms()) > limit;
}

}  // namespace mm::search
