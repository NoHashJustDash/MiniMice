// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "board/types.h"
#include "search/limits.h"
#include "search/types.h"

namespace mm::search {

// Soft and hard time limits for one search.
//
// Technique: time management with an optimum ("soft") and a maximum ("hard") limit, the soft
// limit scaled after every iteration by search-stability factors, as in Reckless 0.9.0 (profile
// params().tm_profile == 0) or as in
// Stockfish 19 (profile 1). The exact
// formulas and fixed-point units of every constant are in the comments of params.h.
//
// Threading: init(), new_game() and restart_clock() are called from the command thread while no
// worker reads the manager (init before the worker threads are released; restart_clock on
// ponderhit, which is why the start times are atomic). end_iteration() is called only by the main
// worker. elapsed_ms(), should_stop_hard() and the getters are safe from any thread after init().
class TimeManager {
   public:
    using Clock = std::chrono::steady_clock;

    // Facts about a completed iteration of the main worker, for the soft-limit decision.
    struct IterationReport {
        int depth = 0;                         // completed iteration depth
        Move best_move = Move::none();         // best root move after the iteration
        Score score = kScoreNone;              // its score
        // Running mean of the completed scores of line 0 BEFORE this iteration's score is merged
        // (the centre of this iteration's aspiration window); kScoreNone when there was none.
        Score average_score = kScoreNone;
        std::uint64_t best_move_nodes = 0;     // nodes spent below the best root move (this iteration)
        std::uint64_t total_nodes = 0;         // nodes of the main worker this iteration
        double best_move_changes = 0.0;        // root best-move changes, halved every iteration (Worker::best_move_changes_)
        int legal_root_moves = 0;              // root moves searched (after the searchmoves filter)
        int thread_count = 1;                  // number of search threads (profile 1 divides the changes by it)
    };

    // ucinewgame: forgets what is carried between searches (the previous search's best score and
    // average, the previous time reduction, the once-per-game time adjustment).
    void new_game() noexcept;

    // Computes the limits and starts the clock at "now". `us` is the side to move at the root;
    // `game_ply` counts plies played in the game (0 at the start, i.e. 2*(fullmove-1) + (black?1:0)).
    // Also resets the per-search iteration state; what the previous search ended with is kept as
    // "previous search" data.
    void init(const SearchLimits& limits, Color us, int game_ply, int move_overhead_ms) noexcept;

    // Restarts the budget clock at "now" (called on ponderhit: the opponent's thinking time was
    // not ours to spend, so the budget starts when the ponder move is confirmed). The reporting
    // clock behind elapsed_ms() is not touched.
    void restart_clock() noexcept;

    // Milliseconds since init(): the search's wall time, for "info time" and "nps". Unaffected by
    // restart_clock().
    [[nodiscard]] std::int64_t elapsed_ms() const noexcept;

    // Milliseconds since the budget clock started (init(), or the last restart_clock()). Every
    // time-limit decision uses this one.
    [[nodiscard]] std::int64_t budget_elapsed_ms() const noexcept;

    // True when a time budget applies (clock or movetime); false for depth/nodes/infinite.
    [[nodiscard]] bool use_time_limits() const noexcept { return time_limited_; }
    [[nodiscard]] std::int64_t optimum_ms() const noexcept { return optimum_ms_; }
    [[nodiscard]] std::int64_t maximum_ms() const noexcept { return maximum_ms_; }

    // elapsed >= maximum. Always false when !use_time_limits(). The caller does not call it
    // while pondering.
    [[nodiscard]] bool should_stop_hard() const noexcept {
        return time_limited_ && budget_elapsed_ms() >= maximum_ms_;
    }

    // Records a completed iteration and returns true if the search should stop now (soft limit):
    //   * the iteration state (same-best-move count, eval-stability count, iteration scores, last
    //     best-move depth) is always updated, even when !use_time_limits();
    //   * never when !use_time_limits(); the first iteration (depth 1) never stops a search with
    //     more than one legal root move;
    //   * with exactly one legal root move: stop as soon as depth 1 has completed (profile 0) or
    //     cap the total at sf_tm_single_ms (profile 1);
    //   * otherwise (profile 0) stop when budget_elapsed_ms() >= optimum * nodes_factor *
    //     pv_stability * eval_stability * score_trend * best_move_stability, capped at
    //     maximum_ms(); (profile 1) stop when budget_elapsed_ms() > min(total, maximum_ms()) with
    //     total = optimum * fallingEval * timeReduction-based reduction * bestMoveInstability *
    //     highBestMoveEffort;
    //   * with params().o2o_tm_movetime_full on and go movetime, never (except the single-move
    //     rules above); the profile 1 iteration values are then not updated either.
    [[nodiscard]] bool end_iteration(const IterationReport& report) noexcept;

   private:
    std::atomic<std::int64_t> search_start_ticks_{0};  // start of the search (reporting clock)
    std::atomic<std::int64_t> start_ticks_{0};         // start of the budget clock
    std::int64_t optimum_ms_ = 0;
    std::int64_t maximum_ms_ = 0;
    bool time_limited_ = false;
    bool fixed_movetime_ = false;  // the limits come from go movetime

    // Per-search iteration state (reset by init).
    Move prev_best_ = Move::none();       // best move of the previous completed iteration
    int same_best_count_ = 0;             // consecutive iterations with an unchanged best move
    int eval_stable_count_ = 0;           // iterations with |score - average| < tm_evalstab_window
    int last_best_move_depth_ = 0;        // depth of the iteration in which the best move last changed
    int iterations_ = 0;                  // completed iterations reported so far
    std::array<Score, 4> iter_values_{};  // scores of the last four iterations (cyclic, index iterations_ % 4)

    // Carried between searches (cleared by new_game, kept by init).
    Score carried_score_ = kScoreNone;    // score of the last iteration reported so far
    Score carried_average_ = kScoreNone;  // its average_score
    Score previous_score_ = kScoreNone;   // carried_score_ as it was when init() ran: the "previous search's best score"
    Score previous_average_ = kScoreNone; // carried_average_ as it was when init() ran
    double previous_time_reduction_ = 1.0;  // profile 1: timeReduction of the previous search
    double original_time_adjust_ = -1.0;    // profile 1: once-per-game adjustment, < 0 = not yet computed
};

}  // namespace mm::search
