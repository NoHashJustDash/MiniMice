// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "board/position.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"
#include "search/limits.h"
#include "search/search.h"
#include "search/tt.h"
#include "util/result.h"

namespace mm::search {

// What one thread contributes to the final best-move vote.
struct ThreadResult {
    Move best_move = Move::none();
    Score score = 0;
    int depth = 0;  // Worker::completed_depth()
};

// Technique: Lazy SMP best-thread selection by a depth- and score-weighted vote, Chessprogramming
// wiki ("Lazy SMP") and public forum write-ups of the idea in words; the formula below is
// MiniMice's own. Each thread votes for its best move with weight
//   (score - min_score + smp_vote_offset) * depth
// accumulated per distinct move. The result is the index of the thread whose move has the
// largest vote, preferring among that move's voters the one with the highest (depth, score);
// a thread whose score is a proven mate (is_win_mate_score) is preferred over votes (shortest
// mate wins), and threads that completed no iteration (depth 0) never win unless all did not.
// Pure function, unit-testable. `results` is non-empty; the main thread (index 0) wins ties.
[[nodiscard]] std::size_t select_best_thread(std::span<const ThreadResult> results) noexcept;

// UCI text. Defined in threads.cpp.
// "info depth D seldepth S multipv M score cp X|mate N [lowerbound|upperbound] nodes N nps N
//  hashfull H time T pv m1 m2 ..." (no trailing newline). mate N = +-((kScoreMate - |score| + 1) / 2).
// With the defaults of InfoStyle the output is byte-identical to the plain line. With show_wdl a
// " wdl W D L" field (per mille, side to move's view) follows the score and its bound; with
// normalize_eval "score cp" holds normalized_cp(). Both use `material` (wdl_material of the root).
struct InfoStyle {
    bool show_wdl = false;
    bool normalize_eval = false;
    int material = 58;
};
[[nodiscard]] std::string format_info_line(const SearchInfo& info, bool chess960,
                                           const InfoStyle& style = InfoStyle{});
// "bestmove m" or "bestmove m ponder p"; "bestmove 0000" when best is Move::none().
[[nodiscard]] std::string format_best_move_line(Move best, Move ponder, bool chess960);

// Pool of persistent search threads (thread 0 is the "main" search thread) plus the shared
// state. Threads are created by set_thread_count and PARK on a condition variable between
// searches; they are joined only when the count changes or the pool is destroyed. The command
// thread never searches: start_search returns immediately and the main search thread reports
// the result through the callbacks.
//
// Search lifecycle (single `go`):
//   1. start_search(): validates, copies the root position and limits into the shared state,
//      TT.new_search(), TimeManager::init, Worker::prepare on every worker, releases all threads.
//   2. All workers run Worker::run(). The main worker polls the clock and sets shared.stop when
//      its limits are reached; `stop()` and `ponderhit()` act from the command thread.
//   3. When the main worker's run() returns: if the search is infinite or pondering and not yet
//      stopped, the main thread WAITS (UCI forbids bestmove before `stop`/`ponderhit`). Then it
//      sets shared.stop, waits until every helper has parked, chooses the best thread with
//      select_best_thread, marks the pool idle, and finally calls on_best_move. So when the
//      GUI has received "bestmove", searching() is already false and a new `go` is accepted.
//   4. Root without legal moves: an info line (score mate 0 if in check, cp 0 otherwise) then
//      bestmove 0000, without running a search.
//
// Thread safety: all public methods are called from the single command thread, except
// that stop()/ponderhit() are also safe from the callbacks' thread.
class ThreadPool {
   public:
    // `tt` must outlive the pool.
    explicit ThreadPool(TranspositionTable& tt);
    ~ThreadPool();  // stops a running search, waits, joins all threads
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Changes the number of search threads (1..kMaxThreads), creating or joining threads and
    // Workers. Fails (loudly) while a search is running or for a count out of range.
    [[nodiscard]] Result<void> set_thread_count(std::size_t count);
    [[nodiscard]] std::size_t thread_count() const noexcept;

    // Sets the network and the kernel path used by every search. Fails while searching.
    [[nodiscard]] Result<void> set_network(std::shared_ptr<const nnue::Network> network,
                                           cpu::SimdPath path);

    // Sets (or, with a null pointer, removes) the optional small net for lopsided positions
    // (parameter use_small_net). Fails while searching.
    [[nodiscard]] Result<void> set_small_net(std::shared_ptr<const nnue::SmallNet> small_net);

    // Starts an asynchronous search of `root`. Fails (loudly, no search started) when a search
    // is already running, no network is set, or options are out of range. `root` is copied
    // before returning. `limits.ponder` starts the search in ponder mode.
    [[nodiscard]] Result<void> start_search(const Position& root, const SearchLimits& limits,
                                            const SearchOptions& options,
                                            SearchCallbacks callbacks);

    // Requests the running search to stop; returns immediately. Harmless when idle.
    void stop() noexcept;

    // Converts a ponder search into a normal one: clears the pondering flag and restarts the
    // clock (TimeManager::restart_clock). Fails when no ponder search is running.
    [[nodiscard]] Result<void> ponderhit();

    // Blocks until no search is running, including the best-move callback having returned.
    void wait();

    [[nodiscard]] bool searching() const noexcept;

    // ucinewgame: waits for idle, clears every worker's history and correction tables and the
    // transposition table (parallel, using thread_count() threads).
    void clear();

    // Nodes searched by all workers in the current or most recent search.
    [[nodiscard]] std::uint64_t nodes_total() const noexcept;

    // Sum of every worker's search statistics of the most recent search. Precondition: no search
    // is running. All zeros unless built with MINIMICE_SEARCH_STATS.
    [[nodiscard]] SearchStats search_stats() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mm::search
