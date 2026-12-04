// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/threads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "nnue/kernels.h"
#include "search/params.h"
#include "search/wdl.h"

namespace mm::search {

namespace {

constexpr std::size_t kNoThread = static_cast<std::size_t>(-1);

// Vote weight of one thread: (score - min_score + smp_vote_offset) * completed depth.
[[nodiscard]] std::int64_t vote_weight(const ThreadResult& result, Score min_score,
                                       int offset) noexcept {
    return (static_cast<std::int64_t>(result.score) - static_cast<std::int64_t>(min_score) +
            static_cast<std::int64_t>(offset)) *
           static_cast<std::int64_t>(result.depth);
}

// Total vote that the move of thread `index` collects from every thread proposing it.
[[nodiscard]] std::int64_t votes_for_move_of(std::span<const ThreadResult> results,
                                             std::size_t index, Score min_score,
                                             int offset) noexcept {
    std::int64_t total = 0;
    for (const ThreadResult& other : results) {
        if (other.depth > 0 && other.best_move == results[index].best_move) {
            total += vote_weight(other, min_score, offset);
        }
    }
    return total;
}

[[nodiscard]] std::uint64_t nps_of(std::uint64_t nodes, std::int64_t time_ms) noexcept {
    const std::int64_t ms = std::max<std::int64_t>(1, time_ms);
    return nodes * 1000U / static_cast<std::uint64_t>(ms);
}

}  // namespace

// ---- Free functions -------------------------------------------------------------------------

std::size_t select_best_thread(std::span<const ThreadResult> results) noexcept {
    if (results.empty()) return 0;

    // Threads that completed no iteration carry no information; they never win unless nobody
    // completed one.
    bool any_eligible = false;
    Score min_score = kScoreInfinite;
    for (const ThreadResult& result : results) {
        if (result.depth <= 0) continue;
        any_eligible = true;
        min_score = std::min(min_score, result.score);
    }
    if (!any_eligible) return 0;

    // A proven mate beats every vote; the shortest mate (highest score) wins, lowest index on ties.
    std::size_t mate_thread = kNoThread;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].depth <= 0 || !is_win_mate_score(results[i].score)) continue;
        if (mate_thread == kNoThread || results[i].score > results[mate_thread].score) {
            mate_thread = i;
        }
    }
    if (mate_thread != kNoThread) return mate_thread;

    // Weighted vote. Threads are visited in index order, so the main thread wins vote ties; among
    // the voters of the winning move the deepest (then highest scoring) thread represents it.
    const int offset = params().smp_vote_offset;
    std::size_t best = kNoThread;
    std::int64_t best_votes = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].depth <= 0) continue;
        const std::int64_t votes = votes_for_move_of(results, i, min_score, offset);
        if (best == kNoThread || votes > best_votes) {
            best = i;
            best_votes = votes;
        } else if (votes == best_votes && results[i].best_move == results[best].best_move &&
                   (results[i].depth > results[best].depth ||
                    (results[i].depth == results[best].depth &&
                     results[i].score > results[best].score))) {
            best = i;
        }
    }

    // When the vote picked a line that is getting mated, prefer the thread that delays the mate
    // the longest (highest score), lowest index on ties.
    if (is_loss_mate_score(results[best].score)) {
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (results[i].depth > 0 && results[i].score > results[best].score) best = i;
        }
    }
    return best;
}

std::string format_info_line(const SearchInfo& info, bool chess960, const InfoStyle& style) {
    std::string line = "info depth " + std::to_string(info.depth);
    line += " seldepth " + std::to_string(info.sel_depth);
    line += " multipv " + std::to_string(info.multipv);
    if (is_mate_score(info.score)) {
        const int absolute = info.score < 0 ? -info.score : info.score;
        const int moves = (kScoreMate - absolute + 1) / 2;
        line += " score mate " + std::to_string(info.score < 0 ? -moves : moves);
    } else {
        const int shown =
            style.normalize_eval ? normalized_cp(info.score, style.material) : info.score;
        line += " score cp " + std::to_string(shown);
    }
    if (info.bound == Bound::Lower) {
        line += " lowerbound";
    } else if (info.bound == Bound::Upper) {
        line += " upperbound";
    }
    if (style.show_wdl) {
        const Wdl wdl = wdl_from_score(info.score, style.material);
        line += " wdl " + std::to_string(wdl.win) + ' ' + std::to_string(wdl.draw) + ' ' +
                std::to_string(wdl.loss);
    }
    line += " nodes " + std::to_string(info.nodes);
    line += " nps " + std::to_string(info.nps);
    line += " hashfull " + std::to_string(info.hashfull);
    line += " time " + std::to_string(info.time_ms);
    if (!info.pv.empty()) {
        line += " pv";
        for (const Move move : info.pv) {
            line += ' ';
            line += move_to_uci(move, chess960);
        }
    }
    return line;
}

std::string format_best_move_line(Move best, Move ponder, bool chess960) {
    if (best == Move::none()) return "bestmove 0000";
    std::string line = "bestmove " + move_to_uci(best, chess960);
    if (ponder != Move::none()) {
        line += " ponder ";
        line += move_to_uci(ponder, chess960);
    }
    return line;
}

// ---- ThreadPool implementation --------------------------------------------------------------

// Technique: Lazy SMP, Chessprogramming wiki ("Lazy SMP"): every thread searches the same root
// with its own private state and they cooperate only through the shared transposition table.
struct ThreadPool::Impl {
    explicit Impl(TranspositionTable& table) : shared(table) { shared.workers = &workers; }

    // ---- Shared by the pool and the threads. Fields below `mutex` are guarded by it unless
    // noted otherwise.
    SharedState shared;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    const nnue::KernelSet* kernels = nullptr;

    std::mutex mutex;
    std::condition_variable work_cv;     // wakes parked threads (new search or quit)
    std::condition_variable control_cv;  // wakes the main search thread (stop, ponderhit, helpers)
    std::condition_variable idle_cv;     // wakes wait()

    std::uint64_t epoch = 0;             // bumped once per search to release the threads
    bool quit = false;
    int helpers_running = 0;
    bool callback_active = false;
    bool root_empty = false;             // the root has no legal move
    bool root_in_check = false;
    std::atomic<bool> searching_flag{false};

    // ---- Control ---------------------------------------------------------------------------

    void join_threads() {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            quit = true;
        }
        work_cv.notify_all();
        for (std::thread& thread : threads) {
            if (thread.joinable()) thread.join();
        }
        threads.clear();
        const std::lock_guard<std::mutex> lock(mutex);
        quit = false;
    }

    void request_stop() noexcept {
        shared.stop.store(true, std::memory_order_relaxed);
        {
            // Taking the lock orders the flag before the main thread's predicate check, so the
            // notification cannot be lost.
            const std::lock_guard<std::mutex> lock(mutex);
        }
        control_cv.notify_all();
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lock(mutex);
        idle_cv.wait(lock, [this] {
            return !searching_flag.load(std::memory_order_relaxed) && !callback_active;
        });
    }

    // ---- Thread bodies ---------------------------------------------------------------------

    void thread_main(std::size_t index, std::uint64_t first_epoch) {
        std::uint64_t seen = first_epoch;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [&] { return quit || epoch != seen; });
                if (quit) return;
                seen = epoch;
            }
            if (index == 0) {
                main_search();
            } else {
                helper_search(index);
            }
        }
    }

    void helper_search(std::size_t index) {
        if (!root_empty) workers[index]->run();
        {
            const std::lock_guard<std::mutex> lock(mutex);
            --helpers_running;
        }
        control_cv.notify_all();
    }

    [[nodiscard]] SearchInfo make_final_info(const Worker& worker, const RootMove& root_move,
                                             std::array<Move, 1>& single_move) const {
        SearchInfo info;
        info.depth = std::max(1, worker.completed_depth());
        info.sel_depth = std::max(info.depth, root_move.sel_depth);
        info.multipv = 1;
        info.score = root_move.score;
        info.bound = Bound::Exact;
        info.nodes = shared.total_nodes();
        info.time_ms = shared.time.elapsed_ms();
        info.nps = nps_of(info.nodes, info.time_ms);
        info.hashfull = shared.tt.hashfull();
        if (root_move.pv.empty()) {
            single_move[0] = root_move.move;
            info.pv = std::span<const Move>(single_move);
        } else {
            info.pv = std::span<const Move>(root_move.pv);
        }
        return info;
    }

    void main_search() {
        // The callbacks are copied first: a new search may be started (and overwrite the shared
        // ones) as soon as the pool is marked idle, while the best-move callback is still running.
        const InfoCallback on_info = shared.callbacks.on_info;
        const BestMoveCallback on_best_move = shared.callbacks.on_best_move;
        const std::size_t count = workers.size();

        if (root_empty) {
            if (on_info) {
                SearchInfo info;
                info.depth = 0;
                info.sel_depth = 0;
                info.multipv = 1;
                info.score = root_in_check ? -kScoreMate : kScoreDraw;
                info.time_ms = shared.time.elapsed_ms();
                info.hashfull = shared.tt.hashfull();
                on_info(info);
            }
        } else {
            workers[0]->run();
        }

        // UCI forbids "bestmove" before `stop` / `ponderhit` for infinite and ponder searches, so
        // the thread waits here even when the iterations are exhausted. Then every helper is told
        // to stop and waited for.
        {
            std::unique_lock<std::mutex> lock(mutex);
            control_cv.wait(lock, [this] {
                return shared.stopped() ||
                       (!shared.pondering.load(std::memory_order_relaxed) &&
                        !shared.limits.infinite);
            });
            shared.stop.store(true, std::memory_order_relaxed);
            control_cv.wait(lock, [this] { return helpers_running == 0; });
        }

        Move best_move = Move::none();
        Move ponder_move = Move::none();
        if (!root_empty) {
            std::vector<ThreadResult> results(count);
            for (std::size_t i = 0; i < count; ++i) {
                const std::vector<RootMove>& moves = workers[i]->root_moves();
                if (moves.empty()) continue;
                results[i].best_move = moves.front().move;
                results[i].score = moves.front().score;
                results[i].depth = workers[i]->completed_depth();
            }
            // With MultiPV the main thread's ordered list is the answer; a vote across threads
            // that each rank lines differently would not be meaningful.
            const std::size_t chosen =
                shared.options.multi_pv > 1 ? 0 : select_best_thread(std::span<const ThreadResult>(results));
            const Worker& winner = *workers[chosen];
            const std::vector<RootMove>& winner_moves = winner.root_moves();
            if (!winner_moves.empty()) {
                const RootMove& top = winner_moves.front();
                best_move = top.move;
                if (top.pv.size() >= 2) ponder_move = top.pv[1];
                // Final line: the chosen thread's completed-depth line with the true totals at
                // the moment of stopping (the last line the GUI saw carries the node count of
                // its own depth). Nothing is printed when no iteration completed.
                if (on_info && winner.completed_depth() > 0) {
                    std::array<Move, 1> single{};
                    on_info(make_final_info(winner, top, single));
                }
            }
        }

        {
            const std::lock_guard<std::mutex> lock(mutex);
            searching_flag.store(false, std::memory_order_relaxed);
            callback_active = true;
        }
        idle_cv.notify_all();

        if (on_best_move) on_best_move(best_move, ponder_move);

        {
            const std::lock_guard<std::mutex> lock(mutex);
            callback_active = false;
        }
        idle_cv.notify_all();
    }
};

ThreadPool::ThreadPool(TranspositionTable& tt) : impl_(std::make_unique<Impl>(tt)) {}

ThreadPool::~ThreadPool() {
    if (!impl_) return;
    impl_->request_stop();
    impl_->wait_idle();
    impl_->join_threads();
}

Result<void> ThreadPool::set_thread_count(std::size_t count) {
    Impl& impl = *impl_;
    if (count < 1 || count > kMaxThreads) {
        return Result<void>::fail("Threads must be between 1 and " + std::to_string(kMaxThreads) +
                                  ", got " + std::to_string(count));
    }
    if (impl.searching_flag.load(std::memory_order_relaxed)) {
        return Result<void>::fail("search in progress");
    }
    if (count == impl.workers.size()) return Result<void>::ok();

    impl.wait_idle();
    impl.join_threads();
    impl.workers.clear();

    try {
        impl.workers.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            impl.workers.push_back(std::make_unique<Worker>(impl.shared, i));
        }
        std::uint64_t first_epoch = 0;
        {
            const std::lock_guard<std::mutex> lock(impl.mutex);
            first_epoch = impl.epoch;
        }
        impl.threads.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            impl.threads.emplace_back([&impl, i, first_epoch] { impl.thread_main(i, first_epoch); });
        }
    } catch (const std::exception& error) {
        impl.join_threads();
        impl.workers.clear();
        return Result<void>::fail(std::string("cannot create ") + std::to_string(count) +
                                  " search threads: " + error.what());
    }
    return Result<void>::ok();
}

std::size_t ThreadPool::thread_count() const noexcept { return impl_->workers.size(); }

Result<void> ThreadPool::set_network(std::shared_ptr<const nnue::Network> network,
                                     cpu::SimdPath path) {
    Impl& impl = *impl_;
    if (!network) return Result<void>::fail("no network given");
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.searching_flag.load(std::memory_order_relaxed)) {
        return Result<void>::fail("search in progress");
    }
    impl.kernels = &nnue::kernels_for_path(path);
    impl.shared.network = std::move(network);
    impl.shared.kernels = impl.kernels;
    ++impl.shared.network_generation;
    return Result<void>::ok();
}

Result<void> ThreadPool::set_small_net(std::shared_ptr<const nnue::SmallNet> small_net) {
    Impl& impl = *impl_;
    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.searching_flag.load(std::memory_order_relaxed)) {
        return Result<void>::fail("search in progress");
    }
    impl.shared.small_net = std::move(small_net);
    return Result<void>::ok();
}

Result<void> ThreadPool::start_search(const Position& root, const SearchLimits& limits,
                                      const SearchOptions& options, SearchCallbacks callbacks) {
    Impl& impl = *impl_;
    if (options.multi_pv < 1 || options.multi_pv > kMaxMultiPv) {
        return Result<void>::fail("MultiPV must be between 1 and " + std::to_string(kMaxMultiPv) +
                                  ", got " + std::to_string(options.multi_pv));
    }
    if (options.move_overhead_ms < kMinMoveOverheadMs ||
        options.move_overhead_ms > kMaxMoveOverheadMs) {
        return Result<void>::fail("Move Overhead must be between " +
                                  std::to_string(kMinMoveOverheadMs) + " and " +
                                  std::to_string(kMaxMoveOverheadMs) + ", got " +
                                  std::to_string(options.move_overhead_ms));
    }

    const std::lock_guard<std::mutex> lock(impl.mutex);
    if (impl.searching_flag.load(std::memory_order_relaxed)) {
        return Result<void>::fail("search in progress");
    }
    if (impl.workers.empty()) return Result<void>::fail("no search threads");
    if (!impl.shared.network || impl.shared.kernels == nullptr) {
        return Result<void>::fail("no network loaded");
    }

    const MoveList legal = legal_moves(root);
    for (const Move move : limits.searchmoves) {
        if (std::find(legal.data(), legal.data() + legal.size(), move) ==
            legal.data() + legal.size()) {
            return Result<void>::fail("searchmoves contains an illegal move: " +
                                      move_to_uci(move, options.chess960));
        }
    }

    impl.shared.stop.store(false, std::memory_order_relaxed);
    impl.shared.pondering.store(limits.ponder, std::memory_order_relaxed);
    impl.shared.limits = limits;
    impl.shared.options = options;
    impl.shared.callbacks = std::move(callbacks);
    impl.shared.tt.new_search();

    impl.root_empty = legal.empty();
    impl.root_in_check = root.in_check();
    if (!impl.root_empty) {
        try {
            for (const std::unique_ptr<Worker>& worker : impl.workers) worker->prepare(root);
        } catch (const std::exception& error) {
            return Result<void>::fail(std::string("cannot prepare the search: ") + error.what());
        }
    }

    const int game_ply = 2 * (root.fullmove_number() - 1) +
                         (root.side_to_move() == Color::Black ? 1 : 0);
    impl.shared.time.init(limits, root.side_to_move(), game_ply, options.move_overhead_ms);

    impl.helpers_running = static_cast<int>(impl.workers.size()) - 1;
    impl.searching_flag.store(true, std::memory_order_relaxed);
    ++impl.epoch;
    impl.work_cv.notify_all();
    return Result<void>::ok();
}

void ThreadPool::stop() noexcept { impl_->request_stop(); }

Result<void> ThreadPool::ponderhit() {
    Impl& impl = *impl_;
    {
        const std::lock_guard<std::mutex> lock(impl.mutex);
        if (!impl.searching_flag.load(std::memory_order_relaxed) ||
            !impl.shared.pondering.load(std::memory_order_relaxed)) {
            return Result<void>::fail("no ponder search is running");
        }
        // The budget starts when the ponder move is confirmed, so the clock restarts before the
        // flag that lets the main worker enforce limits is cleared.
        impl.shared.time.restart_clock();
        impl.shared.pondering.store(false, std::memory_order_relaxed);
    }
    impl.control_cv.notify_all();
    return Result<void>::ok();
}

void ThreadPool::wait() { impl_->wait_idle(); }

bool ThreadPool::searching() const noexcept {
    return impl_->searching_flag.load(std::memory_order_relaxed);
}

void ThreadPool::clear() {
    Impl& impl = *impl_;
    impl.wait_idle();
    // Each worker owns about 11 MiB of tables; with many threads clearing them one after another
    // would delay ucinewgame, so every worker after the first gets a short-lived thread of its
    // own. A worker whose thread cannot be created is cleared here instead.
    const std::size_t count = impl.workers.size();
    std::vector<std::thread> helpers;
    try {
        helpers.reserve(count > 0 ? count - 1 : 0);
        for (std::size_t i = 1; i < count; ++i) {
            Worker* const worker = impl.workers[i].get();
            helpers.emplace_back([worker] { worker->clear(); });
        }
    } catch (const std::exception&) {
        // Fall through: the workers without a thread are cleared below.
    }
    for (std::size_t i = 1 + helpers.size(); i < count; ++i) impl.workers[i]->clear();
    if (count > 0) impl.workers[0]->clear();
    for (std::thread& helper : helpers) helper.join();
    impl.shared.tt.clear(std::max<std::size_t>(1, count));
    impl.shared.time.new_game();
}

std::uint64_t ThreadPool::nodes_total() const noexcept { return impl_->shared.total_nodes(); }

SearchStats ThreadPool::search_stats() const {
    SearchStats total;
    for (const std::unique_ptr<Worker>& worker : impl_->workers) {
        total.add(worker->search_stats());
    }
    return total;
}

}  // namespace mm::search
