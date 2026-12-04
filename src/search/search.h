// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "board/position.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "nnue/small_net.h"
#include "search/eval_stack.h"
#include "search/history.h"
#include "search/keys.h"
#include "search/limits.h"
#include "search/movepick.h"
#include "search/search_stats.h"
#include "search/threats.h"
#include "search/timeman.h"
#include "search/tt.h"
#include "search/types.h"

// The search: one Worker per thread (Lazy SMP), all sharing a SharedState.
//
// Technique summary (each one is commented at its implementation, naming its origin): negamax
// alpha-beta with principal variation search and fail-soft scoring, iterative deepening with
// aspiration windows, quiescence search, mate distance pruning, transposition-table cutoffs,
// reverse futility, razoring, null-move pruning with verification, ProbCut, singular extensions
// with multi-cut, late move reductions, correction history, Lazy SMP. The search follows
// Reckless 0.9.0 with optional Stockfish 19 extensions behind params().sf_* switches.
//
// File split: search.cpp (Worker construction, prepare, run, do/undo move, eval and correction
// helpers, stats helpers, limit checks, info output, iterative deepening), search_main.cpp
// (Worker::search<NT>), search_qs.cpp (Worker::qsearch<NT>).
namespace mm::search {

// ---- Constants -------------------------------------------------------------------------------

// Stack entries before the root, so (ss - 6) is always addressable and holds "no move".
inline constexpr int kStackOffset = 7;
// Entries after the deepest ply so (ss + 2) style look-ahead stays in bounds.
inline constexpr int kStackPadAfter = 3;
inline constexpr std::size_t kStackSize =
    static_cast<std::size_t>(kMaxPly + kStackOffset + kStackPadAfter);

// The main worker checks the clock and the node limit every this many nodes (a power of two).
inline constexpr std::uint64_t kTimeCheckInterval = 2048;

// Cache line size used to keep each worker's node counter on a line of its own.
inline constexpr std::size_t kCacheLineSize = 64;

inline constexpr int kMaxMultiPv = 256;
inline constexpr std::size_t kMaxThreads = 1024;
inline constexpr int kMinMoveOverheadMs = 0;
inline constexpr int kMaxMoveOverheadMs = 5000;
inline constexpr int kDefaultMoveOverheadMs = 30;

// Quiet and noisy moves remembered per node for the history malus after a best move was found.
// Moves beyond the capacity simply receive no malus and are not counted as "tried".
inline constexpr std::size_t kMaxTriedMoves = 32;

// One-time process-wide initialisation: cuckoo::init(). Idempotent and thread-safe; requires
// attacks::initialize() to have run. Called from the CommandLoop constructor. Defined in
// search.cpp.
void initialize();

// The standard starting position (used to construct a Worker's Position before the first
// search). Throws std::logic_error if the internal FEN fails to parse. Defined in search.cpp.
[[nodiscard]] Position make_start_position();

// ---- Per-ply search state --------------------------------------------------------------------

// One entry per ply of the current line, stored in Worker::stack_. A node receives `ss` pointing
// at its own entry; (ss - 1) is the parent's. Full table of who writes what and when:
// Stack fields:
//   * Worker::prepare / Worker::reset_stack: every entry to its default, ply = index - kStackOffset,
//     cont_hist = &history_->sentinel_hist, cont_corr = &history_->sentinel_corr;
//   * Worker::do_move / do_null_move, for the entry of the node that makes the move:
//     current_move, moved_piece, piece_to, cont_hist, cont_corr;
//   * the node itself, at entry (search and qsearch, but NOT in a singular re-search): in_check,
//     keys, threats, tt_pv, tt_move, static_eval, raw_eval, move_count = 0, reduction = 0,
//     best_move = none, and (search only) (ss + 2)->cutoff_cnt = 0. Keys are set only once the
//     node is past its transposition-table cutoff, threats only once something reads them
//     (search: the reverse futility test when its result depends on them, ProbCut, the
//     singular re-search, the move loop; qsearch: past its stand-pat cutoff). Both are set
//     before the node makes a real move whose child is searched, and the keys before a null
//     move too, because a child derives its keys from its parent's (node_position_keys in
//     search_helpers.h) and reads the parent's threats after a real quiet move;
//   * the node's move loop: move_count, reduction, cutoff_cnt, best_move, excluded_move.
struct Stack {
    Move current_move = Move::none();   // move being searched from this node (Move::null() for a null move)
    Move excluded_move = Move::none();  // move excluded by a singular-extension search at this node
    Move tt_move = Move::none();        // validated TT move of this node (the root move at the root)
    Move best_move = Move::none();      // best move found by the node (none at entry and when none)
    Piece moved_piece{};                // piece that made current_move (empty after a null move)
    int piece_to = kNoPieceTo;          // piece_to_index of current_move, kNoPieceTo for none/null
    // Continuation history table selected by current_move: continuation[in_check][capture][piece_to]
    // after a real move, history.sentinel_hist after a null move and for the pre-root entries.
    // Never null while searching.
    PieceToHistory* cont_hist = nullptr;
    // Continuation correction table selected by current_move; sentinel_corr in the same cases.
    // Never null while searching.
    PieceToCorrection* cont_corr = nullptr;
    Score static_eval = kScoreNone;     // corrected static eval; kScoreNone in check
    Score raw_eval = kScoreNone;        // raw eval as stored in the TT; kScoreNone in check
    int ply = 0;                        // distance from the root; root = 0 (written by prepare only)
    int move_count = 0;                 // 1-based index of the move being searched (moves tried so far, incl. current)
    int reduction = 0;                  // r (1/1024 ply) of the LMR search being run from this node, else 0
    int cutoff_cnt = 0;                 // beta-cutoff counter that feeds LMR
    Bitboard threats = 0;               // every square attacked by the opponent of the side to move at this node
    PositionKeys keys{};                // pawn/minor/non-pawn keys of this node's position
    bool in_check = false;
    bool tt_pv = false;                 // PV-ness inherited from the TT (hit with pv flag) or PV node
};

// Principal variation of one ply (the Worker keeps one per ply).
struct PvLine {
    std::array<Move, kMaxPly + 1> moves{};
    int length = 0;
};

// A legal root move with its search statistics.
struct RootMove {
    explicit RootMove(Move m) : move(m) {}

    Move move = Move::none();
    Score score = -kScoreInfinite;           // score of the latest iteration that searched it
    Score previous_score = -kScoreInfinite;  // score of the previous iteration
    Score average_score = -kScoreInfinite;   // kept equal to the line average of Worker::line_average_ when this move was last the line's best
    int sel_depth = 0;                       // deepest ply reached below it
    int searched_depth = 0;                  // iteration depth in which `score` was last assigned (0 = never)
    bool score_lowerbound = false;           // the last result was a fail-high bound
    bool score_upperbound = false;           // the last result was a fail-low bound
    std::uint64_t nodes = 0;                 // nodes spent below it in the current iteration (time manager)
    std::vector<Move> pv;                    // pv[0] == move; at least one entry once searched

    // Sort order of the root list: higher score first, ties by the previous iteration's score.
    // Use with std::stable_sort.
    [[nodiscard]] bool operator<(const RootMove& other) const noexcept {
        return score != other.score ? score > other.score : previous_score > other.previous_score;
    }
};

// ---- Options, callbacks, shared state ---------------------------------------------------------

// UCI options that influence a search (Hash and Threads belong to the TT and the pool).
struct SearchOptions {
    int multi_pv = 1;                                // 1..kMaxMultiPv
    bool chess960 = false;                           // castling notation of output moves
    int move_overhead_ms = kDefaultMoveOverheadMs;   // kMinMoveOverheadMs..kMaxMoveOverheadMs
};

// One UCI "info" line worth of data, produced by the main worker.
struct SearchInfo {
    int depth = 0;
    int sel_depth = 0;
    int multipv = 1;                       // 1-based line index
    Score score = 0;                       // from the side to move's point of view
    Bound bound = Bound::Exact;            // Lower/Upper for an aspiration fail line
    std::uint64_t nodes = 0;               // all threads
    std::uint64_t nps = 0;
    int hashfull = 0;                      // permille
    std::int64_t time_ms = 0;
    std::span<const Move> pv;              // valid only during the callback
};

// Called on the main worker's thread for every info line. Must be thread-safe with respect to
// the command thread's own output (the CommandLoop serialises both under one mutex).
using InfoCallback = std::function<void(const SearchInfo&)>;
// Called once per search, on the pool's main search thread, after the pool is idle again
// (ThreadPool::searching() is false and all workers are parked). `ponder` is Move::none() when
// the principal variation has no second move. Both are Move::none() when the root has no legal
// moves.
using BestMoveCallback = std::function<void(Move best, Move ponder)>;

struct SearchCallbacks {
    InfoCallback on_info;           // may be empty (bench)
    BestMoveCallback on_best_move;  // may be empty (bench)
};

class Worker;

// State shared by all workers of a pool. Owned by the ThreadPool; written only by the pool
// (before releasing the workers) and by the control methods stop/ponderhit; read by workers.
struct SharedState {
    explicit SharedState(TranspositionTable& table) noexcept : tt(table) {}

    TranspositionTable& tt;
    std::atomic<bool> stop{false};       // all workers return as soon as they see it
    std::atomic<bool> pondering{false};  // true: a ponder search; clock and soft limits are ignored
    SearchLimits limits;
    SearchOptions options;
    TimeManager time;
    std::shared_ptr<const nnue::Network> network;
    // Optional small net for lopsided positions; null when none is loaded.
    std::shared_ptr<const nnue::SmallNet> small_net;
    const nnue::KernelSet* kernels = nullptr;
    // Raised by one every time the pool loads a net (ThreadPool::set_network). A worker compares
    // it with the value it last saw, to drop per-thread caches built from an older net (the
    // pawn-structure cache); pointers to nets are never compared. Written only while idle.
    std::uint64_t network_generation = 0;
    SearchCallbacks callbacks;
    // All workers of the pool, thread 0 first (set by the pool; stable during a search).
    const std::vector<std::unique_ptr<Worker>>* workers = nullptr;

    [[nodiscard]] bool stopped() const noexcept { return stop.load(std::memory_order_relaxed); }
    // Sum of every worker's node counter. Defined in search.cpp (needs Worker).
    [[nodiscard]] std::uint64_t total_nodes() const noexcept;
};

// ---- The worker ------------------------------------------------------------------------------

// A worker's node counter on a cache line of its own. Technique: padding a hot per-thread
// counter to a cache line so that the reads of the main worker never contend with the other
// fields its owner writes on every node (false-sharing avoidance, standard practice in
// multi-threaded programs). The owner is the only writer; the main worker reads the other
// workers' counters only at its limit checks.
struct alignas(kCacheLineSize) NodeCounter {
    std::atomic<std::uint64_t> value{0};
};

// Inputs of Worker::update_best_move_stats that the node knows and the helper cannot derive.
struct BestMoveInfo {
    Move best_move = Move::none();  // the node's best move (never none)
    int depth = 0;                  // the node's depth at the end of its move loop
    bool cut_node = false;
    bool pv_node = false;           // PV or Root node
    bool failed_high = false;       // best_score >= beta
    bool researched = false;        // the best move needed more than one search (current_search_count > 1)
};

// One search thread's complete private state. Create through std::make_unique (it owns about
// 12 MiB: history tables, eval stack, move arena, stacks). The pool runs run() on a persistent
// OS thread; everything else is called by that same thread or, between searches, by the pool.
//
// Call order per search: prepare(root) once (any thread, workers idle), then run() on the
// worker's thread; afterwards the pool reads nodes(), completed_depth() and root_moves().
class Worker {
   public:
    Worker(SharedState& shared, std::size_t thread_index);
    ~Worker();
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // ucinewgame: clears the history and correction tables. Not the TT.
    void clear() noexcept;

    // Copies `root` into the worker, builds root_moves_ from legal_moves(root) restricted to
    // shared.limits.searchmoves (when non-empty), zeroes the counters, resets the move arena,
    // the Stack (reset_stack) and the EvalStack (set_network from shared.network/kernels, then
    // reset(root)). Requires shared.network.
    void prepare(const Position& root);

    // Iterative deepening to the limits in shared.limits (main worker) or until shared.stop
    // (helpers). Returns when finished or stopped. The main worker additionally: polls the
    // clock/node limit every kTimeCheckInterval nodes, emits info through shared.callbacks, runs
    // TimeManager::end_iteration, and sets shared.stop when it decides to stop. Helper workers
    // never print. run() never emits bestmove; the pool does.
    void run() noexcept;

    [[nodiscard]] std::size_t thread_index() const noexcept { return thread_index_; }
    [[nodiscard]] bool is_main() const noexcept { return thread_index_ == 0; }
    [[nodiscard]] std::uint64_t nodes() const noexcept {
        return nodes_.value.load(std::memory_order_relaxed);
    }
    // Deepest iteration whose search completed without being stopped (0 if none).
    [[nodiscard]] int completed_depth() const noexcept {
        return completed_depth_.load(std::memory_order_relaxed);
    }
    // Root moves, best first (valid after run() returned; empty when the root has no legal
    // move). The first entry's pv/score come from the last completed iteration.
    [[nodiscard]] const std::vector<RootMove>& root_moves() const noexcept { return root_moves_; }
    // Counters of the most recent search (all zero unless kSearchStatsEnabled). Read only while
    // the worker is idle.
    [[nodiscard]] const SearchStats& search_stats() const noexcept { return stats_; }

   private:
    // Adds `amount` to one statistics counter; compiles to nothing when statistics are off.
    void count_stat([[maybe_unused]] std::uint64_t SearchStats::*field,
                    [[maybe_unused]] std::uint64_t amount = 1) noexcept {
        if constexpr (kSearchStatsEnabled) stats_.*field += amount;
    }

    // ---- Node functions ----
    // Negamax with PVS, fail-soft (search_main.cpp). Root, PV and NonPV instantiations. A call
    // with depth <= 0 is routed to qsearch at the top of the function.
    template <NodeType NT>
    [[nodiscard]] Score search(Stack* ss, Score alpha, Score beta, int depth, bool cut_node);
    // Quiescence search (search_qs.cpp); NT is PV or NonPV (never Root).
    template <NodeType NT>
    [[nodiscard]] Score qsearch(Stack* ss, Score alpha, Score beta);

    void iterative_deepening();  // search.cpp

    // ---- Making moves: the ONLY place Position, EvalStack, Stack and the TT prefetch are
    // advanced together. do_move: records the moved piece, makes the move, pushes the EvalStack
    // entry, sets ss->current_move/moved_piece/piece_to/cont_hist/cont_corr (the flags used are
    // ss->in_check and is_capture(pos, move) taken before the move), bumps nodes_, and
    // prefetches the child's TT cluster. do_null_move likewise (current_move = Move::null(),
    // moved_piece empty, piece_to = kNoPieceTo, sentinel tables). The undo functions reverse
    // exactly that and touch no Stack field.
    void do_move(Stack* ss, Move move);
    void undo_move(Stack* ss, Move move);
    void do_null_move(Stack* ss);
    void undo_null_move(Stack* ss);

    // Resets every Stack entry to its default (ply = index - kStackOffset, sentinel tables).
    // Called by prepare and by iterative_deepening before every root search.
    void reset_stack() noexcept;

    // ---- Evaluation ----
    // Raw (scaled) static evaluation of `pos` for the side to move: the big net through
    // eval_stack_, or, with use_small_net on, a small net loaded, no check and a large enough
    // material imbalance, the small net. Never called in check.
    [[nodiscard]] Score evaluate_raw(const Position& pos) noexcept;
    // correction_value() of history.h for the node `ss` (ss->keys must be set): uses
    // (ss - 2)->cont_corr, (ss - 4)->cont_corr and (ss - 1)->piece_to.
    [[nodiscard]] int correction_value_of(const Stack* ss) const noexcept;
    // Static evaluation for the node `ss` (pos_ is its position, ss->keys not needed):
    //   v = (raw * (ev_mat_base + material) + optimism_[stm] * (ev_opt_base + material)) / ev_div
    //   v = v * (eval_rule50_denominator - h) / eval_rule50_denominator, h = halfmove clock
    //       clamped to 0..100
    //   v += correction; clamp to [-(kScoreMateInMaxPly - 1), kScoreMateInMaxPly - 1]
    // computed in 64-bit integers, truncating toward zero at each division. `correction` is the
    // value of correction_value_of(ss).
    [[nodiscard]] Score static_eval_of(const Stack* ss, Score raw_eval, int correction) const noexcept;
    // update_correction() of history.h for the node `ss` with a ready bonus (correction_bonus()).
    void update_correction_history(const Stack* ss, int bonus) noexcept;

    // ---- History helpers. `node` is the stack entry of the position the move was chosen in
    // (not the entry of the move's child); its keys, threats and ply select the table rows. ----
    // Continuation tables of the moves 1..6 plies before `ss`: refs[i] = (ss - (i + 1))->cont_hist.
    [[nodiscard]] ContHistRefs cont_refs(const Stack* ss) const noexcept;
    // update_quiet_move_histories() of history.h: quiet history (+ pawn history, low-ply history
    // when their sf_* switches are on) of `move` made by `moved` from `node`.
    void update_quiet_history(const Stack* node, Move move, Piece moved, int bonus) noexcept;
    // noisy_history_update() of history.h with node->threats; `victim` = captured type taken
    // before the move (Pawn for en passant, None for a promotion push).
    void update_noisy_history(const Stack* node, Move move, Piece moved, PieceType victim,
                              int bonus) noexcept;
    // update_continuation_histories_for_move() of history.h over cont_refs(node) for the entry
    // `piece_to`, with node->in_check (sentinel tables skipped).
    void update_continuation(const Stack* node, int piece_to, int bonus) noexcept;
    // History bonuses and maluses after a best move exists at `ss`; the position is the node's
    // (all moves unmade). `quiets` and `noisy` list the tried moves before the best move,
    // excluding it.
    void update_best_move_stats(Stack* ss, const BestMoveInfo& info, std::span<const Move> quiets,
                                std::span<const Move> noisy);
    // Item 24: prior-countermove bonuses after the node `ss` failed low (best_score <= the
    // original alpha, no best move). The caller checks that the node is not the root and not a
    // singular search; this function checks everything about the parent's move.
    void update_prior_countermove(Stack* ss, int depth, Score best_score);

    // ---- Search bookkeeping ----
    // Copies the child's PV (ply + 1) behind `move` into the PV of ply `ply`.
    void update_pv(int ply, Move move) noexcept;
    // Main worker only, node-limited search with several threads: true when the limit is
    // reached. `own_nodes` is this worker's counter. The other workers' counters are summed
    // only when the limit could have been reached since the last sum (see the definition).
    [[nodiscard]] bool node_limit_reached(std::uint64_t own_nodes) noexcept;
    // Adds one to this worker's node counter (single writer, so load + store).
    void count_node() noexcept {
        nodes_.value.store(nodes_.value.load(std::memory_order_relaxed) + 1U,
                           std::memory_order_relaxed);
    }

    // ---- Stopping and output ----
    // True once shared.stop is set. Cheap (relaxed load); checked after every child search.
    [[nodiscard]] bool should_stop() const noexcept { return shared_.stopped(); }
    // Main worker only: called every kTimeCheckInterval nodes (and every node when the pool has
    // one thread and a node limit is set, so `go nodes` is exact). Sets shared.stop when the hard
    // time limit, the node limit or (for `go mate`) the mate condition is reached; never while
    // shared.pondering.
    void check_limits() noexcept;
    // Called at the top of every search and qsearch node: true when the node must return at once
    // (kScoreZero) because the search is stopped. The main worker runs check_limits() when
    // nodes() has reached next_check_nodes_.
    [[nodiscard]] bool stop_requested() noexcept {
        if (should_stop()) return true;
        if (is_main() && nodes() >= next_check_nodes_) {
            check_limits();
            return should_stop();
        }
        return false;
    }
    // Main worker only: emits one info line for the line `pv_index` of the finished iteration, or
    // an aspiration fail line (bound != Exact).
    void emit_info(int depth, std::size_t pv_index, const RootMove& root_move, Bound bound);

    SharedState& shared_;
    std::size_t thread_index_;
    Position pos_;
    std::unique_ptr<HistoryTables> history_;
    EvalStack eval_stack_;
    MoveArena arena_;
    std::vector<Stack> stack_;        // kStackSize entries; ply p lives at stack_[kStackOffset + p]
    std::vector<PvLine> pv_lines_;    // kMaxPly + 2 entries, indexed by ply
    std::vector<RootMove> root_moves_;
    NodeCounter nodes_;               // single writer (count_node); alone on its cache line
    SearchStats stats_{};             // diagnostic counters (see search_stats.h)
    std::uint64_t seen_network_generation_ = 0;  // SharedState::network_generation at the last prepare
    std::atomic<int> completed_depth_{0};
    int sel_depth_ = 0;               // deepest ply reached in the current iteration
    int root_depth_ = 0;              // depth of the current iteration
    int root_delta_ = 1;              // beta - alpha of the current root search (>= 1), for the LMR formulas
    std::size_t pv_index_ = 0;        // MultiPV line being searched
    std::size_t pv_count_ = 1;        // min(MultiPV, number of root moves)
    int nmp_min_ply_ = 0;             // null-move verification: no null move below this ply
    std::uint64_t next_check_nodes_ = 0;  // node count at which check_limits runs next
    // Node limit with several threads (main worker only): the other workers' nodes at the last
    // sum, and this worker's own count at that moment.
    std::uint64_t helper_nodes_cached_ = 0;
    std::uint64_t own_nodes_at_sum_ = 0;
    Color root_color_ = Color::White;
    // Optimism per side to move (indexed by index(Color)): +o for the root side, -o for the other.
    // Set by iterative_deepening before every root search of a line; zero in prepare.
    std::array<Score, 2> optimism_{};
    // True while a reverse qsearch (a depth-1 main search started by qsearch) is running, so it is
    // never nested.
    bool reverse_qsearch_ = false;
    // Running mean of the completed scores of each MultiPV line (kScoreNone = none yet), updated
    // as (average + score) / 2 after a line completes. Reset to kScoreNone by prepare.
    std::array<Score, kMaxMultiPv> line_average_{};
    // Root best-move changes with halving (main worker only): halved at the start of every
    // iteration, +1 whenever a root move other than the first one searched becomes the new best
    // move of line 0 during the iteration.
    double best_move_changes_ = 0.0;
};

// ---- Explicit instantiations (definitions: search_main.cpp and search_qs.cpp) ----------------
extern template Score Worker::search<NodeType::Root>(Stack*, Score, Score, int, bool);
extern template Score Worker::search<NodeType::PV>(Stack*, Score, Score, int, bool);
extern template Score Worker::search<NodeType::NonPV>(Stack*, Score, Score, int, bool);
extern template Score Worker::qsearch<NodeType::PV>(Stack*, Score, Score);
extern template Score Worker::qsearch<NodeType::NonPV>(Stack*, Score, Score);

}  // namespace mm::search
