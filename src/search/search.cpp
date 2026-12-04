// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/search.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "search/cuckoo.h"
#include "search/params.h"
#include "search/search_helpers.h"

namespace mm::search {

namespace {

// Aspiration fail lines are only printed once the search has run this long (limits output
// noise in the first iterations).
inline constexpr std::int64_t kFailLineMinElapsedMs = 500;

// Lazy SMP depth diversification: a helper thread skips every iteration whose
// (depth + thread index) is a multiple of this.
inline constexpr std::size_t kSmpSkipCycle = 3;

// Node-limited search with several threads: the other workers are assumed to search at most
// this many times faster than the main worker, which decides how often their counters are
// summed (see Worker::node_limit_reached).
inline constexpr std::uint64_t kHelperSpeedBound = 4;

}  // namespace

// ---- Process-wide helpers ---------------------------------------------------------------------

void initialize() {
    static std::once_flag once;
    std::call_once(once, [] { cuckoo::init(); });
}

Position make_start_position() {
    Result<Position> parsed = Position::from_fen(kStartFen);
    if (!parsed) {
        throw std::logic_error("info string CRITICAL ERROR startpos: " + parsed.error());
    }
    return std::move(parsed).value();
}

std::uint64_t SharedState::total_nodes() const noexcept {
    std::uint64_t total = 0;
    if (workers == nullptr) return total;
    for (const std::unique_ptr<Worker>& worker : *workers) total += worker->nodes();
    return total;
}

// ---- Worker: construction and bookkeeping -----------------------------------------------------

Worker::Worker(SharedState& shared, std::size_t thread_index)
    : shared_(shared),
      thread_index_(thread_index),
      pos_(make_start_position()),
      history_(std::make_unique<HistoryTables>()),
      stack_(kStackSize),
      pv_lines_(static_cast<std::size_t>(kMaxPly) + 2U) {
    reset_stack();
}

Worker::~Worker() = default;

void Worker::clear() noexcept { history_->clear(); }

// Technique: a second, small net for clearly lopsided positions (public engine descriptions of
// dual nets). With use_small_net off or no small net loaded this is exactly the big net's
// scaled score and does no extra work.
Score Worker::evaluate_raw(const Position& pos) noexcept {
    const SearchParams& p = params();
    if (p.use_small_net != 0 && shared_.small_net != nullptr && !pos.in_check() &&
        nnue::small_net_material_imbalance(pos) >= p.small_net_threshold) {
        return scale_net_eval(shared_.small_net->evaluate(pos));
    }
    return scale_net_eval(eval_stack_.evaluate(pos).score_cp);
}

void Worker::prepare(const Position& root) {
    if (shared_.network == nullptr || shared_.kernels == nullptr) {
        throw std::logic_error("info string CRITICAL ERROR go: no network is loaded");
    }
    const SearchParams& p = params();
    pos_ = root;
    root_color_ = root.side_to_move();

    root_moves_.clear();
    const MoveList legal = legal_moves(root);
    const std::vector<Move>& allowed = shared_.limits.searchmoves;
    for (const Move move : legal) {
        if (allowed.empty() || std::find(allowed.begin(), allowed.end(), move) != allowed.end()) {
            root_moves_.emplace_back(move);
            root_moves_.back().pv.push_back(move);
        }
    }

    nodes_.value.store(0, std::memory_order_relaxed);
    stats_ = SearchStats{};
    completed_depth_.store(0, std::memory_order_relaxed);
    sel_depth_ = 0;
    root_depth_ = 0;
    root_delta_ = 1;
    pv_index_ = 0;
    pv_count_ = 1;
    nmp_min_ply_ = 0;
    next_check_nodes_ = 0;
    helper_nodes_cached_ = 0;
    own_nodes_at_sum_ = 0;
    optimism_ = {0, 0};
    reverse_qsearch_ = false;
    best_move_changes_ = 0.0;
    line_average_.fill(kScoreNone);

    arena_.reset();
    reset_stack();
    for (PvLine& line : pv_lines_) line.length = 0;

    // Technique: low-ply history start value, as in Stockfish 19; only with its switch on.
    if (p.sf_low_ply_history != 0) {
        for (auto& row : history_->low_ply) row.fill(static_cast<std::int16_t>(p.sf_lp_fill));
    }

    // A net loaded since this worker's last search makes its pawn-structure cache stale.
    if (shared_.network_generation != seen_network_generation_) {
        eval_stack_.clear_pawn_cache();
        seen_network_generation_ = shared_.network_generation;
    }
    if constexpr (kSearchStatsEnabled) eval_stack_.reset_pawn_cache_counters();
    eval_stack_.set_network(*shared_.network, *shared_.kernels);
    eval_stack_.reset(root);
}

void Worker::run() noexcept {
    try {
        iterative_deepening();
        if constexpr (kSearchStatsEnabled) {
            stats_.pawn_cache_probes = eval_stack_.pawn_cache_probes();
            stats_.pawn_cache_hits = eval_stack_.pawn_cache_hits();
            stats_.pair_cache_probes = eval_stack_.pair_cache_probes();
            stats_.pair_cache_hits = eval_stack_.pair_cache_hits();
        }
    } catch (const std::exception& error) {
        std::fprintf(stdout, "info string CRITICAL ERROR search: %s\n", error.what());
        std::fflush(stdout);
        std::abort();
    }
}

void Worker::reset_stack() noexcept {
    for (std::size_t i = 0; i < stack_.size(); ++i) {
        stack_[i] = Stack{};
        stack_[i].ply = static_cast<int>(i) - kStackOffset;
        stack_[i].cont_hist = &history_->sentinel_hist;
        stack_[i].cont_corr = &history_->sentinel_corr;
    }
}

// ---- Making and unmaking moves ----------------------------------------------------------------

void Worker::do_move(Stack* ss, Move move) {
    const Piece moved = pos_.piece_at(move.from());
    const bool capture = is_capture(pos_, move);
    ss->current_move = move;
    ss->moved_piece = moved;
    ss->piece_to = piece_to_index(moved, move.to());
    ss->cont_hist = history_->cont_hist_for(ss->in_check, capture, ss->piece_to);
    ss->cont_corr = history_->cont_corr_for(ss->in_check, capture, ss->piece_to);

    pos_.make_move(move);
    eval_stack_.on_make(pos_, move, moved, pos_.last_captured());
    shared_.tt.prefetch(pos_.key());
    count_node();
}

void Worker::undo_move([[maybe_unused]] Stack* ss, Move move) {
    eval_stack_.on_unmake();
    pos_.unmake_move(move);
}

void Worker::do_null_move(Stack* ss) {
    ss->current_move = Move::null();
    ss->moved_piece = Piece{};
    ss->piece_to = kNoPieceTo;
    ss->cont_hist = &history_->sentinel_hist;
    ss->cont_corr = &history_->sentinel_corr;

    pos_.make_null_move();
    eval_stack_.on_null();
    shared_.tt.prefetch(pos_.key());
    count_node();
}

void Worker::undo_null_move([[maybe_unused]] Stack* ss) {
    eval_stack_.on_unmake();
    pos_.unmake_null_move();
}

// ---- Evaluation and correction ----------------------------------------------------------------

ContHistRefs Worker::cont_refs(const Stack* ss) const noexcept {
    ContHistRefs refs{};
    for (std::size_t i = 0; i < refs.size(); ++i) {
        refs[i] = (ss - static_cast<std::ptrdiff_t>(i + 1U))->cont_hist;
    }
    return refs;
}

// Technique: correction history from pawn, minor, non-pawn and continuation tables, as in
// Reckless 0.9.0.
int Worker::correction_value_of(const Stack* ss) const noexcept {
    return correction_value(*history_, ss->keys, *(ss - 2)->cont_corr, *(ss - 4)->cont_corr,
                            (ss - 1)->piece_to);
}

// Technique: material-scaled evaluation with optimism, 50-move scaling and correction, as in
// Reckless 0.9.0.
Score Worker::static_eval_of([[maybe_unused]] const Stack* ss, Score raw_eval,
                             int correction) const noexcept {
    const SearchParams& p = params();
    const std::int64_t mat = material(pos_);
    const std::int64_t optimism = optimism_[index(pos_.side_to_move())];
    std::int64_t value = (static_cast<std::int64_t>(raw_eval) * (p.ev_mat_base + mat) +
                          optimism * (p.ev_opt_base + mat)) /
                         p.ev_div;
    const std::int64_t halfmove = std::clamp(pos_.halfmove_clock(), 0, 100);
    value = value * (p.eval_rule50_denominator - halfmove) / p.eval_rule50_denominator;
    value += correction;
    constexpr std::int64_t kLimit = kScoreMateInMaxPly - 1;
    return static_cast<Score>(std::clamp<std::int64_t>(value, -kLimit, kLimit));
}

void Worker::update_correction_history(const Stack* ss, int bonus) noexcept {
    update_correction(*history_, ss->keys, (ss - 2)->cont_corr, (ss - 4)->cont_corr,
                      (ss - 1)->piece_to, bonus);
}

// ---- History helpers --------------------------------------------------------------------------

void Worker::update_quiet_history(const Stack* node, Move move, Piece moved, int bonus) noexcept {
    update_quiet_move_histories(*history_, moved.color, move, moved, node->threats,
                                node->keys.pawn, node->ply, bonus);
}

void Worker::update_noisy_history(const Stack* node, Move move, Piece moved, PieceType victim,
                                  int bonus) noexcept {
    noisy_history_update(*history_, moved, move, victim, node->threats, bonus);
}

void Worker::update_continuation(const Stack* node, int piece_to, int bonus) noexcept {
    update_continuation_histories_for_move(cont_refs(node), &history_->sentinel_hist, piece_to,
                                           bonus, node->in_check);
}

// ---- Statistics -------------------------------------------------------------------------------

// Technique: history bonus for the best move and malus for the moves tried before it, as in
// Reckless 0.9.0, with the Stockfish 19 TT-move history
// update behind its switch.
void Worker::update_best_move_stats(Stack* ss, const BestMoveInfo& info,
                                    std::span<const Move> quiets, std::span<const Move> noisy) {
    const SearchParams& p = params();
    const int depth = info.depth;
    const Move best = info.best_move;
    const Piece best_piece = pos_.piece_at(best.from());

    if (is_noisy(pos_, best)) {
        update_noisy_history(ss, best, best_piece, captured_type(pos_, best),
                             noisy_bonus(depth, info.cut_node));
    } else {
        const int best_piece_to = piece_to_index(best_piece, best.to());
        update_quiet_history(ss, best, best_piece, quiet_bonus(depth, info.cut_node));
        update_continuation(ss, best_piece_to, cont_bonus(depth, info.cut_node));
        if (info.failed_high && info.researched) {
            update_continuation(ss, best_piece_to, research_cont_bonus(depth));
        }
        const int tried = static_cast<int>(quiets.size());
        for (const Move move : quiets) {
            const Piece piece = pos_.piece_at(move.from());
            update_quiet_history(ss, move, piece, -quiet_malus(depth, tried));
            update_continuation(ss, piece_to_index(piece, move.to()), -cont_malus(depth, tried));
        }
    }

    const int noisy_tried = static_cast<int>(noisy.size());
    for (const Move move : noisy) {
        update_noisy_history(ss, move, pos_.piece_at(move.from()), captured_type(pos_, move),
                             -noisy_malus(depth, noisy_tried));
    }

    if (prev_move_is_quiet(pos_, ss) && (ss - 1)->move_count == 1) {
        update_continuation(ss - 1, (ss - 1)->piece_to, -parent_first_move_malus(depth));
    }

    // Technique: TT-move history, as in Stockfish 19.
    if (p.sf_ttmove_history != 0 && !info.pv_node && ss->tt_move != Move::none()) {
        tt_move_history_update(*history_, best == ss->tt_move ? p.sf_ttmh_good : -p.sf_ttmh_bad);
    }
}

// Technique: prior-countermove bonus after a fail low, as in Reckless 0.9.0 (written from a
// prose description): the parent's quiet move is rewarded when this node could not beat alpha.
void Worker::update_prior_countermove(Stack* ss, int depth, Score best_score) {
    if (!prev_move_is_real(ss)) return;
    const SearchParams& p = params();
    Stack* const parent = ss - 1;
    const Move parent_move = parent->current_move;
    const Piece parent_piece = parent->moved_piece;

    if (prev_move_is_quiet(pos_, ss)) {
        const bool eval_low = !ss->in_check && best_score <= std::min(ss->static_eval, ss->raw_eval) -
                                                                 p.pcm_eval_margin;
        const bool parent_low = parent->static_eval != kScoreNone &&
                                best_score <= -parent->static_eval - p.pcm_parent_margin;
        const int factor = p.pcm_base + p.pcm_depth * (depth > p.pcm_depth_thresh ? 1 : 0) +
                           p.pcm_mc * (parent->move_count > p.pcm_mc_thresh ? 1 : 0) +
                           p.pcm_ttmove * (parent_move == parent->tt_move ? 1 : 0) +
                           p.pcm_eval * (eval_low ? 1 : 0) + p.pcm_parent * (parent_low ? 1 : 0);
        update_quiet_history(parent, parent_move, parent_piece,
                             prior_countermove_quiet_bonus(factor, depth));
        PieceToHistory* const table = (ss - 2)->cont_hist;
        if (table != &history_->sentinel_hist) {
            history_update((*table)[static_cast<std::size_t>(parent->piece_to)],
                           prior_countermove_cont_bonus(depth), kContHistLimit);
        }
    } else if (prev_move_is_noisy(pos_, ss)) {
        update_noisy_history(parent, parent_move, parent_piece, pos_.last_captured().type,
                             p.pcm_noisy);
    }
}

// Technique: principal variation collection with per-ply (triangular) PV lines, Chessprogramming
// wiki ("Triangular PV-Table").
void Worker::update_pv(int ply, Move move) noexcept {
    PvLine& line = pv_lines_[static_cast<std::size_t>(ply)];
    const PvLine& child = pv_lines_[static_cast<std::size_t>(ply) + 1U];
    line.moves[0] = move;
    for (int i = 0; i < child.length; ++i) {
        line.moves[static_cast<std::size_t>(i) + 1U] = child.moves[static_cast<std::size_t>(i)];
    }
    line.length = child.length + 1;
}

// ---- Stopping and output ----------------------------------------------------------------------

// Technique: node limit over several threads with a cached total of the other workers
// (MiniMice's own scheme, no outside source). The cached total is a lower bound that only grows,
// so the limit cannot be reached before the main worker's own count plus the cached sum does,
// and the (cache-missing) reads of the other workers' counters are needed only when they might
// have caught up: when, since the last sum, the helpers could have searched kHelperSpeedBound
// times the main worker's nodes each and that would close the remaining gap. The number of sums
// is therefore logarithmic in the limit instead of one per check. With one thread the worker's
// own counter is the total and the limit is exact.
bool Worker::node_limit_reached(std::uint64_t own_nodes) noexcept {
    const std::uint64_t limit = *shared_.limits.nodes;
    const std::vector<std::unique_ptr<Worker>>* const workers = shared_.workers;
    const std::uint64_t helper_count =
        workers == nullptr || workers->empty() ? 0U : static_cast<std::uint64_t>(workers->size() - 1U);
    if (helper_count == 0) return own_nodes >= limit;

    const std::uint64_t cached_total = own_nodes + helper_nodes_cached_;
    if (cached_total >= limit) return true;
    const std::uint64_t remaining = limit - cached_total;
    const std::uint64_t since_sum = own_nodes - own_nodes_at_sum_;
    if (since_sum * helper_count * kHelperSpeedBound < remaining) return false;

    std::uint64_t helper_total = 0;
    for (std::size_t i = 1; i < workers->size(); ++i) helper_total += (*workers)[i]->nodes();
    helper_nodes_cached_ = helper_total;
    own_nodes_at_sum_ = own_nodes;
    return own_nodes + helper_total >= limit;
}

void Worker::check_limits() noexcept {
    const std::uint64_t node_count = nodes();
    const bool exact_nodes = shared_.limits.nodes.has_value() && shared_.workers != nullptr &&
                             shared_.workers->size() == 1;
    next_check_nodes_ = node_count + (exact_nodes ? 1U : kTimeCheckInterval);

    if (shared_.stopped()) return;
    if (shared_.pondering.load(std::memory_order_relaxed)) return;

    if (shared_.limits.nodes.has_value() && node_limit_reached(node_count)) {
        shared_.stop.store(true, std::memory_order_relaxed);
        return;
    }
    // The first iteration always completes, so a best move exists whatever the clock says.
    if (completed_depth_.load(std::memory_order_relaxed) > 0 && shared_.time.should_stop_hard()) {
        shared_.stop.store(true, std::memory_order_relaxed);
    }
}

void Worker::emit_info(int depth, std::size_t pv_index, const RootMove& root_move, Bound bound) {
    if (!shared_.callbacks.on_info) return;
    SearchInfo info;
    info.depth = depth;
    info.sel_depth = root_move.sel_depth;
    info.multipv = static_cast<int>(pv_index) + 1;
    info.score = root_move.score;
    info.bound = bound;
    info.nodes = shared_.total_nodes();
    info.time_ms = shared_.time.elapsed_ms();
    info.nps = info.time_ms > 0 ? info.nodes * 1000U / static_cast<std::uint64_t>(info.time_ms)
                                : 0U;
    info.hashfull = shared_.tt.hashfull();
    info.pv = std::span<const Move>(root_move.pv.data(), root_move.pv.size());
    shared_.callbacks.on_info(info);
}

// ---- Iterative deepening ----------------------------------------------------------------------

// Technique: iterative deepening with aspiration windows centred on a running average of the
// completed scores, widened on a fail with the fail-high depth reduction, optimism from the
// average, and the stability inputs of the time manager, as in Reckless 0.9.0 (written from a
// prose description); MultiPV by searching the remaining root moves once per line; Lazy SMP depth
// diversification, Chessprogramming wiki ("Lazy SMP").
void Worker::iterative_deepening() {
    if (root_moves_.empty()) return;
    const SearchParams& p = params();
    Stack* const root_stack = &stack_[static_cast<std::size_t>(kStackOffset)];
    const int depth_limit = std::min(shared_.limits.depth.value_or(kMaxDepth), kMaxDepth);
    pv_count_ = std::min(static_cast<std::size_t>(std::max(1, shared_.options.multi_pv)),
                         root_moves_.size());

    for (root_depth_ = 1; root_depth_ <= depth_limit; ++root_depth_) {
        if (should_stop()) break;
        if (!is_main() &&
            (static_cast<std::size_t>(root_depth_) + thread_index_) % kSmpSkipCycle == 0) {
            continue;
        }

        const std::uint64_t iteration_start_nodes = nodes();
        for (RootMove& root_move : root_moves_) {
            root_move.previous_score = root_move.score;
            root_move.nodes = 0;
        }
        sel_depth_ = 0;
        best_move_changes_ *= 0.5;

        bool completed = true;
        for (pv_index_ = 0; pv_index_ < pv_count_; ++pv_index_) {
            const Score average_before = line_average_[pv_index_];

            // Optimism of the root side from the line's running average, negated for the opponent.
            const int a = average_before == kScoreNone ? 0 : average_before;
            const int optimism = p.ev_opt_mul * a / (std::abs(a) + p.ev_opt_div);
            optimism_[index(root_color_)] = optimism;
            optimism_[index(opposite(root_color_))] = -optimism;

            Score alpha = -kScoreInfinite;
            Score beta = kScoreInfinite;
            int delta = 0;
            if (average_before != kScoreNone) {
                delta = p.asp_delta_base +
                        static_cast<int>(static_cast<std::int64_t>(a) * a / p.asp_delta_score_div);
                alpha = std::max(a - delta, -kScoreInfinite);
                beta = std::min(a + delta, kScoreInfinite);
            }

            int reduction = 0;
            for (;;) {
                reset_stack();
                root_delta_ = std::max(1, beta - alpha);
                const Score best = search<NodeType::Root>(
                    root_stack, alpha, beta, std::max(1, root_depth_ - reduction), false);
                if (should_stop()) break;
                std::stable_sort(root_moves_.begin() + static_cast<std::ptrdiff_t>(pv_index_),
                                 root_moves_.end());

                Bound fail_bound = Bound::Exact;
                if (best <= alpha) {
                    beta = (p.asp_fl_beta_weight * alpha + beta) / (p.asp_fl_beta_weight + 1);
                    alpha = std::max(best - delta, -kScoreInfinite);
                    reduction = 0;
                    delta += p.asp_fl_widen * delta / p.asp_widen_div;
                    fail_bound = Bound::Upper;
                } else if (best >= beta) {
                    alpha = std::max(beta - delta, alpha);
                    beta = std::min(best + delta, kScoreInfinite);
                    reduction += p.asp_fh_reduction;
                    delta += p.asp_fh_widen * delta / p.asp_widen_div;
                    fail_bound = Bound::Lower;
                } else {
                    break;
                }
                if (is_main() && shared_.time.elapsed_ms() >= kFailLineMinElapsedMs) {
                    emit_info(root_depth_, pv_index_, root_moves_[pv_index_], fail_bound);
                }
            }
            if (should_stop()) {
                completed = false;
                break;
            }
            RootMove& line = root_moves_[pv_index_];
            line.score_lowerbound = false;
            line.score_upperbound = false;
            line_average_[pv_index_] =
                average_before == kScoreNone ? line.score : (average_before + line.score) / 2;
            line.average_score = line_average_[pv_index_];
        }
        if (!completed) {
            // Technique: using the result of a partial iteration (Chessprogramming wiki, "Iterative
            // Deepening"). A root move that was fully searched in this aborted iteration and beat
            // the previous best is a better answer than the previous iteration's move, so it is
            // moved to the front. Only for a single PV line: the other lines were not finished.
            if (pv_count_ == 1 && pv_index_ == 0 && root_moves_[0].searched_depth == root_depth_) {
                std::size_t candidate = 0;
                for (std::size_t i = 1; i < root_moves_.size(); ++i) {
                    const RootMove& move = root_moves_[i];
                    if (move.searched_depth != root_depth_ || move.score == -kScoreInfinite) {
                        continue;
                    }
                    if (candidate == 0 || move.score > root_moves_[candidate].score) candidate = i;
                }
                if (candidate != 0 && root_moves_[candidate].score > root_moves_[0].score) {
                    std::rotate(root_moves_.begin(),
                                root_moves_.begin() + static_cast<std::ptrdiff_t>(candidate),
                                root_moves_.begin() + static_cast<std::ptrdiff_t>(candidate) + 1);
                }
            }
            break;
        }

        completed_depth_.store(root_depth_, std::memory_order_relaxed);

        if (is_main()) {
            for (std::size_t i = 0; i < pv_count_; ++i) {
                emit_info(root_depth_, i, root_moves_[i], Bound::Exact);
            }
            const RootMove& best = root_moves_[0];
            TimeManager::IterationReport report;
            report.depth = root_depth_;
            report.best_move = best.move;
            report.score = best.score;
            // The eval-stability test compares the score with the average AFTER this iteration's
            // update, as in Reckless 0.9.0.
            report.average_score = line_average_[0];
            report.best_move_nodes = best.nodes;
            report.total_nodes = nodes() - iteration_start_nodes;
            report.best_move_changes = best_move_changes_;
            report.legal_root_moves = static_cast<int>(root_moves_.size());
            report.thread_count =
                shared_.workers != nullptr ? static_cast<int>(shared_.workers->size()) : 1;
            bool stop_now = shared_.time.end_iteration(report);

            if (shared_.limits.mate.has_value() && is_win_mate_score(best.score) &&
                (kScoreMate - best.score + 1) / 2 <= *shared_.limits.mate) {
                stop_now = true;
            }
            if (stop_now && !shared_.pondering.load(std::memory_order_relaxed)) {
                shared_.stop.store(true, std::memory_order_relaxed);
            }
        }
    }
}

}  // namespace mm::search
