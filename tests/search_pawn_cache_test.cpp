// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "nnue/architecture.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"
#include "search/eval_stack.h"
#include "search/limits.h"
#include "search/search.h"
#include "search/threads.h"
#include "search/tt.h"

// Tests of the pawn-structure cache as the search drives it: through EvalStack (a cache that
// survives reset()) and through a ThreadPool (a second net loaded in the same session must not
// be served the first net's pawn sums). They apply to pawn-pair builds only.
namespace mm::test {
namespace {

Position parse_or_die(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) throw std::runtime_error("bad test FEN '" + fen + "': " + parsed.error());
    return std::move(parsed.value());
}

// Plays moves chosen from a seeded generator, favouring castling, en passant and promotions
// (three times in four when one is available), then captures, then anything. Evaluates through
// the EvalStack after every ply and compares with the from-scratch evaluation.
struct LineCoverage {
    std::size_t pawn_moves = 0;
    std::size_t captures = 0;
    std::size_t castles = 0;
    std::size_t promotions = 0;
    std::size_t evaluated = 0;
};

Move pick_line_move(const Position& pos, const MoveList& legal, std::mt19937_64& rng) {
    std::vector<Move> special;
    std::vector<Move> noisy;
    for (const Move move : legal) {
        if (move.kind() != MoveKind::Normal) {
            special.push_back(move);
        } else if (!pos.piece_at(move.to()).empty() ||
                   pos.piece_at(move.from()).type == PieceType::Pawn) {
            noisy.push_back(move);
        }
    }
    const std::uint64_t roll = rng() % 4U;
    if (!special.empty() && roll < 3U) return special[rng() % special.size()];
    if (!noisy.empty()) return noisy[rng() % noisy.size()];
    return legal[rng() % legal.size()];
}

void play_and_compare(const std::string& fen, std::uint64_t seed, int plies,
                      const nnue::Network& net, LineCoverage& coverage) {
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    Position pos = parse_or_die(fen);
    search::EvalStack stack;
    stack.set_network(net, kernels);
    stack.reset(pos);
    std::mt19937_64 rng(seed);
    for (int ply = 0; ply < plies; ++ply) {
        const MoveList legal = legal_moves(pos);
        if (legal.empty()) break;
        const Move move = pick_line_move(pos, legal, rng);
        const Piece moved = pos.piece_at(move.from());
        if (moved.type == PieceType::Pawn) ++coverage.pawn_moves;
        if (!pos.piece_at(move.to()).empty()) ++coverage.captures;
        if (move.kind() == MoveKind::Castle) ++coverage.castles;
        if (move.kind() == MoveKind::Promotion) ++coverage.promotions;
        pos.make_move(move);
        stack.on_make(pos, move, moved, pos.last_captured());
        if (pos.in_check()) continue;  // the search never evaluates in check
        const nnue::EvalResult ref = nnue::evaluate_position(pos, net, kernels);
        const nnue::EvalResult got = stack.evaluate(pos);
        ASSERT_EQ(got.score_cp, ref.score_cp) << "ply " << ply + 1 << " on " << pos.fen(true);
        ASSERT_EQ(got.stack_index, ref.stack_index)
            << "ply " << ply + 1 << " on " << pos.fen(true);
        ++coverage.evaluated;
    }
}

TEST(SearchPawnCacheTest, EvalStackMatchesFromScratchAcrossMoves) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000041ULL);
    // Start position, a castling-rich middlegame, a promotion race and a pawn ending.
    const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/8/8/3pP3/8/8/PPP5/4K3 w - d6 0 1",
    };
    LineCoverage coverage;
    std::uint64_t seed = 0x1000;
    for (const std::string& fen : fens) {
        SCOPED_TRACE(fen);
        ASSERT_NO_FATAL_FAILURE(play_and_compare(fen, seed++, 40, *net, coverage));
    }
    EXPECT_GE(coverage.evaluated, 30U);
    EXPECT_GT(coverage.pawn_moves, 0U);
    EXPECT_GT(coverage.captures, 0U);
    EXPECT_GT(coverage.promotions, 0U);
    EXPECT_GT(coverage.castles, 0U);
}

// A seeded random walk that goes down (a random legal move, favouring pawn moves, captures and
// special moves half of the time), up (unmake) and makes null moves when not in check. It
// evaluates at only about half of the nodes that are not in check, so that chains of
// unevaluated entries, deltas replayed over several plies and reused stack slots all occur.
// Every evaluation must equal the from-scratch value.
struct WalkStats {
    std::size_t steps = 0;
    std::size_t evaluations = 0;
    std::size_t nulls = 0;
    std::size_t ups = 0;
    std::size_t max_depth = 0;
};

void random_walk_and_compare(const std::string& fen, std::uint64_t seed, std::size_t steps,
                             const nnue::Network& net, WalkStats& stats) {
    constexpr std::size_t kMaxWalkDepth = 40;
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    Position pos = parse_or_die(fen);
    search::EvalStack stack;
    stack.set_network(net, kernels);
    stack.reset(pos);
    std::mt19937_64 rng(seed);

    struct Played {
        Move move;
        bool null = false;
    };
    std::vector<Played> history;

    for (std::size_t step = 0; step < steps; ++step) {
        ++stats.steps;
        const std::uint64_t roll = rng() % 10U;
        const bool go_up = !history.empty() && (roll < 4U || history.size() >= kMaxWalkDepth);
        if (go_up) {
            const Played played = history.back();
            history.pop_back();
            stack.on_unmake();
            if (played.null) {
                pos.unmake_null_move();
            } else {
                pos.unmake_move(played.move);
            }
            ++stats.ups;
        } else if (roll == 9U && !pos.in_check() && (history.empty() || !history.back().null)) {
            pos.make_null_move();
            stack.on_null();
            history.push_back({Move::none(), true});
            ++stats.nulls;
        } else {
            const MoveList legal = legal_moves(pos);
            if (legal.empty()) {
                if (history.empty()) break;
                const Played played = history.back();
                history.pop_back();
                stack.on_unmake();
                if (played.null) {
                    pos.unmake_null_move();
                } else {
                    pos.unmake_move(played.move);
                }
                ++stats.ups;
                continue;
            }
            const Move move = (rng() % 2U == 0U) ? pick_line_move(pos, legal, rng)
                                                  : legal[rng() % legal.size()];
            const Piece moved = pos.piece_at(move.from());
            pos.make_move(move);
            stack.on_make(pos, move, moved, pos.last_captured());
            history.push_back({move, false});
        }
        stats.max_depth = std::max(stats.max_depth, history.size());
        if (stack.depth() != history.size()) {
            FAIL() << "stack depth " << stack.depth() << " != " << history.size();
        }
        if (pos.in_check() || rng() % 2U == 0U) continue;
        const nnue::EvalResult ref = nnue::evaluate_position(pos, net, kernels);
        const nnue::EvalResult got = stack.evaluate(pos);
        ASSERT_EQ(got.score_cp, ref.score_cp)
            << "step " << step << " depth " << history.size() << " on " << pos.fen(true);
        ASSERT_EQ(got.stack_index, ref.stack_index)
            << "step " << step << " depth " << history.size() << " on " << pos.fen(true);
        ++stats.evaluations;
    }
}

TEST(SearchPawnCacheTest, RandomWalkWithUnmakesMatchesFromScratch) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000043ULL);
    const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    };
    WalkStats stats;
    std::uint64_t seed = 0x2000;
    for (const std::string& fen : fens) {
        SCOPED_TRACE(fen);
        ASSERT_NO_FATAL_FAILURE(random_walk_and_compare(fen, seed++, 6000, *net, stats));
    }
    EXPECT_GE(stats.steps, 5000U);
    EXPECT_GT(stats.evaluations, 2000U);
    EXPECT_GT(stats.ups, 500U);
    EXPECT_GT(stats.nulls, 50U);
    EXPECT_GE(stats.max_depth, 8U);
}

TEST(SearchPawnCacheTest, EvaluatingTwiceGivesSameScore) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000044ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    Position pos = parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.reset(pos);
    std::mt19937_64 rng(0x3000);
    for (int ply = 0; ply < 30; ++ply) {
        const MoveList legal = legal_moves(pos);
        if (legal.empty()) break;
        const Move move = pick_line_move(pos, legal, rng);
        const Piece moved = pos.piece_at(move.from());
        pos.make_move(move);
        stack.on_make(pos, move, moved, pos.last_captured());
        if (pos.in_check()) continue;
        const nnue::EvalResult first = stack.evaluate(pos);
        const nnue::EvalResult second = stack.evaluate(pos);
        ASSERT_EQ(first.score_cp, second.score_cp) << "ply " << ply + 1 << " on " << pos.fen(true);
        ASSERT_EQ(first.stack_index, second.stack_index);
        ASSERT_EQ(first.score_cp, nnue::evaluate_position(pos, *net, kernels).score_cp)
            << "ply " << ply + 1 << " on " << pos.fen(true);
    }
}

TEST(SearchPawnCacheTest, CacheSurvivesReset) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000042ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Position root = parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.reset(root);
    const nnue::EvalResult first = stack.evaluate(root);
    stack.reset(root);
    const nnue::EvalResult second = stack.evaluate(root);
    EXPECT_EQ(first.score_cp, second.score_cp);
    EXPECT_EQ(first.stack_index, second.stack_index);
    EXPECT_EQ(first.score_cp, nnue::evaluate_position(root, *net, kernels).score_cp);
}

struct SearchOutcome {
    Move best = Move::none();
    search::Score score = 0;
    std::uint64_t nodes = 0;
};

// One depth-limited search on a pool with one thread, after ucinewgame-style clearing so that
// the history tables and the transposition table do not depend on earlier searches.
SearchOutcome search_once(search::ThreadPool& pool, const Position& root, int depth) {
    pool.clear();
    search::SearchLimits limits;
    limits.depth = depth;
    SearchOutcome outcome;
    search::SearchCallbacks callbacks;
    callbacks.on_info = [&outcome](const search::SearchInfo& info) {
        if (info.multipv == 1 && info.bound == search::Bound::Exact) outcome.score = info.score;
    };
    callbacks.on_best_move = [&outcome](Move best, Move) { outcome.best = best; };
    const auto started = pool.start_search(root, limits, search::SearchOptions{}, callbacks);
    if (!started) throw std::runtime_error("start_search failed: " + started.error());
    pool.wait();
    outcome.nodes = pool.nodes_total();
    return outcome;
}

TEST(SearchPawnCacheTest, SecondNetGivesSameSearchAsFreshPool) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const std::shared_ptr<const nnue::Network> net_a =
        nnue::Network::make_test_random(0x5eed000000000001ULL);
    const std::shared_ptr<const nnue::Network> net_b =
        nnue::Network::make_test_random(0x5eed000000000002ULL);
    const Position root = parse_or_die(std::string(kStartFen));
    constexpr int kDepth = 4;
    const cpu::SimdPath path = cpu::SimdPath::Avx2;

    search::TranspositionTable tt1;
    ASSERT_TRUE(tt1.resize(1, false));
    search::ThreadPool pool1(tt1);
    ASSERT_TRUE(pool1.set_thread_count(1));
    ASSERT_TRUE(pool1.set_network(net_a, path));
    (void)search_once(pool1, root, kDepth);  // fills this worker's pawn cache with net A's sums
    ASSERT_TRUE(pool1.set_network(net_b, path));
    const SearchOutcome second = search_once(pool1, root, kDepth);

    search::TranspositionTable tt2;
    ASSERT_TRUE(tt2.resize(1, false));
    search::ThreadPool pool2(tt2);
    ASSERT_TRUE(pool2.set_thread_count(1));
    ASSERT_TRUE(pool2.set_network(net_b, path));
    const SearchOutcome fresh = search_once(pool2, root, kDepth);

    EXPECT_FALSE(fresh.best == Move::none());
    EXPECT_TRUE(second.best == fresh.best);
    EXPECT_EQ(second.score, fresh.score);
    EXPECT_EQ(second.nodes, fresh.nodes);
}

}  // namespace
}  // namespace mm::test
