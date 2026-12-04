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
#include "search/eval_stack.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
//
// Tests of the Quad-4 band handling of EvalStack (parts held by value per entry and
// perspective, copied from the parent on a delta or a null move, cleared on a refresh). Every
// evaluation through the stack must equal the from-scratch nnue::evaluate_position. They apply
// to Quad-4 builds only.
namespace mm::test {
namespace {

Position parse_or_die(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) throw std::runtime_error("bad test FEN '" + fen + "': " + parsed.error());
    return std::move(parsed.value());
}

// Favours castling, en passant and promotions (three times in four when one is available), then
// captures and pawn moves, then anything. These are the moves that change king buckets, mirrors
// and pawn structures, which is where the bands can go wrong.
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

const std::vector<std::string>& test_fens() {
    static const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/8/8/3pP3/8/8/PPP5/4K3 w - d6 0 1",
    };
    return fens;
}

// A seeded random walk that goes down (a random legal move, favouring special moves, captures
// and pawn moves half of the time), up (unmake) and makes null moves when not in check. It
// evaluates at only about half of the nodes that are not in check, so that chains of
// unevaluated entries, deltas replayed over several plies and reused stack slots all occur.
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

TEST(SearchQuad4EvalStackTest, RandomWalkWithUnmakesAndNullsMatchesFromScratch) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000051ULL);
    WalkStats stats;
    std::uint64_t seed = 0x4000;
    for (const std::string& fen : test_fens()) {
        SCOPED_TRACE(fen);
        ASSERT_NO_FATAL_FAILURE(random_walk_and_compare(fen, seed++, 5000, *net, stats));
    }
    EXPECT_GE(stats.steps, 5000U);
    EXPECT_GT(stats.evaluations, 2000U);
    EXPECT_GT(stats.ups, 500U);
    EXPECT_GT(stats.nulls, 50U);
    EXPECT_GE(stats.max_depth, 8U);
}

// Evaluates a node, goes down to a child and evaluates it, pops it and evaluates the node again:
// the child's evaluation must not leave anything behind in the parent's entry.
TEST(SearchQuad4EvalStackTest, ChildThenParentAgain) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000052ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    std::mt19937_64 rng(0x5000);
    std::size_t children = 0;
    for (const std::string& fen : test_fens()) {
        SCOPED_TRACE(fen);
        Position pos = parse_or_die(fen);
        search::EvalStack stack;
        stack.set_network(*net, kernels);
        stack.reset(pos);
        for (int ply = 0; ply < 30; ++ply) {
            const MoveList legal = legal_moves(pos);
            if (legal.empty()) break;
            if (!pos.in_check()) {
                const nnue::EvalResult parent_ref = nnue::evaluate_position(pos, *net, kernels);
                const nnue::EvalResult parent_first = stack.evaluate(pos);
                ASSERT_EQ(parent_first.score_cp, parent_ref.score_cp)
                    << "ply " << ply << " on " << pos.fen(true);
                // Up to three children of this node, each evaluated and popped.
                for (int child = 0; child < 3; ++child) {
                    const Move move = pick_line_move(pos, legal, rng);
                    const Piece moved = pos.piece_at(move.from());
                    pos.make_move(move);
                    stack.on_make(pos, move, moved, pos.last_captured());
                    if (!pos.in_check()) {
                        const nnue::EvalResult child_ref =
                            nnue::evaluate_position(pos, *net, kernels);
                        const nnue::EvalResult child_got = stack.evaluate(pos);
                        ASSERT_EQ(child_got.score_cp, child_ref.score_cp)
                            << "child of ply " << ply << " on " << pos.fen(true);
                        ++children;
                    }
                    stack.on_unmake();
                    pos.unmake_move(move);
                    const nnue::EvalResult parent_again = stack.evaluate(pos);
                    ASSERT_EQ(parent_again.score_cp, parent_ref.score_cp)
                        << "parent after child, ply " << ply << " on " << pos.fen(true);
                    ASSERT_EQ(parent_again.stack_index, parent_ref.stack_index);
                }
            }
            // Continue the line.
            const Move next = pick_line_move(pos, legal, rng);
            const Piece moved = pos.piece_at(next.from());
            pos.make_move(next);
            stack.on_make(pos, next, moved, pos.last_captured());
        }
    }
    EXPECT_GT(children, 50U);
}

TEST(SearchQuad4EvalStackTest, EvaluatingTwiceGivesSameScore) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000053ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    Position pos = parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.reset(pos);
    std::mt19937_64 rng(0x6000);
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

// The bands of an entry may hold the part of an entry below it (the part is not copied when a
// delta is replayed). Evaluates a node, goes several plies down without evaluating, evaluates
// the deepest node, then evaluates each node on the way back up (each was made valid only as a
// step of the replay and still refers to the part below), then the deepest line again.
TEST(SearchQuad4EvalStackTest, ReplayedEntriesReferToPartsBelow) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000057ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    std::mt19937_64 rng(0x8000);
    std::size_t compared = 0;
    for (const std::string& fen : test_fens()) {
        SCOPED_TRACE(fen);
        Position pos = parse_or_die(fen);
        search::EvalStack stack;
        stack.set_network(*net, kernels);
        stack.reset(pos);
        for (int line_no = 0; line_no < 6; ++line_no) {
            if (!pos.in_check()) {
                ASSERT_EQ(stack.evaluate(pos).score_cp,
                          nnue::evaluate_position(pos, *net, kernels).score_cp);
            }
            std::vector<Move> line;
            for (int ply = 0; ply < 6; ++ply) {
                const MoveList legal = legal_moves(pos);
                if (legal.empty()) break;
                const Move move = pick_line_move(pos, legal, rng);
                const Piece moved = pos.piece_at(move.from());
                pos.make_move(move);
                stack.on_make(pos, move, moved, pos.last_captured());
                line.push_back(move);
            }
            if (!pos.in_check()) {
                ASSERT_EQ(stack.evaluate(pos).score_cp,
                          nnue::evaluate_position(pos, *net, kernels).score_cp)
                    << "deep node on " << pos.fen(true);
                ++compared;
            }
            while (line.size() > 1) {
                stack.on_unmake();
                pos.unmake_move(line.back());
                line.pop_back();
                if (pos.in_check()) continue;
                const nnue::EvalResult ref = nnue::evaluate_position(pos, *net, kernels);
                const nnue::EvalResult got = stack.evaluate(pos);
                ASSERT_EQ(got.score_cp, ref.score_cp) << "on the way up on " << pos.fen(true);
                ASSERT_EQ(got.stack_index, ref.stack_index);
                ++compared;
            }
            // Continue from the first node of the line (it stays on the stack).
        }
    }
    EXPECT_GT(compared, 40U);
}

// The pawn cache survives reset(): the second evaluation of the same root is served from it.
// Counters: a cold cache gives one probe per perspective and no hit; after reset() the same
// evaluation probes twice more and hits twice. reset_pawn_cache_counters() zeroes both.
TEST(SearchQuad4EvalStackTest, PawnCacheHitsAcrossReset) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(0x5eed000000000054ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Position root =
        parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.clear_pawn_cache();
    stack.reset_pawn_cache_counters();
    EXPECT_EQ(stack.pawn_cache_probes(), 0U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);

    stack.reset(root);
    const nnue::EvalResult first = stack.evaluate(root);
    EXPECT_EQ(stack.pawn_cache_probes(), 2U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);

    stack.reset(root);
    const nnue::EvalResult second = stack.evaluate(root);
    EXPECT_EQ(stack.pawn_cache_probes(), 4U);
    EXPECT_EQ(stack.pawn_cache_hits(), 2U);

    EXPECT_EQ(first.score_cp, second.score_cp);
    EXPECT_EQ(first.stack_index, second.stack_index);
    EXPECT_EQ(first.score_cp, nnue::evaluate_position(root, *net, kernels).score_cp);

    stack.reset_pawn_cache_counters();
    EXPECT_EQ(stack.pawn_cache_probes(), 0U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);

    // Clearing forgets the entries: the next evaluation misses again.
    stack.clear_pawn_cache();
    stack.reset(root);
    const nnue::EvalResult third = stack.evaluate(root);
    EXPECT_EQ(stack.pawn_cache_probes(), 2U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);
    EXPECT_EQ(third.score_cp, first.score_cp);
}

// After a net change (the Worker's sequence: set_network, clear_pawn_cache, reset) every
// evaluation equals the second net's reference, not the first net's.
TEST(SearchQuad4EvalStackTest, NetChangeGivesSecondNetsValues) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net_a = nnue::Network::make_test_random(0x5eed000000000055ULL);
    const auto net_b = nnue::Network::make_test_random(0x5eed000000000056ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    search::EvalStack stack;

    std::size_t compared = 0;
    std::size_t differing = 0;
    for (const std::string& fen : test_fens()) {
        SCOPED_TRACE(fen);
        // Fill the pawn cache and the entries with net A's sums.
        Position pos_a = parse_or_die(fen);
        stack.set_network(*net_a, kernels);
        stack.reset(pos_a);
        std::mt19937_64 rng_a(0x7000);
        for (int ply = 0; ply < 12; ++ply) {
            const MoveList legal = legal_moves(pos_a);
            if (legal.empty()) break;
            const Move move = pick_line_move(pos_a, legal, rng_a);
            const Piece moved = pos_a.piece_at(move.from());
            pos_a.make_move(move);
            stack.on_make(pos_a, move, moved, pos_a.last_captured());
            if (pos_a.in_check()) continue;
            ASSERT_EQ(stack.evaluate(pos_a).score_cp,
                      nnue::evaluate_position(pos_a, *net_a, kernels).score_cp);
        }

        // Switch to net B and replay the same kind of line.
        stack.set_network(*net_b, kernels);
        stack.clear_pawn_cache();
        Position pos_b = parse_or_die(fen);
        stack.reset(pos_b);
        std::mt19937_64 rng_b(0x7000);
        for (int ply = 0; ply < 12; ++ply) {
            const MoveList legal = legal_moves(pos_b);
            if (legal.empty()) break;
            const Move move = pick_line_move(pos_b, legal, rng_b);
            const Piece moved = pos_b.piece_at(move.from());
            pos_b.make_move(move);
            stack.on_make(pos_b, move, moved, pos_b.last_captured());
            if (pos_b.in_check()) continue;
            const nnue::EvalResult ref_b = nnue::evaluate_position(pos_b, *net_b, kernels);
            const nnue::EvalResult got = stack.evaluate(pos_b);
            ASSERT_EQ(got.score_cp, ref_b.score_cp) << "ply " << ply + 1 << " on " << pos_b.fen(true);
            ASSERT_EQ(got.stack_index, ref_b.stack_index)
                << "ply " << ply + 1 << " on " << pos_b.fen(true);
            ++compared;
            if (ref_b.score_cp != nnue::evaluate_position(pos_b, *net_a, kernels).score_cp) {
                ++differing;
            }
        }
    }
    EXPECT_GE(compared, 20U);
    // The two nets really are different, so the test can tell them apart.
    EXPECT_GT(differing, 0U);
}

}  // namespace
}  // namespace mm::test
