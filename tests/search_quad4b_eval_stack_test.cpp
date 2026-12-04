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

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// Tests of the Quad-4b band handling of EvalStack (the trunk kept incrementally, the bands
// written over the band slots once per entry at evaluation, the `bands` flag cleared on every
// push and reset). Every evaluation through the stack must equal the from-scratch
// nnue::evaluate_position. They apply to Quad-4b builds only.
namespace mm::test {
namespace {

using NamedKernels = std::pair<std::string, const nnue::KernelSet*>;

std::vector<NamedKernels> all_kernel_sets() {
    const cpu::Features features = cpu::detect();
    std::vector<NamedKernels> sets;
    sets.emplace_back("scalar", &nnue::scalar_kernels());
    sets.emplace_back("AVX2", &nnue::avx2_kernels());
    if (features.avx512f && features.avx512bw && features.os_zmm) {
        sets.emplace_back("AVX-512", &nnue::avx512_kernels());
        if (features.avx512vnni) {
            sets.emplace_back("AVX-512 VNNI", &nnue::avx512vnni_kernels());
        }
    }
    return sets;
}

Position parse_or_die(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) throw std::runtime_error("bad test FEN '" + fen + "': " + parsed.error());
    return std::move(parsed.value());
}

// Favours castling, en passant and promotions (three times in four when one is available), then
// captures, pawn moves and king moves, then anything. These are the moves that change king
// buckets, mirrors, pawn structures and quadrant contents, which is where the bands can go wrong.
Move pick_line_move(const Position& pos, const MoveList& legal, std::mt19937_64& rng) {
    std::vector<Move> special;
    std::vector<Move> noisy;
    for (const Move move : legal) {
        if (move.kind() != MoveKind::Normal) {
            special.push_back(move);
        } else if (!pos.piece_at(move.to()).empty() ||
                   pos.piece_at(move.from()).type == PieceType::Pawn ||
                   pos.piece_at(move.from()).type == PieceType::King) {
            noisy.push_back(move);
        }
    }
    const std::uint64_t roll = rng() % 4U;
    if (!special.empty() && roll < 3U) return special[rng() % special.size()];
    if (!noisy.empty()) return noisy[rng() % noisy.size()];
    return legal[rng() % legal.size()];
}

// A king move that crosses the line between files d and e (it flips that side's mirror flag), if
// there is one.
bool find_mirror_crossing(const Position& pos, const MoveList& legal, Move& out) {
    for (const Move move : legal) {
        if (move.kind() != MoveKind::Normal) continue;
        if (pos.piece_at(move.from()).type != PieceType::King) continue;
        if ((file_of(move.from()) >= 4) != (file_of(move.to()) >= 4)) {
            out = move;
            return true;
        }
    }
    return false;
}

const std::vector<std::string>& test_fens() {
    static const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/8/8/3pP3/8/8/PPP5/4K3 w - d6 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    };
    return fens;
}

// Kings next to the d/e line with pieces and pawns around them: king moves flip the mirror
// flags (a refresh of that half, new pawn and quadrant identities) all the time.
const std::vector<std::string>& mirror_fens() {
    static const std::vector<std::string> fens = {
        "4k3/pp1n1pp1/8/3p4/3P4/8/PP1N1PP1/3K4 w - - 0 1",
        "3k4/2p2p2/1n6/8/8/6N1/2P2P2/4K3 b - - 0 1",
        "3k4/1p2r1p1/8/2pP4/2P1p3/8/1P2R1P1/4K3 w - c6 0 1",
        "8/3k4/2n1b3/3p4/4P3/3B1N2/4K3/8 w - - 0 1",
    };
    return fens;
}

// A seeded random walk that goes down (a random legal move, favouring special moves, captures,
// pawn and king moves half of the time), up (unmake) and makes null moves when not in check. It
// evaluates at only about half of the nodes that are not in check, sometimes twice, so that
// chains of unevaluated entries, deltas replayed over several plies, reused stack slots and
// repeated evaluations of one entry all occur.
struct WalkStats {
    std::size_t steps = 0;
    std::size_t evaluations = 0;
    std::size_t nulls = 0;
    std::size_t ups = 0;
    std::size_t max_depth = 0;
};

void random_walk_and_compare(const std::string& fen, std::uint64_t seed, std::size_t steps,
                             const nnue::Network& net, const nnue::KernelSet& kernels,
                             WalkStats& stats) {
    constexpr std::size_t kMaxWalkDepth = 40;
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

    const auto go_up = [&] {
        const Played played = history.back();
        history.pop_back();
        stack.on_unmake();
        if (played.null) {
            pos.unmake_null_move();
        } else {
            pos.unmake_move(played.move);
        }
        ++stats.ups;
    };

    for (std::size_t step = 0; step < steps; ++step) {
        ++stats.steps;
        const std::uint64_t roll = rng() % 10U;
        if (!history.empty() && (roll < 4U || history.size() >= kMaxWalkDepth)) {
            go_up();
        } else if (roll == 9U && !pos.in_check() && (history.empty() || !history.back().null)) {
            pos.make_null_move();
            stack.on_null();
            history.push_back({Move::none(), true});
            ++stats.nulls;
        } else {
            const MoveList legal = legal_moves(pos);
            if (legal.empty()) {
                if (history.empty()) break;
                go_up();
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
        const nnue::EvalResult ref = nnue::evaluate_position(pos, net, nnue::scalar_kernels());
        const int repeats = rng() % 4U == 0U ? 2 : 1;
        for (int r = 0; r < repeats; ++r) {
            const nnue::EvalResult got = stack.evaluate(pos);
            ASSERT_EQ(got.score_cp, ref.score_cp)
                << "step " << step << " depth " << history.size() << " on " << pos.fen(true);
            ASSERT_EQ(got.stack_index, ref.stack_index)
                << "step " << step << " depth " << history.size() << " on " << pos.fen(true);
            ++stats.evaluations;
        }
    }
}

TEST(SearchQuad4bEvalStackTest, RandomWalkWithUnmakesAndNullsMatchesFromScratch) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b051ULL);
    std::uint64_t seed = 0xb4000;
    for (const auto& [name, kernels] : all_kernel_sets()) {
        SCOPED_TRACE(name);
        WalkStats stats;
        for (const std::string& fen : test_fens()) {
            SCOPED_TRACE(fen);
            ASSERT_NO_FATAL_FAILURE(random_walk_and_compare(fen, seed++, 3000, *net, *kernels,
                                                            stats));
        }
        for (const std::string& fen : mirror_fens()) {
            SCOPED_TRACE(fen);
            ASSERT_NO_FATAL_FAILURE(random_walk_and_compare(fen, seed++, 2000, *net, *kernels,
                                                            stats));
        }
        EXPECT_GE(stats.steps, 5000U);
        EXPECT_GT(stats.evaluations, 2000U);
        EXPECT_GT(stats.ups, 500U);
        EXPECT_GT(stats.nulls, 50U);
        EXPECT_GE(stats.max_depth, 8U);
    }
}

// Lines that keep moving a king across the d/e line (a refresh of that half and new mirror flags
// for the bands), evaluated after every ply, with a null move and the parent evaluated again
// after each crossing.
TEST(SearchQuad4bEvalStackTest, KingMovesAcrossTheMirrorLine) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b052ULL);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0xb5000);
    std::size_t crossings = 0;
    for (const auto& [name, kernels] : all_kernel_sets()) {
        SCOPED_TRACE(name);
        for (const std::string& fen : mirror_fens()) {
            SCOPED_TRACE(fen);
            Position pos = parse_or_die(fen);
            search::EvalStack stack;
            stack.set_network(*net, *kernels);
            stack.reset(pos);
            std::vector<Move> line;
            for (int ply = 0; ply < 24; ++ply) {
                const MoveList legal = legal_moves(pos);
                if (legal.empty()) break;
                Move move = Move::none();
                const bool crossing = find_mirror_crossing(pos, legal, move);
                if (!crossing) move = pick_line_move(pos, legal, rng);
                const Piece moved = pos.piece_at(move.from());
                pos.make_move(move);
                stack.on_make(pos, move, moved, pos.last_captured());
                line.push_back(move);
                if (crossing) ++crossings;
                if (pos.in_check()) continue;
                const nnue::EvalResult ref = nnue::evaluate_position(pos, *net, scalar);
                const nnue::EvalResult got = stack.evaluate(pos);
                ASSERT_EQ(got.score_cp, ref.score_cp) << "ply " << ply << " on " << pos.fen(true);
                ASSERT_EQ(got.stack_index, ref.stack_index);
                // A null move below this entry, evaluated, then this entry again.
                pos.make_null_move();
                stack.on_null();
                const nnue::EvalResult null_ref = nnue::evaluate_position(pos, *net, scalar);
                ASSERT_EQ(stack.evaluate(pos).score_cp, null_ref.score_cp)
                    << "null after ply " << ply << " on " << pos.fen(true);
                stack.on_unmake();
                pos.unmake_null_move();
                ASSERT_EQ(stack.evaluate(pos).score_cp, ref.score_cp)
                    << "after the null, ply " << ply << " on " << pos.fen(true);
            }
            // Unwind the whole line, evaluating on the way up (entries made valid only as steps
            // of a replay, and entries whose bands were written before).
            while (!line.empty()) {
                stack.on_unmake();
                pos.unmake_move(line.back());
                line.pop_back();
                if (pos.in_check()) continue;
                ASSERT_EQ(stack.evaluate(pos).score_cp,
                          nnue::evaluate_position(pos, *net, scalar).score_cp)
                    << "unwinding on " << pos.fen(true);
            }
        }
    }
    EXPECT_GT(crossings, 20U);
}

// Evaluates a node, goes down to a child and evaluates it, pops it and evaluates the node again:
// the child's evaluation must not leave anything behind in the parent's entry.
TEST(SearchQuad4bEvalStackTest, ChildThenParentAgain) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b053ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    std::mt19937_64 rng(0xb6000);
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
            const Move next = pick_line_move(pos, legal, rng);
            const Piece moved = pos.piece_at(next.from());
            pos.make_move(next);
            stack.on_make(pos, next, moved, pos.last_captured());
        }
    }
    EXPECT_GT(children, 50U);
}

// Evaluating one entry again reuses its bands: the same score, and no further cache probe.
TEST(SearchQuad4bEvalStackTest, RepeatedEvaluationReusesTheBands) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b054ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    Position pos = parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.reset(pos);
    std::mt19937_64 rng(0xb7000);
    std::size_t compared = 0;
    for (int ply = 0; ply < 30; ++ply) {
        const MoveList legal = legal_moves(pos);
        if (legal.empty()) break;
        const Move move = pick_line_move(pos, legal, rng);
        const Piece moved = pos.piece_at(move.from());
        pos.make_move(move);
        stack.on_make(pos, move, moved, pos.last_captured());
        if (pos.in_check()) continue;
        const nnue::EvalResult first = stack.evaluate(pos);
        const std::uint64_t pawn_probes = stack.pawn_cache_probes();
        const std::uint64_t quad_probes = stack.pair_cache_probes();
        EXPECT_GT(pawn_probes, 0U);
        const nnue::EvalResult second = stack.evaluate(pos);
        const nnue::EvalResult third = stack.evaluate(pos);
        EXPECT_EQ(stack.pawn_cache_probes(), pawn_probes) << "ply " << ply + 1;
        EXPECT_EQ(stack.pair_cache_probes(), quad_probes) << "ply " << ply + 1;
        ASSERT_EQ(first.score_cp, second.score_cp) << "ply " << ply + 1 << " on " << pos.fen(true);
        ASSERT_EQ(first.score_cp, third.score_cp) << "ply " << ply + 1 << " on " << pos.fen(true);
        ASSERT_EQ(first.stack_index, second.stack_index);
        ASSERT_EQ(first.score_cp, nnue::evaluate_position(pos, *net, kernels).score_cp)
            << "ply " << ply + 1 << " on " << pos.fen(true);
        ++compared;
    }
    EXPECT_GT(compared, 10U);
}

// A null move changes no piece: its entry takes the parent's bands with the copied halves. The
// null-move child of an evaluated entry is evaluated with no cache probe, also when its halves
// were copied as a step of a later child's replay; the null-move child of an entry that was never
// evaluated writes its bands. Every value equals the from-scratch evaluation.
TEST(SearchQuad4bEvalStackTest, NullMoveTakesTheParentsBands) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b058ULL);
    const nnue::KernelSet& scalar = nnue::scalar_kernels();
    std::mt19937_64 rng(0xb9000);
    std::size_t inherited = 0;
    std::size_t written = 0;
    for (const auto& [name, kernels] : all_kernel_sets()) {
        SCOPED_TRACE(name);
        for (const std::string& fen : test_fens()) {
            SCOPED_TRACE(fen);
            Position pos = parse_or_die(fen);
            search::EvalStack stack;
            stack.set_network(*net, *kernels);
            stack.reset(pos);
            for (int ply = 0; ply < 16; ++ply) {
                const MoveList legal = legal_moves(pos);
                if (legal.empty()) break;
                const Move move = pick_line_move(pos, legal, rng);
                const Piece moved = pos.piece_at(move.from());
                pos.make_move(move);
                stack.on_make(pos, move, moved, pos.last_captured());
                if (pos.in_check()) continue;
                const bool evaluate_parent = ply % 2 == 0;
                if (evaluate_parent) {
                    ASSERT_EQ(stack.evaluate(pos).score_cp,
                              nnue::evaluate_position(pos, *net, scalar).score_cp)
                        << "ply " << ply << " on " << pos.fen(true);
                }

                // The null move, evaluated at once. (The side that just moved is not in check.)
                pos.make_null_move();
                stack.on_null();
                const nnue::EvalResult null_ref = nnue::evaluate_position(pos, *net, scalar);
                const std::uint64_t pawn_probes = stack.pawn_cache_probes();
                const std::uint64_t quad_probes = stack.pair_cache_probes();
                const nnue::EvalResult null_got = stack.evaluate(pos);
                ASSERT_EQ(null_got.score_cp, null_ref.score_cp)
                    << "null after ply " << ply << " on " << pos.fen(true);
                ASSERT_EQ(null_got.stack_index, null_ref.stack_index);
                if (evaluate_parent) {
                    EXPECT_EQ(stack.pawn_cache_probes(), pawn_probes) << "ply " << ply;
                    EXPECT_EQ(stack.pair_cache_probes(), quad_probes) << "ply " << ply;
                    ++inherited;
                } else {
                    EXPECT_GT(stack.pawn_cache_probes(), pawn_probes) << "ply " << ply;
                    ++written;
                }
                stack.on_unmake();
                pos.unmake_null_move();

                // The null move again, this time made valid as a step of its child's replay (when
                // the child is evaluated), then evaluated itself after the child is gone.
                pos.make_null_move();
                stack.on_null();
                const MoveList replies = legal_moves(pos);
                if (!replies.empty()) {
                    const Move reply = pick_line_move(pos, replies, rng);
                    const Piece reply_moved = pos.piece_at(reply.from());
                    pos.make_move(reply);
                    stack.on_make(pos, reply, reply_moved, pos.last_captured());
                    if (!pos.in_check()) {
                        ASSERT_EQ(stack.evaluate(pos).score_cp,
                                  nnue::evaluate_position(pos, *net, scalar).score_cp)
                            << "reply below the null after ply " << ply << " on "
                            << pos.fen(true);
                    }
                    stack.on_unmake();
                    pos.unmake_move(reply);
                }
                const std::uint64_t pawn_probes_again = stack.pawn_cache_probes();
                ASSERT_EQ(stack.evaluate(pos).score_cp, null_ref.score_cp)
                    << "null again after ply " << ply << " on " << pos.fen(true);
                if (evaluate_parent) {
                    EXPECT_EQ(stack.pawn_cache_probes(), pawn_probes_again) << "ply " << ply;
                }
                stack.on_unmake();
                pos.unmake_null_move();
            }
        }
    }
    EXPECT_GT(inherited, 20U);
    EXPECT_GT(written, 20U);
}

// The bands of entry 0 are written again after reset() (the root may be a new position in the
// same slot), and the caches survive reset(): the second evaluation of the same root is served
// from them. reset_pawn_cache_counters() zeroes both caches' counters; clear_pawn_cache() makes
// the next evaluation miss again.
TEST(SearchQuad4bEvalStackTest, CachesHitAcrossResetAndCountersFollow) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(0x5eed00000000b055ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    const Position root =
        parse_or_die("r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
    const Position other = parse_or_die("4k3/pp1n1pp1/8/3p4/3P4/8/PP1N1PP1/3K4 w - - 0 1");
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    stack.clear_pawn_cache();
    stack.reset_pawn_cache_counters();
    EXPECT_EQ(stack.pawn_cache_probes(), 0U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);
    EXPECT_EQ(stack.pair_cache_probes(), 0U);
    EXPECT_EQ(stack.pair_cache_hits(), 0U);

    stack.reset(root);
    const nnue::EvalResult first = stack.evaluate(root);
    const std::uint64_t pawn_probes = stack.pawn_cache_probes();
    const std::uint64_t quad_probes = stack.pair_cache_probes();
    EXPECT_GT(pawn_probes, 0U);
    EXPECT_GT(quad_probes, 0U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);
    EXPECT_EQ(stack.pair_cache_hits(), 0U);

    // The same root again: every probe hits.
    stack.reset(root);
    const nnue::EvalResult second = stack.evaluate(root);
    EXPECT_EQ(stack.pawn_cache_probes(), 2 * pawn_probes);
    EXPECT_EQ(stack.pawn_cache_hits(), pawn_probes);
    EXPECT_EQ(stack.pair_cache_probes(), 2 * quad_probes);
    EXPECT_EQ(stack.pair_cache_hits(), quad_probes);

    EXPECT_EQ(first.score_cp, second.score_cp);
    EXPECT_EQ(first.stack_index, second.stack_index);
    EXPECT_EQ(first.score_cp, nnue::evaluate_position(root, *net, kernels).score_cp);

    // Another root in the same slot, then the first root again: each evaluation must be of its
    // own position (entry 0's bands are written again after every reset()).
    stack.reset(other);
    EXPECT_EQ(stack.evaluate(other).score_cp,
              nnue::evaluate_position(other, *net, kernels).score_cp);
    stack.reset(root);
    EXPECT_EQ(stack.evaluate(root).score_cp, first.score_cp);

    stack.reset_pawn_cache_counters();
    EXPECT_EQ(stack.pawn_cache_probes(), 0U);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);
    EXPECT_EQ(stack.pair_cache_probes(), 0U);
    EXPECT_EQ(stack.pair_cache_hits(), 0U);

    stack.clear_pawn_cache();
    stack.reset(root);
    const nnue::EvalResult third = stack.evaluate(root);
    EXPECT_EQ(stack.pawn_cache_probes(), pawn_probes);
    EXPECT_EQ(stack.pawn_cache_hits(), 0U);
    EXPECT_EQ(stack.pair_cache_probes(), quad_probes);
    EXPECT_EQ(stack.pair_cache_hits(), 0U);
    EXPECT_EQ(third.score_cp, first.score_cp);
}

// After a net change (the Worker's sequence: set_network, clear_pawn_cache, reset) every
// evaluation equals the second net's reference, not the first net's.
TEST(SearchQuad4bEvalStackTest, NetChangeGivesSecondNetsValues) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net_a = nnue::Network::make_test_random(0x5eed00000000b056ULL);
    const auto net_b = nnue::Network::make_test_random(0x5eed00000000b057ULL);
    const nnue::KernelSet& kernels = nnue::scalar_kernels();
    search::EvalStack stack;

    std::size_t compared = 0;
    std::size_t differing = 0;
    for (const std::string& fen : test_fens()) {
        SCOPED_TRACE(fen);
        Position pos_a = parse_or_die(fen);
        stack.set_network(*net_a, kernels);
        stack.reset(pos_a);
        std::mt19937_64 rng_a(0xb8000);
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

        stack.set_network(*net_b, kernels);
        stack.clear_pawn_cache();
        Position pos_b = parse_or_die(fen);
        stack.reset(pos_b);
        std::mt19937_64 rng_b(0xb8000);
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
    EXPECT_GT(differing, 0U);
}

}  // namespace
}  // namespace mm::test
