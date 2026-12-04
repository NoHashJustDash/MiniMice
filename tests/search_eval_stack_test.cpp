// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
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
#include "fixture_loader.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"
#include "search/eval_stack.h"

// Tests of search::EvalStack, the lazy incremental accumulator stack of the search. Every test
// drives the stack exactly as Worker::do_move / do_null_move do (moved piece read before
// make_move, captured piece read after it, strictly nested on_make / on_null / on_unmake) and
// compares EvalStack::evaluate against nnue::evaluate_position, which rebuilds the accumulator
// from the position with the scalar kernels. Scores and expert indices must be bit-identical for
// every kernel set the CPU supports.
namespace mm::test {
namespace {

using NamedKernels = std::pair<std::string, const nnue::KernelSet*>;

// Every kernel set the running CPU can execute: scalar, AVX2, and the AVX-512 paths when the OS
// and CPU support them (same selection rule as NnueTest.SimdMatchesScalarBitForBit).
std::vector<NamedKernels> available_kernel_sets() {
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

// One Position driven in lock step with one EvalStack per available kernel set.
class StackRig {
   public:
    StackRig(const nnue::Network& net, const Position& root)
        : net_(net), pos_(std::make_unique<Position>(root)) {
        for (const auto& [name, kernels] : available_kernel_sets()) {
            NamedStack named;
            named.name = name;
            named.stack = std::make_unique<search::EvalStack>();
            named.stack->set_network(net_, *kernels);
            stacks_.push_back(std::move(named));
        }
        reset_stacks();
    }

    // Starts a new "search" at another root with the same (dirty) stacks and refresh caches.
    void set_root(const Position& root) {
        pos_ = std::make_unique<Position>(root);
        history_.clear();
        reset_stacks();
    }

    [[nodiscard]] const Position& pos() const noexcept { return *pos_; }
    [[nodiscard]] std::size_t depth() const noexcept { return history_.size(); }

    void make(Move move) {
        const Piece moved = pos_->piece_at(move.from());
        pos_->make_move(move);
        for (NamedStack& named : stacks_) {
            named.stack->on_make(*pos_, move, moved, pos_->last_captured());
        }
        history_.push_back({move, false});
    }

    void make_null() {
        pos_->make_null_move();
        for (NamedStack& named : stacks_) named.stack->on_null();
        history_.push_back({Move::none(), true});
    }

    void unmake() {
        const Played played = history_.back();
        history_.pop_back();
        for (NamedStack& named : stacks_) named.stack->on_unmake();
        if (played.null) {
            pos_->unmake_null_move();
        } else {
            pos_->unmake_move(played.move);
        }
    }

    // Evaluates the current position with every stack and compares with the from-scratch
    // reference. Positions with the side to move in check are skipped: the search never
    // evaluates them (see EvalStack::evaluate), but the deltas leading through them still get
    // applied by the next evaluation further down the line.
    void check(const char* where) {
        if (pos_->in_check()) return;
        const nnue::EvalResult ref =
            nnue::evaluate_position(*pos_, net_, nnue::scalar_kernels());
        for (NamedStack& named : stacks_) {
            ASSERT_EQ(named.stack->depth(), history_.size()) << named.name << " " << where;
            const nnue::EvalResult got = named.stack->evaluate(*pos_);
            ASSERT_EQ(got.score_cp, ref.score_cp)
                << named.name << " score mismatch (" << where << ") at depth " << history_.size()
                << " on " << pos_->fen(true);
            ASSERT_EQ(got.stack_index, ref.stack_index)
                << named.name << " expert mismatch (" << where << ") at depth "
                << history_.size() << " on " << pos_->fen(true);
        }
    }

   private:
    struct NamedStack {
        std::string name;
        std::unique_ptr<search::EvalStack> stack;
    };
    struct Played {
        Move move;
        bool null = false;
    };

    void reset_stacks() {
        for (NamedStack& named : stacks_) named.stack->reset(*pos_);
    }

    const nnue::Network& net_;
    std::unique_ptr<Position> pos_;
    std::vector<NamedStack> stacks_;
    std::vector<Played> history_;
};

// Start positions: standard and Chess960 castling, en passant for both colours, promotions
// (quiet and capturing, both colours), and king-only endings whose random walks cross king
// buckets and the horizontal mirror line.
const std::vector<std::string>& handpicked_fens() {
    static const std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        "8/P6k/8/8/8/8/6K1/8 w - - 0 1",
        "1r2k1r1/8/8/8/8/8/8/1R2K1R1 w GBgb - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
        "4k3/8/8/8/3pP3/8/1p6/4K3 b - e3 0 1",
        "r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1",
    };
    return fens;
}

// Positions with few legal moves, small enough for a depth-3 walk of every line.
const std::vector<std::string>& low_branching_fens() {
    static const std::vector<std::string> fens = {
        "4k3/8/8/3pP3/8/8/8/3K4 w - d6 0 1",
        "8/P6k/8/8/8/8/6K1/8 w - - 0 1",
        "1r2k1r1/8/8/8/8/8/8/1R2K1R1 w GBgb - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
        "4k3/8/8/8/3pP3/8/1p6/4K3 b - e3 0 1",
        "r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1",
    };
    return fens;
}

// Every legal line of `depth` plies from the rig's position. Evaluates at every node when
// `eval_inner` is set, otherwise only at the leaves (so the leaf evaluation applies a chain of
// `depth` recorded deltas at once). With `null_ok`, a null move is also tried at each node whose
// side to move is not in check (never directly after another null move).
void walk(StackRig& rig, int depth, bool eval_inner, bool null_ok) {
    const MoveList legal = legal_moves(rig.pos());
    for (const Move move : legal) {
        rig.make(move);
        if (eval_inner || depth == 1) {
            ASSERT_NO_FATAL_FAILURE(rig.check("walk move"));
        }
        if (depth > 1) {
            ASSERT_NO_FATAL_FAILURE(walk(rig, depth - 1, eval_inner, null_ok));
        }
        rig.unmake();
    }
    if (null_ok && !rig.pos().in_check()) {
        rig.make_null();
        if (eval_inner || depth == 1) {
            ASSERT_NO_FATAL_FAILURE(rig.check("walk null"));
        }
        if (depth > 1) {
            ASSERT_NO_FATAL_FAILURE(walk(rig, depth - 1, eval_inner, false));
        }
        rig.unmake();
    }
}

struct Coverage {
    std::size_t captures = 0;
    std::size_t en_passant = 0;
    std::size_t castles = 0;
    std::size_t king_moves = 0;
    std::size_t nulls = 0;
    std::array<std::size_t, 4> promotions{};  // Knight, Bishop, Rook, Queen
};

void record_move(const Position& pos, Move move, Coverage& coverage) {
    const Piece moved = pos.piece_at(move.from());
    switch (move.kind()) {
        case MoveKind::Castle:
            ++coverage.castles;
            break;
        case MoveKind::EnPassant:
            ++coverage.en_passant;
            ++coverage.captures;
            break;
        case MoveKind::Promotion:
            ++coverage.promotions[index(move.promotion()) - index(PieceType::Knight)];
            if (!pos.piece_at(move.to()).empty()) ++coverage.captures;
            break;
        case MoveKind::Normal:
            if (!pos.piece_at(move.to()).empty()) ++coverage.captures;
            break;
    }
    if (moved.type == PieceType::King) ++coverage.king_moves;
}

// Random move choice biased toward the rare move kinds (castling, en passant, promotions), then
// toward captures and king moves, so that the playouts reach every update path.
Move pick_move(const Position& pos, const MoveList& legal, std::mt19937_64& rng) {
    std::vector<Move> special;
    std::vector<Move> noisy;
    for (const Move move : legal) {
        if (move.kind() != MoveKind::Normal) {
            special.push_back(move);
        } else if (!pos.piece_at(move.to()).empty() ||
                   pos.piece_at(move.from()).type == PieceType::King) {
            noisy.push_back(move);
        }
    }
    const std::uint64_t roll = rng() % 8U;
    if (!special.empty() && roll < 5U) return special[rng() % special.size()];
    if (!noisy.empty() && roll < 7U) return noisy[rng() % noisy.size()];
    return legal[rng() % legal.size()];
}

// Plays up to `max_plies` random plies (with random null moves), evaluating after each ply with
// probability eval_percent, then unmakes everything back to the root (evaluating after unmakes
// with the same probability, and always at the root) and checks the root evaluation.
void run_playout(StackRig& rig, std::mt19937_64& rng, int max_plies, unsigned eval_percent,
                 unsigned null_percent, Coverage& coverage) {
    bool last_was_null = false;
    for (int ply = 0; ply < max_plies; ++ply) {
        const MoveList legal = legal_moves(rig.pos());
        if (legal.empty()) break;
        if (!last_was_null && !rig.pos().in_check() && rng() % 100U < null_percent) {
            rig.make_null();
            ++coverage.nulls;
            last_was_null = true;
        } else {
            const Move move = pick_move(rig.pos(), legal, rng);
            record_move(rig.pos(), move, coverage);
            rig.make(move);
            last_was_null = false;
        }
        if (rng() % 100U < eval_percent) {
            ASSERT_NO_FATAL_FAILURE(rig.check("playout"));
        }
    }
    while (rig.depth() > 0) {
        rig.unmake();
        if (rig.depth() == 0 || rng() % 100U < eval_percent) {
            ASSERT_NO_FATAL_FAILURE(rig.check("unwind"));
        }
    }
}

std::vector<std::string> all_start_fens() {
    std::vector<std::string> fens = handpicked_fens();
    for (const char* name : {"perft_standard.txt", "perft_chess960.txt"}) {
        for (const auto& entry : load_perft_fixture(name)) fens.push_back(entry.fen);
    }
    return fens;
}

TEST(SearchEvalStackTest, AllKernelSetsAreExercised) {
    const std::vector<NamedKernels> sets = available_kernel_sets();
    // Scalar and AVX2 are always available (AVX2 is the baseline of the engine).
    EXPECT_GE(sets.size(), 2U);
}

TEST(SearchEvalStackTest, RootEvaluationMatchesReference) {
    const auto net = nnue::Network::make_test_random(0x5eed000000000001ULL);
    for (const std::string& fen : all_start_fens()) {
        SCOPED_TRACE(fen);
        const Position root = parse_or_die(fen);
        StackRig rig(*net, root);
        ASSERT_NO_FATAL_FAILURE(rig.check("root"));
    }
}

TEST(SearchEvalStackTest, ExhaustiveTwoPlyWalkMatchesReference) {
    const auto net = nnue::Network::make_test_random(0x5eed000000000002ULL);
    for (const std::string& fen : handpicked_fens()) {
        SCOPED_TRACE(fen);
        StackRig rig(*net, parse_or_die(fen));
        ASSERT_NO_FATAL_FAILURE(walk(rig, 2, /*eval_inner=*/true, /*null_ok=*/true));
        ASSERT_EQ(rig.depth(), 0U);
        ASSERT_NO_FATAL_FAILURE(rig.check("after walk"));
    }
}

TEST(SearchEvalStackTest, ExhaustiveThreePlyLazyWalkMatchesReference) {
    // Only the leaves are evaluated, so each leaf evaluation applies a chain of three recorded
    // deltas (or refreshes through the RefreshCache when a king changed slot on the way).
    const auto net = nnue::Network::make_test_random(0x5eed000000000003ULL);
    for (const std::string& fen : low_branching_fens()) {
        SCOPED_TRACE(fen);
        StackRig rig(*net, parse_or_die(fen));
        ASSERT_NO_FATAL_FAILURE(walk(rig, 3, /*eval_inner=*/false, /*null_ok=*/true));
        ASSERT_EQ(rig.depth(), 0U);
        ASSERT_NO_FATAL_FAILURE(rig.check("after walk"));
    }
}

TEST(SearchEvalStackTest, ThreePlyWalkEvaluatingEveryNodeMatchesReference) {
    // Evaluating at every node interleaves "ancestor already valid" and "ancestor stale" cases.
    const auto net = nnue::Network::make_test_random(0x5eed000000000004ULL);
    for (const std::string& fen : low_branching_fens()) {
        SCOPED_TRACE(fen);
        StackRig rig(*net, parse_or_die(fen));
        ASSERT_NO_FATAL_FAILURE(walk(rig, 3, /*eval_inner=*/true, /*null_ok=*/true));
        ASSERT_EQ(rig.depth(), 0U);
    }
}

TEST(SearchEvalStackTest, RandomPlayoutsEvaluatingEveryPlyMatchReference) {
    const auto net = nnue::Network::make_test_random(0x5eed000000000005ULL);
    std::mt19937_64 rng(0x1234abcd5678ef01ULL);
    Coverage coverage;
    const std::vector<std::string> fens = all_start_fens();
    StackRig rig(*net, parse_or_die(fens.front()));
    for (const std::string& fen : fens) {
        SCOPED_TRACE(fen);
        const Position root = parse_or_die(fen);
        // Two playouts per start position; the second one reuses the dirty stacks after a
        // set_root(), which must reset the entry 0 and the refresh cache.
        for (int round = 0; round < 2; ++round) {
            rig.set_root(root);
            ASSERT_NO_FATAL_FAILURE(rig.check("fresh root"));
            ASSERT_NO_FATAL_FAILURE(run_playout(rig, rng, 120, 100, 6, coverage));
            ASSERT_EQ(rig.depth(), 0U);
            ASSERT_TRUE(rig.pos() == root) << "unwinding did not restore the root";
        }
    }
    // The playouts must have reached every special update path, otherwise the test is vacuous.
    EXPECT_GT(coverage.captures, 0U);
    EXPECT_GT(coverage.en_passant, 0U);
    EXPECT_GT(coverage.castles, 0U);
    EXPECT_GT(coverage.king_moves, 0U);
    EXPECT_GT(coverage.nulls, 0U);
    for (std::size_t i = 0; i < coverage.promotions.size(); ++i) {
        EXPECT_GT(coverage.promotions[i], 0U) << "promotion piece index " << i << " never played";
    }
}

TEST(SearchEvalStackTest, RandomPlayoutsEvaluatingSporadicallyMatchReference) {
    // Evaluating on about one ply in five forces long chains of unevaluated deltas to be
    // applied in one go, with king-bucket refreshes hidden in the middle of the chain.
    const auto net = nnue::Network::make_test_random(0x5eed000000000006ULL);
    std::mt19937_64 rng(0x0fedcba987654321ULL);
    Coverage coverage;
    const std::vector<std::string> fens = all_start_fens();
    StackRig rig(*net, parse_or_die(fens.front()));
    for (const std::string& fen : fens) {
        SCOPED_TRACE(fen);
        rig.set_root(parse_or_die(fen));
        ASSERT_NO_FATAL_FAILURE(run_playout(rig, rng, 160, 20, 10, coverage));
        ASSERT_EQ(rig.depth(), 0U);
    }
}

TEST(SearchEvalStackTest, LongUnevaluatedChainThenUnwindMatchesReference) {
    const auto net = nnue::Network::make_test_random(0x5eed000000000007ULL);
    std::mt19937_64 rng(0x7777aaaa5555bbbbULL);
    for (const std::string& fen : handpicked_fens()) {
        SCOPED_TRACE(fen);
        StackRig rig(*net, parse_or_die(fen));
        Coverage coverage;
        int played = 0;
        while (played < 40) {
            const MoveList legal = legal_moves(rig.pos());
            if (legal.empty()) break;
            const Move move = pick_move(rig.pos(), legal, rng);
            record_move(rig.pos(), move, coverage);
            rig.make(move);
            ++played;
        }
        // One evaluation at the end of the whole chain (skipped by check() when in check, in
        // which case the chain is applied by the unwinding evaluation below).
        ASSERT_NO_FATAL_FAILURE(rig.check("end of chain"));
        while (rig.depth() > 0) rig.unmake();
        ASSERT_NO_FATAL_FAILURE(rig.check("root after chain"));
    }
}

TEST(SearchEvalStackTest, NullMoveAliasesParentEvaluationFeatures) {
    // After a null move only the side to move (and thus the expert/bucket selection) can differ;
    // the accumulator is the parent's. Check null at the root, null after a move, and a move
    // after a null move, all against the reference.
    const auto net = nnue::Network::make_test_random(0x5eed000000000008ULL);
    for (const std::string& fen : handpicked_fens()) {
        SCOPED_TRACE(fen);
        StackRig rig(*net, parse_or_die(fen));
        if (rig.pos().in_check()) continue;

        rig.make_null();
        ASSERT_NO_FATAL_FAILURE(rig.check("null at root"));
        const MoveList after_null = legal_moves(rig.pos());
        for (const Move move : after_null) {
            rig.make(move);
            ASSERT_NO_FATAL_FAILURE(rig.check("move after null"));
            rig.unmake();
        }
        rig.unmake();
        ASSERT_NO_FATAL_FAILURE(rig.check("root after null"));

        const MoveList legal = legal_moves(rig.pos());
        for (const Move move : legal) {
            rig.make(move);
            if (!rig.pos().in_check()) {
                rig.make_null();
                ASSERT_NO_FATAL_FAILURE(rig.check("null after move"));
                rig.unmake();
            }
            ASSERT_NO_FATAL_FAILURE(rig.check("move before null"));
            rig.unmake();
        }
    }
}

TEST(SearchEvalStackTest, DepthTracksPushesAndPops) {
    const auto net = nnue::Network::make_test_random(0x5eed000000000009ULL);
    const auto& kernels = nnue::scalar_kernels();
    search::EvalStack stack;
    stack.set_network(*net, kernels);
    Position pos = parse_or_die(std::string(kStartFen));
    stack.reset(pos);
    EXPECT_EQ(stack.depth(), 0U);

    const MoveList legal = legal_moves(pos);
    ASSERT_FALSE(legal.empty());
    const Move move = legal[0];
    const Piece moved = pos.piece_at(move.from());
    pos.make_move(move);
    stack.on_make(pos, move, moved, pos.last_captured());
    EXPECT_EQ(stack.depth(), 1U);
    pos.make_null_move();
    stack.on_null();
    EXPECT_EQ(stack.depth(), 2U);
    stack.on_unmake();
    pos.unmake_null_move();
    EXPECT_EQ(stack.depth(), 1U);
    stack.on_unmake();
    pos.unmake_move(move);
    EXPECT_EQ(stack.depth(), 0U);

    pos.make_move(move);
    stack.on_make(pos, move, moved, pos.last_captured());
    EXPECT_EQ(stack.depth(), 1U);
    stack.reset(pos);
    EXPECT_EQ(stack.depth(), 0U);
}

}  // namespace
}  // namespace mm::test
