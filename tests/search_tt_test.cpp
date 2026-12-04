// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "board/types.h"
#include "search/params.h"
#include "search/tt.h"
#include "search/types.h"
#include "util/result.h"

// Tests of the shared transposition table (search/tt.h, search/tt.cpp).
//
// The cluster of a key is mul_hi64(key, cluster_count). For power-of-two table sizes that is the
// top log2(cluster_count) bits of the key, and the entry check uses the low 16 bits, so the tests
// build keys that land in a chosen cluster with a chosen 16-bit check value (cluster_key below).
// Keys of the same cluster that differ in their low 16 bits compete for that cluster's six slots.
namespace mm::test {
namespace {

using search::Bound;
using search::Score;
using search::TranspositionTable;
using search::TtProbe;

constexpr Square kFrom = 12;
constexpr Square kTo = 28;
const Move kMove = Move::make_normal(kFrom, kTo);

// A key in cluster `cluster` of `tt` whose check value (low 16 bits) is `key16`. `salt` fills
// bits 16..31, which neither select the cluster nor take part in the check.
std::uint64_t cluster_key(const TranspositionTable& tt, std::size_t cluster, std::uint16_t key16,
                          std::uint64_t salt = 0) {
    if (!std::has_single_bit(tt.cluster_count()) || cluster >= tt.cluster_count()) {
        throw std::logic_error("cluster_key needs a power-of-two table and a valid cluster");
    }
    const unsigned log2_clusters = static_cast<unsigned>(std::countr_zero(tt.cluster_count()));
    const unsigned shift = 64U - log2_clusters;
    return (static_cast<std::uint64_t>(cluster) << shift) | ((salt & 0xFFFFU) << 16U) | key16;
}

// Saves a plain Exact entry for `key` (a probe first, as the search does).
void save_exact(const TranspositionTable& tt, std::uint64_t key, int depth, Score score = 10,
                Move move = kMove, Score eval = 20) {
    const TtProbe probe = tt.probe(key, 0, 0);
    probe.writer.save(key, score, 0, false, Bound::Exact, depth, move, eval);
}

unsigned generation_of(const TranspositionTable& table) {
    return static_cast<unsigned>(table.generation());
}

// Sets one search parameter through the public API; the destructor restores its descriptor
// default, so a failing test cannot leak the setting into other tests.
class ParamGuard {
   public:
    explicit ParamGuard(const char* name) : name_(name) { restore(); }
    ~ParamGuard() { restore(); }
    ParamGuard(const ParamGuard&) = delete;
    ParamGuard& operator=(const ParamGuard&) = delete;

    static void set(const char* name, int value) {
        const auto result = search::set_param(name, value);
        ASSERT_TRUE(result) << (result ? "" : result.error());
    }

   private:
    void restore() const {
        const search::ParamDescriptor* descriptor = search::find_param(name_);
        if (descriptor != nullptr) {
            search::mutable_params().*(descriptor->member) = descriptor->default_value;
        }
    }
    const char* name_;
};

class TtTest : public ::testing::Test {
   protected:
    void SetUp() override {
        const Result<void> resized = tt.resize(1, false);
        ASSERT_TRUE(resized) << resized.error();
        ASSERT_EQ(tt.cluster_count(), std::size_t{16384});
    }

    TranspositionTable tt;
};

TEST_F(TtTest, EmptyTableMissesWithDefaults) {
    const TtProbe probe = tt.probe(cluster_key(tt, 3, 0x1234), 0, 0);
    EXPECT_FALSE(probe.hit);
    EXPECT_EQ(probe.move, Move::none());
    EXPECT_EQ(probe.score, search::kScoreNone);
    EXPECT_EQ(probe.eval, search::kScoreNone);
    EXPECT_EQ(probe.depth, 0);
    EXPECT_EQ(probe.bound, Bound::None);
    EXPECT_FALSE(probe.pv);
    EXPECT_EQ(tt.hashfull(), 0);
    EXPECT_EQ(generation_of(tt), 0U);
}

TEST_F(TtTest, StoreProbeRoundTripsEveryField) {
    const std::array<Bound, 3> bounds{Bound::Upper, Bound::Lower, Bound::Exact};
    const std::array<int, 5> depths{0, 1, 17, 100, 254};
    const std::array<Score, 4> evals{-1234, 0, 777, search::kScoreNone};

    std::size_t counter = 0;
    for (const Bound bound : bounds) {
        for (const bool pv : {false, true}) {
            for (const int depth : depths) {
                for (const Score eval : evals) {
                    ++counter;  // every combination gets its own cluster
                    const std::uint64_t key =
                        cluster_key(tt, counter, static_cast<std::uint16_t>(counter), counter);
                    const Score score = static_cast<Score>(counter * 37U % 2000U) - 1000;
                    const Move move = Move::make_normal(static_cast<Square>(counter % 64U),
                                                        static_cast<Square>((counter + 5U) % 64U));

                    const TtProbe miss = tt.probe(key, 3, 0);
                    ASSERT_FALSE(miss.hit);
                    miss.writer.save(key, score, 3, pv, bound, depth, move, eval);

                    const TtProbe hit = tt.probe(key, 3, 0);
                    ASSERT_TRUE(hit.hit) << "combination " << counter;
                    EXPECT_EQ(hit.move, move);
                    EXPECT_EQ(hit.score, score);
                    EXPECT_EQ(hit.eval, eval);
                    EXPECT_EQ(hit.depth, depth);
                    EXPECT_EQ(hit.bound, bound);
                    EXPECT_EQ(hit.pv, pv);
                }
            }
        }
    }
}

TEST_F(TtTest, QuiescenceDepthIsAHitWithDepthZero) {
    const std::uint64_t key = cluster_key(tt, 9, 0x00A1);
    const TtProbe miss = tt.probe(key, 0, 0);
    miss.writer.save(key, 5, 0, false, Bound::Exact, search::kDepthQs, kMove, 7);
    const TtProbe hit = tt.probe(key, 0, 0);
    ASSERT_TRUE(hit.hit);
    EXPECT_EQ(hit.depth, search::kDepthQs);
}

TEST_F(TtTest, HitWriterUpdatesTheEntryInPlace) {
    const std::uint64_t key = cluster_key(tt, 11, 0x0B0B);
    save_exact(tt, key, 10, 100, kMove, 1);
    const TtProbe first = tt.probe(key, 0, 0);
    ASSERT_TRUE(first.hit);
    first.writer.save(key, -250, 0, true, Bound::Exact, 12, Move::none(), 2);

    const TtProbe second = tt.probe(key, 0, 0);
    ASSERT_TRUE(second.hit);
    EXPECT_EQ(second.score, -250);
    EXPECT_EQ(second.eval, 2);
    EXPECT_EQ(second.depth, 12);
    EXPECT_TRUE(second.pv);
    // A save without a move keeps the move already stored for the same position.
    EXPECT_EQ(second.move, kMove);

    // A save with a move replaces it.
    const Move other = Move::make_normal(kTo, kFrom);
    second.writer.save(key, -250, 0, true, Bound::Exact, 13, other, 2);
    EXPECT_EQ(tt.probe(key, 0, 0).move, other);
}

TEST_F(TtTest, MateScoresAreAdjustedByPlyBothWays) {
    const std::uint64_t win_key = cluster_key(tt, 21, 0x0001);
    const std::uint64_t loss_key = cluster_key(tt, 22, 0x0002);
    constexpr int kSavePly = 4;
    constexpr int kProbePly = 7;
    const Score win = search::mate_in(10);
    const Score loss = search::mated_in(10);

    tt.probe(win_key, kSavePly, 0).writer.save(win_key, win, kSavePly, false, Bound::Exact, 20,
                                                kMove, 0);
    tt.probe(loss_key, kSavePly, 0).writer.save(loss_key, loss, kSavePly, false, Bound::Exact,
                                                 20, kMove, 0);

    // Same ply: the score comes back unchanged.
    EXPECT_EQ(tt.probe(win_key, kSavePly, 0).score, win);
    EXPECT_EQ(tt.probe(loss_key, kSavePly, 0).score, loss);

    // Another ply: the stored distance-to-mate from the node is re-based to the probing ply.
    EXPECT_EQ(tt.probe(win_key, kProbePly, 0).score, win + kSavePly - kProbePly);
    EXPECT_EQ(tt.probe(loss_key, kProbePly, 0).score, loss - kSavePly + kProbePly);

    // The adjusted scores are still mate scores of the right sign.
    EXPECT_TRUE(search::is_win_mate_score(tt.probe(win_key, kProbePly, 0).score));
    EXPECT_TRUE(search::is_loss_mate_score(tt.probe(loss_key, kProbePly, 0).score));

    // Non-mate scores are independent of the ply.
    const std::uint64_t cp_key = cluster_key(tt, 23, 0x0003);
    tt.probe(cp_key, kSavePly, 0).writer.save(cp_key, 321, kSavePly, false, Bound::Exact, 5,
                                               kMove, 0);
    EXPECT_EQ(tt.probe(cp_key, kProbePly, 0).score, 321);
    EXPECT_EQ(tt.probe(cp_key, 0, 0).score, 321);
}

TEST_F(TtTest, MateScoreIsDowngradedWhenFiftyMoveRuleArrivesFirst) {
    // Stored at ply 0, so the stored score is the plain mate distance: 10 plies.
    const std::uint64_t win_key = cluster_key(tt, 31, 0x0010);
    const std::uint64_t loss_key = cluster_key(tt, 32, 0x0020);
    const Score win = search::mate_in(10);
    const Score loss = search::mated_in(10);
    tt.probe(win_key, 0, 0).writer.save(win_key, win, 0, false, Bound::Exact, 20, kMove, 0);
    tt.probe(loss_key, 0, 0).writer.save(loss_key, loss, 0, false, Bound::Exact, 20, kMove, 0);

    // 10 + 89 = 99 plies: the mate still fits before the draw, so it is kept.
    EXPECT_EQ(tt.probe(win_key, 0, 89).score, win);
    EXPECT_EQ(tt.probe(loss_key, 0, 89).score, loss);

    // 10 + 90 = 100 plies: the 50-move rule draws first, so the mate becomes a non-mate score of
    // the same sign.
    const Score down_win = tt.probe(win_key, 0, 90).score;
    const Score down_loss = tt.probe(loss_key, 0, 90).score;
    EXPECT_EQ(down_win, search::kScoreMateInMaxPly - 1);
    EXPECT_EQ(down_loss, -search::kScoreMateInMaxPly + 1);
    EXPECT_FALSE(search::is_mate_score(down_win));
    EXPECT_FALSE(search::is_mate_score(down_loss));

    // A large clock downgrades as well.
    EXPECT_EQ(tt.probe(win_key, 0, 99).score, search::kScoreMateInMaxPly - 1);
}

TEST_F(TtTest, KeyDifferingOnlyInCheckBitsMisses) {
    // Flipping any single bit of the low 16 bits (the stored check value) keeps the cluster (the
    // cluster is chosen by the top bits) but must not match the stored entry.
    const std::uint64_t key = cluster_key(tt, 41, 0xA5C3, 0x1111);
    save_exact(tt, key, 15, 42);
    ASSERT_TRUE(tt.probe(key, 0, 0).hit);

    for (unsigned bit = 0; bit < 16; ++bit) {
        const std::uint64_t other = key ^ (std::uint64_t{1} << bit);
        const TtProbe probe = tt.probe(other, 0, 0);
        EXPECT_FALSE(probe.hit) << "check bit " << bit;
        EXPECT_EQ(probe.score, search::kScoreNone) << "check bit " << bit;
    }

    // Bits 16..31 are neither cluster nor check bits: the table cannot tell those keys apart.
    // (The full key is not stored; the 16-bit check is the table's only discriminator.)
    EXPECT_TRUE(tt.probe(key ^ (std::uint64_t{1} << 20U), 0, 0).hit);

    // The original entry survived all the misses.
    const TtProbe again = tt.probe(key, 0, 0);
    ASSERT_TRUE(again.hit);
    EXPECT_EQ(again.score, 42);
}

TEST_F(TtTest, MissWritersStoreIntoTheSameClusterWithoutLosingNeighbours) {
    // Six distinct check values fit in one cluster; none evicts another.
    constexpr std::size_t kCluster = 51;
    for (std::uint16_t i = 1; i <= 6; ++i) {
        save_exact(tt, cluster_key(tt, kCluster, i), 10 + i, static_cast<Score>(i));
    }
    for (std::uint16_t i = 1; i <= 6; ++i) {
        const TtProbe probe = tt.probe(cluster_key(tt, kCluster, i), 0, 0);
        ASSERT_TRUE(probe.hit) << "entry " << i;
        EXPECT_EQ(probe.score, static_cast<Score>(i));
        EXPECT_EQ(probe.depth, 10 + i);
    }
    // Re-saving an existing key many times never creates a second copy that would evict others.
    for (int round = 0; round < 20; ++round) {
        save_exact(tt, cluster_key(tt, kCluster, 3), 30 + round, 99);
    }
    for (std::uint16_t i = 1; i <= 6; ++i) {
        EXPECT_TRUE(tt.probe(cluster_key(tt, kCluster, i), 0, 0).hit) << "entry " << i;
    }
}

TEST_F(TtTest, ReplacementEvictsTheShallowestEntryOfAFullCluster) {
    constexpr std::size_t kCluster = 61;
    const std::array<int, 6> depths{10, 20, 5, 30, 40, 50};
    for (std::uint16_t i = 0; i < 6; ++i) {
        save_exact(tt, cluster_key(tt, kCluster, static_cast<std::uint16_t>(i + 1)), depths[i]);
    }
    // A seventh key (any depth) must evict the shallowest one, depth 5 (key 3).
    save_exact(tt, cluster_key(tt, kCluster, 7), 25, 77);

    for (std::uint16_t i = 1; i <= 6; ++i) {
        const bool expect_hit = (i != 3);
        EXPECT_EQ(tt.probe(cluster_key(tt, kCluster, i), 0, 0).hit, expect_hit)
            << "key " << i;
    }
    const TtProbe newcomer = tt.probe(cluster_key(tt, kCluster, 7), 0, 0);
    ASSERT_TRUE(newcomer.hit);
    EXPECT_EQ(newcomer.score, 77);
    EXPECT_EQ(newcomer.depth, 25);
}

TEST_F(TtTest, ReplacementPrefersOlderGenerationOverDepth) {
    constexpr std::size_t kCluster = 71;
    const int weight = search::params().tt_age_weight;
    const int base_depth = 10;

    // Key 1 is deeper than the others by (weight - 1) plies, so on depth alone it would be kept.
    save_exact(tt, cluster_key(tt, kCluster, 1), base_depth + weight - 1);
    for (std::uint16_t i = 2; i <= 6; ++i) save_exact(tt, cluster_key(tt, kCluster, i), base_depth);

    tt.new_search();
    // Probing refreshes the generation of every hit; key 1 is left to age.
    for (std::uint16_t i = 2; i <= 6; ++i) {
        ASSERT_TRUE(tt.probe(cluster_key(tt, kCluster, i), 0, 0).hit);
    }
    save_exact(tt, cluster_key(tt, kCluster, 7), base_depth);

    EXPECT_FALSE(tt.probe(cluster_key(tt, kCluster, 1), 0, 0).hit)
        << "the stale entry must be evicted although it is deeper";
    for (std::uint16_t i = 2; i <= 7; ++i) {
        EXPECT_TRUE(tt.probe(cluster_key(tt, kCluster, i), 0, 0).hit) << "key " << i;
    }
}

TEST_F(TtTest, ShallowSaveDoesNotOverwriteDeeperEntryOfSamePosition) {
    const int margin = search::params().tt_replace_depth_margin;
    const std::uint64_t key = cluster_key(tt, 81, 0x0777);
    constexpr int kOldDepth = 30;  // large enough that kOldDepth - margin - 2 >= 0 (margin <= 12)

    const auto fresh_entry = [&]() {
        tt.probe(key, 0, 0).writer.save(key, 500, 0, false, Bound::Exact, kOldDepth, kMove, 11);
    };
    const auto expect_old_entry = [&](const char* what) {
        const TtProbe probe = tt.probe(key, 0, 0);
        ASSERT_TRUE(probe.hit) << what;
        EXPECT_EQ(probe.score, 500) << what;
        EXPECT_EQ(probe.eval, 11) << what;
        EXPECT_EQ(probe.depth, kOldDepth) << what;
        EXPECT_EQ(probe.bound, Bound::Exact) << what;
        EXPECT_EQ(probe.move, kMove) << what;
    };
    const auto expect_new_entry = [&](const char* what, Score score, int depth) {
        const TtProbe probe = tt.probe(key, 0, 0);
        ASSERT_TRUE(probe.hit) << what;
        EXPECT_EQ(probe.score, score) << what;
        EXPECT_EQ(probe.depth, depth) << what;
    };
    const Move other = Move::make_normal(kTo, kFrom);

    // Non-PV: depth + margin must exceed the old depth to overwrite. At depth kOldDepth - margin
    // it is exactly not enough.
    fresh_entry();
    tt.probe(key, 0, 0).writer.save(key, -9, 0, false, Bound::Lower, kOldDepth - margin, other, 3);
    expect_old_entry("non-pv at the margin");

    // One ply deeper: overwritten.
    tt.probe(key, 0, 0).writer.save(key, -9, 0, false, Bound::Lower, kOldDepth - margin + 1,
                                    other, 3);
    expect_new_entry("non-pv above the margin", -9, kOldDepth - margin + 1);

    // PV nodes get two extra plies of tolerance: at kOldDepth - margin - 2 it is not enough...
    fresh_entry();
    tt.probe(key, 0, 0).writer.save(key, -8, 0, true, Bound::Upper, kOldDepth - margin - 2,
                                    other, 3);
    expect_old_entry("pv at the margin");

    // ...and one ply deeper it overwrites.
    tt.probe(key, 0, 0).writer.save(key, -8, 0, true, Bound::Upper, kOldDepth - margin - 1,
                                    other, 3);
    expect_new_entry("pv above the margin", -8, kOldDepth - margin - 1);
}

TEST_F(TtTest, ExactBoundNoLongerOverwritesDeeperEntryUnlessForced) {
    const std::uint64_t key = cluster_key(tt, 82, 0x0778);
    constexpr int kOldDepth = 30;
    const Move other = Move::make_normal(kTo, kFrom);
    tt.probe(key, 0, 0).writer.save(key, 500, 0, false, Bound::Lower, kOldDepth, kMove, 11);

    // An Exact result at depth 0 is skipped like any other shallow rewrite (the old rule let an
    // Exact bound overwrite at any depth).
    tt.probe(key, 0, 0).writer.save(key, -7, 0, false, Bound::Exact, 0, other, 3);
    TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.score, 500);
    EXPECT_EQ(probe.bound, Bound::Lower);
    EXPECT_EQ(probe.depth, kOldDepth);
    EXPECT_EQ(probe.move, kMove);

    // The force flag overwrites regardless of depth.
    tt.probe(key, 0, 0).writer.save(key, -7, 0, false, Bound::Exact, 0, other, 3, true);
    probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.score, -7);
    EXPECT_EQ(probe.bound, Bound::Exact);
    EXPECT_EQ(probe.depth, 0);
    EXPECT_EQ(probe.move, other);
}

TEST_F(TtTest, ForceOverwritesEvenInsideThePvMargin) {
    const std::uint64_t key = cluster_key(tt, 83, 0x0779);
    constexpr int kOldDepth = 30;
    tt.probe(key, 0, 0).writer.save(key, 500, 0, false, Bound::Exact, kOldDepth, kMove, 11);
    // PV node, ten plies shallower: skipped without force...
    tt.probe(key, 0, 0).writer.save(key, 1, 0, true, Bound::Exact, kOldDepth - 10, kMove, 12);
    EXPECT_EQ(tt.probe(key, 0, 0).score, 500);
    // ...and written with force (what PV nodes pass).
    tt.probe(key, 0, 0).writer.save(key, 1, 0, true, Bound::Exact, kOldDepth - 10, kMove, 12,
                                    true);
    const TtProbe probe = tt.probe(key, 0, 0);
    EXPECT_EQ(probe.score, 1);
    EXPECT_EQ(probe.depth, kOldDepth - 10);
    EXPECT_EQ(probe.eval, 12);
}

TEST_F(TtTest, SkippedWriteKeepsTheStoredMoveAndFlags) {
    const std::uint64_t key = cluster_key(tt, 84, 0x077A);
    tt.probe(key, 0, 0).writer.save(key, 40, 0, true, Bound::Lower, 25, kMove, 9);
    tt.probe(key, 0, 0).writer.save(key, -40, 0, false, Bound::Upper, 3,
                                    Move::make_normal(kTo, kFrom), 1);
    const TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.score, 40);
    EXPECT_EQ(probe.eval, 9);
    EXPECT_EQ(probe.bound, Bound::Lower);
    EXPECT_TRUE(probe.pv);
    EXPECT_EQ(probe.move, kMove);
}

TEST_F(TtTest, MoveOnSkipSwitchRefreshesOnlyTheMoveOfASkippedWrite) {
    const ParamGuard guard("o2o_tt_move_on_skip");
    const ParamGuard aging_guard("sf_tt_aging");
    const std::uint64_t key = cluster_key(tt, 91, 0x0781);
    const Move other = Move::make_normal(kTo, kFrom);
    tt.probe(key, 0, 0).writer.save(key, 40, 0, true, Bound::Lower, 25, kMove, 9);

    // Off (the default): the skipped write leaves the stored move.
    EXPECT_EQ(search::params().o2o_tt_move_on_skip, 0);
    tt.probe(key, 0, 0).writer.save(key, -40, 0, false, Bound::Upper, 3, other, 1);
    EXPECT_EQ(tt.probe(key, 0, 0).move, kMove);

    // On: the move is replaced; score, eval, bound, depth and PV flag stay, and the re-sealed
    // entry still hits.
    ParamGuard::set("o2o_tt_move_on_skip", 1);
    tt.probe(key, 0, 0).writer.save(key, -40, 0, false, Bound::Upper, 3, other, 1);
    TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.move, other);
    EXPECT_EQ(probe.score, 40);
    EXPECT_EQ(probe.eval, 9);
    EXPECT_EQ(probe.bound, Bound::Lower);
    EXPECT_EQ(probe.depth, 25);
    EXPECT_TRUE(probe.pv);

    // A skipped write that brings no move keeps the stored one.
    tt.probe(key, 0, 0).writer.save(key, -40, 0, false, Bound::Upper, 3, Move::none(), 1);
    probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.move, other);

    // Together with the secondary ageing, one skipped write lowers the depth and replaces the
    // move, and the entry still hits.
    ParamGuard::set("sf_tt_aging", 1);
    const std::uint64_t mate_key = cluster_key(tt, 92, 0x0782);
    const Score mate = search::mate_in(12);
    tt.probe(mate_key, 0, 0).writer.save(mate_key, mate, 0, false, Bound::Lower, 20, kMove, 5);
    tt.probe(mate_key, 0, 0).writer.save(mate_key, 1, 0, false, Bound::Upper, 2, other, 5);
    probe = tt.probe(mate_key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.depth, 20 - search::params().sf_tta_drop);
    EXPECT_EQ(probe.move, other);
    EXPECT_EQ(probe.score, mate);
}

TEST_F(TtTest, ReplacementMarginParameterIsRead) {
    const ParamGuard guard("tt_replace_depth_margin");
    const std::uint64_t key = cluster_key(tt, 85, 0x077B);
    constexpr int kOldDepth = 30;
    ParamGuard::set("tt_replace_depth_margin", 0);
    tt.probe(key, 0, 0).writer.save(key, 500, 0, false, Bound::Exact, kOldDepth, kMove, 11);
    // With margin 0 a rewrite at the same depth is skipped (depth + 0 <= old depth) ...
    tt.probe(key, 0, 0).writer.save(key, 1, 0, false, Bound::Exact, kOldDepth, kMove, 11);
    EXPECT_EQ(tt.probe(key, 0, 0).score, 500);
    // ... and one ply deeper overwrites.
    tt.probe(key, 0, 0).writer.save(key, 2, 0, false, Bound::Exact, kOldDepth + 1, kMove, 11);
    EXPECT_EQ(tt.probe(key, 0, 0).score, 2);
}

TEST_F(TtTest, PenalizeLowersTheStoredDepthButNeverEmptiesTheEntry) {
    const std::uint64_t key = cluster_key(tt, 86, 0x077C);
    tt.probe(key, 0, 0).writer.save(key, 77, 0, true, Bound::Lower, 20, kMove, 5);

    tt.probe(key, 0, 0).writer.penalize(0);
    EXPECT_EQ(tt.probe(key, 0, 0).depth, 20);

    tt.probe(key, 0, 0).writer.penalize(3);
    TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.depth, 17);
    // Everything else is intact and the check word was re-sealed (it still hits).
    EXPECT_EQ(probe.score, 77);
    EXPECT_EQ(probe.eval, 5);
    EXPECT_EQ(probe.move, kMove);
    EXPECT_EQ(probe.bound, Bound::Lower);
    EXPECT_TRUE(probe.pv);

    tt.probe(key, 0, 0).writer.penalize(1000);
    probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.depth, 0);
    EXPECT_EQ(probe.score, 77);
}

TEST_F(TtTest, SecondaryAgeingIsOffByDefaultAndDropsDecisiveBoundsWhenOn) {
    const ParamGuard guard("sf_tt_aging");
    const std::uint64_t key = cluster_key(tt, 87, 0x077D);
    const Score mate = search::mate_in(12);
    const Move other = Move::make_normal(kTo, kFrom);
    tt.probe(key, 0, 0).writer.save(key, mate, 0, false, Bound::Lower, 20, kMove, 5);

    // Off: a skipped shallow write leaves the depth alone.
    EXPECT_EQ(search::params().sf_tt_aging, 0);
    tt.probe(key, 0, 0).writer.save(key, 1, 0, false, Bound::Upper, 2, other, 5);
    EXPECT_EQ(tt.probe(key, 0, 0).depth, 20);

    // On: the same skipped write drops sf_tta_drop plies of a non-exact decisive entry.
    ParamGuard::set("sf_tt_aging", 1);
    const int drop = search::params().sf_tta_drop;
    tt.probe(key, 0, 0).writer.save(key, 1, 0, false, Bound::Upper, 2, other, 5);
    const TtProbe aged = tt.probe(key, 0, 0);
    ASSERT_TRUE(aged.hit);
    EXPECT_EQ(aged.depth, 20 - drop);
    EXPECT_EQ(aged.score, mate);
    EXPECT_EQ(aged.bound, Bound::Lower);

    // An Exact decisive entry and a non-decisive entry are not aged.
    const std::uint64_t exact_key = cluster_key(tt, 88, 0x077E);
    tt.probe(exact_key, 0, 0).writer.save(exact_key, mate, 0, false, Bound::Exact, 20, kMove, 5);
    tt.probe(exact_key, 0, 0).writer.save(exact_key, 1, 0, false, Bound::Upper, 2, other, 5);
    EXPECT_EQ(tt.probe(exact_key, 0, 0).depth, 20);
    const std::uint64_t cp_key = cluster_key(tt, 89, 0x077F);
    tt.probe(cp_key, 0, 0).writer.save(cp_key, 300, 0, false, Bound::Lower, 20, kMove, 5);
    tt.probe(cp_key, 0, 0).writer.save(cp_key, 1, 0, false, Bound::Upper, 2, other, 5);
    EXPECT_EQ(tt.probe(cp_key, 0, 0).depth, 20);

    // Below sf_tta_min_depth nothing is aged.
    const std::uint64_t shallow_key = cluster_key(tt, 90, 0x0780);
    const int shallow = search::params().sf_tta_min_depth - 1;
    tt.probe(shallow_key, 0, 0).writer.save(shallow_key, mate, 0, false, Bound::Lower, shallow,
                                            kMove, 5);
    tt.probe(shallow_key, 0, 0).writer.save(shallow_key, 1, 0, false, Bound::Upper, 0, other, 5);
    EXPECT_EQ(tt.probe(shallow_key, 0, 0).depth, shallow);
}

TEST_F(TtTest, GenerationAdvancesAndWrapsOnNewSearch) {
    EXPECT_EQ(generation_of(tt), 0U);
    tt.new_search();
    EXPECT_EQ(generation_of(tt), 1U);
    for (unsigned i = 1; i < search::kTtGenerationMask; ++i) tt.new_search();
    EXPECT_EQ(generation_of(tt), search::kTtGenerationMask);
    tt.new_search();
    EXPECT_EQ(generation_of(tt), 0U);
}

TEST_F(TtTest, EntriesSurviveNewSearchAndAreRefreshedByProbes) {
    const std::uint64_t key = cluster_key(tt, 0, 0x0042);
    save_exact(tt, key, 12, 64);
    tt.new_search();
    tt.new_search();
    const TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.score, 64);
    EXPECT_EQ(probe.depth, 12);
}

TEST_F(TtTest, HashfullCountsCurrentGenerationEntriesOfTheFirstThousandClusters) {
    EXPECT_EQ(tt.hashfull(), 0);

    // Three of six slots in each of the 1000 sampled clusters: 500 permille.
    for (std::size_t cluster = 0; cluster < 1000; ++cluster) {
        for (std::uint16_t i = 1; i <= 3; ++i) save_exact(tt, cluster_key(tt, cluster, i), 8);
    }
    EXPECT_EQ(tt.hashfull(), 500);

    // Entries beyond the sampled clusters do not count.
    for (std::uint16_t i = 1; i <= 6; ++i) save_exact(tt, cluster_key(tt, 5000, i), 8);
    EXPECT_EQ(tt.hashfull(), 500);

    // All six slots in every sampled cluster: the maximum, 1000.
    for (std::size_t cluster = 0; cluster < 1000; ++cluster) {
        for (std::uint16_t i = 4; i <= 6; ++i) save_exact(tt, cluster_key(tt, cluster, i), 8);
    }
    EXPECT_EQ(tt.hashfull(), 1000);

    // A new search ages every entry out of the count...
    tt.new_search();
    EXPECT_EQ(tt.hashfull(), 0);

    // ...and a probe hit brings an entry back: 6 of the 6000 sampled slots is 1 permille.
    for (std::uint16_t i = 1; i <= 6; ++i) {
        ASSERT_TRUE(tt.probe(cluster_key(tt, 0, i), 0, 0).hit);
    }
    EXPECT_EQ(tt.hashfull(), 1);
}

TEST_F(TtTest, HashfullStaysWithinRangeWhenTheWholeTableIsFilled) {
    for (std::size_t cluster = 0; cluster < tt.cluster_count(); ++cluster) {
        for (std::uint16_t i = 1; i <= 6; ++i) save_exact(tt, cluster_key(tt, cluster, i), 4);
        if (cluster % 1024 == 0) {
            const int fill = tt.hashfull();
            ASSERT_GE(fill, 0);
            ASSERT_LE(fill, 1000);
        }
    }
    EXPECT_EQ(tt.hashfull(), 1000);
}

TEST_F(TtTest, ResizeToSeveralSizesGivesAnEmptyTableOfTheRightShape) {
    for (const std::size_t megabytes : {std::size_t{1}, std::size_t{2}, std::size_t{3},
                                        std::size_t{4}, std::size_t{16}, std::size_t{1}}) {
        // Leave state behind so that a resize that does not clear would be noticed.
        tt.new_search();
        constexpr std::uint64_t key = 0x2468ACE013579F0FULL;
        save_exact(tt, key, 9);
        ASSERT_TRUE(tt.probe(key, 0, 0).hit);

        const Result<void> resized = tt.resize(megabytes, false);
        ASSERT_TRUE(resized) << resized.error();
        EXPECT_EQ(tt.size_mb(), megabytes);
        EXPECT_EQ(tt.cluster_count(), megabytes * (std::size_t{1} << 20U) / search::kTtClusterBytes);
        EXPECT_EQ(generation_of(tt), 0U);
        EXPECT_FALSE(tt.using_large_pages());
        EXPECT_EQ(tt.hashfull(), 0);

        // The old key misses, whichever cluster it maps to now.
        EXPECT_FALSE(tt.probe(key, 0, 0).hit);

        // The new table works; this key maps to the last cluster of any size.
        constexpr std::uint64_t fresh = 0xFFFFFFFFFFFF0A0AULL;
        save_exact(tt, fresh, 11, 123);
        const TtProbe probe = tt.probe(fresh, 0, 0);
        ASSERT_TRUE(probe.hit);
        EXPECT_EQ(probe.score, 123);
    }
}

TEST_F(TtTest, ResizeOutsideTheAllowedRangeFailsAndKeepsTheOldTable) {
    const std::uint64_t key = cluster_key(tt, 17, 0x0C0C);
    save_exact(tt, key, 14, 55);

    const Result<void> zero = tt.resize(0, false);
    EXPECT_FALSE(zero);
    const Result<void> too_big = tt.resize(search::kMaxHashMb + 1, false);
    EXPECT_FALSE(too_big);

    EXPECT_EQ(tt.size_mb(), std::size_t{1});
    EXPECT_EQ(tt.cluster_count(), std::size_t{16384});
    const TtProbe probe = tt.probe(key, 0, 0);
    ASSERT_TRUE(probe.hit);
    EXPECT_EQ(probe.score, 55);
}

TEST(TtStandaloneTest, UnallocatedTableIsHarmless) {
    TranspositionTable table;
    EXPECT_EQ(table.size_mb(), std::size_t{0});
    EXPECT_EQ(table.cluster_count(), std::size_t{0});
    EXPECT_EQ(table.hashfull(), 0);
    table.clear(1);  // nothing to zero; must not crash
    EXPECT_EQ(generation_of(table), 0U);
}

TEST(TtStandaloneTest, ClearZeroesEveryClusterWithAnyThreadCount) {
    TranspositionTable table;
    const Result<void> resized = table.resize(4, false);
    ASSERT_TRUE(resized) << resized.error();
    ASSERT_EQ(table.cluster_count(), std::size_t{65536});

    // Clusters on both sides of every worker boundary for 1, 2, 3 and 5 workers, plus the ends.
    const std::array<std::size_t, 12> clusters{0, 1, 13106, 13107, 21845, 21846, 32767, 32768,
                                               39321, 43690, 52428, 65535};
    for (const std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{3},
                                      std::size_t{5}}) {
        for (const std::size_t cluster : clusters) {
            for (std::uint16_t i = 1; i <= 6; ++i) {
                save_exact(table, cluster_key(table, cluster, i), 6);
            }
        }
        table.new_search();
        table.new_search();

        table.clear(threads);

        EXPECT_EQ(generation_of(table), 0U) << threads << " threads";
        EXPECT_EQ(table.hashfull(), 0) << threads << " threads";
        for (const std::size_t cluster : clusters) {
            for (std::uint16_t i = 1; i <= 6; ++i) {
                EXPECT_FALSE(table.probe(cluster_key(table, cluster, i), 0, 0).hit)
                    << threads << " threads, cluster " << cluster << ", key " << i;
            }
        }
    }
}

TEST(TtStandaloneTest, CheckFoldDetectsAnySingleWordChangeInTheCheckedBits) {
    // Building block of torn-entry detection: the check word is key16 ^ fold(move, score, eval,
    // flags). A torn read mixes words of two saves; as long as the saves differ in one word the
    // mix is a payload that matches neither stored check, which holds exactly when changing any
    // bit of any checked word changes the fold.
    const std::array<std::uint16_t, 4> base{0x1234, 0xFE21, 0x00F0, 0x0555};
    const std::uint16_t base_fold = search::detail::tt_fold(base[0], base[1], base[2], base[3]);

    for (std::size_t word = 0; word < base.size(); ++word) {
        for (unsigned bit = 0; bit < 16; ++bit) {
            std::array<std::uint16_t, 4> changed = base;
            changed[word] = static_cast<std::uint16_t>(changed[word] ^ (1U << bit));
            const std::uint16_t fold =
                search::detail::tt_fold(changed[0], changed[1], changed[2], changed[3]);
            const bool covered = word != 3 || (((1U << bit) & static_cast<unsigned>(search::kTtCheckedFlagsMask)) != 0);
            if (covered) {
                EXPECT_NE(fold, base_fold) << "word " << word << " bit " << bit;
            } else {
                // Generation bits (11..15 of the flags word) are deliberately not checked, so a
                // probe can refresh them without invalidating the entry.
                EXPECT_EQ(fold, base_fold) << "word " << word << " bit " << bit;
            }
        }
    }
}

// A torn entry (some words of one save, some of another) cannot be produced deterministically
// through the public API: TtWriter::save stores all five words in one call, and the slot pointer
// and the cluster array are private. The test below therefore provokes tearing for real. Two
// threads keep overwriting the same entry with saves that differ only in their score word while
// the main thread probes; a probe that sees words of both saves must read as a miss, so every
// hit has to carry exactly one of the two complete payloads. (With a difference in a single
// checked word the fold detects any mix with certainty, see the previous test, so this test
// cannot fail by chance.)
TEST_F(TtTest, ConcurrentOverwritesNeverYieldATornHit) {
    constexpr Score kScoreA = 111;
    constexpr Score kScoreB = -222;
    constexpr Score kEval = 55;
    constexpr int kDepth = 40;
    constexpr int kProbes = 200000;
    const std::uint64_t key = cluster_key(tt, 5, 0xBEEF, 3);

    save_exact(tt, key, kDepth, kScoreA, kMove, kEval);

    std::atomic<bool> stop{false};
    const auto writer = [&](Score score) {
        while (!stop.load(std::memory_order_relaxed)) {
            const TtProbe probe = tt.probe(key, 0, 0);
            probe.writer.save(key, score, 0, true, Bound::Exact, kDepth, kMove, kEval);
        }
    };
    std::thread writer_a(writer, kScoreA);
    std::thread writer_b(writer, kScoreB);

    std::size_t hits = 0;
    std::size_t torn = 0;
    for (int i = 0; i < kProbes; ++i) {
        const TtProbe probe = tt.probe(key, 0, 0);
        if (!probe.hit) continue;
        ++hits;
        const bool consistent = (probe.score == kScoreA || probe.score == kScoreB) &&
                                probe.eval == kEval && probe.depth == kDepth &&
                                probe.bound == Bound::Exact && probe.move == kMove;
        if (!consistent) ++torn;
    }
    stop.store(true, std::memory_order_relaxed);
    writer_a.join();
    writer_b.join();

    EXPECT_EQ(torn, 0U);
    EXPECT_GT(hits, 0U);
}

}  // namespace
}  // namespace mm::test
