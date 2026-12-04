// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Search parameter defaults and history tables: the parameter defaults of the Reckless-profile search with
// its Stockfish extras (every sf_ switch off) and the o2s_ switches (all off), the piece values,
// the null-move child evaluation helper, and the history tables of
// search/history.h (gravity limits, quiet/noisy history = factor + bucket, continuation updates,
// correction value and update, bonus formulas).
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <set>
#include <string_view>

#include "board/types.h"
#include "search/history.h"
#include "search/keys.h"
#include "search/params.h"
#include "search/search.h"
#include "search/search_helpers.h"
#include "search/types.h"

namespace mm::test {
namespace {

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

int param_value(std::string_view name) {
    const search::ParamDescriptor* descriptor = search::find_param(name);
    EXPECT_NE(descriptor, nullptr) << name;
    return descriptor != nullptr ? search::params().*(descriptor->member) : 0;
}

// ---- Parameter defaults -------------------------------------------------------------------------

// Every optional Stockfish-inspired search switch (all off by default).
constexpr std::array<std::string_view, 12> kStockfishSwitches = {
    "sf_iir",           "sf_small_probcut", "sf_tt_cutoff_verify", "sf_capture_futility",
    "sf_shuffle_guard", "sf_ttmove_history", "sf_tie_break",       "sf_alpha_raise_depth",
    "sf_pawn_history",  "sf_low_ply_history", "sf_cont_six_plies", "sf_tt_aging"};

// Parameters of the earlier search that no longer exist.
constexpr std::array<std::string_view, 20> kRemovedParams = {
    "use_cutoff_blend",     "use_nmp_threat",     "use_complexity",       "use_alpha_raise_reduction",
    "use_lmr_complexity",   "use_ttpv_low_singular", "use_qs_movecount",  "use_qs_evasion_prune",
    "use_qs_blend",         "use_qs_checks",      "use_countermove",      "use_check_bonus",
    "tm_use_complexity",    "mp_use_killer",      "ext_check",            "rfp_margin_per_depth",
    "lmr_quiet_div",        "tm_soft_min_depth",  "tm_single_reply_depth", "iir_min_depth"};

TEST(SearchDefaultsTest, EveryStockfishSwitchExistsAndIsOffByDefault) {
    for (const std::string_view name : kStockfishSwitches) {
        const search::ParamDescriptor* descriptor = search::find_param(name);
        ASSERT_NE(descriptor, nullptr) << name;
        EXPECT_EQ(descriptor->default_value, 0) << name;
        EXPECT_EQ(descriptor->min_value, 0) << name;
        EXPECT_EQ(descriptor->max_value, 1) << name;
        EXPECT_EQ(search::params().*(descriptor->member), 0) << name;
    }
}

TEST(SearchDefaultsTest, TimeProfileAndSmallNetSwitchesAreOffByDefault) {
    EXPECT_EQ(param_value("tm_profile"), 0);
    EXPECT_EQ(param_value("use_small_net"), 0);
}

TEST(SearchDefaultsTest, EvaluationAndAspirationDefaults) {
    EXPECT_EQ(param_value("eval_scale"), 973);
    EXPECT_EQ(search::params().eval_scale, 973);
    EXPECT_EQ(param_value("eval_rule50_denominator"), 200);
    EXPECT_EQ(param_value("ev_mat_base"), 21061);
    EXPECT_EQ(param_value("ev_opt_base"), 1519);
    EXPECT_EQ(param_value("ev_div"), 26556);
    EXPECT_EQ(param_value("ev_opt_mul"), 169);
    EXPECT_EQ(param_value("ev_opt_div"), 187);
    EXPECT_EQ(param_value("asp_delta_base"), 13);
    EXPECT_EQ(param_value("asp_delta_score_div"), 23660);
    EXPECT_EQ(param_value("asp_fl_beta_weight"), 3);
    EXPECT_EQ(param_value("asp_fl_widen"), 27);
    EXPECT_EQ(param_value("asp_fh_widen"), 63);
    EXPECT_EQ(param_value("asp_widen_div"), 128);
    EXPECT_EQ(param_value("corr_div"), 77);
    EXPECT_EQ(param_value("corr_bonus_min"), -4923);
    EXPECT_EQ(param_value("corr_bonus_max"), 3072);
}

TEST(SearchDefaultsTest, SearchConstantDefaults) {
    EXPECT_EQ(param_value("ttcut_depth_gate"), 5);
    EXPECT_EQ(param_value("ttcut_rule50_max"), 90);
    EXPECT_EQ(param_value("razor_base"), 299);
    EXPECT_EQ(param_value("razor_mul"), 252);
    EXPECT_EQ(param_value("rfp_dsq_mul"), 1125);
    EXPECT_EQ(param_value("rfp_dsq_div"), 128);
    EXPECT_EQ(param_value("nmp_r_base"), 5154);
    EXPECT_EQ(param_value("nmp_verify_depth"), 16);
    EXPECT_EQ(param_value("pc_margin"), 269);
    EXPECT_EQ(param_value("pc_div"), 295);
    EXPECT_EQ(param_value("se_min_depth"), 5);
    EXPECT_EQ(param_value("se_double_pv"), 200);
    EXPECT_EQ(param_value("se_triple_base"), 32);
    EXPECT_EQ(param_value("lmp_base"), 2515);
    EXPECT_EQ(param_value("lmp_adj_min"), -100);
    EXPECT_EQ(param_value("fp_depth_mul"), 88);
    EXPECT_EQ(param_value("fp_base"), -114);
    EXPECT_EQ(param_value("bnfp_max_depth"), 12);
    EXPECT_EQ(param_value("see_q_dsq"), -16);
    EXPECT_EQ(param_value("see_n_d"), -36);
    EXPECT_EQ(param_value("lmr_log_mul"), 250);
    EXPECT_EQ(param_value("lmr_extra_r"), -3072);
    EXPECT_EQ(param_value("fds_log_mul"), 238);
    EXPECT_EQ(param_value("fds_thresh2"), 5687);
    EXPECT_EQ(param_value("qs_standpat_div"), 3);
    EXPECT_EQ(param_value("qs_final_div"), 2);
    EXPECT_EQ(param_value("qs_mc_limit"), 3);
    EXPECT_EQ(param_value("mp_victim_mul"), 16);
    EXPECT_EQ(param_value("mp_noisy_see_div"), 46);
    EXPECT_EQ(param_value("mp_noisy_see_add"), 109);
}

TEST(SearchDefaultsTest, HistoryBonusDefaults) {
    EXPECT_EQ(param_value("hist_nb_mul"), 106);
    EXPECT_EQ(param_value("hist_nb_max"), 808);
    EXPECT_EQ(param_value("hist_qb_mul"), 172);
    EXPECT_EQ(param_value("hist_qm_tried"), 39);
    EXPECT_EQ(param_value("hist_cb_cut"), 52);
    EXPECT_EQ(param_value("hist_cm_mul"), 352);
    EXPECT_EQ(param_value("pcm_base"), 95);
    EXPECT_EQ(param_value("pcm_bonus_div"), 128);
    EXPECT_EQ(param_value("edh_min"), -124);
    EXPECT_EQ(param_value("edh_max"), 312);
}

TEST(SearchDefaultsTest, TimeAndTranspositionTableDefaults) {
    EXPECT_EQ(param_value("tt_age_weight"), 4);
    EXPECT_EQ(param_value("tt_replace_depth_margin"), 4);
    EXPECT_EQ(param_value("tm_soft_base"), 24);
    EXPECT_EQ(param_value("tm_soft_slope"), 42);
    EXPECT_EQ(param_value("tm_soft_decay"), 45);
    EXPECT_EQ(param_value("tm_inc_pct"), 75);
    EXPECT_EQ(param_value("tm_hard_pct"), 742);
    EXPECT_EQ(param_value("tm_reserve_ms"), 15);
    EXPECT_EQ(param_value("tm_mtg_hard_mult"), 5);
    EXPECT_EQ(param_value("tm_nodes_base"), 27168);
    EXPECT_EQ(param_value("tm_nodes_mul"), 22669);
    EXPECT_EQ(param_value("tm_nodes_min"), 5630);
    EXPECT_EQ(param_value("tm_pvstab_min"), 850);
    EXPECT_EQ(param_value("tm_evalstab_min"), 880);
    EXPECT_EQ(param_value("tm_trend_min"), 800);
    EXPECT_EQ(param_value("tm_trend_max"), 1450);
    EXPECT_EQ(param_value("tm_bmchange_div"), 4);
}

TEST(SearchDefaultsTest, KeptParametersKeepTheirDefaults) {
    EXPECT_EQ(param_value("draw_jitter"), 1);
    EXPECT_EQ(param_value("smp_vote_offset"), 14);
    EXPECT_EQ(param_value("small_net_threshold"), 7);
}

TEST(SearchDefaultsTest, RemovedParametersAreGone) {
    for (const std::string_view name : kRemovedParams) {
        EXPECT_EQ(search::find_param(name), nullptr) << name << " must no longer exist";
    }
}

TEST(SearchDefaultsTest, DescriptorsAreConsistentAndNamesAreUnique) {
    std::set<std::string_view> names;
    for (const search::ParamDescriptor& d : search::kParamDescriptors) {
        EXPECT_LE(d.min_value, d.default_value) << d.name;
        EXPECT_LE(d.default_value, d.max_value) << d.name;
        EXPECT_EQ(search::params().*(d.member), d.default_value) << d.name;
        EXPECT_TRUE(names.insert(d.name).second) << "duplicate parameter " << d.name;
    }
    EXPECT_EQ(names.size(), search::kParamCount);
    EXPECT_GT(search::kParamCount, std::size_t{250});
}

TEST(SearchDefaultsTest, SetParamRejectsOutOfRangeAndUnknownNames) {
    const ParamGuard guard("tt_age_weight");
    EXPECT_FALSE(search::set_param("tt_age_weight", 0));
    EXPECT_FALSE(search::set_param("tt_age_weight", 33));
    EXPECT_FALSE(search::set_param("no_such_parameter", 1));
    EXPECT_EQ(search::params().tt_age_weight, 4);
    ParamGuard::set("TT_AGE_WEIGHT", 8);  // names are case-insensitive
    EXPECT_EQ(search::params().tt_age_weight, 8);
}

// ---- Optimisation pass 2 (o2s_) parameters ------------------------------------------------------

// Every o2s_ switch: a fix or a candidate improvement, each off by default.
constexpr std::array<std::string_view, 11> kOptimisationPass2Switches = {
    "o2s_fix_razor_singular", "o2s_fix_nmp_verify",     "o2s_fix_rfp_in_check",
    "o2s_fix_check_stack_eval", "o2s_fix_singular_pcm", "o2s_fix_singular_stats",
    "o2s_fix_singular_corr",  "o2s_hist_prune",         "o2s_null_eval",
    "o2s_lmr_tt_capture",     "o2s_nmp_all_nodes"};

TEST(SearchOptimisationPass2Test, EverySwitchExistsAndIsOffByDefault) {
    for (const std::string_view name : kOptimisationPass2Switches) {
        const search::ParamDescriptor* descriptor = search::find_param(name);
        ASSERT_NE(descriptor, nullptr) << name;
        EXPECT_EQ(descriptor->default_value, 0) << name;
        EXPECT_EQ(descriptor->min_value, 0) << name;
        EXPECT_EQ(descriptor->max_value, 1) << name;
        EXPECT_EQ(search::params().*(descriptor->member), 0) << name;
    }
}

TEST(SearchOptimisationPass2Test, ConstantsHaveTheirDocumentedDefaults) {
    EXPECT_EQ(param_value("o2s_hp_max_depth"), 4);
    EXPECT_EQ(param_value("o2s_hp_mul"), 3000);
    EXPECT_EQ(param_value("o2s_null_eval_tempo"), 20);
    EXPECT_EQ(param_value("o2s_lmr_ttcap"), 1024);
}

TEST(SearchOptimisationPass2Test, EveryO2sParameterIsCovered) {
    // A new o2s_ parameter must be added to one of the two tests above.
    std::size_t count = 0;
    for (const search::ParamDescriptor& d : search::kParamDescriptors) {
        if (d.name.substr(0, 4) == "o2s_") ++count;
    }
    EXPECT_EQ(count, kOptimisationPass2Switches.size() + 4);
}

TEST(SearchDefaultsTest, NullMoveChildEvalIsTheNegatedParentEvalPlusTempo) {
    std::array<search::Stack, 2> stack{};
    stack[0].raw_eval = 100;
    EXPECT_EQ(search::null_move_child_raw_eval(&stack[1], 20), -80);
    stack[0].raw_eval = -250;
    EXPECT_EQ(search::null_move_child_raw_eval(&stack[1], 20), 270);
    EXPECT_EQ(search::null_move_child_raw_eval(&stack[1], -30), 220);
    // Never reaches the mate-score range.
    const search::Score limit = search::kScoreMateInMaxPly - 1;
    stack[0].raw_eval = -limit;
    EXPECT_EQ(search::null_move_child_raw_eval(&stack[1], 20), limit);
    stack[0].raw_eval = limit;
    EXPECT_EQ(search::null_move_child_raw_eval(&stack[1], -20), -limit);
}

TEST(SearchDefaultsTest, PieceValuesAreTheNewScale) {
    constexpr std::array<int, 7> expected = {109, 403, 435, 679, 1242, 0, 0};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(search::kPieceValue[i], expected[i]) << i;
    }
    EXPECT_EQ(search::piece_value(PieceType::Pawn), 109);
    EXPECT_EQ(search::piece_value(PieceType::Knight), 403);
    EXPECT_EQ(search::piece_value(PieceType::Bishop), 435);
    EXPECT_EQ(search::piece_value(PieceType::Rook), 679);
    EXPECT_EQ(search::piece_value(PieceType::Queen), 1242);
    EXPECT_EQ(search::piece_value(PieceType::King), 0);
    EXPECT_EQ(search::piece_value(PieceType::None), 0);
}

// ---- History: gravity ---------------------------------------------------------------------------

TEST(SearchHistoryTest, LimitsAreTheDocumentedConstants) {
    EXPECT_EQ(search::kQuietFactorLimit, 1852);
    EXPECT_EQ(search::kQuietBucketLimit, 6324);
    EXPECT_EQ(search::kNoisyFactorLimit, 4524);
    EXPECT_EQ(search::kNoisyBucketLimit, 7826);
    EXPECT_EQ(search::kContHistLimit, 15168);
    EXPECT_EQ(search::kCorrectionLimit, 14605);
    EXPECT_EQ(search::kContCorrectionLimit, 16282);
    EXPECT_EQ(search::kPawnHistoryLimit, 8192);
    EXPECT_EQ(search::kLowPlyLimit, 7183);
    EXPECT_EQ(search::kTtMoveHistoryLimit, 8192);
}

TEST(SearchHistoryTest, GravityUpdateFollowsTheFormulaExactly) {
    // e += clamp(b, -L, L) - |clamp(b, -L, L)| * e / L, truncating toward zero.
    const auto updated = [](int entry, int bonus, int limit) {
        std::int16_t e = static_cast<std::int16_t>(entry);
        search::history_update(e, bonus, limit);
        return static_cast<int>(e);
    };
    EXPECT_EQ(updated(0, 100, 1000), 100);
    EXPECT_EQ(updated(0, -100, 1000), -100);
    EXPECT_EQ(updated(500, 300, 1000), 650);     // 500 + 300 - 300 * 500 / 1000
    EXPECT_EQ(updated(-500, -300, 1000), -650);  // -500 - 300 + 300 * 500 / 1000
}

TEST(SearchHistoryTest, GravityUpdateOfOppositeSignMovesTowardZeroThenPast) {
    const auto updated = [](int entry, int bonus, int limit) {
        std::int16_t e = static_cast<std::int16_t>(entry);
        search::history_update(e, bonus, limit);
        return static_cast<int>(e);
    };
    // 500 + (-300) - 300 * 500 / 1000 = 500 - 300 - 150 = 50.
    EXPECT_EQ(updated(500, -300, 1000), 50);
    // -500 + 300 - 300 * (-500) / 1000 = -500 + 300 + 150 = -50.
    EXPECT_EQ(updated(-500, 300, 1000), -50);
    // Truncation toward zero: 3 + 1 - 1 * 3 / 10 = 4 ; -3 + 1 - 1 * (-3) / 10 = -2 ; 7 - 1 - 7 / 10 = 6.
    EXPECT_EQ(updated(3, 1, 10), 4);
    EXPECT_EQ(updated(-3, 1, 10), -2);
    EXPECT_EQ(updated(7, -1, 10), 6);
}

TEST(SearchHistoryTest, GravityUpdateClampsTheBonusAndNeverLeavesTheLimit) {
    const auto updated = [](int entry, int bonus, int limit) {
        std::int16_t e = static_cast<std::int16_t>(entry);
        search::history_update(e, bonus, limit);
        return static_cast<int>(e);
    };
    // The bonus is clamped to the limit first.
    EXPECT_EQ(updated(0, 5000, 1000), 1000);
    EXPECT_EQ(updated(0, -5000, 1000), -1000);
    // At the limit a further bonus keeps the entry there.
    EXPECT_EQ(updated(1000, 5000, 1000), 1000);
    EXPECT_EQ(updated(-1000, -5000, 1000), -1000);
    EXPECT_EQ(updated(1000, 1000, 1000), 1000);

    // Stress: a long random sequence of bonuses and maluses of every size stays within the limit.
    std::mt19937_64 rng(0x6772617669747921ULL);
    for (const int limit : {search::kQuietFactorLimit, search::kQuietBucketLimit,
                            search::kNoisyBucketLimit, search::kContHistLimit,
                            search::kContCorrectionLimit}) {
        std::int16_t entry = 0;
        for (int i = 0; i < 200000; ++i) {
            const int bonus = static_cast<int>(rng() % static_cast<std::uint64_t>(6 * limit + 1)) -
                              3 * limit;
            search::history_update(entry, bonus, limit);
            ASSERT_LE(std::abs(static_cast<int>(entry)), limit) << "limit " << limit;
        }
    }
}

// ---- History: quiet and noisy factor + bucket ------------------------------------------------

TEST(SearchHistoryTest, QuietHistoryValueIsFactorPlusTheThreatBucket) {
    auto tables = std::make_unique<search::HistoryTables>();
    const Square from = 12;
    const Square to = 28;
    const Move move = Move::make_normal(from, to);
    search::QuietHistoryEntry& entry = tables->quiet[index(Color::White)][from][to];
    entry.factor = 100;
    entry.bucket[0][0] = 1;
    entry.bucket[0][1] = 20;
    entry.bucket[1][0] = 300;
    entry.bucket[1][1] = 4000;

    const Bitboard none = 0;
    const Bitboard from_only = Bitboard{1} << from;
    const Bitboard to_only = Bitboard{1} << to;
    const Bitboard both = from_only | to_only;
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, none), 101);
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, to_only), 120);
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, from_only), 400);
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, both), 4100);
    // A threat on an unrelated square does not matter; the other colour has its own table.
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, Bitboard{1} << 40U), 101);
    EXPECT_EQ(search::quiet_history_get(*tables, Color::Black, move, both), 0);
}

TEST(SearchHistoryTest, QuietHistoryUpdateMovesTheFactorAndOnlyTheMatchingBucket) {
    auto tables = std::make_unique<search::HistoryTables>();
    const Square from = 12;
    const Square to = 28;
    const Move move = Move::make_normal(from, to);
    const Bitboard threats = Bitboard{1} << to;  // to attacked, from not: bucket [0][1]

    search::quiet_history_update(*tables, Color::White, move, threats, 1000);
    const search::QuietHistoryEntry& entry = tables->quiet[index(Color::White)][from][to];
    EXPECT_EQ(entry.factor, 1000);  // limit 1852, not reached
    EXPECT_EQ(entry.bucket[0][1], 1000);
    EXPECT_EQ(entry.bucket[0][0], 0);
    EXPECT_EQ(entry.bucket[1][0], 0);
    EXPECT_EQ(entry.bucket[1][1], 0);
    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, threats), 2000);

    // A second, larger bonus: the factor saturates at its own limit, the bucket at its larger one.
    search::quiet_history_update(*tables, Color::White, move, threats, 5000);
    EXPECT_EQ(entry.factor, search::kQuietFactorLimit);   // 1000 + 1852 - 1852 * 1000 / 1852
    EXPECT_EQ(entry.bucket[0][1], 5210);                  // 1000 + 5000 - 5000 * 1000 / 6324
    EXPECT_LE(entry.bucket[0][1], search::kQuietBucketLimit);

    // A malus on the same move from another threat state moves another bucket and the factor.
    search::quiet_history_update(*tables, Color::White, move, Bitboard{0}, -500);
    EXPECT_LT(entry.factor, search::kQuietFactorLimit);
    EXPECT_EQ(entry.bucket[0][0], -500);
    EXPECT_EQ(entry.bucket[0][1], 5210);
}

TEST(SearchHistoryTest, NoisyHistoryValueIsFactorPlusTheVictimAndThreatBucket) {
    auto tables = std::make_unique<search::HistoryTables>();
    const Piece knight{PieceType::Knight, Color::White};
    const Square from = 18;
    const Square to = 35;
    const Move move = Move::make_normal(from, to);
    search::NoisyHistoryEntry& entry =
        tables->noisy[static_cast<std::size_t>(search::piece_index(knight))][to];
    entry.factor = 50;
    entry.bucket[index(PieceType::Pawn)][0] = 7;
    entry.bucket[index(PieceType::Queen)][1] = 900;
    entry.bucket[index(PieceType::None)][0] = -30;

    const Bitboard attacked = Bitboard{1} << to;
    EXPECT_EQ(search::noisy_history_get(*tables, knight, move, PieceType::Pawn, 0), 57);
    EXPECT_EQ(search::noisy_history_get(*tables, knight, move, PieceType::Queen, attacked), 950);
    EXPECT_EQ(search::noisy_history_get(*tables, knight, move, PieceType::Queen, 0), 50);
    // A promotion push has victim None, bucket index 6.
    EXPECT_EQ(search::noisy_history_get(*tables, knight, move, PieceType::None, 0), 20);

    search::noisy_history_update(*tables, knight, move, PieceType::Queen, attacked, 8000);
    EXPECT_EQ(entry.factor, search::kNoisyFactorLimit);  // 50 + 4524 - 4524 * 50 / 4524

    EXPECT_EQ(entry.bucket[index(PieceType::Queen)][1], search::kNoisyBucketLimit);
    EXPECT_EQ(entry.bucket[index(PieceType::Pawn)][0], 7);  // other victims untouched
}

// ---- History: continuation tables ----------------------------------------------------------------

struct ContFixture {
    std::unique_ptr<search::HistoryTables> tables = std::make_unique<search::HistoryTables>();
    search::ContHistRefs refs{};
    ContFixture() {
        for (std::size_t i = 0; i < refs.size(); ++i) {
            refs[i] = tables->cont_hist_for(false, false, static_cast<int>(i));
        }
    }
};

TEST(SearchHistoryTest, RecklessContinuationUpdateTouchesPlies1_2_4_6Only) {
    ContFixture fixture;
    const int piece_to = 77;
    search::update_continuation_histories(fixture.refs, &fixture.tables->sentinel_hist, piece_to,
                                          500);
    for (int plies_back = 1; plies_back <= search::kContPlies; ++plies_back) {
        const bool updated = plies_back == 1 || plies_back == 2 || plies_back == 4 || plies_back == 6;
        EXPECT_EQ(search::cont_history_get(fixture.refs, plies_back, piece_to), updated ? 500 : 0)
            << "ply " << plies_back;
        EXPECT_EQ(search::cont_history_get(fixture.refs, plies_back, piece_to + 1), 0);
    }
}

TEST(SearchHistoryTest, ContinuationUpdateSkipsTheSentinelTable) {
    ContFixture fixture;
    for (auto& ref : fixture.refs) ref = &fixture.tables->sentinel_hist;
    fixture.refs[0] = fixture.tables->cont_hist_for(false, false, 0);
    search::update_continuation_histories(fixture.refs, &fixture.tables->sentinel_hist, 5, 700);
    EXPECT_EQ((*fixture.refs[0])[5], 700);
    for (const std::int16_t value : fixture.tables->sentinel_hist) EXPECT_EQ(value, 0);
}

TEST(SearchHistoryTest, ContinuationUpdateClampsAtTheContinuationLimit) {
    ContFixture fixture;
    for (int i = 0; i < 50; ++i) {
        search::update_continuation_histories(fixture.refs, &fixture.tables->sentinel_hist, 3,
                                              100000);
    }
    EXPECT_EQ(search::cont_history_get(fixture.refs, 1, 3), search::kContHistLimit);
}

TEST(SearchHistoryTest, DispatcherUsesTheRecklessUpdateWhileTheSwitchIsOff) {
    ContFixture fixture;
    EXPECT_EQ(search::params().sf_cont_six_plies, 0);
    search::update_continuation_histories_for_move(fixture.refs, &fixture.tables->sentinel_hist,
                                                   9, 400, false);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 1, 9), 400);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 3, 9), 0);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 5, 9), 0);
}

TEST(SearchHistoryTest, SixPlyUpdateUsesTheStockfishWeights) {
    const ParamGuard guard("sf_cont_six_plies");
    ParamGuard::set("sf_cont_six_plies", 1);
    ContFixture fixture;
    // bonus 1024: scaled = 1024 * 750 / 1024 = 750; step(k) = 750 * w_k * 94 / 65536 (+ 73 for the
    // first two plies); all entries start at 0 so no entry counts as positive before its update.
    search::update_continuation_histories_for_move(fixture.refs, &fixture.tables->sentinel_hist,
                                                   11, 1024, false);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 1, 11), 632);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 2, 11), 492);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 3, 11), 155);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 4, 11), 270);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 5, 11), 70);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 6, 11), 224);
}

TEST(SearchHistoryTest, SixPlyUpdateInCheckTouchesOnlyTheFirstTwoPlies) {
    const ParamGuard guard("sf_cont_six_plies");
    ParamGuard::set("sf_cont_six_plies", 1);
    ContFixture fixture;
    search::update_continuation_histories_for_move(fixture.refs, &fixture.tables->sentinel_hist,
                                                   11, 1024, true);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 1, 11), 632);
    EXPECT_EQ(search::cont_history_get(fixture.refs, 2, 11), 492);
    for (int plies_back = 3; plies_back <= search::kContPlies; ++plies_back) {
        EXPECT_EQ(search::cont_history_get(fixture.refs, plies_back, 11), 0) << plies_back;
    }
}

TEST(SearchHistoryTest, SixPlyUpdateCountsEarlierPositiveEntriesForTheMultiplier) {
    const ParamGuard guard("sf_cont_six_plies");
    ParamGuard::set("sf_cont_six_plies", 1);
    ContFixture fixture;
    // Make the ply-1 entry positive beforehand: the ply-2 step then uses the multiplier m1.
    (*fixture.refs[0])[11] = 100;
    search::update_continuation_histories_for_move(fixture.refs, &fixture.tables->sentinel_hist,
                                                   11, 1024, false);
    // ply 2: 750 * 390 * 103 / 65536 + 73 = 459 + 73 = 532 (m1 = sf_cont_m1 = 103).
    EXPECT_EQ(search::cont_history_get(fixture.refs, 2, 11), 532);
}

// ---- History: pawn, low-ply, TT-move history (Stockfish extras) ---------------------------------

TEST(SearchHistoryTest, StockfishQuietExtrasAreInertWhileTheirSwitchesAreOff) {
    auto tables = std::make_unique<search::HistoryTables>();
    const Piece knight{PieceType::Knight, Color::White};
    const Move move = Move::make_normal(6, 21);
    const std::uint64_t pawn_key = 12345;
    const int piece_to = search::piece_to_index(knight, move.to());
    search::update_quiet_move_histories(*tables, Color::White, move, knight, 0, pawn_key, 2, 1000);
    EXPECT_EQ(search::pawn_history_get(*tables, pawn_key, piece_to), 0);
    EXPECT_EQ(search::quiet_extra_ordering_score(*tables, move, knight, pawn_key, 2), 0);
    EXPECT_GT(search::quiet_history_get(*tables, Color::White, move, 0), 0);
}

TEST(SearchHistoryTest, PawnAndLowPlyHistoriesUpdateAndScoreWhenSwitchedOn) {
    const ParamGuard pawn_guard("sf_pawn_history");
    const ParamGuard low_guard("sf_low_ply_history");
    ParamGuard::set("sf_pawn_history", 1);
    ParamGuard::set("sf_low_ply_history", 1);
    auto tables = std::make_unique<search::HistoryTables>();
    const Piece knight{PieceType::Knight, Color::White};
    const Move move = Move::make_normal(6, 21);
    const std::uint64_t pawn_key = 12345;
    const int piece_to = search::piece_to_index(knight, move.to());
    // Start the low-ply entry at zero so the expected values are plain products.
    tables->low_ply[2][static_cast<std::size_t>(search::from_to_index(move))] = 0;

    // Bonus 1000 (> sf_ph_thresh): pawn history += 1000 * 1104 / 1024; low-ply += 1000 * 712 / 1024.
    search::update_quiet_move_histories(*tables, Color::White, move, knight, 0, pawn_key, 2, 1000);
    EXPECT_EQ(search::pawn_history_get(*tables, pawn_key, piece_to), 1078);
    EXPECT_EQ(search::low_ply_history_get(*tables, 2, move), 695);
    // quiet ordering extra = sf_ph_mul * pawn + sf_lp_mul * low_ply / (1 + ply) = 2 * 1078 + 8 * 695 / 3.
    EXPECT_EQ(search::quiet_extra_ordering_score(*tables, move, knight, pawn_key, 2),
              2 * 1078 + 8 * 695 / 3);

    // A malus uses the negative-side weight: -1000 * 459 / 1024 = -448 added with gravity.
    const Move other = Move::make_normal(1, 18);
    const int other_piece_to = search::piece_to_index(knight, other.to());
    search::update_quiet_move_histories(*tables, Color::White, other, knight, 0, pawn_key, 7,
                                        -1000);
    EXPECT_EQ(search::pawn_history_get(*tables, pawn_key, other_piece_to), -448);
    // Ply 7 is outside the low-ply table: no update, no score.
    EXPECT_EQ(search::low_ply_history_get(*tables, 7, other), 0);
    EXPECT_EQ(search::quiet_extra_ordering_score(*tables, other, knight, pawn_key, 7), 2 * -448);
}

TEST(SearchHistoryTest, TtMoveHistoryIsAGravityEntryWithItsOwnLimit) {
    auto tables = std::make_unique<search::HistoryTables>();
    EXPECT_EQ(search::tt_move_history_get(*tables), 0);
    search::tt_move_history_update(*tables, 500);
    EXPECT_EQ(search::tt_move_history_get(*tables), 500);
    for (int i = 0; i < 100; ++i) search::tt_move_history_update(*tables, 100000);
    EXPECT_EQ(search::tt_move_history_get(*tables), search::kTtMoveHistoryLimit);
    for (int i = 0; i < 100; ++i) search::tt_move_history_update(*tables, -100000);
    EXPECT_EQ(search::tt_move_history_get(*tables), -search::kTtMoveHistoryLimit);
}

TEST(SearchHistoryTest, ClearZeroesEveryTableAndFillsTheLowPlyHistory) {
    auto tables = std::make_unique<search::HistoryTables>();
    const Move move = Move::make_normal(12, 28);
    const Piece pawn{PieceType::Pawn, Color::White};
    search::quiet_history_update(*tables, Color::White, move, 0, 900);
    search::noisy_history_update(*tables, pawn, move, PieceType::Knight, 0, 900);
    (*tables->cont_hist_for(true, true, 4))[5] = 321;
    tables->pawn_correction[0][17] = 99;
    tables->minor_correction[1][18] = 98;
    tables->non_pawn_correction[1][0][19] = 97;
    (*tables->cont_corr_for(false, true, 6))[7] = 96;
    tables->pawn_history[3][4] = 95;
    tables->low_ply[1][2] = 94;
    search::tt_move_history_update(*tables, 800);

    tables->clear();

    EXPECT_EQ(search::quiet_history_get(*tables, Color::White, move, 0), 0);
    EXPECT_EQ(search::noisy_history_get(*tables, pawn, move, PieceType::Knight, 0), 0);
    EXPECT_EQ((*tables->cont_hist_for(true, true, 4))[5], 0);
    EXPECT_EQ(tables->pawn_correction[0][17], 0);
    EXPECT_EQ(tables->minor_correction[1][18], 0);
    EXPECT_EQ(tables->non_pawn_correction[1][0][19], 0);
    EXPECT_EQ((*tables->cont_corr_for(false, true, 6))[7], 0);
    EXPECT_EQ(tables->pawn_history[3][4], 0);
    EXPECT_EQ(tables->tt_move_history, 0);
    for (const auto& row : tables->low_ply) {
        for (const std::int16_t value : row) EXPECT_EQ(value, search::params().sf_lp_fill);
    }
    for (const std::int16_t value : tables->sentinel_hist) EXPECT_EQ(value, 0);
    for (const std::int16_t value : tables->sentinel_corr) EXPECT_EQ(value, 0);
}

// ---- Bonus and malus formulas ---------------------------------------------------------------------

TEST(SearchHistoryTest, NoisyAndQuietBonusFormulas) {
    // min(mul * depth, max) - sub - cut * cut_node.
    EXPECT_EQ(search::noisy_bonus(5, false), 106 * 5 - 54);
    EXPECT_EQ(search::noisy_bonus(5, true), 106 * 5 - 54 - 80);
    EXPECT_EQ(search::noisy_bonus(20, false), 808 - 54);
    EXPECT_EQ(search::quiet_bonus(3, false), 172 * 3 - 78);
    EXPECT_EQ(search::quiet_bonus(10, true), 1459 - 78 - 54);
    EXPECT_EQ(search::cont_bonus(3, true), 108 * 3 - 67 - 52);
    EXPECT_EQ(search::cont_bonus(30, false), 977 - 67);
}

TEST(SearchHistoryTest, MalusFormulasSubtractTheTriedMoves) {
    // min(mul * depth, max) - sub - tried * count; the magnitude may go negative (callers negate it).
    EXPECT_EQ(search::noisy_malus(3, 2), 164 * 3 - 52 - 23 * 2);
    EXPECT_EQ(search::quiet_malus(4, 3), 144 * 4 - 45 - 39 * 3);
    EXPECT_EQ(search::cont_malus(2, 5), 352 * 2 - 47 - 19 * 5);
    EXPECT_EQ(search::quiet_malus(1, 20), 144 - 45 - 39 * 20);
    EXPECT_LT(search::quiet_malus(1, 20), 0);
    EXPECT_EQ(search::quiet_malus(50, 0), 1064 - 45);
}

TEST(SearchHistoryTest, FlooredBonusFormulas) {
    // min(mul * depth - sub, max), floored at 0.
    EXPECT_EQ(search::ttcut_quiet_bonus(0), 0);
    EXPECT_EQ(search::ttcut_quiet_bonus(1), 185 - 81);
    EXPECT_EQ(search::ttcut_quiet_bonus(100), 1806);
    EXPECT_EQ(search::ttcut_cont_bonus(1), 108 - 56);
    EXPECT_EQ(search::ttcut_cont_bonus(100), 1365);
    EXPECT_EQ(search::parent_first_move_malus(1), 86 - 60);
    EXPECT_EQ(search::parent_first_move_malus(0), 0);
    EXPECT_EQ(search::research_cont_bonus(2), 201 * 2 - 86);
    EXPECT_EQ(search::research_cont_bonus(100), 1634);
}

TEST(SearchHistoryTest, PriorCountermoveBonusFormulas) {
    // factor * min(153 * depth - 34, 2474) / 128, truncating.
    EXPECT_EQ(search::prior_countermove_quiet_bonus(500, 4), 2257);
    EXPECT_EQ(search::prior_countermove_quiet_bonus(500, 100), 500 * 2474 / 128);
    // min(156 * depth - 38, 1169).
    EXPECT_EQ(search::prior_countermove_cont_bonus(4), 156 * 4 - 38);
    EXPECT_EQ(search::prior_countermove_cont_bonus(100), 1169);
}

TEST(SearchHistoryTest, EvalDifferenceBonusIsClampedAndTruncatesTowardZero) {
    // clamp(819 * -(eval + parent_eval) / 128, -124, 312).
    EXPECT_EQ(search::eval_difference_bonus(-5, -5), 63);          // 819 * 10 / 128 = 63.98
    EXPECT_EQ(search::eval_difference_bonus(100, 50), -124);       // clamped at edh_min
    EXPECT_EQ(search::eval_difference_bonus(-300, -100), 312);     // clamped at edh_max
    EXPECT_EQ(search::eval_difference_bonus(10, -10), 0);
    EXPECT_EQ(search::eval_difference_bonus(1, 0), -6);            // -819 / 128 = -6.4, truncated toward zero
}

// ---- Correction history -------------------------------------------------------------------------

search::PositionKeys make_keys(Color stm) {
    search::PositionKeys keys;
    keys.pawn = 0x1111'0000'0000'0005ULL;
    keys.minor = 0x2222'0000'0000'0006ULL;
    keys.non_pawn = {0x3333'0000'0000'0007ULL, 0x4444'0000'0000'0008ULL};
    keys.stm = stm;
    return keys;
}

TEST(SearchHistoryTest, CorrectionValueSumsTheSixTablesAndDividesByCorrDiv) {
    auto tables = std::make_unique<search::HistoryTables>();
    const search::PositionKeys keys = make_keys(Color::White);
    const std::size_t stm = index(Color::White);
    tables->pawn_correction[stm][5] = 770;
    tables->minor_correction[stm][6] = 770;
    tables->non_pawn_correction[0][stm][7] = 770;
    tables->non_pawn_correction[1][stm][8] = 770;
    const int prev_piece_to = 40;
    search::PieceToCorrection cont2{};
    search::PieceToCorrection cont4{};
    cont2[static_cast<std::size_t>(prev_piece_to)] = 770;
    cont4[static_cast<std::size_t>(prev_piece_to)] = 770;

    // (4 * 770) / 77 = 40 without the continuation terms.
    EXPECT_EQ(search::correction_value(*tables, keys, cont2, cont4, search::kNoPieceTo), 40);
    // (6 * 770) / 77 = 60 with both continuation entries.
    EXPECT_EQ(search::correction_value(*tables, keys, cont2, cont4, prev_piece_to), 60);
    // The other side to move reads the other rows of the key tables: nothing there.
    EXPECT_EQ(search::correction_value(*tables, make_keys(Color::Black), cont2, cont4,
                                       search::kNoPieceTo),
              0);
}

TEST(SearchHistoryTest, CorrectionValueTruncatesTowardZero) {
    auto tables = std::make_unique<search::HistoryTables>();
    const search::PositionKeys keys = make_keys(Color::White);
    const std::size_t stm = index(Color::White);
    const search::PieceToCorrection zero{};
    tables->pawn_correction[stm][5] = -100;
    EXPECT_EQ(search::correction_value(*tables, keys, zero, zero, search::kNoPieceTo), -1);
    tables->pawn_correction[stm][5] = 76;
    EXPECT_EQ(search::correction_value(*tables, keys, zero, zero, search::kNoPieceTo), 0);
    tables->pawn_correction[stm][5] = 77;
    EXPECT_EQ(search::correction_value(*tables, keys, zero, zero, search::kNoPieceTo), 1);
    tables->pawn_correction[stm][5] = -77;
    EXPECT_EQ(search::correction_value(*tables, keys, zero, zero, search::kNoPieceTo), -1);
}

TEST(SearchHistoryTest, CorrectionBonusIsScaledByDepthAndClamped) {
    // clamp(142 * depth * (best - eval) / 128, -4923, 3072).
    EXPECT_EQ(search::correction_bonus(5, 110, 100), 55);
    EXPECT_EQ(search::correction_bonus(5, 100, 110), -55);
    EXPECT_EQ(search::correction_bonus(20, 1100, 100), 3072);
    EXPECT_EQ(search::correction_bonus(20, -900, 100), -4923);
    EXPECT_EQ(search::correction_bonus(7, 100, 100), 0);
}

TEST(SearchHistoryTest, CorrectionUpdateMovesEveryTableWithItsOwnLimit) {
    auto tables = std::make_unique<search::HistoryTables>();
    const search::PositionKeys keys = make_keys(Color::White);
    const std::size_t stm = index(Color::White);
    const int prev_piece_to = 40;
    search::PieceToCorrection* cont2 = tables->cont_corr_for(false, false, 3);
    search::PieceToCorrection* cont4 = tables->cont_corr_for(false, false, 4);

    search::update_correction(*tables, keys, cont2, cont4, prev_piece_to, 1000);
    EXPECT_EQ(tables->pawn_correction[stm][5], 1000);
    EXPECT_EQ(tables->minor_correction[stm][6], 1000);
    EXPECT_EQ(tables->non_pawn_correction[0][stm][7], 1000);
    EXPECT_EQ(tables->non_pawn_correction[1][stm][8], 1000);
    EXPECT_EQ((*cont2)[static_cast<std::size_t>(prev_piece_to)], 1000);
    EXPECT_EQ((*cont4)[static_cast<std::size_t>(prev_piece_to)], 1000);
    // The other side to move's rows are untouched.
    EXPECT_EQ(tables->pawn_correction[index(Color::Black)][5], 0);

    // A huge bonus saturates the key tables at 14605 and the continuation tables at 16282.
    for (int i = 0; i < 20; ++i) {
        search::update_correction(*tables, keys, cont2, cont4, prev_piece_to, 1000000);
    }
    EXPECT_EQ(tables->pawn_correction[stm][5], search::kCorrectionLimit);
    EXPECT_EQ(tables->non_pawn_correction[1][stm][8], search::kCorrectionLimit);
    EXPECT_EQ((*cont2)[static_cast<std::size_t>(prev_piece_to)], search::kContCorrectionLimit);
    EXPECT_EQ((*cont4)[static_cast<std::size_t>(prev_piece_to)], search::kContCorrectionLimit);
}

TEST(SearchHistoryTest, CorrectionUpdateSkipsSentinelAndMissingContinuationTables) {
    auto tables = std::make_unique<search::HistoryTables>();
    const search::PositionKeys keys = make_keys(Color::White);
    const std::size_t stm = index(Color::White);

    // Sentinel tables are never written.
    search::update_correction(*tables, keys, &tables->sentinel_corr, &tables->sentinel_corr, 40,
                              700);
    for (const std::int16_t value : tables->sentinel_corr) EXPECT_EQ(value, 0);
    EXPECT_EQ(tables->pawn_correction[stm][5], 700);

    // With no previous move (kNoPieceTo) the continuation tables are skipped.
    search::PieceToCorrection* cont2 = tables->cont_corr_for(false, false, 3);
    search::update_correction(*tables, keys, cont2, cont2, search::kNoPieceTo, 700);
    for (const std::int16_t value : *cont2) EXPECT_EQ(value, 0);
}

}  // namespace
}  // namespace mm::test
