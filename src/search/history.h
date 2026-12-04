// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "board/position.h"
#include "search/keys.h"
#include "search/params.h"
#include "search/types.h"

// Histories, correction histories and the bonus/malus formulas of the search. One HistoryTables
// per search thread (never shared, so no atomics). It is about 11 MiB: allocate it on the heap
// with std::make_unique. Every table entry is an int16 that stays within its documented limit.
//
// Technique: history heuristic with gravity, as in Reckless 0.9.0: quiet history split into a factoriser plus threat-indexed buckets, noisy
// history split the same way, continuation history over plies 1, 2, 4 and 6.
// Technique: correction history of the static evaluation (pawn, minor, non-pawn and
// continuation), as in Reckless 0.9.0.
// Technique: pawn history, low-ply history, TT-move history and the six-ply continuation
// update, as in Stockfish 19; all of them are used only
// when their sf_* switch is on.
namespace mm::search {

// ---- Limits (history entries stay within +-limit) -------------------------------------------

inline constexpr int kQuietFactorLimit = 1852;      // QuietHistoryEntry::factor
inline constexpr int kQuietBucketLimit = 6324;      // QuietHistoryEntry::bucket
inline constexpr int kNoisyFactorLimit = 4524;      // NoisyHistoryEntry::factor
inline constexpr int kNoisyBucketLimit = 7826;      // NoisyHistoryEntry::bucket
inline constexpr int kContHistLimit = 15168;        // ContinuationHistory entries
inline constexpr int kCorrectionLimit = 14605;      // pawn, minor and non-pawn correction tables
inline constexpr int kContCorrectionLimit = 16282;  // ContinuationCorrection entries
inline constexpr int kPawnHistoryLimit = 8192;      // PawnHistory (Stockfish extra)
inline constexpr int kLowPlyLimit = 7183;           // LowPlyHistory (Stockfish extra)
inline constexpr int kTtMoveHistoryLimit = 8192;    // tt_move_history (Stockfish extra)

// ---- Sizes ----------------------------------------------------------------------------------

inline constexpr int kLowPlyCount = 5;         // LowPlyHistory covers plies 0..4
inline constexpr int kPawnHistorySize = 512;   // power of two; index = pawn_key & mask
inline constexpr int kFromToSize = 64 * 64;    // from * 64 + to
inline constexpr int kNoisyVictimSlots = 7;    // PieceType 0..5 plus None (index(PieceType::None))
inline constexpr int kCorrectionSize = 65536;  // power of two; index = key & mask
inline constexpr int kContPlies = 6;           // ContHistRefs reaches 1..6 plies back
inline constexpr std::uint64_t kCorrectionMask = static_cast<std::uint64_t>(kCorrectionSize - 1);
inline constexpr std::uint64_t kPawnHistoryMask = static_cast<std::uint64_t>(kPawnHistorySize - 1);
static_assert((kCorrectionSize & (kCorrectionSize - 1)) == 0);
static_assert((kPawnHistorySize & (kPawnHistorySize - 1)) == 0);

// ---- Table types ----------------------------------------------------------------------------

// Quiet history entry of one (colour, from, to). The value of the entry is factor + bucket[f][t]
// where f / t = 1 when the from / to square is attacked by the opponent in the node's threat map.
// Padded to 16 bytes so that no entry crosses a cache line (a read touches the factor and one
// bucket).
struct alignas(16) QuietHistoryEntry {
    std::int16_t factor;
    std::int16_t bucket[2][2];  // [from attacked][to attacked]
};
static_assert(sizeof(QuietHistoryEntry) == 16);
// [colour of the mover][from][to]
using QuietHistory = std::array<std::array<std::array<QuietHistoryEntry, 64>, 64>, 2>;

// Noisy history entry of one (moved piece, to). The value is factor + bucket[victim][t] where
// victim = index(PieceType) of the captured piece (en passant: Pawn; promotion push: None = 6)
// and t = 1 when the to square is attacked by the opponent. Padded to 32 bytes so that no entry
// crosses a cache line.
struct alignas(32) NoisyHistoryEntry {
    std::int16_t factor;
    std::int16_t bucket[kNoisyVictimSlots][2];  // [victim type][to attacked]
};
static_assert(sizeof(NoisyHistoryEntry) == 32);
// [piece index 0..11][to]
using NoisyHistory = std::array<std::array<NoisyHistoryEntry, 64>, kNumPieceIndices>;

// Indexed by the piece-to (piece_to_index) of the candidate move.
using PieceToHistory = std::array<std::int16_t, kPieceToSize>;
// [in check][capture][piece-to of the earlier move] -> PieceToHistory of the candidate move.
using ContinuationHistory = std::array<std::array<std::array<PieceToHistory, kPieceToSize>, 2>, 2>;

// Indexed by the piece-to of the move one ply after the move that selected the table.
using PieceToCorrection = std::array<std::int16_t, kPieceToSize>;
// [in check][capture][piece-to of the earlier move] -> PieceToCorrection.
using ContinuationCorrection =
    std::array<std::array<std::array<PieceToCorrection, kPieceToSize>, 2>, 2>;

// [side to move][key & kCorrectionMask]
using CorrectionTable = std::array<std::array<std::int16_t, kCorrectionSize>, 2>;

// Stockfish extras. PawnHistory: [pawn_key & mask][piece-to]. LowPlyHistory: [ply][from * 64 + to].
using PawnHistory = std::array<std::array<std::int16_t, kPieceToSize>, kPawnHistorySize>;
using LowPlyHistory = std::array<std::array<std::int16_t, kFromToSize>, kLowPlyCount>;

// Continuation tables of the moves 1..6 plies back: refs[i] is the table of the move made
// i + 1 plies before the node (the table that move selected through its in-check flag, capture
// flag and piece-to). Built by the search from the Stack: refs[i] = (ss - (i + 1))->cont_hist.
// Entries are never null: plies without a real move (before the root, after a null move) hold
// HistoryTables::sentinel_hist, which is always zero and is never written.
using ContHistRefs = std::array<PieceToHistory*, kContPlies>;

struct HistoryTables {
    HistoryTables();  // calls clear(); defined in history.cpp
    HistoryTables(const HistoryTables&) = delete;
    HistoryTables& operator=(const HistoryTables&) = delete;

    // Resets every table to zero (low_ply to params().sf_lp_fill), clears tt_move_history and
    // the sentinels. Called on ucinewgame. Defined in history.cpp. Not thread-safe; only the
    // owning worker thread or an idle pool may call it.
    void clear() noexcept;

    QuietHistory quiet;
    NoisyHistory noisy;
    ContinuationHistory continuation;
    CorrectionTable pawn_correction;   // key: PositionKeys::pawn
    CorrectionTable minor_correction;  // key: PositionKeys::minor
    // [owner colour of the pieces]; key: PositionKeys::non_pawn[owner colour]
    std::array<CorrectionTable, 2> non_pawn_correction;
    ContinuationCorrection cont_correction;
    PawnHistory pawn_history;            // Stockfish extra (sf_pawn_history)
    LowPlyHistory low_ply;               // Stockfish extra (sf_low_ply_history)
    std::int16_t tt_move_history = 0;    // Stockfish extra (sf_ttmove_history)
    // Stand in for "no move at that ply". Always zero and never written; update helpers skip
    // them (compared by address).
    PieceToHistory sentinel_hist;
    PieceToCorrection sentinel_corr;

    // The continuation history table selected by an earlier move (the flags and piece-to of THAT
    // move). The search stores the pointer in Stack::cont_hist.
    [[nodiscard]] PieceToHistory* cont_hist_for(bool in_check, bool capture_move,
                                                int piece_to) noexcept {
        assert(piece_to >= 0 && piece_to < kPieceToSize);
        return &continuation[in_check ? 1U : 0U][capture_move ? 1U : 0U]
                            [static_cast<std::size_t>(piece_to)];
    }
    // The continuation correction table selected by an earlier move. Stored in Stack::cont_corr.
    [[nodiscard]] PieceToCorrection* cont_corr_for(bool in_check, bool capture_move,
                                                   int piece_to) noexcept {
        assert(piece_to >= 0 && piece_to < kPieceToSize);
        return &cont_correction[in_check ? 1U : 0U][capture_move ? 1U : 0U]
                               [static_cast<std::size_t>(piece_to)];
    }
};

// ---- Gravity update -------------------------------------------------------------------------

// Technique: history gravity, as in Reckless 0.9.0.
// e += clamp(bonus, -limit, limit) - |clamp(bonus, -limit, limit)| * e / limit, integer division
// truncating toward zero. Keeps |e| <= limit.
inline void history_update(std::int16_t& entry, int bonus, int limit) noexcept {
    assert(limit > 0);
    const int b = std::clamp(bonus, -limit, limit);
    const int e = entry;
    entry = static_cast<std::int16_t>(e + b - std::abs(b) * e / limit);
}

// 1 when `square` is set in the attack map `attacked`, else 0. Used as an array index.
[[nodiscard]] inline std::size_t threat_flag(Bitboard attacked, Square square) noexcept {
    return static_cast<std::size_t>((attacked >> square) & 1U);
}

// ---- Quiet history --------------------------------------------------------------------------

// Value of the quiet move `move` made by `us`: factor + bucket. `threats` is the node's threat
// map (Stack::threats: every square attacked by the opponent of the side to move).
[[nodiscard]] inline int quiet_history_get(const HistoryTables& tables, Color us, Move move,
                                           Bitboard threats) noexcept {
    const QuietHistoryEntry& entry = tables.quiet[index(us)][move.from()][move.to()];
    return entry.factor +
           entry.bucket[threat_flag(threats, move.from())][threat_flag(threats, move.to())];
}

// Gravity update of the factor (limit kQuietFactorLimit) and of the matching bucket (limit
// kQuietBucketLimit) with the same bonus. A negative bonus is a malus.
inline void quiet_history_update(HistoryTables& tables, Color us, Move move, Bitboard threats,
                                 int bonus) noexcept {
    QuietHistoryEntry& entry = tables.quiet[index(us)][move.from()][move.to()];
    history_update(entry.factor, bonus, kQuietFactorLimit);
    history_update(entry.bucket[threat_flag(threats, move.from())][threat_flag(threats, move.to())],
                   bonus, kQuietBucketLimit);
}

// ---- Noisy history --------------------------------------------------------------------------

// Value of the noisy move (capture, en passant, promotion) of piece `moved` to `move.to()`.
// `victim` = captured_type(pos, move) taken BEFORE the move is made (keys.h: Pawn for en
// passant, None for a promotion push). `threats` as for quiet_history_get.
[[nodiscard]] inline int noisy_history_get(const HistoryTables& tables, Piece moved, Move move,
                                           PieceType victim, Bitboard threats) noexcept {
    const NoisyHistoryEntry& entry =
        tables.noisy[static_cast<std::size_t>(piece_index(moved))][move.to()];
    return entry.factor + entry.bucket[index(victim)][threat_flag(threats, move.to())];
}

// Gravity update of factor (kNoisyFactorLimit) and bucket (kNoisyBucketLimit) with one bonus.
inline void noisy_history_update(HistoryTables& tables, Piece moved, Move move, PieceType victim,
                                 Bitboard threats, int bonus) noexcept {
    NoisyHistoryEntry& entry = tables.noisy[static_cast<std::size_t>(piece_index(moved))][move.to()];
    history_update(entry.factor, bonus, kNoisyFactorLimit);
    history_update(entry.bucket[index(victim)][threat_flag(threats, move.to())], bonus,
                   kNoisyBucketLimit);
}

// ---- Continuation history -------------------------------------------------------------------

// Value of piece-to `piece_to` in the table of the move `plies_back` plies earlier (1..6).
[[nodiscard]] inline int cont_history_get(const ContHistRefs& refs, int plies_back,
                                          int piece_to) noexcept {
    assert(plies_back >= 1 && plies_back <= kContPlies);
    return (*refs[static_cast<std::size_t>(plies_back - 1)])[static_cast<std::size_t>(piece_to)];
}

// Reckless update: the same `bonus` goes to the entry of `piece_to` in the tables of the moves
// 1, 2, 4 and 6 plies back (limit kContHistLimit). Tables equal to `sentinel` (or null) are
// skipped. Used when sf_cont_six_plies is 0.
inline void update_continuation_histories(const ContHistRefs& refs, const PieceToHistory* sentinel,
                                          int piece_to, int bonus) noexcept {
    constexpr std::array<std::size_t, 4> kIndices = {0, 1, 3, 5};  // plies 1, 2, 4, 6
    for (const std::size_t i : kIndices) {
        PieceToHistory* table = refs[i];
        if (table == nullptr || table == sentinel) continue;
        history_update((*table)[static_cast<std::size_t>(piece_to)], bonus, kContHistLimit);
    }
}

// Stockfish six-ply update (sf_cont_six_plies = 1). With b = bonus * sf_cont_scale / 1024, the
// table k plies back (k = 1..6; only 1 and 2 when `in_check`) gets, in order of increasing k,
//   b * sf_cont_w<k> * sf_cont_m<count> / 65536 + sf_cont_ply_bonus * (k <= 2)
// where count = the number of earlier entries of THIS call whose value was positive before their
// update (skipped sentinel plies are not counted). Limit kContHistLimit.
inline void update_continuation_histories_six_plies(const ContHistRefs& refs,
                                                    const PieceToHistory* sentinel, int piece_to,
                                                    int bonus, bool in_check) noexcept {
    const SearchParams& p = params();
    const std::array<int, kContPlies> weights = {p.sf_cont_w1, p.sf_cont_w2, p.sf_cont_w3,
                                                 p.sf_cont_w4, p.sf_cont_w5, p.sf_cont_w6};
    const std::array<int, kContPlies + 1> multipliers = {p.sf_cont_m0, p.sf_cont_m1, p.sf_cont_m2,
                                                         p.sf_cont_m3, p.sf_cont_m4, p.sf_cont_m5,
                                                         p.sf_cont_m6};
    const int scaled = bonus * p.sf_cont_scale / 1024;
    const std::size_t plies = in_check ? 2U : static_cast<std::size_t>(kContPlies);
    std::size_t positive_count = 0;
    for (std::size_t i = 0; i < plies; ++i) {
        PieceToHistory* table = refs[i];
        if (table == nullptr || table == sentinel) continue;
        std::int16_t& entry = (*table)[static_cast<std::size_t>(piece_to)];
        const int step = scaled * weights[i] * multipliers[positive_count] / 65536 +
                         (i < 2 ? p.sf_cont_ply_bonus : 0);
        const bool was_positive = entry > 0;
        history_update(entry, step, kContHistLimit);
        if (was_positive) ++positive_count;
    }
}

// Dispatches on params().sf_cont_six_plies: the six-ply variant or the Reckless 1/2/4/6 update.
inline void update_continuation_histories_for_move(const ContHistRefs& refs,
                                                   const PieceToHistory* sentinel, int piece_to,
                                                   int bonus, bool in_check) noexcept {
    if (params().sf_cont_six_plies != 0) {
        update_continuation_histories_six_plies(refs, sentinel, piece_to, bonus, in_check);
    } else {
        update_continuation_histories(refs, sentinel, piece_to, bonus);
    }
}

// ---- Pawn history and low-ply history (Stockfish extras) ------------------------------------

[[nodiscard]] inline int pawn_history_get(const HistoryTables& tables, std::uint64_t pawn_key,
                                          int piece_to) noexcept {
    return tables.pawn_history[static_cast<std::size_t>(pawn_key & kPawnHistoryMask)]
                              [static_cast<std::size_t>(piece_to)];
}

inline void pawn_history_update(HistoryTables& tables, std::uint64_t pawn_key, int piece_to,
                                int bonus) noexcept {
    history_update(tables.pawn_history[static_cast<std::size_t>(pawn_key & kPawnHistoryMask)]
                                      [static_cast<std::size_t>(piece_to)],
                   bonus, kPawnHistoryLimit);
}

// 0 when ply is outside 0..kLowPlyCount-1.
[[nodiscard]] inline int low_ply_history_get(const HistoryTables& tables, int ply,
                                             Move move) noexcept {
    if (ply < 0 || ply >= kLowPlyCount) return 0;
    return tables.low_ply[static_cast<std::size_t>(ply)]
                         [static_cast<std::size_t>(from_to_index(move))];
}

// No-op when ply is outside 0..kLowPlyCount-1.
inline void low_ply_history_update(HistoryTables& tables, int ply, Move move, int bonus) noexcept {
    if (ply < 0 || ply >= kLowPlyCount) return;
    history_update(tables.low_ply[static_cast<std::size_t>(ply)]
                                 [static_cast<std::size_t>(from_to_index(move))],
                   bonus, kLowPlyLimit);
}

// Updates everything a quiet move's bonus or malus reaches: the quiet history always; the pawn
// history with bonus * (bonus > sf_ph_thresh ? sf_ph_pos : sf_ph_neg) / 1024 when
// sf_pawn_history is on; the low-ply history with bonus * sf_lp_upd / 1024 when
// sf_low_ply_history is on (and ply < kLowPlyCount). The continuation tables are NOT touched:
// call update_continuation_histories_for_move separately (it takes its own bonus).
// `pawn_key` = PositionKeys::pawn of the node; `ply` = ply of the node choosing the move.
inline void update_quiet_move_histories(HistoryTables& tables, Color us, Move move, Piece moved,
                                        Bitboard threats, std::uint64_t pawn_key, int ply,
                                        int bonus) noexcept {
    const SearchParams& p = params();
    quiet_history_update(tables, us, move, threats, bonus);
    if (p.sf_pawn_history != 0) {
        const int weight = bonus > p.sf_ph_thresh ? p.sf_ph_pos : p.sf_ph_neg;
        pawn_history_update(tables, pawn_key, piece_to_index(moved, move.to()),
                            bonus * weight / 1024);
    }
    if (p.sf_low_ply_history != 0) {
        low_ply_history_update(tables, ply, move, bonus * p.sf_lp_upd / 1024);
    }
}

// Stockfish extra terms of the quiet ordering score: sf_ph_mul * pawn_history (when
// sf_pawn_history is on) + sf_lp_mul * low_ply_history / (1 + ply) (when sf_low_ply_history is on
// and ply < kLowPlyCount). Returns 0 with both switches off. Add it to the Reckless quiet score.
[[nodiscard]] inline int quiet_extra_ordering_score(const HistoryTables& tables, Move move,
                                                    Piece moved, std::uint64_t pawn_key,
                                                    int ply) noexcept {
    const SearchParams& p = params();
    int score = 0;
    if (p.sf_pawn_history != 0) {
        score += p.sf_ph_mul * pawn_history_get(tables, pawn_key, piece_to_index(moved, move.to()));
    }
    if (p.sf_low_ply_history != 0 && ply >= 0 && ply < kLowPlyCount) {
        score += p.sf_lp_mul * low_ply_history_get(tables, ply, move) / (1 + ply);
    }
    return score;
}

// ---- TT-move history (Stockfish extra) ------------------------------------------------------

[[nodiscard]] inline int tt_move_history_get(const HistoryTables& tables) noexcept {
    return tables.tt_move_history;
}

// Gravity update with limit kTtMoveHistoryLimit. Callers use it only when sf_ttmove_history is on.
inline void tt_move_history_update(HistoryTables& tables, int bonus) noexcept {
    history_update(tables.tt_move_history, bonus, kTtMoveHistoryLimit);
}

// ---- Bonus and malus formulas -------------------
// "Malus" functions return the magnitude; callers negate it. The noisy/quiet/cont bonus and malus
// formulas are returned exactly as written (they can be negative at low depth) unless
// o2o_hist_sign_floor is on; callers pass them to history_update, which clamps to the table
// limit. `depth` is the node's depth in plies.

// min(mul * depth - sub, max_value), floored at 0.
[[nodiscard]] inline int bonus_formula(int mul, int sub, int max_value, int depth) noexcept {
    return std::max(std::min(mul * depth - sub, max_value), 0);
}

// Quiet TT-move cutoff bonus for the quiet history: min(ttcut_q_mul*depth - ttcut_q_sub, ttcut_q_max).
[[nodiscard]] inline int ttcut_quiet_bonus(int depth) noexcept {
    const SearchParams& p = params();
    return bonus_formula(p.ttcut_q_mul, p.ttcut_q_sub, p.ttcut_q_max, depth);
}
// Quiet TT-move cutoff bonus for the continuation histories: min(ttcut_c_mul*depth - ttcut_c_sub, ttcut_c_max).
[[nodiscard]] inline int ttcut_cont_bonus(int depth) noexcept {
    const SearchParams& p = params();
    return bonus_formula(p.ttcut_c_mul, p.ttcut_c_sub, p.ttcut_c_max, depth);
}

// The six formulas below pass their value through this: unchanged with o2o_hist_sign_floor off;
// with it on, a negative value becomes 0, so a bonus never punishes and a malus never rewards
// (without the floor, a shallow node with many tried moves gives its tried moves a bonus).
[[nodiscard]] inline int sign_floored(int value) noexcept {
    return params().o2o_hist_sign_floor != 0 ? std::max(value, 0) : value;
}

// Noisy best move bonus: min(hist_nb_mul*depth, hist_nb_max) - hist_nb_sub - hist_nb_cut*cut_node.
[[nodiscard]] inline int noisy_bonus(int depth, bool cut_node) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_nb_mul * depth, p.hist_nb_max) - p.hist_nb_sub -
                        p.hist_nb_cut * (cut_node ? 1 : 0));
}
// Noisy malus magnitude: min(hist_nm_mul*depth, hist_nm_max) - hist_nm_sub - hist_nm_tried*noisy_tried.
[[nodiscard]] inline int noisy_malus(int depth, int noisy_tried) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_nm_mul * depth, p.hist_nm_max) - p.hist_nm_sub -
                        p.hist_nm_tried * noisy_tried);
}
// Quiet best move bonus: min(hist_qb_mul*depth, hist_qb_max) - hist_qb_sub - hist_qb_cut*cut_node.
[[nodiscard]] inline int quiet_bonus(int depth, bool cut_node) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_qb_mul * depth, p.hist_qb_max) - p.hist_qb_sub -
                        p.hist_qb_cut * (cut_node ? 1 : 0));
}
// Quiet malus magnitude: min(hist_qm_mul*depth, hist_qm_max) - hist_qm_sub - hist_qm_tried*quiets_tried.
[[nodiscard]] inline int quiet_malus(int depth, int quiets_tried) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_qm_mul * depth, p.hist_qm_max) - p.hist_qm_sub -
                        p.hist_qm_tried * quiets_tried);
}
// Continuation bonus: min(hist_cb_mul*depth, hist_cb_max) - hist_cb_sub - hist_cb_cut*cut_node.
[[nodiscard]] inline int cont_bonus(int depth, bool cut_node) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_cb_mul * depth, p.hist_cb_max) - p.hist_cb_sub -
                        p.hist_cb_cut * (cut_node ? 1 : 0));
}
// Continuation malus magnitude: min(hist_cm_mul*depth, hist_cm_max) - hist_cm_sub - hist_cm_tried*quiets_tried.
[[nodiscard]] inline int cont_malus(int depth, int quiets_tried) noexcept {
    const SearchParams& p = params();
    return sign_floored(std::min(p.hist_cm_mul * depth, p.hist_cm_max) - p.hist_cm_sub -
                        p.hist_cm_tried * quiets_tried);
}
// Malus (magnitude) for the continuation histories of a quiet parent move that was its node's
// first move: min(hist_pf_mul*depth - hist_pf_sub, hist_pf_max). Callers apply -value.
[[nodiscard]] inline int parent_first_move_malus(int depth) noexcept {
    const SearchParams& p = params();
    return bonus_formula(p.hist_pf_mul, p.hist_pf_sub, p.hist_pf_max, depth);
}
// Extra continuation bonus for a quiet best move that failed high after more than one search:
// min(hist_re_mul*depth - hist_re_sub, hist_re_max).
[[nodiscard]] inline int research_cont_bonus(int depth) noexcept {
    const SearchParams& p = params();
    return bonus_formula(p.hist_re_mul, p.hist_re_sub, p.hist_re_max, depth);
}
// Fail-low prior-countermove bonus to the parent's quiet history:
// factor * min(pcm_bonus_mul*depth - pcm_bonus_sub, pcm_bonus_max) / pcm_bonus_div.
// `factor` is the sum of the pcm_* terms of item 24 (computed by the search).
[[nodiscard]] inline int prior_countermove_quiet_bonus(int factor, int depth) noexcept {
    const SearchParams& p = params();
    return factor * std::min(p.pcm_bonus_mul * depth - p.pcm_bonus_sub, p.pcm_bonus_max) /
           p.pcm_bonus_div;
}
// Fail-low prior-countermove bonus to the continuation entry [ply-2 table][parent piece, to]:
// min(pcm_cont_mul*depth - pcm_cont_sub, pcm_cont_max).
[[nodiscard]] inline int prior_countermove_cont_bonus(int depth) noexcept {
    const SearchParams& p = params();
    return std::min(p.pcm_cont_mul * depth - p.pcm_cont_sub, p.pcm_cont_max);
}
// Eval-difference history bonus to the parent's quiet history (item 6):
// clamp(edh_mul * -(eval + parent_eval) / edh_div, edh_min, edh_max). Both evals are the corrected
// static evals of their own nodes (each from its own side's view).
[[nodiscard]] inline int eval_difference_bonus(int eval, int parent_eval) noexcept {
    const SearchParams& p = params();
    return std::clamp(p.edh_mul * -(eval + parent_eval) / p.edh_div, p.edh_min, p.edh_max);
}

// ---- Correction history ---------------------------------------------------------------------

// Correction, in score units, to add to a raw static evaluation (item 3):
// (pawn + minor + non_pawn[white] + non_pawn[black] + cont2[prev] + cont4[prev]) / corr_div,
// truncating toward zero. Each key table entry is [keys.stm][key & kCorrectionMask].
// `cont2` / `cont4` are Stack::cont_corr of the nodes 2 / 4 plies up (sentinel_corr when there
// is no such move); `prev_piece_to` = Stack::piece_to of the move 1 ply up, or kNoPieceTo (then
// the two continuation terms are 0).
[[nodiscard]] inline int correction_value(const HistoryTables& tables, const PositionKeys& keys,
                                          const PieceToCorrection& cont2,
                                          const PieceToCorrection& cont4,
                                          int prev_piece_to) noexcept {
    const std::size_t stm = index(keys.stm);
    int sum = tables.pawn_correction[stm][static_cast<std::size_t>(keys.pawn & kCorrectionMask)];
    sum += tables.minor_correction[stm][static_cast<std::size_t>(keys.minor & kCorrectionMask)];
    sum += tables.non_pawn_correction[0][stm]
                                     [static_cast<std::size_t>(keys.non_pawn[0] & kCorrectionMask)];
    sum += tables.non_pawn_correction[1][stm]
                                     [static_cast<std::size_t>(keys.non_pawn[1] & kCorrectionMask)];
    if (prev_piece_to != kNoPieceTo) {
        sum += cont2[static_cast<std::size_t>(prev_piece_to)];
        sum += cont4[static_cast<std::size_t>(prev_piece_to)];
    }
    return sum / params().corr_div;
}

// Bonus of the correction update (item 26):
// clamp(corr_bonus_mul*depth*(best_score - eval)/corr_bonus_div, corr_bonus_min, corr_bonus_max).
// `eval` is the node's static eval as stored in Stack::static_eval (the corrected one).
[[nodiscard]] inline int correction_bonus(int depth, int best_score, int eval) noexcept {
    const SearchParams& p = params();
    return std::clamp(p.corr_bonus_mul * depth * (best_score - eval) / p.corr_bonus_div,
                      p.corr_bonus_min, p.corr_bonus_max);
}

// Moves the pawn, minor, both non-pawn entries (limit kCorrectionLimit) and the two continuation
// entries (limit kContCorrectionLimit) of this position by `bonus` with gravity. `cont2` /
// `cont4` are the Stack::cont_corr pointers of the nodes 2 / 4 plies up; a table equal to
// &tables.sentinel_corr (or null) is skipped, and both are skipped when `prev_piece_to` is
// kNoPieceTo. The CALLER decides whether an update is valid (not in check, best move not noisy,
// bound consistent with the direction of the correction) and passes correction_bonus(...).
inline void update_correction(HistoryTables& tables, const PositionKeys& keys,
                              PieceToCorrection* cont2, PieceToCorrection* cont4,
                              int prev_piece_to, int bonus) noexcept {
    const std::size_t stm = index(keys.stm);
    history_update(tables.pawn_correction[stm][static_cast<std::size_t>(keys.pawn & kCorrectionMask)],
                   bonus, kCorrectionLimit);
    history_update(
        tables.minor_correction[stm][static_cast<std::size_t>(keys.minor & kCorrectionMask)], bonus,
        kCorrectionLimit);
    history_update(tables.non_pawn_correction[0][stm]
                                             [static_cast<std::size_t>(keys.non_pawn[0] & kCorrectionMask)],
                   bonus, kCorrectionLimit);
    history_update(tables.non_pawn_correction[1][stm]
                                             [static_cast<std::size_t>(keys.non_pawn[1] & kCorrectionMask)],
                   bonus, kCorrectionLimit);
    if (prev_piece_to == kNoPieceTo) return;
    const std::array<PieceToCorrection*, 2> targets = {cont2, cont4};
    for (PieceToCorrection* table : targets) {
        if (table == nullptr || table == &tables.sentinel_corr) continue;
        history_update((*table)[static_cast<std::size_t>(prev_piece_to)], bonus,
                       kContCorrectionLimit);
    }
}

}  // namespace mm::search
