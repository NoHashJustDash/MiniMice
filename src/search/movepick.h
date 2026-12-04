// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "search/history.h"
#include "search/keys.h"
#include "search/threats.h"
#include "search/types.h"

// Staged move picker, following Reckless 0.9.0.
//
// Technique: staged move generation with lazily scored move lists and selection of the highest
// score, Chessprogramming wiki ("Move Ordering", "Move Generation" staged generation, "Static
// Exchange Evaluation" for the good/bad noisy split).
//
// Stage order, main search (not in check):
//   1. TT move (if pseudo-legal)
//   2. good noisy moves, highest score first. A noisy move scores
//        mp_victim_mul * victim_value + noisy history      (victim_value of a promotion push is
//        piece_value(promotion) - kPieceValue[0]; of a capture, its victim; en passant: pawn)
//      and is good when SEE >= -score / mp_noisy_see_div + mp_noisy_see_add. The others are
//      kept for stage 4.
//   3. quiets (skipped once skip_quiets is set), highest score first. A quiet scores
//        quiet history + cont(1) + cont(2) + cont(4) + cont(6)
//        + escape bonus (the from-square of the moved piece is attacked by a lesser piece:
//          queen attacked by pawn/minor/rook: mp_esc_queen; rook attacked by pawn/minor:
//          mp_esc_rook; knight or bishop attacked by a pawn: mp_esc_minor)
//          (with o2o_mp_to_danger on, a move TO a square attacked by such a lesser piece gets
//          -o2o_mp_to_queen / -o2o_mp_to_rook / -o2o_mp_to_minor instead)
//        + mp_check_bonus when is_direct_check(pos, move)
//        + o2o_mp_attack_value (o2o_mp_attack on) when the moved pawn, knight, bishop or rook
//          attacks a more valuable enemy piece from a to-square its lesser attackers do not hit
//        + quiet_extra_ordering_score() (Stockfish extras, 0 when their switches are off).
//   4. bad noisy moves, highest score first, then the underpromotion pushes (which movegen emits
//      in its quiet stage but which are noisy for the search, see is_noisy in keys.h). Both are
//      reported as Stage::BadNoisy.
// In check (main and quiescence): TT move, then every evasion (GenStage::Evasions): noisy
// evasions first (same score as above, plus a large constant so every one precedes every quiet
// evasion), then quiet evasions scored as quiets. No SEE split, no bad stage. skip_quiets drops
// the quiet evasions.
// Quiescence, not in check: TT move only if it is noisy, then ALL noisy moves, highest score
// first (no SEE split: the search applies its own SEE rules); no quiets, no bad stage.
// ProbCut: TT move only if noisy and SEE >= threshold, then the noisy moves with SEE >=
// threshold, highest score first; the stage after them is Done (the bad-noisy stage is never
// entered). Never constructed in check.
//
// Guarantees:
//   * next_move never returns Move::none() until the picker is exhausted, and never returns the
//     same move twice (the TT move is removed from later stages).
//   * Returned moves are PSEUDO-legal. The caller must check is_legal(pos, move) before making a
//     move. A TT move is first validated with is_pseudo_legal().
//   * No root re-scoring: the root of the search does not use a picker.
namespace mm::search {

struct ScoredMove {
    Move move = Move::none();
    int score = 0;
};

// Per-thread bump arena that holds the pickers' move lists. A picker allocates in its
// constructor's generation stages and releases everything it allocated in its destructor, so
// pickers nest in strict LIFO order (the search recursion guarantees this, including the
// singular-extension re-search at the same ply). This keeps picker objects tiny (the stack
// stays small on Windows threads) and avoids a MoveList + score array per frame.
class MoveArena {
   public:
    // Enough for two live pickers per ply (the main picker and a singular/ProbCut re-entry).
    static constexpr std::size_t kCapacity = 2U * (static_cast<std::size_t>(kMaxPly) + 4U) *
                                             MoveList::kCapacity;

    MoveArena() : storage_(kCapacity) {}

    [[nodiscard]] std::size_t mark() const noexcept { return top_; }
    // Returns room for `count` entries at the top and advances the top.
    [[nodiscard]] ScoredMove* allocate(std::size_t count) noexcept {
        assert(top_ + count <= storage_.size());
        ScoredMove* const base = storage_.data() + top_;
        top_ += count;
        return base;
    }
    // Pops everything allocated since `mark`.
    void release(std::size_t mark_value) noexcept {
        assert(mark_value <= top_);
        top_ = mark_value;
    }
    // Releases all allocations (start of a search).
    void reset() noexcept { top_ = 0; }

    // Generation scratch list of the thread. A picker fills it and copies it into the arena
    // within one call of next_move, so one list serves every picker, nested ones included.
    [[nodiscard]] MoveList& scratch() noexcept { return scratch_; }

   private:
    std::vector<ScoredMove> storage_;
    std::size_t top_ = 0;
    MoveList scratch_;
};

class MovePicker {
   public:
    // Stage of the picker. After next_move returned a move, stage() is the stage that move came
    // from (the TT move: TtMove or its qs / ProbCut counterpart; good noisy moves: GoodNoisy; bad
    // noisy moves and underpromotion pushes: BadNoisy; evasions: Evasions; quiets: Quiet); after
    // the picker is exhausted it is Done. Before the first call it is the first stage.
    enum class Stage : std::uint8_t {
        TtMove,
        GenNoisy,
        GoodNoisy,
        GenQuiet,
        Quiet,
        BadNoisy,
        GenEvasions,
        Evasions,
        QsTtMove,
        QsGenNoisy,
        QsNoisy,
        ProbCutTtMove,
        ProbCutGenNoisy,
        ProbCutNoisy,
        Done
    };

    // Main search. `ply` is the node's ply (low-ply history), `cont` the continuation tables of
    // the moves 1..6 plies back (Worker::cont_refs), `pawn_key_value` = Stack::keys.pawn,
    // `threats` = Stack::threats (every square attacked by the opponent). The class split of the
    // opponent's attacks needed for the escape bonus is computed inside, once, when the quiets
    // are scored. All referenced objects must outlive the picker.
    MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int ply,
               const HistoryTables& history, const ContHistRefs& cont,
               std::uint64_t pawn_key_value, Bitboard threats) noexcept;

    // Quiescence search (see the stage list above); evasions are quiet-scored when in check
    // (ply 0 is used for the low-ply term). Same arguments as above without `ply`.
    MovePicker(const Position& pos, MoveArena& arena, Move tt_move, const HistoryTables& history,
               const ContHistRefs& cont, std::uint64_t pawn_key_value, Bitboard threats) noexcept;

    // The two constructors above with the node's full threat maps instead of their union:
    // `threats` must equal compute_threats(pos, opposite(pos.side_to_move())) (its `all` is the
    // Stack::threats of the node). The move order is exactly the same; the picker then reuses
    // the pawn, minor and rook classes for the escape bonus instead of computing them again.
    MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int ply,
               const HistoryTables& history, const ContHistRefs& cont,
               std::uint64_t pawn_key_value, const Threats& threats) noexcept;
    MovePicker(const Position& pos, MoveArena& arena, Move tt_move, const HistoryTables& history,
               const ContHistRefs& cont, std::uint64_t pawn_key_value,
               const Threats& threats) noexcept;

    // ProbCut: noisy moves whose SEE is at least `see_threshold`. Never called in check.
    MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int see_threshold,
               const HistoryTables& history, Bitboard threats) noexcept;

    ~MovePicker() { arena_.release(arena_mark_); }
    MovePicker(const MovePicker&) = delete;
    MovePicker& operator=(const MovePicker&) = delete;

    // Next move in order, or Move::none() when exhausted. With skip_quiets set, quiet moves (and
    // quiet evasions) are skipped from now on; noisy moves are still returned. The flag may be
    // set at any time and stays effective.
    [[nodiscard]] Move next_move(bool skip_quiets = false) noexcept;

    // See Stage. Used by the search for the bad-noisy futility rule.
    [[nodiscard]] Stage stage() const noexcept { return returned_stage_; }

   private:
    // Scores [first, last) as noisy moves (mp_victim_mul * victim + noisy history).
    void score_noisy(ScoredMove* first, ScoredMove* last) const noexcept;
    // Scores [first, last) as quiets (see the header comment).
    void score_quiets(ScoredMove* first, ScoredMove* last) const noexcept;
    // Scores evasions: noisy ones noisy-scored plus a constant above every quiet score, quiet ones
    // quiet-scored.
    void score_evasions(ScoredMove* first, ScoredMove* last) const noexcept;
    // Moves the highest-scoring entry of [cur, last) to cur and returns it (selection step of a
    // lazy sort). Precondition: cur < last. Ties keep the earlier entry.
    [[nodiscard]] static ScoredMove* pick_best(ScoredMove* cur, ScoredMove* last) noexcept;

    const Position& pos_;
    MoveArena& arena_;
    const HistoryTables& history_;
    ContHistRefs cont_{};
    std::size_t arena_mark_ = 0;
    Move tt_move_ = Move::none();       // validated; none when absent or not allowed
    std::uint64_t pawn_key_ = 0;
    Bitboard threats_ = 0;              // Stack::threats of the node
    Threats lesser_{};                  // the node's threat classes, when lesser_known_
    bool lesser_known_ = false;
    int ply_ = 0;
    int threshold_ = 0;                 // ProbCut SEE threshold
    Stage stage_ = Stage::Done;         // next stage to run
    Stage returned_stage_ = Stage::Done;  // stage of the most recently returned move
    bool skip_quiets_ = false;
    bool in_check_ = false;             // pos_.in_check(), read once at construction
    // Move-list cursors into the arena. Noisy list: [cur_, end_) holds the moves still to be
    // returned in the good-noisy stage; moves that fail the SEE test are moved to the bad list
    // [bad_begin_, bad_end_) as they are met. Quiet and evasion lists reuse cur_/end_.
    ScoredMove* cur_ = nullptr;
    ScoredMove* end_ = nullptr;
    ScoredMove* bad_begin_ = nullptr;
    ScoredMove* bad_end_ = nullptr;
    // Underpromotion pushes found while generating quiets; returned after the bad noisy moves.
    ScoredMove* under_cur_ = nullptr;
    ScoredMove* under_end_ = nullptr;
};

}  // namespace mm::search
