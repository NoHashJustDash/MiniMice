// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/movepick.h"

#include <bit>
#include <optional>

#include "board/attacks.h"
#include "board/see.h"
#include "search/params.h"
#include "search/search_helpers.h"
#include "search/threats.h"

// Technique: staged move picking with lazy selection of the highest score, Chessprogramming wiki
// ("Move Ordering", "Move Generation" staged generation, "Static Exchange Evaluation").
// Technique: noisy score of 16 * victim value + noisy history with a SEE threshold that falls as
// the score rises, as in Reckless 0.9.0.
// Technique: quiet ordering by quiet history, continuation history of plies 1, 2, 4 and 6, escape
// bonuses for pieces attacked by lesser pieces and a direct-check bonus, as in Reckless 0.9.0
//.
// Technique: pawn-history and low-ply terms in the quiet ordering score, as in Stockfish 19
//; active only through quiet_extra_ordering_score().
namespace mm::search {

namespace {

// Added to the score of noisy evasions so that every capture precedes every quiet evasion. Quiet
// scores stay far below this (they are within about +-200000).
constexpr int kEvasionNoisyBase = 1 << 24;

// Plies back used by the quiet ordering score (1-based, as cont_history_get takes them).
constexpr int kContPly1 = 1;
constexpr int kContPly2 = 2;
constexpr int kContPly4 = 4;
constexpr int kContPly6 = 6;

// Noisy ordering score: mp_victim_mul * victim value + noisy history. The victim value of a
// promotion gains what the promotion adds over a pawn, so queen promotions rank like capturing a
// queen.
[[nodiscard]] int noisy_move_score(const Position& pos, const HistoryTables& history, Move move,
                                   Bitboard threats, int victim_mul) noexcept {
    const PieceType victim = captured_type(pos, move);
    int victim_value = piece_value(victim);
    if (move.is_promotion()) victim_value += piece_value(move.promotion()) - kPieceValue[0];
    const Piece moved = pos.piece_at(move.from());
    return victim_mul * victim_value + noisy_history_get(history, moved, move, victim, threats);
}

// Quiet ordering score for one node: everything that does not depend on the move (the lesser-
// attacker maps, the weights) is resolved once per scoring pass.
class QuietScorer {
   public:
    // `lesser_threats` is compute_lesser_threats(pos, opponent) (or compute_threats, whose
    // lesser classes are the same) when the caller has it, else null and it is computed here.
    QuietScorer(const Position& pos, const HistoryTables& history, const ContHistRefs& cont,
                Bitboard threats, const Threats* lesser_threats, std::uint64_t pawn_key_value,
                int ply) noexcept
        : pos_(pos),
          history_(history),
          cont_(cont),
          threats_(threats),
          pawn_key_(pawn_key_value),
          ply_(ply),
          us_(pos.side_to_move()),
          esc_queen_(params().mp_esc_queen),
          esc_rook_(params().mp_esc_rook),
          esc_minor_(params().mp_esc_minor),
          check_bonus_(params().mp_check_bonus),
          // quiet_extra_ordering_score() is 0 unless one of these holds; it is skipped otherwise.
          extras_(params().sf_pawn_history != 0 ||
                  (params().sf_low_ply_history != 0 && ply >= 0 && ply < kLowPlyCount)),
          to_danger_(params().o2o_mp_to_danger != 0),
          to_queen_(params().o2o_mp_to_queen),
          to_rook_(params().o2o_mp_to_rook),
          to_minor_(params().o2o_mp_to_minor),
          attack_(params().o2o_mp_attack != 0),
          attack_value_(params().o2o_mp_attack_value) {
        const Color them = opposite(us_);
        const Threats lesser =
            lesser_threats != nullptr ? *lesser_threats : compute_lesser_threats(pos, them);
        queen_danger_ = lesser.by_pawn | lesser.by_minor | lesser.by_rook;
        rook_danger_ = lesser.by_pawn | lesser.by_minor;
        minor_danger_ = lesser.by_pawn;

        // Squares from which each piece type of ours attacks the enemy king (the check maps
        // stay empty when there is no enemy king, where is_direct_check is false as well).
        const Bitboard occupied = pos.occupancy();
        const Bitboard their_king = pos.pieces(them, PieceType::King);
        if (their_king != 0) {
            const auto their_king_sq = static_cast<Square>(std::countr_zero(their_king));
            pawn_checks_ = attacks::pawn(them, their_king_sq);
            knight_checks_ = attacks::knight(their_king_sq);
            bishop_checks_ = attacks::bishop(their_king_sq, occupied);
            rook_checks_ = attacks::rook(their_king_sq, occupied);
            ray_blockers_ = (bishop_checks_ | rook_checks_) & occupied;
        }

        // Squares from which a piece of ours would attack a more valuable enemy piece, built
        // the same way as the check maps (attacks are symmetric; seen from the targets).
        if (attack_) {
            const Bitboard their_queens = pos.pieces(them, PieceType::Queen);
            const Bitboard their_heavy = pos.pieces(them, PieceType::Rook) | their_queens;
            const Bitboard their_pieces = their_heavy | pos.pieces(them, PieceType::Knight) |
                                          pos.pieces(them, PieceType::Bishop);
            for (Bitboard targets = their_pieces; targets != 0; targets &= targets - 1) {
                const auto target = static_cast<Square>(std::countr_zero(targets));
                pawn_attacks_ |= attacks::pawn(them, target);
            }
            for (Bitboard targets = their_heavy; targets != 0; targets &= targets - 1) {
                const auto target = static_cast<Square>(std::countr_zero(targets));
                knight_attacks_ |= attacks::knight(target);
                bishop_attacks_ |= attacks::bishop(target, occupied);
            }
            for (Bitboard targets = their_queens; targets != 0; targets &= targets - 1) {
                const auto target = static_cast<Square>(std::countr_zero(targets));
                rook_attacks_ |= attacks::rook(target, occupied);
            }
        }
    }

    [[nodiscard]] int operator()(Move move) const noexcept {
        const Piece moved = pos_.piece_at(move.from());
        const int piece_to = piece_to_index(moved, move.to());
        int score = quiet_history_get(history_, us_, move, threats_);
        score += cont_history_get(cont_, kContPly1, piece_to);
        score += cont_history_get(cont_, kContPly2, piece_to);
        score += cont_history_get(cont_, kContPly4, piece_to);
        score += cont_history_get(cont_, kContPly6, piece_to);
        score += threat_bonus(move, moved);
        if (gives_direct_check(move, moved)) score += check_bonus_;
        if (attack_ && attacks_more_valuable(move, moved)) score += attack_value_;
        if (extras_) score += quiet_extra_ordering_score(history_, move, moved, pawn_key_, ply_);
        return score;
    }

   private:
    // Same result as is_direct_check(pos_, move), from the check maps of the node. The maps are
    // built with the full occupancy and seen from the enemy king; attacks are symmetric, so a
    // piece of the moved type on the to-square attacks the king exactly when the to-square is
    // in the map, except when the from-square itself blocks the line between them (it is then
    // the first piece on a ray from the king, i.e. in ray_blockers_). Those moves, and every
    // move that is not a plain move (castling, promotions), take the full test.
    [[nodiscard]] bool gives_direct_check(Move move, Piece moved) const noexcept {
        if (move.kind() != MoveKind::Normal || (ray_blockers_ & bit(move.from())) != 0) {
            return is_direct_check(pos_, move);
        }
        const Bitboard to = bit(move.to());
        switch (moved.type) {
            case PieceType::Pawn:
                return (pawn_checks_ & to) != 0;
            case PieceType::Knight:
                return (knight_checks_ & to) != 0;
            case PieceType::Bishop:
                return (bishop_checks_ & to) != 0;
            case PieceType::Rook:
                return (rook_checks_ & to) != 0;
            case PieceType::Queen:
                return ((bishop_checks_ | rook_checks_) & to) != 0;
            default:
                return false;
        }
    }

    // Technique: bonus for moving a piece that stands on a square attacked by a lesser enemy
    // piece, as in Reckless 0.9.0. Queen attacked by a pawn,
    // minor or rook; rook attacked by a pawn or minor; knight or bishop attacked by a pawn.
    // Technique: malus for moving a piece onto a square attacked by a lesser enemy piece, as
    // Stockfish orders quiets; with o2o_mp_to_danger on it
    // replaces the escape bonus of such a move.
    [[nodiscard]] int threat_bonus(Move move, Piece moved) const noexcept {
        Bitboard danger = 0;
        int escape = 0;
        int into = 0;
        switch (moved.type) {
            case PieceType::Queen:
                danger = queen_danger_;
                escape = esc_queen_;
                into = to_queen_;
                break;
            case PieceType::Rook:
                danger = rook_danger_;
                escape = esc_rook_;
                into = to_rook_;
                break;
            case PieceType::Knight:
            case PieceType::Bishop:
                danger = minor_danger_;
                escape = esc_minor_;
                into = to_minor_;
                break;
            default:
                return 0;
        }
        if (to_danger_ && threat_flag(danger, move.to()) != 0) return -into;
        return threat_flag(danger, move.from()) != 0 ? escape : 0;
    }

    // Technique: ordering bonus for a quiet move that attacks a more valuable enemy piece from a
    // square the lesser enemy pieces do not attack (MiniMice's own rule, o2o_mp_attack). The
    // maps are built before the move, so a line the moving piece itself blocks is not seen.
    [[nodiscard]] bool attacks_more_valuable(Move move, Piece moved) const noexcept {
        const Bitboard to = bit(move.to());
        switch (moved.type) {
            case PieceType::Pawn:
                return (pawn_attacks_ & to) != 0;
            case PieceType::Knight:
                return (knight_attacks_ & to) != 0 && (minor_danger_ & to) == 0;
            case PieceType::Bishop:
                return (bishop_attacks_ & to) != 0 && (minor_danger_ & to) == 0;
            case PieceType::Rook:
                return (rook_attacks_ & to) != 0 && (rook_danger_ & to) == 0;
            default:
                return false;
        }
    }

    const Position& pos_;
    const HistoryTables& history_;
    const ContHistRefs& cont_;
    Bitboard threats_;
    std::uint64_t pawn_key_;
    int ply_;
    Color us_;
    int esc_queen_;
    int esc_rook_;
    int esc_minor_;
    int check_bonus_;
    bool extras_;
    bool to_danger_;
    int to_queen_;
    int to_rook_;
    int to_minor_;
    bool attack_;
    int attack_value_;
    Bitboard queen_danger_ = 0;
    Bitboard rook_danger_ = 0;
    Bitboard minor_danger_ = 0;
    Bitboard pawn_checks_ = 0;
    Bitboard knight_checks_ = 0;
    Bitboard bishop_checks_ = 0;
    Bitboard rook_checks_ = 0;
    Bitboard ray_blockers_ = 0;  // first occupied square on each ray from the enemy king
    // o2o_mp_attack: squares from which a piece of the type attacks a more valuable enemy piece
    // (empty with the switch off).
    Bitboard pawn_attacks_ = 0;
    Bitboard knight_attacks_ = 0;
    Bitboard bishop_attacks_ = 0;
    Bitboard rook_attacks_ = 0;
};

// SEE with two exact shortcuts for plain captures, so the full swap loop only runs when the
// outcome depends on the defenders. For a capture that is neither a promotion nor lands on a
// back rank, with a non-king mover worth `mover` and a victim worth `victim` (see.cpp values):
//   * SEE <= victim, because the capturing side can always stop after the first capture;
//   * SEE >= victim - mover, because the opponent's best reply gains at most the mover (a
//     back-rank pawn recapture that promotes, which would gain more, is excluded by the rank
//     test, and the king's sentinel value in see.cpp is excluded by the mover test).
// Anything else falls through to see_at_least(), so the result is always identical to it.
[[nodiscard]] bool capture_see_at_least(const Position& pos, Move move, int threshold) noexcept {
    const MoveKind kind = move.kind();
    if (kind == MoveKind::Normal || kind == MoveKind::EnPassant) {
        const int to_rank = rank_of(move.to());
        if (to_rank != 0 && to_rank != 7) {
            const PieceType mover = pos.piece_at(move.from()).type;
            if (mover != PieceType::King) {
                const PieceType victim_type =
                    kind == MoveKind::EnPassant ? PieceType::Pawn : pos.piece_at(move.to()).type;
                const int victim = piece_value(victim_type);
                if (victim < threshold) return false;
                if (victim - piece_value(mover) >= threshold) return true;
            }
        }
    }
    return see_at_least(pos, move, threshold);
}

// Generation into the arena's scratch list (MoveArena::scratch). The list is filled and copied
// into the arena within one call of next_move, so it serves every picker of the thread.
[[nodiscard]] const MoveList& generate_scratch(MoveArena& arena, const Position& pos,
                                               GenStage stage) noexcept {
    MoveList& scratch = arena.scratch();
    scratch.clear();
    generate(pos, stage, scratch);
    return scratch;
}

struct LoadedList {
    ScoredMove* begin;
    ScoredMove* end;
};

// Copies `list` into the arena as unscored entries, leaving out `skip` (the TT move).
[[nodiscard]] LoadedList load_moves(MoveArena& arena, const MoveList& list, Move skip) noexcept {
    ScoredMove* const base = arena.allocate(list.size());
    ScoredMove* end = base;
    for (const Move move : list) {
        if (move != skip) *end++ = ScoredMove{move, 0};
    }
    return LoadedList{base, end};
}

}  // namespace

// ---- Construction ----------------------------------------------------------------------------

MovePicker::MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int ply,
                       const HistoryTables& history, const ContHistRefs& cont,
                       std::uint64_t pawn_key_value, Bitboard threats) noexcept
    : pos_(pos),
      arena_(arena),
      history_(history),
      cont_(cont),
      arena_mark_(arena.mark()),
      pawn_key_(pawn_key_value),
      threats_(threats),
      ply_(ply),
      in_check_(pos.in_check()) {
    if (tt_move != Move::none() && is_pseudo_legal(pos_, tt_move)) tt_move_ = tt_move;
    if (tt_move_ != Move::none()) {
        stage_ = Stage::TtMove;
    } else {
        stage_ = in_check_ ? Stage::GenEvasions : Stage::GenNoisy;
    }
    returned_stage_ = stage_;
}

MovePicker::MovePicker(const Position& pos, MoveArena& arena, Move tt_move,
                       const HistoryTables& history, const ContHistRefs& cont,
                       std::uint64_t pawn_key_value, Bitboard threats) noexcept
    : pos_(pos),
      arena_(arena),
      history_(history),
      cont_(cont),
      arena_mark_(arena.mark()),
      pawn_key_(pawn_key_value),
      threats_(threats),
      ply_(0),
      in_check_(pos.in_check()) {
    if (tt_move != Move::none() && (in_check_ || is_noisy(pos_, tt_move)) &&
        is_pseudo_legal(pos_, tt_move)) {
        tt_move_ = tt_move;
    }
    if (tt_move_ != Move::none()) {
        stage_ = Stage::QsTtMove;
    } else {
        stage_ = in_check_ ? Stage::GenEvasions : Stage::QsGenNoisy;
    }
    returned_stage_ = stage_;
}

MovePicker::MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int ply,
                       const HistoryTables& history, const ContHistRefs& cont,
                       std::uint64_t pawn_key_value, const Threats& threats) noexcept
    : MovePicker(pos, arena, tt_move, ply, history, cont, pawn_key_value, threats.all) {
    lesser_ = threats;
    lesser_known_ = true;
}

MovePicker::MovePicker(const Position& pos, MoveArena& arena, Move tt_move,
                       const HistoryTables& history, const ContHistRefs& cont,
                       std::uint64_t pawn_key_value, const Threats& threats) noexcept
    : MovePicker(pos, arena, tt_move, history, cont, pawn_key_value, threats.all) {
    lesser_ = threats;
    lesser_known_ = true;
}

MovePicker::MovePicker(const Position& pos, MoveArena& arena, Move tt_move, int see_threshold,
                       const HistoryTables& history, Bitboard threats) noexcept
    : pos_(pos),
      arena_(arena),
      history_(history),
      arena_mark_(arena.mark()),
      threats_(threats),
      threshold_(see_threshold),
      in_check_(pos.in_check()) {
    cont_.fill(nullptr);
    if (tt_move != Move::none() && is_noisy(pos_, tt_move) && is_pseudo_legal(pos_, tt_move) &&
        capture_see_at_least(pos_, tt_move, threshold_)) {
        tt_move_ = tt_move;
    }
    stage_ = tt_move_ != Move::none() ? Stage::ProbCutTtMove : Stage::ProbCutGenNoisy;
    returned_stage_ = stage_;
}

// ---- Scoring and selection helpers -----------------------------------------------------------

void MovePicker::score_noisy(ScoredMove* first, ScoredMove* last) const noexcept {
    const int victim_mul = params().mp_victim_mul;
    for (ScoredMove* it = first; it != last; ++it) {
        it->score = noisy_move_score(pos_, history_, it->move, threats_, victim_mul);
    }
}

void MovePicker::score_quiets(ScoredMove* first, ScoredMove* last) const noexcept {
    if (first == last) return;
    const QuietScorer scorer(pos_, history_, cont_, threats_, lesser_known_ ? &lesser_ : nullptr,
                             pawn_key_, ply_);
    for (ScoredMove* it = first; it != last; ++it) it->score = scorer(it->move);
}

void MovePicker::score_evasions(ScoredMove* first, ScoredMove* last) const noexcept {
    // The quiet scorer computes the opponent's attack maps, so it is built only when a quiet
    // evasion turns up.
    std::optional<QuietScorer> scorer;
    const int victim_mul = params().mp_victim_mul;
    for (ScoredMove* it = first; it != last; ++it) {
        if (is_noisy(pos_, it->move)) {
            it->score =
                kEvasionNoisyBase + noisy_move_score(pos_, history_, it->move, threats_, victim_mul);
        } else {
            if (!scorer) {
                scorer.emplace(pos_, history_, cont_, threats_, lesser_known_ ? &lesser_ : nullptr,
                               pawn_key_, ply_);
            }
            it->score = (*scorer)(it->move);
        }
    }
}

ScoredMove* MovePicker::pick_best(ScoredMove* cur, ScoredMove* last) noexcept {
    assert(cur < last);
    ScoredMove* best = cur;
    for (ScoredMove* it = cur + 1; it < last; ++it) {
        if (it->score > best->score) best = it;
    }
    if (best != cur) {
        const ScoredMove tmp = *cur;
        *cur = *best;
        *best = tmp;
    }
    return cur;
}

// ---- Move generation by stage ----------------------------------------------------------------

Move MovePicker::next_move(bool skip_quiets) noexcept {
    if (skip_quiets) skip_quiets_ = true;

    for (;;) {
        switch (stage_) {
            case Stage::TtMove: {
                stage_ = in_check_ ? Stage::GenEvasions : Stage::GenNoisy;
                if (skip_quiets_ && !is_noisy(pos_, tt_move_)) break;
                returned_stage_ = Stage::TtMove;
                return tt_move_;
            }
            case Stage::GenNoisy: {
                const LoadedList loaded =
                    load_moves(arena_, generate_scratch(arena_, pos_, GenStage::Noisy), tt_move_);
                cur_ = loaded.begin;
                end_ = loaded.end;
                score_noisy(cur_, end_);
                bad_begin_ = loaded.begin;
                bad_end_ = loaded.begin;
                stage_ = Stage::GoodNoisy;
                break;
            }
            case Stage::GoodNoisy: {
                const int see_div = params().mp_noisy_see_div;
                const int see_add = params().mp_noisy_see_add;
                while (cur_ < end_) {
                    const ScoredMove entry = *pick_best(cur_, end_);
                    ++cur_;
                    const int see_threshold = -entry.score / see_div + see_add;
                    if (capture_see_at_least(pos_, entry.move, see_threshold)) {
                        returned_stage_ = Stage::GoodNoisy;
                        return entry.move;
                    }
                    // Deferred: the slot at bad_end_ is already consumed (bad_end_ < cur_).
                    *bad_end_++ = entry;
                }
                stage_ = Stage::GenQuiet;
                break;
            }
            case Stage::GenQuiet: {
                // Quiet generation is skipped when quiets are already off, which also drops
                // underpromotion pushes: they are the weakest noisy moves and the search turns
                // quiets off only after a move has been searched.
                if (skip_quiets_) {
                    stage_ = Stage::BadNoisy;
                    break;
                }
                const MoveList& list = generate_scratch(arena_, pos_, GenStage::Quiet);
                ScoredMove* const base = arena_.allocate(list.size());
                ScoredMove* const block_end = base + list.size();
                ScoredMove* front = base;
                ScoredMove* tail = block_end;
                for (const Move move : list) {
                    if (move == tt_move_) continue;
                    // Movegen's quiet stage only emits moves to empty squares and castling, so
                    // the only noisy moves in it (is_noisy) are the underpromotion pushes, i.e.
                    // exactly the promotions; no board lookup is needed to tell them apart.
                    if (move.is_promotion()) {
                        *--tail = ScoredMove{move, 0};
                    } else {
                        *front++ = ScoredMove{move, 0};
                    }
                }
                cur_ = base;
                end_ = front;
                under_cur_ = tail;
                under_end_ = block_end;
                score_quiets(cur_, end_);
                score_noisy(under_cur_, under_end_);
                stage_ = Stage::Quiet;
                break;
            }
            case Stage::Quiet: {
                if (!skip_quiets_ && cur_ < end_) {
                    const Move move = pick_best(cur_, end_)->move;
                    ++cur_;
                    returned_stage_ = Stage::Quiet;
                    return move;
                }
                stage_ = Stage::BadNoisy;
                break;
            }
            case Stage::BadNoisy: {
                if (bad_begin_ < bad_end_) {
                    const Move move = pick_best(bad_begin_, bad_end_)->move;
                    ++bad_begin_;
                    returned_stage_ = Stage::BadNoisy;
                    return move;
                }
                if (under_cur_ < under_end_) {
                    const Move move = pick_best(under_cur_, under_end_)->move;
                    ++under_cur_;
                    returned_stage_ = Stage::BadNoisy;
                    return move;
                }
                stage_ = Stage::Done;
                break;
            }
            case Stage::GenEvasions: {
                const LoadedList loaded = load_moves(
                    arena_, generate_scratch(arena_, pos_, GenStage::Evasions), tt_move_);
                cur_ = loaded.begin;
                end_ = loaded.end;
                score_evasions(cur_, end_);
                stage_ = Stage::Evasions;
                break;
            }
            case Stage::Evasions: {
                while (cur_ < end_) {
                    const Move move = pick_best(cur_, end_)->move;
                    ++cur_;
                    if (skip_quiets_ && !is_noisy(pos_, move)) continue;
                    returned_stage_ = Stage::Evasions;
                    return move;
                }
                stage_ = Stage::Done;
                break;
            }
            case Stage::QsTtMove: {
                stage_ = in_check_ ? Stage::GenEvasions : Stage::QsGenNoisy;
                if (skip_quiets_ && !is_noisy(pos_, tt_move_)) break;
                returned_stage_ = Stage::QsTtMove;
                return tt_move_;
            }
            case Stage::QsGenNoisy:
            case Stage::ProbCutGenNoisy: {
                const LoadedList loaded =
                    load_moves(arena_, generate_scratch(arena_, pos_, GenStage::Noisy), tt_move_);
                cur_ = loaded.begin;
                end_ = loaded.end;
                score_noisy(cur_, end_);
                stage_ = stage_ == Stage::QsGenNoisy ? Stage::QsNoisy : Stage::ProbCutNoisy;
                break;
            }
            case Stage::QsNoisy: {
                if (cur_ < end_) {
                    const Move move = pick_best(cur_, end_)->move;
                    ++cur_;
                    returned_stage_ = Stage::QsNoisy;
                    return move;
                }
                stage_ = Stage::Done;
                break;
            }
            case Stage::ProbCutTtMove: {
                stage_ = Stage::ProbCutGenNoisy;
                returned_stage_ = Stage::ProbCutTtMove;
                return tt_move_;
            }
            case Stage::ProbCutNoisy: {
                while (cur_ < end_) {
                    const Move move = pick_best(cur_, end_)->move;
                    ++cur_;
                    if (capture_see_at_least(pos_, move, threshold_)) {
                        returned_stage_ = Stage::ProbCutNoisy;
                        return move;
                    }
                }
                stage_ = Stage::Done;
                break;
            }
            case Stage::Done:
                returned_stage_ = Stage::Done;
                return Move::none();
        }
    }
}

}  // namespace mm::search
