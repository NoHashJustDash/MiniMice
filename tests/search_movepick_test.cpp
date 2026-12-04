// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"
#include "board/see.h"
#include "fixture_loader.h"
#include "search/history.h"
#include "search/keys.h"
#include "search/movepick.h"
#include "search/params.h"
#include "search/search_helpers.h"
#include "search/threats.h"
#include "search/types.h"

// MovePicker tests. The pickers are built exactly as the search builds them (see
// Worker::search and Worker::qsearch): main search, quiescence, and ProbCut. The picker contract
// is checked against the move generator, which is the ground truth for the set of pseudo-legal
// moves, and against a re-computation of the documented scores and stage order (movepick.h):
//   main search: TT move, good noisy moves (SEE >= -score / mp_noisy_see_div + mp_noisy_see_add),
//   quiets, bad noisy moves, then the underpromotion pushes.
namespace mm::test {
namespace {

using Stage = search::MovePicker::Stage;

Position parse_or_throw(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) {
        throw std::runtime_error("bad FEN in test: " + fen + " (" + parsed.error() + ")");
    }
    return std::move(parsed.value());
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

// ---- Picker environment -----------------------------------------------------------------------

// Owns the history tables (filled with deterministic pseudo-random values so the ordering code
// has real data to chew on) and the move arena. Every continuation table of the six plies is a
// different table with different values.
class PickerEnv {
   public:
    // `randomize` false leaves every table at zero (the tests that need exact score ties).
    explicit PickerEnv(bool randomize = true)
        : history_(std::make_unique<search::HistoryTables>()) {
        // Zeroed tables still need valid continuation tables: the always-zero sentinel.
        for (search::PieceToHistory*& table : cont_) table = &history_->sentinel_hist;
        if (!randomize) return;
        std::mt19937_64 rng(0x70696b6572656e76ULL);
        const auto value = [&rng](int limit) {
            return static_cast<std::int16_t>(
                static_cast<int>(rng() % static_cast<std::uint64_t>(2 * limit + 1)) - limit);
        };
        for (auto& side : history_->quiet) {
            for (auto& from : side) {
                for (search::QuietHistoryEntry& entry : from) {
                    entry.factor = value(search::kQuietFactorLimit);
                    for (auto& row : entry.bucket) {
                        for (std::int16_t& bucket : row) bucket = value(search::kQuietBucketLimit);
                    }
                }
            }
        }
        for (auto& per_piece : history_->noisy) {
            for (search::NoisyHistoryEntry& entry : per_piece) {
                entry.factor = value(search::kNoisyFactorLimit);
                for (auto& row : entry.bucket) {
                    for (std::int16_t& bucket : row) bucket = value(search::kNoisyBucketLimit);
                }
            }
        }
        for (auto& row : history_->pawn_history) {
            for (auto& entry : row) entry = value(search::kPawnHistoryLimit);
        }
        for (auto& row : history_->low_ply) {
            for (auto& entry : row) entry = value(search::kLowPlyLimit);
        }
        for (std::size_t i = 0; i < cont_.size(); ++i) {
            search::PieceToHistory* table = history_->cont_hist_for(false, false, static_cast<int>(i));
            for (auto& entry : *table) entry = value(search::kContHistLimit);
            cont_[i] = table;
        }
    }

    [[nodiscard]] search::MoveArena& arena() noexcept { return arena_; }
    [[nodiscard]] const search::HistoryTables& history() const noexcept { return *history_; }
    [[nodiscard]] const search::ContHistRefs& cont() const noexcept { return cont_; }

   private:
    std::unique_ptr<search::HistoryTables> history_;
    search::MoveArena arena_;
    search::ContHistRefs cont_{};
};

// ---- Helpers ------------------------------------------------------------------------------------

std::vector<std::uint16_t> raw_sorted(const MoveList& list) {
    std::vector<std::uint16_t> out;
    out.reserve(list.size());
    for (const Move move : list) out.push_back(move.raw());
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::uint16_t> raw_sorted(const std::vector<Move>& list) {
    std::vector<std::uint16_t> out;
    out.reserve(list.size());
    for (const Move move : list) out.push_back(move.raw());
    std::sort(out.begin(), out.end());
    return out;
}

// Sorted, duplicate-free raw encodings of `list` plus `extra` (when not Move::none()).
std::vector<std::uint16_t> expected_set(const MoveList& list, Move extra) {
    std::vector<std::uint16_t> out = raw_sorted(list);
    if (extra != Move::none()) out.push_back(extra.raw());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

bool has_duplicates(const std::vector<std::uint16_t>& sorted) {
    return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

// Moves returned by a picker together with the stage each one came from.
struct Drained {
    std::vector<Move> moves;
    std::vector<Stage> stages;
};

Drained drain_staged(search::MovePicker& picker, bool skip_quiets) {
    Drained out;
    for (;;) {
        const Move move = picker.next_move(skip_quiets);
        if (move == Move::none()) break;
        out.moves.push_back(move);
        out.stages.push_back(picker.stage());
        if (out.moves.size() > 2U * MoveList::kCapacity) {
            ADD_FAILURE() << "picker does not terminate";
            break;
        }
    }
    return out;
}

std::vector<Move> drain(search::MovePicker& picker, bool skip_quiets) {
    return drain_staged(picker, skip_quiets).moves;
}

std::string describe(const Position& pos, Move tt) {
    return pos.fen(true) + " tt=" + move_to_uci(tt, true);
}

MoveList generated(const Position& pos, GenStage stage) {
    MoveList list;
    generate(pos, stage, list);
    return list;
}

// Every square attacked by the opponent of the side to move (Stack::threats of the node).
Bitboard threats_of(const Position& pos) {
    return search::compute_threats(pos, opposite(pos.side_to_move())).all;
}

// An underpromotion push (rook, bishop or knight, no capture): movegen emits it in its quiet
// stage, the search treats it as noisy and the picker returns it after the bad noisy moves.
bool is_underpromotion_push(const Position& pos, Move move) {
    return move.is_promotion() && !search::is_capture(pos, move) &&
           move.promotion() != PieceType::Queen;
}

// Noisy-move score of movepick.h: mp_victim_mul * victim value + noisy history, where a
// promotion adds piece_value(promotion) - pawn value to the victim value.
int noisy_score(const PickerEnv& env, const Position& pos, Move move, Bitboard threats) {
    const PieceType victim = search::captured_type(pos, move);
    int victim_value = search::piece_value(victim);
    if (move.is_promotion()) {
        victim_value += search::piece_value(move.promotion()) - search::kPieceValue[0];
    }
    const Piece moved = pos.piece_at(move.from());
    return search::params().mp_victim_mul * victim_value +
           search::noisy_history_get(env.history(), moved, move, victim, threats);
}

// Quiet-move score of movepick.h: quiet history + continuation histories of the plies 1, 2, 4 and
// 6 + escape bonus (or, with o2o_mp_to_danger, the malus of moving into a lesser piece's attack)
// + direct-check bonus + the o2o_mp_attack bonus + the Stockfish extras (0 with their switches
// off). The attack bonus is modelled from the mover's side: what the piece attacks from its
// to-square on the board before the move.
int quiet_score(const PickerEnv& env, const Position& pos, Move move, int ply) {
    const search::SearchParams& p = search::params();
    const Color us = pos.side_to_move();
    const Color them = opposite(us);
    const Bitboard threats = threats_of(pos);
    const Piece moved = pos.piece_at(move.from());
    const int piece_to = search::piece_to_index(moved, move.to());
    int score = search::quiet_history_get(env.history(), us, move, threats);
    for (const int plies_back : {1, 2, 4, 6}) {
        score += search::cont_history_get(env.cont(), plies_back, piece_to);
    }
    const search::Threats by_class = search::compute_threats(pos, them);
    const Bitboard from = Bitboard{1} << move.from();
    const Bitboard to = Bitboard{1} << move.to();
    Bitboard danger = 0;
    int escape = 0;
    int into = 0;
    if (moved.type == PieceType::Queen) {
        danger = by_class.by_pawn | by_class.by_minor | by_class.by_rook;
        escape = p.mp_esc_queen;
        into = p.o2o_mp_to_queen;
    } else if (moved.type == PieceType::Rook) {
        danger = by_class.by_pawn | by_class.by_minor;
        escape = p.mp_esc_rook;
        into = p.o2o_mp_to_rook;
    } else if (moved.type == PieceType::Knight || moved.type == PieceType::Bishop) {
        danger = by_class.by_pawn;
        escape = p.mp_esc_minor;
        into = p.o2o_mp_to_minor;
    }
    if (p.o2o_mp_to_danger != 0 && (to & danger) != 0) {
        score -= into;
    } else if ((from & danger) != 0) {
        score += escape;
    }
    if (search::is_direct_check(pos, move)) score += p.mp_check_bonus;
    if (p.o2o_mp_attack != 0) {
        const Bitboard occupied = pos.occupancy();
        const Bitboard queens = pos.pieces(them, PieceType::Queen);
        const Bitboard heavy = queens | pos.pieces(them, PieceType::Rook);
        const Bitboard pieces =
            heavy | pos.pieces(them, PieceType::Knight) | pos.pieces(them, PieceType::Bishop);
        const bool safe = (to & danger) == 0;
        bool hits_target = false;
        if (moved.type == PieceType::Pawn) {
            hits_target = (attacks::pawn(us, move.to()) & pieces) != 0;
        } else if (moved.type == PieceType::Knight) {
            hits_target = safe && (attacks::knight(move.to()) & heavy) != 0;
        } else if (moved.type == PieceType::Bishop) {
            hits_target = safe && (attacks::bishop(move.to(), occupied) & heavy) != 0;
        } else if (moved.type == PieceType::Rook) {
            hits_target = safe && (attacks::rook(move.to(), occupied) & queens) != 0;
        }
        if (hits_target) score += p.o2o_mp_attack_value;
    }
    score += search::quiet_extra_ordering_score(env.history(), move, moved, search::pawn_key(pos), ply);
    return score;
}

// ---- Position corpus ---------------------------------------------------------------------------

const std::vector<std::string>& curated_fens() {
    static const std::vector<std::string> fens = {
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "8/P6k/8/8/8/8/8/K7 w - - 0 1",
        "1n2k3/2P5/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/p7/K1N5 b - - 0 1",
        "8/3k4/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "8/8/8/RPp4k/8/8/8/4K3 w - c6 0 1",
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
        "4k3/8/8/8/1b6/8/8/R3K2R w KQ - 0 1",
        "4k3/8/8/8/7b/8/4r3/4K3 w - - 0 1",
        "4k3/4R3/8/8/8/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/8/2n5/3P4/4K3 w - - 0 1",
        "5k2/8/8/8/8/8/8/R5KR w HA - 0 1",
        "n7/RP5k/8/8/8/8/8/K7 w - - 0 1",
    };
    return fens;
}

std::vector<std::string> corpus_fens() {
    std::vector<std::string> fens;
    for (const auto& entry : load_perft_fixture("perft_standard.txt")) fens.push_back(entry.fen);
    for (const auto& entry : load_perft_fixture("perft_chess960.txt")) fens.push_back(entry.fen);
    fens.insert(fens.end(), curated_fens().begin(), curated_fens().end());
    return fens;
}

// Positions of random playouts from every corpus FEN plus the FENs themselves.
const std::vector<Position>& corpus() {
    static const std::vector<Position> positions = [] {
        std::mt19937_64 rng(0x636f72707573ULL);
        std::vector<Position> out;
        for (const std::string& fen : corpus_fens()) {
            for (int game = 0; game < 4; ++game) {
                Position pos = parse_or_throw(fen);
                for (int ply = 0; ply < 50; ++ply) {
                    out.push_back(pos);
                    const MoveList moves = legal_moves(pos);
                    if (moves.empty()) break;
                    pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
                }
            }
        }
        return out;
    }();
    return positions;
}

constexpr std::array<int, 7> kThresholds = {-300, -1, 0, 1, 100, 250, 600};

// ---- Verifiers -----------------------------------------------------------------------------------

// Stage order and score order of the main picker (not in check): TT move, good noisy moves by
// descending score with SEE >= -score / mp_noisy_see_div + mp_noisy_see_add, quiets by descending
// score, bad noisy moves by descending score (each failing that SEE test), underpromotion pushes.
void verify_main_order(PickerEnv& env, const Position& pos, Move tt, int ply) {
    const search::SearchParams& p = search::params();
    const Bitboard threats = threats_of(pos);
    const bool tt_ok = tt != Move::none() && is_pseudo_legal(pos, tt);
    Drained got;
    {
        search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                  search::pawn_key(pos), threats);
        got = drain_staged(picker, false);
        EXPECT_TRUE(picker.stage() == Stage::Done);
    }
    const auto rank = [](Stage stage) {
        switch (stage) {
            case Stage::TtMove: return 0;
            case Stage::GoodNoisy: return 1;
            case Stage::Quiet: return 2;
            case Stage::BadNoisy: return 3;
            default: return -1;
        }
    };
    int last_rank = 0;
    int last_good = 0;
    int last_quiet = 0;
    int last_bad = 0;
    bool have_good = false;
    bool have_quiet = false;
    bool have_bad = false;
    bool seen_under = false;
    int last_under = 0;
    bool have_under = false;
    for (std::size_t i = 0; i < got.moves.size(); ++i) {
        const Move move = got.moves[i];
        const int r = rank(got.stages[i]);
        ASSERT_GE(r, 0) << "unexpected stage for " << move_to_uci(move, true) << "; "
                        << describe(pos, tt);
        EXPECT_GE(r, last_rank) << "stage order broken at " << move_to_uci(move, true) << "; "
                                << describe(pos, tt);
        last_rank = std::max(last_rank, r);
        switch (got.stages[i]) {
            case Stage::TtMove:
                EXPECT_EQ(i, std::size_t{0});
                EXPECT_TRUE(tt_ok && move == tt) << describe(pos, tt);
                break;
            case Stage::GoodNoisy: {
                EXPECT_TRUE(search::is_noisy(pos, move));
                const int score = noisy_score(env, pos, move, threats);
                EXPECT_TRUE(see_at_least(pos, move, -score / p.mp_noisy_see_div + p.mp_noisy_see_add))
                    << "good noisy move fails its SEE threshold: " << move_to_uci(move, true)
                    << "; " << describe(pos, tt);
                if (have_good) {
                    EXPECT_LE(score, last_good) << "good noisy moves not by descending score; "
                                                << describe(pos, tt);
                }
                last_good = score;
                have_good = true;
                break;
            }
            case Stage::Quiet: {
                EXPECT_FALSE(search::is_noisy(pos, move)) << move_to_uci(move, true);
                const int score = quiet_score(env, pos, move, ply);
                if (have_quiet) {
                    EXPECT_LE(score, last_quiet) << "quiets not by descending score; "
                                                 << describe(pos, tt);
                }
                last_quiet = score;
                have_quiet = true;
                break;
            }
            case Stage::BadNoisy: {
                EXPECT_TRUE(search::is_noisy(pos, move));
                const int score = noisy_score(env, pos, move, threats);
                if (is_underpromotion_push(pos, move)) {
                    seen_under = true;
                    if (have_under) {
                        EXPECT_LE(score, last_under)
                            << "underpromotion pushes not by descending score; " << describe(pos, tt);
                    }
                    last_under = score;
                    have_under = true;
                } else {
                    EXPECT_FALSE(seen_under)
                        << "a bad noisy move came after an underpromotion push; " << describe(pos, tt);
                    EXPECT_FALSE(
                        see_at_least(pos, move, -score / p.mp_noisy_see_div + p.mp_noisy_see_add))
                        << "bad noisy move passes the SEE threshold: " << move_to_uci(move, true)
                        << "; " << describe(pos, tt);
                    if (have_bad) {
                        EXPECT_LE(score, last_bad)
                            << "bad noisy moves not by descending score; " << describe(pos, tt);
                    }
                    last_bad = score;
                    have_bad = true;
                }
                break;
            }
            default:
                break;
        }
    }
}

// In check the main picker returns the TT move, then the noisy evasions by descending score, then
// the quiet evasions by descending score.
void verify_evasion_order(PickerEnv& env, const Position& pos, Move tt, int ply) {
    const Bitboard threats = threats_of(pos);
    Drained got;
    {
        search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                  search::pawn_key(pos), threats);
        got = drain_staged(picker, false);
    }
    bool seen_quiet = false;
    bool have_noisy = false;
    bool have_quiet = false;
    int last_noisy = 0;
    int last_quiet = 0;
    for (std::size_t i = 0; i < got.moves.size(); ++i) {
        const Move move = got.moves[i];
        if (got.stages[i] == Stage::TtMove) {
            EXPECT_EQ(i, std::size_t{0});
            continue;
        }
        EXPECT_TRUE(got.stages[i] == Stage::Evasions) << describe(pos, tt);
        if (search::is_noisy(pos, move)) {
            EXPECT_FALSE(seen_quiet) << "noisy evasion after a quiet evasion; " << describe(pos, tt);
            const int score = noisy_score(env, pos, move, threats);
            if (have_noisy) { EXPECT_LE(score, last_noisy) << describe(pos, tt); }
            last_noisy = score;
            have_noisy = true;
        } else {
            seen_quiet = true;
            const int score = quiet_score(env, pos, move, ply);
            if (have_quiet) { EXPECT_LE(score, last_quiet) << describe(pos, tt); }
            last_quiet = score;
            have_quiet = true;
        }
    }
}

void verify_main(PickerEnv& env, const Position& pos, Move tt, int ply) {
    const bool in_check = pos.in_check();
    const MoveList reference = generated(pos, in_check ? GenStage::Evasions : GenStage::All);
    const bool tt_ok = tt != Move::none() && is_pseudo_legal(pos, tt);
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, false);
        EXPECT_TRUE(picker.next_move() == Move::none()) << "picker returned a move after Done";
        EXPECT_TRUE(picker.stage() == Stage::Done);
    }
    EXPECT_EQ(env.arena().mark(), std::size_t{0}) << "arena not released";

    const std::vector<std::uint16_t> actual = raw_sorted(got);
    EXPECT_FALSE(has_duplicates(actual)) << "duplicate move; " << describe(pos, tt);
    EXPECT_EQ(actual, expected_set(reference, tt_ok ? tt : Move::none()))
        << "main picker set differs; " << describe(pos, tt);
    if (tt_ok && !got.empty()) {
        EXPECT_TRUE(got.front() == tt) << "TT move is not first; " << describe(pos, tt);
    }
    for (const Move move : got) {
        EXPECT_TRUE(is_pseudo_legal(pos, move))
            << "returned a non-pseudo-legal move " << move_to_uci(move, true) << "; "
            << describe(pos, tt);
    }
    if (!tt_ok && !got.empty()) {
        EXPECT_TRUE(got.front() != tt || tt == Move::none())
            << "invalid TT move was returned; " << describe(pos, tt);
    }
    if (in_check) {
        verify_evasion_order(env, pos, tt, ply);
    } else {
        verify_main_order(env, pos, tt, ply);
    }
}

void verify_quiescence(PickerEnv& env, const Position& pos, Move tt) {
    const bool in_check = pos.in_check();
    const MoveList reference = generated(pos, in_check ? GenStage::Evasions : GenStage::Noisy);
    const bool tt_ok = tt != Move::none() && (in_check || search::is_noisy(pos, tt)) &&
                       is_pseudo_legal(pos, tt);
    const Bitboard threats = threats_of(pos);
    Drained got;
    {
        search::MovePicker picker(pos, env.arena(), tt, env.history(), env.cont(),
                                  search::pawn_key(pos), threats);
        got = drain_staged(picker, false);
        EXPECT_TRUE(picker.next_move() == Move::none());
        EXPECT_TRUE(picker.stage() == Stage::Done);
    }
    EXPECT_EQ(env.arena().mark(), std::size_t{0});

    const std::vector<std::uint16_t> actual = raw_sorted(got.moves);
    EXPECT_FALSE(has_duplicates(actual)) << describe(pos, tt);
    EXPECT_EQ(actual, expected_set(reference, tt_ok ? tt : Move::none()))
        << "quiescence picker set differs; " << describe(pos, tt)
        << (in_check ? " (in check)" : "");
    if (tt_ok && !got.moves.empty()) {
        EXPECT_TRUE(got.moves.front() == tt) << describe(pos, tt);
        EXPECT_TRUE(got.stages.front() == Stage::QsTtMove || got.stages.front() == Stage::TtMove)
            << describe(pos, tt);
    }
    if (!in_check) {
        // Not in check: only noisy moves, no SEE split, by descending score.
        bool have_previous = false;
        int previous = 0;
        for (std::size_t i = 0; i < got.moves.size(); ++i) {
            const Move move = got.moves[i];
            EXPECT_TRUE(search::is_noisy(pos, move))
                << "quiet move " << move_to_uci(move, true) << " in quiescence; "
                << describe(pos, tt);
            if (got.stages[i] == Stage::QsTtMove) continue;
            EXPECT_TRUE(got.stages[i] == Stage::QsNoisy) << describe(pos, tt);
            const int score = noisy_score(env, pos, move, threats);
            if (have_previous) {
                EXPECT_LE(score, previous) << "qs noisy moves not by descending score; "
                                           << describe(pos, tt);
            }
            previous = score;
            have_previous = true;
        }
    }
}

void verify_probcut(PickerEnv& env, const Position& pos, Move tt, int threshold) {
    ASSERT_FALSE(pos.in_check());
    const MoveList noisy = generated(pos, GenStage::Noisy);
    MoveList reference;
    for (const Move move : noisy) {
        if (see_at_least(pos, move, threshold)) reference.push_back(move);
    }
    const bool tt_ok = tt != Move::none() && search::is_noisy(pos, tt) &&
                       is_pseudo_legal(pos, tt) && see_at_least(pos, tt, threshold);
    const Bitboard threats = threats_of(pos);
    Drained got;
    {
        search::MovePicker picker(pos, env.arena(), tt, threshold, env.history(), threats);
        got = drain_staged(picker, false);
        EXPECT_TRUE(picker.next_move() == Move::none());
        // The bad-noisy stage is never entered: the picker ends in Done.
        EXPECT_TRUE(picker.stage() == Stage::Done);
    }
    EXPECT_EQ(env.arena().mark(), std::size_t{0});

    const std::vector<std::uint16_t> actual = raw_sorted(got.moves);
    EXPECT_FALSE(has_duplicates(actual)) << describe(pos, tt);
    EXPECT_EQ(actual, expected_set(reference, tt_ok ? tt : Move::none()))
        << "ProbCut picker set differs; threshold " << threshold << "; " << describe(pos, tt);
    if (tt_ok && !got.moves.empty()) {
        EXPECT_TRUE(got.moves.front() == tt) << describe(pos, tt);
    }
    bool have_previous = false;
    int previous = 0;
    for (std::size_t i = 0; i < got.moves.size(); ++i) {
        const Move move = got.moves[i];
        EXPECT_TRUE(search::is_noisy(pos, move) && see_at_least(pos, move, threshold))
            << "ProbCut returned " << move_to_uci(move, true) << " with threshold " << threshold
            << "; " << describe(pos, tt);
        if (got.stages[i] == Stage::ProbCutTtMove) continue;
        EXPECT_TRUE(got.stages[i] == Stage::ProbCutNoisy) << describe(pos, tt);
        const int score = noisy_score(env, pos, move, threats);
        if (have_previous) {
            EXPECT_LE(score, previous) << "ProbCut moves not by descending score; "
                                       << describe(pos, tt);
        }
        previous = score;
        have_previous = true;
    }
}

// Checks a picker that ran with skip_quiets: every wanted move came out, nothing came out twice,
// nothing quiet came out. Underpromotion pushes (noisy for the search, generated with the quiets)
// may or may not appear.
void verify_skip_result(const Position& pos, Move tt, const std::vector<Move>& got,
                        const MoveList& wanted, bool tt_wanted) {
    const std::vector<std::uint16_t> actual = raw_sorted(got);
    EXPECT_FALSE(has_duplicates(actual)) << describe(pos, tt);
    for (const Move move : wanted) {
        EXPECT_TRUE(std::binary_search(actual.begin(), actual.end(), move.raw()))
            << "noisy move " << move_to_uci(move, true) << " lost; " << describe(pos, tt);
    }
    if (tt_wanted) {
        EXPECT_TRUE(std::binary_search(actual.begin(), actual.end(), tt.raw()))
            << "noisy TT move lost; " << describe(pos, tt);
    }
    const std::vector<std::uint16_t> allowed = expected_set(wanted, tt_wanted ? tt : Move::none());
    for (const Move move : got) {
        EXPECT_TRUE(search::is_noisy(pos, move))
            << "quiet move " << move_to_uci(move, true) << " despite skip_quiets; "
            << describe(pos, tt);
        const bool listed =
            std::binary_search(allowed.begin(), allowed.end(), move.raw());
        EXPECT_TRUE(listed || is_underpromotion_push(pos, move))
            << "unexpected move " << move_to_uci(move, true) << "; " << describe(pos, tt);
    }
}

// skip_quiets set before the first call: only noisy moves come out.
void verify_skip_from_start(PickerEnv& env, const Position& pos, Move tt, int ply) {
    const bool in_check = pos.in_check();
    const MoveList reference = generated(pos, in_check ? GenStage::Evasions : GenStage::Noisy);
    MoveList wanted;
    for (const Move move : reference) {
        if (search::is_noisy(pos, move)) wanted.push_back(move);
    }
    const bool tt_ok = tt != Move::none() && is_pseudo_legal(pos, tt) && search::is_noisy(pos, tt);
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, true);
    }
    EXPECT_EQ(env.arena().mark(), std::size_t{0});
    verify_skip_result(pos, tt, got, wanted, tt_ok);
    if (tt_ok && !got.empty()) {
        EXPECT_TRUE(got.front() == tt) << describe(pos, tt);
    }
}

// skip_quiets switched on after a few moves: nothing quiet afterwards, nothing twice, and no
// noisy move lost.
void verify_skip_midway(PickerEnv& env, const Position& pos, Move tt, int ply,
                        std::size_t before_count) {
    const bool in_check = pos.in_check();
    const MoveList all_reference = generated(pos, in_check ? GenStage::Evasions : GenStage::All);
    const MoveList noisy_reference =
        generated(pos, in_check ? GenStage::Evasions : GenStage::Noisy);
    const bool tt_ok = tt != Move::none() && is_pseudo_legal(pos, tt);

    std::vector<Move> before;
    std::vector<Move> after;
    {
        search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        for (std::size_t i = 0; i < before_count; ++i) {
            const Move move = picker.next_move(false);
            if (move == Move::none()) break;
            before.push_back(move);
        }
        after = drain(picker, true);
    }
    EXPECT_EQ(env.arena().mark(), std::size_t{0});

    std::vector<Move> total = before;
    total.insert(total.end(), after.begin(), after.end());
    const std::vector<std::uint16_t> total_sorted = raw_sorted(total);
    EXPECT_FALSE(has_duplicates(total_sorted)) << describe(pos, tt);

    const std::vector<std::uint16_t> allowed = expected_set(all_reference, tt_ok ? tt : Move::none());
    for (const std::uint16_t raw : total_sorted) {
        EXPECT_TRUE(std::binary_search(allowed.begin(), allowed.end(), raw))
            << "unexpected move " << move_to_uci(Move::from_raw(raw), true) << "; "
            << describe(pos, tt);
    }

    for (const Move move : after) {
        EXPECT_TRUE(search::is_noisy(pos, move))
            << "quiet move " << move_to_uci(move, true) << " after skip_quiets; "
            << describe(pos, tt);
    }

    for (const Move move : noisy_reference) {
        if (!search::is_noisy(pos, move)) continue;
        EXPECT_TRUE(std::binary_search(total_sorted.begin(), total_sorted.end(), move.raw()))
            << "noisy move " << move_to_uci(move, true) << " lost; " << describe(pos, tt);
    }
    if (tt_ok && search::is_noisy(pos, tt)) {
        EXPECT_TRUE(std::binary_search(total_sorted.begin(), total_sorted.end(), tt.raw()))
            << "noisy TT move lost; " << describe(pos, tt);
    }
}

void verify_position(PickerEnv& env, const Position& pos, std::mt19937_64& rng, Move foreign) {
    const MoveList all = generated(pos, GenStage::All);
    std::vector<Move> candidates = {Move::none(), Move::null(), foreign};
    for (int i = 0; i < 2 && !all.empty(); ++i) {
        candidates.push_back(all[static_cast<std::size_t>(rng() % all.size())]);
    }
    candidates.push_back(Move::from_raw(static_cast<std::uint16_t>(rng())));

    for (const Move tt : candidates) {
        const int ply = static_cast<int>(rng() % 6U);
        verify_main(env, pos, tt, ply);
        verify_quiescence(env, pos, tt);
        verify_skip_from_start(env, pos, tt, ply);
        verify_skip_midway(env, pos, tt, ply, static_cast<std::size_t>(rng() % 6U));
        if (!pos.in_check()) {
            verify_probcut(env, pos, tt,
                           kThresholds[static_cast<std::size_t>(rng() % kThresholds.size())]);
        }
    }
}

// ---- Tests -------------------------------------------------------------------------------------

TEST(SearchMovePickerTest, CorpusCoversCheckPromotionsAndEnPassant) {
    std::size_t in_check = 0;
    std::size_t with_ep = 0;
    std::size_t with_promotion = 0;
    for (const Position& pos : corpus()) {
        if (pos.in_check()) ++in_check;
        if (pos.en_passant_square() != kNoSquare) ++with_ep;
        const MoveList moves = legal_moves(pos);
        for (const Move move : moves) {
            if (move.is_promotion()) {
                ++with_promotion;
                break;
            }
        }
    }
    EXPECT_GT(corpus().size(), 3000U);
    EXPECT_GT(in_check, 100U);
    EXPECT_GT(with_ep, 0U);
    EXPECT_GT(with_promotion, 0U);
}

TEST(SearchMovePickerTest, AllModesAgreeWithTheMoveGeneratorOnTheCorpus) {
    PickerEnv env;
    std::mt19937_64 rng(0x7069636b65727465ULL);
    Move foreign = Move::none();
    for (const Position& pos : corpus()) {
        verify_position(env, pos, rng, foreign);
        if (HasFailure()) return;
        const MoveList all = generated(pos, GenStage::All);
        if (!all.empty()) foreign = all[0];
    }
}

TEST(SearchMovePickerTest, StockfishOrderingExtrasAreAddedToTheQuietScoreWhenSwitchedOn) {
    const ParamGuard pawn_guard("sf_pawn_history");
    const ParamGuard low_guard("sf_low_ply_history");
    ParamGuard::set("sf_pawn_history", 1);
    ParamGuard::set("sf_low_ply_history", 1);
    PickerEnv env;
    std::mt19937_64 rng(0x65787472617321ULL);
    std::size_t checked = 0;
    const std::vector<Position>& positions = corpus();
    for (std::size_t i = 0; i < positions.size(); i += 11) {
        const Position& pos = positions[i];
        const int ply = static_cast<int>(rng() % 6U);
        verify_main(env, pos, Move::none(), ply);
        ++checked;
        if (HasFailure()) return;
    }
    EXPECT_GT(checked, 100U);
}

TEST(SearchMovePickerTest, OrderingSwitchesAreOffByDefault) {
    EXPECT_EQ(search::params().o2o_mp_to_danger, 0);
    EXPECT_EQ(search::params().o2o_mp_attack, 0);
    EXPECT_EQ(search::params().o2o_hist_sign_floor, 0);
}

// The o2o_ ordering terms, each switch alone and both together, against the model above.
TEST(SearchMovePickerTest, ThreatOrderingTermsAreAddedToTheQuietScoreWhenSwitchedOn) {
    const ParamGuard danger_guard("o2o_mp_to_danger");
    const ParamGuard attack_guard("o2o_mp_attack");
    PickerEnv env;
    const std::vector<Position>& positions = corpus();
    for (const auto& [danger, attack] : {std::pair{1, 0}, std::pair{0, 1}, std::pair{1, 1}}) {
        ParamGuard::set("o2o_mp_to_danger", danger);
        ParamGuard::set("o2o_mp_attack", attack);
        std::mt19937_64 rng(0x6f326f74687265ULL);
        std::size_t checked = 0;
        for (std::size_t i = 0; i < positions.size(); i += 7) {
            const int ply = static_cast<int>(rng() % 6U);
            verify_main(env, positions[i], Move::none(), ply);
            ++checked;
            if (HasFailure()) return;
        }
        EXPECT_GT(checked, 100U);
    }
}

// A quiet move into a pawn's attack loses its place with o2o_mp_to_danger, and a quiet move that
// attacks a queen from a safe square gains with o2o_mp_attack, in a position with all-zero
// histories (so only these terms order the quiets).
TEST(SearchMovePickerTest, ThreatOrderingTermsMoveTheExpectedQuiets) {
    const ParamGuard danger_guard("o2o_mp_to_danger");
    const ParamGuard attack_guard("o2o_mp_attack");
    PickerEnv env(false);
    // White Ke1, Ra1, Nc3; black Ke8, pawn e6 (it attacks d5 and f5), queen h5. No captures.
    // Nc3-d5 walks into the pawn's attack. Ra1-a5 attacks the queen along the fifth rank from a
    // square no black pawn or minor attacks. Ra1-a8 is the only checking quiet.
    const Position pos = parse_or_throw("4k3/8/4p3/7q/8/2N5/8/R3K3 w - - 0 1");
    const Move into_pawn = Move::make_normal(18, 35);    // c3-d5
    const Move rook_attack = Move::make_normal(0, 32);   // a1-a5
    const auto position_of = [&](Move wanted) {
        search::MovePicker picker(pos, env.arena(), Move::none(), 2, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        const std::vector<Move> moves = drain(picker, false);
        const auto it = std::find(moves.begin(), moves.end(), wanted);
        return it == moves.end() ? -1 : static_cast<int>(it - moves.begin());
    };
    const int quiets = static_cast<int>(generated(pos, GenStage::Quiet).size());
    ASSERT_GE(position_of(into_pawn), 0);
    ASSERT_GE(position_of(rook_attack), 0);

    // With every term off, every quiet but the check scores 0; with o2o_mp_to_danger the knight
    // move into the pawn's attack sorts after all of them.
    ParamGuard::set("o2o_mp_to_danger", 1);
    EXPECT_EQ(position_of(into_pawn), quiets - 1);
    ParamGuard::set("o2o_mp_to_danger", 0);

    // With o2o_mp_attack the rook move that attacks the queen comes right after the check
    // (mp_check_bonus is above o2o_mp_attack_value).
    ParamGuard::set("o2o_mp_attack", 1);
    ASSERT_GT(search::params().mp_check_bonus, search::params().o2o_mp_attack_value);
    EXPECT_EQ(position_of(rook_attack), 1);
}

TEST(SearchMovePickerTest, ThreatsOverloadGivesExactlyTheSameMoves) {
    const ParamGuard danger_guard("o2o_mp_to_danger");
    const ParamGuard attack_guard("o2o_mp_attack");
    PickerEnv env;
    std::mt19937_64 rng(0x6c6573736572ULL);
    const std::vector<Position>& positions = corpus();
    for (const int on : {0, 1}) {
        ParamGuard::set("o2o_mp_to_danger", on);
        ParamGuard::set("o2o_mp_attack", on);
        for (std::size_t i = 0; i < positions.size(); i += 3) {
            const Position& pos = positions[i];
            const search::Threats full = search::compute_threats(pos, opposite(pos.side_to_move()));
            const MoveList all = generated(pos, GenStage::All);
            const Move tt = all.empty() ? Move::none() : all[static_cast<std::size_t>(rng() % all.size())];
            const int ply = static_cast<int>(rng() % 6U);
            const std::uint64_t pawn = search::pawn_key(pos);
            Drained plain;
            Drained with_classes;
            {
                search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                          pawn, full.all);
                plain = drain_staged(picker, false);
            }
            {
                search::MovePicker picker(pos, env.arena(), tt, ply, env.history(), env.cont(),
                                          pawn, full);
                with_classes = drain_staged(picker, false);
            }
            EXPECT_TRUE(plain.moves == with_classes.moves) << "main; " << describe(pos, tt);
            EXPECT_TRUE(plain.stages == with_classes.stages) << "main; " << describe(pos, tt);
            {
                search::MovePicker picker(pos, env.arena(), tt, env.history(), env.cont(), pawn,
                                          full.all);
                plain = drain_staged(picker, false);
            }
            {
                search::MovePicker picker(pos, env.arena(), tt, env.history(), env.cont(), pawn,
                                          full);
                with_classes = drain_staged(picker, false);
            }
            EXPECT_TRUE(plain.moves == with_classes.moves) << "qs; " << describe(pos, tt);
            EXPECT_TRUE(plain.stages == with_classes.stages) << "qs; " << describe(pos, tt);
            EXPECT_EQ(env.arena().mark(), std::size_t{0});
            if (HasFailure()) return;
        }
    }
}

// o2o_hist_sign_floor: off, the six formulas are returned as written (negative at depth 1 with
// many tried moves); on, they are floored at 0 and positive values are unchanged.
TEST(SearchHistoryFormulaTest, SignFloorSwitchFloorsOnlyNegativeValues) {
    const ParamGuard guard("o2o_hist_sign_floor");
    // The first five are negative with the defaults, the others positive.
    constexpr std::size_t kNegative = 5;
    const auto values = [] {
        return std::vector<int>{search::noisy_bonus(1, true),   search::noisy_malus(1, 40),
                                search::quiet_malus(1, 30),     search::cont_bonus(1, true),
                                search::cont_malus(1, 30),      search::quiet_bonus(1, true),
                                search::noisy_bonus(12, false), search::noisy_malus(12, 2),
                                search::quiet_bonus(12, false), search::quiet_malus(12, 2),
                                search::cont_bonus(12, false),  search::cont_malus(12, 2)};
    };
    const std::vector<int> off = values();
    for (std::size_t i = 0; i < kNegative; ++i) EXPECT_LT(off[i], 0) << i;
    for (std::size_t i = kNegative; i < off.size(); ++i) EXPECT_GT(off[i], 0) << i;

    ParamGuard::set("o2o_hist_sign_floor", 1);
    const std::vector<int> on = values();
    for (std::size_t i = 0; i < kNegative; ++i) EXPECT_EQ(on[i], 0) << i;
    for (std::size_t i = kNegative; i < on.size(); ++i) EXPECT_EQ(on[i], off[i]) << i;
}

TEST(SearchMovePickerTest, MainPickerReturnsEveryMoveOnceInKnownPositions) {
    PickerEnv env;
    const std::vector<std::string> fens = {
        std::string{kStartFen},
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/P6k/8/8/8/8/8/K7 w - - 0 1",
        "4k3/8/8/8/7b/8/4r3/4K3 w - - 0 1",
    };
    for (const std::string& fen : fens) {
        const Position pos = parse_or_throw(fen);
        verify_main(env, pos, Move::none(), 1);
        const MoveList all = generated(pos, pos.in_check() ? GenStage::Evasions : GenStage::All);
        ASSERT_FALSE(all.empty());
        for (const Move tt : all) verify_main(env, pos, tt, 1);
    }
}

TEST(SearchMovePickerTest, TtMoveIsNeverReturnedTwiceInAnyStage) {
    PickerEnv env;
    const Position pos = parse_or_throw(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    const MoveList all = generated(pos, GenStage::All);
    for (const Move tt : all) {
        verify_main(env, pos, tt, 2);
        verify_quiescence(env, pos, tt);
    }
}

TEST(SearchMovePickerTest, EveryRawTtMoveIsValidatedBeforeItIsReturned) {
    PickerEnv env;
    const std::vector<std::string> fens = {
        std::string{kStartFen},
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/3k4/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "4k3/8/8/8/1b6/8/8/R3K2R w KQ - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "1n2k3/2P5/8/8/8/8/8/K7 w - - 0 1",
        "5k2/8/8/8/8/8/8/R5KR w HA - 0 1",
    };
    for (const std::string& fen : fens) {
        const Position pos = parse_or_throw(fen);
        const Bitboard threats = threats_of(pos);
        for (std::uint32_t raw = 0; raw <= 0xFFFFU; ++raw) {
            const Move tt = Move::from_raw(static_cast<std::uint16_t>(raw));
            const bool valid = tt != Move::none() && is_pseudo_legal(pos, tt);
            search::MovePicker picker(pos, env.arena(), tt, 0, env.history(), env.cont(),
                                      search::pawn_key(pos), threats);
            const Move first = picker.next_move();
            if (valid) {
                EXPECT_TRUE(first == tt) << "valid TT move not first; " << describe(pos, tt);
                EXPECT_TRUE(picker.stage() == Stage::TtMove) << describe(pos, tt);
            } else {
                EXPECT_TRUE(first != tt || tt == Move::none())
                    << "invalid TT move returned; " << describe(pos, tt);
                EXPECT_TRUE(first == Move::none() || is_pseudo_legal(pos, first))
                    << "non-pseudo-legal move returned; " << describe(pos, tt);
            }
            if (HasFailure()) return;
        }
    }
}

TEST(SearchMovePickerTest, PseudoLegalValidationMatchesTheGeneratorWhenNotInCheck) {
    // The TT move check (is_pseudo_legal) and the generator must accept exactly the same moves,
    // otherwise a hash collision could smuggle a move the generator would never produce.
    const std::vector<std::string> fens = {
        std::string{kStartFen},
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/3k4/8/3Pp3/8/8/8/4K3 w - e6 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "1n2k3/2P5/8/8/8/8/8/K7 w - - 0 1",
        "7k/8/8/8/8/8/p7/K1N5 b - - 0 1",
        "5k2/8/8/8/8/8/8/R5KR w HA - 0 1",
        "n7/RP5k/8/8/8/8/8/K7 w - - 0 1",
    };
    for (const std::string& fen : fens) {
        const Position pos = parse_or_throw(fen);
        ASSERT_FALSE(pos.in_check()) << fen;
        const std::vector<std::uint16_t> list = expected_set(generated(pos, GenStage::All), Move::none());
        for (std::uint32_t raw = 1; raw <= 0xFFFFU; ++raw) {
            const Move move = Move::from_raw(static_cast<std::uint16_t>(raw));
            const bool generated_move =
                std::binary_search(list.begin(), list.end(), static_cast<std::uint16_t>(raw));
            EXPECT_EQ(is_pseudo_legal(pos, move), generated_move)
                << fen << " raw " << raw << " " << move_to_uci(move, true);
            if (HasFailure()) return;
        }
    }
}

TEST(SearchMovePickerTest, NestedPickersShareTheArenaInLifoOrder) {
    PickerEnv env;
    std::size_t checked = 0;
    const std::vector<Position>& positions = corpus();
    for (std::size_t i = 0; i < positions.size(); i += 7) {
        const Position& pos = positions[i];
        const std::uint64_t pawns = search::pawn_key(pos);
        const Bitboard threats = threats_of(pos);

        std::vector<Move> plain;
        {
            search::MovePicker picker(pos, env.arena(), Move::none(), 1, env.history(), env.cont(),
                                      pawns, threats);
            plain = drain(picker, false);
        }
        ASSERT_EQ(env.arena().mark(), std::size_t{0});

        std::vector<Move> nested;
        std::vector<Move> inner_result;
        {
            search::MovePicker outer(pos, env.arena(), Move::none(), 1, env.history(), env.cont(),
                                     pawns, threats);
            for (int taken = 0; taken < 2; ++taken) {
                const Move move = outer.next_move();
                if (move == Move::none()) break;
                nested.push_back(move);
            }
            const std::size_t mark_before_inner = env.arena().mark();
            {
                search::MovePicker inner(pos, env.arena(), Move::none(), 1, env.history(),
                                         env.cont(), pawns, threats);
                inner_result = drain(inner, false);
            }
            EXPECT_EQ(env.arena().mark(), mark_before_inner) << "inner picker leaked arena space";
            const std::vector<Move> rest = drain(outer, false);
            nested.insert(nested.end(), rest.begin(), rest.end());
        }
        EXPECT_EQ(env.arena().mark(), std::size_t{0});
        EXPECT_TRUE(nested == plain) << "nesting changed the outer picker's result; "
                                     << pos.fen(true);
        EXPECT_TRUE(inner_result == plain) << pos.fen(true);
        ++checked;
        if (HasFailure()) return;
    }
    EXPECT_GT(checked, 100U);
}

TEST(SearchMovePickerTest, QuiescenceReturnsOnlyNoisyMovesAndNoQuiets) {
    PickerEnv env;
    const Position pos = parse_or_throw(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    ASSERT_FALSE(pos.in_check());
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, false);
    }
    ASSERT_FALSE(got.empty());
    for (const Move move : got) EXPECT_TRUE(search::is_noisy(pos, move)) << move_to_uci(move, true);
    // Kiwipete has eight captures for White: all must be present.
    std::size_t captures = 0;
    for (const Move move : got) {
        if (search::is_capture(pos, move)) ++captures;
    }
    EXPECT_EQ(captures, 8U);
}

TEST(SearchMovePickerTest, QuiescenceDoesNotFilterLosingCapturesBySee) {
    // White queen d1 can take the defended pawn d5 (SEE -1133); the quiescence picker still
    // returns it (the search applies its own SEE rules), the main picker files it under bad noisy.
    PickerEnv env;
    const Position pos = parse_or_throw("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
    const Move losing = parse_uci_move(pos, "d1d5", false).value();
    ASSERT_FALSE(see_at_least(pos, losing, 0));
    const Bitboard threats = threats_of(pos);
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), env.history(), env.cont(),
                                  search::pawn_key(pos), threats);
        const std::vector<Move> got = drain(picker, false);
        EXPECT_TRUE(std::find(got.begin(), got.end(), losing) != got.end());
    }
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), 0, env.history(), env.cont(),
                                  search::pawn_key(pos), threats);
        const Drained got = drain_staged(picker, false);
        bool found = false;
        for (std::size_t i = 0; i < got.moves.size(); ++i) {
            if (got.moves[i] != losing) continue;
            found = true;
            EXPECT_TRUE(got.stages[i] == Stage::BadNoisy);
        }
        EXPECT_TRUE(found);
        // It is the last noisy move and every quiet move comes before it.
        ASSERT_FALSE(got.moves.empty());
        EXPECT_TRUE(got.moves.back() == losing);
    }
}

TEST(SearchMovePickerTest, UnderpromotionPushesComeAfterTheBadNoisyMoves) {
    PickerEnv env;
    const Position pos = parse_or_throw("8/P6k/8/8/8/8/8/K7 w - - 0 1");
    ASSERT_FALSE(pos.in_check());
    Drained got;
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), 0, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain_staged(picker, false);
    }
    ASSERT_GE(got.moves.size(), std::size_t{4});
    // The queen push is a good noisy move and comes first; the three underpromotions come last,
    // after every quiet king move, and are reported as BadNoisy.
    EXPECT_TRUE(got.moves.front() == parse_uci_move(pos, "a7a8q", false).value());
    EXPECT_TRUE(got.stages.front() == Stage::GoodNoisy);
    std::size_t under = 0;
    for (std::size_t i = got.moves.size() - 3; i < got.moves.size(); ++i) {
        EXPECT_TRUE(is_underpromotion_push(pos, got.moves[i])) << move_to_uci(got.moves[i], true);
        EXPECT_TRUE(got.stages[i] == Stage::BadNoisy);
        ++under;
    }
    EXPECT_EQ(under, 3U);
    for (std::size_t i = 1; i + 3 < got.moves.size(); ++i) {
        EXPECT_TRUE(got.stages[i] == Stage::Quiet) << move_to_uci(got.moves[i], true);
    }
}

TEST(SearchMovePickerTest, SkipQuiletsDropsQuietsButKeepsBadNoisyMoves) {
    PickerEnv env;
    const Position pos = parse_or_throw("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
    const Move losing = parse_uci_move(pos, "d1d5", false).value();
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), 0, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, true);
    }
    ASSERT_EQ(got.size(), std::size_t{1});
    EXPECT_TRUE(got.front() == losing);
}

TEST(SearchMovePickerTest, NoisyScoreOrdersByVictimBeforeHistory) {
    // Pawn d4 can take a queen on e5 or a pawn on c5. With all histories zero the score is just
    // mp_victim_mul * victim value, so the queen capture (1242) is scored far above the pawn
    // capture (109). The queen capture passes its SEE test (the queen is undefended) and comes out
    // first; the pawn capture is recaptured by the queen along the fifth rank (SEE 0 < 109 -
    // 1744 / mp_noisy_see_div), so it is a bad noisy move and comes after every quiet move.
    PickerEnv env(false);
    const Position pos = parse_or_throw("4k3/8/8/2p1q3/3P4/8/8/3K4 w - - 0 1");
    ASSERT_FALSE(pos.in_check());
    const Move take_queen = parse_uci_move(pos, "d4e5", false).value();
    const Move take_pawn = parse_uci_move(pos, "d4c5", false).value();
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), 0, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, false);
    }
    ASSERT_GE(got.size(), std::size_t{2});
    const Bitboard threats = threats_of(pos);
    EXPECT_EQ(noisy_score(env, pos, take_queen, threats),
              search::params().mp_victim_mul * search::piece_value(PieceType::Queen));
    EXPECT_EQ(noisy_score(env, pos, take_pawn, threats),
              search::params().mp_victim_mul * search::piece_value(PieceType::Pawn));
    EXPECT_TRUE(got[0] == take_queen);
    EXPECT_TRUE(see_at_least(pos, take_queen, 0));
    EXPECT_FALSE(see_at_least(pos, take_pawn, 1));
    EXPECT_TRUE(got.back() == take_pawn);
}

TEST(SearchMovePickerTest, ProbCutKeepsOnlyCapturesAboveTheThreshold) {
    PickerEnv env;
    const Position pos = parse_or_throw(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    const MoveList noisy = generated(pos, GenStage::Noisy);
    ASSERT_FALSE(noisy.empty());
    std::vector<std::size_t> sizes;
    for (const int threshold : {-2000, -300, 0, 1, 100, 200, 400, 1000, 5000}) {
        std::vector<Move> got;
        {
            search::MovePicker picker(pos, env.arena(), Move::none(), threshold, env.history(),
                                      threats_of(pos));
            got = drain(picker, false);
        }
        std::size_t expected = 0;
        for (const Move move : noisy) {
            if (see_at_least(pos, move, threshold)) ++expected;
        }
        EXPECT_EQ(got.size(), expected) << "threshold " << threshold;
        for (const Move move : got) EXPECT_TRUE(see_at_least(pos, move, threshold));
        sizes.push_back(got.size());
    }
    EXPECT_EQ(sizes.front(), noisy.size());
    EXPECT_EQ(sizes.back(), 0U);
    EXPECT_TRUE(std::is_sorted(sizes.begin(), sizes.end(), std::greater<std::size_t>()));
    EXPECT_GT(sizes.front(), sizes[4]) << "the threshold never filtered anything";
}

TEST(SearchMovePickerTest, ProbCutThresholdUsesTheNewPieceValues) {
    // Pawn d4 takes a knight on e5: SEE = 403 (search/types.h piece values, undefended knight).
    PickerEnv env;
    const Position pos = parse_or_throw("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1");
    const Move capture = parse_uci_move(pos, "d4e5", false).value();
    for (const auto& [threshold, expected_count] :
         {std::pair<int, std::size_t>{403, 1}, std::pair<int, std::size_t>{404, 0}}) {
        std::vector<Move> got;
        {
            search::MovePicker picker(pos, env.arena(), Move::none(), threshold, env.history(),
                                      threats_of(pos));
            got = drain(picker, false);
        }
        ASSERT_EQ(got.size(), expected_count) << "threshold " << threshold;
        if (expected_count == 1) { EXPECT_TRUE(got.front() == capture); }
    }
}

TEST(SearchMovePickerTest, ProbCutRejectsQuietAndLosingTtMoves) {
    PickerEnv env;
    const Position pos = parse_or_throw(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    const Move quiet = parse_uci_move(pos, "a2a3", false).value();
    verify_probcut(env, pos, quiet, 0);
    verify_probcut(env, pos, quiet, -2000);

    const MoveList noisy = generated(pos, GenStage::Noisy);
    for (const Move capture : noisy) {
        verify_probcut(env, pos, capture, 0);
        verify_probcut(env, pos, capture, 100000);
    }
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), noisy[0], 100000, env.history(),
                                  threats_of(pos));
        got = drain(picker, false);
    }
    EXPECT_TRUE(got.empty());
}

TEST(SearchMovePickerTest, InCheckMainPickerReturnsOnlyEvasions) {
    PickerEnv env;
    const Position pos = parse_or_throw("4k3/8/8/8/7b/8/4r3/4K3 w - - 0 1");
    ASSERT_TRUE(pos.in_check());
    std::vector<Move> got;
    {
        search::MovePicker picker(pos, env.arena(), Move::none(), 0, env.history(), env.cont(),
                                  search::pawn_key(pos), threats_of(pos));
        got = drain(picker, false);
    }
    const MoveList evasions = generated(pos, GenStage::Evasions);
    EXPECT_EQ(raw_sorted(got), expected_set(evasions, Move::none()));
    // Double check: only king moves.
    for (const Move move : got) EXPECT_TRUE(pos.piece_at(move.from()).type == PieceType::King);
}

}  // namespace
}  // namespace mm::test
