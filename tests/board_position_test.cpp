// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"
#include "fixture_loader.h"

namespace mm::test {
namespace {

Bitboard reference_pinned(const Position& pos) {
    const Color us = pos.side_to_move();
    const Color them = opposite(us);
    const Square ksq = pos.king_square(us);
    const Bitboard occ = pos.occupancy();
    const Bitboard ours = pos.occupancy(us);
    const Bitboard queens = pos.pieces(them, PieceType::Queen);
    const Bitboard orthogonal = pos.pieces(them, PieceType::Rook) | queens;
    const Bitboard diagonal = pos.pieces(them, PieceType::Bishop) | queens;

    Bitboard snipers =
        (attacks::rook(ksq, 0) & orthogonal) | (attacks::bishop(ksq, 0) & diagonal);
    Bitboard pinned = 0;
    while (snipers != 0) {
        const auto sniper = static_cast<Square>(std::countr_zero(snipers));
        snipers &= snipers - 1;
        const Bitboard blockers = attacks::between(ksq, sniper) & occ;
        if (blockers != 0 && (blockers & (blockers - 1)) == 0 && (blockers & ours) != 0) {
            pinned |= blockers;
        }
    }
    return pinned;
}

void walk_make_unmake(Position& pos, int depth, bool shredder) {
    ASSERT_EQ(pos.key(), pos.recompute_key());
    const Color us = pos.side_to_move();
    ASSERT_EQ(pos.checkers(), attackers_to(pos, pos.king_square(us), opposite(us)));
    ASSERT_EQ(pos.pinned(), reference_pinned(pos));

    if (depth == 0) return;

    const Position saved = pos;
    const std::string saved_fen = pos.fen(shredder);
    const MoveList moves = legal_moves(pos);
    for (const Move move : moves) {
        pos.make_move(move);
        walk_make_unmake(pos, depth - 1, shredder);
        pos.unmake_move(move);
        ASSERT_EQ(pos, saved);
        ASSERT_EQ(pos.fen(shredder), saved_fen);
    }
}

TEST(BoardPositionTest, FenRoundTripFixtures) {
    for (const auto& entry : load_perft_fixture("perft_standard.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed) << entry.fen << ": " << parsed.error();
        EXPECT_EQ(parsed.value().fen(false), entry.fen);
    }
    for (const auto& entry : load_perft_fixture("perft_chess960.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed) << entry.fen << ": " << parsed.error();
        EXPECT_EQ(parsed.value().fen(true), entry.fen);
    }
}

TEST(BoardPositionTest, EnPassantNormalisation) {
    // Non-capturable EP square is normalised to '-'.
    auto non_cap =
        Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    ASSERT_TRUE(non_cap);
    EXPECT_EQ(non_cap.value().en_passant_square(), kNoSquare);
    EXPECT_EQ(non_cap.value().fen(false),
              "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

    // Capturable EP square is preserved.
    auto cap =
        Position::from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
    ASSERT_TRUE(cap);
    EXPECT_EQ(cap.value().en_passant_square(), square(3, 5));
    EXPECT_EQ(cap.value().fen(false),
              "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
}

TEST(BoardPositionTest, RejectsIllegalFens) {
    const std::vector<std::string> bad_fens = {
        // 1. 7 ranks
        "rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        // 2. 9 files in a rank
        "rnbqkbnrr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        // 3. two white kings
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKKNR w KQkq - 0 1",
        // 4. no black king
        "rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1",
        // 5. pawn on rank 1
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPP1/RNBQKBNP w KQkq - 0 1",
        // 6. invalid active side 'x'
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
        // 7. castling K without h-rook
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w KQkq - 0 1",
        // 8. bad EP square rank
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e4 0 1",
        // 9. EP inconsistent with double push (no black pawn on d5)
        "rnbqkbnr/ppp1pppp/8/4P3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
        // 10. non-moving king in check
        "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
        // 11. 7 fields
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra",
        // 12. non-numeric halfmove counter
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - abc 1",
        // 13. counter > 1,000,000
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 1000001 1",
        // 14. 5 fields (neither 4-field EPD nor 6-field FEN)
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0",
    };

    for (const auto& fen : bad_fens) {
        auto parsed = Position::from_fen(fen);
        EXPECT_FALSE(parsed) << "Expected rejection for FEN: " << fen;
        if (!parsed) {
            EXPECT_FALSE(parsed.error().empty()) << "Empty error for FEN: " << fen;
        }
    }
}

TEST(BoardPositionTest, AcceptsFourFieldEpdFens) {
    auto start = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -");
    ASSERT_TRUE(start) << start.error();
    EXPECT_EQ(start.value().halfmove_clock(), 0);
    EXPECT_EQ(start.value().fullmove_number(), 1);
    EXPECT_EQ(start.value().fen(false), kStartFen);

    auto kiwipete = Position::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -");
    ASSERT_TRUE(kiwipete) << kiwipete.error();
    EXPECT_EQ(kiwipete.value().halfmove_clock(), 0);
    EXPECT_EQ(kiwipete.value().fullmove_number(), 1);
    EXPECT_EQ(kiwipete.value().fen(false),
              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

    auto ep = Position::from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6");
    ASSERT_TRUE(ep) << ep.error();
    EXPECT_EQ(ep.value().en_passant_square(), square(3, 5));
    EXPECT_EQ(ep.value().halfmove_clock(), 0);
    EXPECT_EQ(ep.value().fullmove_number(), 1);
}

TEST(BoardPositionTest, MakeUnmakeConsistencyDepth3) {
    for (const auto& entry : load_perft_fixture("perft_standard.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        walk_make_unmake(parsed.value(), 3, false);
    }
    for (const auto& entry : load_perft_fixture("perft_chess960.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        walk_make_unmake(parsed.value(), 3, true);
    }
}

TEST(BoardPositionTest, NullMoveConsistency) {
    auto parsed =
        Position::from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
    ASSERT_TRUE(parsed);
    Position pos = std::move(parsed.value());
    const Position saved = pos;

    ASSERT_EQ(pos.en_passant_square(), square(3, 5));
    pos.make_null_move();
    EXPECT_EQ(pos.side_to_move(), Color::Black);
    EXPECT_EQ(pos.en_passant_square(), kNoSquare);
    EXPECT_EQ(pos.halfmove_clock(), 1);
    EXPECT_EQ(pos.key(), pos.recompute_key());
    EXPECT_EQ(pos.checkers(), attackers_to(pos, pos.king_square(Color::Black), Color::White));
    EXPECT_EQ(pos.pinned(), reference_pinned(pos));

    pos.unmake_null_move();
    EXPECT_EQ(pos, saved);
    EXPECT_EQ(pos.key(), pos.recompute_key());
}

TEST(BoardPositionTest, RepetitionDetection) {
    auto parsed = Position::from_fen(kStartFen);
    ASSERT_TRUE(parsed);
    Position pos = std::move(parsed.value());

    const auto play = [&](std::string_view uci) {
        auto move = parse_uci_move(pos, uci, false);
        ASSERT_TRUE(move) << uci << ": " << move.error();
        pos.make_move(move.value());
    };

    play("g1f3");
    play("g8f6");
    play("f3g1");
    play("f6g8");
    EXPECT_TRUE(pos.is_repetition(2));
    EXPECT_FALSE(pos.is_repetition(3));

    play("g1f3");
    play("g8f6");
    play("f3g1");
    play("f6g8");
    EXPECT_TRUE(pos.is_repetition(3));

    // A pawn move resets halfmove clock and clears prior repetition history.
    play("e2e4");
    EXPECT_FALSE(pos.is_repetition(2));
}

TEST(BoardPositionTest, TrimHistoryKeepsRepetitionAnswers) {
    auto parsed = Position::from_fen(kStartFen);
    ASSERT_TRUE(parsed);
    Position full = parsed.value();
    Position trimmed = parsed.value();

    const std::vector<std::string_view> moves = {"e2e4", "e7e5", "g1f3", "b8c6", "f3g1", "c6b8",
                                                 "g1f3", "b8c6", "f3g1", "c6b8", "d2d4", "e5d4",
                                                 "g1f3", "g8f6", "f3g1", "f6g8", "g1f3"};
    for (const std::string_view uci : moves) {
        auto move = parse_uci_move(full, uci, false);
        ASSERT_TRUE(move) << uci << ": " << move.error();
        full.make_move(move.value());
        trimmed.make_move(move.value());
        trimmed.trim_history();

        EXPECT_EQ(trimmed.key(), full.key()) << uci;
        EXPECT_TRUE(trimmed == full) << uci;
        EXPECT_EQ(trimmed.state_history().size(),
                  std::min(full.state_history().size(),
                           static_cast<std::size_t>(full.halfmove_clock()) + 1))
            << uci;
        for (int occurrences = 2; occurrences <= 3; ++occurrences) {
            EXPECT_EQ(trimmed.is_repetition(occurrences), full.is_repetition(occurrences)) << uci;
        }
        const auto full_history = full.state_history();
        const auto kept = trimmed.state_history();
        for (std::size_t back = 0; back < kept.size(); ++back) {
            const StateRecord& kept_record = kept[kept.size() - 1 - back];
            const StateRecord& full_record = full_history[full_history.size() - 1 - back];
            EXPECT_TRUE(kept_record == full_record) << uci;
        }
    }
}

TEST(BoardPositionTest, InsufficientMaterial) {
    const auto check = [](std::string_view fen, bool expected) {
        auto parsed = Position::from_fen(fen);
        ASSERT_TRUE(parsed) << fen;
        EXPECT_EQ(parsed.value().insufficient_material(), expected) << fen;
    };

    check("4k3/8/8/8/8/8/8/4K3 w - - 0 1", true);
    check("4k3/8/8/8/8/8/3N4/4K3 w - - 0 1", true);
    check("4k3/8/8/8/8/8/3B4/4K3 w - - 0 1", true);
    // Two bishops on the same square color (c1 dark, a3 dark -> light mask check).
    check("4k3/8/8/8/8/b7/8/2B1K3 w - - 0 1", true);
    // Bishops on opposite colors.
    check("4k3/8/8/8/8/1b6/8/2B1K3 w - - 0 1", false);
    // Two knights.
    check("4k3/8/8/8/8/8/2NN4/4K3 w - - 0 1", false);
    // Pawn present.
    check("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false);
    // Rook present.
    check("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", false);
}

// The empty-board ray tables behind the check and pin computation equal the slider lookups.
TEST(BoardPositionTest, RayTablesEqualEmptyBoardSliderAttacks) {
    for (Square at = 0; at < 64; ++at) {
        EXPECT_EQ(attacks::rook_rays(at), attacks::rook(at, 0)) << int{at};
        EXPECT_EQ(attacks::bishop_rays(at), attacks::bishop(at, 0)) << int{at};
    }
}

// A FEN may give a fifty-move clock up to 1,000,000. trim_history still bounds the history, so
// a long move list after such a FEN neither overflows the fixed-capacity history nor leaves too
// little room for a search on top.
TEST(BoardPositionTest, TrimHistoryIsBoundedWithAHugeClock) {
    auto parsed = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 999999 1");
    ASSERT_TRUE(parsed) << parsed.error();
    Position pos = parsed.value();

    // Rook a1-a2-a1 and king e8-d8-e8: 1,600 reversible plies, more than the capacity.
    const Move cycle[4] = {Move::make_normal(square(0, 0), square(0, 1)),
                           Move::make_normal(square(4, 7), square(3, 7)),
                           Move::make_normal(square(0, 1), square(0, 0)),
                           Move::make_normal(square(3, 7), square(4, 7))};
    for (int ply = 0; ply < 1600; ++ply) {
        const Move move = cycle[ply % 4];
        ASSERT_TRUE(is_pseudo_legal(pos, move) && is_legal(pos, move)) << ply;
        pos.make_move(move);
        pos.trim_history();
        ASSERT_LE(pos.state_history().size(),
                  static_cast<std::size_t>(Position::kMaxTrimmedLookback) + 1)
            << ply;
    }
    EXPECT_EQ(pos.state_history().size(),
              static_cast<std::size_t>(Position::kMaxTrimmedLookback) + 1);
    EXPECT_EQ(pos.halfmove_clock(), 999999 + 1600);
    EXPECT_TRUE(pos.is_repetition(3));
    EXPECT_EQ(pos.key(), pos.recompute_key());
}

}  // namespace
}  // namespace mm::test
