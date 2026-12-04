// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "fixture_loader.h"

namespace mm::test {
namespace {

std::vector<std::uint16_t> sorted_raw(const MoveList& list) {
    std::vector<std::uint16_t> out;
    out.reserve(list.size());
    for (const Move move : list) out.push_back(move.raw());
    std::sort(out.begin(), out.end());
    return out;
}

void verify_stages(const Position& pos) {
    MoveList all;
    generate(pos, GenStage::All, all);

    if (!pos.in_check()) {
        MoveList noisy;
        MoveList quiet;
        generate(pos, GenStage::Noisy, noisy);
        generate(pos, GenStage::Quiet, quiet);

        for (const Move move : noisy) {
            const bool is_capture =
                move.kind() == MoveKind::EnPassant ||
                (move.kind() != MoveKind::Castle && !pos.piece_at(move.to()).empty());
            const bool is_queen_promo =
                move.is_promotion() && move.promotion() == PieceType::Queen;
            EXPECT_TRUE(is_capture || is_queen_promo)
                << "Unexpected quiet move in Noisy stage: raw=" << move.raw();
        }

        auto noisy_raw = sorted_raw(noisy);
        auto quiet_raw = sorted_raw(quiet);
        std::vector<std::uint16_t> overlap;
        std::set_intersection(noisy_raw.begin(), noisy_raw.end(), quiet_raw.begin(),
                              quiet_raw.end(), std::back_inserter(overlap));
        EXPECT_TRUE(overlap.empty());

        std::vector<std::uint16_t> combined = noisy_raw;
        combined.insert(combined.end(), quiet_raw.begin(), quiet_raw.end());
        std::sort(combined.begin(), combined.end());
        EXPECT_EQ(combined, sorted_raw(all));
    } else {
        MoveList evasions;
        generate(pos, GenStage::Evasions, evasions);
        MoveList filtered;
        for (const Move move : evasions) {
            if (is_legal(pos, move)) filtered.push_back(move);
        }
        EXPECT_EQ(sorted_raw(filtered), sorted_raw(legal_moves(pos)));
    }
}

void walk_stages(Position& pos, int depth) {
    verify_stages(pos);
    if (depth == 0) return;
    for (const Move move : legal_moves(pos)) {
        pos.make_move(move);
        walk_stages(pos, depth - 1);
        pos.unmake_move(move);
    }
}

void verify_exhaustive_validator(const Position& pos) {
    MoveList pseudo;
    generate(pos, GenStage::All, pseudo);
    for (const Move move : pseudo) {
        ASSERT_TRUE(is_pseudo_legal(pos, move))
            << "Generated move rejected by is_pseudo_legal: raw=" << move.raw()
            << " fen=" << pos.fen(true);
    }

    const MoveList legal = legal_moves(pos);
    std::array<bool, 65536> expected{};
    for (const Move move : legal) expected[move.raw()] = true;

    for (std::uint32_t raw = 0; raw < 65536U; ++raw) {
        const Move move = Move::from_raw(static_cast<std::uint16_t>(raw));
        const bool accepted = is_pseudo_legal(pos, move) && is_legal(pos, move);
        ASSERT_EQ(accepted, expected[raw])
            << "Validator mismatch for raw=" << raw << " fen=" << pos.fen(true);
    }
}

TEST(BoardMovegenTest, StagedGenerationMatchesAllAndEvasions) {
    for (const auto& entry : load_perft_fixture("perft_standard.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        walk_stages(parsed.value(), 2);
    }
    for (const auto& entry : load_perft_fixture("perft_chess960.txt")) {
        auto parsed = Position::from_fen(entry.fen);
        ASSERT_TRUE(parsed);
        walk_stages(parsed.value(), 2);
    }
}

TEST(BoardMovegenTest, ExhaustivePseudoLegalValidator) {
    const auto run_on_fixture = [](const std::string& file) {
        for (const auto& entry : load_perft_fixture(file)) {
            auto parsed = Position::from_fen(entry.fen);
            ASSERT_TRUE(parsed);
            Position pos = std::move(parsed.value());
            verify_exhaustive_validator(pos);
            for (const Move move : legal_moves(pos)) {
                pos.make_move(move);
                verify_exhaustive_validator(pos);
                pos.unmake_move(move);
            }
        }
    };
    run_on_fixture("perft_standard.txt");
    run_on_fixture("perft_chess960.txt");
}

TEST(BoardMovegenTest, MoveEncodingAndUciFormatting) {
    EXPECT_EQ(Move::none().raw(), 0U);
    EXPECT_EQ(Move::null().raw(), 0x0041U);
    EXPECT_EQ(Move::null().from(), square(1, 0));
    EXPECT_EQ(Move::null().to(), square(1, 0));

    const Move normal = Move::make_normal(square(4, 1), square(4, 3));
    EXPECT_EQ(normal.from(), square(4, 1));
    EXPECT_EQ(normal.to(), square(4, 3));
    EXPECT_EQ(normal.kind(), MoveKind::Normal);
    EXPECT_FALSE(normal.is_promotion());
    EXPECT_EQ(normal.promotion(), PieceType::None);
    EXPECT_EQ(Move::from_raw(normal.raw()), normal);

    for (const PieceType promo :
         {PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen}) {
        const Move pm = Move::make_promotion(square(0, 6), square(0, 7), promo);
        EXPECT_EQ(pm.kind(), MoveKind::Promotion);
        EXPECT_TRUE(pm.is_promotion());
        EXPECT_EQ(pm.promotion(), promo);
        EXPECT_EQ(Move::from_raw(pm.raw()), pm);
    }

    const Move ep = Move::make_en_passant(square(4, 4), square(3, 5));
    EXPECT_EQ(ep.kind(), MoveKind::EnPassant);
    EXPECT_EQ(Move::from_raw(ep.raw()), ep);

    const Move castle = Move::make_castle(square(4, 0), square(7, 0));
    EXPECT_EQ(castle.kind(), MoveKind::Castle);
    EXPECT_EQ(move_to_uci(castle, false), "e1g1");
    EXPECT_EQ(move_to_uci(castle, true), "e1h1");

    auto start = Position::from_fen(kStartFen);
    ASSERT_TRUE(start);
    EXPECT_FALSE(parse_uci_move(start.value(), "e2e5", false));
    EXPECT_FALSE(parse_uci_move(start.value(), "e7e8q", false));
}

}  // namespace
}  // namespace mm::test
