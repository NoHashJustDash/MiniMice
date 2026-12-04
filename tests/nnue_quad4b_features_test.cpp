// SPDX-License-Identifier: AGPL-3.0-or-later
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// Tests of the Quad-4b band-row lists. The row functions do not read the net, so every test here
// runs in every build.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/quad4_features.h"
#include "nnue/quad4b_features.h"

namespace mm::test {
namespace {

using nnue::Quad4bRows;
using Rows = std::vector<std::size_t>;
using Lists = std::array<Rows, nnue::kQ4NumQuadrants>;

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

// The rows lo <= row < hi of a row list (Quad4bRows or Quad4Rows), one sorted list per quadrant,
// each row moved by `shift` (to compare the Quad-4 numbering with the Quad-4b one).
template <typename RowList>
Lists lists_in(const RowList& rows, std::size_t lo, std::size_t hi, std::size_t shift = 0) {
    Lists lists;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) {
            const auto r = static_cast<std::size_t>(rows.rows[q][i]);
            if (r >= lo && r < hi) lists[q].push_back(r + shift);
        }
        std::sort(lists[q].begin(), lists[q].end());
    }
    return lists;
}

Lists all_lists(const Quad4bRows& rows) { return lists_in(rows, 0, nnue::kQ4bRows); }

// All rows with lo <= row < hi, over the four quadrants, sorted.
Rows rows_in(const Quad4bRows& rows, std::size_t lo, std::size_t hi) {
    Rows out;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) {
            const auto r = static_cast<std::size_t>(rows.rows[q][i]);
            if (r >= lo && r < hi) out.push_back(r);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct RefPos {
    std::string fen;
    std::array<Lists, 2> views;
};

std::string reference_path() { return std::string{MINIMICE_TEST_DATA_DIR} + "/quad4b_rows.txt"; }

std::vector<RefPos> load_reference() {
    std::vector<RefPos> out;
    std::ifstream in(reference_path());
    if (!in) return out;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("fen ", 0) == 0) {
            out.emplace_back();
            out.back().fen = line.substr(4);
        } else if (line.rfind("rows ", 0) == 0 && !out.empty()) {
            std::istringstream ss(line.substr(5));
            std::size_t view = 0;
            std::size_t quad = 0;
            std::size_t n = 0;
            ss >> view >> quad >> n;
            if (view >= 2 || quad >= nnue::kQ4NumQuadrants) continue;
            Rows& list = out.back().views[view][quad];
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t r = 0;
                ss >> r;
                list.push_back(r);
            }
            std::sort(list.begin(), list.end());
        }
    }
    return out;
}

char swap_case(char c) {
    const auto u = static_cast<unsigned char>(c);
    if (std::isupper(u) != 0) return static_cast<char>(std::tolower(u));
    if (std::islower(u) != 0) return static_cast<char>(std::toupper(u));
    return c;
}

// Mirrors a FEN top to bottom and swaps the colours (a colour-flipped position).
std::string flip_fen(const std::string& fen) {
    std::istringstream in(fen);
    std::string board, side, castling, ep, rest;
    in >> board >> side >> castling >> ep;
    std::getline(in, rest);

    std::vector<std::string> ranks;
    std::stringstream bs(board);
    for (std::string r; std::getline(bs, r, '/');) ranks.push_back(r);
    std::reverse(ranks.begin(), ranks.end());
    std::string out_board;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        for (const char c : ranks[i]) out_board.push_back(swap_case(c));
        if (i + 1 < ranks.size()) out_board.push_back('/');
    }
    std::string out_castling;
    for (const char c : castling) out_castling.push_back(swap_case(c));
    std::string out_ep = ep;
    if (ep != "-" && ep.size() == 2) {
        out_ep[1] = static_cast<char>('1' + ('8' - ep[1]));
    }
    return out_board + (side == "w" ? " b " : " w ") + out_castling + " " + out_ep + rest;
}

// Mirrors a FEN left to right (files a <-> h). Castling rights and the en-passant square are
// dropped.
std::string mirror_fen(const std::string& fen) {
    std::istringstream in(fen);
    std::string board, side;
    in >> board >> side;
    std::vector<std::string> ranks;
    std::stringstream bs(board);
    for (std::string r; std::getline(bs, r, '/');) ranks.push_back(r);
    std::string out_board;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        std::string expanded;
        for (const char c : ranks[i]) {
            if (c >= '1' && c <= '8') {
                expanded.append(static_cast<std::size_t>(c - '0'), '.');
            } else {
                expanded.push_back(c);
            }
        }
        std::reverse(expanded.begin(), expanded.end());
        int empty = 0;
        for (const char c : expanded) {
            if (c == '.') {
                ++empty;
                continue;
            }
            if (empty > 0) out_board.push_back(static_cast<char>('0' + empty));
            empty = 0;
            out_board.push_back(c);
        }
        if (empty > 0) out_board.push_back(static_cast<char>('0' + empty));
        if (i + 1 < ranks.size()) out_board.push_back('/');
    }
    return out_board + " " + side + " - - 0 1";
}

// Positions reached by seeded random legal playouts (both sides to move).
std::vector<std::string> playout_fens(std::size_t wanted, std::uint64_t seed) {
    const std::array<std::string, 4> starts = {
        std::string{kStartFen},
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"};
    std::mt19937_64 rng(seed);
    std::vector<std::string> fens;
    std::size_t game = 0;
    while (fens.size() < wanted) {
        Position pos = parse(starts[game % starts.size()]);
        ++game;
        for (int ply = 0; ply < 90; ++ply) {
            const MoveList moves = legal_moves(pos);
            if (moves.empty()) break;
            pos.make_move(moves[static_cast<std::size_t>(rng() % moves.size())]);
            if (ply % 3 == 1) fens.push_back(pos.fen());
        }
    }
    return fens;
}

// The reference positions and a few hundred playout positions.
const std::vector<std::string>& all_fens() {
    static const std::vector<std::string> fens = [] {
        std::vector<std::string> v;
        for (const RefPos& ref : load_reference()) v.push_back(ref.fen);
        for (const std::string& f : playout_fens(400, 0x4B0A4DULL)) v.push_back(f);
        return v;
    }();
    return fens;
}

std::size_t free_row(std::size_t kind, std::size_t colour, std::size_t quadrant,
                     std::size_t bucket) {
    return nnue::kQ4bFreeBase + ((kind * 2U + colour) * 4U + quadrant) * 6U + bucket;
}

std::size_t bucket_of(int count) {
    if (count <= 2) return static_cast<std::size_t>(count);
    if (count <= 4) return 3;
    if (count <= 7) return 4;
    return 5;
}

// View square of real square s for a perspective, written from the contract.
std::size_t view_square(const Position& pos, Color perspective, Square s) {
    const bool mirror = nnue::king_needs_mirror(perspective, pos.king_square(perspective));
    return static_cast<std::size_t>(nnue::orient_square(perspective, s)) ^ (mirror ? 7U : 0U);
}

// The piece rows of a perspective, from the board square by square.
Rows expected_piece_rows(const Position& pos, Color perspective) {
    Rows rows;
    for (unsigned s = 0; s < 64; ++s) {
        const Piece piece = pos.piece_at(static_cast<Square>(s));
        if (piece.empty()) continue;
        const std::size_t vc = piece.color == perspective ? 0U : 1U;
        rows.push_back(nnue::kQ4bPieceBase + vc * 384U + index(piece.type) * 64U +
                       view_square(pos, perspective, static_cast<Square>(s)));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// The freedom rows of a perspective, computed independently in REAL coordinates square by
// square: the quadrant as a 4 x 4 block, the enemy pawns' attacks from the attack tables.
Rows expected_freedom_rows(const Position& pos, Color perspective) {
    Bitboard all = 0;
    for (unsigned s = 0; s < 64; ++s) {
        if (!pos.piece_at(static_cast<Square>(s)).empty()) all |= bit(static_cast<Square>(s));
    }
    Rows rows;
    for (unsigned s = 0; s < 64; ++s) {
        const auto from = static_cast<Square>(s);
        const Piece piece = pos.piece_at(from);
        if (piece.empty() || piece.type == PieceType::Pawn || piece.type == PieceType::King) {
            continue;
        }
        Bitboard block = 0;
        Bitboard own = 0;
        Bitboard enemy_pawn_att = 0;
        for (unsigned t = 0; t < 64; ++t) {
            const auto sq = static_cast<Square>(t);
            if (file_of(sq) / 4 != file_of(from) / 4 || rank_of(sq) / 4 != rank_of(from) / 4) {
                continue;
            }
            block |= bit(sq);
            const Piece other = pos.piece_at(sq);
            if (other.empty()) continue;
            if (other.color == piece.color) own |= bit(sq);
            if (other.color != piece.color && other.type == PieceType::Pawn) {
                enemy_pawn_att |= attacks::pawn(other.color, sq);
            }
        }
        Bitboard reach = 0;
        switch (piece.type) {
            case PieceType::Knight: reach = attacks::knight(from); break;
            case PieceType::Bishop: reach = attacks::bishop(from, all); break;
            case PieceType::Rook: reach = attacks::rook(from, all); break;
            default: reach = attacks::queen(from, all); break;
        }
        const int count = std::popcount(reach & block & ~own & ~enemy_pawn_att);
        const std::size_t vs = view_square(pos, perspective, from);
        const std::size_t vc = piece.color == perspective ? 0U : 1U;
        rows.push_back(free_row(index(piece.type) - 1U, vc,
                                nnue::quad4_quadrant(static_cast<Square>(vs)), bucket_of(count)));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

}  // namespace

TEST(NnueQuad4bFeaturesTest, MatchesReferenceVectors) {
    const std::vector<RefPos> reference = load_reference();
    ASSERT_FALSE(reference.empty()) << "missing or empty reference file " << reference_path();
    for (const RefPos& ref : reference) {
        const Position pos = parse(ref.fen);
        for (std::size_t v = 0; v < 2; ++v) {
            const Color perspective =
                v == 0 ? pos.side_to_move() : opposite(pos.side_to_move());
            Quad4bRows rows{};
            nnue::quad4b_rows(pos, perspective, rows);
            const Lists got = all_lists(rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                EXPECT_EQ(got[q], ref.views[v][q]) << ref.fen << " view " << v << " quadrant " << q;
            }
        }
    }
}

TEST(NnueQuad4bFeaturesTest, RowsLieInTheirOwnQuadrantWithinCapacity) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows rows{};
            nnue::quad4b_rows(pos, perspective, rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                EXPECT_LE(static_cast<std::size_t>(rows.count[q]), nnue::kQ4bMaxRowsPerQuadrant);
                for (std::size_t i = 0; i < rows.count[q]; ++i) {
                    const std::size_t r = rows.rows[q][i];
                    ASSERT_LT(r, nnue::kQ4bRows) << fen;
                    EXPECT_EQ(nnue::quad4b_row_quadrant(r), q) << fen << " row " << r;
                }
            }
        }
    }
}

TEST(NnueQuad4bFeaturesTest, WholeEqualsPawnRowsPlusPieceRows) {
    Quad4bRows whole{};
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            // `whole` is reused on purpose: quad4b_rows must clear it first.
            nnue::quad4b_rows(pos, perspective, whole);

            Quad4bRows split{};
            split.clear();
            const bool mirror = nnue::king_needs_mirror(perspective, pos.king_square(perspective));
            nnue::quad4b_pawn_rows(pos.pieces(Color::White, PieceType::Pawn),
                                   pos.pieces(Color::Black, PieceType::Pawn), perspective, mirror,
                                   split);
            nnue::quad4b_piece_rows(pos, perspective, split);
            EXPECT_EQ(all_lists(whole), all_lists(split)) << fen;
        }
    }
}

TEST(NnueQuad4bFeaturesTest, PawnRowsHoldNoPiecesAndPieceRowsNoPawnGroups) {
    // The split between the two parts: pawn rows are pawn piece rows, structure and space rows;
    // piece rows are piece rows of the other kinds, freedom and pair rows.
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            const bool mirror = nnue::king_needs_mirror(perspective, pos.king_square(perspective));
            Quad4bRows pawn_rows{};
            nnue::quad4b_pawn_rows(pos.pieces(Color::White, PieceType::Pawn),
                                   pos.pieces(Color::Black, PieceType::Pawn), perspective, mirror,
                                   pawn_rows);
            for (const std::size_t r : rows_in(pawn_rows, 0, nnue::kQ4bRows)) {
                const bool pawn_piece_row = r < nnue::kQ4bStructBase && (r % 384U) / 64U == 0;
                const bool pawn_group = r >= nnue::kQ4bStructBase && r < nnue::kQ4bFreeBase;
                EXPECT_TRUE(pawn_piece_row || pawn_group) << fen << " pawn row " << r;
            }
            Quad4bRows piece_rows{};
            nnue::quad4b_piece_rows(pos, perspective, piece_rows);
            for (const std::size_t r : rows_in(piece_rows, 0, nnue::kQ4bRows)) {
                const bool other_piece_row = r < nnue::kQ4bStructBase && (r % 384U) / 64U != 0;
                const bool piece_group = r >= nnue::kQ4bFreeBase;
                EXPECT_TRUE(other_piece_row || piece_group) << fen << " piece row " << r;
            }
        }
    }
}

TEST(NnueQuad4bFeaturesTest, OnePieceRowPerPiece) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows rows{};
            nnue::quad4b_rows(pos, perspective, rows);
            EXPECT_EQ(rows_in(rows, nnue::kQ4bPieceBase, nnue::kQ4bStructBase),
                      expected_piece_rows(pos, perspective))
                << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4bFeaturesTest, FreedomMatchesIndependentRealFrameCount) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows rows{};
            nnue::quad4b_rows(pos, perspective, rows);
            EXPECT_EQ(rows_in(rows, nnue::kQ4bFreeBase, nnue::kQ4bPairBase),
                      expected_freedom_rows(pos, perspective))
                << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4bFeaturesTest, StructureSpaceAndPairRowsAreTheQuad4Rows) {
    // These three groups are defined exactly as in Quad-4, only with other bases.
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows b{};
            nnue::quad4b_rows(pos, perspective, b);
            nnue::Quad4Rows a{};
            nnue::quad4_rows(pos, perspective, a);
            EXPECT_EQ(lists_in(b, nnue::kQ4bStructBase, nnue::kQ4bSpaceBase),
                      lists_in(a, nnue::kQ4StructBase, nnue::kQ4SpaceBase,
                               nnue::kQ4bStructBase - nnue::kQ4StructBase))
                << fen << " structure, perspective " << index(perspective);
            EXPECT_EQ(lists_in(b, nnue::kQ4bSpaceBase, nnue::kQ4bFreeBase),
                      lists_in(a, nnue::kQ4SpaceBase, nnue::kQ4FreeBase,
                               nnue::kQ4bSpaceBase - nnue::kQ4SpaceBase))
                << fen << " space, perspective " << index(perspective);
            EXPECT_EQ(lists_in(b, nnue::kQ4bPairBase, nnue::kQ4bRows),
                      lists_in(a, nnue::kQ4PairBase, nnue::kQ4AuxRows,
                               nnue::kQ4bPairBase - nnue::kQ4PairBase))
                << fen << " pairs, perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4bFeaturesTest, MirroredPositionGivesIdenticalLists) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        const Position mirrored = parse(mirror_fen(fen));
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows a{};
            Quad4bRows b{};
            nnue::quad4b_rows(pos, perspective, a);
            nnue::quad4b_rows(mirrored, perspective, b);
            EXPECT_EQ(all_lists(a), all_lists(b)) << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4bFeaturesTest, ColourFlippedPositionSwapsThePerspectives) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        const Position flipped = parse(flip_fen(fen));
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4bRows a{};
            Quad4bRows b{};
            nnue::quad4b_rows(pos, perspective, a);
            nnue::quad4b_rows(flipped, opposite(perspective), b);
            EXPECT_EQ(all_lists(a), all_lists(b)) << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4bFeaturesTest, FreedomIsQuadrantLocal) {
    struct Case {
        const char* fen;
        // 0 knight, 1 bishop, 2 rook, 3 queen. The piece stands in HK; both kings are on files
        // a-d, so neither view is mirrored.
        std::size_t kind;
        std::size_t bucket;
        int free_squares;  // for the reader: the count the bucket comes from
    };
    const Case cases[] = {
        // Knight b1: a3, c3, d2.
        {"k7/8/8/8/8/8/8/KN6 w - - 0 1", 0, 3, 3},
        // A black pawn on e3 attacks d2, but stands in HF: it does not count.
        {"k7/8/8/8/8/4p3/8/KN6 w - - 0 1", 0, 3, 3},
        // A black pawn on d4 stands in HK and attacks c3.
        {"k7/8/8/8/3p4/8/8/KN6 w - - 0 1", 0, 2, 2},
        // An own pawn on d2.
        {"k7/8/8/8/8/8/3P4/KN6 w - - 0 1", 0, 2, 2},
        // Bishop c1: b2, a3, d2 (e3 is in HF).
        {"k7/8/8/8/8/8/8/K1B5 w - - 0 1", 1, 3, 3},
        // Rook a1: a2, a3, a4, b1, c1 (a5..a8 are in AK; d1 holds the own king). The black king
        // stands on b8, off the rook's file, so that the position is legal.
        {"1k6/8/8/8/8/8/8/R2K4 w - - 0 1", 2, 4, 5},
        // Queen d4: a4, b4, c4, d3, d2, d1, c3, b2 (a1 holds the own king).
        {"k7/8/8/8/3Q4/8/8/K7 w - - 0 1", 3, 5, 8},
        // Black pawn c4: the queen takes it (counted) and loses a4, b4; the pawn attacks d3.
        {"k7/8/8/8/2pQ4/8/8/K7 w - - 0 1", 3, 4, 5},
    };
    for (const Case& c : cases) {
        // White's piece seen by White (colour 0), and the colour-flipped position seen by Black.
        const Position pos = parse(c.fen);
        Quad4bRows rows{};
        nnue::quad4b_piece_rows(pos, Color::White, rows);
        EXPECT_EQ(rows_in(rows, nnue::kQ4bFreeBase, nnue::kQ4bPairBase),
                  (Rows{free_row(c.kind, 0, 0, c.bucket)}))
            << c.fen << " (" << c.free_squares << " free squares)";

        const Position flipped = parse(flip_fen(c.fen));
        Quad4bRows flipped_rows{};
        nnue::quad4b_piece_rows(flipped, Color::Black, flipped_rows);
        EXPECT_EQ(rows_in(flipped_rows, nnue::kQ4bFreeBase, nnue::kQ4bPairBase),
                  (Rows{free_row(c.kind, 0, 0, c.bucket)}))
            << "flipped " << c.fen;

        // The other side's view of the same position has the same piece as colour 1, in the
        // quadrant AK of its view, with the same count.
        Quad4bRows other_rows{};
        nnue::quad4b_piece_rows(pos, Color::Black, other_rows);
        EXPECT_EQ(rows_in(other_rows, nnue::kQ4bFreeBase, nnue::kQ4bPairBase),
                  (Rows{free_row(c.kind, 1, 2, c.bucket)}))
            << "Black's view of " << c.fen;
    }
}

TEST(NnueQuad4bFeaturesTest, PieceRowsOfEveryKind) {
    // White king e1 makes White's view mirrored; Black king a8 leaves Black's view plain.
    const Position pos = parse("k7/1p6/8/8/8/8/3P4/1N2K3 w - - 0 1");
    Quad4bRows white{};
    nnue::quad4b_rows(pos, Color::White, white);
    // White's view (files mirrored): knight b1 -> g1 (6), pawn d2 -> e2 (12), king e1 -> d1 (3);
    // black pawn b7 -> g7 (54), black king a8 -> h8 (63).
    Rows expected = {0U * 384U + 1U * 64U + 6U, 0U * 384U + 0U * 64U + 12U,
                     0U * 384U + 5U * 64U + 3U, 1U * 384U + 0U * 64U + 54U,
                     1U * 384U + 5U * 64U + 63U};
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(rows_in(white, nnue::kQ4bPieceBase, nnue::kQ4bStructBase), expected);

    // Black's view (ranks flipped, no mirror): black king a8 -> a1 (0), black pawn b7 -> b2 (9),
    // white knight b1 -> b8 (57), white pawn d2 -> d7 (51), white king e1 -> e8 (60).
    Quad4bRows black{};
    nnue::quad4b_rows(pos, Color::Black, black);
    Rows expected_black = {0U * 384U + 5U * 64U + 0U, 0U * 384U + 0U * 64U + 9U,
                           1U * 384U + 1U * 64U + 57U, 1U * 384U + 0U * 64U + 51U,
                           1U * 384U + 5U * 64U + 60U};
    std::sort(expected_black.begin(), expected_black.end());
    EXPECT_EQ(rows_in(black, nnue::kQ4bPieceBase, nnue::kQ4bStructBase), expected_black);
}

TEST(NnueQuad4bFeaturesTest, PlayoutsCoverBothSidesAndMirrors) {
    // The sample must cover the interesting cases, or the tests above prove less than they claim.
    std::size_t black_to_move = 0;
    std::size_t white_mirrored = 0;
    std::size_t black_mirrored = 0;
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        if (pos.side_to_move() == Color::Black) ++black_to_move;
        if (nnue::king_needs_mirror(Color::White, pos.king_square(Color::White))) ++white_mirrored;
        if (nnue::king_needs_mirror(Color::Black, pos.king_square(Color::Black))) ++black_mirrored;
    }
    EXPECT_GT(black_to_move, 20U);
    EXPECT_GT(white_mirrored, 20U);
    EXPECT_GT(black_mirrored, 20U);
}

}  // namespace mm::test
