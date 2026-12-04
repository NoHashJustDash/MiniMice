// SPDX-License-Identifier: AGPL-3.0-or-later
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "board/movegen.h"
#include "board/position.h"
#include "board/types.h"
#include "nnue/architecture.h"
#include "nnue/quad4_features.h"

namespace mm::test {
namespace {

using nnue::Quad4Rows;
using Rows = std::vector<std::size_t>;
using Lists = std::array<Rows, nnue::kQ4NumQuadrants>;

constexpr std::size_t kBandRowOffset = 7680;  // the trainer numbers aux rows from 7,680
constexpr std::size_t kMaxRowsReal = 153;     // contract: no quadrant list exceeds 153 rows

Position parse(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    EXPECT_TRUE(parsed) << fen;
    return std::move(parsed.value());
}

// The aux rows of a Quad4Rows, one sorted list per quadrant.
Lists aux_lists(const Quad4Rows& rows) {
    Lists lists;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) {
            lists[q].push_back(static_cast<std::size_t>(rows.rows[q][i]));
        }
        std::sort(lists[q].begin(), lists[q].end());
    }
    return lists;
}

// The piece rows of a perspective, grouped by the quadrant of their view square.
Lists piece_lists(const Position& pos, Color perspective) {
    Lists lists;
    const Square king = pos.king_square(perspective);
    for (unsigned s = 0; s < 64; ++s) {
        const Piece piece = pos.piece_at(static_cast<Square>(s));
        if (piece.empty()) continue;
        const std::size_t feature =
            nnue::feature_index(perspective, king, piece.color, piece.type, static_cast<Square>(s));
        lists[nnue::quad4_quadrant(static_cast<Square>(feature % 64U))].push_back(feature);
    }
    return lists;
}

// What the reference file lists: piece rows plus 7680 + aux rows, sorted.
Lists expected_lists(const Position& pos, Color perspective, const Quad4Rows& rows) {
    Lists lists = piece_lists(pos, perspective);
    const Lists aux = aux_lists(rows);
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (const std::size_t r : aux[q]) lists[q].push_back(kBandRowOffset + r);
        std::sort(lists[q].begin(), lists[q].end());
    }
    return lists;
}

struct RefPos {
    std::string fen;
    std::array<Lists, 2> views;
};

std::string reference_path() { return std::string{MINIMICE_TEST_DATA_DIR} + "/quad4_rows.txt"; }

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
    const unsigned char u = static_cast<unsigned char>(c);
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

// Positions reached by seeded random legal playouts.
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
            // Every third ply, so that both sides to move are sampled.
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
        for (const std::string& f : playout_fens(400, 0x51AD4ULL)) v.push_back(f);
        return v;
    }();
    return fens;
}

Square sq_of(const char* name) {
    return static_cast<Square>((name[1] - '1') * 8 + (name[0] - 'a'));
}

Bitboard pawns_of(std::initializer_list<const char*> names) {
    Bitboard b = 0;
    for (const char* n : names) b |= bit(sq_of(n));
    return b;
}

// The roles (0..6) the pawn of `colour` on `name` has, for the White perspective (no mirror).
std::vector<int> roles_of(Bitboard white, Bitboard black, std::size_t colour, const char* name) {
    Quad4Rows rows{};
    nnue::quad4_pawn_rows(white, black, Color::White, false, rows);
    const std::size_t s = sq_of(name);
    const std::size_t base = nnue::kQ4StructBase + (colour * 48U + s - 8U) * 7U;
    std::vector<int> roles;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) {
            const std::size_t r = rows.rows[q][i];
            if (r >= base && r < base + 7U) roles.push_back(static_cast<int>(r - base));
        }
    }
    std::sort(roles.begin(), roles.end());
    return roles;
}

// All rows with lo <= row < hi, over the four quadrants, sorted.
Rows rows_in(const Quad4Rows& rows, std::size_t lo, std::size_t hi) {
    Rows out;
    for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
        for (std::size_t i = 0; i < rows.count[q]; ++i) {
            const std::size_t r = rows.rows[q][i];
            if (r >= lo && r < hi) out.push_back(r);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::size_t space_row(const char* name, std::size_t state) {
    return nnue::kQ4SpaceBase + static_cast<std::size_t>(sq_of(name)) * 3U + state;
}

std::size_t pair_row(std::size_t quadrant, std::size_t kind, std::size_t piece_colour,
                     std::size_t pawn_colour, std::size_t cell, std::size_t slot) {
    return nnue::kQ4PairBase +
           ((((quadrant * 5U + kind) * 2U + piece_colour) * 2U + pawn_colour) * 16U + cell) * 12U +
           slot;
}

std::size_t free_row(std::size_t kind, std::size_t colour, std::size_t quadrant,
                     std::size_t bucket) {
    return nnue::kQ4FreeBase + ((kind * 2U + colour) * 4U + quadrant) * 6U + bucket;
}

}  // namespace

TEST(NnueQuad4FeaturesTest, MatchesReferenceVectors) {
    const std::vector<RefPos> reference = load_reference();
    ASSERT_GE(reference.size(), 28U) << "missing or short reference file " << reference_path();
    for (const RefPos& ref : reference) {
        const Position pos = parse(ref.fen);
        for (std::size_t v = 0; v < 2; ++v) {
            const Color perspective =
                v == 0 ? pos.side_to_move() : opposite(pos.side_to_move());
            Quad4Rows rows{};
            nnue::quad4_rows(pos, perspective, rows);
            const Lists got = expected_lists(pos, perspective, rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                EXPECT_EQ(got[q], ref.views[v][q]) << ref.fen << " view " << v << " quadrant " << q;
            }
        }
    }
}

TEST(NnueQuad4FeaturesTest, RowsLieInTheirOwnQuadrant) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4Rows rows{};
            nnue::quad4_rows(pos, perspective, rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                for (std::size_t i = 0; i < rows.count[q]; ++i) {
                    const std::size_t r = rows.rows[q][i];
                    ASSERT_LT(r, nnue::kQ4AuxRows) << fen;
                    EXPECT_EQ(nnue::quad4_aux_row_quadrant(r), q) << fen << " row " << r;
                }
            }
        }
    }
}

TEST(NnueQuad4FeaturesTest, WholeEqualsPawnPartPlusPiecePart) {
    Quad4Rows whole{};
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            // `whole` is reused on purpose: quad4_rows must clear it first.
            nnue::quad4_rows(pos, perspective, whole);

            Quad4Rows split{};
            split.clear();
            const bool mirror = nnue::king_needs_mirror(perspective, pos.king_square(perspective));
            nnue::quad4_pawn_rows(pos.pieces(Color::White, PieceType::Pawn),
                                  pos.pieces(Color::Black, PieceType::Pawn), perspective, mirror,
                                  split);
            nnue::quad4_piece_rows(pos, perspective, split);
            EXPECT_EQ(aux_lists(whole), aux_lists(split)) << fen;
        }
    }
}

TEST(NnueQuad4FeaturesTest, MirroredPositionGivesIdenticalLists) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        const Position mirrored = parse(mirror_fen(fen));
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4Rows a{};
            Quad4Rows b{};
            nnue::quad4_rows(pos, perspective, a);
            nnue::quad4_rows(mirrored, perspective, b);
            EXPECT_EQ(aux_lists(a), aux_lists(b)) << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4FeaturesTest, ColourFlippedPositionSwapsThePerspectives) {
    for (const std::string& fen : all_fens()) {
        const Position pos = parse(fen);
        const Position flipped = parse(flip_fen(fen));
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4Rows a{};
            Quad4Rows b{};
            nnue::quad4_rows(pos, perspective, a);
            nnue::quad4_rows(flipped, opposite(perspective), b);
            EXPECT_EQ(aux_lists(a), aux_lists(b)) << fen << " perspective " << index(perspective);
        }
    }
}

TEST(NnueQuad4FeaturesTest, PawnRoles) {
    using Roles = std::vector<int>;
    // Lone pawn: passed and isolated.
    EXPECT_EQ(roles_of(pawns_of({"e4"}), 0, 0, "e4"), (Roles{3, 4}));
    // Supported pawn: d3 supports e4.
    EXPECT_EQ(roles_of(pawns_of({"d3", "e4"}), 0, 0, "e4"), (Roles{0, 3}));
    EXPECT_EQ(roles_of(pawns_of({"d3", "e4"}), 0, 0, "d3"), (Roles{3}));
    // Rammed: e4 against e5, for both colours.
    EXPECT_EQ(roles_of(pawns_of({"e4"}), pawns_of({"e5"}), 0, "e4"), (Roles{1, 4}));
    EXPECT_EQ(roles_of(pawns_of({"e4"}), pawns_of({"e5"}), 1, "e5"), (Roles{1, 4}));
    // Lever: e4 and d5 attack each other; neither is passed.
    EXPECT_EQ(roles_of(pawns_of({"e4"}), pawns_of({"d5"}), 0, "e4"), (Roles{2, 4}));
    EXPECT_EQ(roles_of(pawns_of({"e4"}), pawns_of({"d5"}), 1, "d5"), (Roles{2, 4}));
    // Backward: d3 has no pawn beside it on its rank or behind, and e5 attacks d4.
    EXPECT_EQ(roles_of(pawns_of({"d3", "e4"}), pawns_of({"e5"}), 0, "d3"), (Roles{5}));
    // Doubled: the rear pawn of a doubled pair.
    EXPECT_EQ(roles_of(pawns_of({"e3", "e4"}), 0, 0, "e3"), (Roles{3, 4, 6}));
    EXPECT_EQ(roles_of(pawns_of({"e3", "e4"}), 0, 0, "e4"), (Roles{3, 4}));
    // A black pawn moves down: a lone black pawn is passed and isolated as well.
    EXPECT_EQ(roles_of(0, pawns_of({"e5"}), 1, "e5"), (Roles{3, 4}));
}

TEST(NnueQuad4FeaturesTest, PawnSpaceStates) {
    const auto space = [](Bitboard white, Bitboard black) {
        Quad4Rows rows{};
        nnue::quad4_pawn_rows(white, black, Color::White, false, rows);
        return rows_in(rows, nnue::kQ4SpaceBase, nnue::kQ4FreeBase);
    };
    const auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };
    // Own attacks only and enemy attacks only.
    EXPECT_EQ(space(pawns_of({"e4"}), pawns_of({"b6"})),
              sorted({space_row("d5", 0), space_row("f5", 0), space_row("a5", 1),
                      space_row("c5", 1)}));
    // Both sides attack the same squares.
    EXPECT_EQ(space(pawns_of({"e4"}), pawns_of({"e6"})),
              sorted({space_row("d5", 2), space_row("f5", 2)}));
    // Edge-file pawns attack one square only.
    EXPECT_EQ(space(pawns_of({"a2"}), pawns_of({"h7"})),
              sorted({space_row("b3", 0), space_row("g6", 1)}));
    // All three states at once.
    EXPECT_EQ(space(pawns_of({"e4"}), pawns_of({"c6"})),
              sorted({space_row("b5", 1), space_row("d5", 2), space_row("f5", 0)}));
}

TEST(NnueQuad4FeaturesTest, PieceFreedomBuckets) {
    struct Case {
        const char* fen;
        std::size_t kind;      // 0 knight, 1 bishop, 2 rook, 3 queen
        std::size_t quadrant;  // quadrant of the piece
        std::size_t bucket;
        int free_squares;      // for the reader: the count the bucket comes from
    };
    const Case cases[] = {
        {"7k/8/8/8/8/2N5/8/K7 w - - 0 1", 0, 0, 5, 8},
        {"7k/8/8/8/8/2N5/P7/K7 w - - 0 1", 0, 0, 4, 7},
        {"7k/8/8/8/P7/2N5/P3P3/K7 w - - 0 1", 0, 0, 4, 5},
        {"7k/8/2p5/8/P7/2N5/P7/K7 w - - 0 1", 0, 0, 3, 4},
        {"7k/8/2p5/8/P7/2N5/P3P3/K7 w - - 0 1", 0, 0, 3, 3},
        {"7k/8/2p5/8/P3P3/2N5/P3P3/K7 w - - 0 1", 0, 0, 2, 2},
        {"7k/8/8/8/8/8/2P5/N2K4 w - - 0 1", 0, 0, 1, 1},
        {"7k/8/8/8/8/1P6/2P5/N2K4 w - - 0 1", 0, 0, 0, 0},
        {"7k/8/8/8/8/1N6/8/3K4 w - - 0 1", 0, 0, 4, 6},
        {"k7/6N1/8/8/8/8/8/K7 w - - 0 1", 0, 3, 3, 4},
        {"7k/8/8/8/8/8/8/R2K4 w - - 0 1", 2, 0, 5, 9},
        {"7k/8/8/8/8/8/8/2BK4 w - - 0 1", 1, 0, 4, 7},
        {"8/7k/8/8/3Q4/8/8/K7 w - - 0 1", 3, 0, 5, 26},
    };
    for (const Case& c : cases) {
        // White's pieces seen by White (colour 0), and the colour-flipped position seen by Black.
        const Position pos = parse(c.fen);
        Quad4Rows rows{};
        nnue::quad4_piece_rows(pos, Color::White, rows);
        EXPECT_EQ(rows_in(rows, nnue::kQ4FreeBase, nnue::kQ4PairBase),
                  (Rows{free_row(c.kind, 0, c.quadrant, c.bucket)}))
            << c.fen << " (" << c.free_squares << " free squares)";

        const Position flipped = parse(flip_fen(c.fen));
        Quad4Rows flipped_rows{};
        nnue::quad4_piece_rows(flipped, Color::Black, flipped_rows);
        EXPECT_EQ(rows_in(flipped_rows, nnue::kQ4FreeBase, nnue::kQ4PairBase),
                  (Rows{free_row(c.kind, 0, c.quadrant, c.bucket)}))
            << "flipped " << c.fen;

        // The other side's view of the same position has the same piece as colour 1.
        Quad4Rows other_rows{};
        nnue::quad4_piece_rows(pos, Color::Black, other_rows);
        const Rows other = rows_in(other_rows, nnue::kQ4FreeBase, nnue::kQ4PairBase);
        ASSERT_EQ(other.size(), 1U) << c.fen;
        EXPECT_EQ((other[0] - nnue::kQ4FreeBase) / 24U, c.kind * 2U + 1U) << c.fen;
    }
}

TEST(NnueQuad4FeaturesTest, PairRows) {
    const auto pairs = [](const char* fen) {
        const Position pos = parse(fen);
        Quad4Rows rows{};
        nnue::quad4_piece_rows(pos, Color::White, rows);
        return rows_in(rows, nnue::kQ4PairBase, nnue::kQ4AuxRows);
    };
    const auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };

    // Knight c3 (cell 10) and king a1 (cell 0) with pawns b2 (slot 1) and b4 (slot 9) of HK.
    EXPECT_EQ(pairs("7k/8/8/8/1P6/2N5/1P6/K7 w - - 0 1"),
              sorted({pair_row(0, 0, 0, 0, 10, 1), pair_row(0, 0, 0, 0, 10, 9),
                      pair_row(0, 4, 0, 0, 0, 1), pair_row(0, 4, 0, 0, 0, 9)}));

    // Black rook a8 (cell 12) with black pawn b7 (slot 9) in AK.
    EXPECT_EQ(pairs("r5k1/1p6/8/8/8/8/8/K7 w - - 0 1"),
              (Rows{pair_row(2, 2, 1, 1, 12, 9)}));

    // Bishop c5 (cell 2) with pawns a5 (slot 0) and d6 (slot 7) in AK; the first rank of AK is
    // local rank 0.
    EXPECT_EQ(pairs("7k/8/3P4/P1B5/8/8/8/K7 w - - 0 1"),
              sorted({pair_row(2, 1, 0, 0, 2, 0), pair_row(2, 1, 0, 0, 2, 7)}));

    // A piece and a pawn in different quadrants make no row: knight c3 (HK), pawn f3 (HF).
    EXPECT_EQ(pairs("7k/8/8/8/8/2N2P2/8/K7 w - - 0 1"), Rows{});
}

namespace {

// Checks quad4_piece_rows_both against quad4_piece_rows for both perspectives of one position.
void expect_both_equals_single(const std::string& fen) {
    const Position pos = parse(fen);
    std::array<Quad4Rows, 2> both{};
    both[0].clear();
    both[1].clear();
    nnue::quad4_piece_rows_both(pos, both);
    for (const Color perspective : {Color::White, Color::Black}) {
        Quad4Rows single{};
        single.clear();
        nnue::quad4_piece_rows(pos, perspective, single);
        EXPECT_EQ(aux_lists(both[index(perspective)]), aux_lists(single))
            << fen << " perspective " << index(perspective);
    }
}

}  // namespace

TEST(NnueQuad4FeaturesTest, PieceRowsBothMatchesSingleOnReferencePositions) {
    const std::vector<RefPos> reference = load_reference();
    ASSERT_GE(reference.size(), 28U) << "missing or short reference file " << reference_path();
    for (const RefPos& ref : reference) expect_both_equals_single(ref.fen);
}

TEST(NnueQuad4FeaturesTest, PieceRowsBothMatchesSingleOnPlayouts) {
    std::size_t black_to_move = 0;
    std::size_t king_on_kingside = 0;
    std::size_t both_kings_on_kingside = 0;
    for (const std::string& fen : playout_fens(400, 0xB07811ULL)) {
        expect_both_equals_single(fen);
        const Position pos = parse(fen);
        if (pos.side_to_move() == Color::Black) ++black_to_move;
        const bool white_mirror =
            nnue::king_needs_mirror(Color::White, pos.king_square(Color::White));
        const bool black_mirror =
            nnue::king_needs_mirror(Color::Black, pos.king_square(Color::Black));
        if (white_mirror || black_mirror) ++king_on_kingside;
        if (white_mirror && black_mirror) ++both_kings_on_kingside;
    }
    // The sample must cover the interesting cases, or the test proves less than it claims.
    EXPECT_GT(black_to_move, 20U);
    EXPECT_GT(king_on_kingside, 20U);
    EXPECT_GT(both_kings_on_kingside, 5U);
}

TEST(NnueQuad4FeaturesTest, PieceRowsBothAppends) {
    for (const std::string& fen : {std::string{"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b kq - 0 1"},
                                   std::string{"6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1"}}) {
        const Position pos = parse(fen);
        // Lists that already hold rows keep them (the rows themselves are arbitrary here).
        std::array<Quad4Rows, 2> both{};
        for (std::size_t p = 0; p < 2; ++p) {
            both[p].clear();
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                both[p].push(q, q + 1U + p);
                both[p].push(q, q + 1U + p);
            }
        }
        nnue::quad4_piece_rows_both(pos, both);
        for (const Color perspective : {Color::White, Color::Black}) {
            const std::size_t p = index(perspective);
            Quad4Rows single{};
            single.clear();
            nnue::quad4_piece_rows(pos, perspective, single);
            Lists expected = aux_lists(single);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                expected[q].push_back(q + 1U + p);
                expected[q].push_back(q + 1U + p);
                std::sort(expected[q].begin(), expected[q].end());
            }
            EXPECT_EQ(aux_lists(both[p]), expected) << fen << " perspective " << p;
        }
    }
}

TEST(NnueQuad4FeaturesTest, ListsStayWithinCapacityOnPlayouts) {
    std::size_t positions = 0;
    for (const std::string& fen : playout_fens(400, 0xFACADEULL)) {
        const Position pos = parse(fen);
        for (const Color perspective : {Color::White, Color::Black}) {
            Quad4Rows rows{};
            nnue::quad4_rows(pos, perspective, rows);
            for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
                EXPECT_LE(static_cast<std::size_t>(rows.count[q]), nnue::kQ4MaxRowsPerQuadrant)
                    << fen;
                EXPECT_LE(static_cast<std::size_t>(rows.count[q]), kMaxRowsReal) << fen;
            }
        }
        ++positions;
    }
    EXPECT_GE(positions, 300U);
}

}  // namespace mm::test
