// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "binpack_writer.h"
#include "board/movegen.h"
#include "board/position.h"
#include "data/binpack.h"
#include "trainer/binpack_loader.h"
#include "util/result.h"

namespace mm::test {
namespace {

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

class Rng {
   public:
    explicit Rng(std::uint64_t seed) noexcept : state_(seed) {}

    std::uint64_t next() noexcept {
        state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }

    std::size_t below(std::size_t n) noexcept { return static_cast<std::size_t>(next() % n); }

   private:
    std::uint64_t state_;
};

// Temporary file below the system temp directory, removed on destruction.
class TempFile {
   public:
    explicit TempFile(const std::string& name)
        : path_(std::filesystem::temp_directory_path() / ("minimice_binpack_test_" + name + ".bin")) {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    [[nodiscard]] std::string str() const { return path_.string(); }
    void write(const std::vector<std::uint8_t>& bytes) const {
        binpack::write_file(str(), bytes);
    }

   private:
    std::filesystem::path path_;
};

Position position_from(const std::string& fen) {
    auto parsed = Position::from_fen(fen);
    if (!parsed) throw std::runtime_error("bad test FEN " + fen + ": " + parsed.error());
    return parsed.value();
}

// Squares and moves from text such as "e2e4", "e7e8q", or "e1h1" for castling (king to rook).
Move find_move(const Position& pos, const std::string& text) {
    const Square from = square(text[0] - 'a', text[1] - '1');
    const Square to = square(text[2] - 'a', text[3] - '1');
    PieceType promo = PieceType::None;
    if (text.size() == 5) {
        switch (text[4]) {
            case 'n':
                promo = PieceType::Knight;
                break;
            case 'b':
                promo = PieceType::Bishop;
                break;
            case 'r':
                promo = PieceType::Rook;
                break;
            default:
                promo = PieceType::Queen;
                break;
        }
    }
    const MoveList legal = legal_moves(pos);
    for (const Move move : legal) {
        if (move.from() == from && move.to() == to && move.promotion() == promo) return move;
    }
    throw std::runtime_error("scripted move " + text + " is not legal in " + pos.fen());
}

struct Game {
    explicit Game(Position p) : start(std::move(p)) {}
    Position start;
    std::vector<Move> moves;
    std::vector<std::int16_t> scores;  // score of the position before each move
    std::int8_t result = 0;            // from White's point of view
};

Game scripted_game(const std::string& fen, const std::vector<std::string>& texts,
                   std::int8_t result) {
    Game game(position_from(fen));
    Position pos = game.start;
    for (std::size_t i = 0; i < texts.size(); ++i) {
        const Move move = find_move(pos, texts[i]);
        game.moves.push_back(move);
        const int magnitude = static_cast<int>(13 * i + 5);
        game.scores.push_back(static_cast<std::int16_t>(i % 2 == 0 ? magnitude : -magnitude));
        pos.make_move(move);
    }
    game.result = result;
    return game;
}

enum class ScoreKind { Wide, Training, Marker };

constexpr std::int16_t kMarkerScore = 31000;

std::int16_t make_score(Rng& rng, ScoreKind kind) {
    switch (kind) {
        case ScoreKind::Marker:
            return kMarkerScore;
        case ScoreKind::Training: {
            const std::size_t pick = rng.below(40);
            if (pick < 4) return data::kBinpackScoreNone;
            const int magnitude = pick < 12 ? 301 + static_cast<int>(rng.below(1200))
                                            : static_cast<int>(rng.below(301));
            return static_cast<std::int16_t>(rng.below(2) == 0 ? magnitude : -magnitude);
        }
        case ScoreKind::Wide:
            break;
    }
    const std::size_t pick = rng.below(40);
    switch (pick) {
        case 0:
            return data::kBinpackScoreNone;
        case 1:
            return 32767;
        case 2:
            return -32768;
        case 3:
            return 32000;
        case 4:
            return -32000;
        case 5:
            return 0;
        default:
            return static_cast<std::int16_t>(static_cast<int>(rng.below(4001)) - 2000);
    }
}

// Plays a seeded game of legal moves. Castling, en passant and the promotion piece that is due
// for the side (cycling knight, bishop, rook, queen) are chosen more often than other moves.
Game play_game(const std::string& fen, std::uint64_t seed, std::size_t max_plies, ScoreKind kind) {
    Rng rng(seed);
    Position pos = position_from(fen);
    Game game(pos);
    std::array<std::size_t, 2> promotions{};
    for (std::size_t ply = 0; ply < max_plies; ++ply) {
        const MoveList legal = legal_moves(pos);
        if (legal.empty()) break;
        const Color us = pos.side_to_move();
        const auto wanted = static_cast<PieceType>(static_cast<unsigned>(PieceType::Knight) +
                                                   static_cast<unsigned>(promotions[index(us)] % 4U));
        std::vector<Move> special;
        for (const Move move : legal) {
            if (move.is_promotion()) {
                if (move.promotion() == wanted) special.push_back(move);
            } else if (move.kind() == MoveKind::EnPassant || move.kind() == MoveKind::Castle) {
                special.push_back(move);
            }
        }
        Move chosen;
        if (!special.empty() && rng.below(3) != 0) {
            chosen = special[rng.below(special.size())];
        } else {
            chosen = legal[rng.below(legal.size())];
        }
        if (chosen.is_promotion()) ++promotions[index(us)];
        game.moves.push_back(chosen);
        game.scores.push_back(make_score(rng, kind));
        pos.make_move(chosen);
    }
    game.result = static_cast<std::int8_t>(static_cast<int>(rng.below(3)) - 1);
    return game;
}

// A run of consecutive positions of a game, written as one chain.
struct ChainSpec {
    explicit ChainSpec(Position p) : start(std::move(p)) {}
    Position start;
    std::vector<Move> moves;
    std::vector<std::int16_t> scores;
    std::int8_t result = 0;  // from the point of view of the side to move at the stem

    [[nodiscard]] std::vector<std::uint8_t> encode(bool naive_en_passant = false) const {
        return binpack::encode_chain(start, moves, scores, result, naive_en_passant);
    }
};

std::vector<ChainSpec> split_into_chains(const Game& game, Rng& rng, std::size_t max_length) {
    std::vector<ChainSpec> chains;
    Position pos = game.start;
    std::size_t at = 0;
    while (at < game.moves.size()) {
        const std::size_t length = std::min(1 + rng.below(max_length), game.moves.size() - at);
        ChainSpec chain(pos);
        chain.result = pos.side_to_move() == Color::White
                           ? game.result
                           : static_cast<std::int8_t>(-static_cast<int>(game.result));
        for (std::size_t i = at; i < at + length; ++i) {
            chain.moves.push_back(game.moves[i]);
            chain.scores.push_back(game.scores[i]);
            pos.make_move(game.moves[i]);
        }
        at += length;
        chains.push_back(std::move(chain));
    }
    return chains;
}

ChainSpec whole_game_chain(const Game& game, std::size_t max_moves) {
    ChainSpec chain(game.start);
    const std::size_t count = std::min(max_moves, game.moves.size());
    chain.moves.assign(game.moves.begin(), game.moves.begin() + static_cast<std::ptrdiff_t>(count));
    chain.scores.assign(game.scores.begin(),
                        game.scores.begin() + static_cast<std::ptrdiff_t>(count));
    chain.result = game.start.side_to_move() == Color::White
                       ? game.result
                       : static_cast<std::int8_t>(-static_cast<int>(game.result));
    return chain;
}

Bitboard castling_mask(const Position& pos) {
    Bitboard mask = 0;
    for (const Color color : {Color::White, Color::Black}) {
        for (const bool kingside : {false, true}) {
            const Square rook = pos.castling_rook(color, kingside);
            if (rook != kNoSquare) mask |= bit(rook);
        }
    }
    return mask;
}

// Compares the decoded records starting at `first` with the chain, position by position.
::testing::AssertionResult chain_matches(const ChainSpec& chain,
                                         const std::vector<data::BinpackRecord>& records,
                                         std::size_t first) {
    if (first + chain.moves.size() > records.size()) {
        return ::testing::AssertionFailure()
               << "decoded stream too short: need " << (first + chain.moves.size())
               << " records, have " << records.size();
    }
    Position pos = chain.start;
    const Color stem_side = pos.side_to_move();
    const int base_ply = (pos.fullmove_number() - 1) * 2 + (stem_side == Color::Black ? 1 : 0);
    for (std::size_t k = 0; k < chain.moves.size(); ++k) {
        const data::BinpackRecord& rec = records[first + k];
        const Move move = chain.moves[k];
        const std::string where = "record " + std::to_string(k) + " of the chain, position " +
                                  pos.fen();
        const auto fail = [&](const std::string& what) -> ::testing::AssertionResult {
            return ::testing::AssertionFailure() << where << ": " << what;
        };
        if (rec.is_stem != (k == 0)) return fail("is_stem differs");
        if (rec.side_to_move != pos.side_to_move()) return fail("side to move differs");
        for (std::size_t c = 0; c < 2; ++c) {
            for (std::size_t t = 0; t < 6; ++t) {
                if (rec.pieces[c][t] !=
                    pos.pieces(static_cast<Color>(c), static_cast<PieceType>(t))) {
                    return fail("piece bitboard differs for color " + std::to_string(c) +
                                " type " + std::to_string(t));
                }
            }
        }
        if (rec.castling_rooks != castling_mask(pos)) return fail("castling rooks differ");
        if (rec.en_passant != pos.en_passant_square()) {
            return fail("en passant square differs: decoded " + std::to_string(rec.en_passant) +
                        ", expected " + std::to_string(pos.en_passant_square()));
        }
        if (rec.rule50 != pos.halfmove_clock()) return fail("rule50 differs");
        if (static_cast<int>(rec.ply) != base_ply + static_cast<int>(k)) return fail("ply differs");
        if (rec.move != move) {
            return fail("move differs: decoded raw " + std::to_string(rec.move.raw()) +
                        ", expected raw " + std::to_string(move.raw()));
        }
        if (rec.score != chain.scores[k]) {
            return fail("score differs: decoded " + std::to_string(rec.score) + ", expected " +
                        std::to_string(chain.scores[k]));
        }
        const int expected_result =
            stem_side == pos.side_to_move() ? chain.result : -static_cast<int>(chain.result);
        if (rec.result != expected_result) return fail("result differs");
        if (rec.in_check != pos.in_check()) return fail("in_check differs");
        const bool capture = move.kind() == MoveKind::EnPassant ||
                             (move.kind() != MoveKind::Castle && !pos.piece_at(move.to()).empty());
        if (rec.move_is_capture != capture) return fail("move_is_capture differs");
        if (rec.move_is_promotion != move.is_promotion()) return fail("move_is_promotion differs");
        pos.make_move(move);
    }
    return ::testing::AssertionSuccess();
}

using BlockRecords = std::vector<std::vector<data::BinpackRecord>>;

Result<BlockRecords> decode_blocks(const std::string& path) {
    using Out = Result<BlockRecords>;
    auto file = data::BinpackFile::open(path);
    if (!file) return Out::fail(file.error());
    auto reader = data::BinpackBlockReader::open(path);
    if (!reader) return Out::fail(reader.error());
    BlockRecords blocks;
    std::vector<std::uint8_t> payload;
    for (const data::BinpackBlockRef& block : file.value().blocks()) {
        if (auto read = reader.value().read_block(block, payload); !read) {
            return Out::fail(read.error());
        }
        std::vector<data::BinpackRecord> records;
        auto decoded = data::decode_binpack_block(
            path, block, payload,
            [&](const data::BinpackRecord& record) { records.push_back(record); });
        if (!decoded) return Out::fail(decoded.error());
        blocks.push_back(std::move(records));
    }
    return Out::ok(std::move(blocks));
}

Result<std::vector<data::BinpackRecord>> decode_file(const std::string& path) {
    using Out = Result<std::vector<data::BinpackRecord>>;
    auto blocks = decode_blocks(path);
    if (!blocks) return Out::fail(blocks.error());
    std::vector<data::BinpackRecord> flat;
    for (auto& block : blocks.value()) {
        flat.insert(flat.end(), block.begin(), block.end());
    }
    return Out::ok(std::move(flat));
}

void expect_error_at(const std::string& error, const std::string& path, std::uint64_t offset) {
    const std::string needle =
        "binpack error in " + path + " at byte offset " + std::to_string(offset) + ":";
    EXPECT_NE(error.find(needle), std::string::npos) << "error was: " << error;
}

constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
constexpr const char* kPawnRace = "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1";
constexpr const char* kCastlingFen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
constexpr const char* kPromotionFen = "8/PPPP4/8/8/8/8/3pppp1/K6k w - - 0 1";
constexpr const char* kEnPassantFen = "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1";
constexpr const char* kPinnedFen = "4r1k1/3p4/8/4P3/8/8/8/4K3 b - - 0 1";
constexpr const char* kDiscoveredCheckFen = "2b4k/3p4/8/4P3/6K1/8/8/8 b - - 0 1";

std::vector<Game> scripted_games() {
    std::vector<Game> games;
    games.push_back(scripted_game(kCastlingFen, {"e1h1", "e8a8", "g1g2", "c8b8"}, 1));
    games.push_back(scripted_game(kCastlingFen, {"e1a1", "e8h8", "c1b1", "g8g7"}, -1));
    // En-passant capture by white, a quiet move instead of the capture, and a capture by black.
    games.push_back(scripted_game(kEnPassantFen, {"d7d5", "e5d6", "e8f8", "e1e2"}, 0));
    games.push_back(scripted_game(kEnPassantFen, {"d7d5", "e1e2", "e8f8", "e2e3"}, 1));
    games.push_back(scripted_game("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1",
                                  {"e2e4", "d4e3", "e1d1", "e8d7"}, -1));
    // En-passant capture illegal because the capturing pawn is pinned / the king is in check.
    games.push_back(scripted_game(kPinnedFen, {"d7d5", "e5e6", "e8e6", "e1d1", "g8f7"}, 1));
    games.push_back(
        scripted_game(kDiscoveredCheckFen, {"d7d5", "g4g3", "h8g8", "e5e6", "c8e6"}, -1));
    // All four promotion pieces for both sides.
    games.push_back(scripted_game(
        kPromotionFen, {"a7a8n", "d2d1b", "b7b8r", "e2e1q", "c7c8q", "f2f1n", "d7d8q"}, 1));
    return games;
}

struct Coverage {
    std::size_t castle_short = 0;
    std::size_t castle_long = 0;
    std::size_t en_passant_captures = 0;
    std::size_t quiet_with_en_passant_set = 0;
    std::size_t double_pushes = 0;
    std::array<std::size_t, 4> promotions{};
};

void accumulate(const ChainSpec& chain, Coverage& coverage) {
    Position pos = chain.start;
    for (const Move move : chain.moves) {
        if (move.kind() == MoveKind::Castle) {
            if (file_of(move.to()) > file_of(move.from())) {
                ++coverage.castle_short;
            } else {
                ++coverage.castle_long;
            }
        } else if (move.kind() == MoveKind::EnPassant) {
            ++coverage.en_passant_captures;
        } else if (pos.en_passant_square() != kNoSquare) {
            ++coverage.quiet_with_en_passant_set;
        }
        if (move.is_promotion()) {
            ++coverage.promotions[static_cast<std::size_t>(move.promotion()) -
                                  static_cast<std::size_t>(PieceType::Knight)];
        }
        const int diff = static_cast<int>(move.to()) - static_cast<int>(move.from());
        if (pos.piece_at(move.from()).type == PieceType::Pawn &&
            move.kind() == MoveKind::Normal && (diff == 16 || diff == -16)) {
            ++coverage.double_pushes;
        }
        pos.make_move(move);
    }
}

// ---------------------------------------------------------------------------------------------
// (1) Round trip
// ---------------------------------------------------------------------------------------------

TEST(BinpackReaderTest, RoundTripOfScriptedAndRandomGames) {
    std::vector<Game> games = scripted_games();
    const std::array<std::string, 5> starts = {std::string(kStartFen), kKiwipete, kPawnRace,
                                               kCastlingFen, kPromotionFen};
    for (std::size_t s = 0; s < starts.size(); ++s) {
        for (std::size_t g = 0; g < 6; ++g) {
            games.push_back(play_game(starts[s], 0x5eed0000ULL + s * 100U + g, 70, ScoreKind::Wide));
        }
    }

    Rng split_rng(0xc0ffee);
    std::vector<ChainSpec> chains;
    for (const Game& game : games) {
        ASSERT_FALSE(game.moves.empty());
        for (ChainSpec& chain : split_into_chains(game, split_rng, 30)) {
            chains.push_back(std::move(chain));
        }
    }

    Coverage coverage;
    std::size_t total_records = 0;
    std::vector<std::uint8_t> file_bytes;
    std::vector<std::vector<std::uint8_t>> pending;
    for (const ChainSpec& chain : chains) {
        accumulate(chain, coverage);
        total_records += chain.moves.size();
        pending.push_back(chain.encode());
        if (pending.size() == 5) {
            const auto block = binpack::encode_block(pending);
            file_bytes.insert(file_bytes.end(), block.begin(), block.end());
            pending.clear();
        }
    }
    if (!pending.empty()) {
        const auto block = binpack::encode_block(pending);
        file_bytes.insert(file_bytes.end(), block.begin(), block.end());
    }

    EXPECT_GT(coverage.castle_short, 0U);
    EXPECT_GT(coverage.castle_long, 0U);
    EXPECT_GT(coverage.en_passant_captures, 0U);
    EXPECT_GT(coverage.quiet_with_en_passant_set, 0U);
    EXPECT_GT(coverage.double_pushes, 0U);
    for (std::size_t p = 0; p < coverage.promotions.size(); ++p) {
        EXPECT_GT(coverage.promotions[p], 0U) << "promotion piece " << p;
    }

    TempFile file("roundtrip");
    file.write(file_bytes);
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();
    const std::vector<data::BinpackRecord>& records = decoded.value();
    ASSERT_EQ(records.size(), total_records);

    std::size_t cursor = 0;
    std::size_t no_score = 0;
    for (std::size_t i = 0; i < chains.size(); ++i) {
        ASSERT_TRUE(chain_matches(chains[i], records, cursor)) << "chain " << i;
        cursor += chains[i].moves.size();
    }
    for (const data::BinpackRecord& record : records) {
        if (record.score == data::kBinpackScoreNone) {
            EXPECT_TRUE(record.skip());
            ++no_score;
        } else {
            EXPECT_FALSE(record.skip());
        }
    }
    EXPECT_GT(no_score, 0U);
    EXPECT_EQ(cursor, records.size());
}

TEST(BinpackReaderTest, BlockIndexAndMaxBlocks) {
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint64_t> sizes;
    for (std::uint64_t b = 0; b < 3; ++b) {
        std::vector<std::vector<std::uint8_t>> chains;
        for (std::uint64_t c = 0; c <= b; ++c) {
            const Game game = play_game(kKiwipete, 0xb10c0000ULL + b * 10U + c, 12, ScoreKind::Wide);
            chains.push_back(whole_game_chain(game, 12).encode());
        }
        const auto block = binpack::encode_block(chains);
        sizes.push_back(block.size());
        bytes.insert(bytes.end(), block.begin(), block.end());
    }
    TempFile file("block_index");
    file.write(bytes);

    auto all = data::BinpackFile::open(file.str());
    ASSERT_TRUE(all) << all.error();
    EXPECT_TRUE(all.value().covers_whole_file());
    EXPECT_EQ(all.value().size_bytes(), bytes.size());
    ASSERT_EQ(all.value().blocks().size(), 3U);
    std::uint64_t offset = 0;
    for (std::size_t b = 0; b < 3; ++b) {
        EXPECT_EQ(all.value().blocks()[b].offset, offset);
        EXPECT_EQ(all.value().blocks()[b].payload_size + data::kBinpackBlockHeaderSize, sizes[b]);
        offset += sizes[b];
    }

    auto partial = data::BinpackFile::open(file.str(), 2);
    ASSERT_TRUE(partial) << partial.error();
    EXPECT_FALSE(partial.value().covers_whole_file());
    EXPECT_EQ(partial.value().blocks().size(), 2U);
}

// ---------------------------------------------------------------------------------------------
// (2) En passant is set only when a legal capture exists
// ---------------------------------------------------------------------------------------------

TEST(BinpackReaderTest, LegalEnPassantStaysSet) {
    const Game game = scripted_game(kEnPassantFen, {"d7d5", "e5d6", "e8f8", "e1e2"}, 1);
    const ChainSpec chain = whole_game_chain(game, game.moves.size());

    TempFile file("ep_legal");
    file.write(binpack::encode_block({chain.encode()}));
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();
    ASSERT_TRUE(chain_matches(chain, decoded.value(), 0));
    EXPECT_EQ(decoded.value()[1].en_passant, square(3, 5));
    EXPECT_EQ(decoded.value()[1].move.kind(), MoveKind::EnPassant);
    EXPECT_TRUE(decoded.value()[1].move_is_capture);
}

bool decodes_to_game(const Result<std::vector<data::BinpackRecord>>& decoded, const Game& game) {
    if (!decoded) return false;
    const std::vector<data::BinpackRecord>& records = decoded.value();
    if (records.size() != game.moves.size()) return false;
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (records[i].move != game.moves[i] || records[i].score != game.scores[i]) return false;
    }
    return true;
}

// The double push leaves a pseudo-legal en-passant capture that would expose the king, so the
// format does not set the square. The stream written under the correct convention decodes, and a
// stream written as if the square were set (different bit widths for the capturing pawn's next
// move) does not decode to the same moves.
TEST(BinpackReaderTest, IllegalEnPassantCapturePinnedPawn) {
    const Game game =
        scripted_game(kPinnedFen, {"d7d5", "e5e6", "e8e6", "e1d1", "g8f7"}, 1);
    Position after_push = game.start;
    after_push.make_move(game.moves[0]);
    ASSERT_EQ(after_push.en_passant_square(), kNoSquare);

    const ChainSpec chain = whole_game_chain(game, game.moves.size());
    const std::vector<std::uint8_t> correct = chain.encode();
    const std::vector<std::uint8_t> naive = chain.encode(true);
    EXPECT_NE(correct, naive);

    TempFile file("ep_pinned");
    file.write(binpack::encode_block({correct}));
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();
    ASSERT_TRUE(chain_matches(chain, decoded.value(), 0));
    EXPECT_EQ(decoded.value()[1].en_passant, kNoSquare);
    EXPECT_EQ(decoded.value()[1].move, game.moves[1]);
    EXPECT_TRUE(decodes_to_game(decoded, game));

    TempFile naive_file("ep_pinned_naive");
    naive_file.write(binpack::encode_block({naive}));
    EXPECT_FALSE(decodes_to_game(decode_file(naive_file.str()), game))
        << "a stream that counts the illegal en-passant capture must not decode to the same moves";
}

TEST(BinpackReaderTest, IllegalEnPassantCaptureKingInCheck) {
    const Game game =
        scripted_game(kDiscoveredCheckFen, {"d7d5", "g4g3", "h8g8", "e5e6", "c8e6"}, 0);
    Position after_push = game.start;
    after_push.make_move(game.moves[0]);
    ASSERT_TRUE(after_push.in_check());
    ASSERT_EQ(after_push.en_passant_square(), kNoSquare);

    const ChainSpec chain = whole_game_chain(game, game.moves.size());
    TempFile file("ep_check");
    file.write(binpack::encode_block({chain.encode()}));
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();
    ASSERT_TRUE(chain_matches(chain, decoded.value(), 0));
    EXPECT_EQ(decoded.value()[1].en_passant, kNoSquare);
    EXPECT_TRUE(decoded.value()[1].in_check);
    EXPECT_TRUE(decodes_to_game(decoded, game));
}

// A chain whose stem is the position right after such a double push: the stem carries no
// en-passant pawn code.
TEST(BinpackReaderTest, StemAfterIllegalEnPassantPush) {
    const Game game = scripted_game("4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
                                    {"e5e6", "e8e6", "e1d1", "g8f7"}, -1);
    ASSERT_EQ(game.start.en_passant_square(), kNoSquare);
    const ChainSpec chain = whole_game_chain(game, game.moves.size());
    TempFile file("ep_stem");
    file.write(binpack::encode_block({chain.encode()}));
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();
    ASSERT_TRUE(chain_matches(chain, decoded.value(), 0));
    EXPECT_EQ(decoded.value()[0].en_passant, kNoSquare);
    EXPECT_TRUE(decodes_to_game(decoded, game));
}

// ---------------------------------------------------------------------------------------------
// (3) Corruption
// ---------------------------------------------------------------------------------------------

// Bytes of a one-block file holding one chain, and the offset of its first movetext byte
// (block header 8 + stem 32 + count 2).
constexpr std::size_t kFirstMovetextByte = 8 + 32 + 2;

std::vector<std::uint8_t> two_block_file(std::vector<std::uint64_t>& offsets) {
    std::vector<std::uint8_t> bytes;
    for (std::uint64_t b = 0; b < 2; ++b) {
        offsets.push_back(bytes.size());
        const Game game = play_game(kKiwipete, 0xbad00000ULL + b, 10, ScoreKind::Wide);
        const auto block = binpack::encode_block({whole_game_chain(game, 10).encode()});
        bytes.insert(bytes.end(), block.begin(), block.end());
    }
    return bytes;
}

TEST(BinpackCorruptionTest, BadMagicNamesTheByteOffset) {
    std::vector<std::uint64_t> offsets;
    const std::vector<std::uint8_t> good = two_block_file(offsets);
    for (const std::uint64_t offset : offsets) {
        std::vector<std::uint8_t> bytes = good;
        bytes[static_cast<std::size_t>(offset)] = static_cast<std::uint8_t>('X');
        TempFile file("bad_magic_" + std::to_string(offset));
        file.write(bytes);
        auto opened = data::BinpackFile::open(file.str());
        ASSERT_FALSE(opened);
        expect_error_at(opened.error(), file.str(), offset);
        EXPECT_NE(opened.error().find("bad block magic"), std::string::npos) << opened.error();
    }
}

TEST(BinpackCorruptionTest, TruncatedBlockAndHeader) {
    std::vector<std::uint64_t> offsets;
    const std::vector<std::uint8_t> good = two_block_file(offsets);

    std::vector<std::uint8_t> cut(good.begin(), good.end() - 5);
    TempFile cut_file("truncated_block");
    cut_file.write(cut);
    auto opened = data::BinpackFile::open(cut_file.str());
    ASSERT_FALSE(opened);
    expect_error_at(opened.error(), cut_file.str(), offsets[1]);
    EXPECT_NE(opened.error().find("truncated block"), std::string::npos) << opened.error();

    std::vector<std::uint8_t> trailing = good;
    trailing.insert(trailing.end(), {'B', 'I', 'N'});
    TempFile trailing_file("truncated_header");
    trailing_file.write(trailing);
    auto opened_trailing = data::BinpackFile::open(trailing_file.str());
    ASSERT_FALSE(opened_trailing);
    expect_error_at(opened_trailing.error(), trailing_file.str(), good.size());
    EXPECT_NE(opened_trailing.error().find("truncated block header"), std::string::npos)
        << opened_trailing.error();
}

TEST(BinpackCorruptionTest, MissingAndEmptyFiles) {
    TempFile missing("missing");
    auto absent = data::BinpackFile::open(missing.str());
    ASSERT_FALSE(absent);
    EXPECT_NE(absent.error().find("cannot open"), std::string::npos) << absent.error();

    TempFile empty("empty");
    empty.write({});
    auto none = data::BinpackFile::open(empty.str());
    ASSERT_FALSE(none);
    EXPECT_NE(none.error().find("no blocks"), std::string::npos) << none.error();
}

TEST(BinpackCorruptionTest, PieceIndexOutOfRange) {
    // Black has three pieces after the stem move, so a 2-bit piece index of 3 is invalid.
    const Game game = scripted_game("r3k3/p7/8/8/8/8/P7/4K3 w - - 0 1", {"e1d1", "a7a6"}, 0);
    std::vector<std::uint8_t> bytes =
        binpack::encode_block({whole_game_chain(game, game.moves.size()).encode()});
    bytes[kFirstMovetextByte] = static_cast<std::uint8_t>(bytes[kFirstMovetextByte] | 0xC0U);
    TempFile file("piece_index");
    file.write(bytes);
    auto decoded = decode_file(file.str());
    ASSERT_FALSE(decoded);
    expect_error_at(decoded.error(), file.str(), kFirstMovetextByte);
    EXPECT_NE(decoded.error().find("piece index 3 out of range"), std::string::npos)
        << decoded.error();
}

TEST(BinpackCorruptionTest, MoveIndexOutOfRange) {
    // The lone black king on a8 has three destinations, so a 2-bit move index of 3 is invalid.
    const Game game = scripted_game("k7/8/8/8/8/8/8/4K2R w - - 0 1", {"h1h2", "a8a7"}, 0);
    std::vector<std::uint8_t> bytes =
        binpack::encode_block({whole_game_chain(game, game.moves.size()).encode()});
    bytes[kFirstMovetextByte] = static_cast<std::uint8_t>(bytes[kFirstMovetextByte] | 0xC0U);
    TempFile file("move_index");
    file.write(bytes);
    auto decoded = decode_file(file.str());
    ASSERT_FALSE(decoded);
    expect_error_at(decoded.error(), file.str(), kFirstMovetextByte);
    EXPECT_NE(decoded.error().find("king move index out of range"), std::string::npos)
        << decoded.error();
}

TEST(BinpackCorruptionTest, TruncatedChainAndOverlongCount) {
    TempFile short_file("short_chain");
    short_file.write(binpack::wrap_block(std::vector<std::uint8_t>(20, 0)));
    auto short_decoded = decode_file(short_file.str());
    ASSERT_FALSE(short_decoded);
    expect_error_at(short_decoded.error(), short_file.str(), 8);
    EXPECT_NE(short_decoded.error().find("truncated chain"), std::string::npos)
        << short_decoded.error();

    const Game game = scripted_game("k7/8/8/8/8/8/8/4K2R w - - 0 1", {"h1h2", "a8a7"}, 0);
    std::vector<std::uint8_t> chain = whole_game_chain(game, game.moves.size()).encode();
    chain[32] = 0;
    chain[33] = 200;  // announces 200 movetext entries; the bit stream holds one
    TempFile count_file("overlong_count");
    count_file.write(binpack::wrap_block(chain));
    auto count_decoded = decode_file(count_file.str());
    ASSERT_FALSE(count_decoded);
    EXPECT_NE(count_decoded.error().find("binpack error in " + count_file.str()),
              std::string::npos)
        << count_decoded.error();
    EXPECT_NE(count_decoded.error().find("at byte offset"), std::string::npos)
        << count_decoded.error();
}

// ---------------------------------------------------------------------------------------------
// (4) BinpackLoader
// ---------------------------------------------------------------------------------------------

using Loader = trainer::BinpackLoader;

// Blocks of single-game chains. The last `marker_blocks` blocks carry the marker score.
std::vector<std::uint8_t> loader_file_bytes(std::size_t blocks, std::size_t chains_per_block,
                                            std::size_t marker_blocks, std::uint64_t seed) {
    const std::array<std::string, 3> starts = {std::string(kStartFen), kKiwipete, kPawnRace};
    Rng rng(seed);
    std::vector<std::uint8_t> bytes;
    for (std::size_t b = 0; b < blocks; ++b) {
        const bool marker = b >= blocks - marker_blocks;
        std::vector<std::vector<std::uint8_t>> chains;
        for (std::size_t c = 0; c < chains_per_block; ++c) {
            const Game game = play_game(starts[(b * chains_per_block + c) % starts.size()],
                                        rng.next(), 24,
                                        marker ? ScoreKind::Marker : ScoreKind::Training);
            chains.push_back(whole_game_chain(game, 24).encode());
        }
        const auto block = binpack::encode_block(chains);
        bytes.insert(bytes.end(), block.begin(), block.end());
    }
    return bytes;
}

Loader::Options loader_options(const std::string& path) {
    Loader::Options options;
    options.paths = {path};
    options.batch_size = 8;
    options.shuffle_capacity = 32;
    options.prefetch_batches = 2;
    options.threads = 1;
    options.cycle = false;
    options.seed = 0x7357;
    return options;
}

struct Collected {
    std::vector<trainer::SparseBatch> batches;
    Loader::Stats stats;
    std::string error;
    std::size_t training_blocks = 0;
};

Collected collect_finite(const Loader::Options& options) {
    Collected out;
    Loader loader;
    const auto started = loader.start(options);
    if (!started) {
        out.error = started.error();
        return out;
    }
    out.training_blocks = loader.training_blocks();
    trainer::SparseBatch batch;
    while (loader.next_batch(batch)) out.batches.push_back(batch);
    out.error = loader.error();
    out.stats = loader.stats();
    loader.stop();
    return out;
}

bool same_batch(const trainer::SparseBatch& a, const trainer::SparseBatch& b) {
    if (a.targets != b.targets || a.features.size() != b.features.size()) return false;
    for (std::size_t i = 0; i < a.features.size(); ++i) {
        const data::DecodedFeatures& x = a.features[i];
        const data::DecodedFeatures& y = b.features[i];
        if (x.count != y.count || x.stack != y.stack || x.stm_bucket != y.stm_bucket ||
            x.stm_shared != y.stm_shared || x.nstm_bucket != y.nstm_bucket ||
            x.nstm_shared != y.nstm_shared) {
            return false;
        }
    }
    return true;
}

bool same_stream(const Collected& a, const Collected& b) {
    if (a.batches.size() != b.batches.size()) return false;
    for (std::size_t i = 0; i < a.batches.size(); ++i) {
        if (!same_batch(a.batches[i], b.batches[i])) return false;
    }
    return true;
}

struct Tally {
    std::uint64_t seen = 0;
    std::uint64_t kept = 0;
    std::uint64_t no_score = 0;
    std::uint64_t in_check = 0;
    std::uint64_t tactical = 0;
    std::uint64_t max_score = 0;
};

// Independent restatement of the documented filter order: each dropped position is counted once,
// under the first filter that rejects it.
Tally tally_records(const Loader::Options& options, const std::vector<data::BinpackRecord>& records) {
    Tally tally;
    for (const data::BinpackRecord& record : records) {
        ++tally.seen;
        if (options.drop_no_score && record.score == data::kBinpackScoreNone) {
            ++tally.no_score;
        } else if (options.drop_in_check && record.in_check) {
            ++tally.in_check;
        } else if (options.drop_capture_or_promotion &&
                   (record.move_is_capture || record.move_is_promotion)) {
            ++tally.tactical;
        } else if (options.max_abs_score > 0 && record.score != data::kBinpackScoreNone &&
                   std::abs(static_cast<int>(record.score)) > options.max_abs_score) {
            ++tally.max_score;
        } else {
            ++tally.kept;
        }
    }
    return tally;
}

TEST(BinpackLoaderTest, BatchStreamIsIndependentOfThreadCount) {
    TempFile file("loader_threads");
    file.write(loader_file_bytes(8, 3, 0, 0x1111));

    Loader::Options options = loader_options(file.str());
    options.threads = 1;
    const Collected one = collect_finite(options);
    options.threads = 4;
    const Collected four = collect_finite(options);
    ASSERT_TRUE(one.error.empty()) << one.error;
    ASSERT_TRUE(four.error.empty()) << four.error;
    ASSERT_GE(one.batches.size(), 3U);
    ASSERT_EQ(one.batches.size(), four.batches.size());
    for (std::size_t i = 0; i < one.batches.size(); ++i) {
        EXPECT_EQ(one.batches[i].size(), options.batch_size);
        EXPECT_TRUE(same_batch(one.batches[i], four.batches[i])) << "batch " << i;
    }
    EXPECT_EQ(one.stats.kept, four.stats.kept);
    EXPECT_EQ(one.stats.positions_seen, four.stats.positions_seen);
    EXPECT_EQ(one.stats.blocks_decoded, four.stats.blocks_decoded);

    options.seed ^= 0x5555aaaaULL;
    const Collected other_seed = collect_finite(options);
    ASSERT_TRUE(other_seed.error.empty()) << other_seed.error;
    EXPECT_FALSE(same_stream(one, other_seed)) << "a different seed must change the batch stream";
}

TEST(BinpackLoaderTest, FilterCountersMatchIndependentTally) {
    TempFile file("loader_filters");
    file.write(loader_file_bytes(6, 4, 0, 0x2222));
    auto decoded = decode_file(file.str());
    ASSERT_TRUE(decoded) << decoded.error();

    Loader::Options options = loader_options(file.str());
    options.threads = 2;
    options.max_abs_score = 300;
    const Tally expected = tally_records(options, decoded.value());
    const Collected run = collect_finite(options);
    ASSERT_TRUE(run.error.empty()) << run.error;
    EXPECT_EQ(run.stats.blocks_decoded, 6U);
    EXPECT_EQ(run.stats.positions_seen, expected.seen);
    EXPECT_EQ(run.stats.kept, expected.kept);
    EXPECT_EQ(run.stats.dropped_no_score, expected.no_score);
    EXPECT_EQ(run.stats.dropped_in_check, expected.in_check);
    EXPECT_EQ(run.stats.dropped_capture_or_promotion, expected.tactical);
    EXPECT_EQ(run.stats.dropped_max_score, expected.max_score);
    EXPECT_EQ(run.stats.kept + run.stats.dropped_no_score + run.stats.dropped_in_check +
                  run.stats.dropped_capture_or_promotion + run.stats.dropped_max_score,
              run.stats.positions_seen);
    EXPECT_GT(expected.no_score, 0U);
    EXPECT_GT(expected.tactical, 0U);
    EXPECT_GT(expected.max_score, 0U);
    EXPECT_GT(expected.kept, 2U * options.batch_size);
    EXPECT_EQ(run.batches.size(), expected.kept / options.batch_size);

    options.drop_no_score = false;
    options.drop_in_check = false;
    options.drop_capture_or_promotion = false;
    options.max_abs_score = 0;
    const Collected unfiltered = collect_finite(options);
    ASSERT_TRUE(unfiltered.error.empty()) << unfiltered.error;
    EXPECT_EQ(unfiltered.stats.kept, unfiltered.stats.positions_seen);
    EXPECT_EQ(unfiltered.stats.positions_seen, expected.seen);
    EXPECT_EQ(unfiltered.stats.dropped_no_score, 0U);
    EXPECT_EQ(unfiltered.stats.dropped_in_check, 0U);
    EXPECT_EQ(unfiltered.stats.dropped_capture_or_promotion, 0U);
    EXPECT_EQ(unfiltered.stats.dropped_max_score, 0U);
}

TEST(BinpackLoaderTest, ValidationBlocksNeverAppearInTrainingBatches) {
    constexpr std::size_t kBlocks = 7;
    constexpr std::size_t kValidationBlocks = 2;
    TempFile file("loader_validation");
    file.write(loader_file_bytes(kBlocks, 3, kValidationBlocks, 0x3333));
    auto blocks = decode_blocks(file.str());
    ASSERT_TRUE(blocks) << blocks.error();
    ASSERT_EQ(blocks.value().size(), kBlocks);

    // With score_weight 1 the target is the expectation of the score: about 0.98 for the marker
    // score and at most about 0.52 for any training score.
    Loader::Options options = loader_options(file.str());
    options.score_weight = 1.0f;
    options.threads = 3;
    options.validation_file = file.str();
    options.validation_blocks = kValidationBlocks;

    std::uint64_t training_seen = 0;
    for (std::size_t b = 0; b < kBlocks - kValidationBlocks; ++b) {
        training_seen += blocks.value()[b].size();
    }
    std::vector<data::BinpackRecord> validation_records;
    for (std::size_t b = kBlocks - kValidationBlocks; b < kBlocks; ++b) {
        validation_records.insert(validation_records.end(), blocks.value()[b].begin(),
                                  blocks.value()[b].end());
    }
    const Tally validation_tally = tally_records(options, validation_records);
    ASSERT_GT(validation_tally.kept, 0U);

    const Collected finite = collect_finite(options);
    ASSERT_TRUE(finite.error.empty()) << finite.error;
    EXPECT_EQ(finite.training_blocks, kBlocks - kValidationBlocks);
    EXPECT_EQ(finite.stats.blocks_decoded, kBlocks - kValidationBlocks);
    EXPECT_EQ(finite.stats.positions_seen, training_seen);
    ASSERT_GE(finite.batches.size(), 2U);
    for (const trainer::SparseBatch& batch : finite.batches) {
        for (const float target : batch.targets) EXPECT_LT(target, 0.9f);
    }

    options.cycle = true;
    Loader loader;
    const auto started = loader.start(options);
    ASSERT_TRUE(started) << started.error();
    trainer::SparseBatch batch;
    for (int i = 0; i < 40; ++i) {
        ASSERT_TRUE(loader.next_batch(batch)) << loader.error();
        for (const float target : batch.targets) EXPECT_LT(target, 0.9f);
    }
    loader.stop();
    EXPECT_TRUE(loader.error().empty()) << loader.error();

    // The validation positions come from the reserved blocks only.
    auto few = Loader::load_validation(options, 5);
    ASSERT_TRUE(few) << few.error();
    EXPECT_EQ(few.value().size(), std::min<std::size_t>(5, validation_tally.kept));
    auto all = Loader::load_validation(options, 100000);
    ASSERT_TRUE(all) << all.error();
    EXPECT_EQ(all.value().size(), validation_tally.kept);
    for (const data::PackedPosition& position : all.value()) {
        EXPECT_EQ(position.bt4_q, kMarkerScore);
    }
}

TEST(BinpackLoaderTest, RejectsInconsistentValidationSplit) {
    TempFile file("loader_bad_split");
    file.write(loader_file_bytes(3, 2, 0, 0x4444));

    Loader::Options options = loader_options(file.str());
    options.validation_file = file.str();
    options.validation_blocks = 3;  // covers the whole file
    Loader loader;
    EXPECT_FALSE(loader.start(options));

    options.validation_blocks = 0;  // file set without a block count
    EXPECT_FALSE(loader.start(options));

    options.validation_file.clear();
    options.validation_blocks = 1;  // count set without a file
    EXPECT_FALSE(loader.start(options));

    options.validation_blocks = 0;
    auto no_split = Loader::load_validation(options, 5);
    EXPECT_FALSE(no_split);
}

}  // namespace
}  // namespace mm::test
