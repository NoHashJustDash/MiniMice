// SPDX-License-Identifier: AGPL-3.0-or-later
//
// End-to-end UCI protocol tests: they drive cli::CommandLoop line by line with a small random
// test network and inspect the text the engine prints. Every search here is tiny (small depth or
// node count, or an explicit stop) so each test stays well under a second.
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <ostream>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "board/movegen.h"
#include "cli/command_loop.h"
#include "nnue/network.h"
#include "search/search.h"
#include "search/tt.h"

namespace mm::test {
namespace {

// A stream buffer whose reads and writes are serialised, so a test can look at the output while
// search threads are still printing into it.
class SyncBuf final : public std::streambuf {
   public:
    [[nodiscard]] std::string text() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return data_;
    }
    void reset() {
        const std::lock_guard<std::mutex> lock(mutex_);
        data_.clear();
    }

   protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        const std::lock_guard<std::mutex> lock(mutex_);
        data_.push_back(traits_type::to_char_type(ch));
        return ch;
    }
    std::streamsize xsputn(const char* s, std::streamsize count) override {
        const std::lock_guard<std::mutex> lock(mutex_);
        data_.append(s, static_cast<std::size_t>(count));
        return count;
    }

   private:
    mutable std::mutex mutex_;
    std::string data_;
};

constexpr std::uint64_t kNetSeed = 0x5eed0123456789abULL;

struct Harness {
    Harness() : out(&buf), loop(out) { loop.set_network(nnue::Network::make_test_random(kNetSeed)); }

    [[nodiscard]] std::string text() const { return buf.text(); }

    SyncBuf buf;
    std::ostream out;
    cli::CommandLoop loop;
};

using Status = cli::CommandLoop::Status;

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) lines.push_back(line);
    return lines;
}

std::vector<std::string> split_words(const std::string& text) {
    std::vector<std::string> words;
    std::istringstream stream(text);
    std::string word;
    while (stream >> word) words.push_back(word);
    return words;
}

bool starts_with(const std::string& text, std::string_view prefix) {
    return text.rfind(prefix, 0) == 0;
}

bool contains_line(const std::string& text, std::string_view wanted) {
    for (const std::string& line : split_lines(text)) {
        if (line == wanted) return true;
    }
    return false;
}

std::size_t count_lines_with_prefix(const std::string& text, std::string_view prefix) {
    std::size_t count = 0;
    for (const std::string& line : split_lines(text)) {
        if (starts_with(line, prefix)) ++count;
    }
    return count;
}

// The move token of the single "bestmove" line, or an empty string if there is not exactly one.
std::string single_bestmove_token(const std::string& text) {
    std::string token;
    std::size_t count = 0;
    for (const std::string& line : split_lines(text)) {
        if (!starts_with(line, "bestmove ")) continue;
        ++count;
        const std::vector<std::string> words = split_words(line);
        if (words.size() >= 2) token = words[1];
    }
    return count == 1 ? token : std::string{};
}

// Waits for the search to finish and checks that exactly one bestmove line was printed and that
// its move is legal in the loop's current position.
void expect_legal_bestmove(Harness& harness) {
    harness.loop.wait_for_search();
    const std::string text = harness.text();
    ASSERT_EQ(count_lines_with_prefix(text, "bestmove "), 1U) << text;
    const std::string token = single_bestmove_token(text);
    ASSERT_FALSE(token.empty()) << text;
    ASSERT_NE(token, "0000") << text;
    const auto parsed = parse_uci_move(harness.loop.position(), token, harness.loop.chess960());
    ASSERT_TRUE(parsed) << token << ": " << parsed.error() << "\n" << text;
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

void expect_critical_error(std::string_view line, std::string_view command) {
    Harness harness;
    EXPECT_EQ(harness.loop.execute(line), Status::Failed) << line;
    const std::string expected = "info string CRITICAL ERROR " + std::string(command) + ": ";
    const std::string text = harness.text();
    EXPECT_TRUE(starts_with(text, expected)) << "Line: " << line << "\nOutput: " << text;
}

void expect_accepted(Harness& harness, std::string_view line) {
    EXPECT_EQ(harness.loop.execute(line), Status::Continue) << line << "\n" << harness.text();
}

TEST(UciTest, UciListsIdOptionsAndUciok) {
    Harness harness;
    ASSERT_EQ(harness.loop.execute("uci"), Status::Continue);
    const std::string text = harness.text();
    const std::vector<std::string> lines = split_lines(text);
    ASSERT_FALSE(lines.empty());

    EXPECT_TRUE(starts_with(lines.front(), "id name MiniMice")) << lines.front();
    EXPECT_EQ(count_lines_with_prefix(text, "id author "), 1U);
    EXPECT_EQ(lines.back(), "uciok");
    EXPECT_EQ(count_lines_with_prefix(text, "uciok"), 1U);

    EXPECT_TRUE(contains_line(text, "option name Hash type spin default " +
                                        std::to_string(search::kDefaultHashMb) + " min " +
                                        std::to_string(search::kMinHashMb) + " max " +
                                        std::to_string(search::kMaxHashMb)));
    EXPECT_TRUE(contains_line(text, "option name Threads type spin default 1 min 1 max " +
                                        std::to_string(search::kMaxThreads)));
    EXPECT_TRUE(contains_line(
        text, "option name Move Overhead type spin default " +
                  std::to_string(search::kDefaultMoveOverheadMs) + " min " +
                  std::to_string(search::kMinMoveOverheadMs) + " max " +
                  std::to_string(search::kMaxMoveOverheadMs)));
    EXPECT_TRUE(contains_line(
        text, "option name MultiPV type spin default 1 min 1 max " +
                  std::to_string(search::kMaxMultiPv)));
    EXPECT_TRUE(contains_line(text, "option name Ponder type check default false"));
    EXPECT_TRUE(contains_line(text, "option name UCI_Chess960 type check default false"));
    EXPECT_TRUE(contains_line(text, "option name Clear Hash type button"));
    EXPECT_TRUE(contains_line(text, "option name Large Pages type check default false"));
    EXPECT_TRUE(contains_line(text, "option name EvalFile type string default <empty>"));
}

TEST(UciTest, IsreadyAnswersReadyok) {
    Harness harness;
    ASSERT_EQ(harness.loop.execute("isready"), Status::Continue);
    EXPECT_EQ(harness.text(), "readyok\n");
}

TEST(UciTest, EmptyLineIsIgnored) {
    Harness harness;
    EXPECT_EQ(harness.loop.execute(""), Status::Continue);
    EXPECT_EQ(harness.loop.execute("   "), Status::Continue);
    EXPECT_TRUE(harness.text().empty());
}

TEST(UciTest, SetoptionAcceptsValidValues) {
    Harness harness;
    expect_accepted(harness, "setoption name Hash value 1");
    expect_accepted(harness, "setoption name Hash value 4");
    expect_accepted(harness, "setoption name hash value 2");  // names are case-insensitive
    expect_accepted(harness, "setoption name Threads value 2");
    expect_accepted(harness, "setoption name Threads value 1");
    expect_accepted(harness, "setoption name Move Overhead value 0");
    expect_accepted(harness, "setoption name Move Overhead value " +
                                 std::to_string(search::kMaxMoveOverheadMs));
    expect_accepted(harness, "setoption name MultiPV value 1");
    expect_accepted(harness, "setoption name MultiPV value " +
                                 std::to_string(search::kMaxMultiPv));
    expect_accepted(harness, "setoption name MultiPV value 1");
    expect_accepted(harness, "setoption name Ponder value true");
    expect_accepted(harness, "setoption name Ponder value false");
    expect_accepted(harness, "setoption name UCI_Chess960 value true");
    EXPECT_TRUE(harness.loop.chess960());
    expect_accepted(harness, "setoption name UCI_Chess960 value false");
    EXPECT_FALSE(harness.loop.chess960());
    expect_accepted(harness, "setoption name Clear Hash");
    EXPECT_TRUE(harness.text().empty()) << harness.text();
}

TEST(UciTest, SetoptionRejectsInvalidValuesLoudly) {
    expect_critical_error("setoption name Hash value 0", "setoption");
    expect_critical_error("setoption name Hash value " + std::to_string(search::kMaxHashMb + 1),
                          "setoption");
    expect_critical_error("setoption name Hash value -4", "setoption");
    expect_critical_error("setoption name Hash value lots", "setoption");
    expect_critical_error("setoption name Hash value 1 2", "setoption");
    expect_critical_error("setoption name Hash", "setoption");

    expect_critical_error("setoption name Threads value 0", "setoption");
    expect_critical_error("setoption name Threads value " +
                              std::to_string(search::kMaxThreads + 1),
                          "setoption");
    expect_critical_error("setoption name Threads value two", "setoption");

    expect_critical_error("setoption name Move Overhead value -1", "setoption");
    expect_critical_error("setoption name Move Overhead value " +
                              std::to_string(search::kMaxMoveOverheadMs + 1),
                          "setoption");
    expect_critical_error("setoption name Move Overhead value fast", "setoption");

    expect_critical_error("setoption name MultiPV value 0", "setoption");
    expect_critical_error("setoption name MultiPV value " +
                              std::to_string(search::kMaxMultiPv + 1),
                          "setoption");
    expect_critical_error("setoption name MultiPV value many", "setoption");

    expect_critical_error("setoption name Ponder value maybe", "setoption");
    expect_critical_error("setoption name UCI_Chess960 value 1", "setoption");
    expect_critical_error("setoption name Large Pages value perhaps", "setoption");
    expect_critical_error("setoption name Clear Hash value 1", "setoption");
    expect_critical_error("setoption name EvalFile value no_such_network_file.nnue", "setoption");

    expect_critical_error("setoption name NoSuchOption value 3", "setoption");
    expect_critical_error("setoption value 3", "setoption");
    expect_critical_error("setoption", "setoption");
}

TEST(UciTest, UnknownCommandFailsLoudly) {
    expect_critical_error("frobnicate now", "frobnicate");
}

TEST(UciTest, PositionStartposAndFenWithMoves) {
    Harness harness;
    expect_accepted(harness, "position startpos moves e2e4 e7e5 g1f3");
    EXPECT_EQ(harness.loop.position().piece_at(square(5, 2)),
              (Piece{.type = PieceType::Knight, .color = Color::White}));
    EXPECT_EQ(harness.loop.position().fullmove_number(), 2);

    expect_accepted(harness,
                    "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 moves "
                    "d2d4 d7d5");
    EXPECT_EQ(harness.loop.position().piece_at(square(3, 3)),
              (Piece{.type = PieceType::Pawn, .color = Color::White}));
    EXPECT_EQ(harness.loop.position().piece_at(square(3, 4)),
              (Piece{.type = PieceType::Pawn, .color = Color::Black}));
    EXPECT_TRUE(harness.text().empty()) << harness.text();
}

TEST(UciTest, GoDepthPrintsLegalBestmove) {
    Harness harness;
    expect_accepted(harness, "position startpos moves e2e4 c7c5");
    expect_accepted(harness, "go depth 4");
    expect_legal_bestmove(harness);
    const std::string text = harness.text();
    EXPECT_GE(count_lines_with_prefix(text, "info depth "), 1U) << text;
}

TEST(UciTest, GoDepthFromFenPosition) {
    Harness harness;
    expect_accepted(harness,
                    "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    expect_accepted(harness, "go depth 3");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoNodesStopsAndPrintsLegalBestmove) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go nodes 3000");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoMovetimeFinishesInTime) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    const auto begin = std::chrono::steady_clock::now();
    expect_accepted(harness, "go movetime 150");
    expect_legal_bestmove(harness);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - begin);
    EXPECT_LT(elapsed.count(), 2000);
}

TEST(UciTest, GoWithClockFinishesAndPrintsBestmove) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go wtime 400 btime 400 winc 0 binc 0 movestogo 1 depth 3");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoWithNegativeClockStillMoves) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go wtime -30 btime 400 winc -5 binc 0");
    expect_legal_bestmove(harness);
}

TEST(UciTest, PositionWithEmptyMoveListIsAccepted) {
    Harness harness;
    expect_accepted(harness, "position startpos moves");
    EXPECT_EQ(harness.loop.position().fullmove_number(), 1);
    expect_accepted(harness, "go depth 2");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoInfiniteRunsUntilStop) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go infinite");
    sleep_ms(60);
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 0U) << harness.text();

    // While searching, only uci/isready/stop/ponderhit/quit are accepted.
    expect_accepted(harness, "isready");
    EXPECT_EQ(harness.loop.execute("ucinewgame"), Status::Failed);
    EXPECT_NE(harness.text().find("search in progress"), std::string::npos) << harness.text();

    expect_accepted(harness, "stop");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoWithoutLimitFailsLoudly) {
    expect_critical_error("go", "go");
    expect_critical_error("go depth 0", "go");
    expect_critical_error("go depth 3 depth 4", "go");
    expect_critical_error("go depth", "go");
    expect_critical_error("go bogus 3", "go");
}

TEST(UciTest, GoPonderThenPonderhitThenStop) {
    Harness harness;
    expect_accepted(harness, "position startpos moves e2e4 e7e5");
    expect_accepted(harness, "go ponder wtime 60000 btime 60000 winc 0 binc 0");
    sleep_ms(60);
    // UCI forbids a bestmove before ponderhit or stop.
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 0U) << harness.text();

    expect_accepted(harness, "ponderhit");
    sleep_ms(30);
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 0U) << harness.text();

    expect_accepted(harness, "stop");
    expect_legal_bestmove(harness);
}

TEST(UciTest, GoPonderThenStopWithoutPonderhit) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go ponder depth 2");
    sleep_ms(60);
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 0U) << harness.text();
    expect_accepted(harness, "stop");
    expect_legal_bestmove(harness);
}

TEST(UciTest, PonderhitWithoutPonderSearchFailsLoudly) {
    expect_critical_error("ponderhit", "ponderhit");
}

TEST(UciTest, QuitDuringSearchStopsAndPrintsBestmove) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go infinite");
    sleep_ms(40);
    EXPECT_EQ(harness.loop.execute("quit"), Status::Quit);
    const std::string text = harness.text();
    EXPECT_EQ(count_lines_with_prefix(text, "bestmove "), 1U) << text;
}

TEST(UciTest, UcinewgameThenSearchStillWorks) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go depth 3");
    expect_legal_bestmove(harness);

    harness.buf.reset();
    expect_accepted(harness, "ucinewgame");
    expect_accepted(harness, "isready");
    expect_accepted(harness, "position startpos moves d2d4");
    expect_accepted(harness, "go depth 3");
    expect_legal_bestmove(harness);
}

TEST(UciTest, MultiPvThreeLinesWithDistinctMoves) {
    Harness harness;
    expect_accepted(harness, "setoption name MultiPV value 3");
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go depth 4");
    expect_legal_bestmove(harness);

    // For each multipv index keep the first pv move of its last exact (non-bound) line.
    std::map<int, std::string> first_move;
    std::map<int, int> depth_of;
    for (const std::string& line : split_lines(harness.text())) {
        if (!starts_with(line, "info depth ")) continue;
        if (line.find("lowerbound") != std::string::npos ||
            line.find("upperbound") != std::string::npos) {
            continue;
        }
        const std::vector<std::string> words = split_words(line);
        int depth = 0;
        int multipv = 0;
        std::string move;
        for (std::size_t i = 0; i + 1 < words.size(); ++i) {
            if (words[i] == "depth") depth = std::stoi(words[i + 1]);
            if (words[i] == "multipv") multipv = std::stoi(words[i + 1]);
            if (words[i] == "pv") {
                move = words[i + 1];
                break;
            }
        }
        if (multipv < 1 || move.empty()) continue;
        if (depth >= depth_of[multipv]) {
            depth_of[multipv] = depth;
            first_move[multipv] = move;
        }
    }

    ASSERT_EQ(first_move.count(1), 1U) << harness.text();
    ASSERT_EQ(first_move.count(2), 1U) << harness.text();
    ASSERT_EQ(first_move.count(3), 1U) << harness.text();
    EXPECT_EQ(first_move.size(), 3U) << harness.text();
    const std::set<std::string> distinct{first_move[1], first_move[2], first_move[3]};
    EXPECT_EQ(distinct.size(), 3U) << first_move[1] << ' ' << first_move[2] << ' ' << first_move[3];
    for (const auto& [index, move] : first_move) {
        const auto parsed = parse_uci_move(harness.loop.position(), move, false);
        EXPECT_TRUE(parsed) << "multipv " << index << " move " << move;
    }

    // The bestmove is the first move of line 1.
    EXPECT_EQ(single_bestmove_token(harness.text()), first_move[1]);
}

TEST(UciTest, TwoThreadsSearchWorks) {
    Harness harness;
    expect_accepted(harness, "setoption name Threads value 2");
    expect_accepted(harness, "position startpos moves g1f3");
    expect_accepted(harness, "go depth 4");
    expect_legal_bestmove(harness);

    harness.buf.reset();
    expect_accepted(harness, "go infinite");
    sleep_ms(40);
    expect_accepted(harness, "stop");
    expect_legal_bestmove(harness);
}

TEST(UciTest, Chess960CastlingPrintedAsKingTakesRook) {
    Harness harness;
    expect_accepted(harness, "setoption name UCI_Chess960 value true");
    expect_accepted(harness, "position fen 4k3/8/8/8/8/8/8/R3K2R w HA - 0 1");
    // Castling queenside is the only root move searched; in Chess960 notation it is e1a1.
    expect_accepted(harness, "go searchmoves e1a1 depth 3");
    harness.loop.wait_for_search();
    const std::string text = harness.text();
    EXPECT_EQ(single_bestmove_token(text), "e1a1") << text;
    for (const std::string& line : split_lines(text)) {
        if (!starts_with(line, "info depth ") || line.find(" pv ") == std::string::npos) continue;
        EXPECT_NE(line.find(" pv e1a1"), std::string::npos) << line;
        EXPECT_EQ(line.find("e1c1"), std::string::npos) << line;
    }
}

TEST(UciTest, StandardCastlingPrintedAsKingTwoSquares) {
    Harness harness;
    expect_accepted(harness, "position fen 4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
    expect_accepted(harness, "go searchmoves e1g1 depth 3");
    harness.loop.wait_for_search();
    EXPECT_EQ(single_bestmove_token(harness.text()), "e1g1") << harness.text();
}

TEST(UciTest, BenchPrintsThreeFinalLinesAndIsDeterministic) {
    Harness harness;
    const auto final_lines = [](const std::string& text) {
        std::vector<std::string> lines = split_lines(text);
        std::vector<std::string> tail;
        if (lines.size() >= 3) tail.assign(lines.end() - 3, lines.end());
        return tail;
    };
    const auto nodes_of = [](const std::string& line) {
        constexpr std::string_view kPrefix = "Nodes searched: ";
        return starts_with(line, kPrefix) ? std::stoull(line.substr(kPrefix.size()))
                                          : std::uint64_t{0};
    };

    expect_accepted(harness, "bench 3");
    const std::vector<std::string> first = final_lines(harness.text());
    ASSERT_EQ(first.size(), 3U) << harness.text();
    EXPECT_TRUE(starts_with(first[0], "Nodes searched: ")) << first[0];
    EXPECT_TRUE(starts_with(first[1], "Time (ms): ")) << first[1];
    EXPECT_TRUE(starts_with(first[2], "Nodes/second: ")) << first[2];
    const std::uint64_t first_nodes = nodes_of(first[0]);
    EXPECT_GT(first_nodes, 0U);

    harness.buf.reset();
    expect_accepted(harness, "bench 3");
    const std::vector<std::string> second = final_lines(harness.text());
    ASSERT_EQ(second.size(), 3U) << harness.text();
    EXPECT_EQ(nodes_of(second[0]), first_nodes);
}

TEST(UciTest, BenchRejectsBadArgumentsLoudly) {
    expect_critical_error("bench 0", "bench");
    expect_critical_error("bench x", "bench");
    expect_critical_error("bench 3 4", "bench");
}

TEST(UciTest, GoWithoutNetworkFailsLoudly) {
    std::ostringstream out;
    cli::CommandLoop loop(out);
    EXPECT_EQ(loop.execute("go depth 2"), Status::Failed);
    EXPECT_EQ(out.str().rfind("info string CRITICAL ERROR go: ", 0), 0U) << out.str();
}

TEST(UciTest, DebugOnOffIsAccepted) {
    Harness harness;
    expect_accepted(harness, "debug on");
    expect_accepted(harness, "debug off");
    EXPECT_TRUE(harness.text().empty()) << harness.text();
    expect_critical_error("debug", "debug");
    expect_critical_error("debug maybe", "debug");
}

// `stop` returns once the bestmove is printed, so a GUI may send the next position and `go`
// straight after it without waiting for the bestmove line.
TEST(UciTest, StopWaitsForBestmoveSoTheNextCommandIsAccepted) {
    Harness harness;
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go infinite");
    sleep_ms(30);
    expect_accepted(harness, "stop");
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 1U) << harness.text();
    expect_accepted(harness, "position startpos moves e2e4");
    expect_accepted(harness, "go depth 2");
    harness.loop.wait_for_search();
    EXPECT_EQ(count_lines_with_prefix(harness.text(), "bestmove "), 2U) << harness.text();
}

// The advertised default "<empty>" and an empty value are accepted for both string options
// (some GUIs set every option to its default); the installed network stays usable.
TEST(UciTest, StringOptionsAcceptTheirEmptyDefault) {
    Harness harness;
    expect_accepted(harness, "setoption name EvalFile value <empty>");
    expect_accepted(harness, "setoption name EvalFile value");
    expect_accepted(harness, "setoption name EvalFileSmall value <empty>");
    expect_accepted(harness, "setoption name EvalFileSmall value");
    expect_critical_error("setoption name Hash value", "setoption");
    expect_accepted(harness, "position startpos");
    expect_accepted(harness, "go depth 2");
    expect_legal_bestmove(harness);
}

TEST(UciTest, BenchPrintsItsBuildFirst) {
    Harness harness;
    expect_accepted(harness, "bench 1");
    const std::vector<std::string> lines = split_lines(harness.text());
    ASSERT_FALSE(lines.empty());
    EXPECT_TRUE(starts_with(lines.front(), "info string bench net ")) << lines.front();
    EXPECT_NE(lines.front().find(" simd AVX2 "), std::string::npos) << lines.front();
    EXPECT_NE(lines.front().find(" threads 1 hash "), std::string::npos) << lines.front();
    EXPECT_NE(lines.front().find(" depth 1"), std::string::npos) << lines.front();
}

// A FEN clock of 999999 and a move list longer than the history capacity: the position is
// accepted and a search on it still works.
TEST(UciTest, LongMoveListAfterAHugeFiftyMoveClock) {
    Harness harness;
    std::string command = "position fen 4k3/8/8/8/8/8/8/R3K3 w - - 999999 1 moves";
    for (int cycle = 0; cycle < 400; ++cycle) command += " a1a2 e8d8 a2a1 d8e8";
    expect_accepted(harness, command);
    EXPECT_EQ(harness.loop.position().halfmove_clock(), 999999 + 1600);
    expect_accepted(harness, "go depth 2");
    expect_legal_bestmove(harness);
}

}  // namespace
}  // namespace mm::test
