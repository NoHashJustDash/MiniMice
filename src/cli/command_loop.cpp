// SPDX-License-Identifier: AGPL-3.0-or-later
#include "cli/command_loop.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "board/movegen.h"
#include "board/perft.h"
#include "cli/bench.h"
#include "nnue/network.h"
#include "search/limits.h"
#include "search/params.h"
#include "search/types.h"
#include "search/wdl.h"

namespace mm::cli {
namespace {

constexpr int kMinPerftDepth = 1;
constexpr int kMaxPerftDepth = 20;

// Upper bounds for `go` values. They only keep later arithmetic far away from overflow.
constexpr std::int64_t kMaxGoTimeMs = 100'000'000'000;  // about three years
constexpr std::int64_t kMaxGoNodes = INT64_MAX;
constexpr std::int64_t kMaxGoMovesToGo = 1'000'000;

std::vector<std::string> tokenize(std::string_view line) {
    std::istringstream stream{std::string{line}};
    std::vector<std::string> tokens;
    std::string token;
    while (stream >> token) tokens.push_back(std::move(token));
    return tokens;
}

Position make_startpos() {
    auto res = Position::from_fen(kStartFen);
    if (!res) throw std::logic_error("Internal startpos FEN failed: " + res.error());
    return std::move(res.value());
}

std::string to_lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Parses a whole token as a base-10 integer in [lo, hi].
Result<std::int64_t> parse_integer(std::string_view text, std::int64_t lo, std::int64_t hi) {
    std::int64_t value = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(begin, end, value);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end || value < lo || value > hi) {
        return Result<std::int64_t>::fail("expected an integer between " + std::to_string(lo) +
                                          " and " + std::to_string(hi) + ", got '" +
                                          std::string(text) + "'");
    }
    return Result<std::int64_t>::ok(value);
}

Result<bool> parse_boolean(std::string_view text) {
    const std::string lower = to_lower(text);
    if (lower == "true") return Result<bool>::ok(true);
    if (lower == "false") return Result<bool>::ok(false);
    return Result<bool>::fail("expected 'true' or 'false', got '" + std::string(text) + "'");
}

bool is_go_keyword(std::string_view token) {
    static constexpr std::string_view kKeywords[] = {
        "searchmoves", "ponder", "wtime", "btime",    "winc",     "binc",
        "movestogo",   "depth",  "nodes", "mate",     "movetime", "infinite"};
    return std::find(std::begin(kKeywords), std::end(kKeywords), token) != std::end(kKeywords);
}

}  // namespace

CommandLoop::CommandLoop(std::ostream& out, cpu::SimdPath simd_path)
    : out_(out),
      position_(make_startpos()),
      evaluator_(simd_path),
      simd_path_(simd_path),
      pool_(tt_) {
    search::initialize();
    if (auto resized = tt_.resize(hash_mb_, large_pages_); !resized) {
        throw std::runtime_error("transposition table allocation failed: " + resized.error());
    }
    if (auto threads = pool_.set_thread_count(1); !threads) {
        throw std::runtime_error("search thread creation failed: " + threads.error());
    }
}

CommandLoop::~CommandLoop() {
    pool_.stop();
    pool_.wait();
}

void CommandLoop::emit(std::string_view text) {
    const std::lock_guard<std::mutex> lock(out_mutex_);
    out_ << text;
    out_.flush();
}

CommandLoop::Status CommandLoop::fail(std::string_view command, std::string_view reason) {
    std::string text = "info string CRITICAL ERROR ";
    text += command;
    text += ": ";
    text += reason;
    text += '\n';
    emit(text);
    return Status::Failed;
}

void CommandLoop::set_network(std::shared_ptr<const nnue::Network> net) {
    pool_.stop();
    pool_.wait();
    unbounded_search_ = false;
    evaluator_.set_network(net);
    net_ = std::move(net);
    if (auto set = pool_.set_network(net_, simd_path_); !set) {
        throw std::runtime_error("installing the network failed: " + set.error());
    }
}

void CommandLoop::wait_for_search() {
    // An infinite or ponder search can only end with `stop`/`ponderhit`, which can no longer
    // arrive once the caller waits (end of input), so it is stopped instead of waited for forever.
    if (unbounded_search_ && pool_.searching()) pool_.stop();
    pool_.wait();
    unbounded_search_ = false;
}

CommandLoop::Status CommandLoop::execute(std::string_view line) {
    const auto tokens = tokenize(line);
    if (tokens.empty()) return Status::Continue;

    const std::string& cmd = tokens[0];

    if (pool_.searching() && cmd != "uci" && cmd != "isready" && cmd != "stop" &&
        cmd != "ponderhit" && cmd != "quit" && cmd != "debug") {
        return fail(cmd, "search in progress");
    }

    // UCI `debug on|off`: accepted; the engine prints no extra debug output.
    if (cmd == "debug") {
        if (tokens.size() != 2 || (tokens[1] != "on" && tokens[1] != "off")) {
            return fail(cmd, "usage: debug on|off");
        }
        return Status::Continue;
    }

    if (cmd == "quit") {
        if (tokens.size() != 1) return fail(cmd, "quit takes no arguments");
        pool_.stop();
        pool_.wait();
        unbounded_search_ = false;
        return Status::Quit;
    }
    if (cmd == "uci" || cmd == "isready" || cmd == "ucinewgame" || cmd == "stop" ||
        cmd == "ponderhit") {
        if (tokens.size() != 1) return fail(cmd, cmd + " takes no arguments");
        if (cmd == "uci") return handle_uci();
        if (cmd == "isready") return handle_isready();
        if (cmd == "ucinewgame") return handle_ucinewgame();
        if (cmd == "stop") return handle_stop();
        return handle_ponderhit();
    }
    if (cmd == "position") return handle_position(tokens);
    if (cmd == "go") return handle_go(tokens);
    if (cmd == "perft") return handle_perft(tokens);
    if (cmd == "eval") return handle_eval(tokens);
    if (cmd == "bench") return handle_bench(tokens);
    if (cmd == "setoption") return handle_setoption(tokens);

    return fail(cmd, "unknown command");
}

CommandLoop::Status CommandLoop::handle_uci() {
    std::ostringstream text;
    text << "id name MiniMice " << MINIMICE_VERSION_STRING << '\n';
    text << "id author NoHashJustDash\n";
    text << "option name Hash type spin default " << search::kDefaultHashMb << " min "
         << search::kMinHashMb << " max " << search::kMaxHashMb << '\n';
    text << "option name Threads type spin default 1 min 1 max " << search::kMaxThreads << '\n';
    text << "option name Move Overhead type spin default " << search::kDefaultMoveOverheadMs
         << " min " << search::kMinMoveOverheadMs << " max " << search::kMaxMoveOverheadMs << '\n';
    text << "option name MultiPV type spin default 1 min 1 max " << search::kMaxMultiPv << '\n';
    text << "option name Ponder type check default false\n";
    text << "option name UCI_Chess960 type check default false\n";
    text << "option name Clear Hash type button\n";
    text << "option name Large Pages type check default false\n";
    text << "option name UCI_ShowWDL type check default false\n";
    text << "option name NormalizeEval type check default false\n";
    text << "option name EvalFile type string default <empty>\n";
    text << "option name EvalFileSmall type string default <empty>\n";
#ifdef MINIMICE_TUNING
    for (const search::ParamDescriptor& descriptor : search::kParamDescriptors) {
        text << "option name " << descriptor.name << " type spin default "
             << descriptor.default_value << " min " << descriptor.min_value << " max "
             << descriptor.max_value << '\n';
    }
#endif
    text << "uciok\n";
    emit(text.str());
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_isready() {
    emit("readyok\n");
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_ucinewgame() {
    pool_.clear();
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_stop() {
    // Waits for the bestmove line, so a command the GUI sends right after `stop` (`position`,
    // `go`, `setoption`) never finds the search still running.
    pool_.stop();
    pool_.wait();
    unbounded_search_ = false;
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_ponderhit() {
    if (auto hit = pool_.ponderhit(); !hit) return fail("ponderhit", hit.error());
    unbounded_search_ = false;
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_position(const std::vector<std::string>& tokens) {
    if (tokens.size() < 2) {
        return fail("position", "expected 'startpos' or 'fen <4 or 6 fields>'");
    }

    std::size_t idx = 1;
    std::string fen_string;
    if (tokens[idx] == "startpos") {
        fen_string = std::string{kStartFen};
        ++idx;
    } else if (tokens[idx] == "fen") {
        ++idx;
        const std::size_t fen_start = idx;
        while (idx < tokens.size() && tokens[idx] != "moves") {
            if (idx > fen_start) fen_string += ' ';
            fen_string += tokens[idx];
            ++idx;
        }
        if (idx == fen_start) {
            return fail("position", "FEN requires four or six fields");
        }
    } else {
        return fail("position", "expected 'startpos' or 'fen'");
    }

    auto parsed = Position::from_fen(fen_string);
    if (!parsed) return fail("position", parsed.error());

    Position next = std::move(parsed.value());
    if (auto mode = validate_uci_castling_mode(next, chess960_); !mode) {
        return fail("position", mode.error());
    }

    if (idx < tokens.size()) {
        if (tokens[idx] != "moves") {
            return fail("position", "unexpected token '" + tokens[idx] + "', expected 'moves'");
        }
        ++idx;
        // "moves" with nothing after it is an empty move list; some GUIs send it.
        for (; idx < tokens.size(); ++idx) {
            const auto move = parse_uci_move(next, tokens[idx], chess960_);
            if (!move) return fail("position", move.error());
            try {
                next.make_move(move.value());
            } catch (const std::length_error& error) {
                return fail("position", error.what());
            }
            // Keeps only the history that repetition detection can still reach, so a game longer
            // than the history capacity (game plies plus search depth) stays playable. It changes
            // no search result.
            next.trim_history();
        }
    }

    position_ = std::move(next);
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_go(const std::vector<std::string>& tokens) {
    if (net_ == nullptr) return fail("go", "no network loaded");
    if (auto mode = validate_uci_castling_mode(position_, chess960_); !mode) {
        return fail("go", mode.error());
    }

    search::SearchLimits limits;
    std::set<std::string> seen;

    std::size_t i = 1;
    // Reads the value token at index i (the one after a keyword) and advances i.
    const auto read_value = [&](const std::string& key, std::int64_t lo,
                                std::int64_t hi) -> Result<std::int64_t> {
        if (i >= tokens.size()) return Result<std::int64_t>::fail("'" + key + "' requires a value");
        auto value = parse_integer(tokens[i], lo, hi);
        if (!value) return Result<std::int64_t>::fail("'" + key + "': " + value.error());
        ++i;
        return value;
    };

    while (i < tokens.size()) {
        const std::string& key = tokens[i];
        if (!is_go_keyword(key)) return fail("go", "unknown argument '" + key + "'");
        if (!seen.insert(key).second) {
            return fail("go", "argument '" + key + "' given more than once");
        }
        ++i;

        if (key == "infinite") {
            limits.infinite = true;
        } else if (key == "ponder") {
            limits.ponder = true;
        } else if (key == "searchmoves") {
            const std::size_t first = i;
            while (i < tokens.size() && !is_go_keyword(tokens[i])) {
                const auto move = parse_uci_move(position_, tokens[i], chess960_);
                if (!move) return fail("go", move.error());
                if (std::find(limits.searchmoves.begin(), limits.searchmoves.end(),
                              move.value()) != limits.searchmoves.end()) {
                    return fail("go", "searchmoves lists '" + tokens[i] + "' twice");
                }
                limits.searchmoves.push_back(move.value());
                ++i;
            }
            if (i == first) return fail("go", "'searchmoves' requires at least one move");
        } else if (key == "wtime" || key == "btime" || key == "winc" || key == "binc") {
            // A GUI may send a negative clock for a side that has overstepped its time within
            // the GUI's margin. It is taken as 0: the engine must still move, not exit.
            const auto value = read_value(key, -kMaxGoTimeMs, kMaxGoTimeMs);
            if (!value) return fail("go", value.error());
            const std::int64_t ms = std::max<std::int64_t>(value.value(), 0);
            if (key == "wtime") limits.wtime = ms;
            if (key == "btime") limits.btime = ms;
            if (key == "winc") limits.winc = ms;
            if (key == "binc") limits.binc = ms;
        } else if (key == "movetime") {
            const auto value = read_value(key, 0, kMaxGoTimeMs);
            if (!value) return fail("go", value.error());
            limits.movetime = value.value();
        } else if (key == "movestogo") {
            const auto value = read_value(key, 1, kMaxGoMovesToGo);
            if (!value) return fail("go", value.error());
            limits.movestogo = static_cast<int>(value.value());
        } else if (key == "depth") {
            const auto value = read_value(key, 1, search::kMaxDepth);
            if (!value) return fail("go", value.error());
            limits.depth = static_cast<int>(value.value());
        } else if (key == "mate") {
            const auto value = read_value(key, 1, search::kMaxDepth);
            if (!value) return fail("go", value.error());
            limits.mate = static_cast<int>(value.value());
        } else {  // nodes
            const auto value = read_value(key, 1, kMaxGoNodes);
            if (!value) return fail("go", value.error());
            limits.nodes = static_cast<std::uint64_t>(value.value());
        }
    }

    const bool has_limit = limits.infinite || limits.ponder || limits.depth.has_value() ||
                           limits.nodes.has_value() || limits.mate.has_value() ||
                           limits.movetime.has_value() ||
                           limits.time_for(position_.side_to_move()).has_value();
    if (!has_limit) return fail("go", "go requires a limit; use go infinite");

    search::SearchOptions options = search_options_;
    options.chess960 = chess960_;
    if (auto started = pool_.start_search(position_, limits, options, make_callbacks());
        !started) {
        return fail("go", started.error());
    }
    unbounded_search_ = limits.infinite || limits.ponder;
    return Status::Continue;
}

search::SearchCallbacks CommandLoop::make_callbacks() {
    const bool chess960 = chess960_;
    search::SearchCallbacks callbacks;
    // Copied now (at `go`) so the search thread never reads the setoption-mutable members.
    search::InfoStyle style;
    style.show_wdl = show_wdl_;
    style.normalize_eval = normalize_eval_;
    style.material = search::wdl_material(position_);
    callbacks.on_info = [this, chess960, style](const search::SearchInfo& info) {
        emit(search::format_info_line(info, chess960, style) + '\n');
    };
    callbacks.on_best_move = [this, chess960](Move best, Move ponder) {
        emit(search::format_best_move_line(best, ponder, chess960) + '\n');
    };
    return callbacks;
}

CommandLoop::Status CommandLoop::handle_perft(const std::vector<std::string>& tokens) {
    if (tokens.size() != 2) {
        return fail("perft", "usage: perft <depth> (1..20)");
    }

    int depth = 0;
    const std::string& arg = tokens[1];
    const char* begin = arg.data();
    const char* end = arg.data() + arg.size();
    const auto parsed = std::from_chars(begin, end, depth);
    if (parsed.ec != std::errc{} || parsed.ptr != end || depth < kMinPerftDepth ||
        depth > kMaxPerftDepth) {
        return fail("perft", "depth must be an integer between 1 and 20");
    }

    if (auto mode = validate_uci_castling_mode(position_, chess960_); !mode) {
        return fail("perft", mode.error());
    }

    const auto entries = perft_divide(position_, depth);
    std::uint64_t total = 0;
    std::ostringstream text;
    for (const auto& [move, count] : entries) {
        text << move_to_uci(move, chess960_) << ": " << count << '\n';
        total += count;
    }
    text << "\nNodes searched: " << total << '\n';
    emit(text.str());
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_eval(const std::vector<std::string>& tokens) {
    if (tokens.size() != 1) {
        return fail("eval", "eval takes no arguments");
    }
    if (!evaluator_.has_network()) {
        return fail("eval", "no network loaded");
    }
    const nnue::EvalResult res = evaluator_.evaluate(position_);
    const search::Score scaled = search::scale_net_eval(res.score_cp);
    if (search::params().eval_scale == 1024) {
        emit("eval: " + std::to_string(scaled) + " cp (expert " +
             std::to_string(res.stack_index) + ")\n");
    } else {
        emit("eval: " + std::to_string(scaled) + " cp (raw " + std::to_string(res.score_cp) +
             " cp, eval_scale " + std::to_string(search::params().eval_scale) +
             "/1024) (expert " + std::to_string(res.stack_index) + ")\n");
    }
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_bench(const std::vector<std::string>& tokens) {
    if (tokens.size() > 2) return fail("bench", "usage: bench [depth]");
    if (net_ == nullptr) return fail("bench", "no network loaded");

    int depth = kDefaultBenchDepth;
    if (tokens.size() == 2) {
        const auto parsed = parse_integer(tokens[1], 1, kMaxBenchDepth);
        if (!parsed) return fail("bench", "depth: " + parsed.error());
        depth = static_cast<int>(parsed.value());
    }

    // The node count must not depend on the user's MultiPV setting or the notation.
    search::SearchOptions options = search_options_;
    options.multi_pv = 1;
    options.chess960 = false;
    emit("info string bench " +
         bench_build_description(simd_path_, pool_.thread_count(), hash_mb_) + " depth " +
         std::to_string(depth) + '\n');
    const auto result = run_bench(out_, pool_, options, depth);
    if (!result) return fail("bench", result.error());
    return Status::Continue;
}

CommandLoop::Status CommandLoop::handle_setoption(const std::vector<std::string>& tokens) {
    if (tokens.size() < 3 || tokens[1] != "name") {
        return fail("setoption", "usage: setoption name <option> [value <value>]");
    }

    std::size_t value_at = tokens.size();
    for (std::size_t i = 2; i < tokens.size(); ++i) {
        if (tokens[i] == "value") {
            value_at = i;
            break;
        }
    }

    std::string name;
    for (std::size_t i = 2; i < value_at; ++i) {
        if (i > 2) name += ' ';
        name += tokens[i];
    }
    if (name.empty()) return fail("setoption", "missing option name");
    const std::string lower = to_lower(name);

    // The two string options take an empty value (some GUIs send "value" with nothing after it
    // for an empty string) as their default "<empty>".
    const bool string_option = lower == "evalfile" || lower == "evalfilesmall";
    const bool has_value = value_at < tokens.size();
    if (has_value && value_at + 1 == tokens.size() && !string_option) {
        return fail("setoption", "option '" + name + "' is missing its value");
    }

    if (lower == "clear hash") {
        if (has_value) return fail("setoption", "Clear Hash is a button and takes no value");
        tt_.clear(pool_.thread_count());
        return Status::Continue;
    }

    if (!has_value) {
        return fail("setoption", "usage: setoption name <option> value <value> (option '" + name +
                                     "' needs a value)");
    }

    std::string value;
    for (std::size_t i = value_at + 1; i < tokens.size(); ++i) {
        if (i > value_at + 1) value += ' ';
        value += tokens[i];
    }
    const bool single_value = tokens.size() - value_at - 1 == 1;
    if (string_option && value.empty()) value = "<empty>";

    if (lower == "evalfile") {
        // "<empty>" (the advertised default; GUIs send it when they set every option) selects
        // the network built into the binary, or keeps the installed one when there is none.
        if (value == "<empty>") {
            const auto embedded = nnue::embedded_network_bytes();
            if (embedded.empty()) return Status::Continue;
            auto loaded = nnue::Network::load_from_bytes(embedded);
            if (!loaded) return fail("setoption", "EvalFile: embedded network invalid (" +
                                                      loaded.error() + ")");
            set_network(std::move(loaded.value()));
            return Status::Continue;
        }
        auto loaded = nnue::Network::load_from_file(value);
        if (!loaded) return fail("setoption", loaded.error());
        set_network(std::move(loaded.value()));
        return Status::Continue;
    }

    if (lower == "evalfilesmall") {
        // Optional small net for lopsided positions (use_small_net); "<empty>" removes it.
        pool_.stop();
        pool_.wait();
        unbounded_search_ = false;
        std::shared_ptr<const nnue::SmallNet> small_net;
        if (value != "<empty>") {
            auto loaded = nnue::SmallNet::load_from_file(value);
            if (!loaded) return fail("setoption", "EvalFileSmall: " + loaded.error());
            small_net = std::move(loaded.value());
        }
        if (auto set = pool_.set_small_net(std::move(small_net)); !set) {
            return fail("setoption", "EvalFileSmall: " + set.error());
        }
        return Status::Continue;
    }

    if (lower == "hash") {
        if (!single_value) return fail("setoption", "Hash expects a single integer value");
        const auto mb = parse_integer(value, static_cast<std::int64_t>(search::kMinHashMb),
                                      static_cast<std::int64_t>(search::kMaxHashMb));
        if (!mb) return fail("setoption", "Hash: " + mb.error());
        const auto size = static_cast<std::size_t>(mb.value());
        if (auto resized = tt_.resize(size, large_pages_); !resized) {
            return fail("setoption", "Hash: " + resized.error());
        }
        hash_mb_ = size;
        return Status::Continue;
    }
    if (lower == "threads") {
        if (!single_value) return fail("setoption", "Threads expects a single integer value");
        const auto count = parse_integer(value, 1, static_cast<std::int64_t>(search::kMaxThreads));
        if (!count) return fail("setoption", "Threads: " + count.error());
        if (auto set = pool_.set_thread_count(static_cast<std::size_t>(count.value())); !set) {
            return fail("setoption", "Threads: " + set.error());
        }
        return Status::Continue;
    }
    if (lower == "move overhead") {
        if (!single_value) {
            return fail("setoption", "Move Overhead expects a single integer value");
        }
        const auto ms =
            parse_integer(value, search::kMinMoveOverheadMs, search::kMaxMoveOverheadMs);
        if (!ms) return fail("setoption", "Move Overhead: " + ms.error());
        search_options_.move_overhead_ms = static_cast<int>(ms.value());
        return Status::Continue;
    }
    if (lower == "multipv") {
        if (!single_value) return fail("setoption", "MultiPV expects a single integer value");
        const auto lines = parse_integer(value, 1, search::kMaxMultiPv);
        if (!lines) return fail("setoption", "MultiPV: " + lines.error());
        search_options_.multi_pv = static_cast<int>(lines.value());
        return Status::Continue;
    }
    if (lower == "ponder") {
        if (!single_value) return fail("setoption", "Ponder expects a single boolean value");
        const auto flag = parse_boolean(value);
        if (!flag) return fail("setoption", "Ponder: " + flag.error());
        return Status::Continue;
    }
    if (lower == "uci_chess960") {
        if (!single_value) {
            return fail("setoption", "UCI_Chess960 expects a single boolean value");
        }
        const auto flag = parse_boolean(value);
        if (!flag) return fail("setoption", "UCI_Chess960 expects 'true' or 'false'");
        chess960_ = flag.value();
        search_options_.chess960 = chess960_;
        return Status::Continue;
    }
    if (lower == "uci_showwdl") {
        if (!single_value) return fail("setoption", "UCI_ShowWDL expects a single boolean value");
        const auto flag = parse_boolean(value);
        if (!flag) return fail("setoption", "UCI_ShowWDL: " + flag.error());
        show_wdl_ = flag.value();
        return Status::Continue;
    }
    if (lower == "normalizeeval") {
        if (!single_value) return fail("setoption", "NormalizeEval expects a single boolean value");
        const auto flag = parse_boolean(value);
        if (!flag) return fail("setoption", "NormalizeEval: " + flag.error());
        normalize_eval_ = flag.value();
        return Status::Continue;
    }
    if (lower == "large pages") {
        if (!single_value) {
            return fail("setoption", "Large Pages expects a single boolean value");
        }
        const auto flag = parse_boolean(value);
        if (!flag) return fail("setoption", "Large Pages: " + flag.error());
        if (auto resized = tt_.resize(hash_mb_, flag.value()); !resized) {
            return fail("setoption", "Large Pages: " + resized.error());
        }
        large_pages_ = flag.value();
        return Status::Continue;
    }

#ifdef MINIMICE_TUNING
    if (const search::ParamDescriptor* descriptor = search::find_param(name);
        descriptor != nullptr) {
        if (!single_value) return fail("setoption", name + " expects a single integer value");
        const auto parsed = parse_integer(value, descriptor->min_value, descriptor->max_value);
        if (!parsed) return fail("setoption", name + ": " + parsed.error());
        if (auto set = search::set_param(name, static_cast<int>(parsed.value())); !set) {
            return fail("setoption", set.error());
        }
        return Status::Continue;
    }
#endif

    return fail("setoption", "unknown option '" + name + "'");
}

}  // namespace mm::cli
