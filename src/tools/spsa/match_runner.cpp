// SPDX-License-Identifier: AGPL-3.0-or-later
#include "tools/spsa/match_runner.h"

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <system_error>

namespace mm::tools::spsa {
namespace {

// Finds "<label> <integer>" inside the line; label includes the colon, e.g. "Wins:".
bool read_int_field(std::string_view line, std::string_view label, int& out) {
    const auto pos = line.find(label);
    if (pos == std::string_view::npos) return false;
    std::size_t i = pos + label.size();
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    const char* begin = line.data() + i;
    const char* end = line.data() + line.size();
    const auto res = std::from_chars(begin, end, out);
    return res.ec == std::errc{} && res.ptr != begin;
}

std::string quote_if_needed(const std::string& s) {
    if (s.find(' ') == std::string::npos) return s;
    return "\"" + s + "\"";
}

void append_options(std::string& cmd, const std::vector<EngineOption>& opts) {
    for (const auto& o : opts) {
        cmd += " option." + o.name + "=" + o.value;
    }
}

std::string last_lines(std::string_view text, std::size_t count) {
    std::vector<std::string> lines;
    std::istringstream stream{std::string{text}};
    std::string line;
    while (std::getline(stream, line)) lines.push_back(line);
    const std::size_t first = lines.size() > count ? lines.size() - count : 0;
    std::string out;
    for (std::size_t i = first; i < lines.size(); ++i) {
        out += lines[i];
        out += '\n';
    }
    return out;
}

}  // namespace

Result<MatchResult> parse_fastchess_output(std::string_view text) {
    std::string_view found;
    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view line = text.substr(start, end - start);
        if (line.find("Games:") != std::string_view::npos) found = line;
        start = end + 1;
    }
    if (found.empty()) {
        return Result<MatchResult>::fail("no 'Games:' line in fastchess output");
    }
    int games = 0;
    MatchResult r;
    if (!read_int_field(found, "Games:", games) || !read_int_field(found, "Wins:", r.wins) ||
        !read_int_field(found, "Losses:", r.losses) || !read_int_field(found, "Draws:", r.draws)) {
        return Result<MatchResult>::fail("malformed 'Games:' line in fastchess output: " +
                                         std::string{found});
    }
    if (games < 0 || r.wins < 0 || r.losses < 0 || r.draws < 0 ||
        r.wins + r.losses + r.draws != games) {
        return Result<MatchResult>::fail("inconsistent 'Games:' line (wins+losses+draws != games): " +
                                         std::string{found});
    }
    return Result<MatchResult>::ok(r);
}

std::string build_fastchess_command(const MatchConfig& cfg, const std::vector<EngineOption>& plus,
                                    const std::vector<EngineOption>& minus, std::uint64_t seed,
                                    const std::string& log_path) {
    std::string cmd = quote_if_needed(cfg.fastchess);
    for (int side = 0; side < 2; ++side) {
        cmd += " -engine cmd=" + quote_if_needed(cfg.engine);
        cmd += side == 0 ? " name=plus" : " name=minus";
        if (!cfg.eval_file.empty()) {
            cmd += " option.EvalFile=" + quote_if_needed(cfg.eval_file);
        }
        append_options(cmd, side == 0 ? plus : minus);
    }
    cmd += " -each tc=" + cfg.tc;
    cmd += " option.Hash=" + std::to_string(cfg.hash_mb);
    cmd += " option.Threads=" + std::to_string(cfg.threads);
    append_options(cmd, cfg.fixed_options);
    cmd += " -openings file=" + quote_if_needed(cfg.book) + " format=" + cfg.book_format +
           " order=random -srand " + std::to_string(seed);
    cmd += " -rounds " + std::to_string(cfg.pairs) + " -games 2 -repeat -concurrency " +
           std::to_string(cfg.concurrency);
    cmd += " > \"" + log_path + "\" 2>&1";
#if defined(_WIN32)
    // cmd.exe /c strips the outer pair of double quotes.
    cmd = "\"" + cmd + "\"";
#endif
    return cmd;
}

Result<MatchResult> run_match(const MatchConfig& cfg, const std::vector<EngineOption>& plus,
                              const std::vector<EngineOption>& minus, std::uint64_t seed,
                              const std::string& log_path) {
    const std::string cmd = build_fastchess_command(cfg, plus, minus, seed, log_path);
    const int status = std::system(cmd.c_str());

    std::ifstream in(log_path, std::ios::binary);
    std::string text;
    if (in) {
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    if (status != 0) {
        return Result<MatchResult>::fail("fastchess exited with status " + std::to_string(status) +
                                         "; last log lines:\n" + last_lines(text, 10));
    }
    if (!in) {
        return Result<MatchResult>::fail("cannot read fastchess log '" + log_path + "'");
    }
    auto parsed = parse_fastchess_output(text);
    if (!parsed) {
        return Result<MatchResult>::fail(parsed.error() + "; last log lines:\n" +
                                         last_lines(text, 10));
    }
    return parsed;
}

}  // namespace mm::tools::spsa
