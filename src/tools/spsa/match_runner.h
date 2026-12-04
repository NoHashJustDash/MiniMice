// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "util/result.h"

namespace mm::tools::spsa {

struct EngineOption {
    std::string name;
    std::string value;
};

struct MatchConfig {
    std::string fastchess;
    std::string engine;
    std::string eval_file;
    std::string book;
    std::string book_format = "pgn";
    std::string tc = "8+0.08";
    int hash_mb = 16;
    int threads = 1;
    int concurrency = 1;
    int pairs = 8;  // games = 2 * pairs
    std::vector<EngineOption> fixed_options;  // given to both engines
};

// Result from the point of view of engine 1 ("plus").
struct MatchResult {
    int wins = 0;
    int losses = 0;
    int draws = 0;
};

// Parses fastchess output text. Uses the last line containing "Games:" of the form
// "Games: 400, Wins: 134, Losses: 59, Draws: 207, Points: 237.5 (59.38 %)".
[[nodiscard]] Result<MatchResult> parse_fastchess_output(std::string_view text);

// Builds one shell command line that runs a fastchess match and redirects stdout and stderr
// to log_path.
[[nodiscard]] std::string build_fastchess_command(const MatchConfig& cfg,
                                                  const std::vector<EngineOption>& plus,
                                                  const std::vector<EngineOption>& minus,
                                                  std::uint64_t seed, const std::string& log_path);

// Runs the command with std::system, then reads and parses the log.
[[nodiscard]] Result<MatchResult> run_match(const MatchConfig& cfg,
                                            const std::vector<EngineOption>& plus,
                                            const std::vector<EngineOption>& minus,
                                            std::uint64_t seed, const std::string& log_path);

}  // namespace mm::tools::spsa
