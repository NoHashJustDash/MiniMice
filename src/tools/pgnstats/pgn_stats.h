// SPDX-License-Identifier: AGPL-3.0-or-later
// PGN statistics for fastchess match files: per-engine depth/time/results, an eval-scale
// comparison between two engines, the point where a game was decided, and terminations.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "util/result.h"

namespace mm::tools::pgnstats {

struct MoveComment {
    bool book = false;
    bool has_eval = false;
    bool mate = false;
    int mate_in = 0;
    double eval_pawns = 0;
    int depth = 0;
    double seconds = 0;
};

// fastchess move comments: "book"; "+0.36/12 0.240s"; "+M3/127 0.004s"; "-M2/4 0.000s", possibly
// followed by ", White mates" or ", Draw by 3-fold repetition". The eval is from the mover's view
// in pawns. A mate score sets mate = true, mate_in = +3 / -2 and eval_pawns = +-100.
// Returns nullopt for a comment that matches neither "book" nor the eval/depth/time form.
[[nodiscard]] std::optional<MoveComment> parse_move_comment(std::string_view text);

struct GameRecord {
    std::string white, black, result, termination;
    std::vector<MoveComment> moves;  // one per half-move with a parsable comment, in order
    int plies = 0;                   // [PlyCount] when present, else the counted half-moves
};

// Single pass over the text, no regex. termination = text after the last ", " of the last move
// comment, else the [Termination] tag value, else "".
[[nodiscard]] Result<std::vector<GameRecord>> parse_pgn(std::string_view text);

struct EngineStats {
    std::string name;
    std::uint64_t moves = 0;  // non-book moves
    double mean_depth = 0;
    double mean_seconds = 0;  // per non-book move
    double mean_clock_per_game = 0;
    int wins = 0;
    int losses = 0;
    int draws = 0;
};

struct Report {
    int games = 0;
    double mean_plies = 0;
    std::vector<EngineStats> engines;  // order of first appearance
    std::string focus;
    double eval_ratio_median = 0;
    std::size_t eval_ratio_samples = 0;
    // (other-engine eval bucket in steps of 0.5 pawns from -3 to +3, median focus eval)
    std::vector<std::pair<double, double>> eval_buckets;
    int decisive_games = 0;
    double decisive_ply_median = 0;
    double focus_eval_at_decisive_median = 0;
    std::vector<std::pair<std::string, int>> terminations;  // by count, descending
};

// Eval comparison and decisive-ply analysis use games whose parsed move count equals plies (so
// moves[i] is half-move i + 1); other games still count towards the per-engine statistics.
// An empty focus_engine means the first engine in the report.
[[nodiscard]] Report analyse(const std::vector<GameRecord>& games, std::string_view focus_engine);

[[nodiscard]] std::string format_report(const Report& report);

}  // namespace mm::tools::pgnstats
