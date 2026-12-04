// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>

#include "platform/cpu_features.h"
#include "search/search.h"
#include "search/threads.h"
#include "util/result.h"

namespace mm::cli {

inline constexpr int kDefaultBenchDepth = 9;
inline constexpr int kMaxBenchDepth = 40;

struct BenchResult {
    std::uint64_t nodes = 0;
    std::int64_t elapsed_ms = 0;
    std::uint64_t nps = 0;  // nodes per second, from the time in microseconds
};

// What a bench measures, for the line the `bench` command prints first: the net architecture
// compiled in (quad4b, quad4, or run1 with its options), the SIMD kernel path in use, the slider
// table index (pext or magic), the search threads and the hash size, e.g.
// "net quad4b simd AVX-512 VNNI sliders pext threads 1 hash 16".
[[nodiscard]] std::string bench_build_description(cpu::SimdPath simd_path, std::size_t threads,
                                                  std::size_t hash_mb);

// Searches a fixed, committed set of positions (defined in bench.cpp, standard FEN, no engine
// is consulted for their selection) to `depth` each, on `pool`, and returns the summed node
// count and time. Before every position it calls pool.clear(), so each position's node count is
// independent of the order and the run is reproducible. With one search thread (Threads = 1) the
// node count is deterministic; with more it is not, and the function says so with an
// "info string" line instead of pretending. The time is the sum of the searches alone (from the
// start of each search to its end, without set-up and printing).
//
// Output to `out` (the caller holds no lock; bench runs in the foreground and the command
// loop does not print during it): one "info string bench <i>/<n> nodes <N>" line per
// position. When the engine is built with MINIMICE_SEARCH_STATS (search::kSearchStatsEnabled),
// the search statistics summed over all positions follow as "info string stats <name> <value>"
// lines (every raw SearchStats counter, then derived rates such as first_move_cutoff_pct,
// tt_hit_pct, qs_node_pct and per-1000-main-node prune rates; a rate with a zero divisor prints
// 0). Nothing is printed or computed for them otherwise. Then exactly these three lines last:
//   Nodes searched: <N>
//   Time (ms): <T>
//   Nodes/second: <NPS>
// Returns an error (loud) for an out-of-range depth, a failed search start, or no network.
// Does not install UCI callbacks, so no "info"/"bestmove" lines are printed by the search.
// Precondition: no search is running on `pool`.
[[nodiscard]] Result<BenchResult> run_bench(std::ostream& out, search::ThreadPool& pool,
                                            const search::SearchOptions& options, int depth);

}  // namespace mm::cli
