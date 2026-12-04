// SPDX-License-Identifier: AGPL-3.0-or-later
#include "cli/bench.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

#include "board/attacks.h"
#include "board/position.h"
#include "nnue/architecture.h"
#include "search/limits.h"
#include "search/search_stats.h"

namespace mm::cli {
namespace {

// Opening, middlegame, endgame and tactical positions in standard FEN. They are written out
// by hand from well-known textbook set-ups and public perft/test positions; no engine was
// consulted to choose them.
constexpr std::string_view kBenchFens[] = {
    // Openings
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
    "rn1qkbnr/ppp1pppp/8/3p1b2/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq - 2 3",
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4",
    "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    "rn1qkb1r/p1pp1ppp/bp2pn2/8/2PP4/5NP1/PP2PP1P/RNBQKB1R w KQkq - 2 5",
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5",
    // Middlegames
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r1b1k2r/ppppqppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 4 6",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 2 9",
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6",
    "r1bq1rk1/pp2ppbp/2np1np1/2p5/2P1P3/2N1BN2/PP2BPPP/R2QK2R w KQ - 0 8",
    "r2q1rk1/ppp2ppp/2n1bn2/3pp3/1b2P3/2NP1N2/PPPBBPPP/R2Q1RK1 w - - 4 8",
    "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 0 9",
    "r4rk1/ppq2ppp/2n1pn2/2bp4/3P1B2/2PB1N2/PP1N1PPP/R2Q1RK1 w - - 0 11",
    "2rq1rk1/pp2bppp/2n1pn2/3p4/3P1B2/2N1PN2/PP2BPPP/R2Q1RK1 w - - 4 10",
    "r1bqr1k1/pp1n1pbp/2pp1np1/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 w - - 0 10",
    "r1b2rk1/pp2qppp/2nbpn2/3p4/3P1B2/2NBPN2/PP3PPP/R2QK2R w KQ - 4 9",
    "r2q1rk1/1b1nbppp/p1n1p3/1pppP3/3P1B2/P1NB1N2/1PQ2PPP/R3R1K1 w - - 0 1",
    "r1bqk2r/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6",
    // Public perft and tactical test positions
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 10",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP4/Q1n2N2/P4PPP/3R1K1R w - - 0 1",
    "2r3k1/pp3ppp/4p3/3pP3/3P4/P1R2P2/1P4PP/6K1 w - - 0 1",
    "2r2rk1/pp3ppp/8/3pP3/8/2P5/PP3PPP/2R2RK1 w - - 0 1",
    "4rrk1/pp1n1pp1/q5p1/P1pP4/2n3P1/7P/1P3PB1/R1BQ1RK1 w - - 3 22",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    // Endgames
    "8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1",
    "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1",
    "8/8/4k3/8/2P5/3K4/8/8 w - - 0 1",
    "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/pp3k2/2p2p2/8/PP6/2P2K2/6PP/8 w - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "8/2k5/8/3n4/8/2B5/3K4/8 w - - 0 1",
    "8/5k2/4b3/4P3/3B4/6K1/8/8 w - - 0 1",
    "8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1",
    "8/3k4/8/1p1p4/1P1P4/3K4/8/8 w - - 0 1",
    "8/p4k2/1p3p2/2p5/2P5/1P3PK1/P7/8 w - - 0 1",
    "6k1/5p2/6p1/8/8/6P1/5PQ1/6K1 w - - 0 1",
    "3q2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1",
    "8/2b2k2/8/8/2R5/5K2/8/8 w - - 0 1",
    "8/8/8/4k3/8/8/8/R3K3 w - - 0 1",
};

constexpr std::size_t kBenchFenCount = std::size(kBenchFens);

// Divides, printing 0 for a zero divisor.
[[maybe_unused]] [[nodiscard]] double safe_ratio(double numerator, double denominator) noexcept {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

[[maybe_unused]] void print_stat(std::ostream& out, const char* name, std::uint64_t value) {
    out << "info string stats " << name << ' ' << value << '\n';
}

[[maybe_unused]] void print_stat(std::ostream& out, const char* name, double value) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(3) << value;
    out << "info string stats " << name << ' ' << text.str() << '\n';
}

// Prints every raw counter, then the derived rates. Only called when kSearchStatsEnabled.
[[maybe_unused]] void print_search_stats(std::ostream& out, const search::SearchStats& s) {
    const auto d = [](std::uint64_t v) { return static_cast<double>(v); };

    print_stat(out, "main_nodes", s.main_nodes);
    print_stat(out, "qs_nodes", s.qs_nodes);
    print_stat(out, "tt_probes", s.tt_probes);
    print_stat(out, "tt_hits", s.tt_hits);
    print_stat(out, "tt_cutoffs", s.tt_cutoffs);
    print_stat(out, "qs_tt_cutoffs", s.qs_tt_cutoffs);
    print_stat(out, "qs_stand_pat_cutoffs", s.qs_stand_pat_cutoffs);
    print_stat(out, "rfp_cutoffs", s.rfp_cutoffs);
    print_stat(out, "razor_cutoffs", s.razor_cutoffs);
    print_stat(out, "nmp_tries", s.nmp_tries);
    print_stat(out, "nmp_cutoffs", s.nmp_cutoffs);
    print_stat(out, "probcut_cutoffs", s.probcut_cutoffs);
    print_stat(out, "lmp_skips", s.lmp_skips);
    print_stat(out, "futility_prunes", s.futility_prunes);
    print_stat(out, "see_prunes_quiet", s.see_prunes_quiet);
    print_stat(out, "see_prunes_noisy", s.see_prunes_noisy);
    print_stat(out, "singular_tries", s.singular_tries);
    print_stat(out, "singular_extensions", s.singular_extensions);
    print_stat(out, "multicut_cutoffs", s.multicut_cutoffs);
    print_stat(out, "negative_extensions", s.negative_extensions);
    print_stat(out, "beta_cutoffs", s.beta_cutoffs);
    print_stat(out, "first_move_cutoffs", s.first_move_cutoffs);
    print_stat(out, "cutoff_move_index_sum", s.cutoff_move_index_sum);
    print_stat(out, "lmr_searches", s.lmr_searches);
    print_stat(out, "lmr_researches", s.lmr_researches);
    print_stat(out, "lmr_reduction_sum_1024", s.lmr_reduction_sum_1024);
    if constexpr (nnue::kPawnPairs || nnue::kQuad4 || nnue::kQuad4b) {
        print_stat(out, "pawn_cache_probes", s.pawn_cache_probes);
        print_stat(out, "pawn_cache_hits", s.pawn_cache_hits);
    }
    // Quad-4: the pair-row cache; Quad-4b: the quadrant-part cache (same counters).
    if constexpr (nnue::kQuad4 || nnue::kQuad4b) {
        print_stat(out, "pair_cache_probes", s.pair_cache_probes);
        print_stat(out, "pair_cache_hits", s.pair_cache_hits);
    }

    constexpr double kPercent = 100.0;
    constexpr double kPerThousand = 1000.0;
    constexpr double kFixedPoint = 1024.0;
    const double main_nodes = d(s.main_nodes);

    print_stat(out, "first_move_cutoff_pct",
               kPercent * safe_ratio(d(s.first_move_cutoffs), d(s.beta_cutoffs)));
    print_stat(out, "mean_cutoff_move_index",
               safe_ratio(d(s.cutoff_move_index_sum), d(s.beta_cutoffs)));
    print_stat(out, "tt_hit_pct", kPercent * safe_ratio(d(s.tt_hits), d(s.tt_probes)));
    print_stat(out, "qs_node_pct",
               kPercent * safe_ratio(d(s.qs_nodes), d(s.main_nodes) + d(s.qs_nodes)));
    print_stat(out, "mean_lmr_reduction_plies",
               safe_ratio(d(s.lmr_reduction_sum_1024) / kFixedPoint, d(s.lmr_searches)));
    print_stat(out, "lmr_research_pct",
               kPercent * safe_ratio(d(s.lmr_researches), d(s.lmr_searches)));
    print_stat(out, "nmp_success_pct", kPercent * safe_ratio(d(s.nmp_cutoffs), d(s.nmp_tries)));
    print_stat(out, "rfp_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.rfp_cutoffs), main_nodes));
    print_stat(out, "razor_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.razor_cutoffs), main_nodes));
    print_stat(out, "probcut_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.probcut_cutoffs), main_nodes));
    print_stat(out, "lmp_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.lmp_skips), main_nodes));
    print_stat(out, "futility_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.futility_prunes), main_nodes));
    print_stat(out, "see_per_1000_main_nodes",
               kPerThousand * safe_ratio(d(s.see_prunes_quiet) + d(s.see_prunes_noisy), main_nodes));
    if constexpr (nnue::kPawnPairs || nnue::kQuad4 || nnue::kQuad4b) {
        print_stat(out, "pawn_cache_hit_pct",
                   kPercent * safe_ratio(d(s.pawn_cache_hits), d(s.pawn_cache_probes)));
    }
    if constexpr (nnue::kQuad4 || nnue::kQuad4b) {
        print_stat(out, "pair_cache_hit_pct",
                   kPercent * safe_ratio(d(s.pair_cache_hits), d(s.pair_cache_probes)));
    }
}

[[nodiscard]] std::string net_architecture_name() {
    std::string name;
    if constexpr (nnue::kQuad4b) {
        name = "quad4b";
    } else if constexpr (nnue::kQuad4) {
        name = "quad4";
    } else {
        name = "run1";
        if constexpr (nnue::kFtDim != 1024) name += "-ft" + std::to_string(nnue::kFtDim);
        if constexpr (nnue::kThreatInputs) name += "+threats";
        if constexpr (nnue::kRouter) name += "+router";
        if constexpr (nnue::kPawnPairs) name += "+pawnpairs";
    }
    return name;
}

}  // namespace

std::string bench_build_description(cpu::SimdPath simd_path, std::size_t threads,
                                    std::size_t hash_mb) {
    constexpr bool kPextSliders = MINIMICE_ATTACKS_PEXT != 0;
    return "net " + net_architecture_name() + " simd " + cpu::path_name(simd_path) +
           " sliders " + (kPextSliders ? "pext" : "magic") + " threads " +
           std::to_string(threads) + " hash " + std::to_string(hash_mb);
}

Result<BenchResult> run_bench(std::ostream& out, search::ThreadPool& pool,
                              const search::SearchOptions& options, int depth) {
    if (depth < 1 || depth > kMaxBenchDepth) {
        return Result<BenchResult>::fail("bench depth must be between 1 and " +
                                         std::to_string(kMaxBenchDepth));
    }

    if (pool.thread_count() > 1) {
        out << "info string bench: node counts are not deterministic with Threads > 1\n";
    }

    search::SearchLimits limits;
    limits.depth = depth;
    const search::SearchCallbacks no_callbacks{};

    BenchResult total;
    // Summed at full clock resolution and rounded once at the end, so short searches do not
    // each lose up to a millisecond.
    std::chrono::steady_clock::duration elapsed{};
    search::SearchStats stats_total;
    for (std::size_t i = 0; i < kBenchFenCount; ++i) {
        auto parsed = Position::from_fen(kBenchFens[i]);
        if (!parsed) {
            return Result<BenchResult>::fail("bench position " + std::to_string(i + 1) +
                                             " has an invalid FEN: " + parsed.error());
        }

        pool.clear();
        const auto start = std::chrono::steady_clock::now();
        if (auto started = pool.start_search(parsed.value(), limits, options, no_callbacks);
            !started) {
            return Result<BenchResult>::fail(started.error());
        }
        pool.wait();
        elapsed += std::chrono::steady_clock::now() - start;

        const std::uint64_t nodes = pool.nodes_total();
        total.nodes += nodes;
        if constexpr (search::kSearchStatsEnabled) {
            stats_total.add(pool.search_stats());
        }
        out << "info string bench " << (i + 1) << '/' << kBenchFenCount << " nodes " << nodes
            << '\n';
        out.flush();
    }

    const std::int64_t elapsed_us = std::max<std::int64_t>(
        1, std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
    total.elapsed_ms = elapsed_us / 1000;
    total.nps = static_cast<std::uint64_t>(static_cast<double>(total.nodes) * 1.0e6 /
                                           static_cast<double>(elapsed_us));

    if constexpr (search::kSearchStatsEnabled) {
        print_search_stats(out, stats_total);
    }

    out << "Nodes searched: " << total.nodes << '\n';
    out << "Time (ms): " << total.elapsed_ms << '\n';
    out << "Nodes/second: " << total.nps << '\n';
    out.flush();
    return Result<BenchResult>::ok(total);
}

}  // namespace mm::cli
