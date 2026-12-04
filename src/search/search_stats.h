// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>

// Optional per-worker search counters for diagnosis (which pruning rule fires how often). They
// exist only when the build defines MINIMICE_SEARCH_STATS; otherwise kSearchStatsEnabled is false
// and every counting helper compiles to nothing (if constexpr), so the default engine pays no
// cost and its node counts are unchanged.
namespace mm::search {

#if defined(MINIMICE_SEARCH_STATS)
inline constexpr bool kSearchStatsEnabled = true;
#else
inline constexpr bool kSearchStatsEnabled = false;
#endif

struct SearchStats {
    std::uint64_t main_nodes = 0;             // search() nodes (after the stop checks)
    std::uint64_t qs_nodes = 0;               // qsearch() nodes
    std::uint64_t tt_probes = 0;
    std::uint64_t tt_hits = 0;
    std::uint64_t tt_cutoffs = 0;             // non-PV transposition-table returns in search()
    std::uint64_t qs_tt_cutoffs = 0;
    std::uint64_t qs_stand_pat_cutoffs = 0;
    std::uint64_t rfp_cutoffs = 0;
    std::uint64_t razor_cutoffs = 0;
    std::uint64_t nmp_tries = 0;
    std::uint64_t nmp_cutoffs = 0;
    std::uint64_t probcut_cutoffs = 0;
    std::uint64_t lmp_skips = 0;
    std::uint64_t futility_prunes = 0;
    std::uint64_t see_prunes_quiet = 0;
    std::uint64_t see_prunes_noisy = 0;
    std::uint64_t singular_tries = 0;
    std::uint64_t singular_extensions = 0;
    std::uint64_t multicut_cutoffs = 0;
    std::uint64_t negative_extensions = 0;
    std::uint64_t beta_cutoffs = 0;
    std::uint64_t first_move_cutoffs = 0;
    std::uint64_t cutoff_move_index_sum = 0;
    std::uint64_t lmr_searches = 0;
    std::uint64_t lmr_researches = 0;
    std::uint64_t lmr_reduction_sum_1024 = 0;
    std::uint64_t pawn_cache_probes = 0;      // pawn-pair, Quad-4, Quad-4b builds; 0 otherwise
    std::uint64_t pawn_cache_hits = 0;
    std::uint64_t pair_cache_probes = 0;      // Quad-4 (pair cache), Quad-4b (quadrant cache)
    std::uint64_t pair_cache_hits = 0;

    // Field-wise sum.
    void add(const SearchStats& other) noexcept {
        main_nodes += other.main_nodes;
        qs_nodes += other.qs_nodes;
        tt_probes += other.tt_probes;
        tt_hits += other.tt_hits;
        tt_cutoffs += other.tt_cutoffs;
        qs_tt_cutoffs += other.qs_tt_cutoffs;
        qs_stand_pat_cutoffs += other.qs_stand_pat_cutoffs;
        rfp_cutoffs += other.rfp_cutoffs;
        razor_cutoffs += other.razor_cutoffs;
        nmp_tries += other.nmp_tries;
        nmp_cutoffs += other.nmp_cutoffs;
        probcut_cutoffs += other.probcut_cutoffs;
        lmp_skips += other.lmp_skips;
        futility_prunes += other.futility_prunes;
        see_prunes_quiet += other.see_prunes_quiet;
        see_prunes_noisy += other.see_prunes_noisy;
        singular_tries += other.singular_tries;
        singular_extensions += other.singular_extensions;
        multicut_cutoffs += other.multicut_cutoffs;
        negative_extensions += other.negative_extensions;
        beta_cutoffs += other.beta_cutoffs;
        first_move_cutoffs += other.first_move_cutoffs;
        cutoff_move_index_sum += other.cutoff_move_index_sum;
        lmr_searches += other.lmr_searches;
        lmr_researches += other.lmr_researches;
        lmr_reduction_sum_1024 += other.lmr_reduction_sum_1024;
        pawn_cache_probes += other.pawn_cache_probes;
        pawn_cache_hits += other.pawn_cache_hits;
        pair_cache_probes += other.pair_cache_probes;
        pair_cache_hits += other.pair_cache_hits;
    }
};

}  // namespace mm::search
