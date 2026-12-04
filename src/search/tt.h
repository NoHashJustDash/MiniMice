// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <xmmintrin.h>

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "board/types.h"
#include "search/params.h"
#include "search/types.h"
#include "util/result.h"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

// Shared transposition table.
//
// Technique: clustered transposition table with generation ageing and depth-vs-age
// replacement, Chessprogramming wiki ("Transposition Table", "Replacement Strategy").
//
// Layout: the table is an array of 64-byte clusters, each holding six 10-byte entries. An
// entry is five 16-bit words that are read and written with relaxed atomics, so concurrent
// access by all search threads is data-race free. Torn entries (a reader sees words of two
// different writers) are detected by a 16-bit check word that folds the other words with the
// key (Technique: lockless hashing, key XOR data, Hyatt/Mann, Chessprogramming wiki "Shared
// Hash Table"): a mismatch simply reads as a miss.
//
//   word 0  check = key16 ^ fold(words 1..3, word 4 without its generation bits)
//   word 1  best move (Move::raw())
//   word 2  score (int16, mate scores stored relative to the node, see score_to_tt)
//   word 3  static evaluation (int16, the RAW net eval before correction/scaling, or
//           kScoreNone when the node was in check)
//   word 4  bits 0..7  depth + 1 (0 marks an empty slot; quiescence depth 0 is stored as 1)
//           bits 8..9  Bound, bit 10 PV flag, bits 11..15 generation
//
// Thread safety: probe, TtWriter::save, prefetch and hashfull may be called concurrently from
// any number of search threads. resize, clear and new_search must only be called while no
// search is running.
namespace mm::search {

inline constexpr std::size_t kTtEntriesPerCluster = 6;
inline constexpr std::size_t kTtClusterBytes = 64;
inline constexpr unsigned kTtGenerationBits = 5;
inline constexpr unsigned kTtGenerationMask = (1U << kTtGenerationBits) - 1U;
inline constexpr std::uint16_t kTtCheckedFlagsMask = 0x07FF;  // word 4 bits covered by the check

inline constexpr std::size_t kMinHashMb = 1;
inline constexpr std::size_t kMaxHashMb = 1U << 20;  // 1 TiB, a sanity bound
inline constexpr std::size_t kDefaultHashMb = 16;

struct TtEntry {
    std::array<std::atomic<std::uint16_t>, 5> words{};
};
static_assert(sizeof(TtEntry) == 10, "entry must be 10 bytes");

struct alignas(64) TtCluster {
    std::array<TtEntry, kTtEntriesPerCluster> entries{};
};
static_assert(sizeof(TtCluster) == kTtClusterBytes, "cluster must be one cache line");

namespace detail {

[[nodiscard]] inline std::uint64_t mul_hi64(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(_MSC_VER)
    return __umulh(a, b);
#else
    __extension__ typedef unsigned __int128 uint128;
    return static_cast<std::uint64_t>((static_cast<uint128>(a) * b) >> 64U);
#endif
}

// Folds the payload words of an entry into the 16 bits the check word is XORed with.
[[nodiscard]] inline std::uint16_t tt_fold(std::uint16_t move, std::uint16_t score,
                                           std::uint16_t eval, std::uint16_t flags) noexcept {
    return static_cast<std::uint16_t>(move ^ std::rotl(score, 5) ^ std::rotl(eval, 10) ^
                                      (flags & kTtCheckedFlagsMask));
}

}  // namespace detail

// Handle to the slot a probe selected (the matching entry on a hit, otherwise the entry the
// replacement policy chose). Valid until the next probe/clear/resize of the table; cheap to
// copy. A search node probes once, keeps the writer, and calls save() once at the end.
class TtWriter {
   public:
    TtWriter() noexcept = default;

    // Stores a result for the position with hash `key`.
    //   score  search score as seen from the node (mate scores relative to the root); ignored
    //          (probed back as kScoreNone) when bound is Bound::None
    //   ply    ply of the node, used to convert mate scores to node-relative form
    //   is_pv  the node was (or, for a hit, had been) a PV node
    //   depth  search depth in plies (>= 0; quiescence nodes pass kDepthQs, eval-only entries 0)
    //   move   best/cutoff move or Move::none(); when none and the slot holds the same
    //          position, the existing move is kept
    //   eval   raw static evaluation or kScoreNone
    //   force  write even when the skip rule below applies (PV nodes pass true)
    // Technique: depth-preferred replacement with a skip rule for shallower rewrites of the same
    // position, as in Reckless 0.9.0. The write is skipped
    // (the entry stays as it is) when the slot holds the SAME position, !force, the stored
    // generation is the current one, and new depth + tt_replace_depth_margin + 2 (PV nodes only)
    // is <= the stored depth. Every other write (a different position in the slot, force, a
    // deeper result, an older generation) overwrites.
    // Technique: secondary ageing of stale decisive entries, as in Stockfish 19 (written from a
    // prose description); behind params().sf_tt_aging, applied only on a skipped write: a stored
    // entry of depth >= sf_tta_min_depth that is not Exact and holds a mate score loses
    // sf_tta_drop depth (never below search depth 0, stored 1, so the slot does not turn empty).
    // With params().o2o_tt_move_on_skip on, a skipped write still replaces the stored move with
    // its own when it brings one (the rest of the entry stays).
    void save(std::uint64_t key, Score score, int ply, bool is_pv, Bound bound, int depth,
              Move move, Score eval, bool force = false) const noexcept {
        assert(slot_ != nullptr);
        assert(depth >= 0 && depth < 255);
        assert(score != kScoreNone && score > -kScoreInfinite && score < kScoreInfinite);
        const auto key16 = static_cast<std::uint16_t>(key);
        std::array<std::uint16_t, 5> old{};
        for (std::size_t i = 0; i < old.size(); ++i) {
            old[i] = slot_->words[i].load(std::memory_order_relaxed);
        }
        const unsigned old_depth8 = old[4] & 0xFFU;
        const bool same_key =
            old_depth8 != 0 &&
            old[0] == static_cast<std::uint16_t>(
                          key16 ^ detail::tt_fold(old[1], old[2], old[3], old[4]));

        if (move == Move::none() && same_key) move = Move::from_raw(old[1]);

        const SearchParams& p = params();
        const int new_depth8 = depth + 1;
        const bool same_generation =
            (static_cast<unsigned>(old[4]) >> 11U) == static_cast<unsigned>(generation_);
        const bool skip = same_key && !force && same_generation &&
                          new_depth8 + p.tt_replace_depth_margin + (is_pv ? 2 : 0) <=
                              static_cast<int>(old_depth8);

        if (skip) {
            std::uint16_t kept1 = old[1];
            std::uint16_t kept4 = old[4];
            if (p.sf_tt_aging != 0 && static_cast<int>(old_depth8) - 1 >= p.sf_tta_min_depth &&
                ((static_cast<unsigned>(old[4]) >> 8U) & 3U) !=
                    static_cast<unsigned>(Bound::Exact) &&
                is_mate_score(static_cast<std::int16_t>(old[2]))) {
                const unsigned lowered =
                    static_cast<int>(old_depth8) > p.sf_tta_drop + 1
                        ? old_depth8 - static_cast<unsigned>(p.sf_tta_drop)
                        : 1U;
                kept4 = static_cast<std::uint16_t>((static_cast<unsigned>(old[4]) & 0xFF00U) |
                                                   lowered);
            }
            // Technique: refreshing the stored move of a skipped write, as Stockfish does
            //. `move` still holds the stored move when the
            // write brought none (see above).
            if (p.o2o_tt_move_on_skip != 0) kept1 = move.raw();
            if (kept1 != old[1] || kept4 != old[4]) {
                const auto kept0 = static_cast<std::uint16_t>(
                    key16 ^ detail::tt_fold(kept1, old[2], old[3], kept4));
                if (kept1 != old[1]) slot_->words[1].store(kept1, std::memory_order_relaxed);
                if (kept4 != old[4]) slot_->words[4].store(kept4, std::memory_order_relaxed);
                slot_->words[0].store(kept0, std::memory_order_relaxed);
            }
            return;
        }

        const auto word1 = move.raw();
        const auto word2 = static_cast<std::uint16_t>(
            static_cast<std::int16_t>(score_to_tt(score, ply)));
        const auto word3 = static_cast<std::uint16_t>(static_cast<std::int16_t>(eval));
        const auto word4 = static_cast<std::uint16_t>(
            static_cast<unsigned>(new_depth8) | (static_cast<unsigned>(bound) << 8U) |
            ((is_pv ? 1U : 0U) << 10U) | (static_cast<unsigned>(generation_) << 11U));
        const auto word0 = static_cast<std::uint16_t>(
            key16 ^ detail::tt_fold(word1, word2, word3, word4));
        slot_->words[1].store(word1, std::memory_order_relaxed);
        slot_->words[2].store(word2, std::memory_order_relaxed);
        slot_->words[3].store(word3, std::memory_order_relaxed);
        slot_->words[4].store(word4, std::memory_order_relaxed);
        slot_->words[0].store(word0, std::memory_order_relaxed);
    }

    // Technique: penalising a stored entry whose bound did not fit, as in Stockfish 19 (written
    // from a prose description). Lowers the stored depth of the slot by `amount` (>= 1), never
    // below search depth 0 (stored depth 1), so the slot never turns empty. Only meaningful on the
    // writer of a probe that HIT (on a miss the slot is a replacement victim holding some other
    // position, whose depth would be lowered instead). No effect on an empty slot.
    void penalize(int amount) const noexcept {
        assert(slot_ != nullptr);
        if (amount <= 0) return;
        std::array<std::uint16_t, 5> w{};
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = slot_->words[i].load(std::memory_order_relaxed);
        }
        const unsigned depth8 = w[4] & 0xFFU;
        if (depth8 == 0) return;
        const unsigned lowered = static_cast<int>(depth8) > amount + 1
                                     ? depth8 - static_cast<unsigned>(amount)
                                     : 1U;
        if (lowered == depth8) return;
        // Recover the key16 the entry was written with, then re-seal the entry.
        const auto key16 =
            static_cast<std::uint16_t>(w[0] ^ detail::tt_fold(w[1], w[2], w[3], w[4]));
        const auto word4 =
            static_cast<std::uint16_t>((static_cast<unsigned>(w[4]) & 0xFF00U) | lowered);
        const auto word0 =
            static_cast<std::uint16_t>(key16 ^ detail::tt_fold(w[1], w[2], w[3], word4));
        slot_->words[4].store(word4, std::memory_order_relaxed);
        slot_->words[0].store(word0, std::memory_order_relaxed);
    }

   private:
    friend class TranspositionTable;
    TtWriter(TtEntry* slot, std::uint8_t generation) noexcept
        : slot_(slot), generation_(generation) {}

    TtEntry* slot_ = nullptr;
    std::uint8_t generation_ = 0;
};

// Result of a probe. On a miss everything except `writer` holds its default value.
struct TtProbe {
    bool hit = false;
    Move move = Move::none();       // may be Move::none() even on a hit; validate with
                                    // is_pseudo_legal() before use (torn/colliding entries)
    Score score = kScoreNone;       // converted with score_from_tt (ply, rule50); kScoreNone for Bound::None
    Score eval = kScoreNone;        // raw static eval stored by the writer, or kScoreNone
    int depth = 0;                  // stored search depth in plies (>= 0), 0 on a miss
    Bound bound = Bound::None;
    bool pv = false;                // the entry was written by a PV node
    TtWriter writer;                // always valid after a probe
};

class TranspositionTable {
   public:
    TranspositionTable() noexcept = default;
    ~TranspositionTable();
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    // (Re)allocates the table to `megabytes` MiB (kMinHashMb..kMaxHashMb) of zeroed clusters
    // through platform::aligned_large_alloc. Fails loudly (no silent fallback) when the
    // allocation fails or when require_large_pages is set and large pages are unavailable. On
    // failure the previous table, if any, stays in place unchanged. The new table is
    // cleared and the generation reset.
    [[nodiscard]] Result<void> resize(std::size_t megabytes, bool require_large_pages);

    // Zeroes every cluster using `threads` (>= 1) threads and resets the generation.
    void clear(std::size_t threads);

    // Starts a new search: bumps the generation (mod 32). Called once per `go`, before the
    // worker threads start.
    void new_search() noexcept {
        generation_ = static_cast<std::uint8_t>((generation_ + 1U) & kTtGenerationMask);
    }

    // Hints the CPU to load the cluster of `key`. Called by Worker::do_move right after
    // make_move with the child's key, and nowhere else.
    void prefetch(std::uint64_t key) const noexcept {
        _mm_prefetch(reinterpret_cast<const char*>(&clusters_[cluster_index(key)]), _MM_HINT_T0);
    }

    // Looks `key` up. `ply` and `rule50` (halfmove clock of the probed position) are used to
    // convert a stored mate score back to the node's frame (score_from_tt). Refreshes the
    // generation of a hit entry. Precondition: the table has been resized (non-empty).
    [[nodiscard]] TtProbe probe(std::uint64_t key, int ply, int rule50) const noexcept {
        assert(clusters_ != nullptr && cluster_count_ > 0);
        TtCluster& cluster = clusters_[cluster_index(key)];
        const auto key16 = static_cast<std::uint16_t>(key);
        const SearchParams& p = params();

        TtEntry* victim = &cluster.entries[0];
        int victim_relevance = 0;
        bool victim_set = false;

        for (TtEntry& entry : cluster.entries) {
            std::array<std::uint16_t, 5> w{};
            for (std::size_t i = 0; i < w.size(); ++i) {
                w[i] = entry.words[i].load(std::memory_order_relaxed);
            }
            const unsigned depth8 = w[4] & 0xFFU;
            if (depth8 != 0 &&
                w[0] == static_cast<std::uint16_t>(key16 ^ detail::tt_fold(w[1], w[2], w[3], w[4]))) {
                if ((static_cast<unsigned>(w[4]) >> 11U) != static_cast<unsigned>(generation_)) {
                    const auto refreshed = static_cast<std::uint16_t>(
                        (w[4] & kTtCheckedFlagsMask) |
                        (static_cast<unsigned>(generation_) << 11U));
                    entry.words[4].store(refreshed, std::memory_order_relaxed);
                }
                TtProbe result;
                result.hit = true;
                result.move = Move::from_raw(w[1]);
                result.bound = static_cast<Bound>((w[4] >> 8U) & 3U);
                // An eval-only entry (Bound::None) carries no search score.
                result.score = result.bound == Bound::None
                                   ? kScoreNone
                                   : score_from_tt(static_cast<std::int16_t>(w[2]), ply, rule50);
                result.eval = static_cast<std::int16_t>(w[3]);
                result.depth = static_cast<int>(depth8) - 1;
                result.pv = ((w[4] >> 10U) & 1U) != 0;
                result.writer = TtWriter(&entry, generation_);
                return result;
            }
            int relevance = 0;
            if (depth8 == 0) {
                relevance = -(1 << 20);
            } else {
                const int age = static_cast<int>(
                    (static_cast<unsigned>(generation_) - (static_cast<unsigned>(w[4]) >> 11U)) &
                    kTtGenerationMask);
                relevance = static_cast<int>(depth8) - p.tt_age_weight * age;
            }
            if (!victim_set || relevance < victim_relevance) {
                victim = &entry;
                victim_relevance = relevance;
                victim_set = true;
            }
        }

        TtProbe miss;
        miss.writer = TtWriter(victim, generation_);
        return miss;
    }

    // Approximate fill of the table in permille (0..1000): the share of entries in the first
    // 1000 clusters that were written or refreshed in the current generation.
    [[nodiscard]] int hashfull() const noexcept;

    [[nodiscard]] std::size_t size_mb() const noexcept { return size_mb_; }
    [[nodiscard]] std::size_t cluster_count() const noexcept { return cluster_count_; }
    [[nodiscard]] bool using_large_pages() const noexcept { return large_pages_; }
    [[nodiscard]] std::uint8_t generation() const noexcept { return generation_; }

   private:
    [[nodiscard]] std::size_t cluster_index(std::uint64_t key) const noexcept {
        return static_cast<std::size_t>(detail::mul_hi64(key, cluster_count_));
    }

    TtCluster* clusters_ = nullptr;
    std::size_t cluster_count_ = 0;
    std::size_t size_mb_ = 0;
    std::size_t allocated_bytes_ = 0;  // exact request passed to aligned_large_alloc
    bool large_pages_ = false;         // large pages were required (and therefore obtained)
    std::uint8_t generation_ = 0;
};

}  // namespace mm::search
