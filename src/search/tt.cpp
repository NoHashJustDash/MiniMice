// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/tt.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "platform/large_pages.h"

namespace mm::search {

TranspositionTable::~TranspositionTable() {
    platform::large_free(clusters_, allocated_bytes_, large_pages_);
}

Result<void> TranspositionTable::resize(std::size_t megabytes, bool require_large_pages) {
    if (megabytes < kMinHashMb || megabytes > kMaxHashMb) {
        return Result<void>::fail("hash size " + std::to_string(megabytes) + " MiB is outside " +
                                  std::to_string(kMinHashMb) + ".." +
                                  std::to_string(kMaxHashMb));
    }
    const std::size_t bytes = megabytes * (std::size_t{1} << 20U);

    // Allocate first so that a failure leaves the previous table untouched.
    Result<void*> block = platform::aligned_large_alloc(bytes, require_large_pages);
    if (!block) {
        return Result<void>::fail("cannot allocate " + std::to_string(megabytes) +
                                  " MiB hash table: " + block.error());
    }

    platform::large_free(clusters_, allocated_bytes_, large_pages_);
    clusters_ = static_cast<TtCluster*>(block.value());
    cluster_count_ = bytes / kTtClusterBytes;
    size_mb_ = megabytes;
    allocated_bytes_ = bytes;
    large_pages_ = require_large_pages;
    // The allocator returns zero-filled memory, so the table is already clear.
    generation_ = 0;
    return Result<void>::ok();
}

void TranspositionTable::clear(std::size_t threads) {
    generation_ = 0;
    if (clusters_ == nullptr || cluster_count_ == 0) return;

    assert(threads >= 1);
    const std::size_t worker_count =
        std::clamp<std::size_t>(threads, 1, cluster_count_);
    const std::size_t per_worker = cluster_count_ / worker_count;

    const auto zero_range = [this](std::size_t first, std::size_t count) noexcept {
        // The entries are plain 16-bit words; no search thread runs while the table is cleared.
        std::memset(static_cast<void*>(clusters_ + first), 0, count * sizeof(TtCluster));
    };

    std::vector<std::thread> helpers;
    helpers.reserve(worker_count - 1);
    for (std::size_t i = 1; i < worker_count; ++i) {
        const std::size_t first = i * per_worker;
        const std::size_t count = (i + 1 == worker_count) ? cluster_count_ - first : per_worker;
        helpers.emplace_back(zero_range, first, count);
    }
    zero_range(0, per_worker);
    for (std::thread& helper : helpers) helper.join();
}

int TranspositionTable::hashfull() const noexcept {
    if (clusters_ == nullptr || cluster_count_ == 0) return 0;

    const std::size_t sampled = std::min<std::size_t>(1000, cluster_count_);
    std::size_t used = 0;
    for (std::size_t i = 0; i < sampled; ++i) {
        for (const TtEntry& entry : clusters_[i].entries) {
            const std::uint16_t word4 = entry.words[4].load(std::memory_order_relaxed);
            if ((word4 & 0xFFU) != 0 &&
                (static_cast<unsigned>(word4) >> 11U) == static_cast<unsigned>(generation_)) {
                ++used;
            }
        }
    }
    return static_cast<int>(used * 1000U / (sampled * kTtEntriesPerCluster));
}

}  // namespace mm::search
