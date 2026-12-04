// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "data/packed_position.h"
#include "trainer/model_cpu.h"
#include "util/result.h"

namespace mm::trainer {

[[nodiscard]] Result<std::vector<data::PackedPosition>> load_packed_dataset(
    const std::string& path, std::size_t max_records = 0);

// Multi-threaded .mmdata batch producer with fixed-capacity random-replacement shuffle buffer
// and prefetched batch queue. Tracks consumer idle time waiting for batches.
class DatasetLoader {
   public:
    struct Options {
        std::string path;
        std::size_t batch_size = 16384;
        std::size_t shuffle_capacity = 262144;
        std::size_t prefetch_batches = 4;
        float bt4_weight = 0.75f;
        std::uint64_t seed = 0x123456789abcdef0ULL;
        bool cycle = true;
    };

    DatasetLoader() = default;
    ~DatasetLoader();

    DatasetLoader(const DatasetLoader&) = delete;
    DatasetLoader& operator=(const DatasetLoader&) = delete;

    [[nodiscard]] Result<void> start(const Options& options);
    void stop();

    // Pops the next decoded batch. Returns false only if cycle==false and data is exhausted,
    // or if an I/O error occurred (check error()).
    [[nodiscard]] bool next_batch(SparseBatch& out);

    [[nodiscard]] std::uint64_t dataset_records() const noexcept { return total_records_; }
    [[nodiscard]] double consumer_wait_seconds() const noexcept {
        return wait_seconds_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

   private:
    void worker_loop();

    Options opts_;
    std::uint64_t total_records_ = 0;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::deque<SparseBatch> queue_;
    bool stop_requested_ = false;
    bool finished_ = false;
    std::string error_;
    std::atomic<double> wait_seconds_{0.0};
};

}  // namespace mm::trainer
