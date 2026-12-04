// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "data/binpack.h"
#include "data/packed_position.h"
#include "trainer/model_cpu.h"
#include "util/result.h"

namespace mm::trainer {

// Multi-threaded batch producer that reads Stockfish-format .binpack files directly.
//
// Worker threads decode disjoint blocks (one block = one job). A single assembler thread takes
// the decoded blocks strictly in job order, feeds a fixed-capacity random-replacement shuffle
// buffer and builds batches, so the batch stream depends only on the seed and the options, not on
// the thread count or scheduling. Block order is reshuffled every epoch from the seed.
//
// Filters are applied in this order and each dropped position is counted once, under the first
// filter that rejects it: no-score entry, in check, played move is a capture or promotion,
// |score| above a limit.
//
// Targets: expectation = 0.5 * (1 + q) with q = score / 32000 for ".q" files (score_is_q), or a
// logistic of the centipawn score for ordinary binpacks. The batch target is
// score_weight * expectation + (1 - score_weight) * result, result being 0 / 0.5 / 1.
class BinpackLoader {
   public:
    struct Options {
        std::vector<std::string> paths;
        std::size_t batch_size = 16384;
        std::size_t shuffle_capacity = 524288;
        std::size_t prefetch_batches = 4;
        std::size_t threads = 4;  // block decoding threads (the assembler is one more thread)
        float score_weight = 0.75f;  // config key "score_weight"; train_main passes bt4_weight
        bool score_is_q = true;      // config key "score_is_q"
        double cp_scale = 400.0;     // centipawn scale of the logistic when score_is_q is false
        std::uint64_t seed = 0x123456789abcdef0ULL;
        bool cycle = true;

        bool drop_no_score = true;             // entries marked with the "no score" value
        bool drop_in_check = true;             // positions whose side to move is in check
        bool drop_capture_or_promotion = true;  // played move is a capture, en passant or promotion
        int max_abs_score = 0;  // drop |score| above this value; 0 disables the filter

        // Validation split: the last validation_blocks blocks of the file named here (must equal
        // one of `paths`) are never used for training. 0 / empty disables the split.
        std::string validation_file;
        std::size_t validation_blocks = 0;
    };

    struct Stats {
        std::uint64_t blocks_decoded = 0;
        std::uint64_t positions_seen = 0;
        std::uint64_t kept = 0;
        std::uint64_t dropped_no_score = 0;
        std::uint64_t dropped_in_check = 0;
        std::uint64_t dropped_capture_or_promotion = 0;
        std::uint64_t dropped_max_score = 0;
        double seconds = 0.0;  // since start()

        [[nodiscard]] double positions_per_second() const noexcept {
            return seconds > 0.0 ? static_cast<double>(positions_seen) / seconds : 0.0;
        }
    };

    BinpackLoader() = default;
    ~BinpackLoader();

    BinpackLoader(const BinpackLoader&) = delete;
    BinpackLoader& operator=(const BinpackLoader&) = delete;

    // Indexes every file, opens the readers and starts the threads. Requires
    // mm::attacks::initialize() to have run.
    [[nodiscard]] Result<void> start(const Options& options);
    void stop();

    // Pops the next batch. Returns false only if cycle == false and the data is exhausted, or on
    // an error (check error()).
    [[nodiscard]] bool next_batch(SparseBatch& out);

    [[nodiscard]] double consumer_wait_seconds() const noexcept {
        return wait_seconds_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] Stats stats() const noexcept;
    [[nodiscard]] std::size_t training_blocks() const noexcept { return train_blocks_.size(); }

    // Decodes the reserved validation blocks (same filters as training, deterministic order) and
    // returns up to max_positions positions spread evenly over those blocks. Fails if the options
    // do not define a validation split or the blocks yield no position.
    [[nodiscard]] static Result<std::vector<data::PackedPosition>> load_validation(
        const Options& options, std::size_t max_positions);

   private:
    struct BlockId {
        std::uint32_t file = 0;
        std::uint32_t block = 0;
    };

    struct BlockResult {
        std::vector<data::PackedPosition> positions;
        std::uint64_t seen = 0;
        std::uint64_t dropped_no_score = 0;
        std::uint64_t dropped_in_check = 0;
        std::uint64_t dropped_capture_or_promotion = 0;
        std::uint64_t dropped_max_score = 0;
    };

    void worker_loop();
    void assembler_loop();
    void fail(const std::string& message);
    [[nodiscard]] bool claim_job(std::uint64_t& sequence, BlockId& block);
    void prepare_epoch_order(std::uint64_t epoch);

    Options opts_;
    std::vector<data::BinpackFile> files_;
    std::vector<BlockId> train_blocks_;
    std::chrono::steady_clock::time_point start_time_{};

    std::vector<std::thread> workers_;
    std::thread assembler_;

    std::mutex mutex_;
    std::condition_variable cv_job_window_;  // workers wait for window space
    std::condition_variable cv_result_;      // assembler waits for the next block
    std::condition_variable cv_not_empty_;   // consumer waits for a batch
    std::condition_variable cv_not_full_;    // assembler waits for queue space

    std::uint64_t next_sequence_ = 0;  // next job to hand out
    std::uint64_t emit_sequence_ = 0;  // next job the assembler consumes
    std::uint64_t total_jobs_ = 0;     // jobs in total (non-cycling mode)
    std::uint64_t window_ = 0;         // jobs allowed in flight ahead of the assembler
    std::uint64_t order_epoch_ = 0;
    std::vector<std::uint32_t> epoch_order_;
    std::map<std::uint64_t, BlockResult> results_;
    std::deque<SparseBatch> queue_;
    bool stop_requested_ = false;
    bool finished_ = false;
    std::string error_;

    std::atomic<double> wait_seconds_{0.0};
    std::atomic<std::uint64_t> blocks_decoded_{0};
    std::atomic<std::uint64_t> positions_seen_{0};
    std::atomic<std::uint64_t> kept_{0};
    std::atomic<std::uint64_t> dropped_no_score_{0};
    std::atomic<std::uint64_t> dropped_in_check_{0};
    std::atomic<std::uint64_t> dropped_capture_or_promotion_{0};
    std::atomic<std::uint64_t> dropped_max_score_{0};
};

}  // namespace mm::trainer
