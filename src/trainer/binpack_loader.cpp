// SPDX-License-Identifier: AGPL-3.0-or-later
#include "trainer/binpack_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <utility>

namespace mm::trainer {
namespace {

std::uint64_t next_rng(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

struct Tally {
    std::uint64_t seen = 0;
    std::uint64_t no_score = 0;
    std::uint64_t in_check = 0;
    std::uint64_t capture_or_promotion = 0;
    std::uint64_t max_score = 0;
};

// Applies the configured filters; on acceptance builds the packed training position whose
// bt4_q field carries the score as an expectation-compatible Q value (score / 32000 for .q
// files, a logistic image of the centipawn score otherwise).
bool accept_record(const BinpackLoader::Options& options, const data::BinpackRecord& record,
                   Tally& tally, data::PackedPosition& out) {
    ++tally.seen;
    if (options.drop_no_score && record.skip()) {
        ++tally.no_score;
        return false;
    }
    if (options.drop_in_check && record.in_check) {
        ++tally.in_check;
        return false;
    }
    if (options.drop_capture_or_promotion &&
        (record.move_is_capture || record.move_is_promotion)) {
        ++tally.capture_or_promotion;
        return false;
    }
    if (options.max_abs_score > 0 && !record.skip() &&
        std::abs(static_cast<int>(record.score)) > options.max_abs_score) {
        ++tally.max_score;
        return false;
    }

    const int q_scale = static_cast<int>(data::kBt4QScale);
    int q_value = 0;
    if (options.score_is_q) {
        q_value = std::clamp(static_cast<int>(record.score), -q_scale, q_scale);
    } else {
        const double expectation =
            1.0 / (1.0 + std::exp(-static_cast<double>(record.score) / options.cp_scale));
        q_value = static_cast<int>(
            std::lround((2.0 * expectation - 1.0) * static_cast<double>(q_scale)));
    }
    out = data::pack_bitboards(record.pieces, record.side_to_move,
                               static_cast<std::uint8_t>(static_cast<int>(record.result) + 1),
                               0.0f, 0.0f, 0.0f);
    out.bt4_q = static_cast<std::int16_t>(q_value);
    return true;
}

Result<void> decode_filtered_block(const BinpackLoader::Options& options,
                                   const data::BinpackFile& file,
                                   data::BinpackBlockReader& reader,
                                   std::vector<std::uint8_t>& scratch,
                                   const data::BinpackBlockRef& block,
                                   std::vector<data::PackedPosition>& out, Tally& tally) {
    if (auto r = reader.read_block(block, scratch); !r) return r;
    auto decoded = data::decode_binpack_block(
        file.path(), block, scratch, [&](const data::BinpackRecord& record) {
            data::PackedPosition packed;
            if (accept_record(options, record, tally, packed)) out.push_back(packed);
        });
    if (!decoded) return Result<void>::fail(decoded.error());
    return Result<void>::ok();
}

Result<void> validate_options(const BinpackLoader::Options& options) {
    if (options.paths.empty()) return Result<void>::fail("binpack loader: no input files");
    if (options.batch_size == 0 || options.shuffle_capacity < options.batch_size) {
        return Result<void>::fail("binpack loader: shuffle_capacity must be >= batch_size > 0");
    }
    if (options.prefetch_batches == 0) {
        return Result<void>::fail("binpack loader: prefetch_batches must be > 0");
    }
    if (options.threads == 0) return Result<void>::fail("binpack loader: threads must be > 0");
    if (!(options.score_weight >= 0.0f && options.score_weight <= 1.0f)) {
        return Result<void>::fail("binpack loader: score_weight must be in [0, 1]");
    }
    if (!(options.cp_scale > 0.0)) {
        return Result<void>::fail("binpack loader: cp_scale must be > 0");
    }
    if (options.max_abs_score < 0) {
        return Result<void>::fail("binpack loader: max_abs_score must be >= 0");
    }
    if (options.validation_file.empty() != (options.validation_blocks == 0)) {
        return Result<void>::fail(
            "binpack loader: validation_file and validation_blocks must be set together");
    }
    if (!options.validation_file.empty() &&
        std::find(options.paths.begin(), options.paths.end(), options.validation_file) ==
            options.paths.end()) {
        return Result<void>::fail("binpack loader: validation_file is not one of the input files: " +
                                  options.validation_file);
    }
    return Result<void>::ok();
}

}  // namespace

BinpackLoader::~BinpackLoader() { stop(); }

Result<void> BinpackLoader::start(const Options& options) {
    stop();
    if (auto r = validate_options(options); !r) return r;

    std::vector<data::BinpackFile> files;
    files.reserve(options.paths.size());
    for (const auto& path : options.paths) {
        auto file = data::BinpackFile::open(path);
        if (!file) return Result<void>::fail(file.error());
        files.push_back(std::move(file.value()));
    }

    std::vector<BlockId> train_blocks;
    for (std::size_t f = 0; f < files.size(); ++f) {
        const std::size_t block_count = files[f].blocks().size();
        std::size_t usable = block_count;
        if (files[f].path() == options.validation_file) {
            if (options.validation_blocks >= block_count) {
                return Result<void>::fail("binpack loader: validation_blocks (" +
                                          std::to_string(options.validation_blocks) +
                                          ") covers the whole file " + files[f].path());
            }
            usable = block_count - options.validation_blocks;
        }
        for (std::size_t b = 0; b < usable; ++b) {
            train_blocks.push_back(
                BlockId{static_cast<std::uint32_t>(f), static_cast<std::uint32_t>(b)});
        }
    }
    if (train_blocks.empty()) return Result<void>::fail("binpack loader: no training blocks");

    opts_ = options;
    files_ = std::move(files);
    train_blocks_ = std::move(train_blocks);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        finished_ = false;
        error_.clear();
        queue_.clear();
        results_.clear();
        next_sequence_ = 0;
        emit_sequence_ = 0;
        total_jobs_ = opts_.cycle ? 0 : train_blocks_.size();
        window_ = static_cast<std::uint64_t>(opts_.threads) * 2U + 2U;
        prepare_epoch_order(0);
    }
    wait_seconds_.store(0.0, std::memory_order_relaxed);
    blocks_decoded_.store(0, std::memory_order_relaxed);
    positions_seen_.store(0, std::memory_order_relaxed);
    kept_.store(0, std::memory_order_relaxed);
    dropped_no_score_.store(0, std::memory_order_relaxed);
    dropped_in_check_.store(0, std::memory_order_relaxed);
    dropped_capture_or_promotion_.store(0, std::memory_order_relaxed);
    dropped_max_score_.store(0, std::memory_order_relaxed);
    start_time_ = std::chrono::steady_clock::now();

    assembler_ = std::thread(&BinpackLoader::assembler_loop, this);
    workers_.reserve(opts_.threads);
    for (std::size_t i = 0; i < opts_.threads; ++i) {
        workers_.emplace_back(&BinpackLoader::worker_loop, this);
    }
    return Result<void>::ok();
}

void BinpackLoader::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
    }
    cv_job_window_.notify_all();
    cv_result_.notify_all();
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
    if (assembler_.joinable()) assembler_.join();
    for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
}

bool BinpackLoader::next_batch(SparseBatch& out) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    cv_not_empty_.wait(lock, [&]() { return !queue_.empty() || finished_ || stop_requested_; });
    const double waited =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    wait_seconds_.store(wait_seconds_.load(std::memory_order_relaxed) + waited,
                        std::memory_order_relaxed);

    if (queue_.empty()) return false;
    out = std::move(queue_.front());
    queue_.pop_front();
    lock.unlock();
    cv_not_full_.notify_one();
    return true;
}

BinpackLoader::Stats BinpackLoader::stats() const noexcept {
    Stats s;
    s.blocks_decoded = blocks_decoded_.load(std::memory_order_relaxed);
    s.positions_seen = positions_seen_.load(std::memory_order_relaxed);
    s.kept = kept_.load(std::memory_order_relaxed);
    s.dropped_no_score = dropped_no_score_.load(std::memory_order_relaxed);
    s.dropped_in_check = dropped_in_check_.load(std::memory_order_relaxed);
    s.dropped_capture_or_promotion = dropped_capture_or_promotion_.load(std::memory_order_relaxed);
    s.dropped_max_score = dropped_max_score_.load(std::memory_order_relaxed);
    s.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
    return s;
}

void BinpackLoader::fail(const std::string& message) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_.empty()) error_ = message;
        finished_ = true;
    }
    cv_job_window_.notify_all();
    cv_result_.notify_all();
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
}

// Must be called with mutex_ held (or before the threads start).
void BinpackLoader::prepare_epoch_order(std::uint64_t epoch) {
    epoch_order_.resize(train_blocks_.size());
    std::iota(epoch_order_.begin(), epoch_order_.end(), std::uint32_t{0});
    std::uint64_t state = opts_.seed ^ ((epoch + 1U) * 0x9e3779b97f4a7c15ULL);
    for (std::size_t i = epoch_order_.size(); i-- > 1;) {
        const std::size_t j = static_cast<std::size_t>(next_rng(state) % (i + 1U));
        std::swap(epoch_order_[i], epoch_order_[j]);
    }
    order_epoch_ = epoch;
}

bool BinpackLoader::claim_job(std::uint64_t& sequence, BlockId& block) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_job_window_.wait(lock, [&]() {
        return stop_requested_ || finished_ || (!opts_.cycle && next_sequence_ >= total_jobs_) ||
               next_sequence_ < emit_sequence_ + window_;
    });
    if (stop_requested_ || finished_) return false;
    if (!opts_.cycle && next_sequence_ >= total_jobs_) return false;
    sequence = next_sequence_++;
    const std::uint64_t block_count = train_blocks_.size();
    const std::uint64_t epoch = sequence / block_count;
    if (epoch != order_epoch_) prepare_epoch_order(epoch);
    block = train_blocks_[epoch_order_[static_cast<std::size_t>(sequence % block_count)]];
    return true;
}

void BinpackLoader::worker_loop() {
    std::vector<data::BinpackBlockReader> readers;
    readers.reserve(files_.size());
    for (const auto& file : files_) {
        auto reader = data::BinpackBlockReader::open(file.path());
        if (!reader) {
            fail(reader.error());
            return;
        }
        readers.push_back(std::move(reader.value()));
    }
    std::vector<std::uint8_t> scratch;

    std::uint64_t sequence = 0;
    BlockId id;
    while (claim_job(sequence, id)) {
        BlockResult result;
        Tally tally;
        const data::BinpackFile& file = files_[id.file];
        if (auto r = decode_filtered_block(opts_, file, readers[id.file], scratch,
                                           file.blocks()[id.block], result.positions, tally);
            !r) {
            fail(r.error());
            return;
        }
        result.seen = tally.seen;
        result.dropped_no_score = tally.no_score;
        result.dropped_in_check = tally.in_check;
        result.dropped_capture_or_promotion = tally.capture_or_promotion;
        result.dropped_max_score = tally.max_score;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            results_.emplace(sequence, std::move(result));
        }
        cv_result_.notify_all();
    }
}

void BinpackLoader::assembler_loop() {
    std::vector<data::PackedPosition> shuffle(opts_.shuffle_capacity);
    std::size_t buffered = 0;
    std::uint64_t rng = opts_.seed ^ 0xa5a5a5a55a5a5a5aULL;

    SparseBatch building;
    building.features.reserve(opts_.batch_size);
    building.targets.reserve(opts_.batch_size);

    auto push_batch = [&](SparseBatch&& batch) -> bool {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_not_full_.wait(lock, [&]() {
            return queue_.size() < opts_.prefetch_batches || stop_requested_ || finished_;
        });
        if (stop_requested_ || finished_) return false;
        queue_.push_back(std::move(batch));
        lock.unlock();
        cv_not_empty_.notify_one();
        return true;
    };

    auto emit = [&](const data::PackedPosition& position) -> bool {
        building.features.push_back(data::decode_features(position));
        building.targets.push_back(position.blended_target(opts_.score_weight));
        if (building.size() == opts_.batch_size) {
            SparseBatch ready = std::move(building);
            building = SparseBatch{};
            building.features.reserve(opts_.batch_size);
            building.targets.reserve(opts_.batch_size);
            return push_batch(std::move(ready));
        }
        return true;
    };

    for (std::uint64_t sequence = 0;; ++sequence) {
        if (!opts_.cycle && sequence >= total_jobs_) break;

        BlockResult result;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_result_.wait(lock, [&]() {
                return stop_requested_ || finished_ || results_.count(sequence) != 0;
            });
            if (stop_requested_ || finished_) return;
            result = std::move(results_.extract(sequence).mapped());
            emit_sequence_ = sequence + 1U;
        }
        cv_job_window_.notify_all();

        blocks_decoded_.fetch_add(1, std::memory_order_relaxed);
        positions_seen_.fetch_add(result.seen, std::memory_order_relaxed);
        kept_.fetch_add(result.positions.size(), std::memory_order_relaxed);
        dropped_no_score_.fetch_add(result.dropped_no_score, std::memory_order_relaxed);
        dropped_in_check_.fetch_add(result.dropped_in_check, std::memory_order_relaxed);
        dropped_capture_or_promotion_.fetch_add(result.dropped_capture_or_promotion,
                                                std::memory_order_relaxed);
        dropped_max_score_.fetch_add(result.dropped_max_score, std::memory_order_relaxed);

        for (const data::PackedPosition& position : result.positions) {
            if (buffered < opts_.shuffle_capacity) {
                shuffle[buffered++] = position;
            } else {
                const std::size_t slot =
                    static_cast<std::size_t>(next_rng(rng) % opts_.shuffle_capacity);
                const data::PackedPosition evicted = shuffle[slot];
                shuffle[slot] = position;
                if (!emit(evicted)) return;
            }
        }
    }

    // Finite run: drain the shuffle buffer in random order.
    for (std::size_t i = buffered; i-- > 0;) {
        const std::size_t j = static_cast<std::size_t>(next_rng(rng) % (i + 1U));
        std::swap(shuffle[i], shuffle[j]);
        if (!emit(shuffle[i])) return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
    }
    cv_not_empty_.notify_all();
    cv_job_window_.notify_all();
}

Result<std::vector<data::PackedPosition>> BinpackLoader::load_validation(const Options& options,
                                                                         std::size_t max_positions) {
    using Out = Result<std::vector<data::PackedPosition>>;
    if (auto r = validate_options(options); !r) return Out::fail(r.error());
    if (options.validation_file.empty()) {
        return Out::fail("binpack loader: no validation split configured");
    }
    if (max_positions == 0) return Out::fail("binpack loader: max_positions must be > 0");

    auto file = data::BinpackFile::open(options.validation_file);
    if (!file) return Out::fail(file.error());
    const std::size_t block_count = file.value().blocks().size();
    if (options.validation_blocks >= block_count) {
        return Out::fail("binpack loader: validation_blocks covers the whole file " +
                         options.validation_file);
    }
    auto reader = data::BinpackBlockReader::open(options.validation_file);
    if (!reader) return Out::fail(reader.error());

    std::vector<data::PackedPosition> all;
    std::vector<std::uint8_t> scratch;
    Tally tally;
    for (std::size_t b = block_count - options.validation_blocks; b < block_count; ++b) {
        if (auto r = decode_filtered_block(options, file.value(), reader.value(), scratch,
                                           file.value().blocks()[b], all, tally);
            !r) {
            return Out::fail(r.error());
        }
    }
    if (all.empty()) {
        return Out::fail("binpack loader: validation blocks yielded no positions after filtering");
    }

    const std::size_t take = std::min(max_positions, all.size());
    std::vector<data::PackedPosition> picked;
    picked.reserve(take);
    for (std::size_t i = 0; i < take; ++i) {
        const std::size_t at = static_cast<std::size_t>(
            (static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(all.size())) /
            static_cast<std::uint64_t>(take));
        picked.push_back(all[at]);
    }
    return Out::ok(std::move(picked));
}

}  // namespace mm::trainer
