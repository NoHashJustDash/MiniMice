// SPDX-License-Identifier: AGPL-3.0-or-later
#include "trainer/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>

namespace mm::trainer {
namespace {

std::uint64_t next_rng(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

Result<data::DatasetHeader> read_and_validate_header(const std::string& path,
                                                     std::uint64_t& out_file_bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return Result<data::DatasetHeader>::fail("failed to open dataset: " + path);

    const auto end_pos = in.tellg();
    if (end_pos < static_cast<std::streamoff>(sizeof(data::DatasetHeader))) {
        return Result<data::DatasetHeader>::fail("dataset smaller than header: " + path);
    }
    out_file_bytes = static_cast<std::uint64_t>(end_pos);
    in.seekg(0, std::ios::beg);

    data::DatasetHeader header{};
    if (!in.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        return Result<data::DatasetHeader>::fail("failed to read dataset header: " + path);
    }
    if (header.magic != data::kDataMagic || header.version != data::kDataVersion ||
        header.record_size != sizeof(data::PackedPosition)) {
        return Result<data::DatasetHeader>::fail("invalid dataset header magic/version: " + path);
    }
    const std::uint64_t expected_bytes =
        sizeof(data::DatasetHeader) + header.count * sizeof(data::PackedPosition);
    if (out_file_bytes != expected_bytes) {
        return Result<data::DatasetHeader>::fail(
            "dataset byte size mismatch in " + path + " (expected " +
            std::to_string(expected_bytes) + ", got " + std::to_string(out_file_bytes) + ")");
    }
    return Result<data::DatasetHeader>::ok(header);
}

}  // namespace

Result<std::vector<data::PackedPosition>> load_packed_dataset(const std::string& path,
                                                              std::size_t max_records) {
    std::uint64_t file_bytes = 0;
    auto hdr = read_and_validate_header(path, file_bytes);
    if (!hdr) return Result<std::vector<data::PackedPosition>>::fail(hdr.error());

    std::size_t count = static_cast<std::size_t>(hdr.value().count);
    if (max_records > 0 && count > max_records) count = max_records;

    std::vector<data::PackedPosition> out(count);
    std::ifstream in(path, std::ios::binary);
    if (!in) return Result<std::vector<data::PackedPosition>>::fail("failed to open: " + path);
    in.seekg(static_cast<std::streamoff>(sizeof(data::DatasetHeader)), std::ios::beg);
    if (count > 0 &&
        !in.read(reinterpret_cast<char*>(out.data()),
                 static_cast<std::streamsize>(count * sizeof(data::PackedPosition)))) {
        return Result<std::vector<data::PackedPosition>>::fail("failed reading records: " + path);
    }
    return Result<std::vector<data::PackedPosition>>::ok(std::move(out));
}

DatasetLoader::~DatasetLoader() { stop(); }

Result<void> DatasetLoader::start(const Options& options) {
    stop();
    if (options.batch_size == 0 || options.shuffle_capacity < options.batch_size) {
        return Result<void>::fail("shuffle_capacity must be >= batch_size > 0");
    }

    std::uint64_t file_bytes = 0;
    auto hdr = read_and_validate_header(options.path, file_bytes);
    if (!hdr) return Result<void>::fail(hdr.error());
    if (hdr.value().count < options.batch_size) {
        return Result<void>::fail("dataset has fewer records than one batch");
    }

    opts_ = options;
    total_records_ = hdr.value().count;
    stop_requested_ = false;
    finished_ = false;
    error_.clear();
    wait_seconds_.store(0.0, std::memory_order_relaxed);
    queue_.clear();

    worker_ = std::thread(&DatasetLoader::worker_loop, this);
    return Result<void>::ok();
}

void DatasetLoader::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
    }
    cv_not_full_.notify_all();
    cv_not_empty_.notify_all();
    if (worker_.joinable()) worker_.join();
}

bool DatasetLoader::next_batch(SparseBatch& out) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    cv_not_empty_.wait(lock, [&]() { return !queue_.empty() || finished_ || stop_requested_; });
    const double waited =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double prev = wait_seconds_.load(std::memory_order_relaxed);
    wait_seconds_.store(prev + waited, std::memory_order_relaxed);

    if (queue_.empty()) return false;
    out = std::move(queue_.front());
    queue_.pop_front();
    lock.unlock();
    cv_not_full_.notify_one();
    return true;
}

void DatasetLoader::worker_loop() {
    std::vector<data::PackedPosition> shuffle_buf(opts_.shuffle_capacity);
    std::size_t buf_size = 0;
    std::uint64_t rng = opts_.seed;

    constexpr std::size_t kChunkRecords = 65536;
    std::vector<data::PackedPosition> io_chunk(kChunkRecords);

    SparseBatch building;
    building.features.reserve(opts_.batch_size);
    building.targets.reserve(opts_.batch_size);

    auto push_batch = [&](SparseBatch&& batch) -> bool {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_not_full_.wait(lock, [&]() {
            return queue_.size() < opts_.prefetch_batches || stop_requested_;
        });
        if (stop_requested_) return false;
        queue_.push_back(std::move(batch));
        lock.unlock();
        cv_not_empty_.notify_one();
        return true;
    };

    auto emit_record = [&](const data::PackedPosition& rec) -> bool {
        building.features.push_back(data::decode_features(rec));
        building.targets.push_back(rec.blended_target(opts_.bt4_weight));
        if (building.size() == opts_.batch_size) {
            SparseBatch ready = std::move(building);
            building = SparseBatch{};
            building.features.reserve(opts_.batch_size);
            building.targets.reserve(opts_.batch_size);
            return push_batch(std::move(ready));
        }
        return true;
    };

    while (true) {
        std::ifstream in(opts_.path, std::ios::binary);
        if (!in) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = "worker failed to open dataset: " + opts_.path;
            finished_ = true;
            cv_not_empty_.notify_all();
            return;
        }
        in.seekg(static_cast<std::streamoff>(sizeof(data::DatasetHeader)), std::ios::beg);

        std::uint64_t remaining = total_records_;
        while (remaining > 0) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_requested_) {
                    finished_ = true;
                    cv_not_empty_.notify_all();
                    return;
                }
            }
            const std::size_t to_read =
                static_cast<std::size_t>(std::min<std::uint64_t>(remaining, kChunkRecords));
            if (!in.read(reinterpret_cast<char*>(io_chunk.data()),
                         static_cast<std::streamsize>(to_read * sizeof(data::PackedPosition)))) {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = "unexpected EOF reading dataset: " + opts_.path;
                finished_ = true;
                cv_not_empty_.notify_all();
                return;
            }
            remaining -= to_read;

            for (std::size_t i = 0; i < to_read; ++i) {
                if (buf_size < opts_.shuffle_capacity) {
                    shuffle_buf[buf_size++] = io_chunk[i];
                } else {
                    const std::size_t slot =
                        static_cast<std::size_t>(next_rng(rng) % opts_.shuffle_capacity);
                    const data::PackedPosition evicted = shuffle_buf[slot];
                    shuffle_buf[slot] = io_chunk[i];
                    if (!emit_record(evicted)) return;
                }
            }
        }

        if (!opts_.cycle) {
            // Drain shuffle buffer in Fisher-Yates random order.
            for (std::size_t i = buf_size; i-- > 0;) {
                const std::size_t j = static_cast<std::size_t>(next_rng(rng) % (i + 1));
                std::swap(shuffle_buf[i], shuffle_buf[j]);
                if (!emit_record(shuffle_buf[i])) return;
            }
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
    }
    cv_not_empty_.notify_all();
}

}  // namespace mm::trainer
