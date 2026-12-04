// SPDX-License-Identifier: AGPL-3.0-or-later
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "board/attacks.h"
#include "data/lc0_reader.h"
#include "data/packed_position.h"
#include "platform/cpu_features.h"
#include "util/config.h"

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMinFreeDiskBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;  // 4 GiB margin

int fail_critical(const std::string& reason) {
    std::cout << "info string CRITICAL ERROR convert: " << reason << '\n';
    std::cout.flush();
    return 1;
}

mm::Result<mm::data::ShardStats> convert_shard_list(
    const std::string& shard_dir, const std::string& label_dir,
    const std::vector<std::string>& shards, const std::string& output_path, int threads) {
    std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return mm::Result<mm::data::ShardStats>::fail("failed to open output file: " + output_path);
    }

    mm::data::DatasetHeader header{};
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));

    std::atomic<std::size_t> next_shard{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::string first_error;

    std::mutex write_mutex;
    mm::data::ShardStats total_stats{};
    std::atomic<std::size_t> completed_shards{0};
    const auto t0 = std::chrono::steady_clock::now();

    const int worker_count = std::max(1, std::min(threads, static_cast<int>(shards.size())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(worker_count));

    for (int w = 0; w < worker_count; ++w) {
        workers.emplace_back([&]() {
            std::vector<mm::data::PackedPosition> local_buf;
            local_buf.reserve(65536);

            while (!failed.load(std::memory_order_relaxed)) {
                const std::size_t idx = next_shard.fetch_add(1);
                if (idx >= shards.size()) break;

                const std::string& shard = shards[idx];
                const std::string tar_path = shard_dir + "/" + shard;

                local_buf.clear();
                auto res = mm::data::stream_labelled_shard(
                    tar_path, label_dir, shard, [&](const mm::data::SampledRecord& rec) {
                        if (!rec.in_check && !rec.top_move_is_tactical) {
                            local_buf.push_back(rec.packed);
                        }
                    });
                if (!res) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (first_error.empty()) first_error = res.error();
                    return;
                }

                {
                    std::lock_guard<std::mutex> lock(write_mutex);
                    if (!local_buf.empty()) {
                        out.write(reinterpret_cast<const char*>(local_buf.data()),
                                  static_cast<std::streamsize>(
                                      local_buf.size() * sizeof(mm::data::PackedPosition)));
                        if (!out) {
                            failed.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> err_lock(error_mutex);
                            if (first_error.empty()) {
                                first_error = "disk write failed for " + output_path;
                            }
                            return;
                        }
                    }
                    total_stats.games_read += res.value().games_read;
                    total_stats.games_excluded += res.value().games_excluded;
                    total_stats.positions_total += res.value().positions_total;
                    total_stats.dropped_in_check += res.value().dropped_in_check;
                    total_stats.dropped_tactical += res.value().dropped_tactical;
                    total_stats.kept += res.value().kept;
                }

                const std::size_t done = completed_shards.fetch_add(1) + 1;
                if (done % 25 == 0 || done == shards.size()) {
                    const double elapsed =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count();
                    std::lock_guard<std::mutex> lock(write_mutex);
                    std::cout << "converted " << done << "/" << shards.size()
                              << " shards | total=" << total_stats.positions_total
                              << " kept=" << total_stats.kept << " ("
                              << static_cast<std::uint64_t>(
                                     static_cast<double>(total_stats.positions_total) /
                                     std::max(elapsed, 1e-3))
                              << " raw pos/s)\n";
                    std::cout.flush();
                }
            }
        });
    }

    for (auto& t : workers) t.join();

    if (failed.load()) {
        out.close();
        std::error_code ec;
        fs::remove(output_path, ec);
        return mm::Result<mm::data::ShardStats>::fail(first_error);
    }

    header.count = total_stats.kept;
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.flush();
    if (!out) {
        out.close();
        std::error_code ec;
        fs::remove(output_path, ec);
        return mm::Result<mm::data::ShardStats>::fail("failed to finalize header of " +
                                                      output_path);
    }

    return mm::Result<mm::data::ShardStats>::ok(total_stats);
}

}  // namespace

int main(int argc, char** argv) {
    const mm::cpu::Features features = mm::cpu::detect();
    if (const char* missing = mm::cpu::missing_baseline_feature(features); missing != nullptr) {
        std::fputs("info string CRITICAL ERROR startup: CPU lacks ", stdout);
        std::fputs(missing, stdout);
        std::fputs("; MiniMice requires x86-64-v3 (AVX2)\n", stdout);
        return 1;
    }

    if (argc != 2) {
        return fail_critical("usage: minimice_convert <config.cfg>");
    }

    mm::attacks::initialize();

    auto cfg_res = mm::util::Config::load_file(argv[1]);
    if (!cfg_res) return fail_critical(cfg_res.error());
    const auto& cfg = cfg_res.value();

    auto shard_dir = cfg.require_string("shard_dir");
    auto label_dir = cfg.require_string("label_dir");
    auto output_train = cfg.require_string("output_train");
    auto output_val = cfg.require_string("output_val");
    auto val_shard = cfg.require_string("val_shard");
    auto test_shard = cfg.require_string("test_shard");
    auto threads = cfg.optional_int("threads", 4);
    auto max_shards = cfg.optional_int("max_shards", 0);

    if (!shard_dir) return fail_critical(shard_dir.error());
    if (!label_dir) return fail_critical(label_dir.error());
    if (!output_train) return fail_critical(output_train.error());
    if (!output_val) return fail_critical(output_val.error());
    if (!val_shard) return fail_critical(val_shard.error());
    if (!test_shard) return fail_critical(test_shard.error());
    if (!threads) return fail_critical(threads.error());
    if (!max_shards) return fail_critical(max_shards.error());

    // Discover all shards with complete .done.json labels.
    std::vector<std::string> train_shards;
    bool found_val = false;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(shard_dir.value(), ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".tar") != 0) continue;
        if (!fs::exists(fs::path(label_dir.value()) / (name + ".done.json"))) continue;

        if (name == test_shard.value()) {
            continue;  // Keep test hour completely out of train and val.
        }
        if (name == val_shard.value()) {
            found_val = true;
            continue;
        }
        train_shards.push_back(name);
    }
    if (ec) return fail_critical("failed to list shard_dir: " + ec.message());
    std::sort(train_shards.begin(), train_shards.end());
    if (!found_val) {
        return fail_critical("validation shard not found or unlabelled: " + val_shard.value());
    }
    if (train_shards.empty()) {
        return fail_critical("no labelled training shards found in " + shard_dir.value());
    }
    if (max_shards.value() > 0 &&
        static_cast<std::size_t>(max_shards.value()) < train_shards.size()) {
        train_shards.resize(static_cast<std::size_t>(max_shards.value()));
    }

    // Estimate upper-bound output size from done.json row counts and verify free disk space.
    std::uint64_t total_labelled_rows = 0;
    for (const auto& shard : train_shards) {
        auto lbl = mm::data::ShardLabels::open(label_dir.value(), shard);
        if (!lbl) return fail_critical(lbl.error());
        total_labelled_rows += lbl.value().total_rows();
    }
    {
        auto val_lbl = mm::data::ShardLabels::open(label_dir.value(), val_shard.value());
        if (!val_lbl) return fail_critical(val_lbl.error());
        total_labelled_rows += val_lbl.value().total_rows();
    }

    const std::uint64_t worst_case_bytes =
        total_labelled_rows * sizeof(mm::data::PackedPosition) + 4096ULL;
    const fs::path out_dir = fs::path(output_train.value()).parent_path();
    if (!out_dir.empty()) fs::create_directories(out_dir, ec);
    const fs::space_info space = fs::space(out_dir.empty() ? fs::current_path() : out_dir, ec);
    if (ec) return fail_critical("failed to query free disk space: " + ec.message());

    const double expected_gib = static_cast<double>(worst_case_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double free_gib = static_cast<double>(space.available) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "Shards: " << train_shards.size() << " train + 1 val (test shard '"
              << test_shard.value() << "' excluded)\n";
    std::cout << "Total labelled rows: " << total_labelled_rows
              << " | Upper-bound output size: " << expected_gib
              << " GiB | Free disk space: " << free_gib << " GiB\n";
    if (space.available < worst_case_bytes + kMinFreeDiskBytes) {
        return fail_critical("insufficient free disk space (need upper-bound " +
                             std::to_string(worst_case_bytes) + " bytes + 4 GiB safety margin)");
    }

    std::cout << "Converting validation shard: " << val_shard.value() << '\n';
    auto val_stats = convert_shard_list(shard_dir.value(), label_dir.value(), {val_shard.value()},
                                        output_val.value(), 1);
    if (!val_stats) return fail_critical(val_stats.error());

    std::cout << "Validation complete: total=" << val_stats.value().positions_total
              << " kept=" << val_stats.value().kept
              << " dropped_check=" << val_stats.value().dropped_in_check
              << " dropped_tactical=" << val_stats.value().dropped_tactical << '\n';

    std::cout << "Converting " << train_shards.size() << " training shards with "
              << threads.value() << " threads...\n";
    auto train_stats = convert_shard_list(shard_dir.value(), label_dir.value(), train_shards,
                                          output_train.value(), static_cast<int>(threads.value()));
    if (!train_stats) return fail_critical(train_stats.error());

    std::cout << "Training conversion complete: games=" << train_stats.value().games_read
              << " total=" << train_stats.value().positions_total
              << " kept=" << train_stats.value().kept
              << " dropped_check=" << train_stats.value().dropped_in_check
              << " dropped_tactical=" << train_stats.value().dropped_tactical << '\n';
    return 0;
}
