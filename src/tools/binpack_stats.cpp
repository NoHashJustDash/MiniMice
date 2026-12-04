// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_binpack_stats <file> [max_blocks]
//
// Streams a .binpack file with the MiniMice reader and prints block / chain / position counts,
// the number of no-score entries, in-check positions, capture and promotion moves, a score
// histogram, the result distribution and the decode speed. Any decode error is fatal and names
// the file and the byte offset.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "board/attacks.h"
#include "data/binpack.h"

namespace {

int fail_critical(const std::string& reason) {
    std::cout << "info string CRITICAL ERROR binpack_stats: " << reason << '\n';
    std::cout.flush();
    return 1;
}

constexpr std::size_t kScoreBuckets = 16;
constexpr int kBucketWidth = 4000;

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        return fail_critical("usage: minimice_binpack_stats <file> [max_blocks]");
    }
    const std::string path = argv[1];
    std::uint64_t max_blocks = 0;
    if (argc == 3) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || parsed == 0) {
            return fail_critical("max_blocks must be a positive integer");
        }
        max_blocks = static_cast<std::uint64_t>(parsed);
    }

    mm::attacks::initialize();

    auto file = mm::data::BinpackFile::open(path, max_blocks);
    if (!file) return fail_critical(file.error());
    auto reader = mm::data::BinpackBlockReader::open(path);
    if (!reader) return fail_critical(reader.error());

    std::uint64_t chains = 0;
    std::uint64_t positions = 0;
    std::uint64_t no_score = 0;
    std::uint64_t in_check = 0;
    std::uint64_t captures = 0;
    std::uint64_t promotions = 0;
    std::uint64_t capture_or_promotion = 0;
    std::uint64_t mid_game_stems = 0;
    std::array<std::uint64_t, kScoreBuckets> histogram{};
    std::array<std::uint64_t, 3> results{};  // loss, draw, win from the side to move's view
    std::string first_fen;

    std::vector<std::uint8_t> payload;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& block : file.value().blocks()) {
        if (auto r = reader.value().read_block(block, payload); !r) return fail_critical(r.error());
        auto decoded = mm::data::decode_binpack_block(
            path, block, payload, [&](const mm::data::BinpackRecord& record) {
                if (positions == 0) first_fen = mm::data::binpack_record_fen(record);
                ++positions;
                if (record.is_stem) {
                    ++chains;
                    if (record.ply > 0) ++mid_game_stems;
                }
                if (record.skip()) {
                    ++no_score;
                } else {
                    int bucket = (static_cast<int>(record.score) + 32000) / kBucketWidth;
                    if (bucket < 0) bucket = 0;
                    if (bucket >= static_cast<int>(kScoreBuckets)) {
                        bucket = static_cast<int>(kScoreBuckets) - 1;
                    }
                    ++histogram[static_cast<std::size_t>(bucket)];
                }
                if (record.in_check) ++in_check;
                if (record.move_is_capture) ++captures;
                if (record.move_is_promotion) ++promotions;
                if (record.move_is_capture || record.move_is_promotion) ++capture_or_promotion;
                ++results[static_cast<std::size_t>(static_cast<int>(record.result) + 1)];
            });
        if (!decoded) return fail_critical(decoded.error());
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::cout << "file: " << path << '\n';
    std::cout << "file bytes: " << file.value().size_bytes() << '\n';
    std::cout << "blocks decoded: " << file.value().blocks().size()
              << (file.value().covers_whole_file() ? " (whole file)" : " (limited by max_blocks)")
              << '\n';
    std::cout << "chains: " << chains << " (starting mid-game: " << mid_game_stems << ")\n";
    std::cout << "positions: " << positions << '\n';
    std::cout << "no-score (skip) entries: " << no_score << '\n';
    std::cout << "in check: " << in_check << '\n';
    std::cout << "capture moves: " << captures << ", promotion moves: " << promotions
              << ", capture or promotion: " << capture_or_promotion << '\n';
    std::cout << "results (side to move): loss " << results[0] << ", draw " << results[1]
              << ", win " << results[2] << '\n';
    std::cout << "score histogram (stored score, bucket width " << kBucketWidth << "):\n";
    for (std::size_t i = 0; i < kScoreBuckets; ++i) {
        const int low = static_cast<int>(i) * kBucketWidth - 32000;
        std::cout << "  [" << low << ", " << (low + kBucketWidth) << "): " << histogram[i] << '\n';
    }
    std::cout << "first position: " << first_fen << '\n';
    std::cout << "decode time: " << seconds << " s, "
              << (seconds > 0.0 ? static_cast<double>(positions) / seconds : 0.0)
              << " positions/s\n";
    return 0;
}
