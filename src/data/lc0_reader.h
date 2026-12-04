// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "board/types.h"
#include "data/packed_position.h"
#include "util/result.h"

namespace mm::data {

inline constexpr std::size_t kLc0RecordSize = 8356;
inline constexpr std::uint32_t kLc0SupportedVersion = 6;
inline constexpr std::uint32_t kLc0SupportedInputFormat = 1;
inline constexpr std::size_t kLc0PolicySize = 1858;
inline constexpr std::size_t kTeacherTopK = 16;

struct Lc0PolicyMove {
    Square from = kNoSquare;
    Square to = kNoSquare;
    char promo = '\0';  // '\0', 'q', 'r', or 'b' (knight promo is plain rank 7->8 move)
};

// C++ port of Mouse-MoE's Lc0 1858-entry policy decoder (mouse_moe/policy_map.py).
[[nodiscard]] Lc0PolicyMove decode_lc0_policy_move(std::uint16_t policy_index) noexcept;

// Exact IEEE-754 binary16 (float16) to binary32 (float) conversion.
[[nodiscard]] float fp16_to_fp32(std::uint16_t bits) noexcept;

struct SampledRecord {
    std::string game_name;
    std::size_t ply_index = 0;
    PackedPosition packed{};
    std::uint16_t bt4_top_move_idx = 0;
    bool in_check = false;
    bool top_move_is_tactical = false;  // capture, en passant, or promotion
};

struct ShardStats {
    std::uint64_t games_read = 0;
    std::uint64_t games_excluded = 0;
    std::uint64_t positions_total = 0;
    std::uint64_t dropped_in_check = 0;
    std::uint64_t dropped_tactical = 0;
    std::uint64_t kept = 0;
};

// Reads a single NumPy .npy array (v1.0 or v2.0, C-order, '<u2' or '<f2') by row range.
class NpyReader {
   public:
    [[nodiscard]] static Result<NpyReader> open(const std::string& path,
                                                const std::string& expected_descr,
                                                std::size_t expected_cols);

    [[nodiscard]] std::size_t num_rows() const noexcept { return rows_; }

    [[nodiscard]] Result<std::vector<std::uint16_t>> read_rows_u16(std::size_t start,
                                                                   std::size_t count) const;

   private:
    std::string path_;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<std::uint16_t> cached_;
};

// C++ port of Mouse-MoE's ShardLabels (mouse_moe/teacher.py).
class ShardLabels {
   public:
    [[nodiscard]] static Result<ShardLabels> open(const std::string& label_dir,
                                                  const std::string& shard_name);

    [[nodiscard]] std::uint64_t total_rows() const noexcept { return total_rows_; }
    [[nodiscard]] bool is_excluded(const std::string& game_name) const noexcept {
        return excluded_.contains(game_name);
    }

    struct GameRange {
        std::size_t start = 0;
        std::size_t length = 0;
    };

    [[nodiscard]] Result<GameRange> game_range(const std::string& game_name) const;
    [[nodiscard]] Result<std::vector<std::uint16_t>> read_idx(std::size_t start,
                                                              std::size_t length) const;
    [[nodiscard]] Result<std::vector<std::uint16_t>> read_prob_f16(std::size_t start,
                                                                   std::size_t length) const;
    [[nodiscard]] Result<std::vector<std::uint16_t>> read_wdl_f16(std::size_t start,
                                                                  std::size_t length) const;

   private:
    std::string shard_name_;
    std::uint64_t total_rows_ = 0;
    std::unordered_map<std::string, GameRange> offsets_;
    std::unordered_set<std::string> excluded_;
    NpyReader idx_;
    NpyReader prob_;
    NpyReader wdl_;
};

// Streams an Lc0 test91 .tar shard alongside its BT4 labels (port of mouse_moe/shards.py & v6.py).
// Invokes `on_record` for every decoded position (before filtering) so tests can inspect
// every field and the converter can apply the quiet-position filter.
[[nodiscard]] Result<ShardStats> stream_labelled_shard(
    const std::string& tar_path, const std::string& label_dir, const std::string& shard_name,
    const std::function<void(const SampledRecord&)>& on_record);

}  // namespace mm::data
