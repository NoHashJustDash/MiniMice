// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

#include "util/result.h"

namespace mm::util {

// Simple strict key = value configuration parser written for MiniMice.
// Fails loudly on malformed lines, duplicate keys, missing required keys, or bad types.
class Config {
   public:
    [[nodiscard]] static Result<Config> parse_text(std::string_view text);
    [[nodiscard]] static Result<Config> load_file(const std::string& path);

    [[nodiscard]] bool has(const std::string& key) const noexcept;

    [[nodiscard]] Result<std::string> require_string(const std::string& key) const;
    [[nodiscard]] Result<std::int64_t> require_int(const std::string& key) const;
    [[nodiscard]] Result<double> require_double(const std::string& key) const;
    [[nodiscard]] Result<bool> require_bool(const std::string& key) const;

    [[nodiscard]] Result<std::string> optional_string(const std::string& key,
                                                      std::string fallback) const;
    [[nodiscard]] Result<std::int64_t> optional_int(const std::string& key,
                                                    std::int64_t fallback) const;
    [[nodiscard]] Result<double> optional_double(const std::string& key, double fallback) const;
    [[nodiscard]] Result<bool> optional_bool(const std::string& key, bool fallback) const;

   private:
    std::unordered_map<std::string, std::string> values_;
};

}  // namespace mm::util
