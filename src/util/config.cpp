// SPDX-License-Identifier: AGPL-3.0-or-later
#include "util/config.h"

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <system_error>

namespace mm::util {
namespace {

std::string trim(std::string_view sv) {
    const auto first = sv.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = sv.find_last_not_of(" \t\r\n");
    return std::string{sv.substr(first, last - first + 1)};
}

Result<std::int64_t> parse_int_strict(const std::string& key, const std::string& raw) {
    std::int64_t val = 0;
    const char* begin = raw.data();
    const char* end = raw.data() + raw.size();
    const auto res = std::from_chars(begin, end, val);
    if (res.ec != std::errc{} || res.ptr != end) {
        return Result<std::int64_t>::fail("config key '" + key + "' expects integer, got '" + raw +
                                          "'");
    }
    return Result<std::int64_t>::ok(val);
}

Result<double> parse_double_strict(const std::string& key, const std::string& raw) {
    if (raw.empty()) {
        return Result<double>::fail("config key '" + key + "' expects number, got empty value");
    }
    char* end = nullptr;
    const double val = std::strtod(raw.c_str(), &end);
    if (end != raw.c_str() + raw.size()) {
        return Result<double>::fail("config key '" + key + "' expects number, got '" + raw + "'");
    }
    return Result<double>::ok(val);
}

Result<bool> parse_bool_strict(const std::string& key, const std::string& raw) {
    if (raw == "true" || raw == "1") return Result<bool>::ok(true);
    if (raw == "false" || raw == "0") return Result<bool>::ok(false);
    return Result<bool>::fail("config key '" + key + "' expects true/false, got '" + raw + "'");
}

}  // namespace

Result<Config> Config::parse_text(std::string_view text) {
    Config cfg;
    std::istringstream stream{std::string{text}};
    std::string line;
    int line_no = 0;
    while (std::getline(stream, line)) {
        ++line_no;
        const auto comment = line.find('#');
        const std::string stripped = trim(comment == std::string::npos
                                              ? std::string_view{line}
                                              : std::string_view{line}.substr(0, comment));
        if (stripped.empty()) continue;

        const auto eq = stripped.find('=');
        if (eq == std::string::npos) {
            return Result<Config>::fail("config line " + std::to_string(line_no) +
                                        ": missing '='");
        }
        const std::string key = trim(std::string_view{stripped}.substr(0, eq));
        const std::string val = trim(std::string_view{stripped}.substr(eq + 1));
        if (key.empty()) {
            return Result<Config>::fail("config line " + std::to_string(line_no) + ": empty key");
        }
        if (cfg.values_.contains(key)) {
            return Result<Config>::fail("config line " + std::to_string(line_no) +
                                        ": duplicate key '" + key + "'");
        }
        cfg.values_.emplace(key, val);
    }
    return Result<Config>::ok(std::move(cfg));
}

Result<Config> Config::load_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return Result<Config>::fail("failed to open config file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_text(ss.str());
}

bool Config::has(const std::string& key) const noexcept { return values_.contains(key); }

Result<std::string> Config::require_string(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end() || it->second.empty()) {
        return Result<std::string>::fail("missing required config key '" + key + "'");
    }
    return Result<std::string>::ok(it->second);
}

Result<std::int64_t> Config::require_int(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
        return Result<std::int64_t>::fail("missing required config key '" + key + "'");
    }
    return parse_int_strict(key, it->second);
}

Result<double> Config::require_double(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
        return Result<double>::fail("missing required config key '" + key + "'");
    }
    return parse_double_strict(key, it->second);
}

Result<bool> Config::require_bool(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) {
        return Result<bool>::fail("missing required config key '" + key + "'");
    }
    return parse_bool_strict(key, it->second);
}

Result<std::string> Config::optional_string(const std::string& key, std::string fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end()) return Result<std::string>::ok(std::move(fallback));
    return Result<std::string>::ok(it->second);
}

Result<std::int64_t> Config::optional_int(const std::string& key, std::int64_t fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end()) return Result<std::int64_t>::ok(fallback);
    return parse_int_strict(key, it->second);
}

Result<double> Config::optional_double(const std::string& key, double fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end()) return Result<double>::ok(fallback);
    return parse_double_strict(key, it->second);
}

Result<bool> Config::optional_bool(const std::string& key, bool fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end()) return Result<bool>::ok(fallback);
    return parse_bool_strict(key, it->second);
}

}  // namespace mm::util
