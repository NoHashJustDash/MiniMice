// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mm::test {

struct PerftCase {
    std::string fen;
    std::vector<std::pair<int, std::uint64_t>> checks;
};

inline std::string trim_copy(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

inline std::vector<PerftCase> load_perft_fixture(const std::string& filename) {
    const std::string path = std::string{MINIMICE_TEST_DATA_DIR} + "/" + filename;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Failed to open test fixture: " + path);

    std::vector<PerftCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        line = trim_copy(line);
        if (line.empty() || line[0] == '#') continue;

        std::stringstream ss(line);
        std::string segment;
        PerftCase entry;

        if (!std::getline(ss, segment, ';')) continue;
        entry.fen = trim_copy(segment);

        while (std::getline(ss, segment, ';')) {
            std::istringstream pair_stream(segment);
            int depth = 0;
            std::uint64_t nodes = 0;
            if (!(pair_stream >> depth >> nodes)) {
                throw std::runtime_error("Malformed fixture segment in " + path + ": " + segment);
            }
            entry.checks.emplace_back(depth, nodes);
        }
        if (entry.fen.empty() || entry.checks.empty()) {
            throw std::runtime_error("Incomplete fixture line in " + path + ": " + line);
        }
        cases.push_back(std::move(entry));
    }
    return cases;
}

}  // namespace mm::test
