// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "util/result.h"

namespace mm::tools::spsa {

// Technique: simultaneous perturbation stochastic approximation (Spall 1992, 1998).
// Pure computation: parameter file parsing, gain schedules, perturbation, update, state text.

struct ParamSpec {
    std::string name;
    bool is_int = true;
    double start = 0;
    double min = 0;
    double max = 0;
    double c_end = 0;
    double r_end = 0;
};

// One parameter per line: "name, int|float, start, min, max, c_end, r_end". Blank lines and
// lines whose first non-space character is '#' are skipped. Fails with the 1-based line number.
[[nodiscard]] Result<std::vector<ParamSpec>> parse_param_file(std::string_view text);

struct Schedule {
    int iterations = 0;
    double alpha = 0.602;
    double gamma = 0.101;
    double a_ratio = 0.1;
};

// N = iterations, A = a_ratio * N. Per parameter: c = c_end * N^gamma; a_end = r_end * c_end^2;
// a = a_end * (A + N)^alpha. At iteration k (0-based): c_k = c / (k+1)^gamma;
// a_k = a / (A + k + 1)^alpha.
[[nodiscard]] double c_at(const ParamSpec& p, const Schedule& s, int k) noexcept;
[[nodiscard]] double a_at(const ParamSpec& p, const Schedule& s, int k) noexcept;

struct State {
    int iteration = 0;
    std::uint64_t seed = 0;
    std::vector<double> theta;  // in parameter order
};

[[nodiscard]] State initial_state(const std::vector<ParamSpec>& params, std::uint64_t seed);

struct Perturbation {
    std::vector<int> sign;  // each -1 or +1
    std::vector<double> plus;
    std::vector<double> minus;
};

// Signs come from splitmix64 seeded with (seed ^ (0x9E3779B97F4A7C15 * (iteration + 1))), bit 0
// of the i-th output (set -> +1). Throws std::invalid_argument when state.theta does not match
// params in size (programming error).
[[nodiscard]] Perturbation perturb(const std::vector<ParamSpec>& params, const State& state,
                                   const Schedule& s);

// result = wins - losses of the "plus" engine. theta[i] += a_k * result * sign[i] / c_k, clamped
// to [min, max]; state.iteration += 1. Throws std::invalid_argument on a size mismatch.
void apply_result(const std::vector<ParamSpec>& params, State& state, const Schedule& s,
                  const Perturbation& pert, double result);

[[nodiscard]] std::string serialize_state(const std::vector<ParamSpec>& params,
                                          const State& state);

// Fails unless the names match params exactly, in order, and every line parses.
[[nodiscard]] Result<State> parse_state(std::string_view text,
                                        const std::vector<ParamSpec>& params);

// "name=value" per line; int params rounded with std::lround, float params with 6 decimals.
[[nodiscard]] std::string format_values(const std::vector<ParamSpec>& params,
                                        const std::vector<double>& values);

}  // namespace mm::tools::spsa
