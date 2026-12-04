// SPDX-License-Identifier: AGPL-3.0-or-later
#include "tools/spsa/spsa.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <system_error>

namespace mm::tools::spsa {
namespace {

constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;

// Technique: splitmix64 generator (Steele, Lea, Flood 2014).
std::uint64_t splitmix64_next(std::uint64_t& x) noexcept {
    x += kGolden;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::string_view trim(std::string_view sv) noexcept {
    const auto first = sv.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = sv.find_last_not_of(" \t\r\n");
    return sv.substr(first, last - first + 1);
}

// Splits text into lines on '\n'; a trailing newline does not produce an extra line.
std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const auto nl = text.find('\n', pos);
        if (nl == std::string_view::npos) {
            lines.push_back(text.substr(pos));
            break;
        }
        lines.push_back(text.substr(pos, nl - pos));
        pos = nl + 1;
    }
    return lines;
}

bool parse_double(std::string_view sv, double& out) {
    if (sv.empty()) return false;
    const std::string tmp{sv};
    char* end = nullptr;
    const double v = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size()) return false;
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
}

void check_sizes(const std::vector<ParamSpec>& params, std::size_t n, const char* what) {
    if (params.size() != n) {
        throw std::invalid_argument(std::string("spsa: ") + what + " size does not match params");
    }
}

std::string fmt6(double v) {
    std::string buf(512, '\0');
    const int len = std::snprintf(buf.data(), buf.size(), "%.6f", v);
    if (len < 0 || static_cast<std::size_t>(len) >= buf.size()) {
        throw std::runtime_error("spsa: cannot format value");
    }
    buf.resize(static_cast<std::size_t>(len));
    return buf;
}

Result<std::vector<ParamSpec>> line_fail(int line_no, const std::string& msg) {
    return Result<std::vector<ParamSpec>>::fail("param file line " + std::to_string(line_no) +
                                                ": " + msg);
}

}  // namespace

Result<std::vector<ParamSpec>> parse_param_file(std::string_view text) {
    std::vector<ParamSpec> out;
    int line_no = 0;
    for (const std::string_view raw : split_lines(text)) {
        ++line_no;
        const std::string_view line = trim(raw);
        if (line.empty() || line.front() == '#') continue;

        std::vector<std::string_view> fields;
        std::size_t pos = 0;
        while (true) {
            const auto comma = line.find(',', pos);
            if (comma == std::string_view::npos) {
                fields.push_back(trim(line.substr(pos)));
                break;
            }
            fields.push_back(trim(line.substr(pos, comma - pos)));
            pos = comma + 1;
        }
        if (fields.size() != 7) {
            return line_fail(line_no, "expected 7 fields, got " + std::to_string(fields.size()));
        }

        ParamSpec p;
        if (fields[0].empty()) return line_fail(line_no, "empty parameter name");
        p.name = std::string{fields[0]};
        if (fields[1] == "int") {
            p.is_int = true;
        } else if (fields[1] == "float") {
            p.is_int = false;
        } else {
            return line_fail(line_no, "unknown type '" + std::string{fields[1]} +
                                          "' (expected int or float)");
        }
        double* const targets[5] = {&p.start, &p.min, &p.max, &p.c_end, &p.r_end};
        for (std::size_t i = 0; i < 5; ++i) {
            if (!parse_double(fields[i + 2], *targets[i])) {
                return line_fail(line_no,
                                 "non-numeric field '" + std::string{fields[i + 2]} + "'");
            }
        }
        if (p.min > p.max) return line_fail(line_no, "min > max");
        if (p.start < p.min || p.start > p.max) {
            return line_fail(line_no, "start outside [min, max]");
        }
        if (!(p.c_end > 0)) return line_fail(line_no, "c_end must be > 0");
        if (!(p.r_end > 0)) return line_fail(line_no, "r_end must be > 0");
        for (const ParamSpec& q : out) {
            if (q.name == p.name) {
                return line_fail(line_no, "duplicate name '" + p.name + "'");
            }
        }
        out.push_back(std::move(p));
    }
    if (out.empty()) {
        return Result<std::vector<ParamSpec>>::fail("param file: no parameters");
    }
    return Result<std::vector<ParamSpec>>::ok(std::move(out));
}

double c_at(const ParamSpec& p, const Schedule& s, int k) noexcept {
    const double n = static_cast<double>(s.iterations);
    const double c = p.c_end * std::pow(n, s.gamma);
    return c / std::pow(static_cast<double>(k) + 1.0, s.gamma);
}

double a_at(const ParamSpec& p, const Schedule& s, int k) noexcept {
    const double n = static_cast<double>(s.iterations);
    const double big_a = s.a_ratio * n;
    const double a_end = p.r_end * p.c_end * p.c_end;
    const double a = a_end * std::pow(big_a + n, s.alpha);
    return a / std::pow(big_a + static_cast<double>(k) + 1.0, s.alpha);
}

State initial_state(const std::vector<ParamSpec>& params, std::uint64_t seed) {
    State st;
    st.iteration = 0;
    st.seed = seed;
    st.theta.reserve(params.size());
    for (const ParamSpec& p : params) st.theta.push_back(p.start);
    return st;
}

Perturbation perturb(const std::vector<ParamSpec>& params, const State& state,
                     const Schedule& s) {
    check_sizes(params, state.theta.size(), "state.theta");
    Perturbation out;
    const std::size_t n = params.size();
    out.sign.resize(n);
    out.plus.resize(n);
    out.minus.resize(n);

    std::uint64_t rng =
        state.seed ^ (kGolden * (static_cast<std::uint64_t>(state.iteration) + 1U));
    for (std::size_t i = 0; i < n; ++i) {
        const ParamSpec& p = params[i];
        out.sign[i] = (splitmix64_next(rng) & 1U) != 0U ? 1 : -1;
        const double ck = c_at(p, s, state.iteration);
        const double d = ck * static_cast<double>(out.sign[i]);
        double plus = std::clamp(state.theta[i] + d, p.min, p.max);
        double minus = std::clamp(state.theta[i] - d, p.min, p.max);
        if (p.is_int) {
            plus = std::clamp(std::round(plus), p.min, p.max);
            minus = std::clamp(std::round(minus), p.min, p.max);
        }
        out.plus[i] = plus;
        out.minus[i] = minus;
    }
    return out;
}

void apply_result(const std::vector<ParamSpec>& params, State& state, const Schedule& s,
                  const Perturbation& pert, double result) {
    check_sizes(params, state.theta.size(), "state.theta");
    check_sizes(params, pert.sign.size(), "perturbation.sign");
    for (std::size_t i = 0; i < params.size(); ++i) {
        const ParamSpec& p = params[i];
        const double ck = c_at(p, s, state.iteration);
        const double ak = a_at(p, s, state.iteration);
        const double next =
            state.theta[i] + ak * result * static_cast<double>(pert.sign[i]) / ck;
        state.theta[i] = std::clamp(next, p.min, p.max);
    }
    state.iteration += 1;
}

std::string serialize_state(const std::vector<ParamSpec>& params, const State& state) {
    check_sizes(params, state.theta.size(), "state.theta");
    std::string out = "iteration " + std::to_string(state.iteration) + "\n";
    out += "seed " + std::to_string(state.seed) + "\n";
    for (std::size_t i = 0; i < params.size(); ++i) {
        out += "theta " + params[i].name + " " + fmt6(state.theta[i]) + "\n";
    }
    return out;
}

Result<State> parse_state(std::string_view text, const std::vector<ParamSpec>& params) {
    const auto fail = [](int line_no, const std::string& msg) {
        return Result<State>::fail("state line " + std::to_string(line_no) + ": " + msg);
    };

    State st;
    bool have_iter = false;
    bool have_seed = false;
    int line_no = 0;
    for (const std::string_view raw : split_lines(text)) {
        ++line_no;
        const std::string_view line = trim(raw);
        if (line.empty()) continue;

        if (line.starts_with("iteration ")) {
            if (have_iter) return fail(line_no, "duplicate iteration");
            const std::string_view v = trim(line.substr(10));
            int val = 0;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), val);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size() || val < 0) {
                return fail(line_no, "bad iteration '" + std::string{v} + "'");
            }
            st.iteration = val;
            have_iter = true;
        } else if (line.starts_with("seed ")) {
            if (have_seed) return fail(line_no, "duplicate seed");
            const std::string_view v = trim(line.substr(5));
            std::uint64_t val = 0;
            const auto res = std::from_chars(v.data(), v.data() + v.size(), val);
            if (res.ec != std::errc{} || res.ptr != v.data() + v.size()) {
                return fail(line_no, "bad seed '" + std::string{v} + "'");
            }
            st.seed = val;
            have_seed = true;
        } else if (line.starts_with("theta ")) {
            if (!have_iter || !have_seed) {
                return fail(line_no, "theta before iteration and seed");
            }
            const std::string_view rest = trim(line.substr(6));
            const auto sp = rest.find_last_of(" \t");
            if (sp == std::string_view::npos) return fail(line_no, "theta needs name and value");
            const std::string_view name = trim(rest.substr(0, sp));
            const std::string_view val_text = trim(rest.substr(sp + 1));
            const std::size_t idx = st.theta.size();
            if (idx >= params.size()) return fail(line_no, "more theta lines than parameters");
            if (name != params[idx].name) {
                return fail(line_no, "expected parameter '" + params[idx].name + "', got '" +
                                         std::string{name} + "'");
            }
            double v = 0;
            if (!parse_double(val_text, v)) {
                return fail(line_no, "bad theta value '" + std::string{val_text} + "'");
            }
            st.theta.push_back(v);
        } else {
            return fail(line_no, "unrecognised line '" + std::string{line} + "'");
        }
    }
    if (!have_iter) return Result<State>::fail("state: missing iteration line");
    if (!have_seed) return Result<State>::fail("state: missing seed line");
    if (st.theta.size() != params.size()) {
        return Result<State>::fail("state: expected " + std::to_string(params.size()) +
                                   " theta lines, got " + std::to_string(st.theta.size()));
    }
    return Result<State>::ok(std::move(st));
}

std::string format_values(const std::vector<ParamSpec>& params,
                          const std::vector<double>& values) {
    check_sizes(params, values.size(), "values");
    std::string out;
    for (std::size_t i = 0; i < params.size(); ++i) {
        out += params[i].name + "=";
        out += params[i].is_int ? std::to_string(std::lround(values[i])) : fmt6(values[i]);
        out += "\n";
    }
    return out;
}

}  // namespace mm::tools::spsa
