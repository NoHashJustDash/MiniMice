// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_spsa <config-file>: SPSA tuning driver. Each iteration plays one fastchess match
// between a "plus" and a "minus" perturbation of the parameters and moves theta accordingly.
// Technique: simultaneous perturbation stochastic approximation (Spall 1992, 1998).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "tools/spsa/match_runner.h"
#include "tools/spsa/spsa.h"
#include "util/config.h"

namespace {

using mm::tools::spsa::EngineOption;

int fail(const std::string& message) {
    std::cerr << "error: " << message << '\n';
    return 1;
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

mm::Result<std::vector<EngineOption>> parse_fixed_options(const std::string& text) {
    std::vector<EngineOption> out;
    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find(';', start);
        if (end == std::string::npos) end = text.size();
        const std::string item = trim(text.substr(start, end - start));
        start = end + 1;
        if (item.empty()) continue;
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            return mm::Result<std::vector<EngineOption>>::fail("fixed_options entry '" + item +
                                                               "' is not Name=Value");
        }
        EngineOption opt{trim(item.substr(0, eq)), trim(item.substr(eq + 1))};
        if (opt.name.empty()) {
            return mm::Result<std::vector<EngineOption>>::fail("fixed_options entry '" + item +
                                                               "' has an empty name");
        }
        out.push_back(std::move(opt));
    }
    return mm::Result<std::vector<EngineOption>>::ok(std::move(out));
}

mm::Result<std::string> read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return mm::Result<std::string>::fail("cannot open '" + path + "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) return mm::Result<std::string>::fail("read error on '" + path + "'");
    return mm::Result<std::string>::ok(ss.str());
}

std::vector<EngineOption> to_options(const std::vector<mm::tools::spsa::ParamSpec>& params,
                                     const std::vector<double>& values) {
    std::vector<EngineOption> out;
    out.reserve(params.size());
    for (std::size_t i = 0; i < params.size(); ++i) {
        std::string v;
        if (params[i].is_int) {
            v = std::to_string(std::lround(values[i]));
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.6f", values[i]);
            v = buf;
        }
        out.push_back(EngineOption{params[i].name, std::move(v)});
    }
    return out;
}

// Writes the state to <path>.tmp, then renames it over <path>.
mm::Result<void> write_state_atomically(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return mm::Result<void>::fail("cannot write '" + tmp + "'");
        out << text;
        out.flush();
        if (!out) return mm::Result<void>::fail("write error on '" + tmp + "'");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        return mm::Result<void>::fail("cannot rename '" + tmp + "' to '" + path +
                                      "': " + ec.message());
    }
    return mm::Result<void>::ok();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return fail("usage: minimice_spsa <config-file>");

    auto cfg_res = mm::util::Config::load_file(argv[1]);
    if (!cfg_res) return fail(cfg_res.error());
    const auto& cfg = cfg_res.value();

    auto fastchess = cfg.require_string("fastchess");
    auto engine = cfg.require_string("engine");
    auto eval_file = cfg.optional_string("eval_file", "");
    auto book = cfg.require_string("book");
    auto book_format = cfg.optional_string("book_format", "pgn");
    auto tc = cfg.optional_string("tc", "8+0.08");
    auto hash = cfg.optional_int("hash", 16);
    auto threads = cfg.optional_int("threads", 1);
    auto concurrency = cfg.require_int("concurrency");
    auto pairs = cfg.optional_int("pairs_per_iteration", 8);
    auto iterations = cfg.require_int("iterations");
    auto seed = cfg.optional_int("seed", 1);
    auto params_file = cfg.require_string("params_file");
    auto state_file = cfg.require_string("state_file");
    auto log_file = cfg.require_string("log_file");
    auto work_dir = cfg.require_string("work_dir");
    auto fixed_text = cfg.optional_string("fixed_options", "");

    const mm::tools::spsa::Schedule default_schedule{};
    auto alpha = cfg.optional_double("alpha", default_schedule.alpha);
    auto gamma = cfg.optional_double("gamma", default_schedule.gamma);
    auto a_ratio = cfg.optional_double("a_ratio", default_schedule.a_ratio);

    if (!fastchess) return fail(fastchess.error());
    if (!engine) return fail(engine.error());
    if (!eval_file) return fail(eval_file.error());
    if (!book) return fail(book.error());
    if (!book_format) return fail(book_format.error());
    if (!tc) return fail(tc.error());
    if (!hash) return fail(hash.error());
    if (!threads) return fail(threads.error());
    if (!concurrency) return fail(concurrency.error());
    if (!pairs) return fail(pairs.error());
    if (!iterations) return fail(iterations.error());
    if (!seed) return fail(seed.error());
    if (!params_file) return fail(params_file.error());
    if (!state_file) return fail(state_file.error());
    if (!log_file) return fail(log_file.error());
    if (!work_dir) return fail(work_dir.error());
    if (!fixed_text) return fail(fixed_text.error());
    if (!alpha) return fail(alpha.error());
    if (!gamma) return fail(gamma.error());
    if (!a_ratio) return fail(a_ratio.error());

    if (hash.value() < 1 || threads.value() < 1 || concurrency.value() < 1 ||
        pairs.value() < 1 || iterations.value() < 1 || seed.value() < 0) {
        return fail(
            "hash, threads, concurrency, pairs_per_iteration and iterations must be >= 1 "
            "and seed must be >= 0");
    }
    if (iterations.value() > 100000000) return fail("iterations is unreasonably large");

    auto fixed = parse_fixed_options(fixed_text.value());
    if (!fixed) return fail(fixed.error());

    mm::tools::spsa::MatchConfig match;
    match.fastchess = fastchess.value();
    match.engine = engine.value();
    match.eval_file = eval_file.value();
    match.book = book.value();
    match.book_format = book_format.value();
    match.tc = tc.value();
    match.hash_mb = static_cast<int>(hash.value());
    match.threads = static_cast<int>(threads.value());
    match.concurrency = static_cast<int>(concurrency.value());
    match.pairs = static_cast<int>(pairs.value());
    match.fixed_options = fixed.value();

    mm::tools::spsa::Schedule schedule;
    schedule.iterations = static_cast<int>(iterations.value());
    schedule.alpha = alpha.value();
    schedule.gamma = gamma.value();
    schedule.a_ratio = a_ratio.value();

    auto params_text = read_text_file(params_file.value());
    if (!params_text) return fail(params_text.error());
    auto params_res = mm::tools::spsa::parse_param_file(params_text.value());
    if (!params_res) return fail(params_file.value() + ": " + params_res.error());
    const auto& params = params_res.value();

    std::error_code ec;
    std::filesystem::create_directories(work_dir.value(), ec);
    if (ec) return fail("cannot create work_dir '" + work_dir.value() + "': " + ec.message());

    mm::tools::spsa::State state;
    const bool have_state = std::filesystem::exists(state_file.value(), ec);
    if (ec) return fail("cannot check state_file '" + state_file.value() + "': " + ec.message());
    if (have_state) {
        auto state_text = read_text_file(state_file.value());
        if (!state_text) return fail(state_text.error());
        auto parsed = mm::tools::spsa::parse_state(state_text.value(), params);
        if (!parsed) return fail(state_file.value() + ": " + parsed.error());
        state = std::move(parsed).value();
        std::cout << "resuming from iteration " << state.iteration << '\n';
    } else {
        state = mm::tools::spsa::initial_state(params, static_cast<std::uint64_t>(seed.value()));
    }

    for (int k = state.iteration; k < schedule.iterations; ++k) {
        const auto pert = mm::tools::spsa::perturb(params, state, schedule);
        const auto plus = to_options(params, pert.plus);
        const auto minus = to_options(params, pert.minus);
        const std::string iter_log =
            (std::filesystem::path(work_dir.value()) / ("iter_" + std::to_string(k) + ".log"))
                .string();

        auto res = mm::tools::spsa::run_match(match, plus, minus,
                                              state.seed + static_cast<std::uint64_t>(k), iter_log);
        if (!res) return fail("iteration " + std::to_string(k) + ": " + res.error());
        const auto& m = res.value();

        mm::tools::spsa::apply_result(params, state, schedule, pert,
                                      static_cast<double>(m.wins - m.losses));

        auto saved = write_state_atomically(state_file.value(),
                                            mm::tools::spsa::serialize_state(params, state));
        if (!saved) return fail(saved.error());

        std::string values = mm::tools::spsa::format_values(params, state.theta);
        for (auto& c : values) {
            if (c == '\n') c = ' ';
        }
        const std::string line = "iter " + std::to_string(k) + " W " + std::to_string(m.wins) +
                                 " L " + std::to_string(m.losses) + " D " +
                                 std::to_string(m.draws) + " " + values;
        {
            std::ofstream log(log_file.value(), std::ios::app);
            if (!log) return fail("cannot append to log_file '" + log_file.value() + "'");
            log << line << '\n';
            log.flush();
            if (!log) return fail("write error on log_file '" + log_file.value() + "'");
        }
        std::cout << "[" << (k + 1) << "/" << schedule.iterations << "] W " << m.wins << " L "
                  << m.losses << " D " << m.draws << '\n';
        std::cout.flush();
    }

    std::cout << "final values:\n" << mm::tools::spsa::format_values(params, state.theta);
    return 0;
}
