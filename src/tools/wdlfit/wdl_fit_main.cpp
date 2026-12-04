// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_wdl_fit --net <file.mmnnue> --positions <N> [--eval-scale <x/1024>] <file.binpack> ...
//
// Samples N positions from the binpacks, evaluates each with MiniMice's NNUE static evaluation
// (scaled like search::scale_net_eval), takes the game result from the record, groups the
// positions by material (search::wdl_material) and fits the three-outcome logistic model of
// src/search/wdl.h per material value by maximum likelihood. Then it fits cubic polynomials in
// t = m / 58 to a(m) and b(m) by least squares weighted by group size and prints the table, the
// coefficients and a ready-to-paste initializer for kDefaultWdlModel.
//
// Technique: maximum-likelihood fit of a logistic win/draw/loss model with a Nelder-Mead simplex
// search, Chessprogramming wiki ("Texel's Tuning Method" for the general idea of fitting
// evaluation-to-result models); the likelihood and the optimiser are written from the math.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "board/attacks.h"
#include "board/position.h"
#include "data/binpack.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"
#include "search/params.h"
#include "search/wdl.h"
#include "util/result.h"

namespace {

using mm::search::WdlModel;

constexpr int kMinGroupSize = 200;
constexpr int kScoreLimit = 4000;
constexpr std::uint64_t kSeed = 0x57444C46495421ULL;

struct Sample {
    std::int16_t score = 0;  // side to move's view, scaled, clamped to +-kScoreLimit
    std::int8_t result = 0;  // -1 loss, 0 draw, 1 win
};

struct Counts {
    double win = 0.0;
    double draw = 0.0;
    double loss = 0.0;
};

// Positions of one material value aggregated per distinct score.
struct Group {
    int material = 0;
    std::size_t total = 0;
    std::vector<std::pair<int, Counts>> by_score;
};

struct GroupFit {
    int material = 0;
    std::size_t total = 0;
    double a = 0.0;
    double b = 0.0;
    double log_likelihood = 0.0;
};

int fail(const std::string& reason) {
    std::cerr << "info string CRITICAL ERROR wdl_fit: " << reason << '\n';
    return 1;
}

// Negative log-likelihood of a group under (a, b). A probability below a floor is clamped, which
// makes a <= 0 (negative draw probability) extremely expensive and keeps the optimiser away.
double neg_log_likelihood(const Group& group, double a, double b) {
    if (!(b > 1e-3) || !(a > 1e-3) || b > 5000.0 || a > 20000.0) return 1e300;
    constexpr double kFloor = 1e-12;
    double sum = 0.0;
    for (const auto& [score, counts] : group.by_score) {
        const double s = static_cast<double>(score);
        const double win = 1.0 / (1.0 + std::exp((a - s) / b));
        const double loss = 1.0 / (1.0 + std::exp((a + s) / b));
        const double draw = 1.0 - win - loss;
        sum -= counts.win * std::log(std::max(win, kFloor));
        sum -= counts.loss * std::log(std::max(loss, kFloor));
        sum -= counts.draw * std::log(std::max(draw, kFloor));
    }
    return sum;
}

// Two-parameter Nelder-Mead on (a, ln b); derivative free, so robust for small groups.
GroupFit fit_group(const Group& group) {
    using Point = std::array<double, 2>;
    const auto cost = [&](const Point& p) {
        return neg_log_likelihood(group, p[0], std::exp(p[1]));
    };

    std::array<Point, 3> simplex = {Point{200.0, std::log(100.0)}, Point{260.0, std::log(100.0)},
                                    Point{200.0, std::log(140.0)}};
    std::array<double, 3> values{};
    for (std::size_t i = 0; i < 3; ++i) values[i] = cost(simplex[i]);

    for (int iteration = 0; iteration < 600; ++iteration) {
        std::array<std::size_t, 3> order = {0, 1, 2};
        std::sort(order.begin(), order.end(),
                  [&](std::size_t x, std::size_t y) { return values[x] < values[y]; });
        const std::size_t best = order[0];
        const std::size_t mid = order[1];
        const std::size_t worst = order[2];
        if (iteration > 20 &&
            std::abs(values[worst] - values[best]) <= 1e-10 * (1.0 + std::abs(values[best]))) {
            break;
        }
        const Point centroid = {(simplex[best][0] + simplex[mid][0]) / 2.0,
                                (simplex[best][1] + simplex[mid][1]) / 2.0};
        // centroid + factor * (centroid - worst): factor 1 reflects, 2 expands, -0.5 contracts
        // inside, 0.5 contracts outside.
        const auto toward = [&](double factor) {
            return Point{centroid[0] + factor * (centroid[0] - simplex[worst][0]),
                         centroid[1] + factor * (centroid[1] - simplex[worst][1])};
        };
        const Point reflected = toward(1.0);
        const double reflected_value = cost(reflected);
        if (reflected_value < values[best]) {
            const Point expanded = toward(2.0);
            const double expanded_value = cost(expanded);
            if (expanded_value < reflected_value) {
                simplex[worst] = expanded;
                values[worst] = expanded_value;
            } else {
                simplex[worst] = reflected;
                values[worst] = reflected_value;
            }
        } else if (reflected_value < values[mid]) {
            simplex[worst] = reflected;
            values[worst] = reflected_value;
        } else {
            const Point contracted = reflected_value < values[worst] ? toward(0.5) : toward(-0.5);
            const double contracted_value = cost(contracted);
            if (contracted_value < std::min(values[worst], reflected_value)) {
                simplex[worst] = contracted;
                values[worst] = contracted_value;
            } else {
                for (const std::size_t i : {mid, worst}) {
                    simplex[i] = {(simplex[i][0] + simplex[best][0]) / 2.0,
                                  (simplex[i][1] + simplex[best][1]) / 2.0};
                    values[i] = cost(simplex[i]);
                }
            }
        }
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < 3; ++i) {
        if (values[i] < values[best]) best = i;
    }
    GroupFit fit;
    fit.material = group.material;
    fit.total = group.total;
    fit.a = simplex[best][0];
    fit.b = std::exp(simplex[best][1]);
    fit.log_likelihood = -values[best];
    return fit;
}

// Weighted least-squares cubic y ~ c0 t^3 + c1 t^2 + c2 t + c3 through the normal equations,
// solved by Gaussian elimination with partial pivoting. False when the system is singular.
bool fit_cubic(const std::vector<double>& t, const std::vector<double>& y,
               const std::vector<double>& weight, std::array<double, 4>& coefficients) {
    std::array<std::array<double, 5>, 4> m{};
    for (std::size_t k = 0; k < t.size(); ++k) {
        const std::array<double, 4> basis = {t[k] * t[k] * t[k], t[k] * t[k], t[k], 1.0};
        for (std::size_t r = 0; r < 4; ++r) {
            for (std::size_t c = 0; c < 4; ++c) m[r][c] += weight[k] * basis[r] * basis[c];
            m[r][4] += weight[k] * basis[r] * y[k];
        }
    }
    for (std::size_t col = 0; col < 4; ++col) {
        std::size_t pivot = col;
        for (std::size_t r = col + 1; r < 4; ++r) {
            if (std::abs(m[r][col]) > std::abs(m[pivot][col])) pivot = r;
        }
        if (std::abs(m[pivot][col]) < 1e-12) return false;
        std::swap(m[col], m[pivot]);
        for (std::size_t r = col + 1; r < 4; ++r) {
            const double factor = m[r][col] / m[col][col];
            for (std::size_t c = col; c < 5; ++c) m[r][c] -= factor * m[col][c];
        }
    }
    for (std::size_t i = 4; i-- > 0;) {
        double value = m[i][4];
        for (std::size_t c = i + 1; c < 4; ++c) value -= m[i][c] * coefficients[c];
        coefficients[i] = value / m[i][i];
    }
    return true;
}

struct Options {
    std::string net_path;
    std::uint64_t positions = 0;
    int eval_scale = 973;  // the engine default (eval_scale in search/params.h), x/1024
    std::vector<std::string> files;
};

bool parse_uint(const std::string& text, std::uint64_t& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0') return false;
    out = value;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string usage =
        "usage: minimice_wdl_fit --net <file.mmnnue> --positions <N> [--eval-scale <x/1024>, default 973] "
        "<file.binpack> [more .binpack]";
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string value;
        const auto next = [&](const std::string& name, std::string& out) {
            if (i + 1 >= argc) return false;
            (void)name;
            out = argv[++i];
            return true;
        };
        if (arg == "--net") {
            if (!next(arg, options.net_path)) return fail("--net needs a value; " + usage);
        } else if (arg == "--positions") {
            if (!next(arg, value)) return fail("--positions needs a value; " + usage);
            if (!parse_uint(value, options.positions) || options.positions == 0) {
                return fail("--positions must be a positive integer");
            }
        } else if (arg == "--eval-scale") {
            if (!next(arg, value)) return fail("--eval-scale needs a value; " + usage);
            std::uint64_t scale = 0;
            if (!parse_uint(value, scale) || scale < 256 || scale > 2048) {
                return fail("--eval-scale must be an integer in [256, 2048] (x/1024)");
            }
            options.eval_scale = static_cast<int>(scale);
        } else if (arg.rfind("--", 0) == 0) {
            return fail("unknown option " + arg + "; " + usage);
        } else {
            options.files.push_back(arg);
        }
    }
    if (options.net_path.empty() || options.positions == 0 || options.files.empty()) {
        return fail(usage);
    }

    mm::attacks::initialize();
    mm::search::mutable_params().eval_scale = options.eval_scale;

    auto net = mm::nnue::Network::load_from_file(options.net_path);
    if (!net) return fail("cannot load net: " + net.error());
    const mm::nnue::KernelSet& kernels =
        mm::nnue::kernels_for_path(mm::cpu::best_path(mm::cpu::detect()));

    // Index every file and collect all blocks.
    struct BlockRef {
        std::size_t file;
        mm::data::BinpackBlockRef block;
    };
    std::vector<BlockRef> blocks;
    for (std::size_t f = 0; f < options.files.size(); ++f) {
        auto file = mm::data::BinpackFile::open(options.files[f]);
        if (!file) return fail(file.error());
        for (const auto& block : file.value().blocks()) blocks.push_back({f, block});
    }
    if (blocks.empty()) return fail("the binpack files contain no blocks");

    std::mt19937_64 rng(kSeed);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    const std::uint64_t use_blocks = std::min<std::uint64_t>(
        blocks.size(), std::max<std::uint64_t>(1, options.positions / 256));
    const std::uint64_t per_block = (options.positions + use_blocks - 1) / use_blocks;

    std::vector<std::unique_ptr<mm::data::BinpackBlockReader>> readers;
    for (const std::string& path : options.files) {
        auto reader = mm::data::BinpackBlockReader::open(path);
        if (!reader) return fail(reader.error());
        readers.push_back(
            std::make_unique<mm::data::BinpackBlockReader>(std::move(reader.value())));
    }

    std::vector<std::vector<Sample>> samples_by_material(mm::search::kWdlMaterialMax + 1);
    std::uint64_t collected = 0;
    std::uint64_t seen_total = 0;
    std::uint64_t skipped_eval = 0;
    std::vector<std::uint8_t> payload;
    const auto t0 = std::chrono::steady_clock::now();

    for (std::uint64_t b = 0; b < use_blocks && collected < options.positions; ++b) {
        const BlockRef& ref = blocks[static_cast<std::size_t>(b)];
        if (auto r = readers[ref.file]->read_block(ref.block, payload); !r) return fail(r.error());

        // Reservoir sample of up to per_block eligible records of this block.
        std::vector<mm::data::BinpackRecord> reservoir;
        std::uint64_t eligible = 0;
        auto decoded = mm::data::decode_binpack_block(
            options.files[ref.file], ref.block, payload,
            [&](const mm::data::BinpackRecord& record) {
                if (record.skip() || record.in_check) return;
                ++eligible;
                if (reservoir.size() < per_block) {
                    reservoir.push_back(record);
                } else {
                    const std::uint64_t slot = rng() % eligible;
                    if (slot < per_block) reservoir[static_cast<std::size_t>(slot)] = record;
                }
            });
        if (!decoded) return fail(decoded.error());
        seen_total += decoded.value();

        for (const mm::data::BinpackRecord& record : reservoir) {
            if (collected >= options.positions) break;
            auto position = mm::Position::from_fen(mm::data::binpack_record_fen(record));
            if (!position) {
                return fail("cannot rebuild a position from " + options.files[ref.file] + ": " +
                            position.error());
            }
            if (position.value().in_check()) {
                ++skipped_eval;
                continue;
            }
            const int raw =
                mm::nnue::evaluate_position(position.value(), *net.value(), kernels).score_cp;
            const int score =
                std::clamp(mm::search::scale_net_eval(raw), -kScoreLimit, kScoreLimit);
            const int material = mm::search::wdl_material(position.value());
            samples_by_material[static_cast<std::size_t>(material)].push_back(
                Sample{static_cast<std::int16_t>(score), record.result});
            ++collected;
        }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (collected == 0) return fail("no usable position was found");
    if (collected < options.positions) {
        std::cerr << "warning: only " << collected << " of " << options.positions
                  << " requested positions were available in the " << use_blocks
                  << " sampled blocks\n";
    }

    // Aggregate and fit.
    std::vector<GroupFit> fits;
    std::size_t small_groups = 0;
    for (int m = mm::search::kWdlMaterialMin; m <= mm::search::kWdlMaterialMax; ++m) {
        const std::vector<Sample>& samples = samples_by_material[static_cast<std::size_t>(m)];
        if (samples.empty()) continue;
        if (samples.size() < static_cast<std::size_t>(kMinGroupSize)) {
            ++small_groups;
            continue;
        }
        std::map<int, Counts> aggregated;
        for (const Sample& sample : samples) {
            Counts& c = aggregated[sample.score];
            if (sample.result > 0) {
                c.win += 1.0;
            } else if (sample.result < 0) {
                c.loss += 1.0;
            } else {
                c.draw += 1.0;
            }
        }
        Group group;
        group.material = m;
        group.total = samples.size();
        group.by_score.assign(aggregated.begin(), aggregated.end());
        fits.push_back(fit_group(group));
    }
    if (fits.size() < 4) {
        return fail("only " + std::to_string(fits.size()) +
                    " material groups have at least 200 positions; need at least 4 for the "
                    "cubic fit (use more positions)");
    }

    std::vector<double> t;
    std::vector<double> ya;
    std::vector<double> yb;
    std::vector<double> weight;
    for (const GroupFit& fit : fits) {
        t.push_back(static_cast<double>(fit.material) / mm::search::kWdlMaterialNorm);
        ya.push_back(fit.a);
        yb.push_back(fit.b);
        weight.push_back(static_cast<double>(fit.total));
    }
    WdlModel model{};
    if (!fit_cubic(t, ya, weight, model.a) || !fit_cubic(t, yb, weight, model.b)) {
        return fail("the polynomial fit is singular (too few distinct material values)");
    }

    std::printf("positions used: %llu of %llu seen in %llu blocks (%.1f s, %llu skipped)\n",
                static_cast<unsigned long long>(collected),
                static_cast<unsigned long long>(seen_total),
                static_cast<unsigned long long>(use_blocks), seconds,
                static_cast<unsigned long long>(skipped_eval));
    std::printf("eval scale: %d/1024, groups fitted: %zu, groups below %d positions skipped: %zu\n",
                options.eval_scale, fits.size(), kMinGroupSize, small_groups);
    std::printf("\n%8s %10s %10s %10s %10s %10s\n", "material", "count", "a", "b", "a(poly)",
                "b(poly)");
    for (const GroupFit& fit : fits) {
        std::printf("%8d %10zu %10.2f %10.2f %10.2f %10.2f\n", fit.material, fit.total, fit.a,
                    fit.b, mm::search::wdl_a(fit.material, model),
                    mm::search::wdl_b(fit.material, model));
    }
    std::printf("\na(m) = %.6f t^3 + %.6f t^2 + %.6f t + %.6f,  t = m / 58\n", model.a[0],
                model.a[1], model.a[2], model.a[3]);
    std::printf("b(m) = %.6f t^3 + %.6f t^2 + %.6f t + %.6f\n", model.b[0], model.b[1],
                model.b[2], model.b[3]);
    std::printf("\ninline constexpr WdlModel kDefaultWdlModel{\n"
                "    {%.6f, %.6f, %.6f, %.6f},\n"
                "    {%.6f, %.6f, %.6f, %.6f}};\n",
                model.a[0], model.a[1], model.a[2], model.a[3], model.b[0], model.b[1],
                model.b[2], model.b[3]);
    return 0;
}
