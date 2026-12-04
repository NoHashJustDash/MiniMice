// SPDX-License-Identifier: AGPL-3.0-or-later
// minimice_train_small <config>: CPU-only trainer for the small net (nnue/small_net.h).
//
// Technique: Adam optimiser (Kingma and Ba, public), data-parallel gradient computation with one
// gradient buffer per thread followed by a parallel reduce, sigmoid cross-entropy against the
// blended target (public engine descriptions of NNUE training), weights clipped to the
// quantisation range after every step.
//
// Float model (see small_net.h for the integer pipeline): acc = bias + sum of feature rows
// (1.0 == QA), h = clamp(acc, 0, 1), y = out_bias + dot(h_stm, w[0..127]) + dot(h_nstm,
// w[128..255]), cp = 400 * y, prediction p = sigmoid(cp / cp_scale).
//
// The BinpackLoader delivers features of the side to move's HalfKA view (which may be mirrored
// horizontally per position). The small net has no king buckets and no mirroring, so this trainer
// rebuilds both of its perspectives from the stm view alone: the other side's feature of a piece
// is (slot + 6) % 12 and the square flipped vertically. A position that arrives mirrored is still
// a legal chess position of the same value (up to castling rights), so it is just augmentation.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "board/attacks.h"
#include "data/packed_position.h"
#include "nnue/small_net.h"
#include "platform/cpu_features.h"
#include "trainer/binpack_loader.h"
#include "util/config.h"

namespace {

using mm::nnue::kSmallHidden;
using mm::nnue::kSmallInputs;

int fail_critical(const std::string& reason) {
    std::cout << "info string CRITICAL ERROR train_small: " << reason << '\n';
    std::cout.flush();
    return 1;
}

// ---- Parameters (flat, so Adam and the reduce are simple loops) -------------------------------

constexpr std::size_t kFtSize = kSmallInputs * kSmallHidden;
constexpr std::size_t kFtBiasOff = kFtSize;
constexpr std::size_t kOutWOff = kFtBiasOff + kSmallHidden;
constexpr std::size_t kOutBiasOff = kOutWOff + 2 * kSmallHidden;
constexpr std::size_t kParamCount = kOutBiasOff + 1;

// Clipping ranges that keep the quantised net inside the limits of SmallNet::within_limits().
constexpr float kFtClip = 3.7f;    // * 255 = 943.5 <= 960
constexpr float kOutClip = 8.0f;   // * 64 = 512 <= 2047
constexpr float kBiasClip = 100.0f;  // * 16320 = 1.6M << 2^28

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

float uniform(std::uint64_t& state, float lo, float hi) noexcept {
    const double u = static_cast<double>(splitmix64(state) >> 11U) * (1.0 / 9007199254740992.0);
    return lo + static_cast<float>(u) * (hi - lo);
}

void clip_params(std::vector<float>& w) noexcept {
    for (std::size_t i = 0; i < kFtBiasOff + kSmallHidden; ++i) w[i] = std::clamp(w[i], -kFtClip, kFtClip);
    for (std::size_t i = kOutWOff; i < kOutBiasOff; ++i) w[i] = std::clamp(w[i], -kOutClip, kOutClip);
    w[kOutBiasOff] = std::clamp(w[kOutBiasOff], -kBiasClip, kBiasClip);
}

// ---- Samples -----------------------------------------------------------------------------------

struct Sample {
    std::array<std::uint16_t, mm::nnue::kSmallMaxPieces> us{};
    std::array<std::uint16_t, mm::nnue::kSmallMaxPieces> them{};
    std::size_t n = 0;
    int imbalance = 0;  // |own - opponent| material in pawns
    float target = 0.5f;
};

// Builds the small net's two feature lists and the imbalance from the stm-view features.
void make_sample(const mm::data::DecodedFeatures& feats, float target, Sample& out) noexcept {
    static constexpr std::array<int, 6> kValue = {1, 3, 3, 5, 9, 0};
    out.n = feats.count;
    out.target = target;
    int own = 0;
    int opp = 0;
    for (std::size_t i = 0; i < out.n; ++i) {
        const std::uint16_t f = feats.stm_shared[i];
        const std::uint16_t slot = static_cast<std::uint16_t>(f / 64U);
        const std::uint16_t psq = static_cast<std::uint16_t>(f % 64U);
        out.us[i] = f;
        out.them[i] = static_cast<std::uint16_t>(((slot + 6U) % 12U) * 64U + (psq ^ 56U));
        if (slot < 6) {
            own += kValue[slot];
        } else {
            opp += kValue[slot - 6];
        }
    }
    out.imbalance = own > opp ? own - opp : opp - own;
}

// ---- Model ----------------------------------------------------------------------------------

struct Forward {
    std::array<float, kSmallHidden> acc_us{};
    std::array<float, kSmallHidden> acc_them{};
    float y = 0.0f;
};

void forward(const std::vector<float>& w, const Sample& s, Forward& f) noexcept {
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        f.acc_us[j] = w[kFtBiasOff + j];
        f.acc_them[j] = w[kFtBiasOff + j];
    }
    for (std::size_t i = 0; i < s.n; ++i) {
        const float* ru = w.data() + static_cast<std::size_t>(s.us[i]) * kSmallHidden;
        const float* rt = w.data() + static_cast<std::size_t>(s.them[i]) * kSmallHidden;
        for (std::size_t j = 0; j < kSmallHidden; ++j) {
            f.acc_us[j] += ru[j];
            f.acc_them[j] += rt[j];
        }
    }
    const float* wo = w.data() + kOutWOff;
    float y = w[kOutBiasOff];
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        y += std::clamp(f.acc_us[j], 0.0f, 1.0f) * wo[j];
        y += std::clamp(f.acc_them[j], 0.0f, 1.0f) * wo[kSmallHidden + j];
    }
    f.y = y;
}

double bce_with_logits(double z, double t) noexcept {
    const double max_z = z > 0.0 ? z : 0.0;
    return max_z - z * t + std::log1p(std::exp(-std::abs(z)));
}

// Adds the gradient of the mean loss (weight `scale` per sample) of one sample to `g`.
double backward(const std::vector<float>& w, const Sample& s, float logit_scale, float scale,
                std::vector<float>& g) noexcept {
    Forward f;
    forward(w, s, f);
    const double z = static_cast<double>(f.y) * logit_scale;
    const double p = 1.0 / (1.0 + std::exp(-z));
    const double loss = bce_with_logits(z, s.target);
    const float dy = static_cast<float>((p - static_cast<double>(s.target)) * logit_scale) * scale;

    const float* wo = w.data() + kOutWOff;
    float* go = g.data() + kOutWOff;
    g[kOutBiasOff] += dy;
    std::array<float, kSmallHidden> dacc_us{};
    std::array<float, kSmallHidden> dacc_them{};
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        const float au = f.acc_us[j];
        const float at = f.acc_them[j];
        go[j] += dy * std::clamp(au, 0.0f, 1.0f);
        go[kSmallHidden + j] += dy * std::clamp(at, 0.0f, 1.0f);
        dacc_us[j] = (au > 0.0f && au < 1.0f) ? dy * wo[j] : 0.0f;
        dacc_them[j] = (at > 0.0f && at < 1.0f) ? dy * wo[kSmallHidden + j] : 0.0f;
    }
    float* gb = g.data() + kFtBiasOff;
    for (std::size_t j = 0; j < kSmallHidden; ++j) gb[j] += dacc_us[j] + dacc_them[j];
    for (std::size_t i = 0; i < s.n; ++i) {
        float* gu = g.data() + static_cast<std::size_t>(s.us[i]) * kSmallHidden;
        float* gt = g.data() + static_cast<std::size_t>(s.them[i]) * kSmallHidden;
        for (std::size_t j = 0; j < kSmallHidden; ++j) {
            gu[j] += dacc_us[j];
            gt[j] += dacc_them[j];
        }
    }
    return loss;
}

// ---- Quantisation, export, verification ---------------------------------------------------------

std::int16_t quantize(float value, float factor, std::int32_t limit) noexcept {
    const long q = std::lround(static_cast<double>(value) * static_cast<double>(factor));
    return static_cast<std::int16_t>(std::clamp<long>(q, -limit, limit));
}

std::shared_ptr<mm::nnue::SmallNet> build_net(const std::vector<float>& w) {
    auto net = std::make_shared<mm::nnue::SmallNet>();
    const auto qa = static_cast<float>(mm::nnue::kSmallQa);
    const auto qb = static_cast<float>(mm::nnue::kSmallQb);
    for (std::size_t i = 0; i < kFtSize; ++i) {
        net->ft_weights[i] = quantize(w[i], qa, mm::nnue::kSmallFtLimit);
    }
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        net->ft_bias[j] = quantize(w[kFtBiasOff + j], qa, mm::nnue::kSmallFtLimit);
    }
    for (std::size_t j = 0; j < 2 * kSmallHidden; ++j) {
        net->out_weights[j] = quantize(w[kOutWOff + j], qb, mm::nnue::kSmallOutLimit);
    }
    const long ob = std::lround(static_cast<double>(w[kOutBiasOff]) * qa * qb);
    net->out_bias = static_cast<std::int32_t>(
        std::clamp<long>(ob, -mm::nnue::kSmallBiasLimit, mm::nnue::kSmallBiasLimit));
    return net;
}

// Float evaluation (double precision) of the DEQUANTISED integer weights: what the integer path
// computes without any rounding in the output stage.
double dequantised_cp(const mm::nnue::SmallNet& net, const Sample& s) noexcept {
    const double qa = mm::nnue::kSmallQa;
    const double qb = mm::nnue::kSmallQb;
    std::array<double, kSmallHidden> au{};
    std::array<double, kSmallHidden> at{};
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        au[j] = static_cast<double>(net.ft_bias[j]);
        at[j] = au[j];
    }
    for (std::size_t i = 0; i < s.n; ++i) {
        const std::int16_t* ru = net.ft_weights.data() + static_cast<std::size_t>(s.us[i]) * kSmallHidden;
        const std::int16_t* rt = net.ft_weights.data() + static_cast<std::size_t>(s.them[i]) * kSmallHidden;
        for (std::size_t j = 0; j < kSmallHidden; ++j) {
            au[j] += ru[j];
            at[j] += rt[j];
        }
    }
    double y = static_cast<double>(net.out_bias) / (qa * qb);
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        y += std::clamp(au[j] / qa, 0.0, 1.0) * net.out_weights[j] / qb;
        y += std::clamp(at[j] / qa, 0.0, 1.0) * net.out_weights[kSmallHidden + j] / qb;
    }
    return y * mm::nnue::kSmallOutputScale;
}

struct VerifyStats {
    double max_int_vs_deq = 0.0;   // integer engine path vs dequantised double model
    double max_quant_err = 0.0;    // integer engine path vs the float training model
    double mean_quant_err = 0.0;
    std::size_t checked = 0;
};

// Exports the .mmsmall file, reloads it from disk, and compares the loaded net's integer
// evaluation with the float models on `samples`. Fails loudly (and deletes the file) when a bound
// is exceeded.
mm::Result<VerifyStats> export_and_verify(const std::vector<float>& w, const std::string& path,
                                          const std::vector<Sample>& samples,
                                          double max_quant_cp, double mean_quant_cp) {
    using R = mm::Result<VerifyStats>;
    const auto net = build_net(w);
    if (!net->within_limits()) return R::fail("quantised weights exceed the overflow-safe range");
    if (auto saved = net->save_to_file(path); !saved) return R::fail(saved.error());
    auto loaded = mm::nnue::SmallNet::load_from_file(path);
    if (!loaded) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return R::fail("re-loading the exported net failed: " + loaded.error());
    }
    const mm::nnue::SmallNet& engine = *loaded.value();

    VerifyStats st;
    double sum_err = 0.0;
    for (const Sample& s : samples) {
        const int int_cp = engine.evaluate_features(
            std::span<const std::uint16_t>(s.us.data(), s.n),
            std::span<const std::uint16_t>(s.them.data(), s.n));
        const double deq = dequantised_cp(engine, s);
        Forward f;
        forward(w, s, f);
        const double float_cp = static_cast<double>(f.y) * mm::nnue::kSmallOutputScale;
        st.max_int_vs_deq = std::max(st.max_int_vs_deq, std::abs(static_cast<double>(int_cp) - deq));
        const double qerr = std::abs(static_cast<double>(int_cp) - float_cp);
        st.max_quant_err = std::max(st.max_quant_err, qerr);
        sum_err += qerr;
        ++st.checked;
    }
    st.mean_quant_err = st.checked > 0 ? sum_err / static_cast<double>(st.checked) : 0.0;

    // The integer path only truncates the final division toward zero: below 1 cp from the
    // dequantised model. More means the engine arithmetic is wrong.
    if (st.max_int_vs_deq > 1.0 + 1e-6) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return R::fail("integer engine path differs from the dequantised model by " +
                       std::to_string(st.max_int_vs_deq) + " cp (limit 1 cp)");
    }
    if (st.max_quant_err > max_quant_cp || st.mean_quant_err > mean_quant_cp) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return R::fail("quantisation error too large: max " + std::to_string(st.max_quant_err) +
                       " cp (limit " + std::to_string(max_quant_cp) + "), mean " +
                       std::to_string(st.mean_quant_err) + " cp (limit " +
                       std::to_string(mean_quant_cp) + ")");
    }
    return R::ok(st);
}

// ---- Checkpoints ----------------------------------------------------------------------------

constexpr char kCkptMagic[8] = {'M', 'M', 'S', 'M', 'C', 'K', 'P', '1'};

mm::Result<void> save_checkpoint(const std::string& path, std::uint64_t step,
                                 const std::vector<float>& w, const std::vector<float>& m,
                                 const std::vector<float>& v) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return mm::Result<void>::fail("cannot open checkpoint for writing: " + path);
    out.write(kCkptMagic, sizeof(kCkptMagic));
    out.write(reinterpret_cast<const char*>(&step), sizeof(step));
    const std::uint64_t count = w.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const std::vector<float>* vec : {&w, &m, &v}) {
        out.write(reinterpret_cast<const char*>(vec->data()),
                  static_cast<std::streamsize>(vec->size() * sizeof(float)));
    }
    out.flush();
    if (!out) return mm::Result<void>::fail("failed writing checkpoint: " + path);
    return mm::Result<void>::ok();
}

mm::Result<void> load_checkpoint(const std::string& path, std::uint64_t& step,
                                 std::vector<float>& w, std::vector<float>& m,
                                 std::vector<float>& v) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return mm::Result<void>::fail("cannot open checkpoint: " + path);
    char magic[8] = {};
    in.read(magic, sizeof(magic));
    std::uint64_t count = 0;
    in.read(reinterpret_cast<char*>(&step), sizeof(step));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!in || std::memcmp(magic, kCkptMagic, sizeof(magic)) != 0 || count != kParamCount) {
        return mm::Result<void>::fail("bad small-net checkpoint: " + path);
    }
    for (std::vector<float>* vec : {&w, &m, &v}) {
        vec->resize(kParamCount);
        in.read(reinterpret_cast<char*>(vec->data()),
                static_cast<std::streamsize>(vec->size() * sizeof(float)));
    }
    if (!in) return mm::Result<void>::fail("truncated small-net checkpoint: " + path);
    return mm::Result<void>::ok();
}

// ---- Misc -----------------------------------------------------------------------------------

bool split_path_list(const std::string& list, std::vector<std::string>& out) {
    out.clear();
    std::size_t start = 0;
    while (start <= list.size()) {
        const std::size_t comma = list.find(',', start);
        const std::size_t end = comma == std::string::npos ? list.size() : comma;
        const std::string item = list.substr(start, end - start);
        const std::size_t first = item.find_first_not_of(" \t");
        const std::size_t last = item.find_last_not_of(" \t");
        if (first == std::string::npos) return false;
        out.push_back(item.substr(first, last - first + 1));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

float schedule_lr(std::uint64_t step, std::uint64_t warmup, std::uint64_t total, float lr,
                  float lr_min) noexcept {
    if (warmup > 0 && step < warmup) {
        return lr * static_cast<float>(step + 1) / static_cast<float>(warmup);
    }
    const std::uint64_t span = total > warmup ? total - warmup : 1;
    const double t = std::min(1.0, static_cast<double>(step - std::min(step, warmup)) /
                                       static_cast<double>(span));
    const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * t));
    return lr_min + static_cast<float>(cosine) * (lr - lr_min);
}

// Runs fn(thread_index) on `threads` threads (the caller's thread runs index 0).
template <class Fn>
void parallel_for_threads(std::size_t threads, Fn&& fn) {
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (std::size_t t = 1; t < threads; ++t) pool.emplace_back([&fn, t] { fn(t); });
    fn(0);
    for (auto& th : pool) th.join();
}

double validation_loss(const std::vector<float>& w, const std::vector<Sample>& samples,
                       float logit_scale) {
    if (samples.empty()) return 0.0;
    double sum = 0.0;
    for (const Sample& s : samples) {
        Forward f;
        forward(w, s, f);
        sum += bce_with_logits(static_cast<double>(f.y) * logit_scale, s.target);
    }
    return sum / static_cast<double>(samples.size());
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
    if (argc != 2) return fail_critical("usage: minimice_train_small <config.cfg>");

    mm::attacks::initialize();

    auto cfg_res = mm::util::Config::load_file(argv[1]);
    if (!cfg_res) return fail_critical(cfg_res.error());
    const auto& cfg = cfg_res.value();

    auto train_binpack = cfg.require_string("train_binpack");
    auto validation_file = cfg.require_string("validation_file");
    auto output_net = cfg.require_string("output_net");
    auto ckpt_dir = cfg.optional_string("checkpoint_dir", "");
    auto resume_ckpt = cfg.optional_string("resume_checkpoint", "");
    auto steps = cfg.optional_int("steps", 10000);
    auto batch_size = cfg.optional_int("batch_size", 16384);
    auto lr = cfg.optional_double("lr", 1e-3);
    auto lr_min = cfg.optional_double("lr_min", 1e-5);
    auto warmup = cfg.optional_int("warmup_steps", 200);
    const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
    auto threads = cfg.optional_int("threads", hw > 2 ? static_cast<std::int64_t>(hw) - 2 : 1);
    auto score_weight = cfg.optional_double("score_weight", 0.75);
    auto score_is_q = cfg.optional_bool("score_is_q", true);
    auto cp_scale = cfg.optional_double("cp_scale", 400.0);
    auto val_every = cfg.optional_int("val_every", 1000);
    auto ckpt_every = cfg.optional_int("ckpt_every", 2500);
    auto val_positions_max = cfg.optional_int("val_positions", 16384);
    auto validation_blocks = cfg.optional_int("validation_blocks", 64);
    auto seed = cfg.optional_int("seed", 1337);
    auto min_imbalance = cfg.optional_int("min_imbalance", 0);
    auto loader_threads = cfg.optional_int("loader_threads", 3);
    auto shuffle_buf = cfg.optional_int("shuffle_buffer", 524288);
    auto drop_no_score = cfg.optional_bool("drop_no_score", true);
    auto drop_in_check = cfg.optional_bool("drop_in_check", true);
    auto drop_noisy = cfg.optional_bool("drop_capture_or_promotion", true);
    auto max_abs_score = cfg.optional_int("max_abs_score", 0);
    auto max_export_err = cfg.optional_double("export_max_err_cp", 40.0);
    auto mean_export_err = cfg.optional_double("export_mean_err_cp", 12.0);
    auto verify_positions = cfg.optional_int("verify_positions", 4096);

    if (!train_binpack) return fail_critical(train_binpack.error());
    if (!validation_file) return fail_critical(validation_file.error());
    if (!output_net) return fail_critical(output_net.error());
    if (!ckpt_dir) return fail_critical(ckpt_dir.error());
    if (!resume_ckpt) return fail_critical(resume_ckpt.error());
    if (!steps || !batch_size || !lr || !lr_min || !warmup || !threads || !score_weight ||
        !score_is_q || !cp_scale || !val_every || !ckpt_every || !val_positions_max ||
        !validation_blocks || !seed || !min_imbalance || !loader_threads || !shuffle_buf ||
        !drop_no_score || !drop_in_check || !drop_noisy || !max_abs_score || !max_export_err ||
        !mean_export_err || !verify_positions) {
        return fail_critical("invalid numeric/boolean parameter in the config");
    }
    if (steps.value() < 1) return fail_critical("steps must be >= 1");
    if (batch_size.value() < 1) return fail_critical("batch_size must be >= 1");
    if (threads.value() < 1 || threads.value() > 256) return fail_critical("threads must be 1..256");
    if (cp_scale.value() <= 0.0) return fail_critical("cp_scale must be > 0");
    if (score_weight.value() < 0.0 || score_weight.value() > 1.0) {
        return fail_critical("score_weight must be in [0, 1]");
    }
    if (loader_threads.value() < 1) return fail_critical("loader_threads must be >= 1");
    if (validation_blocks.value() < 1) return fail_critical("validation_blocks must be >= 1");
    if (min_imbalance.value() < 0) return fail_critical("min_imbalance must be >= 0");

    mm::trainer::BinpackLoader::Options bopts;
    if (!split_path_list(train_binpack.value(), bopts.paths)) {
        return fail_critical("train_binpack has an empty entry: '" + train_binpack.value() + "'");
    }
    bopts.threads = static_cast<std::size_t>(loader_threads.value());
    bopts.score_weight = static_cast<float>(score_weight.value());
    bopts.score_is_q = score_is_q.value();
    bopts.cp_scale = cp_scale.value();
    bopts.drop_no_score = drop_no_score.value();
    bopts.drop_in_check = drop_in_check.value();
    bopts.drop_capture_or_promotion = drop_noisy.value();
    bopts.max_abs_score = static_cast<int>(max_abs_score.value());
    bopts.validation_file = validation_file.value();
    bopts.validation_blocks = static_cast<std::size_t>(validation_blocks.value());
    bopts.batch_size = static_cast<std::size_t>(batch_size.value());
    bopts.shuffle_capacity = static_cast<std::size_t>(shuffle_buf.value());
    bopts.cycle = true;
    bopts.seed = static_cast<std::uint64_t>(seed.value()) ^ 0x5851f42d4c957f2dULL;

    const float score_w = bopts.score_weight;
    const int min_imb = static_cast<int>(min_imbalance.value());
    // z = cp / cp_scale = y * 400 / cp_scale.
    const float logit_scale =
        static_cast<float>(static_cast<double>(mm::nnue::kSmallOutputScale) / cp_scale.value());

    // Validation set (same filters as training, plus the imbalance filter).
    auto val_res = mm::trainer::BinpackLoader::load_validation(
        bopts, static_cast<std::size_t>(val_positions_max.value()));
    if (!val_res) return fail_critical(val_res.error());
    std::vector<Sample> val_samples;
    std::vector<Sample> val_all;  // unfiltered by imbalance, used only if the filtered set is empty
    for (const auto& pos : val_res.value()) {
        Sample s;
        make_sample(mm::data::decode_features(pos), pos.blended_target(score_w), s);
        if (s.imbalance >= min_imb) {
            val_samples.push_back(s);
        } else if (val_samples.empty() && val_all.size() < 4096) {
            val_all.push_back(s);
        }
    }
    if (val_samples.empty()) {
        return fail_critical("no validation position has a material imbalance >= " +
                             std::to_string(min_imb) + "; lower min_imbalance or raise val_positions");
    }

    // Parameters, Adam state.
    std::vector<float> w(kParamCount, 0.0f);
    std::vector<float> m(kParamCount, 0.0f);
    std::vector<float> v(kParamCount, 0.0f);
    std::uint64_t step = 0;
    if (!resume_ckpt.value().empty()) {
        if (auto r = load_checkpoint(resume_ckpt.value(), step, w, m, v); !r) {
            return fail_critical(r.error());
        }
        std::cout << "Resumed checkpoint " << resume_ckpt.value() << " at step " << step << '\n';
    } else {
        std::uint64_t rng = static_cast<std::uint64_t>(seed.value());
        for (std::size_t i = 0; i < kFtSize; ++i) w[i] = uniform(rng, -0.05f, 0.05f);
        for (std::size_t j = 0; j < kSmallHidden; ++j) w[kFtBiasOff + j] = 0.3f;
        for (std::size_t j = 0; j < 2 * kSmallHidden; ++j) w[kOutWOff + j] = uniform(rng, -0.05f, 0.05f);
        w[kOutBiasOff] = 0.0f;
    }
    clip_params(w);

    if (!ckpt_dir.value().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(ckpt_dir.value(), ec);
        if (ec) return fail_critical("failed creating checkpoint_dir: " + ec.message());
    }

    mm::trainer::BinpackLoader loader;
    if (auto r = loader.start(bopts); !r) return fail_critical(r.error());
    std::cout << "Training the small net on CPU | threads=" << threads.value()
              << " | batch=" << batch_size.value() << " | min_imbalance=" << min_imb << " | "
              << bopts.paths.size() << " binpack files, " << loader.training_blocks()
              << " training blocks | " << val_samples.size() << " validation positions\n";

    const auto nthreads = static_cast<std::size_t>(threads.value());
    std::vector<std::vector<float>> grads(nthreads, std::vector<float>(kParamCount, 0.0f));
    std::vector<double> thread_loss(nthreads, 0.0);

    mm::trainer::SparseBatch batch;
    std::vector<Sample> samples;
    const auto t_start = std::chrono::steady_clock::now();
    std::uint64_t positions_used = 0;
    std::uint64_t empty_batches = 0;
    const auto total_steps = static_cast<std::uint64_t>(steps.value());
    const auto warmup_steps = static_cast<std::uint64_t>(warmup.value());
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-8f;

    while (step < total_steps) {
        if (!loader.next_batch(batch)) {
            return fail_critical("data loader stopped unexpectedly: " + loader.error());
        }
        samples.clear();
        for (std::size_t i = 0; i < batch.size(); ++i) {
            Sample s;
            make_sample(batch.features[i], batch.targets[i], s);
            if (s.imbalance >= min_imb) samples.push_back(s);
        }
        if (samples.empty()) {
            if (++empty_batches > 10000) {
                return fail_critical("10000 batches in a row without a position of imbalance >= " +
                                     std::to_string(min_imb));
            }
            continue;
        }
        empty_batches = 0;

        const float scale = 1.0f / static_cast<float>(samples.size());
        const std::size_t per = (samples.size() + nthreads - 1) / nthreads;
        parallel_for_threads(nthreads, [&](std::size_t t) {
            std::vector<float>& g = grads[t];
            std::fill(g.begin(), g.end(), 0.0f);
            double loss = 0.0;
            const std::size_t begin = std::min(samples.size(), t * per);
            const std::size_t end = std::min(samples.size(), begin + per);
            for (std::size_t i = begin; i < end; ++i) {
                loss += backward(w, samples[i], logit_scale, scale, g);
            }
            thread_loss[t] = loss;
        });
        double loss_sum = 0.0;
        for (const double l : thread_loss) loss_sum += l;

        const float step_lr = schedule_lr(step, warmup_steps, total_steps,
                                          static_cast<float>(lr.value()),
                                          static_cast<float>(lr_min.value()));
        const double t_adam = static_cast<double>(step + 1);
        const float bc1 = 1.0f - static_cast<float>(std::pow(static_cast<double>(kBeta1), t_adam));
        const float bc2 = 1.0f - static_cast<float>(std::pow(static_cast<double>(kBeta2), t_adam));
        const std::size_t chunk = (kParamCount + nthreads - 1) / nthreads;
        parallel_for_threads(nthreads, [&](std::size_t t) {
            const std::size_t begin = std::min(kParamCount, t * chunk);
            const std::size_t end = std::min(kParamCount, begin + chunk);
            for (std::size_t i = begin; i < end; ++i) {
                float gsum = 0.0f;
                for (std::size_t k = 0; k < nthreads; ++k) gsum += grads[k][i];
                m[i] = kBeta1 * m[i] + (1.0f - kBeta1) * gsum;
                v[i] = kBeta2 * v[i] + (1.0f - kBeta2) * gsum * gsum;
                const float mhat = m[i] / bc1;
                const float vhat = v[i] / bc2;
                w[i] -= step_lr * mhat / (std::sqrt(vhat) + kEps);
            }
        });
        clip_params(w);
        ++step;
        positions_used += samples.size();

        if (step % 100 == 0 || step == total_steps) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "step " << step << "/" << total_steps << " | lr=" << step_lr
                      << " | loss=" << loss_sum / static_cast<double>(samples.size())
                      << " | rate=" << static_cast<std::uint64_t>(
                                           static_cast<double>(positions_used) / std::max(elapsed, 1e-6))
                      << " pos/s\n";
            std::cout.flush();
        }
        if (val_every.value() > 0 && (step % static_cast<std::uint64_t>(val_every.value()) == 0 ||
                                      step == total_steps)) {
            std::cout << "validation step " << step
                      << " | val_loss=" << validation_loss(w, val_samples, logit_scale) << " ("
                      << val_samples.size() << " positions)\n";
            std::cout.flush();
        }
        if (!ckpt_dir.value().empty() && ckpt_every.value() > 0 &&
            (step % static_cast<std::uint64_t>(ckpt_every.value()) == 0 || step == total_steps)) {
            const std::string path = ckpt_dir.value() + "/small_step_" + std::to_string(step) + ".mmsmckpt";
            if (auto r = save_checkpoint(path, step, w, m, v); !r) return fail_critical(r.error());
            std::cout << "Saved checkpoint: " << path << '\n';
        }
    }

    loader.stop();
    const auto s = loader.stats();
    std::cout << "Binpack loader: seen=" << s.positions_seen << " kept=" << s.kept << " | "
              << static_cast<std::uint64_t>(s.positions_per_second()) << " decoded pos/s\n";

    // Export and verify on held-out positions (the filtered ones; if the filter left too few,
    // they are what the net will be asked about in the engine anyway).
    std::vector<Sample> check = val_samples;
    const auto limit = static_cast<std::size_t>(std::max<std::int64_t>(1, verify_positions.value()));
    if (check.size() > limit) check.resize(limit);
    auto exp = export_and_verify(w, output_net.value(), check, max_export_err.value(),
                                 mean_export_err.value());
    if (!exp) return fail_critical(exp.error());
    std::cout << "Export verified: " << output_net.value() << " | checked=" << exp.value().checked
              << " | max_int_vs_dequantised=" << exp.value().max_int_vs_deq
              << " cp | mean_quant_err=" << exp.value().mean_quant_err
              << " cp | max_quant_err=" << exp.value().max_quant_err << " cp\n";
    return 0;
}
