// SPDX-License-Identifier: AGPL-3.0-or-later
#include "trainer/model_cpu.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>

#include "board/position.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"

namespace mm::trainer {
namespace {

constexpr std::array<char, 8> kCkptMagic = {'M', 'M', 'C', 'K', 'P', 'T', '\0', '\0'};

// Version 1 is the baseline architecture (1024 wide, no threat inputs, no router, no pawn pairs)
// and its bytes are unchanged. Any other architecture without pawn pairs writes version 2, which
// adds an architecture block so a checkpoint of a different architecture is refused instead of
// misread. A pawn-pair build writes version 3: the version 2 block plus a pawn_pairs field.
constexpr bool kBaselineArch =
    nnue::kFtDim == 1024 && !nnue::kThreatInputs && !nnue::kRouter && !nnue::kPawnPairs;
constexpr std::uint32_t kCkptVersion = nnue::kPawnPairs ? 3U : (kBaselineArch ? 1U : 2U);

// Weight clamp bounds guarantee int8 weights stay in [-127, 127] and int16 accumulators
// never overflow across up to 32 active pieces.
constexpr float kMaxStackWeight = 127.0f / static_cast<float>(nnue::kQb);  // 1.984375
constexpr float kMaxFtWeight = 1.98f;
constexpr float kMaxPsqtWeight = 16.0f;
constexpr float kActInvScale = 1.0f / static_cast<float>(nnue::kActMax);
constexpr float kMinRouterTemp = 1e-3f;

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

float rand_uniform(std::uint64_t& state, float lo, float hi) noexcept {
    const double u = static_cast<double>(splitmix64(state) >> 11U) * (1.0 / 9007199254740992.0);
    return lo + static_cast<float>(u) * (hi - lo);
}

// Technique: Quantisation-Aware Training (QAT) with Straight-Through Estimator (STE).
float fq_ft_acc(float x, bool use_qat) noexcept {
    const float clamped = std::clamp(x, 0.0f, 1.0f);
    if (!use_qat) return clamped;
    return std::round(clamped * static_cast<float>(nnue::kQa)) / static_cast<float>(nnue::kQa);
}

// Technique: quantisation-aware training of the first layer on the folded weights, with the
// straight-through estimator. The engine rounds every folded (shared + bucket) weight and the
// bias to the int16 grid (1 / kQa) and then sums, so the trainer rounds the same values before
// summing; the gradient passes to both the shared and the bucket part unchanged.
float fq_ft_weight(float w, bool use_qat) noexcept {
    if (!use_qat) return w;
    return std::round(w * static_cast<float>(nnue::kQa)) / static_cast<float>(nnue::kQa);
}

float fq_pairwise(float a0, float a1, bool use_qat) noexcept {
    if (!use_qat) return a0 * a1;
    const float q0 = std::round(a0 * static_cast<float>(nnue::kQa));
    const float q1 = std::round(a1 * static_cast<float>(nnue::kQa));
    const float prod = std::floor((q0 * q1) / 512.0f);
    return prod * kActInvScale;
}

float fq_weight(float w, bool use_qat) noexcept {
    const float clamped = std::clamp(w, -kMaxStackWeight, kMaxStackWeight);
    if (!use_qat) return clamped;
    return std::round(clamped * static_cast<float>(nnue::kQb)) / static_cast<float>(nnue::kQb);
}

float fq_act(float x, bool use_qat) noexcept {
    const float clamped = std::clamp(x, 0.0f, 1.0f);
    if (!use_qat) return clamped;
    return std::floor(clamped * static_cast<float>(nnue::kActMax)) * kActInvScale;
}

float sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float bce_loss(float logit, float target) noexcept {
    // Stable binary cross-entropy: max(logit, 0) - logit * target + log1p(exp(-|logit|))
    const float max_z = logit > 0.0f ? logit : 0.0f;
    return max_z - logit * target + std::log1p(std::exp(-std::abs(logit)));
}

void adamw_update_elem(float& w, float& m, float& v, float g, float lr, float wd, float beta1,
                       float beta2, float eps, float inv_bc1, float inv_bc2,
                       float clamp_limit) noexcept {
    m = beta1 * m + (1.0f - beta1) * g;
    v = beta2 * v + (1.0f - beta2) * g * g;
    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    w -= lr * (m_hat / (std::sqrt(v_hat) + eps) + wd * w);
    if (clamp_limit > 0.0f) {
        w = std::clamp(w, -clamp_limit, clamp_limit);
    }
}

[[maybe_unused]] void write_floats(std::ofstream& out, const float* data, std::size_t n) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

[[maybe_unused]] void read_floats(std::ifstream& in, float* data, std::size_t n) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

void write_params(std::ofstream& out, const TrainerParams& p) {
    out.write(reinterpret_cast<const char*>(p.ft_shared_w.data()),
              static_cast<std::streamsize>(p.ft_shared_w.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(p.ft_bucket_w.data()),
              static_cast<std::streamsize>(p.ft_bucket_w.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(p.ft_bias.data()),
              static_cast<std::streamsize>(p.ft_bias.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(p.psqt_shared_w.data()),
              static_cast<std::streamsize>(p.psqt_shared_w.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(p.psqt_bucket_w.data()),
              static_cast<std::streamsize>(p.psqt_bucket_w.size() * sizeof(float)));
    for (const auto& s : p.stacks) {
        out.write(reinterpret_cast<const char*>(s.w1.data()),
                  static_cast<std::streamsize>(s.w1.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(s.b1.data()),
                  static_cast<std::streamsize>(s.b1.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(s.w2.data()),
                  static_cast<std::streamsize>(s.w2.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(s.b2.data()),
                  static_cast<std::streamsize>(s.b2.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(s.w3.data()),
                  static_cast<std::streamsize>(s.w3.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(&s.b3), sizeof(float));
    }
    // New tensors come last so the baseline layout is a strict prefix of every other layout.
    if constexpr (nnue::kExtraInputs) {
        write_floats(out, p.ft_extra_w.data(), p.ft_extra_w.size());
        write_floats(out, p.psqt_extra_w.data(), p.psqt_extra_w.size());
    }
    if constexpr (nnue::kRouter) {
        write_floats(out, p.router_w.data(), p.router_w.size());
        write_floats(out, p.router_b.data(), p.router_b.size());
    }
}

bool read_params(std::ifstream& in, TrainerParams& p) {
    in.read(reinterpret_cast<char*>(p.ft_shared_w.data()),
            static_cast<std::streamsize>(p.ft_shared_w.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(p.ft_bucket_w.data()),
            static_cast<std::streamsize>(p.ft_bucket_w.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(p.ft_bias.data()),
            static_cast<std::streamsize>(p.ft_bias.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(p.psqt_shared_w.data()),
            static_cast<std::streamsize>(p.psqt_shared_w.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(p.psqt_bucket_w.data()),
            static_cast<std::streamsize>(p.psqt_bucket_w.size() * sizeof(float)));
    for (auto& s : p.stacks) {
        in.read(reinterpret_cast<char*>(s.w1.data()),
                static_cast<std::streamsize>(s.w1.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(s.b1.data()),
                static_cast<std::streamsize>(s.b1.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(s.w2.data()),
                static_cast<std::streamsize>(s.w2.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(s.b2.data()),
                static_cast<std::streamsize>(s.b2.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(s.w3.data()),
                static_cast<std::streamsize>(s.w3.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(&s.b3), sizeof(float));
    }
    if constexpr (nnue::kExtraInputs) {
        read_floats(in, p.ft_extra_w.data(), p.ft_extra_w.size());
        read_floats(in, p.psqt_extra_w.data(), p.psqt_extra_w.size());
    }
    if constexpr (nnue::kRouter) {
        read_floats(in, p.router_w.data(), p.router_w.size());
        read_floats(in, p.router_b.data(), p.router_b.size());
    }
    return static_cast<bool>(in);
}

// Architecture block of a version 2 or 3 checkpoint: consecutive little-endian u32 fields in this
// order. Version 2 has the first four, version 3 adds pawn_pairs.
constexpr std::size_t kArchFieldCount = 5;
constexpr std::array<const char*, kArchFieldCount> kArchFieldNames = {
    "ft_dim", "threat_inputs", "router", "num_threat_features", "pawn_pairs"};
constexpr std::array<std::uint32_t, kArchFieldCount> kBuildArch = {
    static_cast<std::uint32_t>(nnue::kFtDim),
    nnue::kThreatInputs ? 1U : 0U,
    nnue::kRouter ? 1U : 0U,
    static_cast<std::uint32_t>(nnue::kThreatInputs ? nnue::kNumThreatFeatures : 0U),
    nnue::kPawnPairs ? 1U : 0U};

constexpr std::size_t arch_field_count(std::uint32_t version) noexcept {
    return version >= 3U ? kArchFieldCount : kArchFieldCount - 1U;
}

// Quantise a float weight to the int8 grid used by the stack layers (scale kQb).
std::int8_t quantize_i8(float w) noexcept {
    const long q = std::lround(w * static_cast<float>(nnue::kQb));
    return static_cast<std::int8_t>(std::clamp<long>(q, -127, 127));
}

// Router export. Templated on the network type so the router member is only touched when it
// exists (nnue::kRouter); the router uses the same quantisation as the first stack layer.
template <typename Net>
void export_router(Net& net, const TrainerParams& p) noexcept {
    if constexpr (nnue::kRouter) {
        const float bias_scale = static_cast<float>(nnue::kActMax * nnue::kQb);
        for (std::size_t e = 0; e < nnue::kNumStacks; ++e) {
            for (std::size_t i = 0; i < nnue::kActDim; ++i) {
                net.router.w[e][i] = quantize_i8(p.router_w[e * nnue::kActDim + i]);
            }
            net.router.b[e] = static_cast<std::int32_t>(std::lround(p.router_b[e] * bias_scale));
        }
    } else {
        (void)net;
        (void)p;
    }
}

// Integer router: hard top-1 over int32 logits, ties to the lowest expert, exactly the engine.
template <typename Net>
std::size_t integer_stack_choice(const Net& net,
                                 const std::array<std::uint8_t, nnue::kActDim>& activated,
                                 std::size_t fallback) noexcept {
    if constexpr (nnue::kRouter) {
        std::size_t best = 0;
        std::int64_t best_logit = 0;
        for (std::size_t e = 0; e < nnue::kNumStacks; ++e) {
            std::int64_t logit = net.router.b[e];
            for (std::size_t i = 0; i < nnue::kActDim; ++i) {
                logit += static_cast<std::int64_t>(net.router.w[e][i]) *
                         static_cast<std::int64_t>(activated[i]);
            }
            if (e == 0 || logit > best_logit) {
                best_logit = logit;
                best = e;
            }
        }
        return best;
    } else {
        (void)net;
        (void)activated;
        return fallback;
    }
}

// Reconstructs a minimal Position-free integer evaluation directly from PackedPosition
// using the exact same kernels and integer math as nnue::Evaluator.
// `stack_out` (optional) receives the output stack the integer evaluation used.
int evaluate_packed_integer(const data::PackedPosition& packed, const nnue::Network& net,
                            const nnue::KernelSet& kernels,
                            std::size_t* stack_out = nullptr) noexcept {
    const data::DecodedFeatures feats = data::decode_features(packed);
    nnue::Accumulator acc;
    acc.values[0] = net.ft_bias;
    acc.values[1] = net.ft_bias;
    acc.psqt[0] = {};
    acc.psqt[1] = {};

    for (std::size_t i = 0; i < feats.count; ++i) {
        const std::size_t sf = feats.stm_bucket[i];
        const std::size_t nf = feats.nstm_bucket[i];
        kernels.ft_add(acc.values[0].data(), acc.values[0].data(), net.ft_row(sf));
        kernels.ft_add(acc.values[1].data(), acc.values[1].data(), net.ft_row(nf));
        const std::int32_t* ps = net.psqt_row(sf);
        const std::int32_t* pn = net.psqt_row(nf);
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            acc.psqt[0][s] += ps[s];
            acc.psqt[1][s] += pn[s];
        }
    }
    if constexpr (nnue::kExtraInputs) {
        for (std::size_t i = 0; i < feats.stm_extra_count; ++i) {
            const std::size_t row = nnue::kNumFeatures + feats.stm_extra[i];
            kernels.ft_add(acc.values[0].data(), acc.values[0].data(), net.ft_row(row));
            const std::int32_t* ps = net.psqt_row(row);
            for (std::size_t s = 0; s < nnue::kNumStacks; ++s) acc.psqt[0][s] += ps[s];
        }
        for (std::size_t i = 0; i < feats.nstm_extra_count; ++i) {
            const std::size_t row = nnue::kNumFeatures + feats.nstm_extra[i];
            kernels.ft_add(acc.values[1].data(), acc.values[1].data(), net.ft_row(row));
            const std::int32_t* pn = net.psqt_row(row);
            for (std::size_t s = 0; s < nnue::kNumStacks; ++s) acc.psqt[1][s] += pn[s];
        }
    }

    alignas(64) std::array<std::uint8_t, nnue::kActDim> activated{};
    kernels.pairwise_activate(acc.values[0].data(), acc.values[1].data(), activated.data());

    const std::size_t stack_idx = integer_stack_choice(net, activated, feats.stack);
    if (stack_out != nullptr) *stack_out = stack_idx;
    const std::int32_t nn_raw = kernels.eval_stack(activated.data(), net.stacks[stack_idx]);
    const std::int64_t nn_cp =
        (static_cast<std::int64_t>(nn_raw) * nnue::kOutputScale) / (nnue::kActMax * nnue::kQb);
    const std::int32_t psqt_diff = (acc.psqt[0][stack_idx] - acc.psqt[1][stack_idx]) / 2;
    const std::int64_t psqt_cp = psqt_diff / nnue::kPsqtScale;
    return static_cast<int>(nn_cp + psqt_cp);
}

// ---- Shared forward / backward building blocks -------------------------------------------

struct FtState {
    std::array<float, nnue::kFtDim> ft_stm{};
    std::array<float, nnue::kFtDim> ft_nstm{};
    std::array<float, nnue::kNumStacks> psqt_stm{};
    std::array<float, nnue::kNumStacks> psqt_nstm{};
    std::array<float, nnue::kFtDim> d_ft_stm{};
    std::array<float, nnue::kFtDim> d_ft_nstm{};
};

struct StackScratch {
    std::array<float, nnue::kL1Dim> z1{};
    std::array<float, nnue::kL1Dim> h1{};
    std::array<float, nnue::kL2Dim> z2{};
    std::array<float, nnue::kL2Dim> h2{};
    float out = 0.0f;
};

// Number of leading input-layer values an extra row x feeds. A pawn-pair row (x >=
// kPawnPairExtraBase in a pawn-pair build) feeds only the first kPawnBandDim values; every other
// extra row feeds all kFtDim values. Piece rows do not use this function.
[[maybe_unused]] constexpr std::size_t extra_row_dim(std::size_t x) noexcept {
    if constexpr (!nnue::kPawnPairs) {
        (void)x;
        return nnue::kFtDim;
    } else if constexpr (nnue::kPawnPairExtraBase == 0) {
        (void)x;
        return nnue::kPawnBandDim;
    } else {
        return x >= nnue::kPawnPairExtraBase ? nnue::kPawnBandDim : nnue::kFtDim;
    }
}

// Accumulates bias + all active feature rows (piece features and, with kExtraInputs, the extra
// threat / pawn-pair rows) into both perspectives. PSQT sums are kept for stacks [s_lo, s_hi) only.
void accumulate_ft(const TrainerParams& p, const data::DecodedFeatures& feats, bool use_qat,
                   FtState& st, std::size_t s_lo, std::size_t s_hi) noexcept {
    for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
        st.ft_stm[h] = fq_ft_weight(p.ft_bias[h], use_qat);
    }
    st.ft_nstm = st.ft_stm;
    st.psqt_stm.fill(0.0f);
    st.psqt_nstm.fill(0.0f);

    for (std::size_t f = 0; f < feats.count; ++f) {
        const std::size_t sb = feats.stm_bucket[f];
        const std::size_t ss = feats.stm_shared[f];
        const std::size_t nb = feats.nstm_bucket[f];
        const std::size_t ns = feats.nstm_shared[f];

        const float* sb_w = p.ft_bucket_w.data() + sb * nnue::kFtDim;
        const float* ss_w = p.ft_shared_w.data() + ss * nnue::kFtDim;
        const float* nb_w = p.ft_bucket_w.data() + nb * nnue::kFtDim;
        const float* ns_w = p.ft_shared_w.data() + ns * nnue::kFtDim;

        for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
            st.ft_stm[h] += fq_ft_weight(ss_w[h] + sb_w[h], use_qat);
            st.ft_nstm[h] += fq_ft_weight(ns_w[h] + nb_w[h], use_qat);
        }
        for (std::size_t s = s_lo; s < s_hi; ++s) {
            st.psqt_stm[s] += p.psqt_shared_w[ss * nnue::kNumStacks + s] +
                              p.psqt_bucket_w[sb * nnue::kNumStacks + s];
            st.psqt_nstm[s] += p.psqt_shared_w[ns * nnue::kNumStacks + s] +
                               p.psqt_bucket_w[nb * nnue::kNumStacks + s];
        }
    }

    if constexpr (nnue::kExtraInputs) {
        for (std::size_t i = 0; i < feats.stm_extra_count; ++i) {
            const std::size_t t = feats.stm_extra[i];
            const float* w = p.ft_extra_w.data() + t * nnue::kFtDim;
            const std::size_t dim = extra_row_dim(t);
            for (std::size_t h = 0; h < dim; ++h) {
                st.ft_stm[h] += fq_ft_weight(w[h], use_qat);
            }
            for (std::size_t s = s_lo; s < s_hi; ++s) {
                st.psqt_stm[s] += p.psqt_extra_w[t * nnue::kNumStacks + s];
            }
        }
        for (std::size_t i = 0; i < feats.nstm_extra_count; ++i) {
            const std::size_t t = feats.nstm_extra[i];
            const float* w = p.ft_extra_w.data() + t * nnue::kFtDim;
            const std::size_t dim = extra_row_dim(t);
            for (std::size_t h = 0; h < dim; ++h) {
                st.ft_nstm[h] += fq_ft_weight(w[h], use_qat);
            }
            for (std::size_t s = s_lo; s < s_hi; ++s) {
                st.psqt_nstm[s] += p.psqt_extra_w[t * nnue::kNumStacks + s];
            }
        }
    }
}

void activate_ft(const FtState& st, std::array<float, nnue::kActDim>& u, bool use_qat) noexcept {
    for (std::size_t i = 0; i < nnue::kHalfFtDim; ++i) {
        const float sa0 = fq_ft_acc(st.ft_stm[i], use_qat);
        const float sa1 = fq_ft_acc(st.ft_stm[i + nnue::kHalfFtDim], use_qat);
        u[i] = fq_pairwise(sa0, sa1, use_qat);

        const float na0 = fq_ft_acc(st.ft_nstm[i], use_qat);
        const float na1 = fq_ft_acc(st.ft_nstm[i + nnue::kHalfFtDim], use_qat);
        u[i + nnue::kHalfFtDim] = fq_pairwise(na0, na1, use_qat);
    }
}

void stack_forward(const StackParams& stack, const std::array<float, nnue::kActDim>& u,
                   bool use_qat, StackScratch& sc) noexcept {
    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        float sum = stack.b1[j];
        const float* row = stack.w1.data() + j * nnue::kActDim;
        for (std::size_t i = 0; i < nnue::kActDim; ++i) {
            sum += u[i] * fq_weight(row[i], use_qat);
        }
        sc.z1[j] = sum;
        sc.h1[j] = fq_act(sum, use_qat);
    }

    for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
        float sum = stack.b2[k];
        const float* row = stack.w2.data() + k * nnue::kL1Dim;
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            sum += sc.h1[j] * fq_weight(row[j], use_qat);
        }
        sc.z2[k] = sum;
        sc.h2[k] = fq_act(sum, use_qat);
    }

    float nn_out = stack.b3;
    for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
        nn_out += sc.h2[k] * fq_weight(stack.w3[k], use_qat);
    }
    sc.out = nn_out;
}

// Backward through one stack for output gradient d_out; d_u is ACCUMULATED into.
void stack_backward(const StackParams& stack, StackParams& g_stack,
                    const std::array<float, nnue::kActDim>& u, const StackScratch& sc,
                    float d_out, std::array<float, nnue::kActDim>& d_u, bool use_qat) noexcept {
    std::array<float, nnue::kL2Dim> d_h2{};
    std::array<float, nnue::kL1Dim> d_h1{};

    // Layer 3 backward.
    g_stack.b3 += d_out;
    for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
        g_stack.w3[k] += d_out * sc.h2[k];
        d_h2[k] = d_out * fq_weight(stack.w3[k], use_qat);
    }

    // Layer 2 backward.
    for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
        const float d_z2 = (sc.z2[k] > 0.0f && sc.z2[k] < 1.0f) ? d_h2[k] : 0.0f;
        g_stack.b2[k] += d_z2;
        const float* row = stack.w2.data() + k * nnue::kL1Dim;
        float* g_row = g_stack.w2.data() + k * nnue::kL1Dim;
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            g_row[j] += d_z2 * sc.h1[j];
            d_h1[j] += d_z2 * fq_weight(row[j], use_qat);
        }
    }

    // Layer 1 backward.
    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        const float d_z1 = (sc.z1[j] > 0.0f && sc.z1[j] < 1.0f) ? d_h1[j] : 0.0f;
        g_stack.b1[j] += d_z1;
        const float* row = stack.w1.data() + j * nnue::kActDim;
        float* g_row = g_stack.w1.data() + j * nnue::kActDim;
        for (std::size_t i = 0; i < nnue::kActDim; ++i) {
            g_row[i] += d_z1 * u[i];
            d_u[i] += d_z1 * fq_weight(row[i], use_qat);
        }
    }
}

// Router logits: logit_e = router_w[e] . u + router_b[e], weights fake-quantised like stack w1.
[[maybe_unused]] void router_logits(const TrainerParams& p, const std::array<float, nnue::kActDim>& u,
                   bool use_qat, std::array<float, nnue::kNumStacks>& logits) noexcept {
    for (std::size_t e = 0; e < nnue::kNumStacks; ++e) {
        float sum = p.router_b[e];
        const float* row = p.router_w.data() + e * nnue::kActDim;
        for (std::size_t i = 0; i < nnue::kActDim; ++i) {
            sum += u[i] * fq_weight(row[i], use_qat);
        }
        logits[e] = sum;
    }
}

// First maximum wins on ties, like the integer engine router.
std::size_t argmax_first(const std::array<float, nnue::kNumStacks>& v) noexcept {
    std::size_t best = 0;
    for (std::size_t e = 1; e < nnue::kNumStacks; ++e) {
        if (v[e] > v[best]) best = e;
    }
    return best;
}

// Backward through the FT: pairwise-activation STE, bias, sparse scatter into piece rows
// (shared + bucket), extra (threat / pawn-pair) rows and PSQT, for stacks [s_lo, s_hi) with PSQT gradients
// d_psqt_stm / d_psqt_nstm.
void ft_backward(TrainerGrads& grads, const data::DecodedFeatures& feats, FtState& st,
                 const std::array<float, nnue::kActDim>& d_u,
                 const std::array<float, nnue::kNumStacks>& d_psqt_stm,
                 const std::array<float, nnue::kNumStacks>& d_psqt_nstm, std::size_t s_lo,
                 std::size_t s_hi) noexcept {
    // Pairwise activation backward (STE through clamped multiplication).
    for (std::size_t i = 0; i < nnue::kHalfFtDim; ++i) {
        const std::size_t i2 = i + nnue::kHalfFtDim;

        const float s0 = std::clamp(st.ft_stm[i], 0.0f, 1.0f);
        const float s1 = std::clamp(st.ft_stm[i2], 0.0f, 1.0f);
        const float ds = d_u[i];
        st.d_ft_stm[i] = (st.ft_stm[i] > 0.0f && st.ft_stm[i] < 1.0f) ? ds * s1 : 0.0f;
        st.d_ft_stm[i2] = (st.ft_stm[i2] > 0.0f && st.ft_stm[i2] < 1.0f) ? ds * s0 : 0.0f;

        const float n0 = std::clamp(st.ft_nstm[i], 0.0f, 1.0f);
        const float n1 = std::clamp(st.ft_nstm[i2], 0.0f, 1.0f);
        const float dn = d_u[i2];
        st.d_ft_nstm[i] = (st.ft_nstm[i] > 0.0f && st.ft_nstm[i] < 1.0f) ? dn * n1 : 0.0f;
        st.d_ft_nstm[i2] = (st.ft_nstm[i2] > 0.0f && st.ft_nstm[i2] < 1.0f) ? dn * n0 : 0.0f;
    }

    for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
        grads.grad.ft_bias[h] += st.d_ft_stm[h] + st.d_ft_nstm[h];
    }

    // Sparse scatter-add into FT & PSQT weights.
    for (std::size_t f = 0; f < feats.count; ++f) {
        const std::size_t sb = feats.stm_bucket[f];
        const std::size_t ss = feats.stm_shared[f];
        const std::size_t nb = feats.nstm_bucket[f];
        const std::size_t ns = feats.nstm_shared[f];

        grads.touched_bucket[sb] = 1;
        grads.touched_shared[ss] = 1;
        grads.touched_bucket[nb] = 1;
        grads.touched_shared[ns] = 1;

        float* g_sb = grads.grad.ft_bucket_w.data() + sb * nnue::kFtDim;
        float* g_ss = grads.grad.ft_shared_w.data() + ss * nnue::kFtDim;
        float* g_nb = grads.grad.ft_bucket_w.data() + nb * nnue::kFtDim;
        float* g_ns = grads.grad.ft_shared_w.data() + ns * nnue::kFtDim;

        for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
            g_sb[h] += st.d_ft_stm[h];
            g_ss[h] += st.d_ft_stm[h];
            g_nb[h] += st.d_ft_nstm[h];
            g_ns[h] += st.d_ft_nstm[h];
        }

        for (std::size_t s = s_lo; s < s_hi; ++s) {
            grads.grad.psqt_bucket_w[sb * nnue::kNumStacks + s] += d_psqt_stm[s];
            grads.grad.psqt_shared_w[ss * nnue::kNumStacks + s] += d_psqt_stm[s];
            grads.grad.psqt_bucket_w[nb * nnue::kNumStacks + s] += d_psqt_nstm[s];
            grads.grad.psqt_shared_w[ns * nnue::kNumStacks + s] += d_psqt_nstm[s];
        }
    }

    if constexpr (nnue::kExtraInputs) {
        for (std::size_t i = 0; i < feats.stm_extra_count; ++i) {
            const std::size_t t = feats.stm_extra[i];
            grads.touched_extra[t] = 1;
            float* g = grads.grad.ft_extra_w.data() + t * nnue::kFtDim;
            const std::size_t dim = extra_row_dim(t);
            for (std::size_t h = 0; h < dim; ++h) g[h] += st.d_ft_stm[h];
            for (std::size_t s = s_lo; s < s_hi; ++s) {
                grads.grad.psqt_extra_w[t * nnue::kNumStacks + s] += d_psqt_stm[s];
            }
        }
        for (std::size_t i = 0; i < feats.nstm_extra_count; ++i) {
            const std::size_t t = feats.nstm_extra[i];
            grads.touched_extra[t] = 1;
            float* g = grads.grad.ft_extra_w.data() + t * nnue::kFtDim;
            const std::size_t dim = extra_row_dim(t);
            for (std::size_t h = 0; h < dim; ++h) g[h] += st.d_ft_nstm[h];
            for (std::size_t s = s_lo; s < s_hi; ++s) {
                grads.grad.psqt_extra_w[t * nnue::kNumStacks + s] += d_psqt_nstm[s];
            }
        }
    }
}

}  // namespace

TrainerParams::TrainerParams()
    : ft_shared_w(nnue::kFeaturesPerBucket * nnue::kFtDim, 0.0f),
      ft_bucket_w(nnue::kNumFeatures * nnue::kFtDim, 0.0f),
      psqt_shared_w(nnue::kFeaturesPerBucket * nnue::kNumStacks, 0.0f),
      psqt_bucket_w(nnue::kNumFeatures * nnue::kNumStacks, 0.0f),
      ft_extra_w(nnue::kNumExtraFeatures * nnue::kFtDim, 0.0f),
      psqt_extra_w(nnue::kNumExtraFeatures * nnue::kNumStacks, 0.0f),
      router_w(nnue::kRouter ? nnue::kNumStacks * nnue::kActDim : 0U, 0.0f) {}

void TrainerGrads::clear_zero() {
    std::fill(grad.ft_shared_w.begin(), grad.ft_shared_w.end(), 0.0f);
    std::fill(grad.ft_bucket_w.begin(), grad.ft_bucket_w.end(), 0.0f);
    grad.ft_bias.fill(0.0f);
    std::fill(grad.psqt_shared_w.begin(), grad.psqt_shared_w.end(), 0.0f);
    std::fill(grad.psqt_bucket_w.begin(), grad.psqt_bucket_w.end(), 0.0f);
    std::fill(grad.ft_extra_w.begin(), grad.ft_extra_w.end(), 0.0f);
    std::fill(grad.psqt_extra_w.begin(), grad.psqt_extra_w.end(), 0.0f);
    std::fill(grad.router_w.begin(), grad.router_w.end(), 0.0f);
    grad.router_b.fill(0.0f);
    for (auto& s : grad.stacks) s = StackParams{};
    touched_shared.fill(0);
    touched_bucket.fill(0);
    std::fill(touched_extra.begin(), touched_extra.end(), std::uint8_t{0});
}

CpuTrainer::CpuTrainer() = default;

void CpuTrainer::initialize(std::uint64_t seed) {
    rng_state_ = seed;
    step_ = 0;

    // Small Kaiming-style uniform init; bucket deltas start at 0 so sharing leads early training.
    const float ft_bound = 1.0f / std::sqrt(32.0f);
    for (float& w : params_.ft_shared_w) w = rand_uniform(rng_state_, -ft_bound, ft_bound);
    std::fill(params_.ft_bucket_w.begin(), params_.ft_bucket_w.end(), 0.0f);
    params_.ft_bias.fill(0.1f);
    std::fill(params_.psqt_shared_w.begin(), params_.psqt_shared_w.end(), 0.0f);
    std::fill(params_.psqt_bucket_w.begin(), params_.psqt_bucket_w.end(), 0.0f);

    const float w1_bound = 1.0f / std::sqrt(static_cast<float>(nnue::kActDim));
    const float w2_bound = 1.0f / std::sqrt(static_cast<float>(nnue::kL1Dim));
    const float w3_bound = 1.0f / std::sqrt(static_cast<float>(nnue::kL2Dim));

    for (auto& stack : params_.stacks) {
        for (float& w : stack.w1) w = rand_uniform(rng_state_, -w1_bound, w1_bound);
        stack.b1.fill(0.05f);
        for (float& w : stack.w2) w = rand_uniform(rng_state_, -w2_bound, w2_bound);
        stack.b2.fill(0.05f);
        for (float& w : stack.w3) w = rand_uniform(rng_state_, -w3_bound, w3_bound);
        stack.b3 = 0.0f;
    }

    // New tensors are initialised after everything above so the RNG stream (and therefore the
    // baseline initialisation) is unchanged when they are off.
    // Extra (threat and pawn-pair) rows start at 0 like the bucket factor rows: they are deltas
    // learned from zero.
    std::fill(params_.ft_extra_w.begin(), params_.ft_extra_w.end(), 0.0f);
    std::fill(params_.psqt_extra_w.begin(), params_.psqt_extra_w.end(), 0.0f);
    if constexpr (nnue::kRouter) {
        // Small router weights: experts start almost equally likely and diverge with training.
        const float r_bound = 0.1f * w1_bound;
        for (float& w : params_.router_w) w = rand_uniform(rng_state_, -r_bound, r_bound);
        params_.router_b.fill(0.0f);
    }

    m_ = TrainerParams{};
    v_ = TrainerParams{};
}

float CpuTrainer::forward_eval(const data::DecodedFeatures& feats, bool use_qat) const noexcept {
    FtState st;
    std::array<float, nnue::kActDim> u{};

    if constexpr (nnue::kRouter) {
        // Hard top-1 routing, exactly like the engine (the stored piece-count stack is ignored).
        accumulate_ft(params_, feats, use_qat, st, 0, nnue::kNumStacks);
        activate_ft(st, u, use_qat);
        std::array<float, nnue::kNumStacks> logits{};
        router_logits(params_, u, use_qat, logits);
        const std::size_t s_idx = argmax_first(logits);
        StackScratch sc;
        stack_forward(params_.stacks[s_idx], u, use_qat, sc);
        return sc.out + 0.5f * (st.psqt_stm[s_idx] - st.psqt_nstm[s_idx]);
    } else {
        const std::size_t s_idx = feats.stack;
        accumulate_ft(params_, feats, use_qat, st, s_idx, s_idx + 1);
        activate_ft(st, u, use_qat);
        StackScratch sc;
        stack_forward(params_.stacks[s_idx], u, use_qat, sc);
        return sc.out + 0.5f * (st.psqt_stm[s_idx] - st.psqt_nstm[s_idx]);
    }
}

float CpuTrainer::router_temperature(std::uint64_t step, const TrainerConfig& cfg) noexcept {
    const double progress =
        cfg.total_steps == 0
            ? 1.0
            : std::clamp(static_cast<double>(step) / static_cast<double>(cfg.total_steps), 0.0,
                         1.0);
    const float t = cfg.router_temp_start +
                    static_cast<float>(progress) * (cfg.router_temp_end - cfg.router_temp_start);
    return std::max(t, kMinRouterTemp);
}

RouterTrainOpts CpuTrainer::router_opts(std::uint64_t step, const TrainerConfig& cfg) noexcept {
    RouterTrainOpts o;
    o.temp = router_temperature(step, cfg);
    o.aux_weight = cfg.router_aux_weight;
    return o;
}

float CpuTrainer::forward_backward(const SparseBatch& batch, TrainerGrads& grads, bool use_qat,
                                   const RouterTrainOpts& router) const {
    grads.clear_zero();
    if (batch.size() == 0) return 0.0f;

    const float inv_batch = 1.0f / static_cast<float>(batch.size());
    double total_loss = 0.0;

    FtState st;
    std::array<float, nnue::kActDim> u{};
    std::array<float, nnue::kActDim> d_u{};
    std::array<float, nnue::kNumStacks> d_psqt_stm{};
    std::array<float, nnue::kNumStacks> d_psqt_nstm{};
    std::array<StackScratch, nnue::kNumStacks> sc{};

    if constexpr (!nnue::kRouter) {
        (void)router;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const data::DecodedFeatures& feats = batch.features[b];
            const std::size_t s_idx = feats.stack;

            accumulate_ft(params_, feats, use_qat, st, s_idx, s_idx + 1);
            activate_ft(st, u, use_qat);

            const StackParams& stack = params_.stacks[s_idx];
            stack_forward(stack, u, use_qat, sc[0]);
            const float score = sc[0].out + 0.5f * (st.psqt_stm[s_idx] - st.psqt_nstm[s_idx]);

            const float target = batch.targets[b];
            total_loss += static_cast<double>(bce_loss(score, target));
            const float d_score = (sigmoid(score) - target) * inv_batch;

            d_u.fill(0.0f);
            stack_backward(stack, grads.grad.stacks[s_idx], u, sc[0], d_score, d_u, use_qat);

            d_psqt_stm[s_idx] = 0.5f * d_score;
            d_psqt_nstm[s_idx] = -0.5f * d_score;
            ft_backward(grads, feats, st, d_u, d_psqt_stm, d_psqt_nstm, s_idx, s_idx + 1);
        }
        return static_cast<float>(total_loss * static_cast<double>(inv_batch));
    } else {
        // Technique: learned mixture-of-experts router with softmax temperature annealing and a
        // Switch-style load-balancing auxiliary loss, public engine and MoE descriptions.
        constexpr std::size_t kE = nnue::kNumStacks;
        const float temp = std::max(router.temp, kMinRouterTemp);

        // Pass 1: hard-assignment fractions f_e (treated as constants by the aux loss).
        std::array<double, kE> counts{};
        for (std::size_t b = 0; b < batch.size(); ++b) {
            accumulate_ft(params_, batch.features[b], use_qat, st, 0, 0);
            activate_ft(st, u, use_qat);
            std::array<float, kE> logits{};
            router_logits(params_, u, use_qat, logits);
            counts[argmax_first(logits)] += 1.0;
        }
        std::array<float, kE> aux_c{};  // d(aux)/d(p_e) for one position
        std::array<float, kE> frac{};
        for (std::size_t e = 0; e < kE; ++e) {
            frac[e] = static_cast<float>(counts[e] / static_cast<double>(batch.size()));
            aux_c[e] = router.aux_weight * static_cast<float>(kE) * frac[e] * inv_batch;
        }

        // Pass 2: soft mixture forward / backward through all experts.
        std::array<double, kE> sum_p{};
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const data::DecodedFeatures& feats = batch.features[b];

            accumulate_ft(params_, feats, use_qat, st, 0, kE);
            activate_ft(st, u, use_qat);

            std::array<float, kE> logits{};
            router_logits(params_, u, use_qat, logits);
            float max_z = logits[0] / temp;
            for (std::size_t e = 1; e < kE; ++e) max_z = std::max(max_z, logits[e] / temp);
            std::array<float, kE> p{};
            float denom = 0.0f;
            for (std::size_t e = 0; e < kE; ++e) {
                p[e] = std::exp(logits[e] / temp - max_z);
                denom += p[e];
            }
            for (std::size_t e = 0; e < kE; ++e) {
                p[e] /= denom;
                sum_p[e] += static_cast<double>(p[e]);
            }

            std::array<float, kE> out_e{};
            float score = 0.0f;
            for (std::size_t e = 0; e < kE; ++e) {
                stack_forward(params_.stacks[e], u, use_qat, sc[e]);
                out_e[e] = sc[e].out + 0.5f * (st.psqt_stm[e] - st.psqt_nstm[e]);
                score += p[e] * out_e[e];
            }

            const float target = batch.targets[b];
            total_loss += static_cast<double>(bce_loss(score, target));
            const float d_score = (sigmoid(score) - target) * inv_batch;

            // Gradient wrt p_e: main loss through the mixture plus the load-balance term.
            std::array<float, kE> d_p{};
            float dot = 0.0f;
            for (std::size_t e = 0; e < kE; ++e) {
                d_p[e] = d_score * out_e[e] + aux_c[e];
                dot += p[e] * d_p[e];
            }

            d_u.fill(0.0f);
            for (std::size_t e = 0; e < kE; ++e) {
                const float d_out = d_score * p[e];
                stack_backward(params_.stacks[e], grads.grad.stacks[e], u, sc[e], d_out, d_u,
                               use_qat);
                d_psqt_stm[e] = 0.5f * d_out;
                d_psqt_nstm[e] = -0.5f * d_out;
            }

            // Softmax backward (with temperature) into router weights and the activation.
            for (std::size_t k = 0; k < kE; ++k) {
                const float d_l = p[k] * (d_p[k] - dot) / temp;
                grads.grad.router_b[k] += d_l;
                const float* row = params_.router_w.data() + k * nnue::kActDim;
                float* g_row = grads.grad.router_w.data() + k * nnue::kActDim;
                for (std::size_t i = 0; i < nnue::kActDim; ++i) {
                    g_row[i] += d_l * u[i];
                    d_u[i] += d_l * fq_weight(row[i], use_qat);
                }
            }

            ft_backward(grads, feats, st, d_u, d_psqt_stm, d_psqt_nstm, 0, kE);
        }

        if (router.aux_loss_out != nullptr) {
            double aux = 0.0;
            for (std::size_t e = 0; e < kE; ++e) {
                aux += static_cast<double>(frac[e]) * (sum_p[e] * static_cast<double>(inv_batch));
            }
            *router.aux_loss_out =
                static_cast<float>(aux * static_cast<double>(router.aux_weight) *
                                   static_cast<double>(kE));
        }
        return static_cast<float>(total_loss * static_cast<double>(inv_batch));
    }
}

void CpuTrainer::adamw_step(const TrainerGrads& grads, float lr, const TrainerConfig& cfg) {
    ++step_;
    const float inv_bc1 = 1.0f / (1.0f - std::pow(cfg.beta1, static_cast<float>(step_)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(cfg.beta2, static_cast<float>(step_)));

    // Sparse update: touch only active shared rows.
    for (std::size_t r = 0; r < nnue::kFeaturesPerBucket; ++r) {
        if (!grads.touched_shared[r]) continue;
        const std::size_t ft_off = r * nnue::kFtDim;
        for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
            adamw_update_elem(params_.ft_shared_w[ft_off + h], m_.ft_shared_w[ft_off + h],
                              v_.ft_shared_w[ft_off + h], grads.grad.ft_shared_w[ft_off + h], lr,
                              cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2,
                              kMaxFtWeight);
        }
        const std::size_t p_off = r * nnue::kNumStacks;
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            adamw_update_elem(params_.psqt_shared_w[p_off + s], m_.psqt_shared_w[p_off + s],
                              v_.psqt_shared_w[p_off + s], grads.grad.psqt_shared_w[p_off + s], lr,
                              cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2,
                              kMaxPsqtWeight);
        }
    }

    // Sparse update: touch only active bucket rows.
    for (std::size_t r = 0; r < nnue::kNumFeatures; ++r) {
        if (!grads.touched_bucket[r]) continue;
        const std::size_t ft_off = r * nnue::kFtDim;
        for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
            adamw_update_elem(params_.ft_bucket_w[ft_off + h], m_.ft_bucket_w[ft_off + h],
                              v_.ft_bucket_w[ft_off + h], grads.grad.ft_bucket_w[ft_off + h], lr,
                              cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2,
                              kMaxFtWeight);
        }
        const std::size_t p_off = r * nnue::kNumStacks;
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            adamw_update_elem(params_.psqt_bucket_w[p_off + s], m_.psqt_bucket_w[p_off + s],
                              v_.psqt_bucket_w[p_off + s], grads.grad.psqt_bucket_w[p_off + s], lr,
                              cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2,
                              kMaxPsqtWeight);
        }
    }

    // Sparse update: touch only active extra (threat / pawn-pair) rows (same optimiser settings as
    // bucket rows).
    if constexpr (nnue::kExtraInputs) {
        for (std::size_t r = 0; r < nnue::kNumExtraFeatures; ++r) {
            if (!grads.touched_extra[r]) continue;
            const std::size_t ft_off = r * nnue::kFtDim;
            for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
                adamw_update_elem(params_.ft_extra_w[ft_off + h], m_.ft_extra_w[ft_off + h],
                                  v_.ft_extra_w[ft_off + h], grads.grad.ft_extra_w[ft_off + h],
                                  lr, cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1,
                                  inv_bc2, kMaxFtWeight);
            }
            const std::size_t p_off = r * nnue::kNumStacks;
            for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
                adamw_update_elem(params_.psqt_extra_w[p_off + s], m_.psqt_extra_w[p_off + s],
                                  v_.psqt_extra_w[p_off + s], grads.grad.psqt_extra_w[p_off + s],
                                  lr, cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1,
                                  inv_bc2, kMaxPsqtWeight);
            }
        }
    }

    // Dense updates for FT bias and 8 output stacks.
    for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
        adamw_update_elem(params_.ft_bias[h], m_.ft_bias[h], v_.ft_bias[h], grads.grad.ft_bias[h],
                          lr, 0.0f, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxFtWeight);
    }

    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        auto& ps = params_.stacks[s];
        auto& ms = m_.stacks[s];
        auto& vs = v_.stacks[s];
        const auto& gs = grads.grad.stacks[s];
        for (std::size_t i = 0; i < ps.w1.size(); ++i) {
            adamw_update_elem(ps.w1[i], ms.w1[i], vs.w1[i], gs.w1[i], lr, cfg.weight_decay,
                              cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxStackWeight);
        }
        for (std::size_t i = 0; i < ps.b1.size(); ++i) {
            adamw_update_elem(ps.b1[i], ms.b1[i], vs.b1[i], gs.b1[i], lr, 0.0f, cfg.beta1,
                              cfg.beta2, cfg.eps, inv_bc1, inv_bc2, 0.0f);
        }
        for (std::size_t i = 0; i < ps.w2.size(); ++i) {
            adamw_update_elem(ps.w2[i], ms.w2[i], vs.w2[i], gs.w2[i], lr, cfg.weight_decay,
                              cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxStackWeight);
        }
        for (std::size_t i = 0; i < ps.b2.size(); ++i) {
            adamw_update_elem(ps.b2[i], ms.b2[i], vs.b2[i], gs.b2[i], lr, 0.0f, cfg.beta1,
                              cfg.beta2, cfg.eps, inv_bc1, inv_bc2, 0.0f);
        }
        for (std::size_t i = 0; i < ps.w3.size(); ++i) {
            adamw_update_elem(ps.w3[i], ms.w3[i], vs.w3[i], gs.w3[i], lr, cfg.weight_decay,
                              cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxStackWeight);
        }
        adamw_update_elem(ps.b3, ms.b3, vs.b3, gs.b3, lr, 0.0f, cfg.beta1, cfg.beta2, cfg.eps,
                          inv_bc1, inv_bc2, 0.0f);
    }

    // Dense update for the router (weights decayed and clamped like stack w1, biases plain).
    if constexpr (nnue::kRouter) {
        for (std::size_t i = 0; i < params_.router_w.size(); ++i) {
            adamw_update_elem(params_.router_w[i], m_.router_w[i], v_.router_w[i],
                              grads.grad.router_w[i], lr, cfg.weight_decay, cfg.beta1, cfg.beta2,
                              cfg.eps, inv_bc1, inv_bc2, kMaxStackWeight);
        }
        for (std::size_t e = 0; e < nnue::kNumStacks; ++e) {
            adamw_update_elem(params_.router_b[e], m_.router_b[e], v_.router_b[e],
                              grads.grad.router_b[e], lr, 0.0f, cfg.beta1, cfg.beta2, cfg.eps,
                              inv_bc1, inv_bc2, 0.0f);
        }
    }
}

float CpuTrainer::schedule_lr(std::uint64_t step, const TrainerConfig& cfg) noexcept {
    if (cfg.warmup_steps > 0 && step < cfg.warmup_steps) {
        return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(cfg.warmup_steps);
    }
    if (step >= cfg.total_steps) return cfg.lr_min;
    const double progress = static_cast<double>(step - cfg.warmup_steps) /
                            static_cast<double>(std::max<std::uint64_t>(
                                1, cfg.total_steps - cfg.warmup_steps));
    const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * progress));
    return cfg.lr_min + static_cast<float>(cosine) * (cfg.lr - cfg.lr_min);
}

Result<void> CpuTrainer::save_checkpoint(const std::string& path) const {
    const std::string tmp_path = path + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) return Result<void>::fail("failed to open checkpoint for write: " + tmp_path);

    out.write(kCkptMagic.data(), kCkptMagic.size());
    out.write(reinterpret_cast<const char*>(&kCkptVersion), sizeof(kCkptVersion));
    if constexpr (kCkptVersion >= 2) {
        out.write(reinterpret_cast<const char*>(kBuildArch.data()),
                  static_cast<std::streamsize>(arch_field_count(kCkptVersion) *
                                               sizeof(std::uint32_t)));
    }
    out.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
    out.write(reinterpret_cast<const char*>(&rng_state_), sizeof(rng_state_));
    write_params(out, params_);
    write_params(out, m_);
    write_params(out, v_);
    out.flush();
    if (!out) return Result<void>::fail("failed writing checkpoint: " + tmp_path);
    out.close();

    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) return Result<void>::fail("failed renaming checkpoint: " + ec.message());
    return Result<void>::ok();
}

Result<void> CpuTrainer::load_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return Result<void>::fail("failed to open checkpoint: " + path);

    std::array<char, 8> magic{};
    std::uint32_t ver = 0;
    in.read(magic.data(), magic.size());
    in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    if (!in || magic != kCkptMagic || ver < 1U || ver > 3U) {
        return Result<void>::fail("invalid or unsupported checkpoint header: " + path);
    }
    // The architecture of the file: a version 1 file is the baseline architecture; a version 2
    // file has no pawn_pairs field (it is 0).
    std::array<std::uint32_t, kArchFieldCount> stored{};
    if (ver == 1U) {
        stored[0] = 1024U;
    } else {
        in.read(reinterpret_cast<char*>(stored.data()),
                static_cast<std::streamsize>(arch_field_count(ver) * sizeof(std::uint32_t)));
        if (!in) return Result<void>::fail("truncated checkpoint header: " + path);
    }
    for (std::size_t i = 0; i < kArchFieldCount; ++i) {
        if (stored[i] != kBuildArch[i]) {
            return Result<void>::fail(std::string("checkpoint architecture differs from this "
                                                  "build: field ") +
                                      kArchFieldNames[i] + " is " + std::to_string(stored[i]) +
                                      " in the file and " + std::to_string(kBuildArch[i]) +
                                      " in this build: " + path);
        }
    }
    if (ver != kCkptVersion) {
        return Result<void>::fail("checkpoint version " + std::to_string(ver) +
                                  " differs from this build's version " +
                                  std::to_string(kCkptVersion) + ": " + path);
    }
    in.read(reinterpret_cast<char*>(&step_), sizeof(step_));
    in.read(reinterpret_cast<char*>(&rng_state_), sizeof(rng_state_));
    if (!read_params(in, params_) || !read_params(in, m_) || !read_params(in, v_)) {
        return Result<void>::fail("truncated checkpoint payload: " + path);
    }
    return Result<void>::ok();
}

std::shared_ptr<const nnue::Network> CpuTrainer::build_quantized_network() const {
    // The C++ trainer models the run-1 architecture only. In a Quad-4 or Quad-4b build the
    // network's tables have another layout (Quad-4b piece rows are 768 values, not kFtDim), so
    // there is nothing it could fill correctly: no network.
    if constexpr (nnue::kQuad4 || nnue::kQuad4b) return nullptr;
    auto net = std::make_shared<nnue::Network>();

    // Fold shared + bucket FT & PSQT weights into 7680 flat features.
    for (std::size_t feat = 0; feat < nnue::kNumFeatures; ++feat) {
        const std::size_t shared = feat % nnue::kFeaturesPerBucket;
        const std::size_t ft_dst = feat * nnue::kFtDim;
        const std::size_t ft_src = shared * nnue::kFtDim;
        for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
            const float w = params_.ft_shared_w[ft_src + h] + params_.ft_bucket_w[ft_dst + h];
            const long q = std::lround(w * static_cast<float>(nnue::kQa));
            net->ft_weights[ft_dst + h] =
                static_cast<std::int16_t>(std::clamp<long>(q, -32767, 32767));
        }

        const std::size_t p_dst = feat * nnue::kNumStacks;
        const std::size_t p_src = shared * nnue::kNumStacks;
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            const float p = params_.psqt_shared_w[p_src + s] + params_.psqt_bucket_w[p_dst + s];
            net->psqt_weights[p_dst + s] = static_cast<std::int32_t>(
                std::lround(p * static_cast<float>(nnue::kOutputScale * nnue::kPsqtScale)));
        }
    }

    // Extra rows (threat, then pawn-pair) follow the piece-feature rows: network row
    // kNumFeatures + x.
    if constexpr (nnue::kExtraInputs) {
        for (std::size_t f = 0; f < nnue::kNumExtraFeatures; ++f) {
            const std::size_t row = nnue::kNumFeatures + f;
            for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
                const float w = params_.ft_extra_w[f * nnue::kFtDim + h];
                const long q = std::lround(w * static_cast<float>(nnue::kQa));
                net->ft_weights[row * nnue::kFtDim + h] =
                    static_cast<std::int16_t>(std::clamp<long>(q, -32767, 32767));
            }
            for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
                const float p = params_.psqt_extra_w[f * nnue::kNumStacks + s];
                net->psqt_weights[row * nnue::kNumStacks + s] = static_cast<std::int32_t>(
                    std::lround(p * static_cast<float>(nnue::kOutputScale * nnue::kPsqtScale)));
            }
        }
    }

    for (std::size_t h = 0; h < nnue::kFtDim; ++h) {
        const long q = std::lround(params_.ft_bias[h] * static_cast<float>(nnue::kQa));
        net->ft_bias[h] = static_cast<std::int16_t>(std::clamp<long>(q, -32767, 32767));
    }

    const float bias_scale = static_cast<float>(nnue::kActMax * nnue::kQb);
    const auto q_i8 = [](float w) -> std::int8_t { return quantize_i8(w); };

    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        const StackParams& src = params_.stacks[s];
        nnue::StackWeights& dst = net->stacks[s];
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            for (std::size_t i = 0; i < nnue::kActDim; ++i) {
                dst.w1[j][i] = q_i8(src.w1[j * nnue::kActDim + i]);
            }
            dst.b1[j] = static_cast<std::int32_t>(std::lround(src.b1[j] * bias_scale));
        }
        for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
            for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
                dst.w2[k][j] = q_i8(src.w2[k * nnue::kL1Dim + j]);
            }
            dst.b2[k] = static_cast<std::int32_t>(std::lround(src.b2[k] * bias_scale));
        }
        for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
            dst.w3[k] = q_i8(src.w3[k]);
        }
        dst.b3 = static_cast<std::int32_t>(std::lround(src.b3 * bias_scale));
    }

    export_router(*net, params_);

    return net;
}

Result<ExportStats> CpuTrainer::export_and_verify(
    const std::string& output_path, const std::vector<data::PackedPosition>& held_out,
    float max_abs_err_cp, float mean_abs_err_cp) const {
    // The C++ trainer models the run-1 architecture only: a Quad-4 or Quad-4b net has bands and
    // (Quad-4b) piece rows of another width, which build_quantized_network cannot fill. Those
    // nets are trained with the bullet trainer.
    if constexpr (nnue::kQuad4 || nnue::kQuad4b) {
        return Result<ExportStats>::fail(
            "the C++ trainer does not export Quad-4 or Quad-4b nets (train them with bullet)");
    }
    if (held_out.empty()) {
        return Result<ExportStats>::fail("export verification requires at least one held-out position");
    }

    const auto net = build_quantized_network();
    const std::vector<std::uint8_t> bytes = net->serialize();

    {
        std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
        if (!out) return Result<ExportStats>::fail("failed to open export path: " + output_path);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) return Result<ExportStats>::fail("failed writing export file: " + output_path);
    }

    auto loaded = nnue::Network::load_from_file(output_path);
    if (!loaded) {
        std::error_code ec;
        std::filesystem::remove(output_path, ec);
        return Result<ExportStats>::fail("export reload check failed: " + loaded.error());
    }

    const auto& kernels = nnue::avx2_kernels();
    double sum_abs = 0.0;
    float max_abs = 0.0f;
    std::size_t router_flips = 0;

    for (const auto& pos : held_out) {
        const data::DecodedFeatures feats = data::decode_features(pos);
        std::size_t engine_stack = 0;
        const float engine_cp = static_cast<float>(
            evaluate_packed_integer(pos, *loaded.value(), kernels, &engine_stack));
        float trainer_cp = 0.0f;
        if constexpr (nnue::kRouter) {
            // Top-1 routing amplifies rounding: at a near-tie the integer and float routers may
            // pick different experts, whose outputs differ by much more than the quantisation
            // error. So the error is measured with the engine's expert on both sides, and a
            // different float choice is counted as a routing flip.
            FtState st;
            std::array<float, nnue::kActDim> u{};
            accumulate_ft(params_, feats, true, st, 0, nnue::kNumStacks);
            activate_ft(st, u, true);
            std::array<float, nnue::kNumStacks> logits{};
            router_logits(params_, u, true, logits);
            if (argmax_first(logits) != engine_stack) ++router_flips;
            StackScratch sc;
            stack_forward(params_.stacks[engine_stack], u, true, sc);
            trainer_cp = (sc.out + 0.5f * (st.psqt_stm[engine_stack] - st.psqt_nstm[engine_stack])) *
                         static_cast<float>(nnue::kOutputScale);
        } else {
            trainer_cp = forward_eval(feats, true) * static_cast<float>(nnue::kOutputScale);
        }
        const float err = std::abs(engine_cp - trainer_cp);
        sum_abs += static_cast<double>(err);
        if (err > max_abs) max_abs = err;
    }

    const float mean_abs = static_cast<float>(sum_abs / static_cast<double>(held_out.size()));
    const double flip_rate =
        static_cast<double>(router_flips) / static_cast<double>(held_out.size());
    if (flip_rate > kMaxRouterFlipRate) {
        std::error_code ec;
        std::filesystem::remove(output_path, ec);
        return Result<ExportStats>::fail("export check failed: the integer router picks another "
                                         "expert than the float router in " +
                                         std::to_string(router_flips) + " of " +
                                         std::to_string(held_out.size()) + " positions; deleted " +
                                         output_path);
    }
    if (max_abs > max_abs_err_cp || mean_abs > mean_abs_err_cp) {
        std::error_code ec;
        std::filesystem::remove(output_path, ec);
        return Result<ExportStats>::fail(
            "export check failed (max_abs_err=" + std::to_string(max_abs) + " cp > " +
            std::to_string(max_abs_err_cp) + ", mean_abs_err=" + std::to_string(mean_abs) +
            " cp > " + std::to_string(mean_abs_err_cp) + "); deleted " + output_path);
    }

    return Result<ExportStats>::ok(ExportStats{
        .max_abs_err_cp = max_abs,
        .mean_abs_err_cp = mean_abs,
        .checked_positions = held_out.size(),
        .router_flips = router_flips,
    });
}

}  // namespace mm::trainer
