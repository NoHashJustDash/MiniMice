// SPDX-License-Identifier: AGPL-3.0-or-later
#include "trainer/model_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace mm::trainer {
namespace {

constexpr float kMaxStackWeight = 127.0f / static_cast<float>(nnue::kQb);
constexpr float kMaxFtWeight = 1.98f;
constexpr float kMaxPsqtWeight = 16.0f;
constexpr float kActInvScale = 1.0f / static_cast<float>(nnue::kActMax);

constexpr std::size_t kFtSharedSize = nnue::kFeaturesPerBucket * nnue::kFtDim;
constexpr std::size_t kFtBucketSize = nnue::kNumFeatures * nnue::kFtDim;
constexpr std::size_t kPsqtSharedSize = nnue::kFeaturesPerBucket * nnue::kNumStacks;
constexpr std::size_t kPsqtBucketSize = nnue::kNumFeatures * nnue::kNumStacks;
constexpr std::size_t kStackW1Size = nnue::kL1Dim * nnue::kActDim;
constexpr std::size_t kStackW2Size = nnue::kL2Dim * nnue::kL1Dim;

// Compile-time options (see nnue/architecture.h). With both off this file reproduces the
// original single-stack, bucket-only trainer exactly.
// "Extra" inputs are the rows after the piece rows: threat rows (if on), then pawn-pair rows
// (if on). To the kernels an extra feature is just a row index, whatever its kind.
constexpr bool kUseExtra = nnue::kExtraInputs;
constexpr bool kUseRouter = nnue::kRouter;
constexpr std::size_t kE = nnue::kNumStacks;
constexpr std::size_t kExtraRows = kUseExtra ? nnue::kNumExtraFeatures : 0U;
// Per-side capacity of the extra list (384 with threats and pawn pairs both on); 1 when the
// feature is compiled out so that the array sizes below stay valid.
constexpr std::size_t kMaxExtraPerSide = kUseExtra ? nnue::kMaxExtraFeatures : 1U;
constexpr std::size_t kFtExtraSize = kExtraRows * nnue::kFtDim;
constexpr std::size_t kPsqtExtraSize = kExtraRows * nnue::kNumStacks;
constexpr std::size_t kRouterWSize = kUseRouter ? kE * nnue::kActDim : 0U;
constexpr std::size_t kRouterBSize = kUseRouter ? kE : 0U;
// psqt / d_score values stored per sample: one (selected stack) or one per expert (router).
constexpr std::size_t kPerSampleE = kUseRouter ? kE : 1U;
// Routed-batch scratch (zero-sized when the router is off, so nothing is allocated).
constexpr std::size_t kRouterScratchE = kUseRouter ? kE : 0U;

constexpr unsigned kFtThreads = 256;
constexpr unsigned kRouterThreads = static_cast<unsigned>(kE * 32U);

static_assert(nnue::kHalfFtDim > 0 && nnue::kFtDim == nnue::kHalfFtDim * 2, "FT width");
static_assert(nnue::kActDim % 64 == 0, "batch GEMM tiles need kActDim % 64 == 0");
static_assert(nnue::kL1Dim == 16 && nnue::kL2Dim == 32, "warp-per-stack kernels assume 16/32");
static_assert(!kUseRouter || kE == 8, "router kernel runs one warp per expert in 256 threads");

#define MM_CUDA_CHECK(call)                                                           \
    do {                                                                              \
        const cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                                   \
            return Result<void>::fail(std::string{"CUDA error: "} +                   \
                                      cudaGetErrorString(err__));                     \
        }                                                                             \
    } while (0)

// cudaMalloc that treats a zero count as "feature compiled out": leaves the pointer null.
template <class T>
Result<void> dalloc(T** p, std::size_t count) {
    *p = nullptr;
    if (count == 0) return Result<void>::ok();
    MM_CUDA_CHECK(cudaMalloc(p, count * sizeof(T)));
    return Result<void>::ok();
}

template <class T>
Result<void> dzero(T* p, std::size_t count) {
    if (count == 0 || p == nullptr) return Result<void>::ok();
    MM_CUDA_CHECK(cudaMemset(p, 0, count * sizeof(T)));
    return Result<void>::ok();
}

// Pawn band: in a pawn-pair build an extra row x >= kPawnPairExtraBase is a pawn-pair row. It
// reads weights and receives gradients only at value indices below kPawnBandDim (its weights
// outside the band are zero in every net). Threat rows and piece rows touch every index. Without
// pawn pairs this is a compile-time `true`, so the kernels do exactly what they did before.
constexpr std::size_t kBandLimit = nnue::kPawnPairs ? nnue::kPawnBandDim : nnue::kFtDim;

__device__ __forceinline__ bool d_extra_row_has(std::size_t row, std::size_t idx) {
    if constexpr (!nnue::kPawnPairs) {
        (void)row;
        (void)idx;
        return true;
    } else {
        // "row + 1 > base" is "row >= base". Written this way because the base is 0 in a build
        // without threats, and nvcc reports "row < 0" on an unsigned row as a pointless
        // comparison, even in a branch that is not compiled in.
        const bool pawn_row = row + 1U > nnue::kPawnPairExtraBase;
        return !pawn_row || idx < kBandLimit;
    }
}

__device__ __forceinline__ float d_fq_ft_acc(float x, bool use_qat) {
    const float c = fminf(fmaxf(x, 0.0f), 1.0f);
    if (!use_qat) return c;
    return rintf(c * static_cast<float>(nnue::kQa)) / static_cast<float>(nnue::kQa);
}

// Technique: quantisation-aware training of the first layer on the folded weights (see
// fq_ft_weight in model_cpu.cpp). roundf rounds halves away from zero, like std::round on the CPU
// path and std::lround in the export, so all three agree on every value.
__device__ __forceinline__ float d_fq_ft_weight(float w, bool use_qat) {
    if (!use_qat) return w;
    return roundf(w * static_cast<float>(nnue::kQa)) / static_cast<float>(nnue::kQa);
}

__device__ __forceinline__ float d_fq_pairwise(float a0, float a1, bool use_qat) {
    if (!use_qat) return a0 * a1;
    const float q0 = rintf(a0 * static_cast<float>(nnue::kQa));
    const float q1 = rintf(a1 * static_cast<float>(nnue::kQa));
    return floorf((q0 * q1) / 512.0f) * kActInvScale;
}

__device__ __forceinline__ float d_fq_weight(float w, bool use_qat) {
    const float c = fminf(fmaxf(w, -kMaxStackWeight), kMaxStackWeight);
    if (!use_qat) return c;
    return rintf(c * static_cast<float>(nnue::kQb)) / static_cast<float>(nnue::kQb);
}

__device__ __forceinline__ float d_fq_act(float x, bool use_qat) {
    const float c = fminf(fmaxf(x, 0.0f), 1.0f);
    if (!use_qat) return c;
    return floorf(c * static_cast<float>(nnue::kActMax)) * kActInvScale;
}

__device__ __forceinline__ float d_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float d_bce_loss(float logit, float target) {
    const float max_z = logit > 0.0f ? logit : 0.0f;
    return max_z - logit * target + log1pf(expf(-fabsf(logit)));
}

// PSQT sum of one perspective for stack/expert `e`: bucket + shared rows, plus extra rows.
__device__ __forceinline__ float d_psqt_side(const std::uint16_t* s_b, const std::uint16_t* s_s,
                                             std::size_t cnt, const std::uint16_t* s_t,
                                             std::size_t tcnt, std::size_t e,
                                             const float* __restrict__ psqt_shared_w,
                                             const float* __restrict__ psqt_bucket_w,
                                             const float* __restrict__ psqt_extra_w) {
    float acc = 0.0f;
    for (std::size_t f = 0; f < cnt; ++f) {
        acc += psqt_shared_w[static_cast<std::size_t>(s_s[f]) * nnue::kNumStacks + e] +
               psqt_bucket_w[static_cast<std::size_t>(s_b[f]) * nnue::kNumStacks + e];
    }
    if constexpr (kUseExtra) {
        for (std::size_t t = 0; t < tcnt; ++t) {
            acc += psqt_extra_w[static_cast<std::size_t>(s_t[t]) * nnue::kNumStacks + e];
        }
    }
    return acc;
}

// Technique: custom sparse feature-transformer CUDA forward kernel.
// Grid: batch_size blocks; Block: 256 threads; each thread strides over the pair index
// (kHalfFtDim / 256 pairs per thread: 2 at width 1024, 3 at 1536, 4 at 2048).
// Extra inputs (optional: threats and/or pawn pairs) add one weight row per active extra feature
// into each perspective.
__global__ void k_ft_forward(const std::uint16_t* __restrict__ stm_bucket,
                             const std::uint16_t* __restrict__ stm_shared,
                             const std::uint16_t* __restrict__ nstm_bucket,
                             const std::uint16_t* __restrict__ nstm_shared,
                             const std::uint16_t* __restrict__ stm_extra,
                             const std::uint16_t* __restrict__ nstm_extra,
                             const std::uint16_t* __restrict__ stm_tc,
                             const std::uint16_t* __restrict__ nstm_tc,
                             const std::uint8_t* __restrict__ counts,
                             const std::uint8_t* __restrict__ stacks,
                             const float* __restrict__ ft_shared_w,
                             const float* __restrict__ ft_bucket_w,
                             const float* __restrict__ ft_bias,
                             const float* __restrict__ ft_extra_w,
                             const float* __restrict__ psqt_shared_w,
                             const float* __restrict__ psqt_bucket_w,
                             const float* __restrict__ psqt_extra_w,
                             float* __restrict__ ft_stm_out, float* __restrict__ ft_nstm_out,
                             float* __restrict__ u_out, float* __restrict__ psqt_out,
                             bool use_qat) {
    const std::size_t b = blockIdx.x;
    const std::size_t tid = threadIdx.x;  // 0..255
    const std::size_t cnt = counts[b];
    const std::size_t base = b * 32U;

    __shared__ std::uint16_t s_sb[32];
    __shared__ std::uint16_t s_ss[32];
    __shared__ std::uint16_t s_nb[32];
    __shared__ std::uint16_t s_ns[32];
    __shared__ std::uint16_t s_st[kMaxExtraPerSide];
    __shared__ std::uint16_t s_nt[kMaxExtraPerSide];

    std::size_t stc = 0;
    std::size_t ntc = 0;
    if constexpr (kUseExtra) {
        stc = min(static_cast<std::size_t>(stm_tc[b]), kMaxExtraPerSide);
        ntc = min(static_cast<std::size_t>(nstm_tc[b]), kMaxExtraPerSide);
        for (std::size_t j = tid; j < stc; j += kFtThreads) s_st[j] = stm_extra[b * kMaxExtraPerSide + j];
        for (std::size_t j = tid; j < ntc; j += kFtThreads) s_nt[j] = nstm_extra[b * kMaxExtraPerSide + j];
    }
    if (tid < cnt) {
        s_sb[tid] = stm_bucket[base + tid];
        s_ss[tid] = stm_shared[base + tid];
        s_nb[tid] = nstm_bucket[base + tid];
        s_ns[tid] = nstm_shared[base + tid];
    }
    __syncthreads();

    // Pairs i0 = tid, tid + 256, ... < kHalfFtDim; the partner element is i0 + kHalfFtDim.
    for (std::size_t i0 = tid; i0 < nnue::kHalfFtDim; i0 += kFtThreads) {
        const std::size_t i1 = i0 + nnue::kHalfFtDim;

        float st0 = d_fq_ft_weight(ft_bias[i0], use_qat);
        float st1 = d_fq_ft_weight(ft_bias[i1], use_qat);
        float ns0 = st0;
        float ns1 = st1;

        for (std::size_t f = 0; f < cnt; ++f) {
            const std::size_t sb_off = static_cast<std::size_t>(s_sb[f]) * nnue::kFtDim;
            const std::size_t ss_off = static_cast<std::size_t>(s_ss[f]) * nnue::kFtDim;
            const std::size_t nb_off = static_cast<std::size_t>(s_nb[f]) * nnue::kFtDim;
            const std::size_t ns_off = static_cast<std::size_t>(s_ns[f]) * nnue::kFtDim;

            st0 += d_fq_ft_weight(ft_shared_w[ss_off + i0] + ft_bucket_w[sb_off + i0], use_qat);
            st1 += d_fq_ft_weight(ft_shared_w[ss_off + i1] + ft_bucket_w[sb_off + i1], use_qat);
            ns0 += d_fq_ft_weight(ft_shared_w[ns_off + i0] + ft_bucket_w[nb_off + i0], use_qat);
            ns1 += d_fq_ft_weight(ft_shared_w[ns_off + i1] + ft_bucket_w[nb_off + i1], use_qat);
        }

        if constexpr (kUseExtra) {
            for (std::size_t t = 0; t < stc; ++t) {
                const std::size_t off = static_cast<std::size_t>(s_st[t]) * nnue::kFtDim;
                if (d_extra_row_has(s_st[t], i0)) st0 += d_fq_ft_weight(ft_extra_w[off + i0], use_qat);
                if (d_extra_row_has(s_st[t], i1)) st1 += d_fq_ft_weight(ft_extra_w[off + i1], use_qat);
            }
            for (std::size_t t = 0; t < ntc; ++t) {
                const std::size_t off = static_cast<std::size_t>(s_nt[t]) * nnue::kFtDim;
                if (d_extra_row_has(s_nt[t], i0)) ns0 += d_fq_ft_weight(ft_extra_w[off + i0], use_qat);
                if (d_extra_row_has(s_nt[t], i1)) ns1 += d_fq_ft_weight(ft_extra_w[off + i1], use_qat);
            }
        }

        const std::size_t ft_base = b * nnue::kFtDim;
        ft_stm_out[ft_base + i0] = st0;
        ft_stm_out[ft_base + i1] = st1;
        ft_nstm_out[ft_base + i0] = ns0;
        ft_nstm_out[ft_base + i1] = ns1;

        const std::size_t u_base = b * nnue::kActDim;
        u_out[u_base + i0] = d_fq_pairwise(d_fq_ft_acc(st0, use_qat), d_fq_ft_acc(st1, use_qat), use_qat);
        u_out[u_base + i1] = d_fq_pairwise(d_fq_ft_acc(ns0, use_qat), d_fq_ft_acc(ns1, use_qat), use_qat);
    }

    if constexpr (kUseRouter) {
        // One thread per expert: psqt_e = 0.5 * (stm sum - nstm sum) for every stack.
        if (tid < kE) {
            const float ps = d_psqt_side(s_sb, s_ss, cnt, s_st, stc, tid, psqt_shared_w,
                                         psqt_bucket_w, psqt_extra_w);
            const float pn = d_psqt_side(s_nb, s_ns, cnt, s_nt, ntc, tid, psqt_shared_w,
                                         psqt_bucket_w, psqt_extra_w);
            psqt_out[b * kE + tid] = 0.5f * (ps - pn);
        }
    } else {
        if (tid == 0) {
            const std::size_t s_idx = stacks[b];
            const float ps = d_psqt_side(s_sb, s_ss, cnt, s_st, stc, s_idx, psqt_shared_w,
                                         psqt_bucket_w, psqt_extra_w);
            const float pn = d_psqt_side(s_nb, s_ns, cnt, s_nt, ntc, s_idx, psqt_shared_w,
                                         psqt_bucket_w, psqt_extra_w);
            psqt_out[b] = 0.5f * (ps - pn);
        }
    }
}

// Fused MLP forward + BCE loss + MLP backward per position (1 warp = 32 threads per position).
// Used when the router is off: the stack is selected by feats.stack.
__global__ void k_mlp_forward_backward(
    const float* __restrict__ u_all, const float* __restrict__ psqt_all,
    const std::uint8_t* __restrict__ stacks, const float* __restrict__ targets,
    const float* __restrict__ w1_all, const float* __restrict__ b1_all,
    const float* __restrict__ w2_all, const float* __restrict__ b2_all,
    const float* __restrict__ w3_all, const float* __restrict__ b3_all,
    float* __restrict__ gw1_all, float* __restrict__ gb1_all, float* __restrict__ gw2_all,
    float* __restrict__ gb2_all, float* __restrict__ gw3_all, float* __restrict__ gb3_all,
    float* __restrict__ d_u_all, float* __restrict__ d_score_out, float* __restrict__ loss_sum,
    float inv_batch, bool use_qat) {
    const std::size_t b = blockIdx.x;
    const unsigned lane = threadIdx.x;  // 0..31
    const std::size_t s_idx = stacks[b];

    const float* u = u_all + b * nnue::kActDim;
    float* d_u = d_u_all + b * nnue::kActDim;

    const float* w1 = w1_all + s_idx * kStackW1Size;
    const float* b1 = b1_all + s_idx * nnue::kL1Dim;
    const float* w2 = w2_all + s_idx * kStackW2Size;
    const float* b2 = b2_all + s_idx * nnue::kL2Dim;
    const float* w3 = w3_all + s_idx * nnue::kL2Dim;
    const float b3 = b3_all[s_idx];

    float* gw1 = gw1_all + s_idx * kStackW1Size;
    float* gb1 = gb1_all + s_idx * nnue::kL1Dim;
    float* gw2 = gw2_all + s_idx * kStackW2Size;
    float* gb2 = gb2_all + s_idx * nnue::kL2Dim;
    float* gw3 = gw3_all + s_idx * nnue::kL2Dim;
    float* gb3 = gb3_all + s_idx;

    __shared__ float s_z1[nnue::kL1Dim];
    __shared__ float s_h1[nnue::kL1Dim];
    __shared__ float s_z2[nnue::kL2Dim];
    __shared__ float s_h2[nnue::kL2Dim];
    __shared__ float s_dz1[nnue::kL1Dim];
    __shared__ float s_dz2[nnue::kL2Dim];
    __shared__ float s_dscore;

    // Layer 1 forward: 16 rows, each reduced across the 32 warp lanes.
    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        const float* row = w1 + j * nnue::kActDim;
        float partial = 0.0f;
        for (std::size_t i = lane; i < nnue::kActDim; i += 32) {
            partial += u[i] * d_fq_weight(row[i], use_qat);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_down_sync(0xffffffffU, partial, offset);
        }
        if (lane == 0) {
            const float z = b1[j] + partial;
            s_z1[j] = z;
            s_h1[j] = d_fq_act(z, use_qat);
        }
    }
    __syncwarp();

    // Layer 2 forward: 32 outputs, 1 per warp lane!
    {
        const float* row = w2 + lane * nnue::kL1Dim;
        float sum = b2[lane];
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            sum += s_h1[j] * d_fq_weight(row[j], use_qat);
        }
        s_z2[lane] = sum;
        s_h2[lane] = d_fq_act(sum, use_qat);
    }
    __syncwarp();

    // Layer 3 forward: 32 elements -> warp reduction.
    float l3_term = s_h2[lane] * d_fq_weight(w3[lane], use_qat);
    for (int offset = 16; offset > 0; offset >>= 1) {
        l3_term += __shfl_down_sync(0xffffffffU, l3_term, offset);
    }

    if (lane == 0) {
        const float score = b3 + l3_term + psqt_all[b];
        const float target = targets[b];
        atomicAdd(loss_sum, d_bce_loss(score, target) * inv_batch);
        const float d_score = (d_sigmoid(score) - target) * inv_batch;
        s_dscore = d_score;
        d_score_out[b] = d_score;
        atomicAdd(gb3, d_score);
    }
    __syncwarp();

    const float d_score = s_dscore;

    // Layer 3 & Layer 2 backward (1 lane per k in 0..31).
    atomicAdd(gw3 + lane, d_score * s_h2[lane]);
    const float d_h2 = d_score * d_fq_weight(w3[lane], use_qat);
    const float d_z2 = (s_z2[lane] > 0.0f && s_z2[lane] < 1.0f) ? d_h2 : 0.0f;
    s_dz2[lane] = d_z2;
    atomicAdd(gb2 + lane, d_z2);
    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        atomicAdd(gw2 + lane * nnue::kL1Dim + j, d_z2 * s_h1[j]);
    }
    __syncwarp();

    // Compute d_z1[j] for j in 0..15 (lanes 0..15).
    if (lane < nnue::kL1Dim) {
        float dh1 = 0.0f;
        for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
            dh1 += s_dz2[k] * d_fq_weight(w2[k * nnue::kL1Dim + lane], use_qat);
        }
        const float dz1 = (s_z1[lane] > 0.0f && s_z1[lane] < 1.0f) ? dh1 : 0.0f;
        s_dz1[lane] = dz1;
        atomicAdd(gb1 + lane, dz1);
    }
    __syncwarp();

    // Layer 1 backward: d_u and gw1.
    for (std::size_t i = lane; i < nnue::kActDim; i += 32) {
        const float ui = u[i];
        float du = 0.0f;
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            const float dz1 = s_dz1[j];
            if (dz1 != 0.0f) {
                atomicAdd(gw1 + j * nnue::kActDim + i, dz1 * ui);
                du += dz1 * d_fq_weight(w1[j * nnue::kActDim + i], use_qat);
            }
        }
        d_u[i] = du;
    }
}

// Technique: learned mixture-of-experts router (soft gating over all stacks), public engine
// descriptions. Forward pass, one block per position, one warp per expert (8 warps).
// Warp e evaluates stack e on the activation u, plus the router logit
// l_e = fq(router_w[e]) . u + router_b[e]. Thread 0 then takes the temperature softmax,
// mixes out = sum_e p_e * y_e (y_e = stack_e(u) + psqt_e), adds the BCE loss, and publishes the
// batch statistics the load-balance term needs (P_e = mean p_e, f_e = fraction with argmax e).
__global__ void __launch_bounds__(kRouterThreads) k_router_forward(
    const float* __restrict__ u_all, const float* __restrict__ psqt_all,
    const float* __restrict__ targets, const float* __restrict__ w1_all,
    const float* __restrict__ b1_all, const float* __restrict__ w2_all,
    const float* __restrict__ b2_all, const float* __restrict__ w3_all,
    const float* __restrict__ b3_all, const float* __restrict__ router_w,
    const float* __restrict__ router_b, float* __restrict__ z1_out, float* __restrict__ z2_out,
    float* __restrict__ y_out, float* __restrict__ p_out, float* __restrict__ dout_out,
    float* __restrict__ loss_sum, float* __restrict__ stats, float inv_batch, float temp,
    bool use_qat) {
    const std::size_t b = blockIdx.x;
    const unsigned e = threadIdx.x >> 5U;     // expert = warp index
    const unsigned lane = threadIdx.x & 31U;  // lane within the warp

    const float* u = u_all + b * nnue::kActDim;
    const float* w1 = w1_all + e * kStackW1Size;
    const float* b1 = b1_all + e * nnue::kL1Dim;
    const float* w2 = w2_all + e * kStackW2Size;
    const float* b2 = b2_all + e * nnue::kL2Dim;
    const float* w3 = w3_all + e * nnue::kL2Dim;
    const float b3 = b3_all[e];
    const float* rw = router_w + e * nnue::kActDim;

    __shared__ float s_h1[kE][nnue::kL1Dim];
    __shared__ float s_y[kE];
    __shared__ float s_logit[kE];

    float* z1_dst = z1_out + (b * kE + e) * nnue::kL1Dim;
    float* z2_dst = z2_out + (b * kE + e) * nnue::kL2Dim;

    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        const float* row = w1 + j * nnue::kActDim;
        float partial = 0.0f;
        for (std::size_t i = lane; i < nnue::kActDim; i += 32) {
            partial += u[i] * d_fq_weight(row[i], use_qat);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_down_sync(0xffffffffU, partial, offset);
        }
        if (lane == 0) {
            const float z = b1[j] + partial;
            z1_dst[j] = z;
            s_h1[e][j] = d_fq_act(z, use_qat);
        }
    }
    __syncwarp();

    float h2;
    {
        const float* row = w2 + lane * nnue::kL1Dim;
        float sum = b2[lane];
        for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
            sum += s_h1[e][j] * d_fq_weight(row[j], use_qat);
        }
        z2_dst[lane] = sum;
        h2 = d_fq_act(sum, use_qat);
    }

    float l3_term = h2 * d_fq_weight(w3[lane], use_qat);
    for (int offset = 16; offset > 0; offset >>= 1) {
        l3_term += __shfl_down_sync(0xffffffffU, l3_term, offset);
    }

    float rpart = 0.0f;
    for (std::size_t i = lane; i < nnue::kActDim; i += 32) {
        rpart += u[i] * d_fq_weight(rw[i], use_qat);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        rpart += __shfl_down_sync(0xffffffffU, rpart, offset);
    }

    if (lane == 0) {
        const float y = b3 + l3_term + psqt_all[b * kE + e];
        s_y[e] = y;
        s_logit[e] = router_b[e] + rpart;
        y_out[b * kE + e] = y;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float z[kE];
        float zmax = -3.0e38f;
        for (std::size_t k = 0; k < kE; ++k) {
            z[k] = s_logit[k] / temp;
            zmax = fmaxf(zmax, z[k]);
        }
        float denom = 0.0f;
        for (std::size_t k = 0; k < kE; ++k) {
            z[k] = expf(z[k] - zmax);
            denom += z[k];
        }
        float out = 0.0f;
        std::size_t best = 0;
        float best_p = -1.0f;
        for (std::size_t k = 0; k < kE; ++k) {
            const float p = z[k] / denom;
            p_out[b * kE + k] = p;
            out += p * s_y[k];
            atomicAdd(stats + k, p * inv_batch);
            if (p > best_p) {
                best_p = p;
                best = k;
            }
        }
        atomicAdd(stats + kE + best, inv_batch);
        const float target = targets[b];
        atomicAdd(loss_sum, d_bce_loss(out, target) * inv_batch);
        dout_out[b] = (d_sigmoid(out) - target) * inv_batch;
    }
}

// Router backward, one block per position, one warp per expert. Uses the batch statistics from
// k_router_forward (f_e is a constant of the aux term). Writes d_u, per-expert d_score (for the
// PSQT scatter), the stack-layer gradients (atomics), and the per-sample d_z1 / d_logit rows that
// the batch GEMM turns into the w1 and router_w gradients.
__global__ void __launch_bounds__(kRouterThreads) k_router_backward(
    const float* __restrict__ u_all, const float* __restrict__ z1_in,
    const float* __restrict__ z2_in, const float* __restrict__ y_in,
    const float* __restrict__ p_in, const float* __restrict__ dout_in,
    const float* __restrict__ stats, const float* __restrict__ w1_all,
    const float* __restrict__ w2_all, const float* __restrict__ w3_all,
    const float* __restrict__ router_w, float* __restrict__ gb1_all,
    float* __restrict__ gw2_all, float* __restrict__ gb2_all, float* __restrict__ gw3_all,
    float* __restrict__ gb3_all, float* __restrict__ g_router_b, float* __restrict__ d_u_all,
    float* __restrict__ d_score_out, float* __restrict__ d_dz1_out, float* __restrict__ d_dl_out,
    float inv_batch, float temp, float aux_weight, bool use_qat) {
    const std::size_t b = blockIdx.x;
    const unsigned e = threadIdx.x >> 5U;
    const unsigned lane = threadIdx.x & 31U;

    __shared__ float s_h1[kE][nnue::kL1Dim];
    __shared__ float s_z1[kE][nnue::kL1Dim];
    __shared__ float s_dz1[kE][nnue::kL1Dim];
    __shared__ float s_dz2[kE][nnue::kL2Dim];
    __shared__ float s_dl[kE];
    __shared__ float s_dsc[kE];

    // Gate gradient: out = sum p_k y_k, p = softmax(l / T), aux = w * E * sum f_k * P_k.
    if (threadIdx.x == 0) {
        const float d_out = dout_in[b];
        float g[kE];
        float dot = 0.0f;
        for (std::size_t k = 0; k < kE; ++k) {
            const float p = p_in[b * kE + k];
            const float f = stats[kE + k];
            g[k] = d_out * y_in[b * kE + k] + aux_weight * static_cast<float>(kE) * f * inv_batch;
            dot += p * g[k];
        }
        for (std::size_t k = 0; k < kE; ++k) {
            const float p = p_in[b * kE + k];
            s_dl[k] = p * (g[k] - dot) / temp;
            s_dsc[k] = d_out * p;
            d_score_out[b * kE + k] = s_dsc[k];
            d_dl_out[b * kE + k] = s_dl[k];
            atomicAdd(g_router_b + k, s_dl[k]);
        }
    }
    __syncthreads();

    const float* w2 = w2_all + e * kStackW2Size;
    const float* w3 = w3_all + e * nnue::kL2Dim;
    float* gb1 = gb1_all + e * nnue::kL1Dim;
    float* gw2 = gw2_all + e * kStackW2Size;
    float* gb2 = gb2_all + e * nnue::kL2Dim;
    float* gw3 = gw3_all + e * nnue::kL2Dim;
    const float d_score = s_dsc[e];

    if (lane < nnue::kL1Dim) {
        const float z = z1_in[(b * kE + e) * nnue::kL1Dim + lane];
        s_z1[e][lane] = z;
        s_h1[e][lane] = d_fq_act(z, use_qat);
    }
    __syncwarp();

    const float z2 = z2_in[(b * kE + e) * nnue::kL2Dim + lane];
    const float h2 = d_fq_act(z2, use_qat);
    if (lane == 0) atomicAdd(gb3_all + e, d_score);
    atomicAdd(gw3 + lane, d_score * h2);
    const float d_h2 = d_score * d_fq_weight(w3[lane], use_qat);
    const float d_z2 = (z2 > 0.0f && z2 < 1.0f) ? d_h2 : 0.0f;
    s_dz2[e][lane] = d_z2;
    atomicAdd(gb2 + lane, d_z2);
    for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
        atomicAdd(gw2 + lane * nnue::kL1Dim + j, d_z2 * s_h1[e][j]);
    }
    __syncwarp();

    if (lane < nnue::kL1Dim) {
        float dh1 = 0.0f;
        for (std::size_t k = 0; k < nnue::kL2Dim; ++k) {
            dh1 += s_dz2[e][k] * d_fq_weight(w2[k * nnue::kL1Dim + lane], use_qat);
        }
        const float z1v = s_z1[e][lane];
        const float dz1 = (z1v > 0.0f && z1v < 1.0f) ? dh1 : 0.0f;
        s_dz1[e][lane] = dz1;
        atomicAdd(gb1 + lane, dz1);
        d_dz1_out[(b * kE + e) * nnue::kL1Dim + lane] = dz1;
    }
    __syncthreads();

    // d_u = sum_e [ W1_e^T dz1_e + router_w[e] * dl_e ], threads stride the activation index.
    float* d_u = d_u_all + b * nnue::kActDim;
    for (std::size_t i = threadIdx.x; i < nnue::kActDim; i += kRouterThreads) {
        float du = 0.0f;
        for (std::size_t k = 0; k < kE; ++k) {
            const float* w1 = w1_all + k * kStackW1Size;
            for (std::size_t j = 0; j < nnue::kL1Dim; ++j) {
                const float dz1 = s_dz1[k][j];
                if (dz1 != 0.0f) du += dz1 * d_fq_weight(w1[j * nnue::kActDim + i], use_qat);
            }
            du += s_dl[k] * d_fq_weight(router_w[k * nnue::kActDim + i], use_qat);
        }
        d_u[i] = du;
    }
}

// Batch GEMM for weight gradients: C[m][i] += sum_b A[b][m] * U[b][i], m < M, i < N (N % 64 == 0).
// Used for the stack w1 gradient (A = per-sample d_z1 of all experts) and the router weight
// gradient (A = per-sample d_logit). Tile 16 (m) x 64 (i), 256 threads, 4 outputs per thread.
__global__ void __launch_bounds__(256) k_batch_outer_gemm(const float* __restrict__ A,
                                                          std::size_t lda, std::size_t M,
                                                          const float* __restrict__ U,
                                                          std::size_t N, std::size_t n,
                                                          float* __restrict__ C) {
    __shared__ float sA[32][16];
    __shared__ float sB[32][64];
    const std::size_t m0 = static_cast<std::size_t>(blockIdx.y) * 16U;
    const std::size_t i0 = static_cast<std::size_t>(blockIdx.x) * 64U;
    const unsigned tid = threadIdx.x;
    const unsigned tm = tid >> 4U;
    const unsigned ti = (tid & 15U) * 4U;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (std::size_t b0 = 0; b0 < n; b0 += 32) {
        for (unsigned idx = tid; idx < 32U * 16U; idx += 256U) {
            const unsigned bb = idx >> 4U;
            const unsigned mm = idx & 15U;
            const std::size_t gb = b0 + bb;
            sA[bb][mm] = (gb < n && m0 + mm < M) ? A[gb * lda + m0 + mm] : 0.0f;
        }
        for (unsigned idx = tid; idx < 32U * 64U; idx += 256U) {
            const unsigned bb = idx >> 6U;
            const unsigned ii = idx & 63U;
            const std::size_t gb = b0 + bb;
            sB[bb][ii] = (gb < n) ? U[gb * N + i0 + ii] : 0.0f;
        }
        __syncthreads();
        for (unsigned bb = 0; bb < 32U; ++bb) {
            const float a = sA[bb][tm];
            acc[0] += a * sB[bb][ti];
            acc[1] += a * sB[bb][ti + 1];
            acc[2] += a * sB[bb][ti + 2];
            acc[3] += a * sB[bb][ti + 3];
        }
        __syncthreads();
    }
    if (m0 + tm < M) {
        float* dst = C + (m0 + tm) * N + i0 + ti;
        dst[0] += acc[0];
        dst[1] += acc[1];
        dst[2] += acc[2];
        dst[3] += acc[3];
    }
}

// Technique: sparse scatter-add CUDA backward kernel for the feature transformer and PSQT.
// Extra rows (optional) receive the gradient of the perspective's accumulator directly.
__global__ void k_ft_backward_scatter(
    const std::uint16_t* __restrict__ stm_bucket, const std::uint16_t* __restrict__ stm_shared,
    const std::uint16_t* __restrict__ nstm_bucket, const std::uint16_t* __restrict__ nstm_shared,
    const std::uint16_t* __restrict__ stm_extra, const std::uint16_t* __restrict__ nstm_extra,
    const std::uint16_t* __restrict__ stm_tc, const std::uint16_t* __restrict__ nstm_tc,
    const std::uint8_t* __restrict__ counts, const std::uint8_t* __restrict__ stacks,
    const float* __restrict__ ft_stm_all, const float* __restrict__ ft_nstm_all,
    const float* __restrict__ d_u_all, const float* __restrict__ d_score_all,
    float* __restrict__ g_ft_shared, float* __restrict__ g_ft_bucket, float* __restrict__ g_ft_bias,
    float* __restrict__ g_ft_extra, float* __restrict__ g_psqt_shared,
    float* __restrict__ g_psqt_bucket, float* __restrict__ g_psqt_extra,
    std::uint8_t* __restrict__ touched_shared, std::uint8_t* __restrict__ touched_bucket,
    std::uint8_t* __restrict__ touched_extra) {
    const std::size_t b = blockIdx.x;
    const std::size_t tid = threadIdx.x;  // 0..255
    const std::size_t cnt = counts[b];
    const std::size_t base = b * 32U;

    __shared__ std::uint16_t s_sb[32];
    __shared__ std::uint16_t s_ss[32];
    __shared__ std::uint16_t s_nb[32];
    __shared__ std::uint16_t s_ns[32];
    __shared__ std::uint16_t s_st[kMaxExtraPerSide];
    __shared__ std::uint16_t s_nt[kMaxExtraPerSide];

    std::size_t stc = 0;
    std::size_t ntc = 0;
    if constexpr (kUseExtra) {
        stc = min(static_cast<std::size_t>(stm_tc[b]), kMaxExtraPerSide);
        ntc = min(static_cast<std::size_t>(nstm_tc[b]), kMaxExtraPerSide);
        for (std::size_t j = tid; j < stc; j += kFtThreads) {
            s_st[j] = stm_extra[b * kMaxExtraPerSide + j];
            touched_extra[s_st[j]] = 1;
        }
        for (std::size_t j = tid; j < ntc; j += kFtThreads) {
            s_nt[j] = nstm_extra[b * kMaxExtraPerSide + j];
            touched_extra[s_nt[j]] = 1;
        }
    }
    if (tid < cnt) {
        s_sb[tid] = stm_bucket[base + tid];
        s_ss[tid] = stm_shared[base + tid];
        s_nb[tid] = nstm_bucket[base + tid];
        s_ns[tid] = nstm_shared[base + tid];
        touched_bucket[s_sb[tid]] = 1;
        touched_shared[s_ss[tid]] = 1;
        touched_bucket[s_nb[tid]] = 1;
        touched_shared[s_ns[tid]] = 1;
    }
    __syncthreads();

    const float* ft_stm = ft_stm_all + b * nnue::kFtDim;
    const float* ft_nstm = ft_nstm_all + b * nnue::kFtDim;
    const float* d_u = d_u_all + b * nnue::kActDim;

    for (std::size_t i0 = tid; i0 < nnue::kHalfFtDim; i0 += kFtThreads) {
        const std::size_t i1 = i0 + nnue::kHalfFtDim;

        const float st0 = ft_stm[i0];
        const float st1 = ft_stm[i1];
        const float cs0 = fminf(fmaxf(st0, 0.0f), 1.0f);
        const float cs1 = fminf(fmaxf(st1, 0.0f), 1.0f);
        const float ds = d_u[i0];
        const float d_st0 = (st0 > 0.0f && st0 < 1.0f) ? (ds * cs1) : 0.0f;
        const float d_st1 = (st1 > 0.0f && st1 < 1.0f) ? (ds * cs0) : 0.0f;

        const float ns0 = ft_nstm[i0];
        const float ns1 = ft_nstm[i1];
        const float cn0 = fminf(fmaxf(ns0, 0.0f), 1.0f);
        const float cn1 = fminf(fmaxf(ns1, 0.0f), 1.0f);
        const float dn = d_u[i1];
        const float d_ns0 = (ns0 > 0.0f && ns0 < 1.0f) ? (dn * cn1) : 0.0f;
        const float d_ns1 = (ns1 > 0.0f && ns1 < 1.0f) ? (dn * cn0) : 0.0f;

        atomicAdd(g_ft_bias + i0, d_st0 + d_ns0);
        atomicAdd(g_ft_bias + i1, d_st1 + d_ns1);

        for (std::size_t f = 0; f < cnt; ++f) {
            const std::size_t sb_off = static_cast<std::size_t>(s_sb[f]) * nnue::kFtDim;
            const std::size_t ss_off = static_cast<std::size_t>(s_ss[f]) * nnue::kFtDim;
            const std::size_t nb_off = static_cast<std::size_t>(s_nb[f]) * nnue::kFtDim;
            const std::size_t ns_off = static_cast<std::size_t>(s_ns[f]) * nnue::kFtDim;

            if (d_st0 != 0.0f) {
                atomicAdd(g_ft_bucket + sb_off + i0, d_st0);
                atomicAdd(g_ft_shared + ss_off + i0, d_st0);
            }
            if (d_st1 != 0.0f) {
                atomicAdd(g_ft_bucket + sb_off + i1, d_st1);
                atomicAdd(g_ft_shared + ss_off + i1, d_st1);
            }
            if (d_ns0 != 0.0f) {
                atomicAdd(g_ft_bucket + nb_off + i0, d_ns0);
                atomicAdd(g_ft_shared + ns_off + i0, d_ns0);
            }
            if (d_ns1 != 0.0f) {
                atomicAdd(g_ft_bucket + nb_off + i1, d_ns1);
                atomicAdd(g_ft_shared + ns_off + i1, d_ns1);
            }
        }

        if constexpr (kUseExtra) {
            for (std::size_t t = 0; t < stc; ++t) {
                const std::size_t off = static_cast<std::size_t>(s_st[t]) * nnue::kFtDim;
                if (d_st0 != 0.0f && d_extra_row_has(s_st[t], i0)) atomicAdd(g_ft_extra + off + i0, d_st0);
                if (d_st1 != 0.0f && d_extra_row_has(s_st[t], i1)) atomicAdd(g_ft_extra + off + i1, d_st1);
            }
            for (std::size_t t = 0; t < ntc; ++t) {
                const std::size_t off = static_cast<std::size_t>(s_nt[t]) * nnue::kFtDim;
                if (d_ns0 != 0.0f && d_extra_row_has(s_nt[t], i0)) atomicAdd(g_ft_extra + off + i0, d_ns0);
                if (d_ns1 != 0.0f && d_extra_row_has(s_nt[t], i1)) atomicAdd(g_ft_extra + off + i1, d_ns1);
            }
        }
    }

    // PSQT scatter: the selected stack, or every expert when the router mixes them all.
    if constexpr (kUseRouter) {
        for (std::size_t e = 0; e < kE; ++e) {
            const float d_ps = 0.5f * d_score_all[b * kE + e];
            const float d_pn = -d_ps;
            if (tid < cnt) {
                atomicAdd(g_psqt_bucket + static_cast<std::size_t>(s_sb[tid]) * nnue::kNumStacks + e, d_ps);
                atomicAdd(g_psqt_shared + static_cast<std::size_t>(s_ss[tid]) * nnue::kNumStacks + e, d_ps);
                atomicAdd(g_psqt_bucket + static_cast<std::size_t>(s_nb[tid]) * nnue::kNumStacks + e, d_pn);
                atomicAdd(g_psqt_shared + static_cast<std::size_t>(s_ns[tid]) * nnue::kNumStacks + e, d_pn);
            }
            if constexpr (kUseExtra) {
                for (std::size_t t = tid; t < stc; t += kFtThreads) {
                    atomicAdd(g_psqt_extra + static_cast<std::size_t>(s_st[t]) * nnue::kNumStacks + e, d_ps);
                }
                for (std::size_t t = tid; t < ntc; t += kFtThreads) {
                    atomicAdd(g_psqt_extra + static_cast<std::size_t>(s_nt[t]) * nnue::kNumStacks + e, d_pn);
                }
            }
        }
    } else {
        const std::size_t s_idx = stacks[b];
        const float d_ps = 0.5f * d_score_all[b];
        const float d_pn = -d_ps;
        if (tid < cnt) {
            atomicAdd(g_psqt_bucket + static_cast<std::size_t>(s_sb[tid]) * nnue::kNumStacks + s_idx, d_ps);
            atomicAdd(g_psqt_shared + static_cast<std::size_t>(s_ss[tid]) * nnue::kNumStacks + s_idx, d_ps);
            atomicAdd(g_psqt_bucket + static_cast<std::size_t>(s_nb[tid]) * nnue::kNumStacks + s_idx, d_pn);
            atomicAdd(g_psqt_shared + static_cast<std::size_t>(s_ns[tid]) * nnue::kNumStacks + s_idx, d_pn);
        }
        if constexpr (kUseExtra) {
            for (std::size_t t = tid; t < stc; t += kFtThreads) {
                atomicAdd(g_psqt_extra + static_cast<std::size_t>(s_st[t]) * nnue::kNumStacks + s_idx, d_ps);
            }
            for (std::size_t t = tid; t < ntc; t += kFtThreads) {
                atomicAdd(g_psqt_extra + static_cast<std::size_t>(s_nt[t]) * nnue::kNumStacks + s_idx, d_pn);
            }
        }
    }
}

__global__ void k_adamw_sparse_rows(float* __restrict__ w, float* __restrict__ m,
                                    float* __restrict__ v, float* __restrict__ g,
                                    const std::uint8_t* __restrict__ touched, std::size_t num_rows,
                                    std::size_t row_width, float lr, float wd, float beta1,
                                    float beta2, float eps, float inv_bc1, float inv_bc2,
                                    float clamp_limit) {
    const std::size_t row = blockIdx.x;
    if (row >= num_rows || !touched[row]) return;
    for (std::size_t col = threadIdx.x; col < row_width; col += blockDim.x) {
        const std::size_t idx = row * row_width + col;
        const float grad = g[idx];
        g[idx] = 0.0f;
        const float mi = beta1 * m[idx] + (1.0f - beta1) * grad;
        const float vi = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
        m[idx] = mi;
        v[idx] = vi;
        float wi = w[idx] - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * w[idx]);
        if (clamp_limit > 0.0f) wi = fminf(fmaxf(wi, -clamp_limit), clamp_limit);
        w[idx] = wi;
    }
}

__global__ void k_adamw_dense(float* __restrict__ w, float* __restrict__ m, float* __restrict__ v,
                              float* __restrict__ g, std::size_t count, float lr, float wd,
                              float beta1, float beta2, float eps, float inv_bc1, float inv_bc2,
                              float clamp_limit) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float grad = g[idx];
    g[idx] = 0.0f;
    const float mi = beta1 * m[idx] + (1.0f - beta1) * grad;
    const float vi = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mi;
    v[idx] = vi;
    float wi = w[idx] - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * w[idx]);
    if (clamp_limit > 0.0f) wi = fminf(fmaxf(wi, -clamp_limit), clamp_limit);
    w[idx] = wi;
}

struct DeviceParamSet {
    float* ft_shared_w = nullptr;
    float* ft_bucket_w = nullptr;
    float* ft_bias = nullptr;
    float* ft_extra_w = nullptr;
    float* psqt_shared_w = nullptr;
    float* psqt_bucket_w = nullptr;
    float* psqt_extra_w = nullptr;
    float* w1 = nullptr;
    float* b1 = nullptr;
    float* w2 = nullptr;
    float* b2 = nullptr;
    float* w3 = nullptr;
    float* b3 = nullptr;
    float* router_w = nullptr;
    float* router_b = nullptr;

    Result<void> allocate() {
        MM_CUDA_CHECK(cudaMalloc(&ft_shared_w, kFtSharedSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&ft_bucket_w, kFtBucketSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&ft_bias, nnue::kFtDim * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&psqt_shared_w, kPsqtSharedSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&psqt_bucket_w, kPsqtBucketSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&w1, nnue::kNumStacks * kStackW1Size * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&b1, nnue::kNumStacks * nnue::kL1Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&w2, nnue::kNumStacks * kStackW2Size * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&b2, nnue::kNumStacks * nnue::kL2Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&w3, nnue::kNumStacks * nnue::kL2Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMalloc(&b3, nnue::kNumStacks * sizeof(float)));
        if (auto r = dalloc(&ft_extra_w, kFtExtraSize); !r) return r;
        if (auto r = dalloc(&psqt_extra_w, kPsqtExtraSize); !r) return r;
        if (auto r = dalloc(&router_w, kRouterWSize); !r) return r;
        if (auto r = dalloc(&router_b, kRouterBSize); !r) return r;
        return zero();
    }

    Result<void> zero() {
        MM_CUDA_CHECK(cudaMemset(ft_shared_w, 0, kFtSharedSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(ft_bucket_w, 0, kFtBucketSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(ft_bias, 0, nnue::kFtDim * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(psqt_shared_w, 0, kPsqtSharedSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(psqt_bucket_w, 0, kPsqtBucketSize * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(w1, 0, nnue::kNumStacks * kStackW1Size * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(b1, 0, nnue::kNumStacks * nnue::kL1Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(w2, 0, nnue::kNumStacks * kStackW2Size * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(b2, 0, nnue::kNumStacks * nnue::kL2Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(w3, 0, nnue::kNumStacks * nnue::kL2Dim * sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(b3, 0, nnue::kNumStacks * sizeof(float)));
        if (auto r = dzero(ft_extra_w, kFtExtraSize); !r) return r;
        if (auto r = dzero(psqt_extra_w, kPsqtExtraSize); !r) return r;
        if (auto r = dzero(router_w, kRouterWSize); !r) return r;
        if (auto r = dzero(router_b, kRouterBSize); !r) return r;
        return Result<void>::ok();
    }

    void free_all() {
        cudaFree(ft_shared_w);
        cudaFree(ft_bucket_w);
        cudaFree(ft_bias);
        cudaFree(ft_extra_w);
        cudaFree(psqt_shared_w);
        cudaFree(psqt_bucket_w);
        cudaFree(psqt_extra_w);
        cudaFree(w1);
        cudaFree(b1);
        cudaFree(w2);
        cudaFree(b2);
        cudaFree(w3);
        cudaFree(b3);
        cudaFree(router_w);
        cudaFree(router_b);
    }

    Result<void> upload(const TrainerParams& src) {
        MM_CUDA_CHECK(cudaMemcpy(ft_shared_w, src.ft_shared_w.data(), kFtSharedSize * sizeof(float),
                                 cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(ft_bucket_w, src.ft_bucket_w.data(), kFtBucketSize * sizeof(float),
                                 cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(ft_bias, src.ft_bias.data(), nnue::kFtDim * sizeof(float),
                                 cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(psqt_shared_w, src.psqt_shared_w.data(),
                                 kPsqtSharedSize * sizeof(float), cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(psqt_bucket_w, src.psqt_bucket_w.data(),
                                 kPsqtBucketSize * sizeof(float), cudaMemcpyHostToDevice));
        if constexpr (kUseExtra) {
            if (src.ft_extra_w.size() != kFtExtraSize ||
                src.psqt_extra_w.size() != kPsqtExtraSize) {
                return Result<void>::fail("extra parameter size mismatch on upload");
            }
            MM_CUDA_CHECK(cudaMemcpy(ft_extra_w, src.ft_extra_w.data(),
                                     kFtExtraSize * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(psqt_extra_w, src.psqt_extra_w.data(),
                                     kPsqtExtraSize * sizeof(float), cudaMemcpyHostToDevice));
        }
        if constexpr (kUseRouter) {
            if (src.router_w.size() != kRouterWSize) {
                return Result<void>::fail("router parameter size mismatch on upload");
            }
            MM_CUDA_CHECK(cudaMemcpy(router_w, src.router_w.data(), kRouterWSize * sizeof(float),
                                     cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(router_b, src.router_b.data(), kRouterBSize * sizeof(float),
                                     cudaMemcpyHostToDevice));
        }
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            MM_CUDA_CHECK(cudaMemcpy(w1 + s * kStackW1Size, src.stacks[s].w1.data(),
                                     kStackW1Size * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(b1 + s * nnue::kL1Dim, src.stacks[s].b1.data(),
                                     nnue::kL1Dim * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(w2 + s * kStackW2Size, src.stacks[s].w2.data(),
                                     kStackW2Size * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(b2 + s * nnue::kL2Dim, src.stacks[s].b2.data(),
                                     nnue::kL2Dim * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(w3 + s * nnue::kL2Dim, src.stacks[s].w3.data(),
                                     nnue::kL2Dim * sizeof(float), cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(
                cudaMemcpy(b3 + s, &src.stacks[s].b3, sizeof(float), cudaMemcpyHostToDevice));
        }
        return Result<void>::ok();
    }

    Result<void> download(TrainerParams& dst) const {
        MM_CUDA_CHECK(cudaMemcpy(dst.ft_shared_w.data(), ft_shared_w, kFtSharedSize * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        MM_CUDA_CHECK(cudaMemcpy(dst.ft_bucket_w.data(), ft_bucket_w, kFtBucketSize * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        MM_CUDA_CHECK(cudaMemcpy(dst.ft_bias.data(), ft_bias, nnue::kFtDim * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        MM_CUDA_CHECK(cudaMemcpy(dst.psqt_shared_w.data(), psqt_shared_w,
                                 kPsqtSharedSize * sizeof(float), cudaMemcpyDeviceToHost));
        MM_CUDA_CHECK(cudaMemcpy(dst.psqt_bucket_w.data(), psqt_bucket_w,
                                 kPsqtBucketSize * sizeof(float), cudaMemcpyDeviceToHost));
        if constexpr (kUseExtra) {
            if (dst.ft_extra_w.size() != kFtExtraSize ||
                dst.psqt_extra_w.size() != kPsqtExtraSize) {
                return Result<void>::fail("extra parameter size mismatch on download");
            }
            MM_CUDA_CHECK(cudaMemcpy(dst.ft_extra_w.data(), ft_extra_w,
                                     kFtExtraSize * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.psqt_extra_w.data(), psqt_extra_w,
                                     kPsqtExtraSize * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if constexpr (kUseRouter) {
            if (dst.router_w.size() != kRouterWSize) {
                return Result<void>::fail("router parameter size mismatch on download");
            }
            MM_CUDA_CHECK(cudaMemcpy(dst.router_w.data(), router_w, kRouterWSize * sizeof(float),
                                     cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.router_b.data(), router_b, kRouterBSize * sizeof(float),
                                     cudaMemcpyDeviceToHost));
        }
        for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
            MM_CUDA_CHECK(cudaMemcpy(dst.stacks[s].w1.data(), w1 + s * kStackW1Size,
                                     kStackW1Size * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.stacks[s].b1.data(), b1 + s * nnue::kL1Dim,
                                     nnue::kL1Dim * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.stacks[s].w2.data(), w2 + s * kStackW2Size,
                                     kStackW2Size * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.stacks[s].b2.data(), b2 + s * nnue::kL2Dim,
                                     nnue::kL2Dim * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(cudaMemcpy(dst.stacks[s].w3.data(), w3 + s * nnue::kL2Dim,
                                     nnue::kL2Dim * sizeof(float), cudaMemcpyDeviceToHost));
            MM_CUDA_CHECK(
                cudaMemcpy(&dst.stacks[s].b3, b3 + s, sizeof(float), cudaMemcpyDeviceToHost));
        }
        return Result<void>::ok();
    }
};

}  // namespace

struct CudaTrainer::Impl {
    std::size_t max_batch = 0;
    std::uint64_t step = 0;

    // Router settings (defaults of TrainerConfig); refreshed from the config given to
    // initialize(), forward_backward() or adamw_step().
    float router_aux_weight = 0.01f;
    float router_temp_start = 1.0f;
    float router_temp_end = 0.1f;
    std::uint64_t total_steps = 50000;

    void take_config(const TrainerConfig& c) {
        router_aux_weight = c.router_aux_weight;
        router_temp_start = c.router_temp_start;
        router_temp_end = c.router_temp_end;
        total_steps = c.total_steps;
    }

    DeviceParamSet w;
    DeviceParamSet g;
    DeviceParamSet m;
    DeviceParamSet v;

    std::uint8_t* d_touched_shared = nullptr;
    std::uint8_t* d_touched_bucket = nullptr;
    std::uint8_t* d_touched_extra = nullptr;

    // Pinned host staging buffers for fast async H2D transfers.
    std::uint16_t* h_stm_bucket = nullptr;
    std::uint16_t* h_stm_shared = nullptr;
    std::uint16_t* h_nstm_bucket = nullptr;
    std::uint16_t* h_nstm_shared = nullptr;
    std::uint16_t* h_stm_extra = nullptr;
    std::uint16_t* h_nstm_extra = nullptr;
    std::uint16_t* h_stm_tc = nullptr;
    std::uint16_t* h_nstm_tc = nullptr;
    std::uint8_t* h_counts = nullptr;
    std::uint8_t* h_stacks = nullptr;
    float* h_targets = nullptr;

    // Device batch + intermediate activations.
    std::uint16_t* d_stm_bucket = nullptr;
    std::uint16_t* d_stm_shared = nullptr;
    std::uint16_t* d_nstm_bucket = nullptr;
    std::uint16_t* d_nstm_shared = nullptr;
    std::uint16_t* d_stm_extra = nullptr;
    std::uint16_t* d_nstm_extra = nullptr;
    std::uint16_t* d_stm_tc = nullptr;
    std::uint16_t* d_nstm_tc = nullptr;
    std::uint8_t* d_counts = nullptr;
    std::uint8_t* d_stacks = nullptr;
    float* d_targets = nullptr;

    float* d_ft_stm = nullptr;
    float* d_ft_nstm = nullptr;
    float* d_u = nullptr;
    float* d_d_u = nullptr;
    float* d_psqt = nullptr;
    float* d_d_score = nullptr;
    float* d_loss_sum = nullptr;

    // Router scratch (allocated only when the router is compiled in).
    float* d_r_z1 = nullptr;      // [n][E][16] pre-activations of layer 1
    float* d_r_z2 = nullptr;      // [n][E][32] pre-activations of layer 2
    float* d_r_y = nullptr;       // [n][E] expert outputs (stack + psqt)
    float* d_r_p = nullptr;       // [n][E] gate probabilities
    float* d_r_dout = nullptr;    // [n] dLoss/d(mixed output)
    float* d_r_dz1 = nullptr;     // [n][E*16] layer-1 pre-activation gradients
    float* d_r_dl = nullptr;      // [n][E] gate logit gradients
    float* d_r_stats = nullptr;   // [2E]: P_e then f_e

    ~Impl() {
        w.free_all();
        g.free_all();
        m.free_all();
        v.free_all();
        cudaFree(d_touched_shared);
        cudaFree(d_touched_bucket);
        cudaFree(d_touched_extra);
        cudaFreeHost(h_stm_bucket);
        cudaFreeHost(h_stm_shared);
        cudaFreeHost(h_nstm_bucket);
        cudaFreeHost(h_nstm_shared);
        cudaFreeHost(h_stm_extra);
        cudaFreeHost(h_nstm_extra);
        cudaFreeHost(h_stm_tc);
        cudaFreeHost(h_nstm_tc);
        cudaFreeHost(h_counts);
        cudaFreeHost(h_stacks);
        cudaFreeHost(h_targets);
        cudaFree(d_stm_bucket);
        cudaFree(d_stm_shared);
        cudaFree(d_nstm_bucket);
        cudaFree(d_nstm_shared);
        cudaFree(d_stm_extra);
        cudaFree(d_nstm_extra);
        cudaFree(d_stm_tc);
        cudaFree(d_nstm_tc);
        cudaFree(d_counts);
        cudaFree(d_stacks);
        cudaFree(d_targets);
        cudaFree(d_ft_stm);
        cudaFree(d_ft_nstm);
        cudaFree(d_u);
        cudaFree(d_d_u);
        cudaFree(d_psqt);
        cudaFree(d_d_score);
        cudaFree(d_loss_sum);
        cudaFree(d_r_z1);
        cudaFree(d_r_z2);
        cudaFree(d_r_y);
        cudaFree(d_r_p);
        cudaFree(d_r_dout);
        cudaFree(d_r_dz1);
        cudaFree(d_r_dl);
        cudaFree(d_r_stats);
    }
};

CudaTrainer::CudaTrainer() = default;
CudaTrainer::~CudaTrainer() = default;

Result<void> CudaTrainer::initialize(std::size_t max_batch_size, const TrainerConfig* cfg) {
    impl_ = std::make_unique<Impl>();
    impl_->max_batch = max_batch_size;
    if (cfg != nullptr) impl_->take_config(*cfg);

    if (auto r = impl_->w.allocate(); !r) return r;
    if (auto r = impl_->g.allocate(); !r) return r;
    if (auto r = impl_->m.allocate(); !r) return r;
    if (auto r = impl_->v.allocate(); !r) return r;

    MM_CUDA_CHECK(cudaMalloc(&impl_->d_touched_shared, nnue::kFeaturesPerBucket));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_touched_bucket, nnue::kNumFeatures));
    MM_CUDA_CHECK(cudaMemset(impl_->d_touched_shared, 0, nnue::kFeaturesPerBucket));
    MM_CUDA_CHECK(cudaMemset(impl_->d_touched_bucket, 0, nnue::kNumFeatures));
    if (auto r = dalloc(&impl_->d_touched_extra, kExtraRows); !r) return r;
    if (auto r = dzero(impl_->d_touched_extra, kExtraRows); !r) return r;

    const std::size_t f_elems = max_batch_size * 32U;
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_stm_bucket, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_stm_shared, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_nstm_bucket, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_nstm_shared, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_counts, max_batch_size * sizeof(std::uint8_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_stacks, max_batch_size * sizeof(std::uint8_t)));
    MM_CUDA_CHECK(cudaMallocHost(&impl_->h_targets, max_batch_size * sizeof(float)));
    if constexpr (kUseExtra) {
        const std::size_t t_elems = max_batch_size * kMaxExtraPerSide;
        MM_CUDA_CHECK(cudaMallocHost(&impl_->h_stm_extra, t_elems * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMallocHost(&impl_->h_nstm_extra, t_elems * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMallocHost(&impl_->h_stm_tc, max_batch_size * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMallocHost(&impl_->h_nstm_tc, max_batch_size * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMalloc(&impl_->d_stm_extra, t_elems * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMalloc(&impl_->d_nstm_extra, t_elems * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMalloc(&impl_->d_stm_tc, max_batch_size * sizeof(std::uint16_t)));
        MM_CUDA_CHECK(cudaMalloc(&impl_->d_nstm_tc, max_batch_size * sizeof(std::uint16_t)));
    }

    MM_CUDA_CHECK(cudaMalloc(&impl_->d_stm_bucket, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_stm_shared, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_nstm_bucket, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_nstm_shared, f_elems * sizeof(std::uint16_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_counts, max_batch_size * sizeof(std::uint8_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_stacks, max_batch_size * sizeof(std::uint8_t)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_targets, max_batch_size * sizeof(float)));

    MM_CUDA_CHECK(cudaMalloc(&impl_->d_ft_stm, max_batch_size * nnue::kFtDim * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_ft_nstm, max_batch_size * nnue::kFtDim * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_u, max_batch_size * nnue::kActDim * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_d_u, max_batch_size * nnue::kActDim * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_psqt, max_batch_size * kPerSampleE * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_d_score, max_batch_size * kPerSampleE * sizeof(float)));
    MM_CUDA_CHECK(cudaMalloc(&impl_->d_loss_sum, sizeof(float)));

    if (auto r = dalloc(&impl_->d_r_z1, max_batch_size * kRouterScratchE * nnue::kL1Dim); !r) return r;
    if (auto r = dalloc(&impl_->d_r_z2, max_batch_size * kRouterScratchE * nnue::kL2Dim); !r) return r;
    if (auto r = dalloc(&impl_->d_r_y, max_batch_size * kRouterScratchE); !r) return r;
    if (auto r = dalloc(&impl_->d_r_p, max_batch_size * kRouterScratchE); !r) return r;
    if (auto r = dalloc(&impl_->d_r_dout, kUseRouter ? max_batch_size : 0U); !r) return r;
    if (auto r = dalloc(&impl_->d_r_dz1, max_batch_size * kRouterScratchE * nnue::kL1Dim); !r) return r;
    if (auto r = dalloc(&impl_->d_r_dl, max_batch_size * kRouterScratchE); !r) return r;
    if (auto r = dalloc(&impl_->d_r_stats, kRouterScratchE * 2U); !r) return r;
    return Result<void>::ok();
}

Result<void> CudaTrainer::upload_from_cpu(const CpuTrainer& cpu) {
    impl_->step = cpu.step();
    if (auto r = impl_->w.upload(cpu.params()); !r) return r;
    if (auto r = impl_->m.upload(cpu.adam_m()); !r) return r;
    if (auto r = impl_->v.upload(cpu.adam_v()); !r) return r;
    return impl_->g.zero();
}

Result<void> CudaTrainer::download_to_cpu(CpuTrainer& cpu) const {
    cpu.set_step(impl_->step);
    if (auto r = impl_->w.download(cpu.params()); !r) return r;
    if (auto r = impl_->m.download(cpu.adam_m()); !r) return r;
    if (auto r = impl_->v.download(cpu.adam_v()); !r) return r;
    return Result<void>::ok();
}

// step == 0 means "use the number of AdamW steps taken so far" (the optimizer step), which is what
// the CPU trainer's step() reports; pass an explicit step to override. Only the router uses it.
Result<float> CudaTrainer::forward_backward(const SparseBatch& batch, bool use_qat,
                                            std::uint64_t step, const TrainerConfig* cfg) {
    const std::size_t n = batch.size();
    if (n == 0 || n > impl_->max_batch) {
        return Result<float>::fail("batch size out of initialized CUDA bounds");
    }
    if (cfg != nullptr) impl_->take_config(*cfg);

    for (std::size_t b = 0; b < n; ++b) {
        const auto& f = batch.features[b];
        std::memcpy(impl_->h_stm_bucket + b * 32U, f.stm_bucket.data(), 32 * sizeof(std::uint16_t));
        std::memcpy(impl_->h_stm_shared + b * 32U, f.stm_shared.data(), 32 * sizeof(std::uint16_t));
        std::memcpy(impl_->h_nstm_bucket + b * 32U, f.nstm_bucket.data(),
                    32 * sizeof(std::uint16_t));
        std::memcpy(impl_->h_nstm_shared + b * 32U, f.nstm_shared.data(),
                    32 * sizeof(std::uint16_t));
        impl_->h_counts[b] = f.count;
        impl_->h_stacks[b] = f.stack;
        impl_->h_targets[b] = batch.targets[b];
        if constexpr (kUseExtra) {
            const std::size_t sc = std::min<std::size_t>(f.stm_extra_count, kMaxExtraPerSide);
            const std::size_t nc = std::min<std::size_t>(f.nstm_extra_count, kMaxExtraPerSide);
            std::memcpy(impl_->h_stm_extra + b * kMaxExtraPerSide, f.stm_extra.data(),
                        sc * sizeof(std::uint16_t));
            std::memcpy(impl_->h_nstm_extra + b * kMaxExtraPerSide, f.nstm_extra.data(),
                        nc * sizeof(std::uint16_t));
            impl_->h_stm_tc[b] = static_cast<std::uint16_t>(sc);
            impl_->h_nstm_tc[b] = static_cast<std::uint16_t>(nc);
        }
    }

    auto copy_err = [&]() -> Result<void> {
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_stm_bucket, impl_->h_stm_bucket,
                                 n * 32U * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_stm_shared, impl_->h_stm_shared,
                                 n * 32U * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_nstm_bucket, impl_->h_nstm_bucket,
                                 n * 32U * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_nstm_shared, impl_->h_nstm_shared,
                                 n * 32U * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_counts, impl_->h_counts, n, cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_stacks, impl_->h_stacks, n, cudaMemcpyHostToDevice));
        MM_CUDA_CHECK(cudaMemcpy(impl_->d_targets, impl_->h_targets, n * sizeof(float),
                                 cudaMemcpyHostToDevice));
        if constexpr (kUseExtra) {
            MM_CUDA_CHECK(cudaMemcpy(impl_->d_stm_extra, impl_->h_stm_extra,
                                     n * kMaxExtraPerSide * sizeof(std::uint16_t),
                                     cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(impl_->d_nstm_extra, impl_->h_nstm_extra,
                                     n * kMaxExtraPerSide * sizeof(std::uint16_t),
                                     cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(impl_->d_stm_tc, impl_->h_stm_tc, n * sizeof(std::uint16_t),
                                     cudaMemcpyHostToDevice));
            MM_CUDA_CHECK(cudaMemcpy(impl_->d_nstm_tc, impl_->h_nstm_tc, n * sizeof(std::uint16_t),
                                     cudaMemcpyHostToDevice));
        }
        MM_CUDA_CHECK(cudaMemset(impl_->d_loss_sum, 0, sizeof(float)));
        MM_CUDA_CHECK(cudaMemset(impl_->d_touched_shared, 0, nnue::kFeaturesPerBucket));
        MM_CUDA_CHECK(cudaMemset(impl_->d_touched_bucket, 0, nnue::kNumFeatures));
        if (auto r = dzero(impl_->d_touched_extra, kExtraRows); !r) return r;
        if (auto r = dzero(impl_->d_r_stats, kRouterScratchE * 2U); !r) return r;
        return Result<void>::ok();
    }();
    if (!copy_err) return Result<float>::fail(copy_err.error());

    const auto grid = static_cast<unsigned>(n);
    const float inv_batch = 1.0f / static_cast<float>(n);

    k_ft_forward<<<grid, kFtThreads>>>(
        impl_->d_stm_bucket, impl_->d_stm_shared, impl_->d_nstm_bucket, impl_->d_nstm_shared,
        impl_->d_stm_extra, impl_->d_nstm_extra, impl_->d_stm_tc, impl_->d_nstm_tc,
        impl_->d_counts, impl_->d_stacks, impl_->w.ft_shared_w, impl_->w.ft_bucket_w,
        impl_->w.ft_bias, impl_->w.ft_extra_w, impl_->w.psqt_shared_w, impl_->w.psqt_bucket_w,
        impl_->w.psqt_extra_w, impl_->d_ft_stm, impl_->d_ft_nstm, impl_->d_u, impl_->d_psqt,
        use_qat);

    float aux_weight = 0.0f;
    if constexpr (kUseRouter) {
        // Temperature schedule: linear from start to end over total_steps.
        const std::uint64_t s = step != 0 ? step : impl_->step;
        const double frac = impl_->total_steps > 0
                                ? std::min(1.0, static_cast<double>(s) /
                                                    static_cast<double>(impl_->total_steps))
                                : 1.0;
        const float temp = std::max(
            1e-6f, static_cast<float>(impl_->router_temp_start +
                                      (impl_->router_temp_end - impl_->router_temp_start) * frac));
        aux_weight = impl_->router_aux_weight;

        k_router_forward<<<grid, kRouterThreads>>>(
            impl_->d_u, impl_->d_psqt, impl_->d_targets, impl_->w.w1, impl_->w.b1, impl_->w.w2,
            impl_->w.b2, impl_->w.w3, impl_->w.b3, impl_->w.router_w, impl_->w.router_b,
            impl_->d_r_z1, impl_->d_r_z2, impl_->d_r_y, impl_->d_r_p, impl_->d_r_dout,
            impl_->d_loss_sum, impl_->d_r_stats, inv_batch, temp, use_qat);

        k_router_backward<<<grid, kRouterThreads>>>(
            impl_->d_u, impl_->d_r_z1, impl_->d_r_z2, impl_->d_r_y, impl_->d_r_p,
            impl_->d_r_dout, impl_->d_r_stats, impl_->w.w1, impl_->w.w2, impl_->w.w3,
            impl_->w.router_w, impl_->g.b1, impl_->g.w2, impl_->g.b2, impl_->g.w3, impl_->g.b3,
            impl_->g.router_b, impl_->d_d_u, impl_->d_d_score, impl_->d_r_dz1, impl_->d_r_dl,
            inv_batch, temp, aux_weight, use_qat);

        // gw1[e*16+j][i] += sum_b dz1[b][e*16+j] * u[b][i];  g_router_w[e][i] += sum_b dl[b][e] * u[b][i].
        const dim3 gemm_block(256);
        const dim3 gemm_w1(static_cast<unsigned>(nnue::kActDim / 64U),
                           static_cast<unsigned>((kE * nnue::kL1Dim + 15U) / 16U));
        k_batch_outer_gemm<<<gemm_w1, gemm_block>>>(impl_->d_r_dz1, kE * nnue::kL1Dim,
                                                    kE * nnue::kL1Dim, impl_->d_u, nnue::kActDim, n,
                                                    impl_->g.w1);
        const dim3 gemm_rw(static_cast<unsigned>(nnue::kActDim / 64U),
                           static_cast<unsigned>((kE + 15U) / 16U));
        k_batch_outer_gemm<<<gemm_rw, gemm_block>>>(impl_->d_r_dl, kE, kE, impl_->d_u,
                                                    nnue::kActDim, n, impl_->g.router_w);
    } else {
        k_mlp_forward_backward<<<grid, 32>>>(
            impl_->d_u, impl_->d_psqt, impl_->d_stacks, impl_->d_targets, impl_->w.w1,
            impl_->w.b1, impl_->w.w2, impl_->w.b2, impl_->w.w3, impl_->w.b3, impl_->g.w1,
            impl_->g.b1, impl_->g.w2, impl_->g.b2, impl_->g.w3, impl_->g.b3, impl_->d_d_u,
            impl_->d_d_score, impl_->d_loss_sum, inv_batch, use_qat);
    }

    k_ft_backward_scatter<<<grid, kFtThreads>>>(
        impl_->d_stm_bucket, impl_->d_stm_shared, impl_->d_nstm_bucket, impl_->d_nstm_shared,
        impl_->d_stm_extra, impl_->d_nstm_extra, impl_->d_stm_tc, impl_->d_nstm_tc,
        impl_->d_counts, impl_->d_stacks, impl_->d_ft_stm, impl_->d_ft_nstm, impl_->d_d_u,
        impl_->d_d_score, impl_->g.ft_shared_w, impl_->g.ft_bucket_w, impl_->g.ft_bias,
        impl_->g.ft_extra_w, impl_->g.psqt_shared_w, impl_->g.psqt_bucket_w,
        impl_->g.psqt_extra_w, impl_->d_touched_shared, impl_->d_touched_bucket,
        impl_->d_touched_extra);

    float loss = 0.0f;
    const cudaError_t sync_err = cudaMemcpy(&loss, impl_->d_loss_sum, sizeof(float),
                                            cudaMemcpyDeviceToHost);
    if (sync_err != cudaSuccess) {
        return Result<float>::fail(std::string{"CUDA kernel failure: "} +
                                   cudaGetErrorString(sync_err));
    }
    // The returned loss is the main loss only, like CpuTrainer::forward_backward: the
    // load-balancing auxiliary term (w * E * sum_e f_e * P_e) shapes the gradients (see
    // k_router_backward) but is not reported, so CPU and GPU losses are comparable.
    return Result<float>::ok(loss);
}

Result<void> CudaTrainer::download_grads(TrainerGrads& grads) const {
    if (auto r = impl_->g.download(grads.grad); !r) return r;
    MM_CUDA_CHECK(cudaMemcpy(grads.touched_shared.data(), impl_->d_touched_shared,
                             nnue::kFeaturesPerBucket, cudaMemcpyDeviceToHost));
    MM_CUDA_CHECK(cudaMemcpy(grads.touched_bucket.data(), impl_->d_touched_bucket,
                             nnue::kNumFeatures, cudaMemcpyDeviceToHost));
    if constexpr (kUseExtra) {
        MM_CUDA_CHECK(cudaMemcpy(grads.touched_extra.data(), impl_->d_touched_extra,
                                 kExtraRows, cudaMemcpyDeviceToHost));
    }
    return Result<void>::ok();
}

Result<void> CudaTrainer::adamw_step(float lr, const TrainerConfig& cfg) {
    impl_->take_config(cfg);
    ++impl_->step;
    const float inv_bc1 = 1.0f / (1.0f - std::pow(cfg.beta1, static_cast<float>(impl_->step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(cfg.beta2, static_cast<float>(impl_->step)));

    k_adamw_sparse_rows<<<static_cast<unsigned>(nnue::kFeaturesPerBucket), 256>>>(
        impl_->w.ft_shared_w, impl_->m.ft_shared_w, impl_->v.ft_shared_w, impl_->g.ft_shared_w,
        impl_->d_touched_shared, nnue::kFeaturesPerBucket, nnue::kFtDim, lr, cfg.weight_decay,
        cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxFtWeight);

    k_adamw_sparse_rows<<<static_cast<unsigned>(nnue::kNumFeatures), 256>>>(
        impl_->w.ft_bucket_w, impl_->m.ft_bucket_w, impl_->v.ft_bucket_w, impl_->g.ft_bucket_w,
        impl_->d_touched_bucket, nnue::kNumFeatures, nnue::kFtDim, lr, cfg.weight_decay, cfg.beta1,
        cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxFtWeight);

    k_adamw_sparse_rows<<<static_cast<unsigned>(nnue::kFeaturesPerBucket), 32>>>(
        impl_->w.psqt_shared_w, impl_->m.psqt_shared_w, impl_->v.psqt_shared_w,
        impl_->g.psqt_shared_w, impl_->d_touched_shared, nnue::kFeaturesPerBucket,
        nnue::kNumStacks, lr, cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2,
        kMaxPsqtWeight);

    k_adamw_sparse_rows<<<static_cast<unsigned>(nnue::kNumFeatures), 32>>>(
        impl_->w.psqt_bucket_w, impl_->m.psqt_bucket_w, impl_->v.psqt_bucket_w,
        impl_->g.psqt_bucket_w, impl_->d_touched_bucket, nnue::kNumFeatures, nnue::kNumStacks, lr,
        cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxPsqtWeight);

    if constexpr (kUseExtra) {
        // Extra rows (threat, pawn-pair): sparse (touched-row) AdamW, same clamps as the bucket rows.
        k_adamw_sparse_rows<<<static_cast<unsigned>(kExtraRows), 256>>>(
            impl_->w.ft_extra_w, impl_->m.ft_extra_w, impl_->v.ft_extra_w, impl_->g.ft_extra_w,
            impl_->d_touched_extra, kExtraRows, nnue::kFtDim, lr, cfg.weight_decay, cfg.beta1,
            cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxFtWeight);
        k_adamw_sparse_rows<<<static_cast<unsigned>(kExtraRows), 32>>>(
            impl_->w.psqt_extra_w, impl_->m.psqt_extra_w, impl_->v.psqt_extra_w,
            impl_->g.psqt_extra_w, impl_->d_touched_extra, kExtraRows, nnue::kNumStacks, lr,
            cfg.weight_decay, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2, kMaxPsqtWeight);
    }

    const auto launch_dense = [&](float* w, float* m, float* v, float* g, std::size_t n, float wd,
                                  float clamp_lim) {
        const unsigned blocks = static_cast<unsigned>((n + 255U) / 256U);
        k_adamw_dense<<<blocks, 256>>>(w, m, v, g, n, lr, wd, cfg.beta1, cfg.beta2, cfg.eps,
                                       inv_bc1, inv_bc2, clamp_lim);
    };

    launch_dense(impl_->w.ft_bias, impl_->m.ft_bias, impl_->v.ft_bias, impl_->g.ft_bias,
                 nnue::kFtDim, 0.0f, kMaxFtWeight);
    launch_dense(impl_->w.w1, impl_->m.w1, impl_->v.w1, impl_->g.w1,
                 nnue::kNumStacks * kStackW1Size, cfg.weight_decay, kMaxStackWeight);
    launch_dense(impl_->w.b1, impl_->m.b1, impl_->v.b1, impl_->g.b1,
                 nnue::kNumStacks * nnue::kL1Dim, 0.0f, 0.0f);
    launch_dense(impl_->w.w2, impl_->m.w2, impl_->v.w2, impl_->g.w2,
                 nnue::kNumStacks * kStackW2Size, cfg.weight_decay, kMaxStackWeight);
    launch_dense(impl_->w.b2, impl_->m.b2, impl_->v.b2, impl_->g.b2,
                 nnue::kNumStacks * nnue::kL2Dim, 0.0f, 0.0f);
    launch_dense(impl_->w.w3, impl_->m.w3, impl_->v.w3, impl_->g.w3,
                 nnue::kNumStacks * nnue::kL2Dim, cfg.weight_decay, kMaxStackWeight);
    launch_dense(impl_->w.b3, impl_->m.b3, impl_->v.b3, impl_->g.b3, nnue::kNumStacks, 0.0f, 0.0f);
    if constexpr (kUseRouter) {
        // Router weights decay and clamp like stack w1 (they are fake-quantised the same way).
        launch_dense(impl_->w.router_w, impl_->m.router_w, impl_->v.router_w, impl_->g.router_w,
                     kRouterWSize, cfg.weight_decay, kMaxStackWeight);
        launch_dense(impl_->w.router_b, impl_->m.router_b, impl_->v.router_b, impl_->g.router_b,
                     kRouterBSize, 0.0f, 0.0f);
    }

    MM_CUDA_CHECK(cudaGetLastError());
    return Result<void>::ok();
}

}  // namespace mm::trainer
