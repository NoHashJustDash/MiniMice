// SPDX-License-Identifier: AGPL-3.0-or-later
// Imports a net trained with the bullet trainer into the MiniMice .mmnnue format, for the
// default architecture only (1024 wide, no threats, no router, no pawn pairs: format version 1).
//
// Input: bullet's raw.bin, the float32 little-endian weights in this order, each stored
// column-major ("M x N" = N columns of M values):
//   l0w   1024 x 7680   bucket rows          l0f   1024 x 768   shared (factoriser) rows
//   l0b   1024 x 1                           psqtw 8 x 7680     psqtf 8 x 768
//   l1w   128 x 1024    (stack s, out j) = row s*16+j          l1b 128
//   l2w   256 x 16      (stack s, out k) = row s*32+k          l2b 256
//   l3w   8 x 32                                               l3b 8
// The float model is MiniMice's: first layer in units of kQa, pairwise products in [0, 1],
// stack layers on [0, 1] activations, output a logit with 400 cp per unit, PSQT in logit units.
// Quantisation is exactly the C++ trainer's (CpuTrainer::build_quantized_network).
//
// Usage: minimice_bullet_import <raw.bin> <out.mmnnue>
// Writes the net, reloads it and prints the engine's evaluation of a fixed list of positions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "board/attacks.h"
#include "board/position.h"
#include "nnue/architecture.h"
#include "nnue/evaluator.h"
#include "nnue/kernels.h"
#include "nnue/network.h"
#include "platform/cpu_features.h"

namespace {

using namespace mm;

constexpr std::size_t kShared = nnue::kFeaturesPerBucket;  // 768
constexpr std::size_t kFt = nnue::kFtDim;
constexpr std::size_t kStacks = nnue::kNumStacks;
constexpr std::size_t kL1 = nnue::kL1Dim;
constexpr std::size_t kL2 = nnue::kL2Dim;
constexpr std::size_t kAct = nnue::kActDim;

static_assert(kFt == 1024 && !nnue::kThreatInputs && !nnue::kRouter && !nnue::kPawnPairs,
              "bullet_import supports the default architecture only");

constexpr const char* kFens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
    "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
    "2r3k1/pp3ppp/4p3/3pP3/3P4/P1R5/1P3PPP/6K1 w - - 0 1",
};

int fail(const std::string& why) {
    std::cerr << "bullet_import: " << why << '\n';
    return 1;
}

std::int16_t q16(float w, float scale) {
    return static_cast<std::int16_t>(std::clamp<long>(std::lround(w * scale), -32767, 32767));
}

std::int8_t q8(float w) {
    return static_cast<std::int8_t>(
        std::clamp<long>(std::lround(w * static_cast<float>(nnue::kQb)), -127, 127));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return fail("usage: minimice_bullet_import <raw.bin> <out.mmnnue>");
    attacks::initialize();

    const std::size_t sizes[] = {kFt * nnue::kNumFeatures,     kFt * kShared,
                                 kFt,                          kStacks * nnue::kNumFeatures,
                                 kStacks * kShared,            kStacks * kL1 * kAct,
                                 kStacks * kL1,                kStacks * kL2 * kL1,
                                 kStacks * kL2,                kStacks * kL2,
                                 kStacks};
    std::size_t total = 0;
    for (const std::size_t s : sizes) total += s;

    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in) return fail(std::string("cannot open ") + argv[1]);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes != total * sizeof(float)) {
        return fail("raw.bin has " + std::to_string(bytes) + " bytes, expected " +
                    std::to_string(total * sizeof(float)));
    }
    in.seekg(0);
    std::vector<float> all(total);
    if (!in.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(bytes))) {
        return fail("read failed");
    }
    // A diverged training run leaves NaN or infinite weights, and lround of those is undefined.
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (!std::isfinite(all[i])) {
            return fail("raw.bin holds a non-finite weight (float " + std::to_string(i) + ")");
        }
    }
    const float* cursor = all.data();
    const auto take = [&cursor](std::size_t n) {
        const float* start = cursor;
        cursor += n;
        return start;
    };
    const float* l0w = take(sizes[0]);
    const float* l0f = take(sizes[1]);
    const float* l0b = take(sizes[2]);
    const float* psqtw = take(sizes[3]);
    const float* psqtf = take(sizes[4]);
    const float* l1w = take(sizes[5]);
    const float* l1b = take(sizes[6]);
    const float* l2w = take(sizes[7]);
    const float* l2b = take(sizes[8]);
    const float* l3w = take(sizes[9]);
    const float* l3b = take(sizes[10]);

    auto net = std::make_shared<nnue::Network>();
    const float qa = static_cast<float>(nnue::kQa);
    const float psqt_scale = static_cast<float>(nnue::kOutputScale * nnue::kPsqtScale);
    float max_folded = 0.0f;
    for (std::size_t f = 0; f < nnue::kNumFeatures; ++f) {
        const std::size_t shared = f % kShared;
        for (std::size_t h = 0; h < kFt; ++h) {
            const float w = l0w[f * kFt + h] + l0f[shared * kFt + h];
            max_folded = std::max(max_folded, std::abs(w));
            net->ft_weights[f * kFt + h] = q16(w, qa);
        }
        for (std::size_t s = 0; s < kStacks; ++s) {
            const float w = psqtw[f * kStacks + s] + psqtf[shared * kStacks + s];
            net->psqt_weights[f * kStacks + s] =
                static_cast<std::int32_t>(std::lround(w * psqt_scale));
        }
    }
    for (std::size_t h = 0; h < kFt; ++h) net->ft_bias[h] = q16(l0b[h], qa);

    const float bias_scale = static_cast<float>(nnue::kActMax * nnue::kQb);
    for (std::size_t s = 0; s < kStacks; ++s) {
        nnue::StackWeights& st = net->stacks[s];
        for (std::size_t j = 0; j < kL1; ++j) {
            const std::size_t row = s * kL1 + j;
            for (std::size_t i = 0; i < kAct; ++i) st.w1[j][i] = q8(l1w[i * kStacks * kL1 + row]);
            st.b1[j] = static_cast<std::int32_t>(std::lround(l1b[row] * bias_scale));
        }
        for (std::size_t k = 0; k < kL2; ++k) {
            const std::size_t row = s * kL2 + k;
            for (std::size_t j = 0; j < kL1; ++j) st.w2[k][j] = q8(l2w[j * kStacks * kL2 + row]);
            st.b2[k] = static_cast<std::int32_t>(std::lround(l2b[row] * bias_scale));
        }
        for (std::size_t k = 0; k < kL2; ++k) st.w3[k] = q8(l3w[k * kStacks + s]);
        st.b3 = static_cast<std::int32_t>(std::lround(l3b[s] * bias_scale));
    }

    const std::vector<std::uint8_t> file = net->serialize();
    {
        std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
        if (!out) return fail(std::string("cannot write ") + argv[2]);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
        if (!out) return fail("write failed");
    }
    auto loaded = nnue::Network::load_from_file(argv[2]);
    if (!loaded) return fail("reload failed: " + loaded.error());

    std::printf("wrote %s (%zu bytes), max |folded l0 weight| = %.4f\n", argv[2], file.size(),
                static_cast<double>(max_folded));
    const auto& kernels = nnue::kernels_for_path(cpu::best_path(cpu::detect()));
    for (const char* fen : kFens) {
        auto pos = Position::from_fen(fen);
        if (!pos) return fail(std::string("bad FEN ") + fen);
        const nnue::EvalResult r = nnue::evaluate_position(pos.value(), *loaded.value(), kernels);
        std::printf("EVAL %9d cp  %s\n", r.score_cp, fen);
    }
    return 0;
}
