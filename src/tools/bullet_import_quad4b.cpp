// SPDX-License-Identifier: AGPL-3.0-or-later
// Imports a Quad-4b net trained with the bullet trainer into the MiniMice .mmnnue format (format
// version 5). Quad-4b builds only (MINIMICE_NET_QUAD4=0, MINIMICE_NET_QUAD4B=1).
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, int8 band rows
// written at every evaluation, own design (docs/QUAD4B_SPEC.md).
//
// Input: bullet's raw.bin, the float32 little-endian weights in this order, each stored
// column-major ("R x C" = C columns of R values; element (row, column) is at column * R + row):
//   l0w   768 x 7680    trunk weights of the piece rows (column = feature index)
//   l0f   768 x 768     shared trunk rows (piece row f also gets column f % 768)
//   l0b   768 x 1       trunk bias
//   bw    64 x 17184    band weights, column = band row (quad4b_row_quadrant gives its band)
//   bb    256 x 1       band bias, bb[q * 64 + k]
//   pw    8 x 7680      PSQT of the piece rows
//   pwf   8 x 768       shared PSQT rows (piece row f also gets column f % 768)
//   l1w   128 x 1024    (stack s, out j) = row s*16+j
//   l1b   128
//   l2w   256 x 16      (stack s, out k) = row s*32+k
//   l2b   256
//   l3w   8 x 32
//   l3b   8
// The float model is MiniMice's: first layer in units of kQa, pairwise products in [0, 1],
// stack layers on [0, 1] activations, output a logit with 400 cp per unit, PSQT in logit units.
// A piece row folds its own and its shared trunk weights into the 768 trunk values of
// ft_weights (kFtRowStride); band rows are stored as 64 int8 values each (q4b_weights), on the
// same kQa scale as the trunk, clamped to [-127, 127]. The rounding is the trainer's integer
// reference exactly (contract section 6), so the engine's evaluation equals it.
//
// Usage: minimice_bullet_import_quad4b <raw.bin> <out.mmnnue>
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

static_assert(nnue::kQuad4b,
              "bullet_import_quad4b needs a Quad-4b build (MINIMICE_NET_QUAD4=0, "
              "MINIMICE_NET_QUAD4B=1)");

constexpr std::size_t kStacks = nnue::kNumStacks;
constexpr std::size_t kL1 = nnue::kL1Dim;
constexpr std::size_t kL2 = nnue::kL2Dim;
constexpr std::size_t kAct = nnue::kActDim;
constexpr std::size_t kTrunk = 2 * nnue::kQ4TrunkHalf;     // 768
constexpr std::size_t kBand = nnue::kQ4BandDim;            // 64
constexpr std::size_t kQuads = nnue::kQ4NumQuadrants;      // 4
constexpr std::size_t kShared = nnue::kFeaturesPerBucket;  // 768
constexpr std::size_t kPieceRows = nnue::kNumFeatures;     // 7680
constexpr std::size_t kBandRows = nnue::kQ4bRows;          // 17184

static_assert(nnue::kFtDim == 1024 && kTrunk + kQuads * kBand == nnue::kFtDim,
              "Quad-4b layout is 768 + 4 * 64");
static_assert(nnue::kFtRowStride == kTrunk, "Quad-4b piece rows hold the 768 trunk values");
static_assert(kBandRows == 17184, "band tensor has 17184 columns");

constexpr const char* kFens[] = {
    "4k3/8/8/8/N7/8/8/1N1K4 w - - 0 1",
    "4k3/8/8/3p3P/2P1P3/2P5/8/4K3 w - - 0 1",
    "3qk3/8/8/8/8/8/8/QQQQKQQQ w - - 0 1",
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
    "2b3k1/pp1n1ppp/2p1p3/3pP3/3P4/2PB1N2/PP4PP/1K6 w - - 0 1",
};

int fail(const std::string& why) {
    std::cerr << "bullet_import_quad4b: " << why << '\n';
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
    if (argc != 3) return fail("usage: minimice_bullet_import_quad4b <raw.bin> <out.mmnnue>");
    attacks::initialize();

    const std::size_t sizes[] = {kTrunk * kPieceRows,  kTrunk * kShared,      kTrunk,
                                 kBand * kBandRows,    kQuads * kBand,        kStacks * kPieceRows,
                                 kStacks * kShared,    kStacks * kL1 * kAct,  kStacks * kL1,
                                 kStacks * kL2 * kL1,  kStacks * kL2,         kStacks * kL2,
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
    const float* bw = take(sizes[3]);
    const float* bb = take(sizes[4]);
    const float* pw = take(sizes[5]);
    const float* pwf = take(sizes[6]);
    const float* l1w = take(sizes[7]);
    const float* l1b = take(sizes[8]);
    const float* l2w = take(sizes[9]);
    const float* l2b = take(sizes[10]);
    const float* l3w = take(sizes[11]);
    const float* l3b = take(sizes[12]);

    auto net = std::make_shared<nnue::Network>();
    if (net->ft_weights.size() != kPieceRows * kTrunk ||
        net->psqt_weights.size() != kPieceRows * kStacks ||
        net->q4b_weights.size() != kBandRows * kBand) {
        return fail("network tables have an unexpected size (not a Quad-4b build?)");
    }
    const float qa = static_cast<float>(nnue::kQa);
    const float psqt_scale = static_cast<float>(nnue::kOutputScale * nnue::kPsqtScale);

    // Piece rows: trunk values only (row value j feeds accumulator slot quad4_trunk_slot(j); the
    // update kernels map it there through kFtSpans), and their PSQT.
    float max_folded = 0.0f;
    for (std::size_t f = 0; f < kPieceRows; ++f) {
        const std::size_t shared = f % kShared;
        std::int16_t* row = net->ft_weights.data() + f * kTrunk;
        for (std::size_t j = 0; j < kTrunk; ++j) {
            const float w = l0w[f * kTrunk + j] + l0f[shared * kTrunk + j];
            max_folded = std::max(max_folded, std::abs(w));
            row[j] = q16(w, qa);
        }
        for (std::size_t t = 0; t < kStacks; ++t) {
            const float w = pw[f * kStacks + t] + pwf[shared * kStacks + t];
            net->psqt_weights[f * kStacks + t] =
                static_cast<std::int32_t>(std::lround(w * psqt_scale));
        }
    }
    for (std::size_t j = 0; j < kTrunk; ++j) {
        net->ft_bias[nnue::quad4_trunk_slot(j)] = q16(l0b[j], qa);
    }
    for (std::size_t q = 0; q < kQuads; ++q) {
        for (std::size_t k = 0; k < kBand; ++k) {
            net->ft_bias[nnue::quad4_band_slot(q, k)] = q16(bb[q * kBand + k], qa);
        }
    }

    // Band rows: int8 on the kQa scale, clamped to [-127, 127]; the clamped values are counted.
    float max_band = 0.0f;
    std::size_t clamped = 0;
    for (std::size_t r = 0; r < kBandRows; ++r) {
        for (std::size_t k = 0; k < kBand; ++k) {
            const float w = bw[r * kBand + k];
            max_band = std::max(max_band, std::abs(w) * qa);
            const long q = std::lround(w * qa);
            if (q < -127 || q > 127) ++clamped;
            net->q4b_weights[r * kBand + k] =
                static_cast<std::int8_t>(std::clamp<long>(q, -127, 127));
        }
    }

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

    std::printf("wrote %s (%zu bytes), max |folded piece-row weight| = %.4f\n", argv[2],
                file.size(), static_cast<double>(max_folded));
    std::printf("max |band-row weight| * %d = %.2f, %zu of %zu band values clamped to "
                "[-127, 127]\n",
                static_cast<int>(nnue::kQa), static_cast<double>(max_band), clamped,
                kBandRows * kBand);
    const auto& kernels = nnue::kernels_for_path(cpu::best_path(cpu::detect()));
    for (const char* fen : kFens) {
        auto pos = Position::from_fen(fen);
        if (!pos) return fail(std::string("bad FEN ") + fen);
        const nnue::EvalResult r = nnue::evaluate_position(pos.value(), *loaded.value(), kernels);
        std::printf("EVAL %9d cp  %s\n", r.score_cp, fen);
    }
    return 0;
}
