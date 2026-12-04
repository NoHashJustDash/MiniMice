// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/wdl.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace mm::search {

namespace {

constexpr int kWdlScoreLimit = 4000;
constexpr double kMinParam = 1e-3;  // keeps a and b strictly positive

[[nodiscard]] double poly(const std::array<double, 4>& c, int material) noexcept {
    const double t = static_cast<double>(material) / kWdlMaterialNorm;
    return ((c[0] * t + c[1]) * t + c[2]) * t + c[3];
}

}  // namespace

int wdl_material(const Position& pos) noexcept {
    int material = 0;
    for (const Color color : {Color::White, Color::Black}) {
        material += std::popcount(pos.pieces(color, PieceType::Pawn));
        material += 3 * std::popcount(pos.pieces(color, PieceType::Knight));
        material += 3 * std::popcount(pos.pieces(color, PieceType::Bishop));
        material += 5 * std::popcount(pos.pieces(color, PieceType::Rook));
        material += 9 * std::popcount(pos.pieces(color, PieceType::Queen));
    }
    return std::clamp(material, kWdlMaterialMin, kWdlMaterialMax);
}

double wdl_a(int material, const WdlModel& model) noexcept {
    return std::max(poly(model.a, material), kMinParam);
}

double wdl_b(int material, const WdlModel& model) noexcept {
    return std::max(poly(model.b, material), kMinParam);
}

Wdl wdl_from_score(Score score, int material, const WdlModel& model) noexcept {
    if (is_win_mate_score(score)) return Wdl{1000, 0, 0};
    if (is_loss_mate_score(score)) return Wdl{0, 0, 1000};

    const double a = wdl_a(material, model);
    const double b = wdl_b(material, model);
    const double s = static_cast<double>(std::clamp(score, -kWdlScoreLimit, kWdlScoreLimit));
    const double win = 1000.0 / (1.0 + std::exp((a - s) / b));
    const double loss = 1000.0 / (1.0 + std::exp((a + s) / b));

    Wdl out;
    out.win = std::clamp(static_cast<int>(std::lround(win)), 0, 1000);
    out.loss = std::clamp(static_cast<int>(std::lround(loss)), 0, 1000);
    if (out.win + out.loss > 1000) {  // only possible through rounding
        if (out.win >= out.loss) {
            out.win = 1000 - out.loss;
        } else {
            out.loss = 1000 - out.win;
        }
    }
    out.draw = 1000 - out.win - out.loss;
    return out;
}

int normalized_cp(Score score, int material, const WdlModel& model) noexcept {
    if (is_mate_score(score)) return score;
    const double a = wdl_a(material, model);
    return static_cast<int>(std::lround(100.0 * static_cast<double>(score) / a));
}

}  // namespace mm::search
