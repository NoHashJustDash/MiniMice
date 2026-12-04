// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>

#include "board/position.h"
#include "search/types.h"

// Win-draw-loss model: maps an internal score and the material on the board to per-mille
// win / draw / loss probabilities, and to a "normalized" centipawn value in which +100 means a
// 50% chance to win.
//
// Technique: logistic score-to-WDL model with material-dependent parameters, fitted offline by
// maximum likelihood, public engine descriptions of WDL output and normalized evaluations.
// The formulas and the fit (src/tools/wdlfit) are MiniMice's own.
//
//   win(s)  = 1 / (1 + exp((a(m) - s) / b(m)))
//   loss(s) = 1 / (1 + exp((a(m) + s) / b(m)))
//   draw(s) = 1 - win(s) - loss(s)
// where a(m) and b(m) are cubic polynomials in t = m / 58 and m is wdl_material().
namespace mm::search {

struct WdlModel {
    // a(m) = a[0]*t^3 + a[1]*t^2 + a[2]*t + a[3], same for b; t = m / 58.0
    std::array<double, 4> a;
    std::array<double, 4> b;
};

// Fitted by minimice_wdl_fit (2026-11-29) to the run-1 net (run1_final.mmnnue, eval_scale 1024):
// static evaluations of 300,000 positions sampled from the BT6 test80 December binpack, against
// the game results. A 50% win chance is about 380 cp in the opening and about 550 cp at middle
// material. Refit whenever the net or eval_scale changes.
inline constexpr WdlModel kDefaultWdlModel{
    {-490.926602, 950.793466, -641.223863, 725.675970},
    {-181.759475, 107.079991, 419.532802, 61.233653}};

inline constexpr int kWdlMaterialMin = 17;
inline constexpr int kWdlMaterialMax = 78;
inline constexpr double kWdlMaterialNorm = 58.0;

// Material of both sides, P = 1, N = B = 3, R = 5, Q = 9, clamped to [17, 78].
[[nodiscard]] int wdl_material(const Position& pos) noexcept;

// Values of the polynomials at a material value (not clamped; callers pass wdl_material()).
[[nodiscard]] double wdl_a(int material, const WdlModel& model = kDefaultWdlModel) noexcept;
[[nodiscard]] double wdl_b(int material, const WdlModel& model = kDefaultWdlModel) noexcept;

// Per mille, win + draw + loss == 1000 exactly.
struct Wdl {
    int win = 0;
    int draw = 1000;
    int loss = 0;
};

// The score is the side to move's; the result is from the same view. The score is clamped to
// [-4000, 4000]; mate scores give 1000/0/0 or 0/0/1000.
[[nodiscard]] Wdl wdl_from_score(Score score, int material,
                                 const WdlModel& model = kDefaultWdlModel) noexcept;

// 100 * score / a(m), rounded; mate scores are returned unchanged. A score equal to a(m)
// (a 50% win chance) prints as 100.
[[nodiscard]] int normalized_cp(Score score, int material,
                                const WdlModel& model = kDefaultWdlModel) noexcept;

}  // namespace mm::search
