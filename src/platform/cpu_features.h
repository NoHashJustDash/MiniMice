// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

// This header is included by baseline (non-AVX2) translation units (main.cpp,
// cpu_features.cpp). Keep it free of inline implementations and standard
// library templates so the linker cannot substitute an AVX2-compiled copy
// before startup CPU verification completes.

namespace mm::cpu {

struct Features {
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool lzcnt = false;
    bool popcnt = false;
    bool movbe = false;
    bool f16c = false;
    bool os_ymm = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool os_zmm = false;
    bool avx512vnni = false;
    // PEXT/PDEP run as slow microcode: AMD processors before Zen 3 (families below 0x19).
    bool slow_pext = false;
};

enum class SimdPath { Avx2, Avx512, Avx512Vnni };

Features detect() noexcept;
const char* missing_baseline_feature(const Features& features) noexcept;
SimdPath best_path(const Features& features) noexcept;
const char* path_name(SimdPath path) noexcept;

}  // namespace mm::cpu
