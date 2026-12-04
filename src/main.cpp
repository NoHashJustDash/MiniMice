// SPDX-License-Identifier: AGPL-3.0-or-later
#include <cstdio>

#include "engine_entry.h"
#include "platform/cpu_features.h"

// main.cpp and cpu_features.cpp are compiled without AVX2 flags so startup can
// verify x86-64-v3 support before any AVX2 instruction runs. Do not instantiate
// std templates or call inline functions from AVX2-compiled headers here, or
// the linker may select an AVX2 COMDAT copy that faults before the check.
int main(int argc, char** argv) {
    const mm::cpu::Features features = mm::cpu::detect();
    if (const char* missing = mm::cpu::missing_baseline_feature(features); missing != nullptr) {
        std::fputs("info string CRITICAL ERROR startup: CPU lacks ", stdout);
        std::fputs(missing, stdout);
        std::fputs("; MiniMice requires x86-64-v3 (AVX2)\n", stdout);
        std::fflush(stdout);
        return 1;
    }
    return mm::run_engine(argc, argv, features);
}
