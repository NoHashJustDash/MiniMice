// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdio>

#include "board/attacks.h"
#include "platform/cpu_features.h"

int main(int argc, char** argv) {
    const mm::cpu::Features features = mm::cpu::detect();
    if (const char* missing = mm::cpu::missing_baseline_feature(features); missing != nullptr) {
        std::fputs("info string CRITICAL ERROR startup: CPU lacks ", stdout);
        std::fputs(missing, stdout);
        std::fputs("; MiniMice requires x86-64-v3 (AVX2)\n", stdout);
        std::fflush(stdout);
        return 1;
    }

    mm::attacks::initialize();
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
