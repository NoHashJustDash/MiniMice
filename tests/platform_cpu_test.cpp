// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <iostream>
#include <string>

#include "platform/cpu_features.h"

namespace mm::test {
namespace {

cpu::Features all_features() {
    cpu::Features f{};
    f.avx = true;
    f.avx2 = true;
    f.fma = true;
    f.bmi1 = true;
    f.bmi2 = true;
    f.lzcnt = true;
    f.popcnt = true;
    f.movbe = true;
    f.f16c = true;
    f.os_ymm = true;
    f.avx512f = true;
    f.avx512bw = true;
    f.os_zmm = true;
    f.avx512vnni = true;
    return f;
}

TEST(PlatformCpuTest, MissingBaselineFeatureSynthetic) {
    cpu::Features f = all_features();
    EXPECT_EQ(cpu::missing_baseline_feature(f), nullptr);

    cpu::Features no_avx2 = all_features();
    no_avx2.avx2 = false;
    const char* missing_avx2 = cpu::missing_baseline_feature(no_avx2);
    ASSERT_NE(missing_avx2, nullptr);
    EXPECT_STREQ(missing_avx2, "AVX2");

    cpu::Features no_ymm = all_features();
    no_ymm.os_ymm = false;
    const char* missing_ymm = cpu::missing_baseline_feature(no_ymm);
    ASSERT_NE(missing_ymm, nullptr);
    EXPECT_NE(std::string{missing_ymm}.find("YMM"), std::string::npos);
}

TEST(PlatformCpuTest, BestPathSelectionSynthetic) {
    cpu::Features f = all_features();
    EXPECT_EQ(cpu::best_path(f), cpu::SimdPath::Avx512Vnni);
    EXPECT_STREQ(cpu::path_name(cpu::SimdPath::Avx512Vnni), "AVX-512 VNNI");

    f.avx512vnni = false;
    EXPECT_EQ(cpu::best_path(f), cpu::SimdPath::Avx512);
    EXPECT_STREQ(cpu::path_name(cpu::SimdPath::Avx512), "AVX-512");

    f.os_zmm = false;
    EXPECT_EQ(cpu::best_path(f), cpu::SimdPath::Avx2);
    EXPECT_STREQ(cpu::path_name(cpu::SimdPath::Avx2), "AVX2");
}

TEST(PlatformCpuTest, RunnerReportsAvx2) {
    const cpu::Features f = cpu::detect();
    EXPECT_EQ(cpu::missing_baseline_feature(f), nullptr);
    EXPECT_TRUE(f.avx2);
    const cpu::SimdPath path = cpu::best_path(f);
    std::cout << "Runner SIMD path: " << cpu::path_name(path) << '\n';
}

}  // namespace
}  // namespace mm::test
