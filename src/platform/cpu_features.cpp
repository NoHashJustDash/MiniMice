// SPDX-License-Identifier: AGPL-3.0-or-later
#include "platform/cpu_features.h"

#include <cstdint>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#else
#error "Unsupported compiler for x86-64 CPUID detection."
#endif

namespace mm::cpu {
namespace {

struct CpuidRegs {
    std::uint32_t eax = 0;
    std::uint32_t ebx = 0;
    std::uint32_t ecx = 0;
    std::uint32_t edx = 0;
};

CpuidRegs cpuid_query(std::uint32_t leaf, std::uint32_t subleaf = 0) noexcept {
    CpuidRegs out{};
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    out.eax = static_cast<std::uint32_t>(regs[0]);
    out.ebx = static_cast<std::uint32_t>(regs[1]);
    out.ecx = static_cast<std::uint32_t>(regs[2]);
    out.edx = static_cast<std::uint32_t>(regs[3]);
#else
    unsigned eax = 0;
    unsigned ebx = 0;
    unsigned ecx = 0;
    unsigned edx = 0;
    if (__get_cpuid_count(leaf, subleaf, &eax, &ebx, &ecx, &edx) == 0) {
        return out;
    }
    out.eax = static_cast<std::uint32_t>(eax);
    out.ebx = static_cast<std::uint32_t>(ebx);
    out.ecx = static_cast<std::uint32_t>(ecx);
    out.edx = static_cast<std::uint32_t>(edx);
#endif
    return out;
}

std::uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER)
    return static_cast<std::uint64_t>(_xgetbv(0));
#else
    unsigned eax = 0;
    unsigned edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0U));
    return (static_cast<std::uint64_t>(edx) << 32U) | static_cast<std::uint64_t>(eax);
#endif
}

constexpr bool has_bit(std::uint32_t reg, unsigned bit_index) noexcept {
    return (reg & (std::uint32_t{1} << bit_index)) != 0;
}

}  // namespace

Features detect() noexcept {
    Features f{};
    const CpuidRegs leaf0 = cpuid_query(0);
    const std::uint32_t max_std_leaf = leaf0.eax;
    // Vendor string "AuthenticAMD" in EBX, EDX, ECX.
    const bool amd = leaf0.ebx == 0x68747541U && leaf0.edx == 0x69746E65U &&
                     leaf0.ecx == 0x444D4163U;

    if (max_std_leaf >= 1) {
        const CpuidRegs leaf1 = cpuid_query(1);
        // Display family: the base family, plus the extended family when the base is 0xF.
        const std::uint32_t base_family = (leaf1.eax >> 8U) & 0xFU;
        const std::uint32_t family =
            base_family == 0xFU ? base_family + ((leaf1.eax >> 20U) & 0xFFU) : base_family;
        f.slow_pext = amd && family < 0x19U;
        f.fma = has_bit(leaf1.ecx, 12);
        f.movbe = has_bit(leaf1.ecx, 22);
        f.popcnt = has_bit(leaf1.ecx, 23);
        const bool osxsave = has_bit(leaf1.ecx, 27);
        f.avx = has_bit(leaf1.ecx, 28);
        f.f16c = has_bit(leaf1.ecx, 29);

        if (osxsave) {
            const std::uint64_t xcr0 = read_xcr0();
            f.os_ymm = (xcr0 & 0x6ULL) == 0x6ULL;
            f.os_zmm = (xcr0 & 0xE6ULL) == 0xE6ULL;
        }
    }

    if (max_std_leaf >= 7) {
        const CpuidRegs leaf7 = cpuid_query(7, 0);
        f.bmi1 = has_bit(leaf7.ebx, 3);
        f.avx2 = has_bit(leaf7.ebx, 5);
        f.bmi2 = has_bit(leaf7.ebx, 8);
        f.avx512f = has_bit(leaf7.ebx, 16);
        f.avx512bw = has_bit(leaf7.ebx, 30);
        f.avx512vnni = has_bit(leaf7.ecx, 11);
    }

    const CpuidRegs ext0 = cpuid_query(0x80000000U);
    if (ext0.eax >= 0x80000001U) {
        const CpuidRegs ext1 = cpuid_query(0x80000001U);
        f.lzcnt = has_bit(ext1.ecx, 5);
    }

    return f;
}

const char* missing_baseline_feature(const Features& f) noexcept {
    if (!f.avx2) return "AVX2";
    if (!f.avx) return "AVX";
    if (!f.os_ymm) return "OS YMM state support";
    if (!f.fma) return "FMA";
    if (!f.bmi1) return "BMI1";
    if (!f.bmi2) return "BMI2";
    if (!f.lzcnt) return "LZCNT";
    if (!f.popcnt) return "POPCNT";
    if (!f.movbe) return "MOVBE";
    if (!f.f16c) return "F16C";
    return nullptr;
}

SimdPath best_path(const Features& f) noexcept {
    if (f.avx512f && f.avx512bw && f.os_zmm) {
        return f.avx512vnni ? SimdPath::Avx512Vnni : SimdPath::Avx512;
    }
    return SimdPath::Avx2;
}

const char* path_name(SimdPath path) noexcept {
    switch (path) {
        case SimdPath::Avx2:
            return "AVX2";
        case SimdPath::Avx512:
            return "AVX-512";
        case SimdPath::Avx512Vnni:
            return "AVX-512 VNNI";
    }
    return "AVX2";
}

}  // namespace mm::cpu
