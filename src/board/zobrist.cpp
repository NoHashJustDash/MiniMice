// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/zobrist.h"

namespace mm::zobrist {
namespace {

// Technique: Zobrist hashing, Chessprogramming wiki.
// Deterministic SplitMix64 stream generated at compile time with MiniMice's own seed.
consteval auto make_keys() {
    std::array<std::uint64_t, detail::kKeyCount> keys{};
    std::uint64_t seed = 0x4d696e694d696365ULL;
    for (auto& key : keys) {
        seed += 0x9e3779b97f4a7c15ULL;
        auto value = seed;
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        key = value ^ (value >> 31U);
    }
    return keys;
}

}  // namespace

namespace detail {

// External linkage comes from the extern declaration in zobrist.h (const, not constexpr: MSVC
// gives a constexpr definition internal linkage without /Zc:externConstexpr). The initialiser is
// a constant expression, so the table is constant-initialised before any dynamic initialisation.
const std::array<std::uint64_t, kKeyCount> kKeys = make_keys();

}  // namespace detail

}  // namespace mm::zobrist
