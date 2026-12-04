// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace mm::util {

using Sha256Digest = std::array<std::uint8_t, 32>;

// Technique: SHA-256 cryptographic hash, FIPS PUB 180-4.
[[nodiscard]] Sha256Digest sha256(std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] std::string sha256_hex(const Sha256Digest& digest);

}  // namespace mm::util
