// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/network.h"

namespace mm::nnue {

// Default translation unit when no trained network is embedded at build time.
// When MINIMICE_EMBED_NET is configured in CMake, cmake/EmbedNet.cmake generates
// the replacement translation unit containing the embedded binary bytes.
std::span<const std::uint8_t> embedded_network_bytes() noexcept { return {}; }

}  // namespace mm::nnue
