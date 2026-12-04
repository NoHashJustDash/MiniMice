# SPDX-License-Identifier: AGPL-3.0-or-later
# Generates a C++ translation unit embedding a binary NNUE file.
# Invoked via: cmake -DINPUT_FILE=... -DOUTPUT_FILE=... -P cmake/EmbedNet.cmake

if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "EmbedNet.cmake requires -DINPUT_FILE and -DOUTPUT_FILE")
endif()

if(NOT EXISTS "${INPUT_FILE}")
    message(FATAL_ERROR "Embedded network file does not exist: ${INPUT_FILE}")
endif()

file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")

string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," C_ARRAY "${HEX_CONTENT}")

file(WRITE "${OUTPUT_FILE}"
"// SPDX-License-Identifier: AGPL-3.0-or-later
#include \"nnue/network.h\"

#include <cstdint>
#include <span>

namespace mm::nnue {
namespace {
alignas(64) constexpr std::uint8_t kEmbeddedNetData[${BYTE_LEN}] = {
${C_ARRAY}
};
}  // namespace

std::span<const std::uint8_t> embedded_network_bytes() noexcept {
    return {kEmbeddedNetData, sizeof(kEmbeddedNetData)};
}

}  // namespace mm::nnue
")
