// SPDX-License-Identifier: AGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdint>
#include <span>
#include <string_view>

#include "util/sha256.h"

namespace mm::test {
namespace {

std::string hash_str(std::string_view s) {
    const auto bytes =
        std::span<const std::uint8_t>{reinterpret_cast<const std::uint8_t*>(s.data()), s.size()};
    return util::sha256_hex(util::sha256(bytes));
}

// NIST FIPS PUB 180-4 / CAVP SHA-256 test vectors.
TEST(Sha256Test, StandardVectors) {
    EXPECT_EQ(hash_str(""),
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(hash_str("abc"),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(hash_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

}  // namespace
}  // namespace mm::test
