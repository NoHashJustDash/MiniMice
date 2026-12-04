// SPDX-License-Identifier: AGPL-3.0-or-later
// Net file format version 3 (pawn-pair inputs): header handling in every build.
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nnue/architecture.h"
#include "nnue/network.h"

namespace mm::test {
namespace {

constexpr std::size_t kHeaderBytes = 8 + 8 * 4 + 32;  // magic + 8 uint32 + sha256

void put_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xffU));
}

std::uint32_t get_u32(const std::vector<std::uint8_t>& buf, std::size_t offset) {
    return static_cast<std::uint32_t>(buf[offset]) |
           (static_cast<std::uint32_t>(buf[offset + 1]) << 8U) |
           (static_cast<std::uint32_t>(buf[offset + 2]) << 16U) |
           (static_cast<std::uint32_t>(buf[offset + 3]) << 24U);
}

// The 72-byte header of this build's architecture with the given version. The SHA-256 field is
// zero: the architecture check runs before the payload is looked at.
std::vector<std::uint8_t> make_header(std::uint32_t version) {
    std::vector<std::uint8_t> buf;
    const std::array<std::uint8_t, 8> magic = {'M', 'M', 'N', 'N', 'U', 'E', '\0', '\0'};
    buf.insert(buf.end(), magic.begin(), magic.end());
    put_u32(buf, version);
    put_u32(buf, static_cast<std::uint32_t>(nnue::kNumKingBuckets));
    put_u32(buf, static_cast<std::uint32_t>(nnue::kNumFeatures));
    put_u32(buf, static_cast<std::uint32_t>(nnue::kFtDim));
    put_u32(buf, static_cast<std::uint32_t>(nnue::kNumStacks));
    put_u32(buf, static_cast<std::uint32_t>(nnue::kL1Dim));
    put_u32(buf, static_cast<std::uint32_t>(nnue::kL2Dim));
    put_u32(buf, 0U);  // flags
    buf.insert(buf.end(), 32, std::uint8_t{0});
    return buf;
}

TEST(NnueFormatV3Test, VersionThreeHeaderIsRefusedByName) {
    if constexpr (nnue::kPawnPairs) GTEST_SKIP() << "build without pawn pairs only";
    std::vector<std::uint8_t> bytes = make_header(nnue::kFormatVersionPawnPairs);
    put_u32(bytes, static_cast<std::uint32_t>(nnue::kFtDim));
    put_u32(bytes, nnue::kThreatInputs ? 1U : 0U);
    put_u32(bytes, nnue::kRouter ? 1U : 0U);
    put_u32(bytes, static_cast<std::uint32_t>(nnue::kNumStacks));
    put_u32(bytes, 1U);  // pawn_pairs
    ASSERT_EQ(bytes.size(), kHeaderBytes + 20U);

    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    const std::string& error = loaded.error();
    EXPECT_NE(error.find("architecture mismatch"), std::string::npos) << error;
    EXPECT_NE(error.find("pawn_pairs=1"), std::string::npos) << error;
    EXPECT_EQ(error.find("unsupported"), std::string::npos) << error;
}

TEST(NnueFormatV3Test, VersionThreeShorterThanItsHeaderIsRefused) {
    // Header plus a block one word short.
    std::vector<std::uint8_t> bytes = make_header(nnue::kFormatVersionPawnPairs);
    for (int i = 0; i < 4; ++i) put_u32(bytes, 0U);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_NE(loaded.error().find("smaller than the version 3 header"), std::string::npos)
        << loaded.error();
}

TEST(NnueFormatV3Test, VersionOneNetIsRefusedByPawnPairBuild) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const std::vector<std::uint8_t> bytes = make_header(nnue::kFormatVersionBaseline);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    const std::string& error = loaded.error();
    EXPECT_NE(error.find("architecture mismatch"), std::string::npos) << error;
    EXPECT_NE(error.find("pawn_pairs=0"), std::string::npos) << error;
}

TEST(NnueFormatV3Test, VersionThreeRoundTrips) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(7);
    const std::vector<std::uint8_t> bytes = net->serialize();
    ASSERT_GE(bytes.size(), kHeaderBytes + 20U);
    EXPECT_EQ(get_u32(bytes, 8), nnue::kFormatVersionPawnPairs);

    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_TRUE(loaded) << loaded.error();
    EXPECT_EQ(loaded.value()->serialize(), bytes);
}

TEST(NnueFormatV3Test, RandomTestNetHasEmptyOutsideBand) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    const auto net = nnue::Network::make_test_random(11);
    bool any_inside = false;
    for (std::size_t f = 0; f < nnue::kNumPawnPairFeatures; ++f) {
        const std::int16_t* row = net->ft_row(nnue::kPawnPairRowBase + f);
        for (std::size_t i = 0; i < nnue::kFtDim; ++i) {
            if (i < nnue::kPawnBandDim) {
                any_inside = any_inside || row[i] != 0;
            } else {
                ASSERT_EQ(row[i], 0) << "row " << f << " index " << i;
            }
        }
    }
    EXPECT_TRUE(any_inside);
}

TEST(NnueFormatV3Test, WeightOutsideBandIsRefused) {
    if constexpr (!nnue::kPawnPairs) GTEST_SKIP() << "pawn-pair build only";
    if constexpr (nnue::kPawnBandDim >= nnue::kFtDim) GTEST_SKIP() << "band covers the whole row";
    const auto good = nnue::Network::make_test_random(13);
    nnue::Network bad = *good;
    const std::size_t f = nnue::kNumPawnPairFeatures - 1U;
    bad.ft_weights[(nnue::kPawnPairRowBase + f) * nnue::kFtRowStride + nnue::kPawnBandDim] = 1;
    // serialize() hashes the payload it writes, so the SHA-256 field is consistent and the
    // loader reaches the band check.
    const std::vector<std::uint8_t> bytes = bad.serialize();
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_EQ(loaded.error(),
              "pawn-pair row " + std::to_string(f) + " has a weight outside the pawn band");

    // The unmodified net still loads.
    EXPECT_TRUE(nnue::Network::load_from_bytes(good->serialize()));
}

TEST(NnueFormatV3Test, UnknownVersionIsStillUnsupported) {
    // Version 5 (Quad-4b) is the newest known version; 6 is unknown to every build.
    const std::vector<std::uint8_t> bytes = make_header(6);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_NE(loaded.error().find("unsupported network version 6"), std::string::npos)
        << loaded.error();
}

TEST(NnueFormatV3Test, DefaultBuildStillWritesItsOldVersion) {
    if constexpr (nnue::kPawnPairs || nnue::kQuad4 || nnue::kQuad4b) {
        GTEST_SKIP() << "build without pawn pairs, Quad-4 and Quad-4b only";
    }
    const auto net = nnue::Network::make_test_random(7);
    const std::vector<std::uint8_t> bytes = net->serialize();
    ASSERT_GE(bytes.size(), kHeaderBytes);
    const bool original = nnue::kFtDim == 1024 && !nnue::kThreatInputs && !nnue::kRouter;
    EXPECT_EQ(get_u32(bytes, 8), original ? 1U : 2U);
}

}  // namespace
}  // namespace mm::test
