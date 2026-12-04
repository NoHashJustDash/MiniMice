// SPDX-License-Identifier: AGPL-3.0-or-later
// Net file format version 4 (Quad-4 net): storage, round trip and header handling.
// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "nnue/architecture.h"
#include "nnue/network.h"
#include "util/sha256.h"

namespace mm::test {
namespace {

constexpr std::size_t kHeaderBytes = 8 + 8 * 4 + 32;  // magic + 8 uint32 + sha256
constexpr std::size_t kBlockBytesV4 = 6 * 4;
constexpr std::size_t kShaOffset = 8 + 8 * 4;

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

// Bytes of the payload of a Quad-4 net, worked out from the declared dimensions.
std::size_t quad4_payload_bytes() {
    const std::size_t ft = nnue::kNumInputFeatures * nnue::kFtDim * sizeof(std::int16_t) +
                           nnue::kFtDim * sizeof(std::int16_t) +
                           nnue::kNumInputFeatures * nnue::kNumStacks * sizeof(std::int32_t);
    const std::size_t aux = nnue::kQ4AuxRows * nnue::kQ4BandDim * sizeof(std::int16_t) +
                            nnue::kQ4AuxRows * nnue::kNumStacks * sizeof(std::int32_t);
    const std::size_t stack = nnue::kL1Dim * nnue::kActDim + nnue::kL1Dim * sizeof(std::int32_t) +
                              nnue::kL2Dim * nnue::kL1Dim + nnue::kL2Dim * sizeof(std::int32_t) +
                              nnue::kL2Dim + sizeof(std::int32_t);
    return ft + aux + nnue::kNumStacks * stack;
}

TEST(NnueFormatV4Test, VersionFourHeaderIsRefusedByName) {
    if constexpr (nnue::kQuad4) GTEST_SKIP() << "build without Quad-4 only";
    std::vector<std::uint8_t> bytes = make_header(nnue::kFormatVersionQuad4);
    put_u32(bytes, static_cast<std::uint32_t>(nnue::kFtDim));
    put_u32(bytes, nnue::kThreatInputs ? 1U : 0U);
    put_u32(bytes, nnue::kRouter ? 1U : 0U);
    put_u32(bytes, static_cast<std::uint32_t>(nnue::kNumStacks));
    put_u32(bytes, 0U);  // pawn_pairs
    put_u32(bytes, 1U);  // quad4
    ASSERT_EQ(bytes.size(), kHeaderBytes + kBlockBytesV4);

    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    const std::string& error = loaded.error();
    EXPECT_NE(error.find("architecture mismatch"), std::string::npos) << error;
    EXPECT_NE(error.find("quad4=1"), std::string::npos) << error;
    EXPECT_EQ(error.find("unsupported"), std::string::npos) << error;
}

TEST(NnueFormatV4Test, VersionFourShorterThanItsHeaderIsRefused) {
    // Header plus a block one word short.
    std::vector<std::uint8_t> bytes = make_header(nnue::kFormatVersionQuad4);
    for (int i = 0; i < 5; ++i) put_u32(bytes, 0U);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_NE(loaded.error().find("smaller than the version 4 header"), std::string::npos)
        << loaded.error();
}

// Version 5 (Quad-4b) is known to every build (nnue_format_v5_test.cpp); 6 is not.
TEST(NnueFormatV4Test, VersionSixIsUnsupported) {
    const std::vector<std::uint8_t> bytes = make_header(6);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_NE(loaded.error().find("unsupported network version 6"), std::string::npos)
        << loaded.error();
}

TEST(NnueFormatV4Test, WritesVersionFourWithItsBlock) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(7);
    const std::vector<std::uint8_t> bytes = net->serialize();
    ASSERT_GE(bytes.size(), kHeaderBytes + kBlockBytesV4);
    EXPECT_EQ(get_u32(bytes, 8), nnue::kFormatVersionQuad4);
    EXPECT_EQ(get_u32(bytes, kHeaderBytes), static_cast<std::uint32_t>(nnue::kFtDim));
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 4), 0U);  // threats
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 8), 0U);  // router
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 12), static_cast<std::uint32_t>(nnue::kNumStacks));
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 16), 0U);  // pawn_pairs
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 20), 1U);  // quad4
}

TEST(NnueFormatV4Test, FileSizeIsHeaderBlockAndPayload) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(3);
    const std::vector<std::uint8_t> bytes = net->serialize();
    EXPECT_EQ(bytes.size(), kHeaderBytes + kBlockBytesV4 + quad4_payload_bytes());
    EXPECT_EQ(net->q4_weights.size(), nnue::kQ4AuxRows * nnue::kQ4BandDim);
    EXPECT_EQ(net->q4_psqt.size(), nnue::kQ4AuxRows * nnue::kNumStacks);
}

TEST(NnueFormatV4Test, RoundTripKeepsEverything) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(21);
    const std::vector<std::uint8_t> bytes = net->serialize();
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_TRUE(loaded) << loaded.error();
    const nnue::Network& back = *loaded.value();

    EXPECT_TRUE(back.ft_weights == net->ft_weights);
    EXPECT_TRUE(back.ft_bias == net->ft_bias);
    EXPECT_TRUE(back.psqt_weights == net->psqt_weights);
    EXPECT_TRUE(back.q4_weights == net->q4_weights);
    EXPECT_TRUE(back.q4_psqt == net->q4_psqt);
    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        EXPECT_TRUE(back.stacks[s].w1 == net->stacks[s].w1) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].b1 == net->stacks[s].b1) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].w2 == net->stacks[s].w2) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].b2 == net->stacks[s].b2) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].w3 == net->stacks[s].w3) << "stack " << s;
        EXPECT_EQ(back.stacks[s].b3, net->stacks[s].b3) << "stack " << s;
    }
    EXPECT_EQ(back.serialize(), bytes);
}

TEST(NnueFormatV4Test, RandomTestNetHasEmptyForeignBands) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto net = nnue::Network::make_test_random(11);
    bool any_own_band = false;
    for (std::size_t f = 0; f < nnue::kNumFeatures; ++f) {
        const std::size_t own = nnue::quad4_quadrant(static_cast<Square>(f % 64U));
        const std::int16_t* row = net->ft_row(f);
        for (std::size_t q = 0; q < nnue::kQ4NumQuadrants; ++q) {
            for (std::size_t k = 0; k < nnue::kQ4BandDim; ++k) {
                const std::int16_t w = row[nnue::quad4_band_slot(q, k)];
                if (q == own) {
                    any_own_band = any_own_band || w != 0;
                } else {
                    ASSERT_EQ(w, 0) << "row " << f << " band " << q << " value " << k;
                }
            }
        }
    }
    EXPECT_TRUE(any_own_band);

    bool any_aux = false;
    for (const std::int16_t w : net->q4_weights) {
        if (w != 0) {
            any_aux = true;
            break;
        }
    }
    EXPECT_TRUE(any_aux);
}

TEST(NnueFormatV4Test, ForeignBandWeightIsRefused) {
    if constexpr (!nnue::kQuad4) GTEST_SKIP() << "Quad-4 build only";
    const auto good = nnue::Network::make_test_random(13);
    std::vector<std::uint8_t> bytes = good->serialize();

    // Piece row 0 is on view square 0 (quadrant HK), so band HF (1) is foreign to it. Set value
    // 0 of that band to 1 in the file's payload and recompute the SHA-256 in the header, so the
    // loader reaches the band check.
    const std::size_t payload_start = kHeaderBytes + kBlockBytesV4;
    const std::size_t index = nnue::quad4_band_slot(1, 0);
    const std::size_t at = payload_start + index * sizeof(std::int16_t);
    ASSERT_LT(at + 1U, bytes.size());
    bytes[at] = 1U;
    bytes[at + 1U] = 0U;
    const util::Sha256Digest digest = util::sha256(
        std::span<const std::uint8_t>(bytes.data() + payload_start, bytes.size() - payload_start));
    std::memcpy(bytes.data() + kShaOffset, digest.data(), digest.size());

    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_EQ(loaded.error(), "piece row 0 has a weight outside its quadrant's band");

    // The unmodified net still loads.
    EXPECT_TRUE(nnue::Network::load_from_bytes(good->serialize()));
}

}  // namespace
}  // namespace mm::test
