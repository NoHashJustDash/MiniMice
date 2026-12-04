// SPDX-License-Identifier: AGPL-3.0-or-later
// Net file format version 5 (Quad-4b net): storage, round trip and header handling, in every
// build. Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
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
constexpr std::size_t kBlockBytesV5 = 6 * 4;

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

// The 72-byte header of this build's dimensions with the given version. The SHA-256 field is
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

// Header of `version` followed by an architecture block of `words` fields: this build's ft_dim,
// threats, router and stacks, then pawn_pairs and quad4 as given (as many as `words` allows).
std::vector<std::uint8_t> make_header_with_block(std::uint32_t version, std::size_t words,
                                                 std::uint32_t pawn_pairs, std::uint32_t quad4) {
    std::vector<std::uint8_t> bytes = make_header(version);
    const std::array<std::uint32_t, 6> fields = {
        static_cast<std::uint32_t>(nnue::kFtDim), nnue::kThreatInputs ? 1U : 0U,
        nnue::kRouter ? 1U : 0U, static_cast<std::uint32_t>(nnue::kNumStacks), pawn_pairs, quad4};
    for (std::size_t i = 0; i < words && i < fields.size(); ++i) put_u32(bytes, fields[i]);
    return bytes;
}

// Bytes of the payload of a Quad-4b net, worked out from the contract's numbers (section 2.2):
// piece rows 7,680 x 768 int16, bias 1,024 int16, PSQT 7,680 x 8 int32, band rows 17,184 x 64
// int8, then the eight stacks.
std::size_t quad4b_payload_bytes() {
    const std::size_t ft = std::size_t{7680} * 768 * sizeof(std::int16_t) +
                           std::size_t{1024} * sizeof(std::int16_t) +
                           std::size_t{7680} * 8 * sizeof(std::int32_t);
    const std::size_t band = std::size_t{17184} * 64;
    const std::size_t stack = nnue::kL1Dim * nnue::kActDim + nnue::kL1Dim * sizeof(std::int32_t) +
                              nnue::kL2Dim * nnue::kL1Dim + nnue::kL2Dim * sizeof(std::int32_t) +
                              nnue::kL2Dim + sizeof(std::int32_t);
    return ft + band + nnue::kNumStacks * stack;
}

// Position of `needle` in `error` after the "this engine is built for [" marker, or npos.
std::size_t find_in_engine_part(const std::string& error, const std::string& needle) {
    const std::size_t marker = error.find("this engine is built for [");
    if (marker == std::string::npos) return std::string::npos;
    return error.find(needle, marker);
}

// ---------------------------------------------------------------------------------------------
// Every build
// ---------------------------------------------------------------------------------------------

TEST(NnueFormatV5Test, VersionFiveHeaderIsRefusedByNameOutsideQuad4b) {
    if constexpr (nnue::kQuad4b) GTEST_SKIP() << "build without Quad-4b only";
    const std::vector<std::uint8_t> bytes =
        make_header_with_block(nnue::kFormatVersionQuad4b, 6, 0U, 2U);
    ASSERT_EQ(bytes.size(), kHeaderBytes + kBlockBytesV5);

    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    const std::string& error = loaded.error();
    EXPECT_NE(error.find("architecture mismatch"), std::string::npos) << error;
    EXPECT_NE(error.find("quad4=2"), std::string::npos) << error;
    EXPECT_EQ(find_in_engine_part(error, "quad4=2"), std::string::npos) << error;
    EXPECT_EQ(error.find("unsupported"), std::string::npos) << error;
}

TEST(NnueFormatV5Test, VersionFiveShorterThanItsHeaderIsRefused) {
    // Header plus a block one word short.
    const std::vector<std::uint8_t> bytes =
        make_header_with_block(nnue::kFormatVersionQuad4b, 5, 0U, 2U);
    ASSERT_EQ(bytes.size(), kHeaderBytes + kBlockBytesV5 - 4U);
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_FALSE(loaded);
    EXPECT_NE(loaded.error().find("smaller than the version 5 header"), std::string::npos)
        << loaded.error();
}

TEST(NnueFormatV5Test, VersionSixIsUnsupported) {
    // With and without a block: the version is checked first.
    for (const std::size_t words : {std::size_t{0}, std::size_t{6}}) {
        const std::vector<std::uint8_t> bytes = make_header_with_block(6, words, 0U, 2U);
        const auto loaded = nnue::Network::load_from_bytes(bytes);
        ASSERT_FALSE(loaded);
        EXPECT_NE(loaded.error().find("unsupported network version 6"), std::string::npos)
            << loaded.error();
    }
}

// A version number that does not belong to the architecture block (a relabelled file) is
// refused in every build, before the payload is read with the wrong layout: version 4 is quad4 = 1
// and only it, version 5 is quad4 = 2 and only it.
TEST(NnueFormatV5Test, VersionAndArchitectureMustAgree) {
    struct Case {
        std::uint32_t version;
        std::uint32_t quad4;
    };
    const std::array<Case, 4> cases = {{
        {nnue::kFormatVersionQuad4, 2U},
        {nnue::kFormatVersionQuad4, 0U},
        {nnue::kFormatVersionQuad4b, 1U},
        {nnue::kFormatVersionQuad4b, 0U},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE("version " + std::to_string(c.version) + " quad4 " + std::to_string(c.quad4));
        const std::vector<std::uint8_t> bytes = make_header_with_block(c.version, 6, 0U, c.quad4);
        const auto loaded = nnue::Network::load_from_bytes(bytes);
        ASSERT_FALSE(loaded);
        EXPECT_NE(loaded.error().find("does not match its architecture"), std::string::npos)
            << loaded.error();
    }
}

TEST(NnueFormatV5Test, NetStorageMatchesTheBuild) {
    const auto net = std::make_unique<nnue::Network>();
    EXPECT_EQ(net->ft_weights.size(), nnue::kNumInputFeatures * nnue::kFtRowStride);
    if constexpr (nnue::kQuad4b) {
        EXPECT_EQ(nnue::kFtRowStride, 768U);
        EXPECT_EQ(net->q4b_weights.size(), nnue::kQ4bRows * nnue::kQ4BandDim);
        EXPECT_TRUE(net->q4_weights.empty());
        EXPECT_TRUE(net->q4_psqt.empty());
    } else {
        EXPECT_EQ(nnue::kFtRowStride, nnue::kFtDim);
        EXPECT_TRUE(net->q4b_weights.empty());
    }
}

// ---------------------------------------------------------------------------------------------
// Quad-4b build
// ---------------------------------------------------------------------------------------------

TEST(NnueFormatV5Test, Quad4bBuildRefusesEveryOlderArchitectureByName) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    struct Case {
        std::uint32_t version;
        std::size_t words;
        std::uint32_t pawn_pairs;
        std::uint32_t quad4;
        const char* file_quad4;
    };
    const std::array<Case, 4> cases = {{
        {nnue::kFormatVersionBaseline, 0, 0U, 0U, "quad4=0"},
        {nnue::kFormatVersionExtended, 4, 0U, 0U, "quad4=0"},
        {nnue::kFormatVersionPawnPairs, 5, 1U, 0U, "quad4=0"},
        {nnue::kFormatVersionQuad4, 6, 0U, 1U, "quad4=1"},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE("version " + std::to_string(c.version));
        const std::vector<std::uint8_t> bytes =
            make_header_with_block(c.version, c.words, c.pawn_pairs, c.quad4);
        const auto loaded = nnue::Network::load_from_bytes(bytes);
        ASSERT_FALSE(loaded);
        const std::string& error = loaded.error();
        EXPECT_NE(error.find("architecture mismatch"), std::string::npos) << error;
        EXPECT_NE(error.find(c.file_quad4), std::string::npos) << error;
        EXPECT_NE(find_in_engine_part(error, "quad4=2"), std::string::npos) << error;
        EXPECT_EQ(error.find("unsupported"), std::string::npos) << error;
    }
}

TEST(NnueFormatV5Test, WritesVersionFiveWithItsBlock) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(7);
    const std::vector<std::uint8_t> bytes = net->serialize();
    ASSERT_GE(bytes.size(), kHeaderBytes + kBlockBytesV5);
    EXPECT_EQ(get_u32(bytes, 8), nnue::kFormatVersionQuad4b);
    EXPECT_EQ(get_u32(bytes, 8), 5U);
    EXPECT_EQ(get_u32(bytes, kHeaderBytes), 1024U);     // ft_dim
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 4), 0U);    // threats
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 8), 0U);    // router
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 12), 8U);   // num_stacks
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 16), 0U);   // pawn_pairs
    EXPECT_EQ(get_u32(bytes, kHeaderBytes + 20), 2U);   // quad4
}

TEST(NnueFormatV5Test, FileSizeIsHeaderBlockAndPayload) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(3);
    const std::vector<std::uint8_t> bytes = net->serialize();
    EXPECT_EQ(bytes.size(), kHeaderBytes + kBlockBytesV5 + quad4b_payload_bytes());
    EXPECT_EQ(net->ft_weights.size(), std::size_t{7680} * 768);
    EXPECT_EQ(net->q4b_weights.size(), std::size_t{17184} * 64);
}

TEST(NnueFormatV5Test, RoundTripKeepsEverything) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(21);
    const std::vector<std::uint8_t> bytes = net->serialize();
    const auto loaded = nnue::Network::load_from_bytes(bytes);
    ASSERT_TRUE(loaded) << loaded.error();
    const nnue::Network& back = *loaded.value();

    EXPECT_TRUE(back.ft_weights == net->ft_weights);
    EXPECT_TRUE(back.ft_bias == net->ft_bias);
    EXPECT_TRUE(back.psqt_weights == net->psqt_weights);
    EXPECT_TRUE(back.q4b_weights == net->q4b_weights);
    for (std::size_t s = 0; s < nnue::kNumStacks; ++s) {
        EXPECT_TRUE(back.stacks[s].w1 == net->stacks[s].w1) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].b1 == net->stacks[s].b1) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].w2 == net->stacks[s].w2) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].b2 == net->stacks[s].b2) << "stack " << s;
        EXPECT_TRUE(back.stacks[s].w3 == net->stacks[s].w3) << "stack " << s;
        EXPECT_EQ(back.stacks[s].b3, net->stacks[s].b3) << "stack " << s;
    }
    EXPECT_TRUE(back.has_derived_layout());
    EXPECT_EQ(back.payload_sha256, net->payload_sha256);
    EXPECT_EQ(back.serialize(), bytes);
}

TEST(NnueFormatV5Test, RandomTestNetDrawsBandRowsInRange) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(11);
    bool any_negative = false;
    bool any_positive = false;
    for (const std::int8_t w : net->q4b_weights) {
        ASSERT_GE(w, -100);
        ASSERT_LE(w, 100);
        any_negative = any_negative || w < 0;
        any_positive = any_positive || w > 0;
    }
    EXPECT_TRUE(any_negative);
    EXPECT_TRUE(any_positive);

    bool any_piece_weight = false;
    for (const std::int16_t w : net->ft_weights) {
        if (w != 0) {
            any_piece_weight = true;
            break;
        }
    }
    EXPECT_TRUE(any_piece_weight);

    // Deterministic for a seed, different between seeds.
    EXPECT_EQ(nnue::Network::make_test_random(11)->serialize(), net->serialize());
    EXPECT_FALSE(nnue::Network::make_test_random(12)->q4b_weights == net->q4b_weights);
}

TEST(NnueFormatV5Test, TruncatedOrAlteredPayloadIsRefused) {
    if constexpr (!nnue::kQuad4b) GTEST_SKIP() << "Quad-4b build only";
    const auto net = nnue::Network::make_test_random(13);
    const std::vector<std::uint8_t> bytes = net->serialize();

    std::vector<std::uint8_t> truncated = bytes;
    truncated.pop_back();
    const auto short_load = nnue::Network::load_from_bytes(truncated);
    ASSERT_FALSE(short_load);
    EXPECT_NE(short_load.error().find("byte size mismatch"), std::string::npos)
        << short_load.error();

    // One byte of the first band row changed without updating the SHA-256.
    std::vector<std::uint8_t> altered = bytes;
    const std::size_t band_start = kHeaderBytes + kBlockBytesV5 +
                                   std::size_t{7680} * 768 * sizeof(std::int16_t) +
                                   std::size_t{1024} * sizeof(std::int16_t) +
                                   std::size_t{7680} * 8 * sizeof(std::int32_t);
    ASSERT_LT(band_start, altered.size());
    altered[band_start] = static_cast<std::uint8_t>(altered[band_start] ^ 0x01U);
    const auto altered_load = nnue::Network::load_from_bytes(altered);
    ASSERT_FALSE(altered_load);
    EXPECT_NE(altered_load.error().find("SHA-256"), std::string::npos) << altered_load.error();

    // The band rows really start there: the first byte read back is band row 0, value 0.
    EXPECT_EQ(static_cast<std::int8_t>(bytes[band_start]), net->q4b_row(0)[0]);

    EXPECT_TRUE(nnue::Network::load_from_bytes(bytes));
}

}  // namespace
}  // namespace mm::test
