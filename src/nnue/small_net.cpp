// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/small_net.h"

#include <algorithm>
#include <cstring>
#include <fstream>

namespace mm::nnue {
namespace {

constexpr std::array<std::uint8_t, 8> kMagic = {'M', 'M', 'S', 'M', 'A', 'L', 'L', '1'};
// magic + 7 uint32 (version, inputs, hidden, qa, qb, scale, payload bytes) + sha256
constexpr std::size_t kHeaderSize = 8 + 7 * 4 + 32;

constexpr std::size_t payload_bytes() noexcept {
    return (kSmallInputs * kSmallHidden + kSmallHidden + 2 * kSmallHidden) * sizeof(std::int16_t) +
           sizeof(std::int32_t);
}

void append_u32_le(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        buf.push_back(static_cast<std::uint8_t>((v >> shift) & 0xffU));
    }
}

std::uint32_t read_u32_le(const std::uint8_t* ptr) noexcept {
    return static_cast<std::uint32_t>(ptr[0]) | (static_cast<std::uint32_t>(ptr[1]) << 8U) |
           (static_cast<std::uint32_t>(ptr[2]) << 16U) |
           (static_cast<std::uint32_t>(ptr[3]) << 24U);
}

using LoadResult = Result<std::shared_ptr<const SmallNet>>;

}  // namespace

SmallNet::SmallNet() : ft_weights(kSmallInputs * kSmallHidden, 0) {}

bool SmallNet::within_limits() const noexcept {
    for (const std::int16_t w : ft_weights) {
        if (w > kSmallFtLimit || w < -kSmallFtLimit) return false;
    }
    for (const std::int16_t b : ft_bias) {
        if (b > kSmallFtLimit || b < -kSmallFtLimit) return false;
    }
    for (const std::int16_t w : out_weights) {
        if (w > kSmallOutLimit || w < -kSmallOutLimit) return false;
    }
    return out_bias <= kSmallBiasLimit && out_bias >= -kSmallBiasLimit;
}

int SmallNet::evaluate_features(std::span<const std::uint16_t> us,
                                std::span<const std::uint16_t> them) const noexcept {
    // Plain loops over contiguous int16 rows: the compiler vectorises them (AVX2 in the
    // engine build); the arithmetic is exact integer arithmetic, so every ISA gives one result.
    alignas(32) std::int16_t acc_us[kSmallHidden];
    alignas(32) std::int16_t acc_them[kSmallHidden];
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        acc_us[j] = ft_bias[j];
        acc_them[j] = ft_bias[j];
    }
    for (const std::uint16_t f : us) {
        const std::int16_t* row = ft_weights.data() + static_cast<std::size_t>(f) * kSmallHidden;
        for (std::size_t j = 0; j < kSmallHidden; ++j) {
            acc_us[j] = static_cast<std::int16_t>(acc_us[j] + row[j]);
        }
    }
    for (const std::uint16_t f : them) {
        const std::int16_t* row = ft_weights.data() + static_cast<std::size_t>(f) * kSmallHidden;
        for (std::size_t j = 0; j < kSmallHidden; ++j) {
            acc_them[j] = static_cast<std::int16_t>(acc_them[j] + row[j]);
        }
    }
    std::int32_t raw = out_bias;
    const std::int16_t* w_us = out_weights.data();
    const std::int16_t* w_them = out_weights.data() + kSmallHidden;
    for (std::size_t j = 0; j < kSmallHidden; ++j) {
        const std::int32_t a = std::clamp<std::int32_t>(acc_us[j], 0, kSmallQa);
        const std::int32_t b = std::clamp<std::int32_t>(acc_them[j], 0, kSmallQa);
        raw += a * w_us[j] + b * w_them[j];
    }
    const std::int64_t cp =
        static_cast<std::int64_t>(raw) * kSmallOutputScale / (kSmallQa * kSmallQb);
    return static_cast<int>(cp);
}

int SmallNet::evaluate(const Position& pos) const noexcept {
    const Color stm = pos.side_to_move();
    const Color nstm = opposite(stm);
    std::array<std::uint16_t, kSmallMaxPieces> us{};
    std::array<std::uint16_t, kSmallMaxPieces> them{};
    std::size_t n = 0;
    for (const Color c : {Color::White, Color::Black}) {
        for (std::size_t t = 0; t < 6; ++t) {
            const auto type = static_cast<PieceType>(t);
            Bitboard bb = pos.pieces(c, type);
            while (bb != 0 && n < kSmallMaxPieces) {
                const auto sq = static_cast<Square>(std::countr_zero(bb));
                bb &= bb - 1;
                us[n] = static_cast<std::uint16_t>(small_feature_index(stm, c, type, sq));
                them[n] = static_cast<std::uint16_t>(small_feature_index(nstm, c, type, sq));
                ++n;
            }
        }
    }
    return evaluate_features(std::span<const std::uint16_t>(us.data(), n),
                             std::span<const std::uint16_t>(them.data(), n));
}

std::vector<std::uint8_t> SmallNet::serialize() const {
    std::vector<std::uint8_t> payload;
    payload.reserve(payload_bytes());
    const auto append = [&payload](const void* data, std::size_t bytes) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        payload.insert(payload.end(), p, p + bytes);
    };
    append(ft_weights.data(), ft_weights.size() * sizeof(std::int16_t));
    append(ft_bias.data(), ft_bias.size() * sizeof(std::int16_t));
    append(out_weights.data(), out_weights.size() * sizeof(std::int16_t));
    append(&out_bias, sizeof(out_bias));

    const util::Sha256Digest digest = util::sha256(payload);
    std::vector<std::uint8_t> out;
    out.reserve(kHeaderSize + payload.size());
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    append_u32_le(out, kSmallFormatVersion);
    append_u32_le(out, static_cast<std::uint32_t>(kSmallInputs));
    append_u32_le(out, static_cast<std::uint32_t>(kSmallHidden));
    append_u32_le(out, static_cast<std::uint32_t>(kSmallQa));
    append_u32_le(out, static_cast<std::uint32_t>(kSmallQb));
    append_u32_le(out, static_cast<std::uint32_t>(kSmallOutputScale));
    append_u32_le(out, static_cast<std::uint32_t>(payload.size()));
    out.insert(out.end(), digest.begin(), digest.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

Result<void> SmallNet::save_to_file(const std::string& path) const {
    const std::vector<std::uint8_t> bytes = serialize();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return Result<void>::fail("cannot open small net file for writing: " + path);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) return Result<void>::fail("failed writing small net file: " + path);
    return Result<void>::ok();
}

Result<std::shared_ptr<const SmallNet>> SmallNet::load_from_bytes(
    std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kHeaderSize) return LoadResult::fail("small net file too short");
    if (std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        return LoadResult::fail("small net file has a bad magic (expected MMSMALL1)");
    }
    const std::uint8_t* p = bytes.data() + 8;
    const std::uint32_t version = read_u32_le(p);
    const std::uint32_t inputs = read_u32_le(p + 4);
    const std::uint32_t hidden = read_u32_le(p + 8);
    const std::uint32_t qa = read_u32_le(p + 12);
    const std::uint32_t qb = read_u32_le(p + 16);
    const std::uint32_t scale = read_u32_le(p + 20);
    const std::uint32_t size = read_u32_le(p + 24);
    if (version != kSmallFormatVersion) {
        return LoadResult::fail("unsupported small net version " + std::to_string(version));
    }
    if (inputs != kSmallInputs || hidden != kSmallHidden ||
        qa != static_cast<std::uint32_t>(kSmallQa) ||
        qb != static_cast<std::uint32_t>(kSmallQb) ||
        scale != static_cast<std::uint32_t>(kSmallOutputScale)) {
        return LoadResult::fail("small net dimensions or quantisation do not match this engine");
    }
    if (size != payload_bytes() || bytes.size() != kHeaderSize + size) {
        return LoadResult::fail("small net payload size mismatch");
    }
    util::Sha256Digest stored{};
    std::memcpy(stored.data(), bytes.data() + 8 + 7 * 4, stored.size());
    const std::span<const std::uint8_t> payload = bytes.subspan(kHeaderSize, size);
    if (util::sha256(payload) != stored) return LoadResult::fail("small net SHA-256 mismatch");

    auto net = std::make_shared<SmallNet>();
    const std::uint8_t* cur = payload.data();
    const auto take = [&cur](void* dst, std::size_t n) {
        std::memcpy(dst, cur, n);
        cur += n;
    };
    take(net->ft_weights.data(), net->ft_weights.size() * sizeof(std::int16_t));
    take(net->ft_bias.data(), net->ft_bias.size() * sizeof(std::int16_t));
    take(net->out_weights.data(), net->out_weights.size() * sizeof(std::int16_t));
    take(&net->out_bias, sizeof(net->out_bias));
    net->payload_sha256 = stored;
    if (!net->within_limits()) {
        return LoadResult::fail("small net weights exceed the overflow-safe range");
    }
    return LoadResult::ok(std::shared_ptr<const SmallNet>(std::move(net)));
}

Result<std::shared_ptr<const SmallNet>> SmallNet::load_from_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return LoadResult::fail("failed to open small net file: " + path);
    const auto end_pos = in.tellg();
    if (end_pos <= 0) return LoadResult::fail("small net file is empty: " + path);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end_pos));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), end_pos)) {
        return LoadResult::fail("failed to read small net file: " + path);
    }
    return load_from_bytes(bytes);
}

}  // namespace mm::nnue
