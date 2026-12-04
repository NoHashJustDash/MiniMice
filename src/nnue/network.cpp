// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/network.h"

#include <cstring>
#include <fstream>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace mm::nnue {

// Technique: transparent huge pages for large, randomly read weight tables (madvise before
// first touch, so the first faults can already be served with 2 MiB pages).
void advise_huge_pages(void* ptr, std::size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // A hint: with transparent huge pages disabled, or unsupported, the call fails harmlessly.
    (void)madvise(ptr, bytes, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

namespace {

constexpr std::array<std::uint8_t, 8> kMagic = {'M', 'M', 'N', 'N', 'U', 'E', '\0', '\0'};
constexpr std::size_t kHeaderSize = 8 + 8 * 4 + 32;  // magic + 8 uint32 dims/ver + sha256 = 72 bytes
// Format version 2: architecture block (ft_dim, threats, router, num_stacks; 4 x uint32 LE)
// between the 72-byte header and the payload.
// Format version 3 (pawn-pair inputs): the same four fields, then pawn_pairs (5 x uint32 LE).
// Version 1 has no block (the original architecture). Versions 1 and 2 are written exactly as
// before; every build reads all versions and refuses a file of another architecture by name.
// Format version 4 (Quad-4 net): the same five fields, then quad4 (6 x uint32 LE); the payload
// gains q4_weights and q4_psqt between the PSQT weights and the stacks.
// Format version 5 (Quad-4b net): the version 4 block with quad4 = 2; the piece rows of
// ft_weights are kFtRowStride = 768 values (trunk only), and the payload gains q4b_weights
// (int8 band rows) between the PSQT weights and the stacks.
constexpr std::size_t kArchBlockSize = 4 * 4;
constexpr std::size_t kArchBlockSizeV3 = 5 * 4;
constexpr std::size_t kArchBlockSizeV4 = 6 * 4;
constexpr std::size_t kArchBlockSizeV5 = 6 * 4;

// True when the compiled architecture is the original one, which is stored as format version 1.
// (A pawn-pair, Quad-4 or Quad-4b build is never stored as version 1 or 2: see kWrittenVersion.)
constexpr bool kDefaultArchitecture = kFtDim == 1024 && !kThreatInputs && !kRouter;

// Version this build writes.
constexpr std::uint32_t kWrittenVersion =
    kQuad4b ? kFormatVersionQuad4b
            : (kQuad4 ? kFormatVersionQuad4
                      : (kPawnPairs ? kFormatVersionPawnPairs
                                    : (kDefaultArchitecture ? kFormatVersionBaseline
                                                            : kFormatVersionExtended)));

// The architecture block's quad4 field: 0 none, 1 Quad-4, 2 Quad-4b.
constexpr std::uint32_t kQuad4Field = kQuad4b ? 2U : (kQuad4 ? 1U : 0U);

struct ArchDescription {
    std::uint32_t ft_dim = 0;
    std::uint32_t threats = 0;
    std::uint32_t router = 0;
    std::uint32_t num_stacks = 0;
    std::uint32_t pawn_pairs = 0;
    std::uint32_t quad4 = 0;
};

constexpr ArchDescription compiled_architecture() noexcept {
    return ArchDescription{static_cast<std::uint32_t>(kFtDim), kThreatInputs ? 1U : 0U,
                           kRouter ? 1U : 0U, static_cast<std::uint32_t>(kNumStacks),
                           kPawnPairs ? 1U : 0U, kQuad4Field};
}

std::string describe(const ArchDescription& a) {
    return "ft_dim=" + std::to_string(a.ft_dim) + " threats=" + std::to_string(a.threats) +
           " router=" + std::to_string(a.router) + " stacks=" + std::to_string(a.num_stacks) +
           " pawn_pairs=" + std::to_string(a.pawn_pairs) + " quad4=" + std::to_string(a.quad4);
}

constexpr std::size_t expected_payload_bytes() noexcept {
    const std::size_t ft_w_bytes = kNumInputFeatures * kFtRowStride * sizeof(std::int16_t);
    const std::size_t ft_b_bytes = kFtDim * sizeof(std::int16_t);
    const std::size_t psqt_bytes = kNumInputFeatures * kNumStacks * sizeof(std::int32_t);
    const std::size_t one_stack = kL1Dim * kActDim * sizeof(std::int8_t) +
                                  kL1Dim * sizeof(std::int32_t) +
                                  kL2Dim * kL1Dim * sizeof(std::int8_t) +
                                  kL2Dim * sizeof(std::int32_t) +
                                  kL2Dim * sizeof(std::int8_t) + sizeof(std::int32_t);
    const std::size_t router_bytes =
        kRouter ? kNumStacks * kActDim * sizeof(std::int8_t) + kNumStacks * sizeof(std::int32_t) : 0;
    const std::size_t q4_bytes =
        kQuad4 ? kQ4AuxRows * kQ4BandDim * sizeof(std::int16_t) +
                     kQ4AuxRows * kNumStacks * sizeof(std::int32_t)
               : 0;
    const std::size_t q4b_bytes = kQuad4b ? kQ4bRows * kQ4BandDim * sizeof(std::int8_t) : 0;
    return ft_w_bytes + ft_b_bytes + psqt_bytes + q4_bytes + q4b_bytes + kNumStacks * one_stack +
           router_bytes;
}

void append_u32_le(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xffU));
    buf.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xffU));
}

std::uint32_t read_u32_le(const std::uint8_t* ptr) noexcept {
    return static_cast<std::uint32_t>(ptr[0]) | (static_cast<std::uint32_t>(ptr[1]) << 8U) |
           (static_cast<std::uint32_t>(ptr[2]) << 16U) |
           (static_cast<std::uint32_t>(ptr[3]) << 24U);
}

template <class T>
void append_raw(std::vector<std::uint8_t>& buf, const T* data, std::size_t count) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(data);
    buf.insert(buf.end(), bytes, bytes + count * sizeof(T));
}

template <class T>
void read_raw(const std::uint8_t*& cursor, T* data, std::size_t count) noexcept {
    const std::size_t nbytes = count * sizeof(T);
    std::memcpy(data, cursor, nbytes);
    cursor += nbytes;
}

[[maybe_unused]] bool validate_router_bounds(const RouterWeights& router) noexcept {
    for (const auto& row : router.w) {
        for (const std::int8_t w : row) {
            if (w < -127) return false;
        }
    }
    return true;
}

bool validate_int8_bounds(const StackWeights& stack) noexcept {
    for (const auto& row : stack.w1) {
        for (const std::int8_t w : row) {
            if (w < -127) return false;
        }
    }
    for (const auto& row : stack.w2) {
        for (const std::int8_t w : row) {
            if (w < -127) return false;
        }
    }
    for (const std::int8_t w : stack.w3) {
        if (w < -127) return false;
    }
    return true;
}

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

}  // namespace

Network::Network()
    : ft_weights(kNumInputFeatures * kFtRowStride, 0),
      psqt_weights(kNumInputFeatures * kNumStacks, 0),
      q4_weights(kQuad4 ? kQ4AuxRows * kQ4BandDim : 0U, 0),
      q4_psqt(kQuad4 ? kQ4AuxRows * kNumStacks : 0U, 0),
      q4b_weights(kQuad4b ? kQ4bRows * kQ4BandDim : 0U, 0) {}

// Technique: column-major (input-chunk-major) first-layer weights so that one 4-byte input chunk
// selects one contiguous 64-byte column, the layout needed to skip all-zero input chunks in a
// sparse affine layer, Chessprogramming wiki ("NNUE", sparse input handling).
void Network::build_derived_layout() noexcept {
    for (auto& stack : stacks) {
        for (std::size_t chunk = 0; chunk < kInputChunks; ++chunk) {
            for (std::size_t out = 0; out < kL1Dim; ++out) {
                for (std::size_t byte = 0; byte < 4; ++byte) {
                    stack.w1_cols[StackWeights::w1_col_index(chunk, out, byte)] =
                        stack.w1[out][chunk * 4U + byte];
                }
            }
        }
    }
    derived_layout_ready_ = true;
}

std::vector<std::uint8_t> Network::serialize() const {
    const std::size_t payload_size = expected_payload_bytes();
    std::vector<std::uint8_t> payload;
    payload.reserve(payload_size);

    append_raw(payload, ft_weights.data(), ft_weights.size());
    append_raw(payload, ft_bias.data(), ft_bias.size());
    append_raw(payload, psqt_weights.data(), psqt_weights.size());
    if constexpr (kQuad4) {
        append_raw(payload, q4_weights.data(), q4_weights.size());
        append_raw(payload, q4_psqt.data(), q4_psqt.size());
    }
    if constexpr (kQuad4b) {
        append_raw(payload, q4b_weights.data(), q4b_weights.size());
    }

    for (const auto& stack : stacks) {
        for (const auto& row : stack.w1) append_raw(payload, row.data(), row.size());
        append_raw(payload, stack.b1.data(), stack.b1.size());
        for (const auto& row : stack.w2) append_raw(payload, row.data(), row.size());
        append_raw(payload, stack.b2.data(), stack.b2.size());
        append_raw(payload, stack.w3.data(), stack.w3.size());
        append_raw(payload, &stack.b3, 1);
    }

    // Router (kRouter only): int8 w[kNumStacks][kActDim], then int32 b[kNumStacks].
    if constexpr (kRouter) {
        for (const auto& row : router.w) append_raw(payload, row.data(), row.size());
        append_raw(payload, router.b.data(), router.b.size());
    }

    const util::Sha256Digest digest = util::sha256(payload);

    std::vector<std::uint8_t> out;
    static_assert(kArchBlockSizeV5 >= kArchBlockSizeV4, "the largest block is version 5's");
    out.reserve(kHeaderSize + kArchBlockSizeV5 + payload.size());
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    append_u32_le(out, kWrittenVersion);
    append_u32_le(out, static_cast<std::uint32_t>(kNumKingBuckets));
    append_u32_le(out, static_cast<std::uint32_t>(kNumFeatures));
    append_u32_le(out, static_cast<std::uint32_t>(kFtDim));
    append_u32_le(out, static_cast<std::uint32_t>(kNumStacks));
    append_u32_le(out, static_cast<std::uint32_t>(kL1Dim));
    append_u32_le(out, static_cast<std::uint32_t>(kL2Dim));
    append_u32_le(out, 0U);  // flags (reserved)
    out.insert(out.end(), digest.begin(), digest.end());
    if constexpr (!kDefaultArchitecture || kPawnPairs || kQuad4 || kQuad4b) {
        const ArchDescription arch = compiled_architecture();
        append_u32_le(out, arch.ft_dim);
        append_u32_le(out, arch.threats);
        append_u32_le(out, arch.router);
        append_u32_le(out, arch.num_stacks);
        if constexpr (kPawnPairs || kQuad4 || kQuad4b) append_u32_le(out, arch.pawn_pairs);
        if constexpr (kQuad4 || kQuad4b) append_u32_le(out, arch.quad4);
    }
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

Result<std::shared_ptr<const Network>> Network::load_from_bytes(
    std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kHeaderSize) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network buffer is smaller than header");
    }
    if (std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        return Result<std::shared_ptr<const Network>>::fail("invalid network magic header");
    }

    const std::uint32_t version = read_u32_le(bytes.data() + 8);
    if (version != kFormatVersionBaseline && version != kFormatVersionExtended &&
        version != kFormatVersionPawnPairs && version != kFormatVersionQuad4 &&
        version != kFormatVersionQuad4b) {
        return Result<std::shared_ptr<const Network>>::fail(
            "unsupported network version " + std::to_string(version));
    }

    const std::uint32_t buckets = read_u32_le(bytes.data() + 12);
    const std::uint32_t features = read_u32_le(bytes.data() + 16);
    const std::uint32_t ft_dim = read_u32_le(bytes.data() + 20);
    const std::uint32_t stacks_n = read_u32_le(bytes.data() + 24);
    const std::uint32_t l1_dim = read_u32_le(bytes.data() + 28);
    const std::uint32_t l2_dim = read_u32_le(bytes.data() + 32);
    const std::uint32_t flags = read_u32_le(bytes.data() + 36);

    // Architecture of the file: version 1 is always the original architecture (the ft_dim header
    // field is still honoured so a mismatch is reported by name); versions 2 to 5 carry a block
    // (version 3 adds pawn_pairs, versions 4 and 5 add quad4; absent fields are 0).
    ArchDescription file_arch{ft_dim, 0U, 0U, stacks_n, 0U, 0U};
    std::size_t header_total = kHeaderSize;
    if (version == kFormatVersionExtended || version == kFormatVersionPawnPairs ||
        version == kFormatVersionQuad4 || version == kFormatVersionQuad4b) {
        const bool is_v5 = version == kFormatVersionQuad4b;
        const bool is_v4 = version == kFormatVersionQuad4;
        const bool is_v3 = version == kFormatVersionPawnPairs;
        const std::size_t block_size =
            is_v5 ? kArchBlockSizeV5
                  : (is_v4 ? kArchBlockSizeV4 : (is_v3 ? kArchBlockSizeV3 : kArchBlockSize));
        if (bytes.size() < kHeaderSize + block_size) {
            return Result<std::shared_ptr<const Network>>::fail(
                is_v5 ? "network buffer is smaller than the version 5 header"
                      : (is_v4 ? "network buffer is smaller than the version 4 header"
                               : (is_v3 ? "network buffer is smaller than the version 3 header"
                                        : "network buffer is smaller than the version 2 header")));
        }
        const std::uint8_t* block = bytes.data() + kHeaderSize;
        file_arch.ft_dim = read_u32_le(block);
        file_arch.threats = read_u32_le(block + 4);
        file_arch.router = read_u32_le(block + 8);
        file_arch.num_stacks = read_u32_le(block + 12);
        if (is_v3 || is_v4 || is_v5) file_arch.pawn_pairs = read_u32_le(block + 16);
        if (is_v4 || is_v5) file_arch.quad4 = read_u32_le(block + 20);
        if (file_arch.ft_dim != ft_dim || file_arch.num_stacks != stacks_n) {
            return Result<std::shared_ptr<const Network>>::fail(
                "network header and architecture block disagree (ft_dim " +
                std::to_string(ft_dim) + " vs " + std::to_string(file_arch.ft_dim) + ", stacks " +
                std::to_string(stacks_n) + " vs " + std::to_string(file_arch.num_stacks) + ")");
        }
        header_total += block_size;
    }
    // The version number and the quad4 field must agree: version 4 is the Quad-4 net (quad4 = 1)
    // and only it, version 5 the Quad-4b net (quad4 = 2) and only it. A relabelled file is refused
    // here, before the payload is read with the layout of the wrong version.
    if ((version == kFormatVersionQuad4) != (file_arch.quad4 == 1U) ||
        (version == kFormatVersionQuad4b) != (file_arch.quad4 == 2U)) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network version " + std::to_string(version) + " does not match its architecture [" +
            describe(file_arch) + "]");
    }
    const ArchDescription want_arch = compiled_architecture();
    if (file_arch.ft_dim != want_arch.ft_dim || file_arch.threats != want_arch.threats ||
        file_arch.router != want_arch.router || file_arch.num_stacks != want_arch.num_stacks ||
        file_arch.pawn_pairs != want_arch.pawn_pairs || file_arch.quad4 != want_arch.quad4) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network architecture mismatch: file has [" + describe(file_arch) +
            "], this engine is built for [" + describe(want_arch) + "]");
    }

    if (buckets != kNumKingBuckets || features != kNumFeatures || ft_dim != kFtDim ||
        stacks_n != kNumStacks || l1_dim != kL1Dim || l2_dim != kL2Dim || flags != 0U) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network dimensions or flags do not match engine architecture");
    }

    const std::size_t payload_size = expected_payload_bytes();
    if (bytes.size() != header_total + payload_size) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network byte size mismatch (expected " + std::to_string(header_total + payload_size) +
            ", got " + std::to_string(bytes.size()) + ")");
    }

    util::Sha256Digest header_digest{};
    std::memcpy(header_digest.data(), bytes.data() + 40, header_digest.size());

    const auto payload = bytes.subspan(header_total);
    const util::Sha256Digest computed = util::sha256(payload);
    if (computed != header_digest) {
        return Result<std::shared_ptr<const Network>>::fail(
            "network SHA-256 verification failed");
    }

    auto net = std::make_shared<Network>();
    net->payload_sha256 = computed;

    const std::uint8_t* cursor = payload.data();
    read_raw(cursor, net->ft_weights.data(), net->ft_weights.size());
    read_raw(cursor, net->ft_bias.data(), net->ft_bias.size());
    read_raw(cursor, net->psqt_weights.data(), net->psqt_weights.size());
    if constexpr (kQuad4) {
        read_raw(cursor, net->q4_weights.data(), net->q4_weights.size());
        read_raw(cursor, net->q4_psqt.data(), net->q4_psqt.size());

        // A piece row feeds the band of its own square's quadrant only; the other three bands
        // must be zero, or the engine's incremental updates would disagree with the trainer.
        for (std::size_t f = 0; f < kNumFeatures; ++f) {
            const std::size_t own = quad4_quadrant(static_cast<Square>(f % 64U));
            const std::int16_t* row = net->ft_row(f);
            for (std::size_t q = 0; q < kQ4NumQuadrants; ++q) {
                if (q == own) continue;
                for (std::size_t k = 0; k < kQ4BandDim; ++k) {
                    if (row[quad4_band_slot(q, k)] != 0) {
                        return Result<std::shared_ptr<const Network>>::fail(
                            "piece row " + std::to_string(f) +
                            " has a weight outside its quadrant's band");
                    }
                }
            }
        }
    }
    // Quad-4b band rows: no constraint on their values (int8, sign-extended into int16 sums; the
    // piece rows hold the trunk only, so they have no foreign band to check).
    if constexpr (kQuad4b) {
        read_raw(cursor, net->q4b_weights.data(), net->q4b_weights.size());
    }

    // Pawn band: the pawn-pair rows may only be non-zero at the first kPawnBandDim values.
    if constexpr (kPawnPairs) {
        for (std::size_t f = 0; f < kNumPawnPairFeatures; ++f) {
            const std::int16_t* row = net->ft_row(kPawnPairRowBase + f);
            for (std::size_t i = kPawnBandDim; i < kFtDim; ++i) {
                if (row[i] != 0) {
                    return Result<std::shared_ptr<const Network>>::fail(
                        "pawn-pair row " + std::to_string(f) +
                        " has a weight outside the pawn band");
                }
            }
        }
    }

    for (auto& stack : net->stacks) {
        for (auto& row : stack.w1) read_raw(cursor, row.data(), row.size());
        read_raw(cursor, stack.b1.data(), stack.b1.size());
        for (auto& row : stack.w2) read_raw(cursor, row.data(), row.size());
        read_raw(cursor, stack.b2.data(), stack.b2.size());
        read_raw(cursor, stack.w3.data(), stack.w3.size());
        read_raw(cursor, &stack.b3, 1);
        if (!validate_int8_bounds(stack)) {
            return Result<std::shared_ptr<const Network>>::fail(
                "network contains out-of-range int8 weight (-128 is forbidden)");
        }
    }

    if constexpr (kRouter) {
        for (auto& row : net->router.w) read_raw(cursor, row.data(), row.size());
        read_raw(cursor, net->router.b.data(), net->router.b.size());
        if (!validate_router_bounds(net->router)) {
            return Result<std::shared_ptr<const Network>>::fail(
                "network router contains out-of-range int8 weight (-128 is forbidden)");
        }
    }

    net->build_derived_layout();
    return Result<std::shared_ptr<const Network>>::ok(std::move(net));
}

Result<std::shared_ptr<const Network>> Network::load_from_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return Result<std::shared_ptr<const Network>>::fail("failed to open network file: " + path);
    }
    const auto end_pos = in.tellg();
    if (end_pos <= 0) {
        return Result<std::shared_ptr<const Network>>::fail("network file is empty: " + path);
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end_pos));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), end_pos)) {
        return Result<std::shared_ptr<const Network>>::fail("failed to read network file: " + path);
    }
    return load_from_bytes(bytes);
}

std::shared_ptr<const Network> Network::make_test_random(std::uint64_t seed) {
    auto net = std::make_shared<Network>();
    std::uint64_t rng = seed;

    const auto rand_range = [&](int lo, int hi) -> int {
        const auto span = static_cast<std::uint64_t>(hi - lo + 1);
        return lo + static_cast<int>(splitmix64(rng) % span);
    };

    for (auto& w : net->ft_weights) {
        w = static_cast<std::int16_t>(rand_range(-64, 64));
    }
    // Pawn band: draw as above (so the random stream is unchanged), then empty the pawn-pair
    // rows outside the band.
    if constexpr (kPawnPairs) {
        for (std::size_t f = 0; f < kNumPawnPairFeatures; ++f) {
            std::int16_t* row = net->ft_weights.data() + (kPawnPairRowBase + f) * kFtRowStride;
            for (std::size_t i = kPawnBandDim; i < kFtRowStride; ++i) row[i] = 0;
        }
    }
    for (auto& b : net->ft_bias) {
        b = static_cast<std::int16_t>(rand_range(-32, 96));
    }
    for (auto& p : net->psqt_weights) {
        p = static_cast<std::int32_t>(rand_range(-400, 400));
    }
    for (auto& stack : net->stacks) {
        for (auto& row : stack.w1) {
            for (auto& w : row) w = static_cast<std::int8_t>(rand_range(-32, 32));
        }
        for (auto& b : stack.b1) b = static_cast<std::int32_t>(rand_range(-1024, 2048));
        for (auto& row : stack.w2) {
            for (auto& w : row) w = static_cast<std::int8_t>(rand_range(-32, 32));
        }
        for (auto& b : stack.b2) b = static_cast<std::int32_t>(rand_range(-512, 1024));
        for (auto& w : stack.w3) w = static_cast<std::int8_t>(rand_range(-64, 64));
        stack.b3 = static_cast<std::int32_t>(rand_range(-512, 512));
    }
    if constexpr (kRouter) {
        for (auto& row : net->router.w) {
            for (auto& w : row) w = static_cast<std::int8_t>(rand_range(-32, 32));
        }
        for (auto& b : net->router.b) b = static_cast<std::int32_t>(rand_range(-2048, 2048));
    }
    // Quad-4: empty the foreign bands of the piece rows (no draws, so the stream above is
    // unchanged), then draw the aux rows after everything else.
    if constexpr (kQuad4) {
        for (std::size_t f = 0; f < kNumFeatures; ++f) {
            const std::size_t own = quad4_quadrant(static_cast<Square>(f % 64U));
            std::int16_t* row = net->ft_weights.data() + f * kFtRowStride;
            for (std::size_t q = 0; q < kQ4NumQuadrants; ++q) {
                if (q == own) continue;
                for (std::size_t k = 0; k < kQ4BandDim; ++k) row[quad4_band_slot(q, k)] = 0;
            }
        }
        for (auto& w : net->q4_weights) w = static_cast<std::int16_t>(rand_range(-64, 64));
        for (auto& p : net->q4_psqt) p = static_cast<std::int32_t>(rand_range(-400, 400));
    }
    // Quad-4b: everything above is drawn as in every build (the piece rows are kFtRowStride = 768
    // values), then the int8 band rows last.
    if constexpr (kQuad4b) {
        for (auto& w : net->q4b_weights) w = static_cast<std::int8_t>(rand_range(-100, 100));
    }

    // The round trip through load_from_bytes validates the bytes and builds the derived
    // first-layer layout, so a test network is laid out exactly like a loaded one.
    const auto bytes = net->serialize();
    auto verified = load_from_bytes(bytes);
    return std::move(verified.value());
}

}  // namespace mm::nnue
