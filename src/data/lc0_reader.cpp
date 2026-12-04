// SPDX-License-Identifier: AGPL-3.0-or-later
#include "data/lc0_reader.h"

#include <zlib.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "board/attacks.h"

namespace mm::data {
namespace {

constexpr std::size_t kV6PlanesOffset = 8 + kLc0PolicySize * 4;  // 7440
constexpr std::size_t kV6SideOffset = kV6PlanesOffset + 104 * 8 + 4;  // 8276
constexpr std::size_t kV6ResultQOffset = kV6PlanesOffset + 104 * 8 + 8 + 7 * 4;  // 8308

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8U));
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
}

float read_f32_le(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = read_u32_le(p);
    float val = 0.0f;
    std::memcpy(&val, &bits, sizeof(float));
    return val;
}

constexpr bool policy_reachable(int s, int t) noexcept {
    if (s == t) return false;
    const int dx = (s % 8 > t % 8) ? (s % 8 - t % 8) : (t % 8 - s % 8);
    const int dy = (s / 8 > t / 8) ? (s / 8 - t / 8) : (t / 8 - s / 8);
    return dx == 0 || dy == 0 || dx == dy || (dx == 1 && dy == 2) || (dx == 2 && dy == 1);
}

constexpr std::array<Lc0PolicyMove, kLc0PolicySize> build_policy_table() noexcept {
    std::array<Lc0PolicyMove, kLc0PolicySize> table{};
    std::size_t idx = 0;
    for (int s = 0; s < 64; ++s) {
        for (int t = 0; t < 64; ++t) {
            if (policy_reachable(s, t)) {
                table[idx++] = Lc0PolicyMove{static_cast<Square>(s), static_cast<Square>(t), '\0'};
            }
        }
    }
    constexpr std::array<char, 3> kPromoChars = {'q', 'r', 'b'};
    for (int s = 48; s < 56; ++s) {
        for (int t = 56; t < 64; ++t) {
            const int df = (s % 8 > t % 8) ? (s % 8 - t % 8) : (t % 8 - s % 8);
            if (df <= 1) {
                for (const char ch : kPromoChars) {
                    table[idx++] = Lc0PolicyMove{static_cast<Square>(s), static_cast<Square>(t), ch};
                }
            }
        }
    }
    return table;
}

inline constexpr auto kPolicyTable = build_policy_table();

// Unpacks one 8-byte Lc0 bitboard plane (MSB-first within each byte) into a1..h8 Bitboard.
Bitboard unpack_lc0_plane(const std::uint8_t* plane_bytes) noexcept {
    Bitboard bb = 0;
    for (int rank = 0; rank < 8; ++rank) {
        const std::uint8_t byte = plane_bytes[rank];
        if (byte == 0) continue;
        for (int file = 0; file < 8; ++file) {
            if ((byte & (0x80U >> static_cast<unsigned>(file))) != 0U) {
                bb |= bit(square(file, rank));
            }
        }
    }
    return bb;
}

// Reverses ranks (rank r -> 7 - r) to convert Black-perspective Lc0 board to absolute coordinates.
Bitboard flip_vertical(Bitboard bb) noexcept {
    return ((bb & 0x00000000000000ffULL) << 56U) | ((bb & 0x000000000000ff00ULL) << 40U) |
           ((bb & 0x0000000000ff0000ULL) << 24U) | ((bb & 0x00000000ff000000ULL) << 8U) |
           ((bb & 0x000000ff00000000ULL) >> 8U) | ((bb & 0x0000ff0000000000ULL) >> 24U) |
           ((bb & 0x00ff000000000000ULL) >> 40U) | ((bb & 0xff00000000000000ULL) >> 56U);
}

// Checks whether the side-to-move king is attacked in STM-oriented bitboards.
bool stm_in_check(const std::array<Bitboard, 6>& own, const std::array<Bitboard, 6>& opp) noexcept {
    const Bitboard king_bb = own[index(PieceType::King)];
    if (king_bb == 0) return true;
    const auto ksq = static_cast<Square>(std::countr_zero(king_bb));
    Bitboard occ = 0;
    for (std::size_t i = 0; i < 6; ++i) occ |= own[i] | opp[i];

    // In STM perspective, own side plays upward (White orientation), so enemy pawns attack downward,
    // meaning enemy pawns attacking ksq stand on attacks::pawn(Color::White, ksq).
    if ((attacks::pawn(Color::White, ksq) & opp[index(PieceType::Pawn)]) != 0) return true;
    if ((attacks::knight(ksq) & opp[index(PieceType::Knight)]) != 0) return true;
    if ((attacks::king(ksq) & opp[index(PieceType::King)]) != 0) return true;
    if ((attacks::bishop(ksq, occ) & (opp[index(PieceType::Bishop)] | opp[index(PieceType::Queen)])) !=
        0) {
        return true;
    }
    if ((attacks::rook(ksq, occ) & (opp[index(PieceType::Rook)] | opp[index(PieceType::Queen)])) !=
        0) {
        return true;
    }
    return false;
}

// Minimal strict JSON helpers for Mouse-MoE's done.json and games.json schemas.
Result<std::string> read_text_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) return Result<std::string>::fail("failed to open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return Result<std::string>::ok(ss.str());
}

void skip_ws(const std::string& s, std::size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

Result<std::string> parse_json_string(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return Result<std::string>::fail("JSON parse error: expected string");
    }
    ++pos;
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\') {
            ++pos;
            if (pos >= s.size()) return Result<std::string>::fail("JSON parse error: truncated escape");
            switch (s[pos]) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(s[pos]);
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                default:
                    out.push_back(s[pos]);
                    break;
            }
            ++pos;
        } else {
            out.push_back(s[pos++]);
        }
    }
    if (pos >= s.size() || s[pos] != '"') {
        return Result<std::string>::fail("JSON parse error: unterminated string");
    }
    ++pos;
    return Result<std::string>::ok(std::move(out));
}

Result<std::uint64_t> parse_json_u64(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
        return Result<std::uint64_t>::fail("JSON parse error: expected unsigned integer");
    }
    std::uint64_t val = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        val = val * std::uint64_t{10} + static_cast<std::uint64_t>(s[pos] - '0');
        ++pos;
    }
    return Result<std::uint64_t>::ok(val);
}

Result<std::vector<std::string>> parse_json_string_array(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        return Result<std::vector<std::string>>::fail("JSON parse error: expected '['");
    }
    ++pos;
    std::vector<std::string> out;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return Result<std::vector<std::string>>::ok(std::move(out));
    }
    while (true) {
        auto item = parse_json_string(s, pos);
        if (!item) return Result<std::vector<std::string>>::fail(item.error());
        out.push_back(std::move(item.value()));
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            break;
        }
        return Result<std::vector<std::string>>::fail("JSON parse error: expected ',' or ']'");
    }
    return Result<std::vector<std::string>>::ok(std::move(out));
}

Result<std::vector<std::uint64_t>> parse_json_u64_array(const std::string& s, std::size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        return Result<std::vector<std::uint64_t>>::fail("JSON parse error: expected '['");
    }
    ++pos;
    std::vector<std::uint64_t> out;
    skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return Result<std::vector<std::uint64_t>>::ok(std::move(out));
    }
    while (true) {
        auto item = parse_json_u64(s, pos);
        if (!item) return Result<std::vector<std::uint64_t>>::fail(item.error());
        out.push_back(item.value());
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            break;
        }
        return Result<std::vector<std::uint64_t>>::fail("JSON parse error: expected ',' or ']'");
    }
    return Result<std::vector<std::uint64_t>>::ok(std::move(out));
}

bool find_json_key_value_start(const std::string& s, const std::string& key, std::size_t& out_pos) {
    const std::string needle = "\"" + key + "\"";
    std::size_t at = s.find(needle);
    while (at != std::string::npos) {
        std::size_t p = at + needle.size();
        skip_ws(s, p);
        if (p < s.size() && s[p] == ':') {
            ++p;
            skip_ws(s, p);
            out_pos = p;
            return true;
        }
        at = s.find(needle, at + 1);
    }
    return false;
}

Result<std::vector<std::uint8_t>> gunzip_buffer(const std::uint8_t* data, std::size_t size) {
    z_stream zs{};
    if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
        return Result<std::vector<std::uint8_t>>::fail("zlib inflateInit2 failed");
    }

    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(data));
    zs.avail_in = static_cast<uInt>(size);

    std::vector<std::uint8_t> out;
    out.reserve(size * 4);
    std::array<std::uint8_t, 32768> chunk{};

    int ret = Z_OK;
    while (ret == Z_OK) {
        zs.next_out = chunk.data();
        zs.avail_out = static_cast<uInt>(chunk.size());
        ret = inflate(&zs, Z_NO_FLUSH);
        const std::size_t produced = chunk.size() - zs.avail_out;
        if (produced > 0) {
            out.insert(out.end(), chunk.data(), chunk.data() + produced);
        }
    }
    inflateEnd(&zs);

    if (ret != Z_STREAM_END) {
        return Result<std::vector<std::uint8_t>>::fail("corrupt gzip stream (zlib code " +
                                                       std::to_string(ret) + ")");
    }
    return Result<std::vector<std::uint8_t>>::ok(std::move(out));
}

Result<std::uint64_t> parse_tar_octal(const char* field, std::size_t len) {
    std::size_t i = 0;
    while (i < len && (field[i] == ' ' || field[i] == '\0')) ++i;
    std::uint64_t val = 0;
    while (i < len && field[i] >= '0' && field[i] <= '7') {
        val = (val << 3U) + static_cast<std::uint64_t>(field[i] - '0');
        ++i;
    }
    return Result<std::uint64_t>::ok(val);
}

bool is_zero_block(const std::array<char, 512>& block) noexcept {
    for (const char c : block) {
        if (c != '\0') return false;
    }
    return true;
}

}  // namespace

Lc0PolicyMove decode_lc0_policy_move(std::uint16_t policy_index) noexcept {
    assert(policy_index < kLc0PolicySize);
    return kPolicyTable[policy_index];
}

// Technique: IEEE-754 binary16 to binary32 bit-level decoding.
float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1fU;
    const std::uint32_t frac = h & 0x03ffU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            // Subnormal half -> normalize to single precision.
            std::uint32_t f = frac;
            std::uint32_t e = 127 - 14;
            while ((f & 0x0400U) == 0) {
                f <<= 1U;
                --e;
            }
            f &= 0x03ffU;
            bits = sign | (e << 23U) | (f << 13U);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000U | (frac << 13U);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23U) | (frac << 13U);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

Result<NpyReader> NpyReader::open(const std::string& path, const std::string& expected_descr,
                                  std::size_t expected_cols) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return Result<NpyReader>::fail("failed to open .npy file: " + path);

    std::array<std::uint8_t, 10> prefix{};
    if (!in.read(reinterpret_cast<char*>(prefix.data()), 10)) {
        return Result<NpyReader>::fail(path + ": truncated .npy header");
    }
    constexpr std::array<std::uint8_t, 6> kNpyMagic = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (std::memcmp(prefix.data(), kNpyMagic.data(), 6) != 0) {
        return Result<NpyReader>::fail(path + ": invalid .npy magic");
    }
    const std::uint8_t major = prefix[6];
    const std::uint8_t minor = prefix[7];
    std::size_t header_len = 0;
    std::size_t data_offset = 0;
    if (major == 1 && minor == 0) {
        header_len = read_u16_le(prefix.data() + 8);
        data_offset = 10 + header_len;
    } else if (major == 2 && minor == 0) {
        std::array<std::uint8_t, 2> extra{};
        if (!in.read(reinterpret_cast<char*>(extra.data()), 2)) {
            return Result<NpyReader>::fail(path + ": truncated .npy v2 header length");
        }
        std::array<std::uint8_t, 4> len_bytes = {prefix[8], prefix[9], extra[0], extra[1]};
        header_len = read_u32_le(len_bytes.data());
        data_offset = 12 + header_len;
    } else {
        return Result<NpyReader>::fail(path + ": unsupported .npy version");
    }

    std::string header(header_len, '\0');
    if (!in.read(header.data(), static_cast<std::streamsize>(header_len))) {
        return Result<NpyReader>::fail(path + ": truncated .npy header dict");
    }

    if (header.find("'" + expected_descr + "'") == std::string::npos &&
        header.find("\"" + expected_descr + "\"") == std::string::npos) {
        return Result<NpyReader>::fail(path + ": expected dtype " + expected_descr + " in " +
                                       header);
    }
    if (header.find("'fortran_order': False") == std::string::npos &&
        header.find("\"fortran_order\": False") == std::string::npos) {
        return Result<NpyReader>::fail(path + ": expected C-ordered (fortran_order: False) array");
    }

    const auto shape_pos = header.find("shape");
    if (shape_pos == std::string::npos) {
        return Result<NpyReader>::fail(path + ": missing shape in .npy header");
    }
    const auto lparen = header.find('(', shape_pos);
    const auto rparen = header.find(')', lparen);
    if (lparen == std::string::npos || rparen == std::string::npos) {
        return Result<NpyReader>::fail(path + ": malformed shape in .npy header");
    }
    const std::string shape_str = header.substr(lparen + 1, rparen - lparen - 1);
    std::vector<std::size_t> dims;
    std::size_t p = 0;
    while (p < shape_str.size()) {
        while (p < shape_str.size() && (shape_str[p] == ' ' || shape_str[p] == ',')) ++p;
        if (p >= shape_str.size()) break;
        std::size_t val = 0;
        if (shape_str[p] < '0' || shape_str[p] > '9') {
            return Result<NpyReader>::fail(path + ": non-numeric dimension in shape");
        }
        while (p < shape_str.size() && shape_str[p] >= '0' && shape_str[p] <= '9') {
            val = val * 10U + static_cast<std::size_t>(shape_str[p] - '0');
            ++p;
        }
        dims.push_back(val);
    }

    if (dims.empty()) return Result<NpyReader>::fail(path + ": empty .npy shape");
    const std::size_t rows = dims[0];
    const std::size_t cols = dims.size() == 1 ? 1U : dims[1];
    if (dims.size() > 2 || cols != expected_cols) {
        return Result<NpyReader>::fail(path + ": unexpected .npy shape (" + shape_str + ")");
    }

    NpyReader reader;
    reader.path_ = path;
    reader.rows_ = rows;
    reader.cols_ = cols;
    const std::size_t total_elems = rows * cols;
    reader.cached_.resize(total_elems);
    in.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
    if (total_elems > 0 &&
        !in.read(reinterpret_cast<char*>(reader.cached_.data()),
                 static_cast<std::streamsize>(total_elems * sizeof(std::uint16_t)))) {
        return Result<NpyReader>::fail(path + ": truncated .npy payload");
    }
    return Result<NpyReader>::ok(std::move(reader));
}

Result<std::vector<std::uint16_t>> NpyReader::read_rows_u16(std::size_t start,
                                                            std::size_t count) const {
    if (start + count > rows_) {
        return Result<std::vector<std::uint16_t>>::fail(path_ + ": row range out of bounds");
    }
    const std::size_t elem_start = start * cols_;
    const std::size_t elem_count = count * cols_;
    std::vector<std::uint16_t> out(elem_count);
    if (elem_count > 0) {
        std::memcpy(out.data(), cached_.data() + elem_start, elem_count * sizeof(std::uint16_t));
    }
    return Result<std::vector<std::uint16_t>>::ok(std::move(out));
}

Result<ShardLabels> ShardLabels::open(const std::string& label_dir, const std::string& shard_name) {
    const std::string base = label_dir + "/" + shard_name;
    auto done_text = read_text_file(base + ".done.json");
    if (!done_text) {
        return Result<ShardLabels>::fail("incomplete teacher labels (missing done.json) for " +
                                         shard_name);
    }
    std::size_t pos = 0;
    if (!find_json_key_value_start(done_text.value(), "rows", pos)) {
        return Result<ShardLabels>::fail(shard_name + ": missing 'rows' in done.json");
    }
    auto rows_res = parse_json_u64(done_text.value(), pos);
    if (!rows_res) return Result<ShardLabels>::fail(rows_res.error());
    const std::uint64_t expected_rows = rows_res.value();

    auto games_text = read_text_file(base + ".games.json");
    if (!games_text) return Result<ShardLabels>::fail(games_text.error());

    if (!find_json_key_value_start(games_text.value(), "names", pos)) {
        return Result<ShardLabels>::fail(shard_name + ": missing 'names' in games.json");
    }
    auto names = parse_json_string_array(games_text.value(), pos);
    if (!names) return Result<ShardLabels>::fail(names.error());

    if (!find_json_key_value_start(games_text.value(), "offsets", pos)) {
        return Result<ShardLabels>::fail(shard_name + ": missing 'offsets' in games.json");
    }
    auto offsets_vec = parse_json_u64_array(games_text.value(), pos);
    if (!offsets_vec) return Result<ShardLabels>::fail(offsets_vec.error());

    if (offsets_vec.value().size() != names.value().size() + 1) {
        return Result<ShardLabels>::fail(shard_name + ": names/offsets length mismatch");
    }

    std::unordered_set<std::string> excluded;
    if (find_json_key_value_start(games_text.value(), "excluded", pos)) {
        auto excl = parse_json_string_array(games_text.value(), pos);
        if (!excl) return Result<ShardLabels>::fail(excl.error());
        for (auto& name : excl.value()) excluded.insert(std::move(name));
    }

    auto idx_reader = NpyReader::open(base + ".idx.npy", "<u2", kTeacherTopK);
    if (!idx_reader) return Result<ShardLabels>::fail(idx_reader.error());
    auto prob_reader = NpyReader::open(base + ".prob.npy", "<f2", kTeacherTopK);
    if (!prob_reader) return Result<ShardLabels>::fail(prob_reader.error());
    auto wdl_reader = NpyReader::open(base + ".wdl.npy", "<f2", 3);
    if (!wdl_reader) return Result<ShardLabels>::fail(wdl_reader.error());

    if (idx_reader.value().num_rows() != expected_rows ||
        prob_reader.value().num_rows() != expected_rows ||
        wdl_reader.value().num_rows() != expected_rows) {
        return Result<ShardLabels>::fail(shard_name +
                                         ": label .npy row count does not match done.json");
    }

    ShardLabels labels;
    labels.shard_name_ = shard_name;
    labels.total_rows_ = expected_rows;
    labels.excluded_ = std::move(excluded);
    labels.offsets_.reserve(names.value().size());
    for (std::size_t i = 0; i < names.value().size(); ++i) {
        const std::size_t start = static_cast<std::size_t>(offsets_vec.value()[i]);
        const std::size_t end = static_cast<std::size_t>(offsets_vec.value()[i + 1]);
        labels.offsets_.emplace(std::move(names.value()[i]), GameRange{start, end - start});
    }
    labels.idx_ = std::move(idx_reader.value());
    labels.prob_ = std::move(prob_reader.value());
    labels.wdl_ = std::move(wdl_reader.value());
    return Result<ShardLabels>::ok(std::move(labels));
}

Result<ShardLabels::GameRange> ShardLabels::game_range(const std::string& game_name) const {
    const auto it = offsets_.find(game_name);
    if (it == offsets_.end()) {
        return Result<GameRange>::fail(shard_name_ + ": no teacher labels for game " + game_name);
    }
    return Result<GameRange>::ok(it->second);
}

Result<std::vector<std::uint16_t>> ShardLabels::read_idx(std::size_t start,
                                                         std::size_t length) const {
    return idx_.read_rows_u16(start, length);
}

Result<std::vector<std::uint16_t>> ShardLabels::read_prob_f16(std::size_t start,
                                                              std::size_t length) const {
    return prob_.read_rows_u16(start, length);
}

Result<std::vector<std::uint16_t>> ShardLabels::read_wdl_f16(std::size_t start,
                                                             std::size_t length) const {
    return wdl_.read_rows_u16(start, length);
}

Result<ShardStats> stream_labelled_shard(
    const std::string& tar_path, const std::string& label_dir, const std::string& shard_name,
    const std::function<void(const SampledRecord&)>& on_record) {
    auto labels_res = ShardLabels::open(label_dir, shard_name);
    if (!labels_res) return Result<ShardStats>::fail(labels_res.error());
    const ShardLabels& labels = labels_res.value();

    std::ifstream tar(tar_path, std::ios::binary);
    if (!tar) return Result<ShardStats>::fail("failed to open tar shard: " + tar_path);

    ShardStats stats{};
    std::array<char, 512> header{};
    std::string gnu_long_name;
    std::vector<std::uint8_t> compressed_buf;

    while (tar.read(header.data(), 512)) {
        if (is_zero_block(header)) break;

        const char typeflag = header[156];
        auto size_res = parse_tar_octal(header.data() + 124, 12);
        if (!size_res) return Result<ShardStats>::fail(size_res.error());
        const std::uint64_t member_size = size_res.value();
        const std::uint64_t padded_size = ((member_size + 511ULL) / 512ULL) * 512ULL;

        std::string member_name;
        if (!gnu_long_name.empty()) {
            member_name = std::move(gnu_long_name);
            gnu_long_name.clear();
        } else {
            const std::size_t name_len = strnlen(header.data(), 100);
            const std::size_t prefix_len = strnlen(header.data() + 345, 155);
            if (prefix_len > 0) {
                member_name.assign(header.data() + 345, prefix_len);
                member_name.push_back('/');
            }
            member_name.append(header.data(), name_len);
        }

        if (typeflag == 'L') {
            std::string long_buf(static_cast<std::size_t>(member_size), '\0');
            if (!tar.read(long_buf.data(), static_cast<std::streamsize>(member_size))) {
                return Result<ShardStats>::fail(tar_path + ": truncated GNU longname member");
            }
            if (padded_size > member_size) {
                tar.seekg(static_cast<std::streamoff>(padded_size - member_size), std::ios::cur);
            }
            while (!long_buf.empty() && long_buf.back() == '\0') long_buf.pop_back();
            gnu_long_name = std::move(long_buf);
            continue;
        }

        const bool is_file = (typeflag == '0' || typeflag == '\0');
        const bool is_gz =
            member_name.size() >= 3 && member_name.compare(member_name.size() - 3, 3, ".gz") == 0;

        if (!is_file || !is_gz) {
            if (padded_size > 0) {
                tar.seekg(static_cast<std::streamoff>(padded_size), std::ios::cur);
            }
            continue;
        }

        if (labels.is_excluded(member_name)) {
            ++stats.games_excluded;
            if (padded_size > 0) {
                tar.seekg(static_cast<std::streamoff>(padded_size), std::ios::cur);
            }
            continue;
        }

        compressed_buf.resize(static_cast<std::size_t>(member_size));
        if (!tar.read(reinterpret_cast<char*>(compressed_buf.data()),
                      static_cast<std::streamsize>(member_size))) {
            return Result<ShardStats>::fail(tar_path + ": truncated member " + member_name);
        }
        if (padded_size > member_size) {
            tar.seekg(static_cast<std::streamoff>(padded_size - member_size), std::ios::cur);
        }

        auto raw_res = gunzip_buffer(compressed_buf.data(), compressed_buf.size());
        if (!raw_res) {
            return Result<ShardStats>::fail(tar_path + "/" + member_name + ": " + raw_res.error());
        }
        const auto& raw = raw_res.value();
        if (raw.empty() || raw.size() % kLc0RecordSize != 0) {
            return Result<ShardStats>::fail(tar_path + "/" + member_name +
                                            ": game length not a positive multiple of 8356");
        }

        const std::size_t num_plies = raw.size() / kLc0RecordSize;
        auto range_res = labels.game_range(member_name);
        if (!range_res) return Result<ShardStats>::fail(range_res.error());
        const auto range = range_res.value();
        if (range.length != num_plies) {
            return Result<ShardStats>::fail(shard_name + "/" + member_name + ": label length " +
                                            std::to_string(range.length) + " != game plies " +
                                            std::to_string(num_plies));
        }

        auto idx_res = labels.read_idx(range.start, num_plies);
        if (!idx_res) return Result<ShardStats>::fail(idx_res.error());
        auto prob_res = labels.read_prob_f16(range.start, num_plies);
        if (!prob_res) return Result<ShardStats>::fail(prob_res.error());
        auto wdl_res = labels.read_wdl_f16(range.start, num_plies);
        if (!wdl_res) return Result<ShardStats>::fail(wdl_res.error());

        const auto& idx_arr = idx_res.value();
        const auto& prob_arr = prob_res.value();
        const auto& wdl_arr = wdl_res.value();

        ++stats.games_read;

        for (std::size_t ply = 0; ply < num_plies; ++ply) {
            const std::uint8_t* rec = raw.data() + ply * kLc0RecordSize;
            const std::uint32_t ver = read_u32_le(rec);
            const std::uint32_t fmt = read_u32_le(rec + 4);
            if (ver != kLc0SupportedVersion || fmt != kLc0SupportedInputFormat) {
                return Result<ShardStats>::fail(shard_name + "/" + member_name +
                                                ": unsupported V6 version/format");
            }

            std::array<Bitboard, 6> own_bbs{};
            std::array<Bitboard, 6> opp_bbs{};
            for (std::size_t pt = 0; pt < 6; ++pt) {
                own_bbs[pt] = unpack_lc0_plane(rec + kV6PlanesOffset + pt * 8);
                opp_bbs[pt] = unpack_lc0_plane(rec + kV6PlanesOffset + (6 + pt) * 8);
            }

            const bool black_to_move = rec[kV6SideOffset] != 0;
            const Color stm = black_to_move ? Color::Black : Color::White;

            // Convert STM-perspective bitboards to absolute White/Black board coordinates.
            std::array<std::array<Bitboard, 6>, 2> abs_bbs{};
            for (std::size_t pt = 0; pt < 6; ++pt) {
                if (!black_to_move) {
                    abs_bbs[index(Color::White)][pt] = own_bbs[pt];
                    abs_bbs[index(Color::Black)][pt] = opp_bbs[pt];
                } else {
                    abs_bbs[index(Color::Black)][pt] = flip_vertical(own_bbs[pt]);
                    abs_bbs[index(Color::White)][pt] = flip_vertical(opp_bbs[pt]);
                }
            }

            const float result_q = read_f32_le(rec + kV6ResultQOffset);
            const std::uint8_t game_result = result_q > 0.5f ? 2U : (result_q < -0.5f ? 0U : 1U);

            const float bt4_w = fp16_to_fp32(wdl_arr[ply * 3 + 0]);
            const float bt4_d = fp16_to_fp32(wdl_arr[ply * 3 + 1]);
            const float bt4_l = fp16_to_fp32(wdl_arr[ply * 3 + 2]);

            // Select BT4's highest-probability legal move among TOP_K.
            std::size_t best_k = 0;
            float best_p = fp16_to_fp32(prob_arr[ply * kTeacherTopK]);
            for (std::size_t k = 1; k < kTeacherTopK; ++k) {
                const float p = fp16_to_fp32(prob_arr[ply * kTeacherTopK + k]);
                if (p > best_p) {
                    best_p = p;
                    best_k = k;
                }
            }
            const std::uint16_t top_move_idx = idx_arr[ply * kTeacherTopK + best_k];
            const Lc0PolicyMove top_move = decode_lc0_policy_move(top_move_idx);

            Bitboard opp_occ = 0;
            for (std::size_t pt = 0; pt < 6; ++pt) opp_occ |= opp_bbs[pt];

            const bool is_pawn = (own_bbs[index(PieceType::Pawn)] & bit(top_move.from)) != 0;
            const bool is_promo =
                (top_move.promo != '\0') || (is_pawn && rank_of(top_move.to) == 7);
            const bool is_capture =
                ((opp_occ & bit(top_move.to)) != 0) ||
                (is_pawn && file_of(top_move.from) != file_of(top_move.to));

            const bool in_check = stm_in_check(own_bbs, opp_bbs);
            const bool is_tactical = is_capture || is_promo;

            ++stats.positions_total;
            if (in_check) {
                ++stats.dropped_in_check;
            } else if (is_tactical) {
                ++stats.dropped_tactical;
            } else {
                ++stats.kept;
            }

            SampledRecord sr;
            sr.game_name = member_name;
            sr.ply_index = ply;
            sr.packed = pack_bitboards(abs_bbs, stm, game_result, bt4_w, bt4_d, bt4_l);
            sr.bt4_top_move_idx = top_move_idx;
            sr.in_check = in_check;
            sr.top_move_is_tactical = is_tactical;
            on_record(sr);
        }
    }

    return Result<ShardStats>::ok(stats);
}

}  // namespace mm::data
