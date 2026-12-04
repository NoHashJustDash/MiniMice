// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "board/types.h"
#include "util/result.h"

// Streaming reader for Stockfish-format .binpack training files.
//
// Format sources (prose only, no source code was consulted):
//   - Stockfish docs/binpack.md: file/block/chain/stem layout, 32-byte stem, big-endian stem
//     fields, the signed-to-unsigned score mapping, the ply/result packing.
//   - chess_pos_db docs/bcgn/compressed_position.md: the 24-byte packed stem position.
//   - chess_pos_db docs/bcgn/compressed_move.md: the 2-byte stem move.
//   - chess_pos_db docs/bcgn/variable_length.md: the bit-packed movetext moves.
//   - Hand decoding of the real BT6 ".q.binpack" files settled what those documents leave open:
//     the 4-byte little-endian block size after "BINP", the low-nibble-first piece order, the
//     5-bit score groups (extension bit first, least significant group first), the direction of
//     the score delta, the result perspective, and the "no score" marker 32002.
//
// Layout as decoded here:
//   file   := block*
//   block  := "BINP" u32le(payload_size) payload
//   payload:= chain*                       (payload is consumed exactly, chains are byte aligned)
//   chain  := stem movetext
//   stem   := position(24) move(2) score(2) ply_and_result(2) rule50(2)     (all big endian)
//   movetext := u16be(count) bitstream     (bitstream padded with zero bits to a byte boundary)
//   bitstream entry := move_bits score_bits       (count entries, MSB-first bit packing)
//
// A chain yields count + 1 records: the stem position, then the position after each played move.
// Each record carries the move played from that position and the score of that position, both
// from the side to move's point of view.

namespace mm::data {

inline constexpr std::array<char, 4> kBinpackMagic = {'B', 'I', 'N', 'P'};
inline constexpr std::size_t kBinpackBlockHeaderSize = 8;
inline constexpr std::size_t kBinpackStemSize = 32;
// Score value that marks an entry that carries no usable score (unlabelled position). It is one
// above the largest labelled value of the ".q" files (Q * 32000 never exceeds 32000).
inline constexpr std::int16_t kBinpackScoreNone = 32002;

// Location of one block inside a file. `offset` is the byte offset of the "BINP" header.
struct BinpackBlockRef {
    std::uint64_t offset = 0;
    std::uint32_t payload_size = 0;
};

struct BinpackRecord {
    std::array<std::array<Bitboard, 6>, 2> pieces{};  // [color][PieceType], absolute orientation
    Color side_to_move = Color::White;
    Bitboard castling_rooks = 0;  // squares of the rooks that still carry a castling right
    Square en_passant = kNoSquare;
    std::uint16_t rule50 = 0;
    std::uint16_t ply = 0;
    Move move{};                // move played from this position (castling: king -> own rook)
    std::int16_t score = 0;     // as stored, side to move's view; kBinpackScoreNone = no score
    std::int8_t result = 0;     // game result from the side to move's view: -1 loss, 0 draw, 1 win
    bool is_stem = false;       // first record of a chain
    bool in_check = false;      // side to move is in check
    bool move_is_capture = false;    // includes en passant
    bool move_is_promotion = false;

    // The only skip marking the format carries: an entry without a score.
    [[nodiscard]] bool skip() const noexcept { return score == kBinpackScoreNone; }
};

// Index of all blocks of one file. Block sizes are found by walking the 8-byte block headers,
// so independent threads can take disjoint block ranges.
class BinpackFile {
   public:
    // Walks the block headers. max_blocks == 0 means all blocks. Fails on a bad magic or a
    // block that extends past the end of the file, naming the file and the byte offset.
    [[nodiscard]] static Result<BinpackFile> open(const std::string& path,
                                                  std::uint64_t max_blocks = 0);

    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] std::uint64_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] const std::vector<BinpackBlockRef>& blocks() const noexcept { return blocks_; }
    // False when open() stopped early because of max_blocks.
    [[nodiscard]] bool covers_whole_file() const noexcept { return covers_whole_file_; }

   private:
    std::string path_;
    std::uint64_t size_bytes_ = 0;
    std::vector<BinpackBlockRef> blocks_;
    bool covers_whole_file_ = true;
};

// One reader per thread: owns its own file handle and does large block-sized reads.
class BinpackBlockReader {
   public:
    [[nodiscard]] static Result<BinpackBlockReader> open(const std::string& path);

    // Reads the payload (without the 8-byte header) of `block` into `payload`.
    [[nodiscard]] Result<void> read_block(const BinpackBlockRef& block,
                                          std::vector<std::uint8_t>& payload);

   private:
    std::string path_;
    std::ifstream stream_;
};

using BinpackRecordCallback = std::function<void(const BinpackRecord&)>;

// Decodes every chain of one block payload and calls `visit` once per position, in file order.
// Returns the number of positions. Any malformed data (truncated chain, bad piece or move index,
// illegal decoded move, invalid stem) fails with the file name and byte offset; nothing is
// skipped silently. Requires mm::attacks::initialize() to have run.
[[nodiscard]] Result<std::uint64_t> decode_binpack_block(const std::string& path,
                                                         const BinpackBlockRef& block,
                                                         const std::vector<std::uint8_t>& payload,
                                                         const BinpackRecordCallback& visit);

// FEN of a decoded record (fullmove number derived from the ply). For diagnostics and tools.
[[nodiscard]] std::string binpack_record_fen(const BinpackRecord& record);

}  // namespace mm::data
