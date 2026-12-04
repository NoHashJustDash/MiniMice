// SPDX-License-Identifier: AGPL-3.0-or-later
#include "data/binpack.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <string_view>
#include <utility>

#include "board/attacks.h"

namespace mm::data {
namespace {

std::string error_at(const std::string& path, std::uint64_t offset, const std::string& what) {
    return "binpack error in " + path + " at byte offset " + std::to_string(offset) + ": " + what;
}

// ---------------------------------------------------------------------------------------------
// Board used while replaying a chain.
// ---------------------------------------------------------------------------------------------

struct Board {
    std::array<std::array<Bitboard, 6>, 2> pieces{};
    std::array<Bitboard, 2> occupied{};
    std::array<Piece, 64> cells{};
    std::array<Bitboard, 2> rights{};  // rook squares that still carry a castling right
    Color stm = Color::White;
    Square ep = kNoSquare;
    std::uint32_t rule50 = 0;
    std::uint32_t ply = 0;
};

void put_piece(Board& board, Square sq, PieceType type, Color color) noexcept {
    board.cells[sq] = Piece{type, color};
    board.pieces[index(color)][index(type)] |= bit(sq);
    board.occupied[index(color)] |= bit(sq);
}

void take_piece(Board& board, Square sq) noexcept {
    const Piece piece = board.cells[sq];
    board.pieces[index(piece.color)][index(piece.type)] &= ~bit(sq);
    board.occupied[index(piece.color)] &= ~bit(sq);
    board.cells[sq] = Piece{};
}

[[nodiscard]] Square nth_set_bit(Bitboard bb, unsigned n) noexcept {
    for (; n > 0U; --n) bb &= bb - 1U;
    return static_cast<Square>(std::countr_zero(bb));
}

[[nodiscard]] unsigned count_bits(Bitboard bb) noexcept {
    return static_cast<unsigned>(std::popcount(bb));
}

[[nodiscard]] Square king_square_of(const Board& board, Color color) noexcept {
    return static_cast<Square>(
        std::countr_zero(board.pieces[index(color)][index(PieceType::King)]));
}

[[nodiscard]] Bitboard piece_attacks(PieceType type, Square from, Bitboard occupied) noexcept {
    switch (type) {
        case PieceType::Knight:
            return attacks::knight(from);
        case PieceType::Bishop:
            return attacks::bishop(from, occupied);
        case PieceType::Rook:
            return attacks::rook(from, occupied);
        case PieceType::Queen:
            return attacks::queen(from, occupied);
        case PieceType::King:
            return attacks::king(from);
        default:
            return 0;
    }
}

[[nodiscard]] bool square_attacked(const Board& board, Square target, Color by) noexcept {
    const std::size_t c = index(by);
    const Bitboard occupied = board.occupied[0] | board.occupied[1];
    if ((attacks::pawn(opposite(by), target) & board.pieces[c][index(PieceType::Pawn)]) != 0) {
        return true;
    }
    if ((attacks::knight(target) & board.pieces[c][index(PieceType::Knight)]) != 0) return true;
    if ((attacks::king(target) & board.pieces[c][index(PieceType::King)]) != 0) return true;
    const Bitboard diagonal =
        board.pieces[c][index(PieceType::Bishop)] | board.pieces[c][index(PieceType::Queen)];
    if ((attacks::bishop(target, occupied) & diagonal) != 0) return true;
    const Bitboard straight =
        board.pieces[c][index(PieceType::Rook)] | board.pieces[c][index(PieceType::Queen)];
    return (attacks::rook(target, occupied) & straight) != 0;
}

// Pawn targets as the movetext encoding defines them: pushes onto empty squares (double push
// from the start rank when both squares are empty), captures onto enemy pieces, and the
// en-passant square when one is set.
[[nodiscard]] Bitboard pawn_destinations(const Board& board, Square from) noexcept {
    const Color us = board.stm;
    const Bitboard occupied = board.occupied[0] | board.occupied[1];
    const int step = us == Color::White ? 8 : -8;
    const int start_rank = us == Color::White ? 1 : 6;
    Bitboard dests = 0;
    const int one = static_cast<int>(from) + step;
    if (one >= 0 && one < 64 && (occupied & bit(static_cast<Square>(one))) == 0) {
        dests |= bit(static_cast<Square>(one));
        const int two = one + step;
        if (rank_of(from) == start_rank && (occupied & bit(static_cast<Square>(two))) == 0) {
            dests |= bit(static_cast<Square>(two));
        }
    }
    Bitboard targets = board.occupied[index(opposite(us))];
    if (board.ep != kNoSquare) targets |= bit(board.ep);
    dests |= attacks::pawn(us, from) & targets;
    return dests;
}

[[nodiscard]] bool promotion_rank(const Board& board, Square from) noexcept {
    return rank_of(from) == (board.stm == Color::White ? 6 : 1);
}

struct PlayedMove {
    Square from = 0;
    Square to = 0;
    MoveKind kind = MoveKind::Normal;
    PieceType promotion = PieceType::None;
};

[[nodiscard]] Move to_move(const PlayedMove& played) noexcept {
    switch (played.kind) {
        case MoveKind::Promotion:
            return Move::make_promotion(played.from, played.to, played.promotion);
        case MoveKind::EnPassant:
            return Move::make_en_passant(played.from, played.to);
        case MoveKind::Castle:
            return Move::make_castle(played.from, played.to);
        default:
            return Move::make_normal(played.from, played.to);
    }
}

[[nodiscard]] bool is_capture(const Board& board, const PlayedMove& played) noexcept {
    if (played.kind == MoveKind::EnPassant) return true;
    if (played.kind == MoveKind::Castle) return false;
    return board.cells[played.to].type != PieceType::None;
}

// True when the side to move has a LEGAL en-passant capture onto `ep_square`. The encoder sets
// the en-passant square only in that case (established from the data: every chain that first
// failed to decode followed a double push whose en-passant capture was pseudo-legal but left the
// capturer's king in check). MiniMice's own Position follows the same rule.
[[nodiscard]] bool has_legal_en_passant(const Board& board, Square ep_square) noexcept {
    const Color us = board.stm;
    const Color them = opposite(us);
    const int pushed = static_cast<int>(ep_square) + (us == Color::White ? -8 : 8);
    Bitboard capturers =
        attacks::pawn(them, ep_square) & board.pieces[index(us)][index(PieceType::Pawn)];
    while (capturers != 0) {
        const auto from = static_cast<Square>(std::countr_zero(capturers));
        capturers &= capturers - 1U;
        Board trial = board;
        take_piece(trial, static_cast<Square>(pushed));
        take_piece(trial, from);
        put_piece(trial, ep_square, PieceType::Pawn, us);
        if (!square_attacked(trial, king_square_of(trial, us), them)) return true;
    }
    return false;
}

// Plays a move on the board (pseudo-legal, already validated) and flips the side to move.
void apply_move(Board& board, const PlayedMove& played) noexcept {
    const Color us = board.stm;
    const Color them = opposite(us);
    const Piece mover = board.cells[played.from];
    bool reset_clock = false;
    Square new_ep = kNoSquare;

    if (played.kind == MoveKind::Castle) {
        const bool kingside = file_of(played.to) > file_of(played.from);
        const int base = rank_of(played.from) * 8;
        const int king_file = kingside ? 6 : 2;
        const int rook_file = kingside ? 5 : 3;
        take_piece(board, played.from);
        take_piece(board, played.to);
        put_piece(board, static_cast<Square>(base + king_file), PieceType::King, us);
        put_piece(board, static_cast<Square>(base + rook_file), PieceType::Rook, us);
        board.rights[index(us)] = 0;
    } else {
        if (played.kind == MoveKind::EnPassant) {
            const int captured = static_cast<int>(played.to) + (us == Color::White ? -8 : 8);
            take_piece(board, static_cast<Square>(captured));
            reset_clock = true;
        } else if (board.cells[played.to].type != PieceType::None) {
            if (board.cells[played.to].type == PieceType::Rook) {
                board.rights[index(them)] &= ~bit(played.to);
            }
            take_piece(board, played.to);
            reset_clock = true;
        }
        take_piece(board, played.from);
        const PieceType placed =
            played.kind == MoveKind::Promotion ? played.promotion : mover.type;
        put_piece(board, played.to, placed, us);
        if (mover.type == PieceType::King) {
            board.rights[index(us)] = 0;
        } else if (mover.type == PieceType::Rook) {
            board.rights[index(us)] &= ~bit(played.from);
        } else if (mover.type == PieceType::Pawn) {
            reset_clock = true;
            const int diff = static_cast<int>(played.to) - static_cast<int>(played.from);
            if (diff == 16 || diff == -16) {
                new_ep = static_cast<Square>((static_cast<int>(played.from) +
                                              static_cast<int>(played.to)) / 2);
            }
        }
    }
    board.rule50 = reset_clock ? 0U : board.rule50 + 1U;
    board.ply += 1U;
    board.stm = them;
    board.ep = (new_ep != kNoSquare && has_legal_en_passant(board, new_ep)) ? new_ep : kNoSquare;
}

// ---------------------------------------------------------------------------------------------
// Bit stream (MSB first, as the movetext packs its fields).
// ---------------------------------------------------------------------------------------------

class BitReader {
   public:
    BitReader(const std::uint8_t* data, std::size_t size_bytes) noexcept
        : data_(data), total_bits_(size_bytes * 8U) {}

    [[nodiscard]] bool read(unsigned count, std::uint32_t& out) noexcept {
        if (position_ + count > total_bits_) return false;
        std::uint32_t value = 0;
        unsigned remaining = count;
        while (remaining > 0U) {
            const std::uint32_t byte = data_[position_ >> 3U];
            const unsigned available = 8U - static_cast<unsigned>(position_ & 7U);
            const unsigned take = std::min(available, remaining);
            const std::uint32_t chunk = (byte >> (available - take)) & ((1U << take) - 1U);
            value = (value << take) | chunk;
            position_ += take;
            remaining -= take;
        }
        out = value;
        return true;
    }

    [[nodiscard]] std::size_t consumed_bits() const noexcept { return position_; }

   private:
    const std::uint8_t* data_;
    std::size_t total_bits_;
    std::size_t position_ = 0;
};

// Number of bits that encode a value in [0, n - 1]; zero bits when there is a single choice.
[[nodiscard]] unsigned width_for(unsigned n) noexcept {
    return n <= 1U ? 0U : static_cast<unsigned>(std::bit_width(n - 1U));
}

[[nodiscard]] std::uint16_t load_be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>((static_cast<unsigned>(p[0]) << 8U) | p[1]);
}

[[nodiscard]] std::uint64_t load_be64(const std::uint8_t* p) noexcept {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value = (value << 8U) | p[i];
    return value;
}

// Inverse of the format document's signedToUnsigned(): rotate right by one, then undo the
// "flip value bits if negative" step.
[[nodiscard]] std::int16_t unsigned_to_signed(std::uint16_t value) noexcept {
    std::uint32_t r = (static_cast<std::uint32_t>(value) >> 1U) |
                      ((static_cast<std::uint32_t>(value) & 1U) << 15U);
    if ((r & 0x8000U) != 0U) r ^= 0x7FFFU;
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(r));
}

// ---------------------------------------------------------------------------------------------
// Stem position (24 bytes): 8-byte big-endian occupancy, then one 4-bit code per occupied
// square in ascending square order, low nibble of each byte first.
// ---------------------------------------------------------------------------------------------

[[nodiscard]] bool decode_stem_position(const std::uint8_t* data, Board& board,
                                        std::string& why) {
    const Bitboard occupancy = load_be64(data);
    const unsigned piece_count = count_bits(occupancy);
    if (piece_count > 32U) {
        why = "stem position has more than 32 pieces";
        return false;
    }
    bool black_to_move_marked = false;
    bool ep_found = false;
    Color ep_side_to_move = Color::White;

    Bitboard remaining = occupancy;
    for (unsigned i = 0; i < piece_count; ++i) {
        const Square sq = static_cast<Square>(std::countr_zero(remaining));
        remaining &= remaining - 1U;
        const unsigned byte = data[8U + (i >> 1U)];
        const unsigned code = (i & 1U) == 0U ? (byte & 15U) : (byte >> 4U);
        if (code < 12U) {
            const auto type = static_cast<PieceType>(code >> 1U);
            const Color color = (code & 1U) == 0U ? Color::White : Color::Black;
            put_piece(board, sq, type, color);
        } else if (code == 12U) {
            // Pawn that has just made a double step; the en-passant square is behind it.
            if (rank_of(sq) == 3) {
                put_piece(board, sq, PieceType::Pawn, Color::White);
                board.ep = static_cast<Square>(sq - 8U);
                ep_side_to_move = Color::Black;
            } else if (rank_of(sq) == 4) {
                put_piece(board, sq, PieceType::Pawn, Color::Black);
                board.ep = static_cast<Square>(sq + 8U);
                ep_side_to_move = Color::White;
            } else {
                why = "stem position has an en-passant pawn code on rank " +
                      std::to_string(rank_of(sq) + 1);
                return false;
            }
            if (ep_found) {
                why = "stem position has two en-passant pawn codes";
                return false;
            }
            ep_found = true;
        } else if (code == 13U) {
            put_piece(board, sq, PieceType::Rook, Color::White);
            board.rights[index(Color::White)] |= bit(sq);
        } else if (code == 14U) {
            put_piece(board, sq, PieceType::Rook, Color::Black);
            board.rights[index(Color::Black)] |= bit(sq);
        } else {
            put_piece(board, sq, PieceType::King, Color::Black);
            black_to_move_marked = true;
        }
    }

    for (const Color color : {Color::White, Color::Black}) {
        if (count_bits(board.pieces[index(color)][index(PieceType::King)]) != 1U) {
            why = "stem position does not have exactly one king per side";
            return false;
        }
    }
    const Bitboard back_ranks = 0xFF000000000000FFULL;
    for (const Color color : {Color::White, Color::Black}) {
        if ((board.pieces[index(color)][index(PieceType::Pawn)] & back_ranks) != 0) {
            why = "stem position has a pawn on the first or last rank";
            return false;
        }
    }
    if (black_to_move_marked) {
        board.stm = Color::Black;
    } else if (ep_found) {
        board.stm = ep_side_to_move;
    } else {
        board.stm = Color::White;
    }
    if (ep_found && ep_side_to_move != board.stm) {
        why = "stem position: en-passant pawn code and black-king side-to-move code disagree";
        return false;
    }
    if (square_attacked(board, king_square_of(board, opposite(board.stm)), board.stm)) {
        why = "stem position: the side not to move is in check";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Stem move (2 bytes): type(2) from(6) | to(6) promotion(2); types 0 normal, 1 promotion,
// 2 castling (king square -> own rook square), 3 en passant.
// ---------------------------------------------------------------------------------------------

[[nodiscard]] bool decode_stem_move(const Board& board, std::uint16_t raw, PlayedMove& played,
                                    std::string& why) {
    const unsigned type_bits = static_cast<unsigned>(raw >> 14U);
    played.from = static_cast<Square>((raw >> 8U) & 63U);
    played.to = static_cast<Square>((raw >> 2U) & 63U);
    const unsigned promo_bits = raw & 3U;
    played.promotion = PieceType::None;
    played.kind = MoveKind::Normal;

    const Piece piece = board.cells[played.from];
    if (piece.type == PieceType::None || piece.color != board.stm) {
        why = "stem move starts on " + square_name(played.from) +
              " which holds no piece of the side to move";
        return false;
    }
    const Bitboard own = board.occupied[index(board.stm)];
    if (type_bits != 1U && promo_bits != 0U) {
        why = "stem move has a promotion piece on a non-promotion move";
        return false;
    }

    switch (type_bits) {
        case 0U: {
            if (piece.type == PieceType::Pawn) {
                if (promotion_rank(board, played.from)) {
                    why = "stem pawn move to the last rank is not marked as a promotion";
                    return false;
                }
                if (played.to == board.ep) {
                    why = "stem pawn capture onto the en-passant square is not marked as such";
                    return false;
                }
                if ((pawn_destinations(board, played.from) & bit(played.to)) == 0) {
                    why = "stem pawn move is not a pawn destination";
                    return false;
                }
            } else {
                const Bitboard occupied = board.occupied[0] | board.occupied[1];
                if ((piece_attacks(piece.type, played.from, occupied) & ~own & bit(played.to)) ==
                    0) {
                    why = "stem move is not a destination of the moving piece";
                    return false;
                }
            }
            break;
        }
        case 1U: {
            if (piece.type != PieceType::Pawn || !promotion_rank(board, played.from) ||
                (pawn_destinations(board, played.from) & bit(played.to)) == 0) {
                why = "stem promotion is not a pawn move from the seventh rank";
                return false;
            }
            played.kind = MoveKind::Promotion;
            played.promotion = static_cast<PieceType>(static_cast<unsigned>(PieceType::Knight) +
                                                      promo_bits);
            break;
        }
        case 2U: {
            if (piece.type != PieceType::King || (board.rights[index(board.stm)] & bit(played.to)) == 0) {
                why = "stem castling move does not match a castling right";
                return false;
            }
            played.kind = MoveKind::Castle;
            break;
        }
        default: {
            if (piece.type != PieceType::Pawn || played.to != board.ep ||
                (pawn_destinations(board, played.from) & bit(played.to)) == 0) {
                why = "stem en-passant move does not match the en-passant square";
                return false;
            }
            played.kind = MoveKind::EnPassant;
            break;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Movetext move: piece index among the side's pieces in square order, then a move index among
// that piece's destinations (see variable_length.md).
// ---------------------------------------------------------------------------------------------

[[nodiscard]] bool decode_movetext_move(const Board& board, BitReader& reader, PlayedMove& played,
                                        std::string& why) {
    const Color us = board.stm;
    const Bitboard own = board.occupied[index(us)];
    const unsigned own_count = count_bits(own);
    std::uint32_t piece_index = 0;
    if (!reader.read(width_for(own_count), piece_index)) {
        why = "movetext ends inside a piece index";
        return false;
    }
    if (piece_index >= own_count) {
        why = "piece index " + std::to_string(piece_index) + " out of range (" +
              std::to_string(own_count) + " pieces)";
        return false;
    }
    played.from = nth_set_bit(own, piece_index);
    played.kind = MoveKind::Normal;
    played.promotion = PieceType::None;
    const PieceType type = board.cells[played.from].type;
    const Bitboard occupied = board.occupied[0] | board.occupied[1];

    std::uint32_t move_index = 0;
    if (type == PieceType::Pawn) {
        const Bitboard dests = pawn_destinations(board, played.from);
        const unsigned dest_count = count_bits(dests);
        const bool promoting = promotion_rank(board, played.from);
        const unsigned choices = promoting ? dest_count * 4U : dest_count;
        if (!reader.read(width_for(choices), move_index)) {
            why = "movetext ends inside a pawn move index";
            return false;
        }
        if (move_index >= choices) {
            why = "pawn move index out of range";
            return false;
        }
        played.to = nth_set_bit(dests, promoting ? (move_index >> 2U) : move_index);
        if (promoting) {
            played.kind = MoveKind::Promotion;
            played.promotion = static_cast<PieceType>(static_cast<unsigned>(PieceType::Knight) +
                                                      (move_index & 3U));
        } else if (played.to == board.ep) {
            played.kind = MoveKind::EnPassant;
        }
    } else if (type == PieceType::King) {
        const Bitboard dests = piece_attacks(type, played.from, occupied) & ~own;
        const Bitboard castles = board.rights[index(us)];
        const unsigned dest_count = count_bits(dests);
        const unsigned choices = dest_count + count_bits(castles);
        if (!reader.read(width_for(choices), move_index)) {
            why = "movetext ends inside a king move index";
            return false;
        }
        if (move_index >= choices) {
            why = "king move index out of range";
            return false;
        }
        if (move_index < dest_count) {
            played.to = nth_set_bit(dests, move_index);
        } else {
            // Castling rights are ordered long side first, then short side (ascending file).
            played.to = nth_set_bit(castles, move_index - dest_count);
            played.kind = MoveKind::Castle;
        }
    } else {
        const Bitboard dests = piece_attacks(type, played.from, occupied) & ~own;
        const unsigned dest_count = count_bits(dests);
        if (!reader.read(width_for(dest_count), move_index)) {
            why = "movetext ends inside a move index";
            return false;
        }
        if (move_index >= dest_count) {
            why = "move index out of range";
            return false;
        }
        played.to = nth_set_bit(dests, move_index);
    }
    return true;
}

// Score of one movetext entry: 5-bit groups, extension bit (continue) first and then four data
// bits, least significant group first; at most four groups. The decoded value is the
// signed-to-unsigned image of (previous score + current score).
[[nodiscard]] bool read_score_delta(BitReader& reader, std::uint16_t& out, std::string& why) {
    std::uint32_t value = 0;
    for (unsigned group = 0; group < 4U; ++group) {
        std::uint32_t bits = 0;
        if (!reader.read(5U, bits)) {
            why = "movetext ends inside a score";
            return false;
        }
        value |= (bits & 15U) << (4U * group);
        if ((bits & 16U) == 0U) {
            out = static_cast<std::uint16_t>(value);
            return true;
        }
    }
    why = "score has more than four groups";
    return false;
}

[[nodiscard]] std::int16_t wrap16(int value) noexcept {
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(static_cast<unsigned>(value) &
                                                                0xFFFFU));
}

void fill_record(const Board& board, const PlayedMove& played, std::int16_t score,
                 std::int8_t result, bool is_stem, BinpackRecord& record) {
    record.pieces = board.pieces;
    record.side_to_move = board.stm;
    record.castling_rooks = board.rights[0] | board.rights[1];
    record.en_passant = board.ep;
    record.rule50 = static_cast<std::uint16_t>(std::min<std::uint32_t>(board.rule50, 65535U));
    record.ply = static_cast<std::uint16_t>(std::min<std::uint32_t>(board.ply, 65535U));
    record.move = to_move(played);
    record.score = score;
    record.result = result;
    record.is_stem = is_stem;
    record.in_check =
        square_attacked(board, king_square_of(board, board.stm), opposite(board.stm));
    record.move_is_capture = is_capture(board, played);
    record.move_is_promotion = played.kind == MoveKind::Promotion;
}

// Rejects a move that captures a king or leaves the mover's own king attacked.
[[nodiscard]] bool played_move_is_legal(const Board& before, const PlayedMove& played,
                                        Board& after) noexcept {
    const Color us = before.stm;
    if (played.kind != MoveKind::Castle &&
        before.cells[played.to].type == PieceType::King) {
        return false;
    }
    after = before;
    apply_move(after, played);
    return !square_attacked(after, king_square_of(after, us), opposite(us));
}

}  // namespace

// -------------------------------------------------------------------------------------------
// File index and block reading.
// -------------------------------------------------------------------------------------------

Result<BinpackFile> BinpackFile::open(const std::string& path, std::uint64_t max_blocks) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return Result<BinpackFile>::fail("binpack error: cannot open " + path);
    const std::streamoff end = in.tellg();
    if (end < 0) return Result<BinpackFile>::fail("binpack error: cannot size " + path);

    BinpackFile file;
    file.path_ = path;
    file.size_bytes_ = static_cast<std::uint64_t>(end);

    std::uint64_t offset = 0;
    while (offset < file.size_bytes_) {
        if (max_blocks != 0 && file.blocks_.size() >= max_blocks) {
            file.covers_whole_file_ = false;
            break;
        }
        if (file.size_bytes_ - offset < kBinpackBlockHeaderSize) {
            return Result<BinpackFile>::fail(
                error_at(path, offset, "truncated block header (file ends inside it)"));
        }
        std::array<std::uint8_t, kBinpackBlockHeaderSize> header{};
        in.clear();
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(header.data()),
                     static_cast<std::streamsize>(header.size()))) {
            return Result<BinpackFile>::fail(error_at(path, offset, "failed to read block header"));
        }
        if (std::memcmp(header.data(), kBinpackMagic.data(), kBinpackMagic.size()) != 0) {
            return Result<BinpackFile>::fail(
                error_at(path, offset, "bad block magic (expected \"BINP\")"));
        }
        const std::uint32_t payload = static_cast<std::uint32_t>(header[4]) |
                                      (static_cast<std::uint32_t>(header[5]) << 8U) |
                                      (static_cast<std::uint32_t>(header[6]) << 16U) |
                                      (static_cast<std::uint32_t>(header[7]) << 24U);
        if (offset + kBinpackBlockHeaderSize + payload > file.size_bytes_) {
            return Result<BinpackFile>::fail(error_at(
                path, offset,
                "truncated block: header announces " + std::to_string(payload) +
                    " payload bytes but the file ends first"));
        }
        file.blocks_.push_back(BinpackBlockRef{offset, payload});
        offset += kBinpackBlockHeaderSize + payload;
    }
    if (file.blocks_.empty()) {
        return Result<BinpackFile>::fail("binpack error in " + path + ": file contains no blocks");
    }
    return Result<BinpackFile>::ok(std::move(file));
}

Result<BinpackBlockReader> BinpackBlockReader::open(const std::string& path) {
    BinpackBlockReader reader;
    reader.path_ = path;
    reader.stream_.rdbuf()->pubsetbuf(nullptr, 0);
    reader.stream_.open(path, std::ios::binary);
    if (!reader.stream_) {
        return Result<BinpackBlockReader>::fail("binpack error: cannot open " + path);
    }
    return Result<BinpackBlockReader>::ok(std::move(reader));
}

Result<void> BinpackBlockReader::read_block(const BinpackBlockRef& block,
                                            std::vector<std::uint8_t>& payload) {
    payload.resize(block.payload_size);
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(block.offset + kBinpackBlockHeaderSize),
                  std::ios::beg);
    if (block.payload_size > 0 &&
        !stream_.read(reinterpret_cast<char*>(payload.data()),
                      static_cast<std::streamsize>(block.payload_size))) {
        return Result<void>::fail(error_at(path_, block.offset, "short read of block payload"));
    }
    return Result<void>::ok();
}

// -------------------------------------------------------------------------------------------
// Block decoding.
// -------------------------------------------------------------------------------------------

Result<std::uint64_t> decode_binpack_block(const std::string& path, const BinpackBlockRef& block,
                                           const std::vector<std::uint8_t>& payload,
                                           const BinpackRecordCallback& visit) {
    using Fail = Result<std::uint64_t>;
    if (payload.size() != block.payload_size) {
        return Fail::fail(error_at(path, block.offset, "payload size differs from block header"));
    }
    const std::uint8_t* data = payload.data();
    const std::size_t size = payload.size();
    const std::uint64_t payload_base = block.offset + kBinpackBlockHeaderSize;

    std::uint64_t total_records = 0;
    std::size_t pos = 0;
    BinpackRecord record;
    Board after;
    std::string why;

    while (pos < size) {
        const std::uint64_t chain_offset = payload_base + pos;
        if (size - pos < kBinpackStemSize + 2U) {
            return Fail::fail(error_at(path, chain_offset, "truncated chain (stem or count)"));
        }
        const std::uint8_t* stem = data + pos;

        Board board;
        if (!decode_stem_position(stem, board, why)) {
            return Fail::fail(error_at(path, chain_offset, why));
        }
        const std::uint16_t raw_move = load_be16(stem + 24);
        const std::int16_t stem_score = unsigned_to_signed(load_be16(stem + 26));
        const std::uint16_t ply_and_result = load_be16(stem + 28);
        const std::uint16_t raw_rule50 = load_be16(stem + 30);
        board.ply = static_cast<std::uint32_t>(ply_and_result & 0x3FFFU);
        board.rule50 = raw_rule50;
        // Result field is signedToUnsigned(result): 0 draw, 1 -> -1, 2 -> +1.
        const unsigned result_field = static_cast<unsigned>(ply_and_result >> 14U);
        std::int8_t stem_result = 0;
        if (result_field == 1U) {
            stem_result = -1;
        } else if (result_field == 2U) {
            stem_result = 1;
        } else if (result_field != 0U) {
            return Fail::fail(error_at(path, chain_offset, "invalid result field in stem"));
        }
        const Color stem_side = board.stm;

        PlayedMove played;
        if (!decode_stem_move(board, raw_move, played, why)) {
            return Fail::fail(error_at(path, chain_offset, why));
        }
        fill_record(board, played, stem_score, stem_result, true, record);
        visit(record);
        ++total_records;
        if (!played_move_is_legal(board, played, after)) {
            return Fail::fail(error_at(path, chain_offset, "stem move is illegal"));
        }
        board = after;

        const std::uint16_t entry_count = load_be16(stem + 32);
        BitReader reader(data + pos + kBinpackStemSize + 2U, size - pos - kBinpackStemSize - 2U);
        const std::uint64_t movetext_offset = chain_offset + kBinpackStemSize + 2U;
        std::int16_t previous_score = stem_score;

        for (std::uint16_t entry = 0; entry < entry_count; ++entry) {
            const std::uint64_t here = movetext_offset + reader.consumed_bits() / 8U;
            if (!decode_movetext_move(board, reader, played, why)) {
                return Fail::fail(error_at(path, here,
                                           "chain at offset " + std::to_string(chain_offset) +
                                               ", entry " + std::to_string(entry) + ": " + why));
            }
            std::uint16_t delta_bits = 0;
            if (!read_score_delta(reader, delta_bits, why)) {
                return Fail::fail(error_at(path, here,
                                           "chain at offset " + std::to_string(chain_offset) +
                                               ", entry " + std::to_string(entry) + ": " + why));
            }
            const std::int16_t delta = unsigned_to_signed(delta_bits);
            const std::int16_t score = wrap16(static_cast<int>(delta) -
                                              static_cast<int>(previous_score));
            previous_score = score;

            const std::int8_t result =
                board.stm == stem_side ? stem_result : static_cast<std::int8_t>(-stem_result);
            fill_record(board, played, score, result, false, record);
            visit(record);
            ++total_records;
            if (!played_move_is_legal(board, played, after)) {
                return Fail::fail(error_at(path, here,
                                           "chain at offset " + std::to_string(chain_offset) +
                                               ", entry " + std::to_string(entry) +
                                               ": decoded move is illegal"));
            }
            board = after;
        }
        pos += kBinpackStemSize + 2U + (reader.consumed_bits() + 7U) / 8U;
    }
    return Fail::ok(total_records);
}

// -------------------------------------------------------------------------------------------
// Diagnostics.
// -------------------------------------------------------------------------------------------

std::string binpack_record_fen(const BinpackRecord& record) {
    static constexpr std::string_view kLetters = "pnbrqk";
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const Square sq = square(file, rank);
            char symbol = '\0';
            for (std::size_t color = 0; color < 2; ++color) {
                for (std::size_t type = 0; type < 6; ++type) {
                    if ((record.pieces[color][type] & bit(sq)) != 0) {
                        symbol = kLetters[type];
                        if (color == 0) {
                            symbol = static_cast<char>(symbol - 'a' + 'A');
                        }
                    }
                }
            }
            if (symbol == '\0') {
                ++empty;
            } else {
                if (empty > 0) fen += static_cast<char>('0' + empty);
                empty = 0;
                fen += symbol;
            }
        }
        if (empty > 0) fen += static_cast<char>('0' + empty);
        if (rank > 0) fen += '/';
    }
    fen += record.side_to_move == Color::White ? " w " : " b ";

    std::string castling;
    const std::array<std::pair<Color, char>, 2> sides = {
        {{Color::White, 'K'}, {Color::Black, 'k'}}};
    for (const auto& side : sides) {
        const Color color = side.first;
        const char short_letter = side.second;
        const Bitboard king_bb = record.pieces[index(color)][index(PieceType::King)];
        const int king_file = file_of(static_cast<Square>(std::countr_zero(king_bb)));
        const char long_letter = static_cast<char>(short_letter - 'K' + 'Q');
        std::string part;
        Bitboard rooks = record.castling_rooks & record.pieces[index(color)][index(PieceType::Rook)];
        while (rooks != 0) {
            const Square rook = static_cast<Square>(std::countr_zero(rooks));
            rooks &= rooks - 1U;
            part += file_of(rook) > king_file ? short_letter : long_letter;
        }
        std::sort(part.begin(), part.end(), [short_letter](char a, char b) {
            return (a == short_letter) > (b == short_letter);
        });
        castling += part;
    }
    fen += castling.empty() ? "-" : castling;
    fen += ' ';
    fen += record.en_passant == kNoSquare ? std::string("-") : square_name(record.en_passant);
    fen += ' ' + std::to_string(record.rule50) + ' ' + std::to_string(record.ply / 2U + 1U);
    return fen;
}

}  // namespace mm::data
