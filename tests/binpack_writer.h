// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

// TEST-ONLY .binpack encoder. It is the inverse of src/data/binpack.cpp and follows the format
// description in the header comment of src/data/binpack.h (and the reader's own conventions):
//
//   block   := "BINP" u32le(payload_size) payload
//   chain   := stem(32, big endian) u16be(count) bitstream
//   stem    := position(24) move(2) score(2) ply_and_result(2) rule50(2)
//   bitstream entry := piece_index move_index score_groups      (MSB-first bit packing)
//
// A chain of n moves is the stem position with its move followed by n - 1 movetext entries, so it
// decodes to exactly n records. Scores are the scores of the positions before each move.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "board/attacks.h"
#include "board/position.h"
#include "board/types.h"
#include "data/binpack.h"

namespace mm::test::binpack {

namespace detail {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::logic_error(std::string("binpack_writer: ") + message);
}

[[nodiscard]] inline unsigned popcount(Bitboard bb) noexcept {
    return static_cast<unsigned>(std::popcount(bb));
}

// Number of bits that encode a value in [0, n - 1]; zero bits when there is a single choice.
[[nodiscard]] inline unsigned width_for(unsigned n) noexcept {
    return n <= 1U ? 0U : static_cast<unsigned>(std::bit_width(n - 1U));
}

class BitWriter {
   public:
    // Appends the low `count` bits of `value`, most significant bit first.
    void put(std::uint32_t value, unsigned count) {
        for (unsigned i = count; i-- > 0U;) {
            const std::uint32_t one = (value >> i) & 1U;
            if ((used_ & 7U) == 0U) bytes_.push_back(0);
            if (one != 0U) {
                bytes_.back() = static_cast<std::uint8_t>(
                    bytes_.back() | static_cast<unsigned>(0x80U >> (used_ & 7U)));
            }
            ++used_;
        }
    }

    [[nodiscard]] const std::vector<std::uint8_t>& bytes() const noexcept { return bytes_; }

   private:
    std::vector<std::uint8_t> bytes_;
    std::size_t used_ = 0;
};

inline void put_be16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value >> 8U));
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
}

// signedToUnsigned of the format document: flip the value bits of a negative number, then rotate
// left by one.
[[nodiscard]] inline std::uint16_t signed_to_unsigned(std::int16_t value) noexcept {
    std::uint32_t u = static_cast<std::uint16_t>(value);
    if ((u & 0x8000U) != 0U) u ^= 0x7FFFU;
    return static_cast<std::uint16_t>(((u << 1U) | (u >> 15U)) & 0xFFFFU);
}

[[nodiscard]] inline std::int16_t wrap16(int value) noexcept {
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(static_cast<unsigned>(value) &
                                                                0xFFFFU));
}

// Score of one entry: 5-bit groups, continuation bit first and then four data bits, least
// significant group first, at most four groups.
inline void put_score(BitWriter& out, std::uint16_t value) {
    for (unsigned group = 0; group < 4U; ++group) {
        const std::uint32_t data = (static_cast<std::uint32_t>(value) >> (4U * group)) & 15U;
        const bool more =
            group < 3U && (static_cast<std::uint32_t>(value) >> (4U * (group + 1U))) != 0U;
        out.put((more ? 16U : 0U) | data, 5U);
        if (!more) return;
    }
}

// Pawn targets as the movetext defines them: pushes onto empty squares (double push from the
// start rank when both squares are empty), captures onto enemy pieces and the en-passant square.
[[nodiscard]] inline Bitboard pawn_destinations(const Position& pos, Square from, Square ep) {
    const Color us = pos.side_to_move();
    const Bitboard occupied = pos.occupancy();
    const int step = us == Color::White ? 8 : -8;
    const int start_rank = us == Color::White ? 1 : 6;
    Bitboard dests = 0;
    const int one = static_cast<int>(from) + step;
    if (one >= 0 && one < 64 && (occupied & bit(static_cast<Square>(one))) == 0U) {
        dests |= bit(static_cast<Square>(one));
        const int two = one + step;
        if (rank_of(from) == start_rank && (occupied & bit(static_cast<Square>(two))) == 0U) {
            dests |= bit(static_cast<Square>(two));
        }
    }
    Bitboard targets = pos.occupancy(opposite(us));
    if (ep != kNoSquare) targets |= bit(ep);
    dests |= attacks::pawn(us, from) & targets;
    return dests;
}

[[nodiscard]] inline Bitboard piece_attacks(PieceType type, Square from, Bitboard occupied) {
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
            throw std::logic_error("binpack_writer: piece has no attack set");
    }
}

[[nodiscard]] inline Bitboard castling_rook_mask(const Position& pos, Color color) {
    Bitboard mask = 0;
    for (const bool kingside : {false, true}) {
        const Square rook = pos.castling_rook(color, kingside);
        if (rook != kNoSquare) mask |= bit(rook);
    }
    return mask;
}

// The square a double pawn push passes over, whether or not an en-passant capture is legal.
[[nodiscard]] inline Square double_push_square(const Position& pos, Move move) {
    const Piece mover = pos.piece_at(move.from());
    if (mover.type != PieceType::Pawn || move.kind() != MoveKind::Normal) return kNoSquare;
    const int diff = static_cast<int>(move.to()) - static_cast<int>(move.from());
    if (diff != 16 && diff != -16) return kNoSquare;
    return static_cast<Square>((static_cast<int>(move.from()) + static_cast<int>(move.to())) / 2);
}

// Piece index among the side's pieces in ascending square order, then the move index among that
// piece's destinations (castling moves of a king follow its ordinary destinations; a promoting
// pawn has four choices per destination).
inline void put_movetext_move(const Position& pos, Square ep, Move move, BitWriter& out) {
    const Color us = pos.side_to_move();
    const Bitboard own = pos.occupancy(us);
    const Bitboard occupied = pos.occupancy();
    const Square from = move.from();
    const Square to = move.to();
    require((own & bit(from)) != 0U, "moving piece does not belong to the side to move");
    out.put(popcount(own & (bit(from) - 1U)), width_for(popcount(own)));

    const PieceType type = pos.piece_at(from).type;
    if (type == PieceType::Pawn) {
        const Bitboard dests = pawn_destinations(pos, from, ep);
        require((dests & bit(to)) != 0U, "pawn move is not in the destination set");
        const bool promoting = rank_of(from) == (us == Color::White ? 6 : 1);
        const unsigned dest_count = popcount(dests);
        const unsigned dest_index = popcount(dests & (bit(to) - 1U));
        if (promoting) {
            require(move.is_promotion(), "pawn on the seventh rank must promote");
            const unsigned promo = static_cast<unsigned>(move.promotion()) -
                                   static_cast<unsigned>(PieceType::Knight);
            out.put((dest_index << 2U) | promo, width_for(dest_count * 4U));
        } else {
            out.put(dest_index, width_for(dest_count));
        }
    } else if (type == PieceType::King) {
        const Bitboard dests = attacks::king(from) & ~own;
        const Bitboard castles = castling_rook_mask(pos, us);
        const unsigned dest_count = popcount(dests);
        unsigned move_index = 0;
        if (move.kind() == MoveKind::Castle) {
            require((castles & bit(to)) != 0U, "castling move has no matching right");
            move_index = dest_count + popcount(castles & (bit(to) - 1U));
        } else {
            require((dests & bit(to)) != 0U, "king move is not in the destination set");
            move_index = popcount(dests & (bit(to) - 1U));
        }
        out.put(move_index, width_for(dest_count + popcount(castles)));
    } else {
        const Bitboard dests = piece_attacks(type, from, occupied) & ~own;
        require((dests & bit(to)) != 0U, "move is not in the destination set");
        out.put(popcount(dests & (bit(to) - 1U)), width_for(popcount(dests)));
    }
}

// 24-byte stem position: big-endian occupancy, then one nibble per occupied square (low nibble
// first). Codes: 2 * type + color for ordinary pieces, 12 for the pawn that has just made a double
// step while an en-passant capture is legal, 13 / 14 for white / black rooks that carry a castling
// right, 15 for the black king when black is to move and no en-passant pawn implies it.
[[nodiscard]] inline std::array<std::uint8_t, 24> pack_stem_position(const Position& pos) {
    std::array<std::uint8_t, 24> out{};
    const Bitboard occupancy = pos.occupancy();
    for (unsigned i = 0; i < 8U; ++i) {
        out[i] = static_cast<std::uint8_t>(occupancy >> (56U - 8U * i));
    }
    const Color stm = pos.side_to_move();
    const Square ep = pos.en_passant_square();
    Square ep_pawn = kNoSquare;
    if (ep != kNoSquare) {
        ep_pawn = static_cast<Square>(stm == Color::Black ? static_cast<int>(ep) + 8
                                                          : static_cast<int>(ep) - 8);
    }
    const std::array<Bitboard, 2> rights = {castling_rook_mask(pos, Color::White),
                                            castling_rook_mask(pos, Color::Black)};

    unsigned slot = 0;
    Bitboard remaining = occupancy;
    while (remaining != 0U) {
        const auto sq = static_cast<Square>(std::countr_zero(remaining));
        remaining &= remaining - 1U;
        const Piece piece = pos.piece_at(sq);
        unsigned code = 0;
        if (sq == ep_pawn) {
            code = 12U;
        } else if (piece.type == PieceType::Rook && (rights[index(piece.color)] & bit(sq)) != 0U) {
            code = piece.color == Color::White ? 13U : 14U;
        } else if (piece.type == PieceType::King && piece.color == Color::Black &&
                   stm == Color::Black && ep == kNoSquare) {
            code = 15U;
        } else {
            code = static_cast<unsigned>(piece.type) * 2U + (piece.color == Color::Black ? 1U : 0U);
        }
        require(slot < 32U, "more than 32 pieces");
        std::uint8_t& byte = out[8U + (slot >> 1U)];
        byte = static_cast<std::uint8_t>(byte | ((slot & 1U) == 0U ? code : (code << 4U)));
        ++slot;
    }
    return out;
}

// 2-byte stem move: type(2) from(6) to(6) promotion(2); 0 normal, 1 promotion, 2 castling (king
// square to own rook square), 3 en passant.
[[nodiscard]] inline std::uint16_t pack_stem_move(Move move) {
    unsigned type = 0;
    unsigned promo = 0;
    switch (move.kind()) {
        case MoveKind::Normal:
            type = 0U;
            break;
        case MoveKind::Promotion:
            type = 1U;
            promo = static_cast<unsigned>(move.promotion()) -
                    static_cast<unsigned>(PieceType::Knight);
            break;
        case MoveKind::Castle:
            type = 2U;
            break;
        case MoveKind::EnPassant:
            type = 3U;
            break;
    }
    return static_cast<std::uint16_t>((type << 14U) | (static_cast<unsigned>(move.from()) << 8U) |
                                      (static_cast<unsigned>(move.to()) << 2U) | promo);
}

}  // namespace detail

// Encodes one chain. moves[k] is the move played from the k-th position of the chain, scores[k]
// the score of that position (side to move's view). `result` is the game result from the point of
// view of the side to move at the stem (-1 loss, 0 draw, 1 win).
//
// With naive_en_passant the movetext counts the en-passant square after EVERY double pawn push,
// legal capture or not. That is the wrong convention (the format sets it only when a legal
// capture exists); tests use it to show that such a stream differs from the correct one.
[[nodiscard]] inline std::vector<std::uint8_t> encode_chain(const Position& start,
                                                            const std::vector<Move>& moves,
                                                            const std::vector<std::int16_t>& scores,
                                                            std::int8_t result,
                                                            bool naive_en_passant = false) {
    detail::require(!moves.empty(), "a chain needs at least one move");
    detail::require(moves.size() == scores.size(), "one score per move is required");
    detail::require(moves.size() <= 65536U, "too many moves for one chain");
    detail::require(result >= -1 && result <= 1, "result must be -1, 0 or 1");

    Position pos = start;
    const Color stem_side = pos.side_to_move();
    const int ply = (pos.fullmove_number() - 1) * 2 + (stem_side == Color::Black ? 1 : 0);
    detail::require(ply >= 0 && ply <= 0x3FFF, "ply does not fit in 14 bits");
    detail::require(pos.halfmove_clock() >= 0 && pos.halfmove_clock() <= 0xFFFF,
                    "rule50 does not fit in 16 bits");
    const unsigned result_field = result == 0 ? 0U : (result < 0 ? 1U : 2U);

    std::vector<std::uint8_t> out;
    const std::array<std::uint8_t, 24> stem_position = detail::pack_stem_position(pos);
    out.insert(out.end(), stem_position.begin(), stem_position.end());
    detail::put_be16(out, detail::pack_stem_move(moves[0]));
    detail::put_be16(out, detail::signed_to_unsigned(scores[0]));
    detail::put_be16(out, static_cast<std::uint16_t>(static_cast<unsigned>(ply) |
                                                     (result_field << 14U)));
    detail::put_be16(out, static_cast<std::uint16_t>(pos.halfmove_clock()));
    detail::put_be16(out, static_cast<std::uint16_t>(moves.size() - 1U));

    detail::BitWriter bits;
    Square naive_ep = detail::double_push_square(pos, moves[0]);
    pos.make_move(moves[0]);
    std::int16_t previous_score = scores[0];
    for (std::size_t k = 1; k < moves.size(); ++k) {
        const Square ep = naive_en_passant ? naive_ep : pos.en_passant_square();
        detail::put_movetext_move(pos, ep, moves[k], bits);
        // The stored value is the signed-to-unsigned image of (previous score + current score).
        const std::int16_t sum =
            detail::wrap16(static_cast<int>(scores[k]) + static_cast<int>(previous_score));
        detail::put_score(bits, detail::signed_to_unsigned(sum));
        previous_score = scores[k];
        naive_ep = detail::double_push_square(pos, moves[k]);
        pos.make_move(moves[k]);
    }
    out.insert(out.end(), bits.bytes().begin(), bits.bytes().end());
    return out;
}

// "BINP" + u32 little-endian payload size + payload.
[[nodiscard]] inline std::vector<std::uint8_t> wrap_block(const std::vector<std::uint8_t>& payload) {
    detail::require(payload.size() <= 0xFFFFFFFFU, "block payload too large");
    std::vector<std::uint8_t> out;
    for (const char c : data::kBinpackMagic) out.push_back(static_cast<std::uint8_t>(c));
    const auto size = static_cast<std::uint32_t>(payload.size());
    for (unsigned i = 0; i < 4U; ++i) {
        out.push_back(static_cast<std::uint8_t>((size >> (8U * i)) & 0xFFU));
    }
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// One block holding the given chains back to back.
[[nodiscard]] inline std::vector<std::uint8_t> encode_block(
    const std::vector<std::vector<std::uint8_t>>& chains) {
    std::vector<std::uint8_t> payload;
    for (const auto& chain : chains) payload.insert(payload.end(), chain.begin(), chain.end());
    return wrap_block(payload);
}

inline void write_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    detail::require(static_cast<bool>(out), "cannot create the output file");
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
    detail::require(static_cast<bool>(out), "cannot write the output file");
}

}  // namespace mm::test::binpack
