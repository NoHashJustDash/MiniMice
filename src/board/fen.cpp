// SPDX-License-Identifier: AGPL-3.0-or-later
#include <algorithm>
#include <bit>
#include <charconv>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/position.h"

namespace mm {
namespace {

constexpr int kMaxFenCounter = 1000000;

Result<int> parse_counter(const std::string& text, bool positive) {
    int value = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(begin, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 0 ||
        (positive && value == 0) || value > kMaxFenCounter) {
        return Result<int>::fail(
            "FEN move counters must be integers in [0, 1000000] (fullmove >= 1)");
    }
    return Result<int>::ok(value);
}

Piece decode_piece(char value) noexcept {
    const bool black = value >= 'a' && value <= 'z';
    const char upper = black ? static_cast<char>(value - 'a' + 'A') : value;
    const auto at = std::string_view{"PNBRQK"}.find(upper);
    return at == std::string_view::npos ? Piece{}
                                        : Piece{.type = static_cast<PieceType>(at),
                                                .color = black ? Color::Black : Color::White};
}

char encode_piece(Piece piece) noexcept {
    const char upper = std::string_view{"PNBRQK"}[index(piece.type)];
    return piece.color == Color::White ? upper : static_cast<char>(upper - 'A' + 'a');
}

}  // namespace

Result<Position> Position::from_fen(std::string_view fen) {
    if (fen.size() > 256) {
        return Result<Position>::fail("FEN exceeds the supported 256-byte input limit");
    }

    std::istringstream stream{std::string{fen}};
    std::vector<std::string> fields;
    std::string field;
    while (stream >> field) {
        fields.push_back(std::move(field));
        if (fields.size() > 6) {
            return Result<Position>::fail("FEN has extra fields");
        }
    }
    if (fields.size() != 4 && fields.size() != 6) {
        return Result<Position>::fail("FEN requires four or six fields");
    }

    Position position;
    StateRecord initial_state;

    int rank = 7;
    int file = 0;
    bool previous_digit = false;
    for (const char value : fields[0]) {
        if (value == '/') {
            if (file != 8 || rank == 0) {
                return Result<Position>::fail("FEN ranks must each contain eight squares");
            }
            --rank;
            file = 0;
            previous_digit = false;
        } else if (value >= '1' && value <= '8') {
            if (previous_digit) {
                return Result<Position>::fail(
                    "FEN adjacent empty-square digits are not canonical");
            }
            file += value - '0';
            if (file > 8) {
                return Result<Position>::fail("FEN rank contains more than eight squares");
            }
            previous_digit = true;
        } else {
            const Piece piece = decode_piece(value);
            if (piece.empty() || file >= 8) {
                return Result<Position>::fail("FEN contains an invalid piece or rank");
            }
            if (piece.type == PieceType::Pawn && (rank == 0 || rank == 7)) {
                return Result<Position>::fail(
                    "FEN pawns cannot occupy the first or eighth rank");
            }
            position.put_piece(square(file++, rank), piece);
            previous_digit = false;
        }
    }
    if (rank != 0 || file != 8) {
        return Result<Position>::fail("FEN piece placement must contain eight complete ranks");
    }

    for (const Color color : {Color::White, Color::Black}) {
        if (std::popcount(position.pieces(color, PieceType::King)) != 1) {
            return Result<Position>::fail("FEN requires exactly one king of each color");
        }
        const int pawns = std::popcount(position.pieces(color, PieceType::Pawn));
        if (pawns > 8 || std::popcount(position.occupancy(color)) > 16) {
            return Result<Position>::fail("FEN exceeds the legal pawn or piece count");
        }
        int promotions = 0;
        for (const PieceType type : {PieceType::Knight, PieceType::Rook, PieceType::Queen}) {
            const int original = type == PieceType::Queen ? 1 : 2;
            promotions += std::max(0, std::popcount(position.pieces(color, type)) - original);
        }
        constexpr Bitboard kLightSquares = 0x55aa55aa55aa55aaULL;
        const Bitboard bishops = position.pieces(color, PieceType::Bishop);
        promotions += std::max(0, std::popcount(bishops & kLightSquares) - 1);
        promotions += std::max(0, std::popcount(bishops & ~kLightSquares) - 1);
        if (promotions > 8 - pawns) {
            return Result<Position>::fail("FEN has more promoted pieces than missing pawns");
        }
    }

    if (fields[1] != "w" && fields[1] != "b") {
        return Result<Position>::fail("FEN active color must be w or b");
    }
    position.side_ = fields[1] == "w" ? Color::White : Color::Black;

    if (fields[2] != "-") {
        for (const char token : fields[2]) {
            const bool black = token >= 'a' && token <= 'z';
            const Color color = black ? Color::Black : Color::White;
            const char upper = black ? static_cast<char>(token - 'a' + 'A') : token;
            const Square king = position.king_square(color);
            const int home_rank = black ? 7 : 0;
            if (rank_of(king) != home_rank) {
                return Result<Position>::fail("FEN castling king must be on its home rank");
            }
            Square rook = kNoSquare;
            if (upper == 'K' || upper == 'Q') {
                const bool kingside = upper == 'K';
                for (int candidate = kingside ? 7 : 0; candidate >= 0 && candidate < 8;
                     candidate += kingside ? -1 : 1) {
                    if (candidate == file_of(king)) break;
                    if (position.piece_at(square(candidate, home_rank)) ==
                        Piece{.type = PieceType::Rook, .color = color}) {
                        rook = square(candidate, home_rank);
                        break;
                    }
                }
            } else if (upper >= 'A' && upper <= 'H') {
                rook = square(upper - 'A', home_rank);
            } else {
                return Result<Position>::fail("FEN contains an invalid castling symbol");
            }
            if (rook == kNoSquare || rook == king ||
                position.piece_at(rook) != Piece{.type = PieceType::Rook, .color = color}) {
                return Result<Position>::fail(
                    "FEN castling right requires the corresponding rook");
            }
            const bool kingside = file_of(rook) > file_of(king);
            auto& right = initial_state.castling_rooks[index(color)][kingside ? 1U : 0U];
            if (right != kNoSquare) {
                return Result<Position>::fail("FEN has duplicate castling rights on one side");
            }
            right = rook;
        }
    }

    if (fields.size() == 6) {
        const auto halfmove = parse_counter(fields[4], false);
        if (!halfmove) return Result<Position>::fail(halfmove.error());
        const auto fullmove = parse_counter(fields[5], true);
        if (!fullmove) return Result<Position>::fail(fullmove.error());
        initial_state.halfmove = halfmove.value();
        position.fullmove_ = fullmove.value();
    } else {
        // EPD 4-field FEN convention: halfmove clock 0, fullmove number 1.
        initial_state.halfmove = 0;
        position.fullmove_ = 1;
    }
    initial_state.plies_since_null = 0;

    if (fields[3] != "-") {
        const auto& target = fields[3];
        if (target.size() != 2 || target[0] < 'a' || target[0] > 'h' ||
            target[1] != (position.side_ == Color::White ? '6' : '3')) {
            return Result<Position>::fail("FEN has an invalid en-passant target");
        }
        const Square ep = square(target[0] - 'a', target[1] - '1');
        const int backward = position.side_ == Color::White ? -8 : 8;
        const auto captured = static_cast<Square>(static_cast<int>(ep) + backward);
        const auto origin = static_cast<Square>(static_cast<int>(ep) - backward);
        if (!position.piece_at(ep).empty() || !position.piece_at(origin).empty() ||
            position.piece_at(captured) !=
                Piece{.type = PieceType::Pawn, .color = opposite(position.side_)} ||
            initial_state.halfmove != 0) {
            return Result<Position>::fail(
                "FEN en-passant target is inconsistent with the last double pawn push");
        }
        // A double push can create a check, but the opposing king cannot already
        // have been in check before that push.
        const Color moving = position.side_;
        const Color pushed = opposite(moving);
        const Square king = position.king_square(moving);
        const Bitboard prev_occ = (position.occupancy() & ~bit(captured)) | bit(origin);
        const bool prev_check =
            is_attacked(position, king, pushed,
                        AttackView{.occupied = prev_occ, .removed = bit(captured)}) ||
            (attacks::pawn(pushed, origin) & bit(king)) != 0;
        if (prev_check) {
            return Result<Position>::fail(
                "FEN en-passant push cannot follow a position with the moving king already in "
                "check");
        }
        // Store the en-passant square only when a legal capture exists.
        initial_state.en_passant = position.effective_en_passant(ep);
    }

    if (is_attacked(position, position.king_square(opposite(position.side_)), position.side_)) {
        return Result<Position>::fail("FEN leaves the non-moving king in check");
    }

    if (std::popcount(attackers_to(position, position.king_square(position.side_),
                                   opposite(position.side_))) > 2) {
        return Result<Position>::fail("FEN has more than two pieces checking the moving king");
    }

    position.states_.push_back(initial_state);
    position.states_.back().key = position.recompute_key();
    position.compute_checkers_and_pinned(position.states_.back());
    return Result<Position>::ok(std::move(position));
}

std::string Position::fen(bool shredder_castling) const {
    std::string result;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const Piece piece = piece_at(square(file, rank));
            if (piece.empty()) {
                ++empty;
                continue;
            }
            if (empty != 0) {
                result += static_cast<char>('0' + empty);
                empty = 0;
            }
            result += encode_piece(piece);
        }
        if (empty != 0) result += static_cast<char>('0' + empty);
        if (rank != 0) result += '/';
    }
    result += side_ == Color::White ? " w " : " b ";
    std::string rights;
    for (const Color color : {Color::White, Color::Black}) {
        for (const bool kingside : {true, false}) {
            const Square rook = castling_rook(color, kingside);
            if (rook == kNoSquare) continue;
            const bool standard =
                file_of(king_square(color)) == 4 && file_of(rook) == (kingside ? 7 : 0);
            char token = !shredder_castling && standard ? (kingside ? 'K' : 'Q')
                                                        : static_cast<char>('A' + file_of(rook));
            if (color == Color::Black) token = static_cast<char>(token - 'A' + 'a');
            rights += token;
        }
    }
    result += rights.empty() ? "-" : rights;
    result += ' ';
    result += en_passant_square() == kNoSquare ? "-" : square_name(en_passant_square());
    result += ' ' + std::to_string(halfmove_clock()) + ' ' + std::to_string(fullmove_number());
    return result;
}

}  // namespace mm
