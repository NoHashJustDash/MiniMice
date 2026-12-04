// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/movegen.h"

#include <bit>
#include <cassert>
#include <optional>
#include <stdexcept>

#include "board/attacks.h"

namespace mm {

Bitboard attackers_to(const Position& position, Square target, Color by,
                      AttackView view) noexcept {
    const auto pieces = [&](PieceType type) noexcept {
        return position.pieces(by, type) & ~view.removed;
    };
    return (attacks::pawn(opposite(by), target) & pieces(PieceType::Pawn)) |
           (attacks::knight(target) & pieces(PieceType::Knight)) |
           (attacks::king(target) & pieces(PieceType::King)) |
           (attacks::bishop(target, view.occupied) &
            (pieces(PieceType::Bishop) | pieces(PieceType::Queen))) |
           (attacks::rook(target, view.occupied) &
            (pieces(PieceType::Rook) | pieces(PieceType::Queen)));
}

Bitboard attackers_to(const Position& position, Square target, Color by) noexcept {
    return attackers_to(position, target, by,
                        AttackView{.occupied = position.occupancy(), .removed = 0});
}

bool is_attacked(const Position& position, Square target, Color by, AttackView view) noexcept {
    return attackers_to(position, target, by, view) != 0;
}

bool is_attacked(const Position& position, Square target, Color by) noexcept {
    return attackers_to(position, target, by) != 0;
}

namespace {

Bitboard horizontal_path(Square from, Square to) noexcept {
    assert(rank_of(from) == rank_of(to));
    Bitboard path = bit(from);
    const int direction = file_of(to) > file_of(from) ? 1 : -1;
    for (int file = file_of(from); file != file_of(to);) {
        file += direction;
        path |= bit(square(file, rank_of(from)));
    }
    return path;
}

bool can_castle(const Position& position, bool kingside) noexcept {
    const Color us = position.side_to_move();
    const Square rook = position.castling_rook(us, kingside);
    if (rook == kNoSquare || position.in_check()) return false;
    const Square king = position.king_square(us);

    const int rank = us == Color::White ? 0 : 7;
    const Square king_to = square(kingside ? 6 : 2, rank);
    const Square rook_to = square(kingside ? 5 : 3, rank);
    const Bitboard origins = bit(king) | bit(rook);
    if (((horizontal_path(king, king_to) | horizontal_path(rook, rook_to)) & position.occupancy() &
         ~origins) != 0) {
        return false;
    }

    // FIDE Chess960 castling: transit squares strictly between king and king_to
    // must not be attacked; final destination safety is checked in is_legal().
    if (king != king_to) {
        const int step = king_to > king ? 1 : -1;
        const Bitboard occ_without_king = position.occupancy() & ~bit(king);
        for (int at = static_cast<int>(king) + step; at != static_cast<int>(king_to); at += step) {
            if (is_attacked(position, static_cast<Square>(at), opposite(us),
                            AttackView{.occupied = occ_without_king, .removed = 0})) {
                return false;
            }
        }
    }
    return true;
}

bool en_passant_keeps_king_safe(const Position& position, Square from, Square to) noexcept {
    const Color us = position.side_to_move();
    const auto captured =
        static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
    const Bitboard occ = (position.occupancy() & ~bit(from) & ~bit(captured)) | bit(to);
    return !is_attacked(position, position.king_square(us), opposite(us),
                        AttackView{.occupied = occ, .removed = bit(captured)});
}

void emit_all_promotions(MoveList& out, Square from, Square to) noexcept {
    out.push_back(Move::make_promotion(from, to, PieceType::Queen));
    out.push_back(Move::make_promotion(from, to, PieceType::Rook));
    out.push_back(Move::make_promotion(from, to, PieceType::Bishop));
    out.push_back(Move::make_promotion(from, to, PieceType::Knight));
}

void emit_underpromotions(MoveList& out, Square from, Square to) noexcept {
    out.push_back(Move::make_promotion(from, to, PieceType::Rook));
    out.push_back(Move::make_promotion(from, to, PieceType::Bishop));
    out.push_back(Move::make_promotion(from, to, PieceType::Knight));
}

Bitboard piece_attacks(PieceType type, Square from, Bitboard occupied) noexcept {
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
        case PieceType::Pawn:
        case PieceType::None:
            assert(false);
            return 0;
    }
    return 0;
}

// Attack set of a non-pawn piece, resolved at compile time so the move loops below carry no
// per-piece type dispatch.
template <PieceType Type>
[[nodiscard]] Bitboard attacks_of(Square from, Bitboard occupied) noexcept {
    if constexpr (Type == PieceType::Knight) {
        return attacks::knight(from);
    } else if constexpr (Type == PieceType::Bishop) {
        return attacks::bishop(from, occupied);
    } else if constexpr (Type == PieceType::Rook) {
        return attacks::rook(from, occupied);
    } else if constexpr (Type == PieceType::Queen) {
        return attacks::queen(from, occupied);
    } else {
        static_assert(Type == PieceType::King);
        return attacks::king(from);
    }
}

// Appends a normal move from every piece of `Type` (ascending from-square) to each square of
// its attack set inside `mask` (ascending to-square).
template <PieceType Type>
void emit_piece_moves(const Position& position, Color us, Bitboard occupied, Bitboard mask,
                      MoveList& out) noexcept {
    Bitboard pieces = position.pieces(us, Type);
    while (pieces != 0) {
        const auto from = static_cast<Square>(std::countr_zero(pieces));
        pieces &= pieces - 1;
        Bitboard targets = attacks_of<Type>(from, occupied) & mask;
        while (targets != 0) {
            const auto to = static_cast<Square>(std::countr_zero(targets));
            targets &= targets - 1;
            out.push_back(Move::make_normal(from, to));
        }
    }
}

// Technique: staged pseudo-legal move generation, Chessprogramming wiki.
void generate_noisy(const Position& position, MoveList& out) noexcept {
    const Color us = position.side_to_move();
    const Color them = opposite(us);
    const Bitboard occupied = position.occupancy();
    const Bitboard capturable = position.occupancy(them) & ~position.pieces(them, PieceType::King);
    const int forward = us == Color::White ? 8 : -8;
    const int promo_rank = us == Color::White ? 7 : 0;
    const Square ep = position.en_passant_square();

    Bitboard pawns = position.pieces(us, PieceType::Pawn);
    while (pawns != 0) {
        const auto from = static_cast<Square>(std::countr_zero(pawns));
        pawns &= pawns - 1;

        const auto push_to = static_cast<Square>(static_cast<int>(from) + forward);
        if (rank_of(push_to) == promo_rank && (occupied & bit(push_to)) == 0) {
            out.push_back(Move::make_promotion(from, push_to, PieceType::Queen));
        }

        Bitboard captures = attacks::pawn(us, from) & capturable;
        while (captures != 0) {
            const auto to = static_cast<Square>(std::countr_zero(captures));
            captures &= captures - 1;
            if (rank_of(to) == promo_rank) {
                emit_all_promotions(out, from, to);
            } else {
                out.push_back(Move::make_normal(from, to));
            }
        }

        if (ep != kNoSquare && (attacks::pawn(us, from) & bit(ep)) != 0) {
            out.push_back(Move::make_en_passant(from, ep));
        }
    }

    emit_piece_moves<PieceType::Knight>(position, us, occupied, capturable, out);
    emit_piece_moves<PieceType::Bishop>(position, us, occupied, capturable, out);
    emit_piece_moves<PieceType::Rook>(position, us, occupied, capturable, out);
    emit_piece_moves<PieceType::Queen>(position, us, occupied, capturable, out);
    emit_piece_moves<PieceType::King>(position, us, occupied, capturable, out);
}

void generate_quiet(const Position& position, MoveList& out) noexcept {
    const Color us = position.side_to_move();
    const Bitboard occupied = position.occupancy();
    const Bitboard empty = ~occupied;
    const int forward = us == Color::White ? 8 : -8;
    const int start_rank = us == Color::White ? 1 : 6;
    const int promo_rank = us == Color::White ? 7 : 0;

    Bitboard pawns = position.pieces(us, PieceType::Pawn);
    while (pawns != 0) {
        const auto from = static_cast<Square>(std::countr_zero(pawns));
        pawns &= pawns - 1;
        const auto to = static_cast<Square>(static_cast<int>(from) + forward);
        if ((occupied & bit(to)) == 0) {
            if (rank_of(to) == promo_rank) {
                emit_underpromotions(out, from, to);
            } else {
                out.push_back(Move::make_normal(from, to));
                if (rank_of(from) == start_rank) {
                    const auto twice = static_cast<Square>(static_cast<int>(to) + forward);
                    if ((occupied & bit(twice)) == 0) {
                        out.push_back(Move::make_normal(from, twice));
                    }
                }
            }
        }
    }

    emit_piece_moves<PieceType::Knight>(position, us, occupied, empty, out);
    emit_piece_moves<PieceType::Bishop>(position, us, occupied, empty, out);
    emit_piece_moves<PieceType::Rook>(position, us, occupied, empty, out);
    emit_piece_moves<PieceType::Queen>(position, us, occupied, empty, out);
    emit_piece_moves<PieceType::King>(position, us, occupied, empty, out);

    for (const bool kingside : {false, true}) {
        if (can_castle(position, kingside)) {
            out.push_back(
                Move::make_castle(position.king_square(us), position.castling_rook(us, kingside)));
        }
    }
}

void generate_evasions(const Position& position, MoveList& out) noexcept {
    assert(position.in_check());
    const Color us = position.side_to_move();
    const Color them = opposite(us);
    const Square ksq = position.king_square(us);
    const Bitboard occupied = position.occupancy();
    const Bitboard enemy_king = position.pieces(them, PieceType::King);

    Bitboard king_targets = attacks::king(ksq) & ~position.occupancy(us) & ~enemy_king;
    while (king_targets != 0) {
        const auto to = static_cast<Square>(std::countr_zero(king_targets));
        king_targets &= king_targets - 1;
        out.push_back(Move::make_normal(ksq, to));
    }

    const Bitboard checkers = position.checkers();
    if ((checkers & (checkers - 1)) != 0) return;  // Double check: only king moves can evade.

    const auto checker_sq = static_cast<Square>(std::countr_zero(checkers));
    const Bitboard target_mask = checkers | attacks::between(ksq, checker_sq);
    const Bitboard capturable = position.occupancy(them) & ~enemy_king;
    const int forward = us == Color::White ? 8 : -8;
    const int start_rank = us == Color::White ? 1 : 6;
    const int promo_rank = us == Color::White ? 7 : 0;
    const Square ep = position.en_passant_square();

    Bitboard pawns = position.pieces(us, PieceType::Pawn);
    while (pawns != 0) {
        const auto from = static_cast<Square>(std::countr_zero(pawns));
        pawns &= pawns - 1;

        const auto to = static_cast<Square>(static_cast<int>(from) + forward);
        if ((occupied & bit(to)) == 0) {
            if ((target_mask & bit(to)) != 0) {
                if (rank_of(to) == promo_rank) {
                    emit_all_promotions(out, from, to);
                } else {
                    out.push_back(Move::make_normal(from, to));
                }
            }
            if (rank_of(from) == start_rank) {
                const auto twice = static_cast<Square>(static_cast<int>(to) + forward);
                if ((occupied & bit(twice)) == 0 && (target_mask & bit(twice)) != 0) {
                    out.push_back(Move::make_normal(from, twice));
                }
            }
        }

        Bitboard captures = attacks::pawn(us, from) & capturable & target_mask;
        while (captures != 0) {
            const auto target = static_cast<Square>(std::countr_zero(captures));
            captures &= captures - 1;
            if (rank_of(target) == promo_rank) {
                emit_all_promotions(out, from, target);
            } else {
                out.push_back(Move::make_normal(from, target));
            }
        }

        if (ep != kNoSquare && (attacks::pawn(us, from) & bit(ep)) != 0) {
            const auto cap_sq =
                static_cast<Square>(static_cast<int>(ep) + (us == Color::White ? -8 : 8));
            if (cap_sq == checker_sq || (target_mask & bit(ep)) != 0) {
                out.push_back(Move::make_en_passant(from, ep));
            }
        }
    }

    emit_piece_moves<PieceType::Knight>(position, us, occupied, target_mask, out);
    emit_piece_moves<PieceType::Bishop>(position, us, occupied, target_mask, out);
    emit_piece_moves<PieceType::Rook>(position, us, occupied, target_mask, out);
    emit_piece_moves<PieceType::Queen>(position, us, occupied, target_mask, out);
}

}  // namespace

void generate(const Position& position, GenStage stage, MoveList& out) noexcept {
    switch (stage) {
        case GenStage::Noisy:
            generate_noisy(position, out);
            break;
        case GenStage::Quiet:
            generate_quiet(position, out);
            break;
        case GenStage::Evasions:
            generate_evasions(position, out);
            break;
        case GenStage::All:
            if (position.in_check()) {
                generate_evasions(position, out);
            } else {
                generate_noisy(position, out);
                generate_quiet(position, out);
            }
            break;
    }
}

bool is_legal(const Position& position, Move move) noexcept {
    const Color us = position.side_to_move();
    const Color them = opposite(us);
    const Square from = move.from();
    const Square to = move.to();

    if (move.kind() == MoveKind::EnPassant) {
        return en_passant_keeps_king_safe(position, from, to);
    }

    if (move.kind() == MoveKind::Castle) {
        const bool kingside = file_of(to) > file_of(from);
        const int rank = us == Color::White ? 0 : 7;
        const Square king_to = square(kingside ? 6 : 2, rank);
        const Square rook_to = square(kingside ? 5 : 3, rank);
        const Bitboard occ =
            (position.occupancy() & ~bit(from) & ~bit(to)) | bit(king_to) | bit(rook_to);
        return !is_attacked(position, king_to, them, AttackView{.occupied = occ, .removed = 0});
    }

    if ((position.pieces(us, PieceType::King) & bit(from)) != 0) {
        const Bitboard occ_no_king = position.occupancy() & ~bit(from);
        return !is_attacked(position, to, them, AttackView{.occupied = occ_no_king, .removed = 0});
    }

    const Bitboard checkers = position.checkers();
    const bool pinned = (position.pinned() & bit(from)) != 0;
    if (checkers == 0 && !pinned) return true;

    const Square ksq = position.king_square(us);
    if (checkers != 0) {
        if ((checkers & (checkers - 1)) != 0) return false;
        const auto checker_sq = static_cast<Square>(std::countr_zero(checkers));
        const Bitboard check_mask = checkers | attacks::between(ksq, checker_sq);
        if ((check_mask & bit(to)) == 0) return false;
    }

    if (pinned) return (attacks::line(ksq, from) & bit(to)) != 0;
    return true;
}

// Technique: check detection without make (direct check from the destination square plus
// discovery through the vacated squares, using the occupancy after the move), Chessprogramming
// wiki. The opponent is never in check before the move, so any attack on its king after the move
// comes from the moved piece or from a slider whose line was opened by a vacated square.
bool gives_check(const Position& position, Move move) noexcept {
    const Color us = position.side_to_move();
    const Square king = position.king_square(opposite(us));
    const Bitboard king_bb = bit(king);
    const Square from = move.from();
    const Square to = move.to();
    const MoveKind kind = move.kind();

    if (kind == MoveKind::Castle) {
        // `to` is the own rook's square. King and rook swap onto their castled squares, which
        // can open or block lines, so the whole slider picture is recomputed (castling is rare).
        const bool kingside = file_of(to) > file_of(from);
        const int rank = rank_of(from);
        const Square king_to = square(kingside ? 6 : 2, rank);
        const Square rook_to = square(kingside ? 5 : 3, rank);
        const Bitboard occupied =
            (position.occupancy() & ~(bit(from) | bit(to))) | bit(king_to) | bit(rook_to);
        const Bitboard queens = position.pieces(us, PieceType::Queen);
        const Bitboard straight =
            (position.pieces(us, PieceType::Rook) & ~bit(to)) | bit(rook_to) | queens;
        const Bitboard diagonal = position.pieces(us, PieceType::Bishop) | queens;
        return ((attacks::rook(king, occupied) & straight) |
                (attacks::bishop(king, occupied) & diagonal)) != 0;
    }

    const Bitboard from_bb = bit(from);
    Bitboard occupied = (position.occupancy() & ~from_bb) | bit(to);
    const PieceType final_type =
        move.is_promotion() ? move.promotion() : position.piece_at(from).type;

    // Direct check by the piece that now stands on `to`. A slider is only looked up in the
    // magic tables when it shares a line with the king.
    switch (final_type) {
        case PieceType::Pawn:
            if ((attacks::pawn(us, to) & king_bb) != 0) return true;
            break;
        case PieceType::Knight:
            if ((attacks::knight(to) & king_bb) != 0) return true;
            break;
        case PieceType::Bishop:
            if (attacks::line(to, king) != 0 && (attacks::bishop(to, occupied) & king_bb) != 0) {
                return true;
            }
            break;
        case PieceType::Rook:
            if (attacks::line(to, king) != 0 && (attacks::rook(to, occupied) & king_bb) != 0) {
                return true;
            }
            break;
        case PieceType::Queen:
            if (attacks::line(to, king) != 0 && (attacks::queen(to, occupied) & king_bb) != 0) {
                return true;
            }
            break;
        case PieceType::King:
        case PieceType::None:
            break;
    }

    const Bitboard queens = position.pieces(us, PieceType::Queen);
    if (kind == MoveKind::EnPassant) {
        // The captured pawn's square is vacated too; either vacated square can open a line.
        const auto captured =
            static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
        occupied &= ~bit(captured);
        const Bitboard straight = position.pieces(us, PieceType::Rook) | queens;
        const Bitboard diagonal = position.pieces(us, PieceType::Bishop) | queens;
        return ((attacks::rook(king, occupied) & straight) |
                (attacks::bishop(king, occupied) & diagonal)) != 0;
    }

    // Discovery: only a slider on the line through the king and the vacated square can be
    // uncovered. The moved piece itself was handled above, so it is excluded here.
    const Bitboard ray = attacks::line(king, from);
    if (ray == 0) return false;
    const Bitboard straight = (position.pieces(us, PieceType::Rook) | queens) & ~from_bb;
    const Bitboard diagonal = (position.pieces(us, PieceType::Bishop) | queens) & ~from_bb;
    if (((straight | diagonal) & ray) == 0) return false;
    return ((attacks::rook(king, occupied) & straight) |
            (attacks::bishop(king, occupied) & diagonal)) != 0;
}

bool is_pseudo_legal(const Position& position, Move move) noexcept {
    const MoveKind kind = move.kind();
    if (kind != MoveKind::Promotion && (move.raw() >> 14U) != 0) return false;

    const Square from = move.from();
    const Square to = move.to();
    if (from == to) return false;

    const Color us = position.side_to_move();
    const Piece moving = position.piece_at(from);
    if (moving.empty() || moving.color != us) return false;

    if (kind == MoveKind::Castle) {
        if (moving.type != PieceType::King) return false;
        if (to == position.castling_rook(us, true)) return can_castle(position, true);
        if (to == position.castling_rook(us, false)) return can_castle(position, false);
        return false;
    }

    const Piece target = position.piece_at(to);
    if (!target.empty() && (target.color == us || target.type == PieceType::King)) return false;

    const int forward = us == Color::White ? 8 : -8;
    const int promo_rank = us == Color::White ? 7 : 0;

    if (kind == MoveKind::EnPassant) {
        if (moving.type != PieceType::Pawn) return false;
        if (to != position.en_passant_square()) return false;
        if ((attacks::pawn(us, from) & bit(to)) == 0) return false;
        if (position.in_check()) {
            const Bitboard checkers = position.checkers();
            if ((checkers & (checkers - 1)) != 0) return false;
            const auto checker_sq = static_cast<Square>(std::countr_zero(checkers));
            const auto cap_sq = static_cast<Square>(static_cast<int>(to) - forward);
            const Bitboard target_mask =
                checkers | attacks::between(position.king_square(us), checker_sq);
            if (cap_sq != checker_sq && (target_mask & bit(to)) == 0) return false;
        }
        return true;
    }

    if (kind == MoveKind::Promotion) {
        if (moving.type != PieceType::Pawn || rank_of(to) != promo_rank) return false;
        const bool is_push =
            (static_cast<int>(to) == static_cast<int>(from) + forward) && target.empty();
        const bool is_capture = ((attacks::pawn(us, from) & bit(to)) != 0) && !target.empty();
        if (!is_push && !is_capture) return false;
        if (position.in_check()) {
            const Bitboard checkers = position.checkers();
            if ((checkers & (checkers - 1)) != 0) return false;
            const auto checker_sq = static_cast<Square>(std::countr_zero(checkers));
            const Bitboard target_mask =
                checkers | attacks::between(position.king_square(us), checker_sq);
            if ((target_mask & bit(to)) == 0) return false;
        }
        return true;
    }

    // MoveKind::Normal
    if (moving.type == PieceType::Pawn) {
        if (rank_of(to) == 0 || rank_of(to) == 7) return false;
        const int start_rank = us == Color::White ? 1 : 6;
        const bool is_push =
            (static_cast<int>(to) == static_cast<int>(from) + forward) && target.empty();
        const bool is_double =
            rank_of(from) == start_rank &&
            static_cast<int>(to) == static_cast<int>(from) + 2 * forward && target.empty() &&
            position.piece_at(static_cast<Square>(static_cast<int>(from) + forward)).empty();
        const bool is_capture = ((attacks::pawn(us, from) & bit(to)) != 0) && !target.empty();
        if (!is_push && !is_double && !is_capture) return false;
    } else {
        if ((piece_attacks(moving.type, from, position.occupancy()) & bit(to)) == 0) return false;
    }

    if (position.in_check() && moving.type != PieceType::King) {
        const Bitboard checkers = position.checkers();
        if ((checkers & (checkers - 1)) != 0) return false;
        const auto checker_sq = static_cast<Square>(std::countr_zero(checkers));
        const Bitboard target_mask =
            checkers | attacks::between(position.king_square(us), checker_sq);
        if ((target_mask & bit(to)) == 0) return false;
    }
    return true;
}

MoveList legal_moves(const Position& position) noexcept {
    MoveList pseudo;
    generate(position, GenStage::All, pseudo);
    MoveList legal;
    for (const Move move : pseudo) {
        if (is_legal(position, move)) legal.push_back(move);
    }
    return legal;
}

Result<void> validate_uci_castling_mode(const Position& position, bool chess960) {
    if (chess960) return Result<void>::ok();
    for (const Color color : {Color::White, Color::Black}) {
        const int home_rank = color == Color::White ? 0 : 7;
        for (const bool kingside : {false, true}) {
            const Square rook = position.castling_rook(color, kingside);
            if (rook != kNoSquare && (position.king_square(color) != square(4, home_rank) ||
                                      rook != square(kingside ? 7 : 0, home_rank))) {
                return Result<void>::fail(
                    "Nonstandard castling configuration requires UCI_Chess960=true");
            }
        }
    }
    return Result<void>::ok();
}

std::string move_to_uci(Move move, bool chess960) {
    if (move.kind() == MoveKind::Castle && !chess960 &&
        (file_of(move.from()) != 4 || (rank_of(move.from()) != 0 && rank_of(move.from()) != 7) ||
         rank_of(move.to()) != rank_of(move.from()) ||
         (file_of(move.to()) != 0 && file_of(move.to()) != 7))) {
        throw std::invalid_argument(
            "Nonstandard castling serialization requires UCI_Chess960=true");
    }
    const Square to =
        move.kind() == MoveKind::Castle && !chess960
            ? square(file_of(move.to()) > file_of(move.from()) ? 6 : 2, rank_of(move.from()))
            : move.to();
    std::string result = square_name(move.from()) + square_name(to);
    if (move.is_promotion()) {
        result += std::string_view{"pnbrqk"}[index(move.promotion())];
    }
    return result;
}

Result<Move> parse_uci_move(const Position& position, std::string_view text, bool chess960) {
    if (text.size() != 4 && text.size() != 5) {
        return Result<Move>::fail(
            "UCI move requires four square characters and an optional promotion");
    }
    const auto mode = validate_uci_castling_mode(position, chess960);
    if (!mode) return Result<Move>::fail(mode.error());

    std::optional<Move> match;
    for (const Move move : legal_moves(position)) {
        if (move_to_uci(move, chess960) == text) {
            if (match) return Result<Move>::fail("Ambiguous UCI move: " + std::string{text});
            match = move;
        }
    }
    if (match) return Result<Move>::ok(*match);
    return Result<Move>::fail("Illegal or malformed UCI move: " + std::string{text});
}

}  // namespace mm
