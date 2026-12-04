// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/position.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "board/attacks.h"
#include "board/movegen.h"
#include "board/zobrist.h"

namespace mm {

void StateStack::overflow() {
    throw std::length_error(
        "position history exceeds the supported capacity of " + std::to_string(kCapacity) +
        " states (game plies plus search depth)");
}

Square Position::king_square(Color color) const noexcept {
    const Bitboard kings = pieces(color, PieceType::King);
    assert(std::popcount(kings) == 1);
    return static_cast<Square>(std::countr_zero(kings));
}

void Position::put_piece(Square at, Piece piece) noexcept {
    assert(at < 64 && !piece.empty() && board_[at].empty());
    const Bitboard mask = bit(at);
    board_[at] = piece;
    pieces_[index(piece.color)][index(piece.type)] |= mask;
    occupied_[index(piece.color)] |= mask;
}

void Position::remove_piece(Square at) noexcept {
    assert(at < 64 && !board_[at].empty());
    const Piece old = board_[at];
    const Bitboard mask = ~bit(at);
    board_[at] = {};
    pieces_[index(old.color)][index(old.type)] &= mask;
    occupied_[index(old.color)] &= mask;
}

void Position::put_piece(Square at, Piece piece, std::uint64_t& hash) noexcept {
    put_piece(at, piece);
    hash ^= zobrist::piece(piece.color, piece.type, at);
}

void Position::remove_piece(Square at, std::uint64_t& hash) noexcept {
    const Piece old = board_[at];
    remove_piece(at);
    hash ^= zobrist::piece(old.color, old.type, at);
}

void Position::move_piece(Square from, Square to) noexcept {
    assert(from < 64 && to < 64 && !board_[from].empty() && board_[to].empty());
    const Piece piece = board_[from];
    const Bitboard both = bit(from) | bit(to);
    board_[from] = {};
    board_[to] = piece;
    pieces_[index(piece.color)][index(piece.type)] ^= both;
    occupied_[index(piece.color)] ^= both;
}

void Position::move_piece(Square from, Square to, std::uint64_t& hash) noexcept {
    const Piece piece = board_[from];
    move_piece(from, to);
    hash ^= zobrist::piece(piece.color, piece.type, from) ^
            zobrist::piece(piece.color, piece.type, to);
}

Square Position::effective_en_passant(Square candidate) const noexcept {
    if (candidate == kNoSquare) return kNoSquare;
    const Color us = side_;
    const Color them = opposite(us);
    Bitboard pawns = attacks::pawn(them, candidate) & pieces(us, PieceType::Pawn);
    if (pawns == 0) return kNoSquare;

    const auto captured =
        static_cast<Square>(static_cast<int>(candidate) + (us == Color::White ? -8 : 8));
    const Square ksq = king_square(us);
    while (pawns != 0) {
        const auto from = static_cast<Square>(std::countr_zero(pawns));
        pawns &= pawns - 1;
        const Bitboard occ = (occupancy() & ~bit(from) & ~bit(captured)) | bit(candidate);
        if (!is_attacked(*this, ksq, them, AttackView{.occupied = occ, .removed = bit(captured)})) {
            return candidate;
        }
    }
    return kNoSquare;
}

void Position::compute_checkers_and_pinned(StateRecord& state) const noexcept {
    const Color us = side_;
    const Color them = opposite(us);
    const Square ksq = king_square(us);
    const Bitboard occ = occupancy();
    const Bitboard ours = occupied_[index(us)];

    const Bitboard queens = pieces(them, PieceType::Queen);
    const Bitboard orthogonal = pieces(them, PieceType::Rook) | queens;
    const Bitboard diagonal = pieces(them, PieceType::Bishop) | queens;

    // Attackers of our king (the same set as attackers_to(ksq, them)). The non-sliders first;
    // the sliders come from the sniper loop below.
    Bitboard king_attackers = (attacks::pawn(us, ksq) & pieces(them, PieceType::Pawn)) |
                              (attacks::knight(ksq) & pieces(them, PieceType::Knight)) |
                              (attacks::king(ksq) & pieces(them, PieceType::King));

    // Snipers: enemy sliders that would see the king on an empty board. A sniper with nothing
    // between it and the king gives check (exactly the set bishop(ksq, occ) & diagonal |
    // rook(ksq, occ) & orthogonal); one with exactly one piece, ours, between pins that piece
    // (Chessprogramming wiki, Checks and Pinned Pieces). A queen lies on either a line or a
    // diagonal of the king, never both, so each sniper is seen once.
    Bitboard snipers =
        (attacks::rook_rays(ksq) & orthogonal) | (attacks::bishop_rays(ksq) & diagonal);

    Bitboard pinned_mask = 0;
    while (snipers != 0) {
        const auto sniper = static_cast<Square>(std::countr_zero(snipers));
        snipers &= snipers - 1;
        const Bitboard blockers = attacks::between(ksq, sniper) & occ;
        if (blockers == 0) {
            king_attackers |= bit(sniper);
        } else if ((blockers & (blockers - 1)) == 0 && (blockers & ours) != 0) {
            pinned_mask |= blockers;
        }
    }
    state.checkers = king_attackers;
    state.pinned = pinned_mask;
}

std::uint64_t Position::recompute_key() const noexcept {
    std::uint64_t hash = 0;
    for (Square at = 0; at < 64; ++at) {
        const Piece piece = board_[at];
        if (!piece.empty()) hash ^= zobrist::piece(piece.color, piece.type, at);
    }
    if (side_ == Color::Black) hash ^= zobrist::side();
    for (const Color color : {Color::White, Color::Black}) {
        for (const bool kingside : {false, true}) {
            const Square rook = castling_rook(color, kingside);
            if (rook != kNoSquare) hash ^= zobrist::castling(color, kingside, rook);
        }
    }
    const Square ep = effective_en_passant(en_passant_square());
    if (ep != kNoSquare) hash ^= zobrist::en_passant(ep);
    return hash;
}

void Position::make_move(Move move) {
    assert(!states_.empty());
    // Push first: the capacity check throws before any board change, and the new top record is
    // built in place from the previous one (no temporary copies). Nothing below reads the
    // history through states_, so the early push is not observable.
    StateRecord& next = states_.push_copy_of_back();  // starts as a copy of the previous state

    const Color us = side_;
    const Color them = opposite(us);
    const Square from = move.from();
    const Square to = move.to();
    const Piece moving = board_[from];
    assert(!moving.empty() && moving.color == us);

    next.key ^= zobrist::side();
    if (next.en_passant != kNoSquare) {
        next.key ^= zobrist::en_passant(next.en_passant);
        next.en_passant = kNoSquare;
    }
    next.captured = {};

    Square ep_candidate = kNoSquare;

    switch (move.kind()) {
        case MoveKind::Castle: {
            // Remove both origins before placing either piece to handle Chess960 swaps.
            const bool kingside = file_of(to) > file_of(from);
            const int rank = us == Color::White ? 0 : 7;
            remove_piece(from, next.key);
            remove_piece(to, next.key);
            put_piece(square(kingside ? 6 : 2, rank), moving, next.key);
            put_piece(square(kingside ? 5 : 3, rank), Piece{.type = PieceType::Rook, .color = us},
                      next.key);
            break;
        }
        case MoveKind::EnPassant: {
            const auto cap_sq =
                static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
            next.captured = board_[cap_sq];
            assert(next.captured.type == PieceType::Pawn && next.captured.color == them);
            remove_piece(cap_sq, next.key);
            move_piece(from, to, next.key);
            break;
        }
        case MoveKind::Promotion: {
            next.captured = board_[to];
            assert(next.captured.empty() ||
                   (next.captured.color == them && next.captured.type != PieceType::King));
            if (!next.captured.empty()) remove_piece(to, next.key);
            remove_piece(from, next.key);
            put_piece(to, Piece{.type = move.promotion(), .color = us}, next.key);
            break;
        }
        case MoveKind::Normal: {
            next.captured = board_[to];
            assert(next.captured.empty() ||
                   (next.captured.color == them && next.captured.type != PieceType::King));
            if (!next.captured.empty()) remove_piece(to, next.key);
            move_piece(from, to, next.key);
            if (moving.type == PieceType::Pawn &&
                std::abs(static_cast<int>(to) - static_cast<int>(from)) == 16) {
                ep_candidate = static_cast<Square>((static_cast<int>(from) + static_cast<int>(to)) / 2);
            }
            break;
        }
    }

    // A right is lost when its own king moves, or when its rook moves or is captured (the rook
    // square is then the move origin or destination). A castling move has the own rook as `to`,
    // but the king-moved test already clears both rights of that side.
    const bool king_moved = (moving.type == PieceType::King);
    const Bitboard touched = bit(from) | bit(to);
    for (const Color color : {Color::White, Color::Black}) {
        const bool own_king_moved = king_moved && color == us;
        for (std::size_t side_idx = 0; side_idx < 2; ++side_idx) {
            Square& rook = next.castling_rooks[index(color)][side_idx];
            if (rook == kNoSquare) continue;
            if (own_king_moved || (touched & bit(rook)) != 0) {
                next.key ^= zobrist::castling(color, side_idx == 1, rook);
                rook = kNoSquare;
            }
        }
    }

    const bool reset_halfmove = (moving.type == PieceType::Pawn || !next.captured.empty());
    next.halfmove = reset_halfmove ? 0 : next.halfmove + 1;
    ++next.plies_since_null;
    if (us == Color::Black) ++fullmove_;
    side_ = them;

    if (ep_candidate != kNoSquare) {
        next.en_passant = effective_en_passant(ep_candidate);
        if (next.en_passant != kNoSquare) {
            next.key ^= zobrist::en_passant(next.en_passant);
        }
    }

    compute_checkers_and_pinned(next);
}

void Position::unmake_move(Move move) noexcept {
    assert(states_.size() > 1);
    const Piece captured = states_.back().captured;
    states_.pop_back();

    side_ = opposite(side_);
    const Color us = side_;
    if (us == Color::Black) --fullmove_;

    const Square from = move.from();
    const Square to = move.to();

    switch (move.kind()) {
        case MoveKind::Castle: {
            const bool kingside = file_of(to) > file_of(from);
            const int rank = us == Color::White ? 0 : 7;
            remove_piece(square(kingside ? 6 : 2, rank));
            remove_piece(square(kingside ? 5 : 3, rank));
            put_piece(from, Piece{.type = PieceType::King, .color = us});
            put_piece(to, Piece{.type = PieceType::Rook, .color = us});
            break;
        }
        case MoveKind::EnPassant: {
            const auto cap_sq =
                static_cast<Square>(static_cast<int>(to) + (us == Color::White ? -8 : 8));
            remove_piece(to);
            put_piece(from, Piece{.type = PieceType::Pawn, .color = us});
            put_piece(cap_sq, captured);
            break;
        }
        case MoveKind::Promotion: {
            remove_piece(to);
            put_piece(from, Piece{.type = PieceType::Pawn, .color = us});
            if (!captured.empty()) put_piece(to, captured);
            break;
        }
        case MoveKind::Normal: {
            move_piece(to, from);
            if (!captured.empty()) put_piece(to, captured);
            break;
        }
    }
}

void Position::make_null_move() {
    assert(!states_.empty() && !in_check());
    StateRecord& next = states_.push_copy_of_back();  // starts as a copy of the previous state

    next.key ^= zobrist::side();
    if (next.en_passant != kNoSquare) {
        next.key ^= zobrist::en_passant(next.en_passant);
        next.en_passant = kNoSquare;
    }
    next.captured = {};
    ++next.halfmove;
    next.plies_since_null = 0;

    if (side_ == Color::Black) ++fullmove_;
    side_ = opposite(side_);

    compute_checkers_and_pinned(next);
}

void Position::unmake_null_move() noexcept {
    assert(states_.size() > 1);
    states_.pop_back();
    side_ = opposite(side_);
    if (side_ == Color::Black) --fullmove_;
}

void Position::trim_history() noexcept {
    assert(!states_.empty());
    const std::size_t keep =
        static_cast<std::size_t>(std::clamp(states_.back().halfmove, 0, kMaxTrimmedLookback)) + 1;
    if (states_.size() > keep) states_.drop_front(states_.size() - keep);
}

bool Position::is_repetition(int occurrences) const noexcept {
    assert(occurrences >= 2 && !states_.empty());
    const StateRecord& top = states_.back();
    const std::uint64_t current_key = top.key;
    const std::size_t last = states_.size() - 1;
    const int limit = std::min(top.halfmove, top.plies_since_null);
    const std::size_t max_back =
        std::min<std::size_t>(static_cast<std::size_t>(std::max(0, limit)), last);

    int count = 1;
    for (std::size_t back = 2; back <= max_back; back += 2) {
        if (states_[last - back].key == current_key) {
            if (++count >= occurrences) return true;
        }
    }
    return false;
}

bool Position::insufficient_material() const noexcept {
    const auto both = [this](PieceType type) {
        return pieces(Color::White, type) | pieces(Color::Black, type);
    };
    if ((both(PieceType::Pawn) | both(PieceType::Rook) | both(PieceType::Queen)) != 0) return false;
    const Bitboard minors = both(PieceType::Knight) | both(PieceType::Bishop);
    if (std::popcount(minors) <= 1) return true;
    if (both(PieceType::Knight) != 0) return false;
    constexpr Bitboard kLightSquares = 0x55aa55aa55aa55aaULL;
    return (minors & kLightSquares) == 0 || (minors & ~kLightSquares) == 0;
}

bool Position::operator==(const Position& other) const noexcept {
    if (board_ != other.board_ || pieces_ != other.pieces_ || occupied_ != other.occupied_ ||
        side_ != other.side_ || fullmove_ != other.fullmove_) {
        return false;
    }
    if (states_.empty() != other.states_.empty()) return false;
    return states_.empty() || states_.back() == other.states_.back();
}

}  // namespace mm
