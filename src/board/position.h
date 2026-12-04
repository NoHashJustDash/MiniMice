// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "board/types.h"
#include "util/result.h"

namespace mm {

struct StateRecord {
    std::uint64_t key = 0;
    Bitboard checkers = 0;
    Bitboard pinned = 0;
    std::array<std::array<Square, 2>, 2> castling_rooks{
        {{kNoSquare, kNoSquare}, {kNoSquare, kNoSquare}}};
    Square en_passant = kNoSquare;  // set ONLY if a legal en-passant capture exists
    Piece captured{};               // piece captured by the move that led here
    int halfmove = 0;
    int plies_since_null = 0;

    bool operator==(const StateRecord&) const = default;
};

// Fixed-capacity inline stack of StateRecord, replacing a std::vector so make_move never
// allocates or reallocates. Capacity covers the game history that Position::trim_history keeps
// (at most 1025 records) plus the deepest search (246 plies) with margin; exceeding it throws
// std::length_error before any board change. Storage is a union with an empty constructor, so
// building a Position does not initialise the unused records, and copies transfer only the used
// prefix.
class StateStack {
   public:
    static constexpr std::size_t kCapacity = 1536;

    StateStack() noexcept = default;

#if defined(__GNUC__) && !defined(__clang__)
    // The copied prefix [0, size) was written by push; GCC cannot prove it for a
    // variable-length copy and reports a false "may be used uninitialized".
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    StateStack(const StateStack& other) noexcept : size_(other.size_) {
        std::copy_n(other.storage_.records, other.size_, storage_.records);
    }

    StateStack& operator=(const StateStack& other) noexcept {
        if (this != &other) {
            size_ = other.size_;
            std::copy_n(other.storage_.records, other.size_, storage_.records);
        }
        return *this;
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    ~StateStack() = default;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] StateRecord& back() noexcept {
        assert(size_ > 0);
        return storage_.records[size_ - 1];
    }
    [[nodiscard]] const StateRecord& back() const noexcept {
        assert(size_ > 0);
        return storage_.records[size_ - 1];
    }
    [[nodiscard]] const StateRecord& operator[](std::size_t at) const noexcept {
        assert(at < size_);
        return storage_.records[at];
    }

    // Appends a record and returns it. Throws std::length_error when the stack is full.
    StateRecord& push_back(const StateRecord& record) {
        if (size_ >= kCapacity) overflow();
        StateRecord* slot = std::construct_at(storage_.records + size_, record);
        ++size_;
        return *slot;
    }

    // Appends a copy of the current top record and returns the new top (stack must be non-empty).
    StateRecord& push_copy_of_back() {
        assert(size_ > 0);
        if (size_ >= kCapacity) overflow();
        StateRecord* slot = std::construct_at(storage_.records + size_, storage_.records[size_ - 1]);
        ++size_;
        return *slot;
    }

    void pop_back() noexcept {
        assert(size_ > 0);
        --size_;
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    // Removes the `count` oldest records and moves the rest down, keeping their order. At least
    // one record stays.
    void drop_front(std::size_t count) noexcept {
        assert(count < size_);
        if (count == 0) return;
        std::copy(storage_.records + count, storage_.records + size_, storage_.records);
        size_ -= count;
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    [[nodiscard]] std::span<const StateRecord> span() const noexcept {
        return {storage_.records, size_};
    }

   private:
    [[noreturn]] static void overflow();

    union Storage {
        Storage() noexcept {}  // NOLINT: deliberately leaves `records` uninitialised
        StateRecord records[kCapacity];
    };

    Storage storage_;
    std::size_t size_ = 0;
};

class Position {
   public:
    [[nodiscard]] static Result<Position> from_fen(std::string_view fen);
    [[nodiscard]] std::string fen(bool shredder_castling = false) const;

    [[nodiscard]] Color side_to_move() const noexcept { return side_; }
    [[nodiscard]] Piece piece_at(Square at) const noexcept {
        assert(at < 64);
        return board_[at];
    }
    [[nodiscard]] Bitboard pieces(Color color, PieceType type) const noexcept {
        assert(index(type) < 6);
        return pieces_[index(color)][index(type)];
    }
    [[nodiscard]] Bitboard occupancy(Color color) const noexcept { return occupied_[index(color)]; }
    [[nodiscard]] Bitboard occupancy() const noexcept { return occupied_[0] | occupied_[1]; }
    [[nodiscard]] Square king_square(Color color) const noexcept;
    [[nodiscard]] Square castling_rook(Color color, bool kingside) const noexcept {
        assert(!states_.empty());
        return states_.back().castling_rooks[index(color)][kingside ? 1U : 0U];
    }
    [[nodiscard]] Square en_passant_square() const noexcept {
        assert(!states_.empty());
        return states_.back().en_passant;
    }
    [[nodiscard]] int halfmove_clock() const noexcept {
        assert(!states_.empty());
        return states_.back().halfmove;
    }
    [[nodiscard]] int fullmove_number() const noexcept { return fullmove_; }
    [[nodiscard]] std::uint64_t key() const noexcept {
        assert(!states_.empty());
        return states_.back().key;
    }
    [[nodiscard]] Bitboard checkers() const noexcept {
        assert(!states_.empty());
        return states_.back().checkers;
    }
    [[nodiscard]] Bitboard pinned() const noexcept {
        assert(!states_.empty());
        return states_.back().pinned;
    }
    [[nodiscard]] bool in_check() const noexcept { return checkers() != 0; }
    [[nodiscard]] Piece last_captured() const noexcept {
        assert(!states_.empty());
        return states_.back().captured;
    }

    // Read-only view of the state records, oldest first. The last element is the current
    // state; earlier elements are the states reached before it (element 0 is the game or
    // search root). Used by repetition and upcoming-repetition detection.
    [[nodiscard]] std::span<const StateRecord> state_history() const noexcept { return states_.span(); }

    [[nodiscard]] std::uint64_t recompute_key() const noexcept;

    void make_move(Move move);
    void unmake_move(Move move) noexcept;
    void make_null_move();
    void unmake_null_move() noexcept;

    // Drops the oldest state records that no repetition test can reach: those tests look back
    // at most halfmove_clock() plies from the current state, and that stays true after further
    // moves (the clock grows by one per ply and otherwise resets to 0). Keeps the current record
    // and the halfmove_clock() records before it, so every repetition answer (is_repetition and
    // the search's tests over state_history()) is unchanged; only state_history() gets shorter.
    // The dropped moves can no longer be unmade. Used for long `position ... moves` lists, which
    // would otherwise fill the fixed-capacity history.
    // At most kMaxTrimmedLookback records are kept before the current one, whatever the clock
    // says (a FEN may give a clock up to 1,000,000). Answers can differ only for a repetition
    // more than kMaxTrimmedLookback plies back, which needs a fifty-move clock above it; legal
    // play never gets there (the game is drawn at a clock of 150 under the 75-move rule).
    static constexpr int kMaxTrimmedLookback = 1024;
    void trim_history() noexcept;

    [[nodiscard]] bool is_repetition(int occurrences = 3) const noexcept;
    [[nodiscard]] bool is_rule50_draw() const noexcept { return halfmove_clock() >= 100; }
    [[nodiscard]] bool insufficient_material() const noexcept;

    [[nodiscard]] bool operator==(const Position& other) const noexcept;

   private:
    Position() = default;

    void put_piece(Square at, Piece piece) noexcept;
    void remove_piece(Square at) noexcept;
    void put_piece(Square at, Piece piece, std::uint64_t& hash) noexcept;
    void remove_piece(Square at, std::uint64_t& hash) noexcept;
    // Moves a piece to an empty square with one XOR per bitboard (no remove + put pair).
    void move_piece(Square from, Square to) noexcept;
    void move_piece(Square from, Square to, std::uint64_t& hash) noexcept;

    [[nodiscard]] Square effective_en_passant(Square candidate) const noexcept;
    void compute_checkers_and_pinned(StateRecord& state) const noexcept;

    std::array<Piece, 64> board_{};
    std::array<std::array<Bitboard, 6>, 2> pieces_{};
    std::array<Bitboard, 2> occupied_{};
    Color side_ = Color::White;
    int fullmove_ = 1;
    StateStack states_;
};

}  // namespace mm
