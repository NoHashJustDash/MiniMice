// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace mm {

using Bitboard = std::uint64_t;
using Square = std::uint8_t;

inline constexpr Square kNoSquare = 64;
inline constexpr std::string_view kStartFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

enum class Color : std::uint8_t { White = 0, Black = 1 };
enum class PieceType : std::uint8_t {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
    None = 6
};

[[nodiscard]] constexpr Color opposite(Color color) noexcept {
    return color == Color::White ? Color::Black : Color::White;
}

[[nodiscard]] constexpr Square square(int file, int rank) noexcept {
    assert(file >= 0 && file < 8 && rank >= 0 && rank < 8);
    return static_cast<Square>(rank * 8 + file);
}

[[nodiscard]] constexpr int file_of(Square value) noexcept {
    assert(value < 64);
    return static_cast<int>(value & 7U);
}

[[nodiscard]] constexpr int rank_of(Square value) noexcept {
    assert(value < 64);
    return static_cast<int>(value >> 3U);
}

[[nodiscard]] constexpr Bitboard bit(Square value) noexcept {
    assert(value < 64);
    return Bitboard{1} << value;
}

[[nodiscard]] constexpr std::size_t index(Color value) noexcept {
    return static_cast<std::size_t>(value);
}

[[nodiscard]] constexpr std::size_t index(PieceType value) noexcept {
    return static_cast<std::size_t>(value);
}

struct Piece {
    PieceType type = PieceType::None;
    Color color = Color::White;

    [[nodiscard]] constexpr bool empty() const noexcept { return type == PieceType::None; }
    bool operator==(const Piece&) const = default;
};

enum class MoveKind : std::uint8_t { Normal = 0, Promotion = 1, EnPassant = 2, Castle = 3 };

// Compact 16-bit move encoding:
//   bits  0..5  : from square (0..63)
//   bits  6..11 : to square (0..63); for castling, the own rook's square
//   bits 12..13 : MoveKind (Normal=0, Promotion=1, EnPassant=2, Castle=3)
//   bits 14..15 : promotion piece (Knight=0, Bishop=1, Rook=2, Queen=3); 0 otherwise
class Move {
   public:
    constexpr Move() noexcept = default;

    [[nodiscard]] static constexpr Move none() noexcept { return Move{}; }
    [[nodiscard]] static constexpr Move null() noexcept { return from_raw(0x0041U); }
    [[nodiscard]] static constexpr Move from_raw(std::uint16_t raw_bits) noexcept {
        Move move;
        move.bits_ = raw_bits;
        return move;
    }

    [[nodiscard]] static constexpr Move make_normal(Square from, Square to) noexcept {
        assert(from < 64 && to < 64);
        return from_raw(static_cast<std::uint16_t>(static_cast<unsigned>(from) |
                                                   (static_cast<unsigned>(to) << 6U)));
    }

    [[nodiscard]] static constexpr Move make_promotion(Square from, Square to,
                                                       PieceType promo) noexcept {
        assert(from < 64 && to < 64);
        assert(promo == PieceType::Knight || promo == PieceType::Bishop ||
               promo == PieceType::Rook || promo == PieceType::Queen);
        const unsigned promo_bits =
            static_cast<unsigned>(promo) - static_cast<unsigned>(PieceType::Knight);
        return from_raw(static_cast<std::uint16_t>(
            static_cast<unsigned>(from) | (static_cast<unsigned>(to) << 6U) |
            (static_cast<unsigned>(MoveKind::Promotion) << 12U) | (promo_bits << 14U)));
    }

    [[nodiscard]] static constexpr Move make_en_passant(Square from, Square to) noexcept {
        assert(from < 64 && to < 64);
        return from_raw(static_cast<std::uint16_t>(
            static_cast<unsigned>(from) | (static_cast<unsigned>(to) << 6U) |
            (static_cast<unsigned>(MoveKind::EnPassant) << 12U)));
    }

    [[nodiscard]] static constexpr Move make_castle(Square from, Square to) noexcept {
        assert(from < 64 && to < 64);
        return from_raw(static_cast<std::uint16_t>(
            static_cast<unsigned>(from) | (static_cast<unsigned>(to) << 6U) |
            (static_cast<unsigned>(MoveKind::Castle) << 12U)));
    }

    [[nodiscard]] constexpr Square from() const noexcept {
        return static_cast<Square>(bits_ & 63U);
    }

    [[nodiscard]] constexpr Square to() const noexcept {
        return static_cast<Square>((bits_ >> 6U) & 63U);
    }

    [[nodiscard]] constexpr MoveKind kind() const noexcept {
        return static_cast<MoveKind>((bits_ >> 12U) & 3U);
    }

    [[nodiscard]] constexpr bool is_promotion() const noexcept {
        return kind() == MoveKind::Promotion;
    }

    [[nodiscard]] constexpr PieceType promotion() const noexcept {
        if (!is_promotion()) return PieceType::None;
        return static_cast<PieceType>(static_cast<unsigned>(PieceType::Knight) +
                                      ((bits_ >> 14U) & 3U));
    }

    [[nodiscard]] constexpr std::uint16_t raw() const noexcept { return bits_; }

    bool operator==(const Move&) const = default;

   private:
    std::uint16_t bits_ = 0;
};

// A side has at most 16 pieces. Each sliding piece has at most 27 targets,
// each knight 8, each pawn 12 (four promotion choices), and each king 10.
// 16*27 is a conservative upper bound even for pseudo-legal positions; this
// capacity deliberately covers that bound rather than relying on the 218 legal maximum.
//
// Construction is O(1): the 432 entries live in a union member with a user-provided empty
// constructor (the technique std::optional-style containers use), so no entry is initialised
// until push_back constructs it. Only the first size() entries are ever read or copied, so the
// copy operations transfer just the used prefix instead of the whole 864-byte array.
class MoveList {
   public:
    static constexpr std::size_t kCapacity = 432;

    MoveList() noexcept = default;

#if defined(__GNUC__) && !defined(__clang__)
    // GCC cannot prove that the copied prefix [0, size) was written by push_back and reports a
    // false "may be used uninitialized" for the variable-length copy; the prefix is initialised.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    MoveList(const MoveList& other) noexcept : size_(other.size_) {
        std::copy_n(other.storage_.moves, other.size_, storage_.moves);
    }

    MoveList& operator=(const MoveList& other) noexcept {
        if (this != &other) {
            size_ = other.size_;
            std::copy_n(other.storage_.moves, other.size_, storage_.moves);
        }
        return *this;
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    ~MoveList() = default;

    void push_back(Move move) noexcept {
        assert(size_ < kCapacity);
        std::construct_at(storage_.moves + size_, move);
        ++size_;
    }

    void clear() noexcept { size_ = 0; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] Move* data() noexcept { return storage_.moves; }
    [[nodiscard]] const Move* data() const noexcept { return storage_.moves; }

    [[nodiscard]] Move& operator[](std::size_t at) noexcept {
        assert(at < size_);
        return storage_.moves[at];
    }

    [[nodiscard]] Move operator[](std::size_t at) const noexcept {
        assert(at < size_);
        return storage_.moves[at];
    }

    [[nodiscard]] Move* begin() noexcept { return storage_.moves; }
    [[nodiscard]] Move* end() noexcept { return storage_.moves + size_; }
    [[nodiscard]] const Move* begin() const noexcept { return storage_.moves; }
    [[nodiscard]] const Move* end() const noexcept { return storage_.moves + size_; }

   private:
    union Storage {
        Storage() noexcept {}  // NOLINT: deliberately leaves `moves` uninitialised
        Move moves[kCapacity];
    };

    Storage storage_;
    std::size_t size_ = 0;
};

[[nodiscard]] std::string square_name(Square value);

}  // namespace mm
