// SPDX-License-Identifier: AGPL-3.0-or-later
#include "search/cuckoo.h"

#include <array>
#include <mutex>
#include <utility>

#include "board/attacks.h"
#include "board/zobrist.h"

namespace mm::search::cuckoo {
namespace {

// Technique: cuckoo tables for upcoming-repetition detection (Kannan / Hyatt description,
// Chessprogramming wiki "Repetitions"). Two hash functions, one slot per bucket, eviction chain.
constexpr std::size_t kTableSize = 8192;
constexpr std::uint64_t kTableMask = kTableSize - 1;

std::array<std::uint64_t, kTableSize> g_keys{};
std::array<std::uint16_t, kTableSize> g_moves{};  // raw Move bits; 0 marks an empty slot
std::once_flag g_init_once;

[[nodiscard]] constexpr std::size_t hash1(std::uint64_t key) noexcept {
    return static_cast<std::size_t>(key & kTableMask);
}

[[nodiscard]] constexpr std::size_t hash2(std::uint64_t key) noexcept {
    return static_cast<std::size_t>((key >> 16U) & kTableMask);
}

void insert(std::uint64_t key, std::uint16_t move) noexcept {
    std::size_t slot = hash1(key);
    for (;;) {
        std::swap(g_keys[slot], key);
        std::swap(g_moves[slot], move);
        if (move == 0) return;
        slot = (slot == hash1(key)) ? hash2(key) : hash1(key);
    }
}

[[nodiscard]] Bitboard empty_board_attacks(PieceType type, Square from) noexcept {
    switch (type) {
        case PieceType::Knight:
            return attacks::knight(from);
        case PieceType::Bishop:
            return attacks::bishop(from, 0);
        case PieceType::Rook:
            return attacks::rook(from, 0);
        case PieceType::Queen:
            return attacks::queen(from, 0);
        case PieceType::King:
            return attacks::king(from);
        default:
            return 0;
    }
}

void build_tables() {
    g_keys.fill(0);
    g_moves.fill(0);
    for (const Color color : {Color::White, Color::Black}) {
        for (const PieceType type : {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                                     PieceType::Queen, PieceType::King}) {
            for (int s1 = 0; s1 < 64; ++s1) {
                const auto from = static_cast<Square>(s1);
                for (int s2 = s1 + 1; s2 < 64; ++s2) {
                    const auto to = static_cast<Square>(s2);
                    if ((empty_board_attacks(type, from) & bit(to)) == 0) continue;
                    const std::uint64_t key = zobrist::piece(color, type, from) ^
                                              zobrist::piece(color, type, to) ^ zobrist::side();
                    insert(key, Move::make_normal(from, to).raw());
                }
            }
        }
    }
}

}  // namespace

void init() {
    std::call_once(g_init_once, build_tables);
}

bool has_upcoming_repetition(const Position& pos, int ply) noexcept {
    const auto history = pos.state_history();
    const std::size_t last = history.size() - 1;
    const StateRecord& current = history[last];
    const int limit = std::min(current.halfmove, current.plies_since_null);
    if (limit < 3) return false;

    const Bitboard own = pos.occupancy(pos.side_to_move());
    const Bitboard occupied = pos.occupancy();

    for (int back = 3; back <= limit && static_cast<std::size_t>(back) <= last; back += 2) {
        const std::uint64_t target = history[last - static_cast<std::size_t>(back)].key;
        const std::uint64_t diff = current.key ^ target;

        std::size_t slot = hash1(diff);
        if (g_keys[slot] != diff || g_moves[slot] == 0) {
            slot = hash2(diff);
            if (g_keys[slot] != diff || g_moves[slot] == 0) continue;
        }

        const Move move = Move::from_raw(g_moves[slot]);
        const Square from = move.from();
        const Square to = move.to();
        if ((attacks::between(from, to) & occupied) != 0) continue;
        if (((bit(from) | bit(to)) & own) == 0) continue;

        // The position after the move is `target`, at distance back+1 from itself. It is a
        // draw on the first match when that earlier position lies after the root, otherwise
        // a further earlier occurrence is required (see is_repetition_draw).
        if (back <= ply) return true;
        for (int older = back + 2; older <= limit && static_cast<std::size_t>(older) <= last;
             older += 2) {
            if (history[last - static_cast<std::size_t>(older)].key == target) return true;
        }
    }
    return false;
}

}  // namespace mm::search::cuckoo
