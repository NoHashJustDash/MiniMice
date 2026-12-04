// SPDX-License-Identifier: AGPL-3.0-or-later
#include "board/attacks.h"

#include <bit>
#include <cstdlib>
#include <stdexcept>

#include "board/magics.h"

namespace mm::attacks {

Tables g_tables{};

namespace {

constexpr bool inside(int file, int rank) noexcept {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

enum class RayFamily : std::uint8_t { Orthogonal, Diagonal };
enum class RayMode : std::uint8_t { Attacks, RelevantMask };

// Technique: plain magic bitboards, Chessprogramming wiki.
Bitboard ray(Square from, RayFamily family, Bitboard occupied, RayMode mode) noexcept {
    Bitboard result = 0;
    for (int file_step = -1; file_step <= 1; ++file_step) {
        for (int rank_step = -1; rank_step <= 1; ++rank_step) {
            if ((file_step == 0 && rank_step == 0) ||
                (family == RayFamily::Diagonal ? (file_step == 0 || rank_step == 0)
                                               : (file_step != 0 && rank_step != 0))) {
                continue;
            }
            int file = file_of(from) + file_step;
            int rank = rank_of(from) + rank_step;
            while (inside(file, rank)) {
                if (mode == RayMode::RelevantMask && !inside(file + file_step, rank + rank_step)) {
                    break;
                }
                const Bitboard destination =
                    Bitboard{1} << static_cast<unsigned>(rank * 8 + file);
                result |= destination;
                if ((occupied & destination) != 0) {
                    break;
                }
                file += file_step;
                rank += rank_step;
            }
        }
    }
    return result;
}

void initialize_slider(Square from, bool diagonal, Slider& slider, std::size_t& next_offset) {
    const auto family = diagonal ? RayFamily::Diagonal : RayFamily::Orthogonal;
    slider.mask = ray(from, family, 0, RayMode::RelevantMask);
    slider.multiplier = diagonal ? detail::kBishopMagics[from] : detail::kRookMagics[from];
    slider.shift = static_cast<unsigned>(64 - std::popcount(slider.mask));
    slider.offset = next_offset;
    const auto count = std::size_t{1} << static_cast<unsigned>(std::popcount(slider.mask));
    if (next_offset + count > kSlidingTableEntries) {
        throw std::logic_error("Internal sliding attack table capacity exceeded.");
    }
    next_offset += count;

    Bitboard subset = 0;
    for (std::size_t entry = 0; entry < count; ++entry) {
        const auto slot = slider.offset + magic_index(slider, subset);
        const auto attacks_mask = ray(from, family, subset, RayMode::Attacks);
        if (g_tables.sliding[slot] != 0 && g_tables.sliding[slot] != attacks_mask) {
            throw std::logic_error("Internal magic attack table contains a destructive collision.");
        }
        g_tables.sliding[slot] = attacks_mask;
        subset = (subset - slider.mask) & slider.mask;
    }
}

}  // namespace

void initialize() {
    if (g_tables.ready) return;

    g_tables.pawns = {};
    g_tables.knights = {};
    g_tables.kings = {};
    g_tables.sliding = {};
    g_tables.rook_rays = {};
    g_tables.bishop_rays = {};
    g_tables.between = {};
    g_tables.line = {};

    std::size_t next_offset = 0;
    for (int origin = 0; origin < 64; ++origin) {
        const auto from = static_cast<Square>(origin);
        const int file = origin % 8;
        const int rank = origin / 8;
        for (int file_step = -2; file_step <= 2; ++file_step) {
            for (int rank_step = -2; rank_step <= 2; ++rank_step) {
                const int target_file = file + file_step;
                const int target_rank = rank + rank_step;
                if (!inside(target_file, target_rank)) continue;
                const Bitboard destination =
                    Bitboard{1} << static_cast<unsigned>(8 * target_rank + target_file);
                const int abs_file = file_step < 0 ? -file_step : file_step;
                const int abs_rank = rank_step < 0 ? -rank_step : rank_step;
                if ((abs_file == 1 && abs_rank == 2) || (abs_file == 2 && abs_rank == 1)) {
                    g_tables.knights[from] |= destination;
                }
                if (abs_file <= 1 && abs_rank <= 1 && (abs_file != 0 || abs_rank != 0)) {
                    g_tables.kings[from] |= destination;
                }
                if (abs_file == 1 && rank_step == 1) {
                    g_tables.pawns[index(Color::White)][from] |= destination;
                }
                if (abs_file == 1 && rank_step == -1) {
                    g_tables.pawns[index(Color::Black)][from] |= destination;
                }
            }
        }
        initialize_slider(from, false, g_tables.rooks[from], next_offset);
        initialize_slider(from, true, g_tables.bishops[from], next_offset);
    }

    if (next_offset != kSlidingTableEntries) {
        throw std::logic_error("Internal sliding attack table size is inconsistent.");
    }

    g_tables.ready = true;

    for (Square a = 0; a < 64; ++a) {
        g_tables.rook_rays[a] = rook(a, 0);
        g_tables.bishop_rays[a] = bishop(a, 0);
        for (Square b = 0; b < 64; ++b) {
            if (a == b) continue;
            const int df = file_of(a) - file_of(b);
            const int dr = rank_of(a) - rank_of(b);
            if (df == 0 || dr == 0) {
                g_tables.between[a][b] = rook(a, bit(b)) & rook(b, bit(a));
                g_tables.line[a][b] = (rook(a, 0) & rook(b, 0)) | bit(a) | bit(b);
            } else if (std::abs(df) == std::abs(dr)) {
                g_tables.between[a][b] = bishop(a, bit(b)) & bishop(b, bit(a));
                g_tables.line[a][b] = (bishop(a, 0) & bishop(b, 0)) | bit(a) | bit(b);
            }
        }
    }
}

}  // namespace mm::attacks
