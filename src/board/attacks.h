// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <array>
#include <cassert>
#include <cstddef>

#include "board/types.h"

// Slider table index: 1 (the default) takes the PEXT of the occupancy under the relevant mask
// (BMI2, part of the x86-64-v3 baseline every file including this header is compiled for); 0
// takes the plain magic multiply and shift (for CPUs whose PEXT is slow microcode). Both give
// each square a dense index in [0, 2^bits), so the table size, the per-square offsets and every
// attack set are the same; only the order of the entries inside a square's block differs. The
// value must be the same in every translation unit: the table is filled in attacks.cpp with the
// same index function the inline lookups below use.
#ifndef MINIMICE_ATTACKS_PEXT
#define MINIMICE_ATTACKS_PEXT 1
#endif
#if MINIMICE_ATTACKS_PEXT
#include <immintrin.h>
#endif

namespace mm::attacks {

inline constexpr std::size_t kSlidingTableEntries = 107648;

struct Slider {
    Bitboard mask = 0;
    Bitboard multiplier = 0;
    std::size_t offset = 0;
    unsigned shift = 0;
};

// Trivial aggregate stored in static BSS so no dynamic initialization runs
// before startup CPU feature verification.
struct Tables {
    bool ready = false;
    std::array<std::array<Bitboard, 64>, 2> pawns{};
    std::array<Bitboard, 64> knights{};
    std::array<Bitboard, 64> kings{};
    std::array<Slider, 64> bishops{};
    std::array<Slider, 64> rooks{};
    std::array<Bitboard, kSlidingTableEntries> sliding{};
    std::array<Bitboard, 64> rook_rays{};    // rook attacks on an empty board
    std::array<Bitboard, 64> bishop_rays{};  // bishop attacks on an empty board
    std::array<std::array<Bitboard, 64>, 64> between{};
    std::array<std::array<Bitboard, 64>, 64> line{};
};

extern Tables g_tables;

void initialize();

// Technique: PEXT bitboards (BMI2 parallel bit extract), Chessprogramming wiki; the fallback is
// plain magic bitboards.
[[nodiscard]] inline std::size_t magic_index(const Slider& slider, Bitboard occupied) noexcept {
#if MINIMICE_ATTACKS_PEXT
    return static_cast<std::size_t>(_pext_u64(occupied, slider.mask));
#else
    return static_cast<std::size_t>(((occupied & slider.mask) * slider.multiplier) >> slider.shift);
#endif
}

[[nodiscard]] inline Bitboard pawn(Color color, Square from) noexcept {
    assert(g_tables.ready && from < 64);
    return g_tables.pawns[index(color)][from];
}

[[nodiscard]] inline Bitboard knight(Square from) noexcept {
    assert(g_tables.ready && from < 64);
    return g_tables.knights[from];
}

[[nodiscard]] inline Bitboard king(Square from) noexcept {
    assert(g_tables.ready && from < 64);
    return g_tables.kings[from];
}

[[nodiscard]] inline Bitboard bishop(Square from, Bitboard occupied) noexcept {
    assert(g_tables.ready && from < 64);
    const auto& slider = g_tables.bishops[from];
    return g_tables.sliding[slider.offset + magic_index(slider, occupied)];
}

[[nodiscard]] inline Bitboard rook(Square from, Bitboard occupied) noexcept {
    assert(g_tables.ready && from < 64);
    const auto& slider = g_tables.rooks[from];
    return g_tables.sliding[slider.offset + magic_index(slider, occupied)];
}

[[nodiscard]] inline Bitboard queen(Square from, Bitboard occupied) noexcept {
    return bishop(from, occupied) | rook(from, occupied);
}

// Attack sets on an empty board: equal to rook(from, 0) and bishop(from, 0), with one load.
[[nodiscard]] inline Bitboard rook_rays(Square from) noexcept {
    assert(g_tables.ready && from < 64);
    return g_tables.rook_rays[from];
}

[[nodiscard]] inline Bitboard bishop_rays(Square from) noexcept {
    assert(g_tables.ready && from < 64);
    return g_tables.bishop_rays[from];
}

[[nodiscard]] inline Bitboard between(Square a, Square b) noexcept {
    assert(g_tables.ready && a < 64 && b < 64);
    return g_tables.between[a][b];
}

[[nodiscard]] inline Bitboard line(Square a, Square b) noexcept {
    assert(g_tables.ready && a < 64 && b < 64);
    return g_tables.line[a][b];
}

}  // namespace mm::attacks
