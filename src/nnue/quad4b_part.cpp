// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/quad4b_part.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include <immintrin.h>

#include "board/attacks.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4B_SPEC.md).
//
// The Quad-4b bands are not kept incrementally: at every evaluation quad4b_write_bands writes the
// complete band values, bias + pawn part + one quadrant part per real quadrant holding a piece
// other than a pawn, from two per-thread caches. Every sum on that path is written with AVX2
// intrinsics (with plain loops GCC 13 makes slow scalar code of the int8 rows): a row of 64 int8
// weights is sign-extended 16 values at a time with _mm256_cvtepi8_epi16. The whole engine
// library is compiled for AVX2, and vector integer addition wraps, so every result equals the
// scalar wrapping sum of quad4b_add_rows, in any order.

namespace mm::nnue {
namespace {

// Ranks 2..7 (rank indices 1..6): the only squares that can hold a pawn.
constexpr Bitboard kPawnRanks = 0x00FFFFFFFFFFFF00ULL;

// The identity of a pawn part as the pawn cache stores it (see Quad4bPawnCache).
[[nodiscard]] constexpr std::array<std::uint64_t, 2> pawn_key(Bitboard white_pawns,
                                                              Bitboard black_pawns,
                                                              bool mirror) noexcept {
    return {(white_pawns & kPawnRanks) | (mirror ? std::uint64_t{2} : std::uint64_t{0}) | 1U,
            black_pawns & kPawnRanks};
}

// Slot hash of the pawn cache (only picks a slot; a hit is decided by an exact identity match).
[[nodiscard]] std::uint64_t pawn_mix(const std::array<std::uint64_t, 2>& key) noexcept {
    std::uint64_t h = key[0] * 0xA24BAED4963EE407ULL;
    h ^= h >> 31U;
    h += key[1] * 0x9FB21C651E98DF25ULL;
    h ^= h >> 29U;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 32U;
    return h;
}

// Slot hash of the quadrant cache (only picks a slot; a hit is decided by an exact key match).
[[nodiscard]] std::uint64_t quad_mix(std::uint64_t key0, std::uint64_t key1) noexcept {
    std::uint64_t h = key0 * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31U;
    h += key1 * 0x94D049BB133111EBULL;
    h ^= h >> 30U;
    h *= 0xA24BAED4963EE407ULL;
    h ^= h >> 29U;
    return h;
}

// Hints the CPU to load every cache line of `object`.
template <typename T>
inline void prefetch_lines(const T& object) noexcept {
    const char* const first = reinterpret_cast<const char*>(&object);
    for (std::size_t offset = 0; offset < sizeof(T); offset += 64) {
        _mm_prefetch(first + offset, _MM_HINT_T0);
    }
}

constexpr Bitboard kFileA = 0x0101010101010101ULL;
constexpr Bitboard kFileH = 0x8080808080808080ULL;
// The four real quadrants as square sets, indexed by quad4_quadrant of their squares.
constexpr std::array<Bitboard, kQ4NumQuadrants> kRealQuad = {
    0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL, 0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL};

constexpr Bitboard pawn_attack_set(bool up, Bitboard pawns) noexcept {
    return up ? (((pawns & ~kFileA) << 7U) | ((pawns & ~kFileH) << 9U))
              : (((pawns & ~kFileA) >> 9U) | ((pawns & ~kFileH) >> 7U));
}

constexpr std::size_t freedom_bucket_of(int count) noexcept {
    if (count <= 2) return static_cast<std::size_t>(count);
    if (count <= 4) return 3;
    if (count <= 7) return 4;
    return 5;
}

// int16 + int16 with wrapping, in unsigned arithmetic (well defined).
constexpr std::int16_t wrap_add(std::int16_t a, int b) noexcept {
    return static_cast<std::int16_t>(
        static_cast<std::uint16_t>(static_cast<unsigned>(a) + static_cast<unsigned>(b)));
}

inline __m256i load256(const void* ptr) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(ptr));
}

inline void store256(void* ptr, __m256i v) noexcept {
    _mm256_storeu_si256(static_cast<__m256i*>(ptr), v);
}

// 16 int8 weights sign-extended to 16 int16 lanes.
inline __m256i widen16(const std::int8_t* w) noexcept {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
}

// The 64 values of one band (one quadrant of one perspective) in four registers: lo0/lo1 are
// values 0..31 (the low band block), hi0/hi1 values 32..63 (the high band block).
struct BandAcc {
    __m256i lo0;
    __m256i lo1;
    __m256i hi0;
    __m256i hi1;
};

inline BandAcc band_zero() noexcept {
    const __m256i zero = _mm256_setzero_si256();
    return BandAcc{zero, zero, zero, zero};
}

// The 32 low values from `lo` and the 32 high values from `hi`.
inline BandAcc band_load(const std::int16_t* lo, const std::int16_t* hi) noexcept {
    return BandAcc{load256(lo), load256(lo + 16), load256(hi), load256(hi + 16)};
}

inline void band_store(std::int16_t* lo, std::int16_t* hi, const BandAcc& acc) noexcept {
    store256(lo, acc.lo0);
    store256(lo + 16, acc.lo1);
    store256(hi, acc.hi0);
    store256(hi + 16, acc.hi1);
}

// acc += the 32 low values at `lo` and the 32 high values at `hi`.
inline void band_add_values(BandAcc& acc, const std::int16_t* lo, const std::int16_t* hi) noexcept {
    acc.lo0 = _mm256_add_epi16(acc.lo0, load256(lo));
    acc.lo1 = _mm256_add_epi16(acc.lo1, load256(lo + 16));
    acc.hi0 = _mm256_add_epi16(acc.hi0, load256(hi));
    acc.hi1 = _mm256_add_epi16(acc.hi1, load256(hi + 16));
}

inline void band_add(BandAcc& acc, const BandAcc& other) noexcept {
    acc.lo0 = _mm256_add_epi16(acc.lo0, other.lo0);
    acc.lo1 = _mm256_add_epi16(acc.lo1, other.lo1);
    acc.hi0 = _mm256_add_epi16(acc.hi0, other.hi0);
    acc.hi1 = _mm256_add_epi16(acc.hi1, other.hi1);
}

// acc += one band row (64 int8 weights at `w`, one cache line).
inline void band_add_row(BandAcc& acc, const std::int8_t* w) noexcept {
    acc.lo0 = _mm256_add_epi16(acc.lo0, widen16(w));
    acc.lo1 = _mm256_add_epi16(acc.lo1, widen16(w + 16));
    acc.hi0 = _mm256_add_epi16(acc.hi0, widen16(w + 32));
    acc.hi1 = _mm256_add_epi16(acc.hi1, widen16(w + 48));
}

// Technique: flipping a bitboard top to bottom (byte swap) and left to right (three delta swaps),
// Chessprogramming wiki ("Flipping Mirroring and Rotating").
constexpr Bitboard flip_board_ranks(Bitboard b) noexcept {
    b = ((b >> 8U) & 0x00FF00FF00FF00FFULL) | ((b & 0x00FF00FF00FF00FFULL) << 8U);
    b = ((b >> 16U) & 0x0000FFFF0000FFFFULL) | ((b & 0x0000FFFF0000FFFFULL) << 16U);
    return (b >> 32U) | (b << 32U);
}

constexpr Bitboard mirror_board_files(Bitboard b) noexcept {
    b = ((b >> 1U) & 0x5555555555555555ULL) | ((b & 0x5555555555555555ULL) << 1U);
    b = ((b >> 2U) & 0x3333333333333333ULL) | ((b & 0x3333333333333333ULL) << 2U);
    return ((b >> 4U) & 0x0F0F0F0F0F0F0F0FULL) | ((b & 0x0F0F0F0F0F0F0F0FULL) << 4U);
}

// The squares beside every set bit, on the same rank.
constexpr Bitboard beside_files(Bitboard b) noexcept {
    return ((b << 1U) & ~kFileA) | ((b >> 1U) & ~kFileH);
}

// Adds the band row `base + square` of every square of `squares` to `acc`.
inline void add_square_rows(BandAcc& acc, const std::int8_t* weights, Bitboard squares,
                            std::size_t base, std::size_t stride) noexcept {
    while (squares != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(squares));
        squares &= squares - 1;
        band_add_row(acc, weights + (base + sq * stride) * kQ4BandDim);
    }
}

// Adds the structure rows of the pawns `mine` standing in the view quadrant `quad` to `acc`.
// Every bitboard is in the view frame of the perspective and holds ranks 2..7 only. `mine` move
// toward higher ranks when Up (view colour 0) and toward lower ranks otherwise (view colour 1);
// `theirs` are the other side's pawns. Each role is decided per pawn from masks of its own square
// (its file, the files beside it, the ranks ahead of it, the pawn attacks through it); pawn
// attacks are symmetric, so "attacked by" is tested from the pawn's own square. The same rows as
// the set-wise structure rows of quad4b_pawn_rows, the reference.
template <bool Up>
void add_structure_rows(BandAcc& acc, const std::int8_t* weights, Bitboard mine, Bitboard theirs,
                        Bitboard quad) noexcept {
    constexpr std::size_t kColour = Up ? 0U : 1U;
    Bitboard pawns = mine & quad;
    while (pawns != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(pawns));
        pawns &= pawns - 1;
        const Bitboard at = Bitboard{1} << sq;
        const std::size_t rank = sq >> 3U;  // 1..6, so every shift below stays in range
        const Bitboard file_bb = kFileA << (sq & 7U);
        const Bitboard side_bb = beside_files(file_bb);
        Bitboard ahead = 0;
        Bitboard front = 0;
        if constexpr (Up) {
            ahead = ~Bitboard{0} << (8U * (rank + 1U));
            front = at << 8U;
        } else {
            ahead = (Bitboard{1} << (8U * rank)) - 1U;
            front = at >> 8U;
        }
        std::uint32_t roles = 0;
        if ((mine & pawn_attack_set(!Up, at)) != 0) roles |= 1U << 0U;  // supported
        if ((theirs & front) != 0) roles |= 1U << 1U;                   // rammed
        if ((theirs & pawn_attack_set(Up, at)) != 0) roles |= 1U << 2U;  // lever
        if ((theirs & (file_bb | side_bb) & ahead) == 0) roles |= 1U << 3U;  // passed
        if ((mine & side_bb) == 0) roles |= 1U << 4U;                    // isolated
        if ((mine & side_bb & ~ahead) == 0 && (theirs & pawn_attack_set(Up, front)) != 0) {
            roles |= 1U << 5U;  // backward
        }
        if ((mine & file_bb & ahead) != 0) roles |= 1U << 6U;  // doubled

        const std::size_t base = kQ4bStructBase + (kColour * 48U + sq - 8U) * 7U;
        while (roles != 0) {
            const auto role = static_cast<std::size_t>(std::countr_zero(roles));
            roles &= roles - 1U;
            band_add_row(acc, weights + (base + role) * kQ4BandDim);
        }
    }
}

// The pawn part (the band biases plus the sum of quad4b_pawn_rows), written over `out`: the
// pawn-cache miss path. Fused: the rows of quad4b_pawn_rows (the pawns' piece rows, structure
// rows, pawn-space rows) are generated view quadrant by view quadrant and summed into registers
// that start from the biases, with no row lists (the tests compare it with the lists). kQuad4b
// builds read the net; every other build gives a zero part.
void pawn_part(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
               const Network& net, Quad4bBand& out) noexcept {
    if constexpr (!kQuad4b) {
        (void)white_pawns;
        (void)black_pawns;
        (void)perspective;
        (void)mirror;
        (void)net;
        out.fill(0);
    } else {
        const std::int8_t* const weights = net.q4b_weights.data();
        const std::int16_t* const bias = net.ft_bias.data();

        // The pawns in the view frame of the perspective, as quad4b_pawn_rows takes them.
        Bitboard own = perspective == Color::White ? white_pawns : black_pawns;
        Bitboard enemy = perspective == Color::White ? black_pawns : white_pawns;
        if (perspective == Color::Black) {
            own = flip_board_ranks(own);
            enemy = flip_board_ranks(enemy);
        }
        if (mirror) {
            own = mirror_board_files(own);
            enemy = mirror_board_files(enemy);
        }
        own &= kPawnRanks;
        enemy &= kPawnRanks;

        // Pawn space by state: 0 = attacked by the own pawns only, 1 = by the enemy pawns only,
        // 2 = by both.
        const Bitboard by_own = pawn_attack_set(true, own);
        const Bitboard by_enemy = pawn_attack_set(false, enemy);
        const std::array<Bitboard, 3> space = {by_own & ~by_enemy, by_enemy & ~by_own,
                                               by_own & by_enemy};

        // The view quadrants are the same four square sets as the real ones (kRealQuad).
        for (std::size_t q = 0; q < kQ4NumQuadrants; ++q) {
            const Bitboard quad = kRealQuad[q];
            BandAcc acc = band_load(bias + kQ4BandLo + kQ4HalfBand * q,
                                    bias + kQ4BandHi + kQ4HalfBand * q);
            add_square_rows(acc, weights, own & quad, kQ4bPieceBase, 1);        // own pawns
            add_square_rows(acc, weights, enemy & quad, kQ4bPieceBase + 384U, 1);  // enemy pawns
            add_structure_rows<true>(acc, weights, own, enemy, quad);
            add_structure_rows<false>(acc, weights, enemy, own, quad);
            for (std::size_t state = 0; state < 3; ++state) {
                add_square_rows(acc, weights, space[state] & quad, kQ4bSpaceBase + state, 3);
            }
            band_store(out.data() + kQ4HalfBand * q, out.data() + kQ4BandBlock + kQ4HalfBand * q,
                       acc);
        }
    }
}

// The position as the band code needs it, read once per call, in REAL board coordinates.
// Perspective p sees the real square s as s ^ x[p] (rank flip for Black, file mirror when its
// king needs it). Flipping and mirroring only permute the four quadrants, so the view quadrant of
// real quadrant rq is rq ^ qx[p].
struct Boards {
    std::array<std::array<Bitboard, 6>, 2> bb{};  // [real colour][piece type]
    std::array<Bitboard, 2> occ{};
    std::array<bool, 2> mirrored{};
    std::array<std::size_t, 2> x{};
    std::array<std::size_t, 2> qx{};
};

Boards make_boards(const Position& pos) noexcept {
    constexpr std::array<Color, 2> kColors = {Color::White, Color::Black};
    Boards b;
    for (std::size_t p = 0; p < 2; ++p) {
        const bool mirror = king_needs_mirror(kColors[p], pos.king_square(kColors[p]));
        b.mirrored[p] = mirror;
        b.x[p] = (p == 1 ? std::size_t{56} : std::size_t{0}) ^
                 (mirror ? std::size_t{7} : std::size_t{0});
        b.qx[p] = ((b.x[p] >> 5U) & 1U) * 2U + ((b.x[p] >> 2U) & 1U);
    }
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t t = 0; t < 6; ++t) {
            b.bb[c][t] = pos.pieces(kColors[c], static_cast<PieceType>(t));
        }
        b.occ[c] = pos.occupancy(kColors[c]);  // the union of the six boards above
    }
    return b;
}

// Files a..d of every rank: the low nibble of each byte.
constexpr std::uint64_t kLowNibbles = 0x0F0F0F0F0F0F0F0FULL;

// Two square sets packed for all four quadrants at once, with no PEXT: [0] serves the quadrants
// on files a..d (0 and 2), [1] those on files e..h (1 and 3). In both words the squares of `a`
// take the low nibble of each byte and those of `b` the high nibble, so each 32-bit half holds
// the two 16-square sets of one quadrant (low half: ranks 1..4, quadrants 0 and 1; high half:
// ranks 5..8, quadrants 2 and 3), each square of either set at its own bit.
constexpr std::array<std::uint64_t, 2> pack_pair(Bitboard a, Bitboard b) noexcept {
    return {(a & kLowNibbles) | ((b & kLowNibbles) << 4U),
            ((a >> 4U) & kLowNibbles) | (b & ~kLowNibbles)};
}

// The 32-bit half of a pack_pair result that holds real quadrant rq.
constexpr std::uint64_t quadrant_half(const std::array<std::uint64_t, 2>& packed,
                                      std::size_t rq) noexcept {
    const std::uint64_t word = packed[rq & 1U];
    return rq < 2 ? (word & 0xFFFFFFFFULL) : (word >> 32U);
}

// The quadrant-cache keys and slots of the four real quadrants (see Quad4bQuadCache). used[rq]
// is true exactly for the quadrants that hold a knight, bishop, rook, queen or king: the others
// have a zero quadrant part and are not looked up.
struct QuadKeys {
    std::array<std::uint64_t, kQ4NumQuadrants> key0{};
    std::array<std::uint64_t, kQ4NumQuadrants> key1{};
    std::array<std::size_t, kQ4NumQuadrants> slot{};
    std::array<bool, kQ4NumQuadrants> used{};
};

QuadKeys make_quad_keys(const Boards& b, const Quad4bQuadCache& cache) noexcept {
    QuadKeys keys;
    std::array<Bitboard, 6> both{};
    for (std::size_t t = 0; t < 6; ++t) both[t] = b.bb[0][t] | b.bb[1][t];
    const Bitboard pieces = both[1] | both[2] | both[3] | both[4] | both[5];
    const std::array<std::uint64_t, 2> pawns_knights = pack_pair(both[0], both[1]);
    const std::array<std::uint64_t, 2> bishops_rooks = pack_pair(both[2], both[3]);
    const std::array<std::uint64_t, 2> queens_kings = pack_pair(both[4], both[5]);
    const std::array<std::uint64_t, 2> white = pack_pair(b.occ[0], Bitboard{0});
    const std::uint64_t flags = (b.mirrored[0] ? std::uint64_t{1} << 6U : std::uint64_t{0}) |
                                (b.mirrored[1] ? std::uint64_t{1} << 7U : std::uint64_t{0}) |
                                (std::uint64_t{1} << 12U);
    for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
        if ((pieces & kRealQuad[rq]) == 0) continue;
        keys.used[rq] = true;
        keys.key0[rq] =
            quadrant_half(pawns_knights, rq) | (quadrant_half(bishops_rooks, rq) << 32U);
        keys.key1[rq] = quadrant_half(queens_kings, rq) |
                        ((quadrant_half(white, rq) | (static_cast<std::uint64_t>(rq) << 4U) |
                          flags)
                         << 32U);
        keys.slot[rq] = cache.slot_of(keys.key0[rq], keys.key1[rq]);
    }
    return keys;
}

// The quadrant part of real quadrant rq for both perspectives, added to sum0 (White's view,
// view quadrant rq ^ qx[0]) and sum1 (Black's): the piece rows of its knights, bishops, rooks,
// queens and kings, the quadrant-local freedom rows of its knights, bishops, rooks and queens,
// and its pair rows. Everything read here lies inside the quadrant (a slider's ray that leaves
// the quadrant cannot come back into it), which is what makes the part cacheable by the key.
void add_quadrant_rows(const Boards& b, const std::int8_t* weights, std::size_t rq,
                       BandAcc& sum0, BandAcc& sum1) noexcept {
    const Bitboard mask = kRealQuad[rq];
    const std::size_t q0 = rq ^ b.qx[0];
    const std::size_t q1 = rq ^ b.qx[1];
    const Bitboard all = b.occ[0] | b.occ[1];

    // Pair rows are additive: piece term + pawn term. The pawn terms of the quadrant are built
    // once per perspective.
    std::array<std::uint16_t, 16> term0{};
    std::array<std::uint16_t, 16> term1{};
    std::size_t pawn_count = 0;
    for (std::size_t c = 0; c < 2; ++c) {
        Bitboard pawns = b.bb[c][0] & mask & kPawnRanks;
        while (pawns != 0) {
            const auto sq = static_cast<std::size_t>(std::countr_zero(pawns));
            pawns &= pawns - 1;
            for (std::size_t p = 0; p < 2; ++p) {
                const std::size_t vs = sq ^ b.x[p];
                const std::size_t rank = vs >> 3U;
                const std::size_t local = rank < 4U ? rank - 1U : rank - 4U;
                const std::size_t slot = local * 4U + (vs & 3U);
                const std::size_t view_colour = c == p ? 0U : 1U;
                const auto term = static_cast<std::uint16_t>(view_colour * 192U + slot);
                (p == 0 ? term0 : term1)[pawn_count] = term;
            }
            ++pawn_count;
        }
    }

    for (std::size_t c = 0; c < 2; ++c) {
        const std::size_t vc0 = c == 0 ? 0U : 1U;  // view colour for White's perspective
        const std::size_t vc1 = c == 1 ? 0U : 1U;  // and for Black's
        // Free squares of colour c's pieces: in the quadrant, not holding a piece of colour c,
        // not attacked by an enemy pawn standing in the quadrant (White pawns attack upwards).
        const Bitboard enemy_pawn_att = pawn_attack_set(c == 1, b.bb[c ^ 1U][0] & mask);
        const Bitboard free_squares = mask & ~b.occ[c] & ~enemy_pawn_att;

        for (std::size_t t = 1; t < 6; ++t) {
            Bitboard pieces = b.bb[c][t] & mask;
            while (pieces != 0) {
                const auto sq = static_cast<std::size_t>(std::countr_zero(pieces));
                pieces &= pieces - 1;
                const std::size_t vs0 = sq ^ b.x[0];
                const std::size_t vs1 = sq ^ b.x[1];

                // Piece rows.
                band_add_row(sum0, weights + (kQ4bPieceBase + vc0 * 384U + t * 64U + vs0) *
                                                 kQ4BandDim);
                band_add_row(sum1, weights + (kQ4bPieceBase + vc1 * 384U + t * 64U + vs1) *
                                                 kQ4BandDim);

                // Freedom rows (knight .. queen); one count shared by both perspectives.
                if (t < 5) {
                    const auto from = static_cast<Square>(sq);
                    Bitboard reach = 0;
                    switch (t) {
                        case 1: reach = attacks::knight(from); break;
                        case 2: reach = attacks::bishop(from, all); break;
                        case 3: reach = attacks::rook(from, all); break;
                        default: reach = attacks::queen(from, all); break;
                    }
                    const std::size_t bucket =
                        freedom_bucket_of(std::popcount(reach & free_squares));
                    const std::size_t kind = t - 1U;
                    band_add_row(sum0, weights + (kQ4bFreeBase +
                                                  ((kind * 2U + vc0) * 4U + q0) * 6U + bucket) *
                                                     kQ4BandDim);
                    band_add_row(sum1, weights + (kQ4bFreeBase +
                                                  ((kind * 2U + vc1) * 4U + q1) * 6U + bucket) *
                                                     kQ4BandDim);
                }

                // Pair rows with every pawn of the quadrant (kind: knight 0 .. king 4).
                if (pawn_count != 0) {
                    const std::size_t kind = t - 1U;
                    const std::size_t cell0 = ((vs0 >> 3U) & 3U) * 4U + (vs0 & 3U);
                    const std::size_t cell1 = ((vs1 >> 3U) & 3U) * 4U + (vs1 & 3U);
                    const std::size_t base0 =
                        kQ4bPairBase + ((q0 * 5U + kind) * 2U + vc0) * 384U + cell0 * 12U;
                    const std::size_t base1 =
                        kQ4bPairBase + ((q1 * 5U + kind) * 2U + vc1) * 384U + cell1 * 12U;
                    for (std::size_t i = 0; i < pawn_count; ++i) {
                        band_add_row(sum0, weights + (base0 + term0[i]) * kQ4BandDim);
                        band_add_row(sum1, weights + (base1 + term1[i]) * kQ4BandDim);
                    }
                }
            }
        }
    }
}

}  // namespace

void quad4b_add_rows(const Quad4bRows& rows, const Network& net, Quad4bBand& band) noexcept {
    if constexpr (!kQuad4b) {
        // The band-row table is empty in this build: nothing may be read.
        (void)rows;
        (void)net;
        (void)band;
    } else {
        // Plain scalar reference: each row goes to the band of quad4b_row_quadrant(row).
        for (std::size_t list = 0; list < kQ4NumQuadrants; ++list) {
            for (std::size_t i = 0; i < rows.count[list]; ++i) {
                const std::size_t row = rows.rows[list][i];
                const std::size_t q = quad4b_row_quadrant(row);
                const std::int8_t* w = net.q4b_row(row);
                for (std::size_t k = 0; k < kQ4HalfBand; ++k) {
                    std::int16_t& lo = band[kQ4HalfBand * q + k];
                    std::int16_t& hi = band[kQ4BandBlock + kQ4HalfBand * q + k];
                    lo = wrap_add(lo, static_cast<int>(w[k]));
                    hi = wrap_add(hi, static_cast<int>(w[kQ4HalfBand + k]));
                }
            }
        }
    }
}

Quad4bBand quad4b_band_reference(const Position& pos, Color perspective,
                                 const Network& net) noexcept {
    Quad4bBand band{};
    for (std::size_t j = 0; j < kQ4BandBlock; ++j) {
        band[j] = net.ft_bias[kQ4BandLo + j];
        band[kQ4BandBlock + j] = net.ft_bias[kQ4BandHi + j];
    }
    if constexpr (!kQuad4b) {
        (void)pos;
        (void)perspective;
    } else {
        Quad4bRows rows{};
        quad4b_rows(pos, perspective, rows);
        quad4b_add_rows(rows, net, band);
    }
    return band;
}

Quad4bPawnCache::Quad4bPawnCache(std::size_t entries) {
    // At least two entries so that each perspective has a half of at least one.
    const std::size_t total = std::bit_ceil(entries < 2 ? std::size_t{2} : entries);
    parts_.resize(total);
    keys_.assign(total, std::array<std::uint64_t, 2>{});
    half_mask_ = total / 2 - 1;
}

void Quad4bPawnCache::clear() noexcept {
    for (std::array<std::uint64_t, 2>& key : keys_) {
        key = {};  // word 0 == 0: empty
    }
}

void Quad4bPawnCache::reset_counters() noexcept {
    probes_ = 0;
    hits_ = 0;
}

std::size_t Quad4bPawnCache::slot_of(Bitboard white_pawns, Bitboard black_pawns,
                                     Color perspective, bool mirror) const noexcept {
    const std::size_t half = (half_mask_ + 1) * index(perspective);
    return half + static_cast<std::size_t>(pawn_mix(pawn_key(white_pawns, black_pawns, mirror)) &
                                           half_mask_);
}

void Quad4bPawnCache::prefetch_slot(std::size_t slot) const noexcept {
    assert(slot < parts_.size());
    _mm_prefetch(reinterpret_cast<const char*>(&keys_[slot]), _MM_HINT_T0);
    prefetch_lines(parts_[slot]);
}

void Quad4bPawnCache::prefetch(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                               bool mirror) const noexcept {
    prefetch_slot(slot_of(white_pawns, black_pawns, perspective, mirror));
}

const Quad4bBand& Quad4bPawnCache::probe_at(std::size_t slot, Bitboard white_pawns,
                                            Bitboard black_pawns, Color perspective, bool mirror,
                                            const Network& net) noexcept {
    assert(slot == slot_of(white_pawns, black_pawns, perspective, mirror));
    ++probes_;
    const std::array<std::uint64_t, 2> key = pawn_key(white_pawns, black_pawns, mirror);
    std::array<std::uint64_t, 2>& stored = keys_[slot];
    Quad4bBand& part = parts_[slot].values;
    // A stored word 0 of 0 is an empty slot; every real key has bit 0 of word 0 set.
    if (stored[0] == key[0] && stored[1] == key[1]) {
        ++hits_;
        return part;
    }
    pawn_part(white_pawns, black_pawns, perspective, mirror, net, part);
    stored = key;
    return part;
}

const Quad4bBand& Quad4bPawnCache::probe(Bitboard white_pawns, Bitboard black_pawns,
                                         Color perspective, bool mirror,
                                         const Network& net) noexcept {
    return probe_at(slot_of(white_pawns, black_pawns, perspective, mirror), white_pawns,
                    black_pawns, perspective, mirror, net);
}

Quad4bQuadCache::Quad4bQuadCache(std::size_t entries) {
    const std::size_t total = std::bit_ceil(entries < 1 ? std::size_t{1} : entries);
    table_.resize(total);
    keys_.assign(total, std::array<std::uint64_t, 2>{});
    mask_ = total - 1;
}

void Quad4bQuadCache::clear() noexcept {
    for (std::array<std::uint64_t, 2>& key : keys_) {
        key = {};  // word 1 == 0: empty
    }
}

void Quad4bQuadCache::reset_counters() noexcept {
    probes_ = 0;
    hits_ = 0;
}

std::size_t Quad4bQuadCache::slot_of(std::uint64_t key0, std::uint64_t key1) const noexcept {
    return static_cast<std::size_t>(quad_mix(key0, key1)) & mask_;
}

void Quad4bQuadCache::prefetch_slot(std::size_t slot) const noexcept {
    assert(slot < table_.size());
    _mm_prefetch(reinterpret_cast<const char*>(&keys_[slot]), _MM_HINT_T0);
    prefetch_lines(table_[slot]);
}

void Quad4bQuadCache::prefetch(std::uint64_t key0, std::uint64_t key1) const noexcept {
    prefetch_slot(slot_of(key0, key1));
}

Quad4bQuadCache::Entry& Quad4bQuadCache::find_or_claim_at(std::size_t slot, std::uint64_t key0,
                                                          std::uint64_t key1, bool& hit) noexcept {
    assert(slot == slot_of(key0, key1));
    ++probes_;
    std::array<std::uint64_t, 2>& stored = keys_[slot];
    // Every real key has bit 44 of word 1 set; a stored word 1 of 0 is an empty slot, and a
    // probe with word 1 == 0 never hits.
    if (key1 != 0 && stored[0] == key0 && stored[1] == key1) {
        ++hits_;
        hit = true;
        return table_[slot];
    }
    stored = {key0, key1};
    hit = false;
    return table_[slot];
}

Quad4bQuadCache::Entry& Quad4bQuadCache::find_or_claim(std::uint64_t key0, std::uint64_t key1,
                                                       bool& hit) noexcept {
    return find_or_claim_at(slot_of(key0, key1), key0, key1, hit);
}

void quad4b_write_bands(const Position& pos, const Network& net, Quad4bPawnCache& pawn_cache,
                        Quad4bQuadCache& quad_cache, std::int16_t* white_half,
                        std::int16_t* black_half) noexcept {
    if constexpr (!kQuad4b) {
        (void)pos;
        (void)net;
        (void)pawn_cache;
        (void)quad_cache;
        (void)white_half;
        (void)black_half;
    } else {
        static_assert(kQ4HalfBand == 32 && kQ4BandDim == 64, "four int16 registers per band");
        const Boards b = make_boards(pos);
        const Bitboard white_pawns = b.bb[0][0];
        const Bitboard black_pawns = b.bb[1][0];

        // Every key and slot is computed once, and every entry this call reads is requested
        // before the first one is read: both pawn entries, then the entry of every quadrant that
        // will be looked up.
        const std::size_t pawn_slot0 =
            pawn_cache.slot_of(white_pawns, black_pawns, Color::White, b.mirrored[0]);
        const std::size_t pawn_slot1 =
            pawn_cache.slot_of(white_pawns, black_pawns, Color::Black, b.mirrored[1]);
        pawn_cache.prefetch_slot(pawn_slot0);
        pawn_cache.prefetch_slot(pawn_slot1);
        const QuadKeys keys = make_quad_keys(b, quad_cache);
        for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
            if (keys.used[rq]) quad_cache.prefetch_slot(keys.slot[rq]);
        }

        // A probe reference stays valid until the next probe of the same perspective; the two
        // perspectives use different halves of the pawn cache, so both are held at once. Each
        // pawn part already holds the band biases.
        const Quad4bBand& pawn0 = pawn_cache.probe_at(pawn_slot0, white_pawns, black_pawns,
                                                      Color::White, b.mirrored[0], net);
        const Quad4bBand& pawn1 = pawn_cache.probe_at(pawn_slot1, white_pawns, black_pawns,
                                                      Color::Black, b.mirrored[1], net);
        const std::int8_t* const weights = net.q4b_weights.data();

        // One real quadrant at a time: its band of each perspective is the pawn part (+ the
        // quadrant part), summed in registers and stored straight into the accumulator halves.
        // A quadrant entry is used before the next lookup, which may reuse its slot.
        for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
            const std::size_t q0 = rq ^ b.qx[0];
            const std::size_t q1 = rq ^ b.qx[1];
            const std::size_t lo0 = kQ4HalfBand * q0;
            const std::size_t lo1 = kQ4HalfBand * q1;

            BandAcc out0 = band_load(pawn0.data() + lo0, pawn0.data() + kQ4BandBlock + lo0);
            BandAcc out1 = band_load(pawn1.data() + lo1, pawn1.data() + kQ4BandBlock + lo1);

            if (keys.used[rq]) {
                bool hit = false;
                Quad4bQuadCache::Entry& entry =
                    quad_cache.find_or_claim_at(keys.slot[rq], keys.key0[rq], keys.key1[rq], hit);
                if (hit) {
                    const std::int16_t* s0 = entry.sums[0].values.data();
                    const std::int16_t* s1 = entry.sums[1].values.data();
                    band_add_values(out0, s0, s0 + kQ4HalfBand);
                    band_add_values(out1, s1, s1 + kQ4HalfBand);
                } else {
                    // Miss: sum the quadrant's rows from zero in registers, store them in the
                    // claimed entry and add them from the registers.
                    BandAcc sum0 = band_zero();
                    BandAcc sum1 = band_zero();
                    add_quadrant_rows(b, weights, rq, sum0, sum1);
                    std::int16_t* s0 = entry.sums[0].values.data();
                    std::int16_t* s1 = entry.sums[1].values.data();
                    band_store(s0, s0 + kQ4HalfBand, sum0);
                    band_store(s1, s1 + kQ4HalfBand, sum1);
                    band_add(out0, sum0);
                    band_add(out1, sum1);
                }
            }

            band_store(white_half + kQ4BandLo + lo0, white_half + kQ4BandHi + lo0, out0);
            band_store(black_half + kQ4BandLo + lo1, black_half + kQ4BandHi + lo1, out1);
        }
    }
}

}  // namespace mm::nnue
