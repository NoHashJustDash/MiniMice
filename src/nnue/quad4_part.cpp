// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nnue/quad4_part.h"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include <immintrin.h>

#include "board/attacks.h"

// Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own design
// (docs/QUAD4_SPEC.md).
//
// Every sum here is written with AVX2 intrinsics: with plain loops GCC 13 jammed two rows into
// one scalar loop, several times slower. The whole engine library is compiled for AVX2 (the
// startup check refuses older CPUs), and vector integer addition wraps, so every result is the
// same as the scalar wrapping sum, in any order.

namespace mm::nnue {
namespace {

// Slot hash (only picks a slot; a hit is decided by an exact identity match).
[[nodiscard]] std::uint64_t mix(Bitboard white_pawns, Bitboard black_pawns, bool mirror) noexcept {
    std::uint64_t h = white_pawns * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29U;
    h += black_pawns * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 32U;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= mirror ? 0x5851F42D4C957F2DULL : 0ULL;
    h ^= h >> 31U;
    return h;
}

// Slot hash of the pair cache (only picks a slot; a hit is decided by an exact key match).
[[nodiscard]] std::uint64_t pair_mix(std::uint64_t key0, std::uint64_t key1) noexcept {
    std::uint64_t h = key0 * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29U;
    h += key1 * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 32U;
    h *= 0xD6E8FEB86659FD93ULL;
    h ^= h >> 31U;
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
// Ranks 2..7 (rank indices 1..6): the only squares that can hold a pawn.
constexpr Bitboard kPawnRanks = 0x00FFFFFFFFFFFF00ULL;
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

inline __m256i load256(const void* ptr) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(ptr));
}

inline void store256(void* ptr, __m256i v) noexcept {
    _mm256_storeu_si256(static_cast<__m256i*>(ptr), v);
}

// The running sums of one quadrant of one perspective, held in registers.
struct QuadAcc {
    __m256i lo0;
    __m256i lo1;
    __m256i hi0;
    __m256i hi1;
    __m256i ps;
};

// The aux tables of the net, read once per call (q4_row / q4_psqt_row with the base pointers
// held in registers).
struct AuxTables {
    const std::int16_t* weights;
    const std::int32_t* psqt;
};

inline QuadAcc quad_load(const Quad4Part& part, std::size_t q) noexcept {
    const std::int16_t* lo = part.values.data() + kQ4HalfBand * q;
    const std::int16_t* hi = part.values.data() + kQ4BandBlock + kQ4HalfBand * q;
    return QuadAcc{load256(lo), load256(lo + 16), load256(hi), load256(hi + 16),
                   load256(part.psqt.data())};
}

inline void quad_store(Quad4Part& part, std::size_t q, const QuadAcc& acc) noexcept {
    std::int16_t* lo = part.values.data() + kQ4HalfBand * q;
    std::int16_t* hi = part.values.data() + kQ4BandBlock + kQ4HalfBand * q;
    store256(lo, acc.lo0);
    store256(lo + 16, acc.lo1);
    store256(hi, acc.hi0);
    store256(hi + 16, acc.hi1);
    store256(part.psqt.data(), acc.ps);
}

inline void quad_add_row(QuadAcc& acc, const AuxTables& tables, std::size_t row) noexcept {
    const std::int16_t* w = tables.weights + row * kQ4BandDim;
    acc.lo0 = _mm256_add_epi16(acc.lo0, load256(w));
    acc.lo1 = _mm256_add_epi16(acc.lo1, load256(w + 16));
    acc.hi0 = _mm256_add_epi16(acc.hi0, load256(w + 32));
    acc.hi1 = _mm256_add_epi16(acc.hi1, load256(w + 48));
    acc.ps = _mm256_add_epi32(acc.ps, load256(tables.psqt + row * kNumStacks));
}

inline QuadAcc quad_zero() noexcept {
    const __m256i zero = _mm256_setzero_si256();
    return QuadAcc{zero, zero, zero, zero, zero};
}

// acc += other, register to register.
inline void quad_add(QuadAcc& acc, const QuadAcc& other) noexcept {
    acc.lo0 = _mm256_add_epi16(acc.lo0, other.lo0);
    acc.lo1 = _mm256_add_epi16(acc.lo1, other.lo1);
    acc.hi0 = _mm256_add_epi16(acc.hi0, other.hi0);
    acc.hi1 = _mm256_add_epi16(acc.hi1, other.hi1);
    acc.ps = _mm256_add_epi32(acc.ps, other.ps);
}

// acc += the cached sums of one perspective (four int16 and one int32 vector addition).
inline void quad_add_sums(QuadAcc& acc, const Quad4PairCache::Sums& sums) noexcept {
    const std::int16_t* w = sums.values.data();
    acc.lo0 = _mm256_add_epi16(acc.lo0, load256(w));
    acc.lo1 = _mm256_add_epi16(acc.lo1, load256(w + 16));
    acc.hi0 = _mm256_add_epi16(acc.hi0, load256(w + 32));
    acc.hi1 = _mm256_add_epi16(acc.hi1, load256(w + 48));
    acc.ps = _mm256_add_epi32(acc.ps, load256(sums.psqt.data()));
}

inline void quad_store_sums(Quad4PairCache::Sums& sums, const QuadAcc& acc) noexcept {
    std::int16_t* w = sums.values.data();
    store256(w, acc.lo0);
    store256(w + 16, acc.lo1);
    store256(w + 32, acc.hi0);
    store256(w + 48, acc.hi1);
    store256(sums.psqt.data(), acc.ps);
}

// The position as the piece-row code needs it, built once per call, in REAL board coordinates.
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
            const Bitboard bits = pos.pieces(kColors[c], static_cast<PieceType>(t));
            b.bb[c][t] = bits;
            b.occ[c] |= bits;
        }
    }
    return b;
}

// Knights, bishops, rooks, queens and kings of both colours (the pieces that make pair rows).
inline Bitboard pair_pieces(const Boards& b) noexcept {
    return b.bb[0][1] | b.bb[0][2] | b.bb[0][3] | b.bb[0][4] | b.bb[0][5] | b.bb[1][1] |
           b.bb[1][2] | b.bb[1][3] | b.bb[1][4] | b.bb[1][5];
}

// The pair-cache keys of the four real quadrants (see Quad4PairCache). used[rq] is true exactly
// for the quadrants whose pair rows are looked up: those with a pawn and another piece.
struct PairKeys {
    std::array<std::uint64_t, kQ4NumQuadrants> key0{};
    std::array<std::uint64_t, kQ4NumQuadrants> key1{};
    std::array<bool, kQ4NumQuadrants> used{};
};

[[maybe_unused]] PairKeys make_pair_keys(const Boards& b) noexcept {
    PairKeys keys;
    std::array<Bitboard, 6> both{};
    for (std::size_t t = 0; t < 6; ++t) both[t] = b.bb[0][t] | b.bb[1][t];
    const Bitboard pieces = pair_pieces(b);
    const std::uint64_t flags =
        ((b.mirrored[0] ? std::uint64_t{1} : std::uint64_t{0}) << 50U) |
        ((b.mirrored[1] ? std::uint64_t{1} : std::uint64_t{0}) << 51U);
    for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
        const Bitboard mask = kRealQuad[rq];
        if ((both[0] & mask & kPawnRanks) == 0 || (pieces & mask) == 0) continue;
        const auto pext16 = [mask](Bitboard board) noexcept {
            return static_cast<std::uint64_t>(_pext_u64(board, mask));
        };
        keys.used[rq] = true;
        keys.key0[rq] = pext16(both[0]) | (pext16(both[1]) << 16U) | (pext16(both[2]) << 32U) |
                        (pext16(both[3]) << 48U);
        keys.key1[rq] = pext16(both[4]) | (pext16(both[5]) << 16U) | (pext16(b.occ[0]) << 32U) |
                        (static_cast<std::uint64_t>(rq) << 48U) | flags;
    }
    return keys;
}

// Adds the pair rows of real quadrant rq (view quadrants q0 and q1) to sum0 and sum1: every
// knight .. king of either colour in the quadrant with every pawn in it (`pawns`, both colours).
[[maybe_unused]] void add_pair_rows(const Position& pos, const AuxTables& tables, const Boards& b, std::size_t rq,
                   std::size_t q0, std::size_t q1, QuadAcc& sum0, QuadAcc& sum1) noexcept {
    const Bitboard mask = kRealQuad[rq];

    // The row number is additive: piece term + pawn term. The pawn terms are built once.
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

    Bitboard others = pair_pieces(b) & mask;
    while (others != 0) {
        const auto piece_sq = static_cast<std::size_t>(std::countr_zero(others));
        others &= others - 1;
        const Piece pc = pos.piece_at(static_cast<Square>(piece_sq));
        const std::size_t kind = index(pc.type) - 1U;  // knight 0 .. king 4
        const std::size_t real_colour = index(pc.color);
        {
            const std::size_t vs = piece_sq ^ b.x[0];
            const std::size_t cell = ((vs >> 3U) & 3U) * 4U + (vs & 3U);
            const std::size_t vc = real_colour == 0 ? 0U : 1U;
            const std::size_t a = (q0 * 5U + kind) * 2U + vc;
            const std::size_t base = kQ4PairBase + a * 384U + cell * 12U;
            for (std::size_t i = 0; i < pawn_count; ++i) {
                quad_add_row(sum0, tables, base + term0[i]);
            }
        }
        {
            const std::size_t vs = piece_sq ^ b.x[1];
            const std::size_t cell = ((vs >> 3U) & 3U) * 4U + (vs & 3U);
            const std::size_t vc = real_colour == 1 ? 0U : 1U;
            const std::size_t a = (q1 * 5U + kind) * 2U + vc;
            const std::size_t base = kQ4PairBase + a * 384U + cell * 12U;
            for (std::size_t i = 0; i < pawn_count; ++i) {
                quad_add_row(sum1, tables, base + term1[i]);
            }
        }
    }
}

// The body of quad4_add_piece_rows_both. `keys` must be make_pair_keys(b) when `pair_cache` is
// not null. kQuad4 builds only.
[[maybe_unused]] void add_piece_rows(const Position& pos, const Network& net, const Boards& b,
                    const PairKeys& keys, std::array<Quad4Part, 2>& parts,
                    Quad4PairCache* pair_cache) noexcept {
    static_assert(kQ4HalfBand == 32 && kNumStacks == 8, "four int16 and one int32 register");
    const AuxTables tables{net.q4_weights.data(), net.q4_psqt.data()};
    const Bitboard all = b.occ[0] | b.occ[1];
    const std::array<Bitboard, 2> pawn_att = {pawn_attack_set(true, b.bb[0][0]),
                                              pawn_attack_set(false, b.bb[1][0])};
    const std::array<Bitboard, 2> blocked = {b.occ[0] | pawn_att[1], b.occ[1] | pawn_att[0]};
    const Bitboard pieces = pair_pieces(b);
    const Bitboard movers = b.bb[0][1] | b.bb[0][2] | b.bb[0][3] | b.bb[0][4] | b.bb[1][1] |
                            b.bb[1][2] | b.bb[1][3] | b.bb[1][4];

    for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
        const Bitboard mask = kRealQuad[rq];
        if ((pieces & mask) == 0) continue;

        const std::size_t q0 = rq ^ b.qx[0];
        const std::size_t q1 = rq ^ b.qx[1];
        QuadAcc acc0 = quad_load(parts[0], q0);
        QuadAcc acc1 = quad_load(parts[1], q1);

        // Piece freedom: knight, bishop, rook, queen of either colour, in one loop over the
        // pieces (type and colour from the board array) to keep the branches few.
        Bitboard quad_movers = movers & mask;
        while (quad_movers != 0) {
            const auto sq = static_cast<std::size_t>(std::countr_zero(quad_movers));
            quad_movers &= quad_movers - 1;
            const auto from = static_cast<Square>(sq);
            const Piece pc = pos.piece_at(from);
            const std::size_t kind = index(pc.type) - 1U;  // knight 0 .. queen 3
            const std::size_t c = index(pc.color);
            const std::size_t vc0 = c == 0 ? 0U : 1U;  // view colour for perspective 0
            const std::size_t vc1 = c == 1 ? 0U : 1U;  // and for perspective 1
            Bitboard reach = 0;
            switch (kind) {
                case 0: reach = attacks::knight(from); break;
                case 1: reach = attacks::bishop(from, all); break;
                case 2: reach = attacks::rook(from, all); break;
                default: reach = attacks::queen(from, all); break;
            }
            const std::size_t bucket = freedom_bucket_of(std::popcount(reach & ~blocked[c]));
            quad_add_row(acc0, tables, kQ4FreeBase + ((kind * 2U + vc0) * 4U + q0) * 6U + bucket);
            quad_add_row(acc1, tables, kQ4FreeBase + ((kind * 2U + vc1) * 4U + q1) * 6U + bucket);
        }

        // Pair rows: piece term + pawn term, for every piece and every pawn of the quadrant.
        if (((b.bb[0][0] | b.bb[1][0]) & mask & kPawnRanks) != 0) {
            if (pair_cache == nullptr) {
                add_pair_rows(pos, tables, b, rq, q0, q1, acc0, acc1);
            } else {
                // Technique: four-quadrant bands with same-quadrant piece-pawn pair inputs, own
                // design (docs/QUAD4_SPEC.md). The key is the complete identity of
                // what the pair rows of this quadrant depend on, for both perspectives.
                assert(keys.used[rq]);
                bool hit = false;
                Quad4PairCache::Entry& entry =
                    pair_cache->find_or_claim(keys.key0[rq], keys.key1[rq], hit);
                if (hit) {
                    quad_add_sums(acc0, entry.sums[0]);
                    quad_add_sums(acc1, entry.sums[1]);
                } else {
                    // Miss: build the sums from zero, store them in the claimed entry and add
                    // them from the registers.
                    QuadAcc sum0 = quad_zero();
                    QuadAcc sum1 = quad_zero();
                    add_pair_rows(pos, tables, b, rq, q0, q1, sum0, sum1);
                    quad_store_sums(entry.sums[0], sum0);
                    quad_store_sums(entry.sums[1], sum1);
                    quad_add(acc0, sum0);
                    quad_add(acc1, sum1);
                }
            }
        }

        quad_store(parts[0], q0, acc0);
        quad_store(parts[1], q1, acc1);
    }
}

// Prefetches the pair-cache entries of every quadrant that will be looked up.
[[maybe_unused]] void prefetch_pairs(const PairKeys& keys, const Quad4PairCache& pair_cache) noexcept {
    for (std::size_t rq = 0; rq < kQ4NumQuadrants; ++rq) {
        if (keys.used[rq]) pair_cache.prefetch(keys.key0[rq], keys.key1[rq]);
    }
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

// Adds the structure rows of the pawns `mine` standing in the view quadrant `quad` to `acc`.
// Every bitboard is in the view frame of the perspective and holds ranks 2..7 only. The pawns
// `mine` move toward higher ranks when Up (view colour 0) and toward lower ranks otherwise (view
// colour 1); `theirs` are the other side's pawns. Each role is decided per pawn from masks of its
// own square (its file, the files beside it, the ranks ahead of it, the pawn attacks through
// it): the same rows as the set-wise structure rows of quad4_pawn_rows, the reference.
template <bool Up>
void add_structure_rows(QuadAcc& acc, const AuxTables& tables, Bitboard mine, Bitboard theirs,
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
        // `ahead`: the ranks ahead of the pawn in its own direction of travel (its complement is
        // its own rank and the ranks behind it). `front`: the square directly in front.
        Bitboard ahead = 0;
        Bitboard front = 0;
        if constexpr (Up) {
            ahead = ~Bitboard{0} << (8U * (rank + 1U));
            front = at << 8U;
        } else {
            ahead = (Bitboard{1} << (8U * rank)) - 1U;
            front = at >> 8U;
        }

        // Bit r of `roles` is set when the pawn holds role r (docs/QUAD4_SPEC.md 3.1).
        // Pawn attacks are symmetric: a pawn on `a` attacks `b` exactly when a pawn of the other
        // direction on `b` would attack `a`, so "attacked by" is tested from the pawn's square.
        std::uint32_t roles = 0;
        // 0 supported: an own pawn attacks the pawn's square.
        if ((mine & pawn_attack_set(!Up, at)) != 0) roles |= 1U << 0U;
        // 1 rammed: an enemy pawn on the square directly in front.
        if ((theirs & front) != 0) roles |= 1U << 1U;
        // 2 lever: the pawn attacks an enemy pawn.
        if ((theirs & pawn_attack_set(Up, at)) != 0) roles |= 1U << 2U;
        // 3 passed: no enemy pawn ahead on its file or the files beside it.
        if ((theirs & (file_bb | side_bb) & ahead) == 0) roles |= 1U << 3U;
        // 4 isolated: no own pawn on the files beside it, on any rank.
        if ((mine & side_bb) == 0) roles |= 1U << 4U;
        // 5 backward: no own pawn beside it on its own rank or behind, and an enemy pawn attacks
        // the square in front.
        if ((mine & side_bb & ~ahead) == 0 && (theirs & pawn_attack_set(Up, front)) != 0) {
            roles |= 1U << 5U;
        }
        // 6 doubled: another own pawn ahead on its file.
        if ((mine & file_bb & ahead) != 0) roles |= 1U << 6U;

        const std::size_t base = kQ4StructBase + (kColour * 48U + sq - 8U) * 7U;
        while (roles != 0) {
            const auto role = static_cast<std::size_t>(std::countr_zero(roles));
            roles &= roles - 1U;
            quad_add_row(acc, tables, base + role);
        }
    }
}

// Adds the pawn-space rows of the squares `squares` (all in one view quadrant) with `state`.
inline void add_space_rows(QuadAcc& acc, const AuxTables& tables, Bitboard squares,
                           std::size_t state) noexcept {
    while (squares != 0) {
        const auto sq = static_cast<std::size_t>(std::countr_zero(squares));
        squares &= squares - 1;
        quad_add_row(acc, tables, kQ4SpaceBase + sq * 3U + state);
    }
}

// The body of quad4_pawn_part in a kQuad4 build: the rows of quad4_pawn_rows, generated quadrant
// by quadrant and summed into registers as they are generated, with no row lists. Overwrites
// every value of `out`.
[[maybe_unused]] void pawn_part_fused(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                     const Network& net, Quad4Part& out) noexcept {
    static_assert(kQ4HalfBand == 32 && kNumStacks == 8, "four int16 and one int32 register");
    const AuxTables tables{net.q4_weights.data(), net.q4_psqt.data()};

    // The pawns in the view frame of the perspective, as quad4_pawn_rows takes them.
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

    // The four view quadrants are the same four square sets as the real ones (kRealQuad). A
    // quadrant with no rows stores zeros. The PSQT register runs over all four quadrants;
    // quad_store writes it each time, and the last store leaves the total.
    const __m256i zero = _mm256_setzero_si256();
    __m256i ps = zero;
    for (std::size_t q = 0; q < kQ4NumQuadrants; ++q) {
        const Bitboard quad = kRealQuad[q];
        QuadAcc acc{zero, zero, zero, zero, ps};
        add_structure_rows<true>(acc, tables, own, enemy, quad);
        add_structure_rows<false>(acc, tables, enemy, own, quad);
        for (std::size_t state = 0; state < 3; ++state) {
            add_space_rows(acc, tables, space[state] & quad, state);
        }
        quad_store(out, q, acc);
        ps = acc.ps;
    }
}

}  // namespace

void quad4_add_piece_rows_both(const Position& pos, const Network& net,
                               std::array<Quad4Part, 2>& parts) noexcept {
    quad4_add_piece_rows_both(pos, net, parts, nullptr);
}

void quad4_add_piece_rows_both(const Position& pos, const Network& net,
                               std::array<Quad4Part, 2>& parts,
                               Quad4PairCache* pair_cache) noexcept {
    if constexpr (!kQuad4) {
        (void)pair_cache;
        (void)pos;
        (void)net;
        (void)parts;
    } else {
        const Boards b = make_boards(pos);
        PairKeys keys;
        if (pair_cache != nullptr) {
            // The keys first and every entry prefetched, so that the lookups of the later
            // quadrants overlap the freedom rows of the earlier ones.
            keys = make_pair_keys(b);
            prefetch_pairs(keys, *pair_cache);
        }
        add_piece_rows(pos, net, b, keys, parts, pair_cache);
    }
}

void quad4_build_parts(const Position& pos, const Network& net, Quad4PawnCache& pawn_cache,
                       Quad4PairCache& pair_cache, std::array<Quad4Part, 2>& parts) noexcept {
    const Bitboard white_pawns = pos.pieces(Color::White, PieceType::Pawn);
    const Bitboard black_pawns = pos.pieces(Color::Black, PieceType::Pawn);
    const Boards b = make_boards(pos);
    if constexpr (!kQuad4) {
        // No aux rows: the probes give zero parts (and count as in a Quad-4 build).
        (void)pair_cache;
        parts[0] = pawn_cache.probe(white_pawns, black_pawns, Color::White, b.mirrored[0], net);
        parts[1] = pawn_cache.probe(white_pawns, black_pawns, Color::Black, b.mirrored[1], net);
    } else {
        // Every entry this call reads is requested before the first one is read.
        pawn_cache.prefetch(white_pawns, black_pawns, Color::White, b.mirrored[0]);
        pawn_cache.prefetch(white_pawns, black_pawns, Color::Black, b.mirrored[1]);
        const PairKeys keys = make_pair_keys(b);
        prefetch_pairs(keys, pair_cache);

        // A probe() reference is valid until the next probe of the same perspective: copy at
        // once (the two perspectives use different halves of the pawn cache).
        parts[0] = pawn_cache.probe(white_pawns, black_pawns, Color::White, b.mirrored[0], net);
        parts[1] = pawn_cache.probe(white_pawns, black_pawns, Color::Black, b.mirrored[1], net);
        add_piece_rows(pos, net, b, keys, parts, &pair_cache);
    }
}

void quad4_prefetch(const Position& pos, const Quad4PawnCache& pawn_cache,
                    const Quad4PairCache& pair_cache) noexcept {
    if constexpr (!kQuad4) {
        (void)pos;
        (void)pawn_cache;
        (void)pair_cache;
    } else {
        const Bitboard white_pawns = pos.pieces(Color::White, PieceType::Pawn);
        const Bitboard black_pawns = pos.pieces(Color::Black, PieceType::Pawn);
        const Boards b = make_boards(pos);
        pawn_cache.prefetch(white_pawns, black_pawns, Color::White, b.mirrored[0]);
        pawn_cache.prefetch(white_pawns, black_pawns, Color::Black, b.mirrored[1]);
        prefetch_pairs(make_pair_keys(b), pair_cache);
    }
}

void quad4_part_add_rows(const Quad4Rows& rows, const Network& net, Quad4Part& part) noexcept {
    if constexpr (!kQuad4) {
        // The aux tables are empty in this build: nothing may be read.
        (void)rows;
        (void)net;
        (void)part;
    } else {
        // Every row of list q writes to quadrant q. The sums of one quadrant are held in four
        // 256-bit registers (32 low and 32 high int16 values) and one more for the eight PSQT
        // values, and stored back once per list.
        static_assert(kQ4HalfBand == 32 && kNumStacks == 8, "four int16 and one int32 register");
        __m256i ps = load256(part.psqt.data());
        for (std::size_t list = 0; list < kQ4NumQuadrants; ++list) {
            const std::size_t n = rows.count[list];
            if (n == 0) continue;
            std::int16_t* lo_ptr = part.values.data() + kQ4HalfBand * list;
            std::int16_t* hi_ptr = part.values.data() + kQ4BandBlock + kQ4HalfBand * list;
            __m256i lo0 = load256(lo_ptr);
            __m256i lo1 = load256(lo_ptr + 16);
            __m256i hi0 = load256(hi_ptr);
            __m256i hi1 = load256(hi_ptr + 16);
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t row = rows.rows[list][i];
                assert(quad4_aux_row_quadrant(row) == list);
                const std::int16_t* w = net.q4_row(row);
                lo0 = _mm256_add_epi16(lo0, load256(w));
                lo1 = _mm256_add_epi16(lo1, load256(w + 16));
                hi0 = _mm256_add_epi16(hi0, load256(w + 32));
                hi1 = _mm256_add_epi16(hi1, load256(w + 48));
                ps = _mm256_add_epi32(ps, load256(net.q4_psqt_row(row)));
            }
            store256(lo_ptr, lo0);
            store256(lo_ptr + 16, lo1);
            store256(hi_ptr, hi0);
            store256(hi_ptr + 16, hi1);
        }
        store256(part.psqt.data(), ps);
    }
}

void quad4_pawn_part(Bitboard white_pawns, Bitboard black_pawns, Color perspective, bool mirror,
                     const Network& net, Quad4Part& out) noexcept {
    if constexpr (!kQuad4) {
        (void)white_pawns;
        (void)black_pawns;
        (void)perspective;
        (void)mirror;
        (void)net;
        out = Quad4Part{};
    } else {
        // The pawn-cache miss path. Fused: the same sums as quad4_pawn_rows followed by
        // quad4_part_add_rows from zero (the reference, compared in the tests), without the lists.
        pawn_part_fused(white_pawns, black_pawns, perspective, mirror, net, out);
    }
}

void quad4_position_part(const Position& pos, Color perspective, const Network& net,
                         Quad4Part& out) noexcept {
    out = Quad4Part{};
    if constexpr (!kQuad4) {
        (void)pos;
        (void)perspective;
        (void)net;
    } else {
        Quad4Rows rows{};
        quad4_rows(pos, perspective, rows);
        quad4_part_add_rows(rows, net, out);
    }
}

static_assert(kQ4BandBlock % 16 == 0, "the band blocks are whole 256-bit vectors");

void quad4_band_add(std::int16_t* half, const Quad4Part& add) noexcept {
    std::int16_t* lo = half + kQ4BandLo;
    std::int16_t* hi = half + kQ4BandHi;
    const std::int16_t* a = add.values.data();
    for (std::size_t i = 0; i < kQ4BandBlock; i += 16) {
        store256(lo + i, _mm256_add_epi16(load256(lo + i), load256(a + i)));
        store256(hi + i, _mm256_add_epi16(load256(hi + i), load256(a + kQ4BandBlock + i)));
    }
}

void quad4_band_add_sub(std::int16_t* half, const Quad4Part& add, const Quad4Part& sub) noexcept {
    std::int16_t* lo = half + kQ4BandLo;
    std::int16_t* hi = half + kQ4BandHi;
    const std::int16_t* a = add.values.data();
    const std::int16_t* s = sub.values.data();
    for (std::size_t i = 0; i < kQ4BandBlock; i += 16) {
        const __m256i lo_delta = _mm256_sub_epi16(load256(a + i), load256(s + i));
        const __m256i hi_delta =
            _mm256_sub_epi16(load256(a + kQ4BandBlock + i), load256(s + kQ4BandBlock + i));
        store256(lo + i, _mm256_add_epi16(load256(lo + i), lo_delta));
        store256(hi + i, _mm256_add_epi16(load256(hi + i), hi_delta));
    }
}

void quad4_band_replace(std::int16_t* half, Quad4Part& in_half, const Quad4Part& wanted) noexcept {
    std::int16_t* lo = half + kQ4BandLo;
    std::int16_t* hi = half + kQ4BandHi;
    std::int16_t* old_values = in_half.values.data();
    const std::int16_t* new_values = wanted.values.data();
    for (std::size_t i = 0; i < kQ4BandBlock; i += 16) {
        const __m256i lo_new = load256(new_values + i);
        const __m256i hi_new = load256(new_values + kQ4BandBlock + i);
        const __m256i lo_delta = _mm256_sub_epi16(lo_new, load256(old_values + i));
        const __m256i hi_delta = _mm256_sub_epi16(hi_new, load256(old_values + kQ4BandBlock + i));
        store256(lo + i, _mm256_add_epi16(load256(lo + i), lo_delta));
        store256(hi + i, _mm256_add_epi16(load256(hi + i), hi_delta));
        store256(old_values + i, lo_new);
        store256(old_values + kQ4BandBlock + i, hi_new);
    }
    in_half.psqt = wanted.psqt;
}

Quad4PawnCache::Quad4PawnCache(std::size_t entries) {
    // At least two entries so that each perspective has a half of at least one.
    const std::size_t total = std::bit_ceil(entries < 2 ? std::size_t{2} : entries);
    table_.resize(total);
    half_mask_ = total / 2 - 1;
}

void Quad4PawnCache::clear() noexcept {
    for (Entry& entry : table_) {
        entry.valid = false;
    }
}

void Quad4PawnCache::reset_counters() noexcept {
    probes_ = 0;
    hits_ = 0;
}

std::size_t Quad4PawnCache::slot_of(Bitboard white_pawns, Bitboard black_pawns,
                                    Color perspective, bool mirror) const noexcept {
    const std::size_t half = (half_mask_ + 1) * index(perspective);
    return half + static_cast<std::size_t>(mix(white_pawns, black_pawns, mirror) & half_mask_);
}

void Quad4PawnCache::prefetch(Bitboard white_pawns, Bitboard black_pawns, Color perspective,
                              bool mirror) const noexcept {
    const std::size_t slot = slot_of(white_pawns, black_pawns, perspective, mirror);
    assert(slot < table_.size());
    prefetch_lines(table_[slot]);
}

const Quad4Part& Quad4PawnCache::probe(Bitboard white_pawns, Bitboard black_pawns,
                                       Color perspective, bool mirror,
                                       const Network& net) noexcept {
    ++probes_;
    const std::size_t slot = slot_of(white_pawns, black_pawns, perspective, mirror);
    assert(slot < table_.size());
    Entry& entry = table_[slot];
    if (entry.valid && entry.white_pawns == white_pawns && entry.black_pawns == black_pawns &&
        entry.perspective == perspective && entry.mirror == mirror) {
        ++hits_;
        return entry.part;
    }
    quad4_pawn_part(white_pawns, black_pawns, perspective, mirror, net, entry.part);
    entry.white_pawns = white_pawns;
    entry.black_pawns = black_pawns;
    entry.perspective = perspective;
    entry.mirror = mirror;
    entry.valid = true;
    return entry.part;
}

Quad4PairCache::Quad4PairCache(std::size_t entries) {
    const std::size_t total = std::bit_ceil(entries < 1 ? std::size_t{1} : entries);
    table_.resize(total);
    keys_.assign(total, std::array<std::uint64_t, 2>{});
    mask_ = total - 1;
}

void Quad4PairCache::clear() noexcept {
    for (std::array<std::uint64_t, 2>& key : keys_) {
        key = {};  // key0 == 0: empty
    }
}

void Quad4PairCache::reset_counters() noexcept {
    probes_ = 0;
    hits_ = 0;
}

std::size_t Quad4PairCache::slot_of(std::uint64_t key0, std::uint64_t key1) const noexcept {
    return static_cast<std::size_t>(pair_mix(key0, key1)) & mask_;
}

void Quad4PairCache::prefetch(std::uint64_t key0, std::uint64_t key1) const noexcept {
    const std::size_t slot = slot_of(key0, key1);
    assert(slot < table_.size());
    _mm_prefetch(reinterpret_cast<const char*>(&keys_[slot]), _MM_HINT_T0);
    prefetch_lines(table_[slot]);
}

Quad4PairCache::Entry& Quad4PairCache::find_or_claim(std::uint64_t key0, std::uint64_t key1,
                                                     bool& hit) noexcept {
    ++probes_;
    const std::size_t slot = slot_of(key0, key1);
    assert(slot < table_.size());
    std::array<std::uint64_t, 2>& stored = keys_[slot];
    if (key0 != 0 && stored[0] == key0 && stored[1] == key1) {
        ++hits_;
        hit = true;
        return table_[slot];
    }
    stored = {key0, key1};
    hit = false;
    return table_[slot];
}

}  // namespace mm::nnue
