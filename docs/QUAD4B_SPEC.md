# Quad-4b net (Q1): engine specification

**Quad-4b** (released as net **Q1**) is MiniMice's default net architecture: trunk-only
king-bucketed piece rows plus int8 band rows evaluated per quadrant. This document defines the
engine side and file format version 5.

## 1. Build configuration

Build switch: `MINIMICE_NET_QUAD4B=1` (default; `nnue::kQuad4b`), requiring
`MINIMICE_NET_QUAD4=0`, `MINIMICE_NET_FT_DIM=1024`, and no threats, router, or pawn pairs.
Quad-4b code is guarded by `if constexpr (kQuad4b)` or `#if MINIMICE_NET_QUAD4B`.

## 2. The Quad-4b net

Build: `-DMINIMICE_NET_QUAD4=0 -DMINIMICE_NET_QUAD4B=1` (`kQuad4b`). Format version 5.

Input layer of one perspective: 1,024 int16 values in the Quad-4 layout (`architecture.h`):
trunk 0..383 at accumulator [0, 384), trunk 384..767 at [512, 896), the low band block at
[384, 512) and the high band block at [896, 1024). Value i pairs with value i + 512, so the
activation kernels and the output stacks are unchanged.

- **Trunk**: bias + the king-bucketed piece rows (`feature_index`, 7,680 rows), as in quad4a, but
  a piece row now has 768 values (`kFtRowStride`), the trunk only. Kept incrementally in the
  accumulator, as today, over the two spans of `kFtSpans`.
- **PSQT**: from the piece rows only (`psqt_weights`, 7,680 x 8 int32, kept in `Accumulator::psqt`
  as today). Band rows have no PSQT.
- **Bands**: band value (quadrant q, k) = band bias (`ft_bias` at `quad4_band_slot(q, k)`) + the sum
  of the band rows of quadrant q, each row 64 int8 weights (`Network::q4b_row`), sign-extended,
  int16 wrapping sums. The bands are **not** kept incrementally: at every evaluation the band
  slots of the accumulator are overwritten with the complete band values.

### 2.1 Band rows (exact)

Frame per perspective as in Quad-4: a real square s has view square
`vs = orient_square(p, s) ^ (king_needs_mirror(p, own king) ? 7 : 0)`; view colour of a piece
`vc = 0` for the perspective's own side, 1 for the other side; kinds by `index(PieceType)`
(pawn 0 .. king 5). Every row goes into the list of the quadrant `quad4b_row_quadrant(row)`.

| Group | Rows | Index | When |
|---|---|---|---|
| Piece | 768 | `kQ4bPieceBase + vc * 384 + type * 64 + vs` | one per piece, every type, pawns and kings included; quadrant of vs |
| Structure | 672 | `kQ4bStructBase + (vc * 48 + vs - 8) * 7 + role` | as Quad-4 3.1 (`docs/QUAD4_SPEC.md`) |
| Pawn space | 192 | `kQ4bSpaceBase + vs * 3 + state` | as Quad-4 3.2 |
| Freedom | 192 | `kQ4bFreeBase + ((kind * 2 + vc) * 4 + quadrant) * 6 + bucket` | one per knight, bishop, rook, queen (kind 0..3); **quadrant-local**, below |
| Pair | 15,360 | `kQ4bPairBase +` the Quad-4 3.4 formula | as Quad-4 3.4 |

**Quadrant-local freedom.** For a knight, bishop, rook or queen of colour c on real square s, let
M be the real square mask of the quadrant s lies in (the four quadrants are the same four sets of
16 squares in every frame), A its attack set with the full occupancy (`attacks::knight / bishop
/ rook / queen`; sliders stop at the first occupied square and include it), and PA the squares
attacked by the pawns of the other colour **that stand in M** (White pawns attack up the board:
`((P & ~fileA) << 7) | ((P & ~fileH) << 9)`; Black pawns `((P & ~fileA) >> 9) | ((P & ~fileH) >> 7)`).
Then `count = popcount(A & M & ~(pieces of colour c) & ~PA)`, and bucket: 0 to 0, 1 to 1, 2 to 2,
3 or 4 to 3, 5 to 7 to 4, 8 or more to 5. The row's `quadrant` is the view quadrant of s.
A ray that leaves a quadrant cannot come back into it (a quadrant is a 4 x 4 block), so
`A & M` depends only on the occupancy inside M: every freedom row depends on the contents of
its own quadrant only.

**Parts.** Every band row belongs to exactly one of:
- the **pawn part** of the perspective: piece rows of pawns, structure rows, space rows. A
  function of (White pawns, Black pawns, perspective, mirror) only;
- the **quadrant part** of a real quadrant rq, for the perspective: piece rows of the knights,
  bishops, rooks, queens and kings standing in rq, their freedom rows, and the pair rows of rq.
  A function of rq's contents and the two mirror flags only. Zero when rq holds no piece other
  than pawns.

View quadrant q of perspective p corresponds to real quadrant `rq = q ^ qx[p]` with
`qx[p] = (p == Black ? 2 : 0) | (mirror of p ? 1 : 0)`.

### 2.2 File format version 5

72-byte header as today with version 5; architecture block of six uint32 LE (ft_dim 1024,
threats 0, router 0, num_stacks 8, pawn_pairs 0, quad4 = **2**); payload, in order:
`ft_weights` (7,680 x 768 int16), `ft_bias` (1,024 int16), `psqt_weights` (7,680 x 8 int32),
`q4b_weights` (17,184 x 64 int8), then the stacks as today. The SHA-256 covers the payload.
Every build reads the headers of versions 1 to 5 and refuses a file of another architecture by
name (the existing message; `describe` prints `quad4=2`); a version above 5 is "unsupported
network version N". A Quad-4b build writes version 5. `make_test_random` in a Quad-4b build:
draw everything as today (piece rows now 768 values), then `q4b_weights` in [-100, 100] last.

## 3. Kernels and network

- `kernels_*.cpp` (scalar, AVX2, AVX-512, AVX-512 VNNI): every feature-transformer update kernel
  (`ft_add`, `ft_sub`, `ft_add_sub`, `ft_add_sub_sub`, `ft_add_add_sub_sub`) loops over the
  `kFtNumSpans` spans of `kFtSpans`: for span s, lanes `i` in `[0, s.length)`:
  `dst[s.acc_offset + i] = src[s.acc_offset + i] + w[s.row_offset + i] ...`. Lanes outside the
  spans are not touched (in a Quad-4b build the band slots of dst keep whatever they held). In
  every other build there is one span equal to the old loop, so the generated code must stay
  equivalent; keep the loops' block structure. The activation, sparse and stack kernels do not
  change.
- `network.h/.cpp`: the constructor sizes `ft_weights` as `kNumInputFeatures * kFtRowStride` and,
  in a Quad-4b build, `q4b_weights` as `kQ4bRows * kQ4BandDim` (zero-filled); format version 5
  reading and writing (2.2); `compiled_architecture().quad4` = 2 in a Quad-4b build; payload size
  checks; `make_test_random`. The Quad-4 check "piece row N has a weight outside its quadrant's
  band" stays Quad-4 only.
- Tests: `tests/nnue_kernels_test.cpp` (every kernel set equals scalar on random rows; in a
  Quad-4b build the lanes outside the spans are untouched); `tests/nnue_format_v3_test.cpp` (its
  "unsupported version" test moves from 5 to 6); new `tests/nnue_format_v5_test.cpp` (round trip
  of a random Quad-4b net; version and architecture refusals both ways; GTEST_SKIP outside a
  Quad-4b build where needed). `tests/nnue_format_v4_test.cpp` must still compile and pass in
  every build (skip what needs kQuad4).

## 4. Band rows, parts and caches

Files: `src/nnue/quad4b_features.cpp`, `src/nnue/quad4b_part.cpp` (interfaces fixed in the two
headers), tests `tests/nnue_quad4b_features_test.cpp`, `tests/nnue_quad4b_part_test.cpp`.

- The list functions are the reference: simple bitboard code following 2.1, no caches.
- `quad4b_add_rows`, `quad4b_band_reference`: plain, obviously correct.
- The caches: as `Quad4PawnCache` / `Quad4PairCache` in `quad4_part.cpp` (read them), with the
  key of the header. The quadrant cache is used for every real quadrant holding a knight, bishop,
  rook, queen or king; on a miss the quadrant part of both perspectives is summed from that
  quadrant's rows and stored.
- `quad4b_write_bands` is the hot path; write it like `quad4_add_piece_rows_both` /
  `quad4_build_parts` (read them): AVX2 intrinsics for every sum (GCC 13 turns plain loops into
  slow scalar code; the weights are int8: `_mm256_cvtepi8_epi16` on 16-byte halves), the position
  read once into bitboards in real coordinates, both perspectives in one pass, all cache keys
  computed first and every entry prefetched (both pawn entries, every quadrant entry) before the
  first read, rows summed in registers on a miss. Then per perspective and view quadrant: band
  slice = bias slice + pawn-part slice + quadrant sums (if any), stored straight into the two
  accumulator halves.
- Tests: the fast path equals `quad4b_band_reference` on many positions (playouts from the start
  position and from the test FENs; both perspectives; default and smallest caches; two passes so
  that hits are tested), on a random Quad-4b net (`Network::make_test_random`). The test vectors
  of section 8 for the row lists. Invariants: every row is in its own quadrant's list; mirrored
  boards and swapped colours give the corresponding rows. In a build without Quad-4b the tests
  that need it are skipped; the row tests run in every build (the row functions do not read the
  net).

## 5. Accumulator, evaluation, search

Files: `src/nnue/accumulator.h/.cpp`, `src/nnue/evaluator.cpp`, `src/search/eval_stack.h/.cpp`,
`src/search/search_stats.h`, the cache-statistics lines of `src/search/search.cpp` and
`src/cli/bench.cpp`, tests `tests/nnue_test.cpp`, `tests/search_eval_stack_test.cpp`, new
`tests/nnue_quad4b_eval_test.cpp`, new `tests/search_quad4b_eval_stack_test.cpp`.

- `accumulator.cpp`: every place that adds or copies feature rows or the bias goes through the
  spans (most of it already uses the kernels; check the refresh cache, `refresh_from_scratch` and
  any loop over `kFtDim`). In a Quad-4b build an accumulator built from scratch holds the bias in
  every slot (bands included) and the piece rows in the trunk; the band slots are overwritten at
  evaluation. In every other build nothing changes.
- `evaluator.cpp`: `evaluate_accumulator_quad4b`; the three existing overloads in a Quad-4b build
  copy `acc`, write `quad4b_band_reference` for both perspectives into the copy's band slots and
  evaluate. PSQT from `acc.psqt` only.
- `eval_stack`: under `#if MINIMICE_NET_QUAD4B`: per entry one flag per perspective, `bands[p]`
  (the band slots of that half hold the bands of this entry's position); both false after
  `reset`, `on_make`, `on_null`; `evaluate`: after `ensure_perspective` for both colours, unless
  both flags are set call `quad4b_write_bands` with the thread's two caches, set both, then
  `evaluate_accumulator_quad4b`. A refresh or a null-move copy writes a whole half, which can
  only happen while that half's flag is false (assert it); a null-move copy then takes the
  parent's flag, because a null move changes no piece (optimisation pass 2). `clear_pawn_cache` and
  the counters act on the two caches (pawn counters = pawn cache, pair counters = quadrant
  cache); bench and search statistics print them for `kQuad4b` as they do for `kQuad4`.
- Tests: the stack's evaluation equals `evaluate_position` over many make/unmake lines, null
  moves, king moves across the mirror line and repeated evaluation of one entry, in a Quad-4b
  build with a random net. `tests/nnue_test.cpp` and `tests/search_eval_stack_test.cpp` must pass
  in every build, Quad-4b included (check every assumption that a piece row has kFtDim values).

## 6. Importer and build

Files: `CMakeLists.txt`, new `src/tools/bullet_import_quad4b.cpp`, `tests/trainer_cpu_test.cpp`,
and any other test file not listed above that does not compile or pass in a Quad-4b build (list
them in the report).

- CMake: cache variable `MINIMICE_NET_QUAD4B` (0 or 1, default 0), validated like the others; it
  needs `MINIMICE_NET_QUAD4=0`, `MINIMICE_NET_FT_DIM=1024` and no threats, router or pawn pairs
  (`FATAL_ERROR` otherwise). Passed to every target as the other switches are. The two new
  sources join the core library in every build (their functions do nothing without kQuad4b, like
  the Quad-4 ones). The new test files join the test executable in every build. The importer
  target `minimice_bullet_import_quad4b` exists only in a Quad-4b build (the other importers only
  in theirs).
- Importer: `minimice_bullet_import_quad4b <raw.bin> <out.mmnnue>`, modelled on
  `bullet_import_quad4.cpp`. raw.bin holds float32 LE, each tensor column-major (element (row,
  column) at column * R + row), in this order: `l0w` 768 x 7680, `l0f` 768 x 768, `l0b` 768,
  `bw` 64 x 17184 (column = band row), `bb` 256 (bb[q * 64 + k]), `pw` 8 x 7680, `pwf` 8 x 768,
  `l1w` 128 x 1024, `l1b` 128, `l2w` 256 x 16, `l2b` 256, `l3w` 8 x 32, `l3b` 8.
  - Piece row f, trunk value j: `ft_weights[f * 768 + j] = q16(l0w[f * 768 + j] + l0f[(f % 768) * 768 + j])`
    (q16 = clamp(lround(w * 255), -32767, 32767), float multiply as in the Quad-4 importer).
  - `psqt_weights[f * 8 + t] = lround((pw[f * 8 + t] + pwf[(f % 768) * 8 + t]) * 400 * 64)`.
  - `ft_bias[quad4_trunk_slot(j)] = q16(l0b[j])`; `ft_bias[quad4_band_slot(q, k)] = q16(bb[q * 64 + k])`.
  - Band row r: `q4b_weights[r * 64 + k] = clamp(lround(bw[r * 64 + k] * 255), -127, 127)`; print
    the largest |w| * 255 and how many values were clamped.
  - Stacks exactly as the Quad-4 importer.
  - Write, reload, print `EVAL` lines for the Quad-4 importer's position list, as it does.
- `tests/trainer_cpu_test.cpp`: the C++ trainer does not train Quad-4b nets; skip what cannot
  apply, as for Quad-4.

## 7. Fused pawn-part path on Quad-4

Files: `src/nnue/quad4_part.cpp`, `src/nnue/quad4_features.cpp`, and `tests/nnue_quad4_part_test.cpp`.

On a pawn-cache miss, `quad4_pawn_part` generates the structure and pawn-space rows quadrant by
quadrant and sums each directly into AVX2 registers without building intermediate row lists,
matching `quad4_pawn_rows` + `quad4_part_add_rows` bit for bit.

## 8. Test vectors

`tests/data/quad4b_rows.txt`, generated by the Quad-4b trainer's reference implementation, in the
format of `tests/data/quad4_rows.txt`: lines `fen <FEN>` and `rows <view> <quadrant> <count>
<rows ascending, a row active twice listed twice>`, view 0 the side to move, quadrant HK 0, HF 1,
AK 2, AF 3; the rows are Quad-4b band rows (0 .. 17,183, piece rows included; no trunk rows).
`tests/nnue_quad4b_features_test.cpp` reads it from `MINIMICE_TEST_DATA_DIR` and compares
`quad4b_rows` against it.
