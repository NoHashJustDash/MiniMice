# Quad-4 net: engine specification

The Quad-4 net is MiniMice's own architecture: a 768-value trunk plus four 64-value bands, one
band per board quadrant, with piece-pawn pair inputs that are active only inside one quadrant.
This document defines the engine side exactly.

## 1. Build configuration

Build switch: `MINIMICE_NET_QUAD4=1` (`nnue::kQuad4`). When `kQuad4` is false, `Network::q4_weights`
and `q4_psqt` remain empty and Quad-4 code paths are disabled at compile time.
`src/tools/bullet_import_quad4.cpp` is built in Quad-4 builds only.

## 2. Frame, quadrants, layout

Per perspective (`Color`): a real square is oriented with `orient_square(perspective, sq)`
(rank flip for Black) and then mirrored (`^ 7`) when
`king_needs_mirror(perspective, pos.king_square(perspective))`. In this "view" the
perspective's own pawns move toward higher ranks and its king is on files a to d. Colour 0 =
the perspective's own side, colour 1 = the other side. Piece kinds use `index(PieceType)`:
pawn 0, knight 1, bishop 2, rook 3, queen 4, king 5.

Quadrant of a view square: `quad4_quadrant(view_sq)` = `2 * (rank index >= 4) + (file index >= 4)`:
HK = 0 (files a-d, ranks 1-4), HF = 1 (e-h, 1-4), AK = 2 (a-d, 5-8), AF = 3 (e-h, 5-8). The
four quadrants are the same four sets of real squares for both perspectives and both mirror
states; only their numbers differ.

Input layer of one perspective, `kFtDim` = 1024 values (see `architecture.h`):

| Accumulator index | Content |
|---|---|
| 0 .. 383 | trunk values 0..383 |
| 384 .. 511 | low band block: values 0..31 of band HK, HF, AK, AF |
| 512 .. 895 | trunk values 384..767 |
| 896 .. 1023 | high band block: values 32..63 of band HK, HF, AK, AF |

`quad4_trunk_slot(j)` and `quad4_band_slot(q, k)` give the index. Value i pairs with value
i + 512, as in every MiniMice net, so the kernels and the output stacks are unchanged.

## 3. Rows

**Piece rows** are the existing 7,680 rows of `Network::ft_weights` (`feature_index`), 1024
values each. In a Quad-4 net a piece row has weights in the trunk and in the band of the
quadrant of its own square (`quad4_quadrant(feature % 64)`: the last six bits of a feature
index are the view square); its weights in the other three bands are zero. So the existing
accumulator code (incremental updates, refresh cache) handles the piece rows unchanged, bands
included. **Nothing in `accumulator.cpp` or the kernels changes.**

**Aux rows**, 16,416 of them, each 64 int16 weights (`Network::q4_row(aux)`) and 8 int32 PSQT
values (`Network::q4_psqt_row(aux)`). An aux row writes to the band of one quadrant, fixed by
its index (`quad4_aux_row_quadrant`). All squares below are view squares; "own" and "enemy" in
the role definitions are from the pawn's point of view; "ahead" and "in front" are in the
pawn's own direction of travel.

### 3.1 Structure rows: `kQ4StructBase + (colour * 48 + square - 8) * 7 + role`

One row for each role a pawn holds. Quadrant: the pawn's square.

| Role | Name | True when |
|---|---|---|
| 0 | supported | an own pawn attacks the pawn's square |
| 1 | rammed | an enemy pawn stands on the square directly in front |
| 2 | lever | the pawn attacks an enemy pawn |
| 3 | passed | no enemy pawn on a rank ahead, on its file or the two files beside it |
| 4 | isolated | no own pawn on the files beside it, on any rank |
| 5 | backward | no own pawn on the files beside it on its own rank or behind it, **and** an enemy pawn attacks the square in front |
| 6 | doubled | another own pawn stands ahead on its file |

The roles do not depend on the perspective or the mirror (they are properties of the pawn);
only `colour` and `square` in the index do.

### 3.2 Pawn-space rows: `kQ4SpaceBase + square * 3 + state`

One row for every square attacked by at least one pawn. State: 0 = attacked by the
perspective's own pawns only, 1 = by the other side's pawns only, 2 = by both. Quadrant: the
square. (A pawn attacks the two squares diagonally in front of it, whatever stands there.)

### 3.3 Piece-freedom rows: `kQ4FreeBase + ((kind * 2 + colour) * 4 + quadrant) * 6 + bucket`

One row for every knight, bishop, rook and queen (`kind` 0, 1, 2, 3). `quadrant` is the
quadrant the piece stands in, which is also the band it writes to. The count is the number of
free squares of the piece: squares it attacks (`attacks::knight / bishop / rook / queen` with
the full occupancy; sliders stop at the first occupied square and include it; pins are
ignored) that hold no piece of the piece's own colour and are not attacked by a pawn of the
other colour. Bucket: 0 → 0, 1 → 1, 2 → 2, 3 or 4 → 3, 5 to 7 → 4, 8 or more → 5.

Two pieces can give the same row (two knights of one colour in one quadrant with the same
bucket). The row is then listed twice and added twice.

### 3.4 Pair rows

One row for every knight, bishop, rook, queen or king (`kind` 0 to 4) together with every pawn
(of either colour) that stands in the same quadrant:

`kQ4PairBase + ((((quadrant * 5 + kind) * 2 + piece colour) * 2 + pawn colour) * 16 + piece cell) * 12 + pawn slot`

- piece cell = `(rank index % 4) * 4 + (file index % 4)` of the piece's view square, 0..15.
- pawn slot = `local rank * 4 + (file index % 4)` of the pawn's view square, 0..11, where local
  rank = `rank index - 1` in HK and HF (rank indices 1..3) and `rank index - 4` in AK and AF
  (rank indices 4..6).

A piece and a pawn in different quadrants make no row.

### 3.5 The row functions (`src/nnue/quad4_features.h`)

`quad4_pawn_rows` appends 3.1 and 3.2; it depends only on the two pawn bitboards, the
perspective and the mirror flag. `quad4_piece_rows` appends 3.3 and 3.4. `quad4_rows` clears,
then appends both. Rows go into the list of their quadrant (`Quad4Rows::push`).

Reference values: `tests/data/quad4_rows.txt` holds the rows of 28 positions, written by the
trainer's reference implementation (its header explains the format). The trainer's own source,
`features.rs` and `verify.rs` of the `minimice-quad4` bullet program, is MiniMice code
and may be read; note that it numbers rows from 7,680 (band rows) and works in a frame where
the side to move is colour 0.

## 4. Network storage and file format (`network.h`, `network.cpp`)

In a Quad-4 build `q4_weights` has `kQ4AuxRows * kQ4BandDim` values and `q4_psqt`
`kQ4AuxRows * kNumStacks` values (the constructor sizes them, zero-filled); otherwise both are
empty. `kNumInputFeatures` stays 7,680.

Format version 4 (`kFormatVersionQuad4`), written by Quad-4 builds only:

- the 72-byte header as now, with version 4;
- an architecture block of six uint32 LE: ft_dim, threats, router, num_stacks, pawn_pairs,
  quad4 (= 1);
- payload: `ft_weights`, `ft_bias`, `psqt_weights` (as now), then `q4_weights`, then
  `q4_psqt`, then the stacks as now. The SHA-256 covers the payload.

Every build parses the headers of versions 1 to 4 and refuses a file of another architecture
by name (the existing "network architecture mismatch" message, with `quad4=` added to the
description; a file of version 1 to 3 has quad4 = 0). A version above 4 is "unsupported
network version N". A Quad-4 build additionally refuses a file in which a piece row has a
non-zero weight in a band of a quadrant other than its own
(`"piece row N has a weight outside its quadrant's band"`). `make_test_random` in a Quad-4
build: draw everything as now, then zero the piece rows' weights in the three foreign bands,
then draw `q4_weights` in [-64, 64] and `q4_psqt` in [-400, 400] **after** all existing draws.
`tests/nnue_format_v3_test.cpp` has a test that expects version 4 to be unsupported: move it
to version 5.

## 5. Parts (`src/nnue/quad4_part.h`)

A `Quad4Part` is the sum of a set of aux rows for one perspective. For a row `r` with
quadrant `q = quad4_aux_row_quadrant(r)` and weights `w = net.q4_row(r)`:

- `values[32 * q + i] += w[i]` for i in 0..31 (low block),
- `values[128 + 32 * q + i] += w[32 + i]` for i in 0..31 (high block),
- `psqt[s] += net.q4_psqt_row(r)[s]`.

int16 sums wrap (compute in `std::uint16_t`, as `pawn_cache.cpp` does); the result must not
depend on the order of the rows. `quad4_band_add(half, add)` adds `add.values[0..127]` to
`half[kQ4BandLo ..]` and `add.values[128..255]` to `half[kQ4BandHi ..]`;
`quad4_band_add_sub` adds one part and subtracts another in the same pass. Plain loops.

`Quad4PawnCache` follows `PawnCache` (`pawn_cache.h/.cpp`) without the "base" mechanism: exact
identity match, one half of the table per perspective, always replace, counters. On a miss it
calls `quad4_pawn_part`.

In a build without Quad-4 these functions must not read the empty vectors: `quad4_part_add_rows`
returns at once, so the three part builders give zero parts.

## 6. Evaluation (`evaluator.h`, `evaluator.cpp`)

Float model the net was trained with, per perspective: trunk = bias + sum of piece rows; band
q = band bias + sum of the band weights of the piece rows and aux rows of quadrant q; clamp
all to [0, 1]; multiply value i with value i + 512; the rest is the existing net (side to move
first, 8 stacks by piece count, PSQT `(stm - other) / 2`). In the engine all of that is: the
existing accumulator (bias and piece rows) **plus the perspective's Quad4Part in the two band
blocks**, then the existing activation and stacks; PSQT sum of a perspective = `acc.psqt` + the
part's `psqt`.

- `evaluate_accumulator_quad4(position, acc, white_part, black_part, net, kernels)`: `acc`
  already contains the parts in its bands. Run the existing evaluation on it unchanged and add
  `white_part.psqt` / `black_part.psqt` to the PSQT sums of White's / Black's perspective.
- The three existing `evaluate_accumulator` overloads, in a Quad-4 build: `acc` holds piece
  inputs only. Build both parts with `quad4_position_part`, copy the two accumulator halves
  into a local aligned buffer, `quad4_band_add` the parts, evaluate, add the parts' PSQT.
  The `threat` and `pawn` arguments are ignored in a Quad-4 build.
- Other builds: no change at all in behaviour or speed.

`evaluate_position()` therefore gives the reference value in a Quad-4 build with no further
change.

## 7. Search (`src/search/eval_stack.h`, `eval_stack.cpp`)

Follow the pawn-pair band code that is already there (`#if MINIMICE_NET_PAWN_PAIRS`), but
simpler, under `#if MINIMICE_NET_QUAD4`.

Per entry and perspective: `nnue::Quad4Part q4[2]` **by value** and `bool q4_in[2]`.
Invariant: whenever `valid[p]` is true, the band blocks of `acc.values[p]` hold the piece
inputs plus `q4[p]` if `q4_in[p]`, or the piece inputs alone if not.

- `reset()` and every refresh through the `RefreshCache`: `q4_in[p] = false` (a refresh writes
  piece inputs only).
- When a delta is applied from entry k - 1 to entry k (`apply_delta_to_perspective` writes the
  whole half from the parent's): `q4[p]` and `q4_in[p]` of entry k are copied from entry k - 1.
  A null move does the same.
- `evaluate(pos)`, after `ensure_perspective` for both colours, for each perspective p: build
  the wanted part `W` = pawn part from the `Quad4PawnCache`
  (`pos.pieces(White, Pawn)`, `pos.pieces(Black, Pawn)`, p, mirror flag of p) copied into a
  local `Quad4Part`, plus the piece rows (`quad4_piece_rows` into a cleared `Quad4Rows`, then
  `quad4_part_add_rows`). Then `quad4_band_add_sub(half, W, q4[p])` if `q4_in[p]`, else
  `quad4_band_add(half, W)`; store `q4[p] = W`, `q4_in[p] = true`. Finally
  `evaluate_accumulator_quad4(pos, acc, q4[White], q4[Black], net, kernels)`.
- `clear_pawn_cache`, `reset_pawn_cache_counters`, `pawn_cache_probes`, `pawn_cache_hits` act
  on the `Quad4PawnCache` in a Quad-4 build (the `Worker` already calls them when the net
  changes). `bench.cpp` prints the two pawn-cache statistics for `kPawnPairs`; make that
  `kPawnPairs || kQuad4`.

The existing `tests/search_eval_stack_test.cpp` compares `EvalStack::evaluate` with
`evaluate_position` over many lines and so covers this path in a Quad-4 build as it is.

## 8. Importer (`src/tools/bullet_import_quad4.cpp`)

`minimice_bullet_import_quad4 <raw.bin> <out.mmnnue>`, modelled on `bullet_import.cpp` (same
quantisation helpers, same structure, same checks, same output lines).

`raw.bin`: float32 little-endian, exactly 33,660,448 bytes, twelve tensors in this order, each
stored column-major (element (row, column) of an R x C tensor is at `column * R + row`):

| Tensor | Rows x columns | Meaning |
|---|---|---|
| `l0w` | 768 x 7680 | trunk weights of the piece rows (column = `feature_index`) |
| `l0f` | 768 x 768 | shared trunk rows; piece row f also gets column `f % 768` |
| `l0b` | 768 | trunk bias |
| `bw` | 64 x 24864 | band weights. Columns 0..7679 piece rows, 7680..24095 aux rows (aux + 7680), 24096..24863 shared rows (piece row f also gets column `24096 + f % 768`) |
| `bb` | 256 | band bias, `bb[q * 64 + k]` |
| `pw` | 8 x 24864 | PSQT, same columns as `bw` |
| `l1w` | 128 x 1024 | as in `bullet_import.cpp` |
| `l1b` | 128 | |
| `l2w` | 256 x 16 | |
| `l2b` | 256 | |
| `l3w` | 8 x 32 | |
| `l3b` | 8 | |

Quantisation (`qa` = 255, PSQT scale = 400 * 64, stack layers exactly as `bullet_import.cpp`):

- Piece row f, with `s = f % 768` and `q = quad4_quadrant(f % 64)`:
  `ft[f][quad4_trunk_slot(j)] = q16((l0w(j, f) + l0f(j, s)) * qa)` for j in 0..767;
  `ft[f][quad4_band_slot(q, k)] = q16((bw(k, f) + bw(k, 24096 + s)) * qa)` for k in 0..63;
  every other value of the row 0.
  `psqt[f][t] = lround((pw(t, f) + pw(t, 24096 + s)) * 25600)`.
- `ft_bias[quad4_trunk_slot(j)] = q16(l0b[j] * qa)`;
  `ft_bias[quad4_band_slot(q, k)] = q16(bb[q * 64 + k] * qa)`.
- Aux row a: `q4_weights[a * 64 + k] = q16(bw(k, 7680 + a) * qa)`;
  `q4_psqt[a * 8 + t] = lround(pw(t, 7680 + a) * 25600)`.
- The first stack layer reads the 1024 activation bytes in the engine's order, which is the
  trainer's order (384 trunk products, then 32 per band; side to move first), so `l1w` to
  `l3b` are imported exactly as in `bullet_import.cpp`.

After writing, reload the file and print `EVAL <cp> cp  <fen>` (same format as
`bullet_import.cpp`) for these sixteen positions, in this order, plus the largest absolute
folded piece-row weight and the largest absolute aux-row weight (float):

```
4k3/8/8/8/N7/8/8/1N1K4 w - - 0 1
4k3/8/8/3p3P/2P1P3/2P5/8/4K3 w - - 0 1
3qk3/8/8/8/8/8/8/QQQQKQQQ w - - 0 1
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1
r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1
r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1
rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8
8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1
rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1
6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1
4k3/8/8/8/8/8/8/4K2Q w - - 0 1
2r3k1/pp3ppp/4p3/3pP3/3P4/P1R5/1P3PPP/6K1 w - - 0 1
2b3k1/pp1n1ppp/2p1p3/3pP3/3P4/2PB1N2/PP4PP/1K6 w - - 0 1
```
