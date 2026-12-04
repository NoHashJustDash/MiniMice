# MiniMice: exact layouts of the two nets

Companion to `NET_ARCHITECTURES.md` (2026-12-04). Net 1 is "run-1" (net file bullet1), net 2 is
"Quad-4b" (net Q1; called quad4b in the working documents). Everything here is the engine's integer form.

## 1. Conventions (both nets)

- Squares: a1 = 0, h8 = 63, `square = rank * 8 + file`.
- **View of a side** (one per side):
  - `vs = square` for White's view, `square ^ 56` for Black's (own pawns move up);
  - then `vs ^= 7` when the view's own king is on files e to h (own king always on files a to d).
- Colour in a view: 0 = the view's own side, 1 = the other side.
- Piece types: pawn 0, knight 1, bishop 2, rook 3, queen 4, king 5.
- King bucket of a view, from its own king's view square (files a to d only):

```
rank 1:   0 1 2 3
rank 2:   4 4 5 5
rank 3-4: 6 6 7 7
rank 5-8: 8 8 9 9
```

- Piece input index (7,680 per view): `bucket * 768 + colour * 384 + type * 64 + vs`.
- Output stack: `(number of pieces on the board - 1) / 4`, 0 to 7.

## 2. First layer, net 1 (run-1)

One accumulator of 1,024 int16 per view:

```
acc[i] = ft_bias[i] + sum over the view's pieces of ft_weights[piece input][i]     i = 0..1023
```

| Table | Shape | Type | Scale |
|---|---|---|---|
| `ft_weights` | 7,680 x 1,024 | int16 | 255 |
| `ft_bias` | 1,024 | int16 | 255 |
| `psqt_weights` | 7,680 x 8 | int32 | 400 x 64 |

Kept incrementally; rebuilt when the own king changes bucket or mirror side.

## 3. First layer, net 2 (Quad-4b)

The same 1,024 int16 per view, laid out so that value i still pairs with value i + 512:

| Accumulator index | Content |
|---|---|
| 0..383 | trunk values 0..383 |
| 384..415 | band HK, values 0..31 |
| 416..447 | band HF, values 0..31 |
| 448..479 | band AK, values 0..31 |
| 480..511 | band AF, values 0..31 |
| 512..895 | trunk values 384..767 |
| 896..927 | band HK, values 32..63 |
| 928..959 | band HF, values 32..63 |
| 960..991 | band AK, values 32..63 |
| 992..1023 | band AF, values 32..63 |

Quadrant of a view square: `2 * (rank >= 5th) + (file >= e)`, that is
`((vs >> 5) & 1) * 2 + ((vs >> 2) & 1)`. HK = 0 (a-d, 1-4), HF = 1 (e-h, 1-4), AK = 2 (a-d, 5-8),
AF = 3 (e-h, 5-8).

```
trunk[j]   = ft_bias[trunk slot j] + sum over the view's pieces of ft_weights[piece input][j]   j = 0..767
band[q][k] = ft_bias[band slot q,k] + sum over the active band rows r of quadrant q of q4b_weights[r][k]   k = 0..63
```

| Table | Shape | Type | Scale |
|---|---|---|---|
| `ft_weights` (trunk) | 7,680 x 768 | int16 | 255 |
| `ft_bias` | 1,024 (accumulator order above) | int16 | 255 |
| `psqt_weights` | 7,680 x 8 | int32 | 400 x 64 |
| `q4b_weights` (bands) | 17,184 x 64 | int8 | 255 |

The trunk is kept incrementally like net 1. The bands are recomputed at every evaluation from two
caches (pawn part; one part per quadrant). Sums are int16 and wrap.

### Band rows (17,184)

One index space for all four bands; a row is added to the band of its own quadrant. Not
king-bucketed. A row can be active more than once and is then added each time.

| Group | First index | Count | Index | Quadrant it feeds |
|---|---|---|---|---|
| Piece | 0 | 768 | `colour * 384 + type * 64 + vs` | of `vs` |
| Pawn structure | 768 | 672 | `768 + (colour * 48 + vs - 8) * 7 + role` | of the pawn's `vs` |
| Pawn space | 1,440 | 192 | `1440 + vs * 3 + state` | of `vs` |
| Piece freedom | 1,632 | 192 | `1632 + ((kind * 2 + colour) * 4 + quadrant) * 6 + bucket` | `quadrant` |
| Piece-pawn pair | 1,824 | 15,360 | `1824 + ((((quadrant * 5 + kind) * 2 + piece colour) * 2 + pawn colour) * 16 + piece cell) * 12 + pawn slot` | `quadrant` |

- **Piece:** one row per piece of every type, pawns and kings included.
- **Pawn structure:** one row per role a pawn holds, from the pawn's own point of view:

| Role | Name | True when |
|---|---|---|
| 0 | supported | an own pawn attacks its square |
| 1 | rammed | an enemy pawn stands directly in front |
| 2 | lever | it attacks an enemy pawn |
| 3 | passed | no enemy pawn ahead on its file or the two files beside it |
| 4 | isolated | no own pawn on the files beside it |
| 5 | backward | no own pawn beside it on its rank or behind, and an enemy pawn attacks the square in front |
| 6 | doubled | another own pawn stands ahead on its file |

- **Pawn space:** one row per square attacked by a pawn. State 0 = by the view's own pawns only,
  1 = by enemy pawns only, 2 = by both.
- **Piece freedom:** one row per knight, bishop, rook, queen (kind 0..3). Count = squares the
  piece attacks inside its own quadrant (sliders stop at the first occupied square and include
  it) that hold no piece of its colour and are not attacked by an enemy pawn standing in that
  quadrant. Bucket: 0, 1, 2, 3-4, 5-7, 8+ map to 0..5.
- **Piece-pawn pair:** one row per knight, bishop, rook, queen or king (kind 0..4) with each pawn
  in the same quadrant.
  - piece cell = `(rank mod 4) * 4 + (file mod 4)` of the piece, 0..15;
  - pawn slot = `local rank * 4 + (file mod 4)` of the pawn, 0..11, with local rank = rank - 2 in
    HK and HF and rank - 5 in AK and AF (ranks counted from 1).

## 4. After the first layer (both nets)

```
u[i]        = (clamp(acc_stm[i], 0, 255) * clamp(acc_stm[i + 512], 0, 255)) >> 9      i = 0..511
u[512 + i]  = the same from the other side's accumulator                               (0..127 each)

h1[j] = clamp((b1[j] + sum_i w1[j][i] * u[i])  >> 6, 0, 127)      j = 0..15
h2[k] = clamp((b2[k] + sum_j w2[k][j] * h1[j]) >> 6, 0, 127)      k = 0..31
out   =        b3    + sum_k w3[k]    * h2[k]

cp = out * 400 / (127 * 64) + ((psqt_stm - psqt_ntm) / 2) / 64
```

`psqt_stm` and `psqt_ntm` are the sums of `psqt_weights[piece input][stack]` over each view's
pieces. One set of stack weights per output stack (8 sets):

| Table | Shape | Type | Scale |
|---|---|---|---|
| `w1` | 16 x 1,024 | int8 | 64 |
| `b1` | 16 | int32 | 127 x 64 |
| `w2` | 32 x 16 | int8 | 64 |
| `b2` | 32 | int32 | 127 x 64 |
| `w3` | 32 | int8 | 64 |
| `b3` | 1 | int32 | 127 x 64 |

The search multiplies `cp` by 973/1024 before use.

## 5. Net file

Little-endian throughout.

| Offset | Bytes | Content |
|---|---|---|
| 0 | 8 | magic `MMNNUE\0\0` |
| 8 | 4 | format version: 1 (run-1), 5 (Quad-4b) |
| 12 | 24 | king buckets 10, piece inputs 7,680, first-layer width 1,024, stacks 8, layer 1 width 16, layer 2 width 32 |
| 36 | 4 | flags, 0 |
| 40 | 32 | SHA-256 of the payload |
| 72 | 24 | Quad-4b only: first-layer width 1,024, threats 0, router 0, stacks 8, pawn pairs 0, quad4 = 2 |

Payload, in order:

| Part | run-1 bytes | Quad-4b bytes |
|---|---|---|
| `ft_weights`, row by row | 15,728,640 | 11,796,480 |
| `ft_bias` | 2,048 | 2,048 |
| `psqt_weights`, row by row | 245,760 | 245,760 |
| `q4b_weights`, row by row | none | 1,099,776 |
| 8 stacks, each `w1` (row j by row j), `b1`, `w2`, `b2`, `w3`, `b3` | 136,992 | 136,992 |
| **File size** | **16,113,512** | **13,281,152** |

## 6. Training form (bullet) and how it maps

| Tensor | Shape | Becomes |
|---|---|---|
| `l0w` + `l0f` | 7,680 x F and 768 x F shared (F = 1,024 run-1, 768 Quad-4b) | `ft_weights[r] = round(255 * (l0w[r] + l0f[r mod 768]))` |
| `l0b` | F | `ft_bias` (trunk slots) |
| `bw` (Quad-4b) | 17,184 x 64 | `q4b_weights = round(255 * bw)`, limited to +-127 |
| `bb` (Quad-4b) | 4 x 64 | `ft_bias` (band slots) |
| `pw` + `pwf` (run-1: `psqtw` + `psqtf`) | 7,680 x 8 and 768 x 8 shared | `psqt_weights = round(25600 * (pw[r] + pwf[r mod 768]))` |
| `l1w`, `l2w`, `l3w` | 8 stacks | `round(64 * w)`, limited to +-127 |
| `l1b`, `l2b`, `l3b` | 8 stacks | `round(8128 * b)` |

Float forward pass in training: clamp to [0, 1] in place of the integer clamps, products without
the shift, `output = l3(...) + (psqt_stm - psqt_ntm) / 2`, loss on `sigmoid(output)`.
