# MiniMice: the two net architectures, and where we are stuck

Written 2026-12-04 for people outside the project. MiniMice is a CPU-only UCI engine
(C++, alpha-beta with PVS; its search heuristics follow ideas from Stockfish and Reckless,
re-implemented in its own code). Nets are trained with the bullet trainer.

Both nets share everything after the first layer. They differ only in what feeds the first
layer.

## What both nets share

- **Views.** One accumulator per side. The board is turned so the side's own pawns move up, and
  mirrored left to right when its own king is on files e to h.
- **King buckets.** 10, by the own king's square after mirroring. Files a to d, from rank 1:
  `0 1 2 3 / 4 4 5 5 / 6 6 7 7 / 6 6 7 7 / 8 8 9 9`, and `8 8 9 9` for ranks 6 to 8.
- **First layer output.** 1,024 values per side, clamped to [0, 1]. Value i is multiplied with
  value i + 512, which gives 512 products per side. Side to move first, then the other side:
  1,024 inputs to the next layer.
- **Layer stacks.** 8 stacks chosen by `(piece count - 1) / 4`. Each is 1024 -> 16 -> 32 -> 1,
  with a clamp to [0, 1] after the first two layers.
- **PSQT shortcut.** 8 values per piece input (one per stack):
  `output += (psqt_stm - psqt_ntm) / 2`.
- **Output.** A logit; centipawns = 400 x logit.
- **Integer arithmetic in the engine.**

| Part | Type | Scale |
|---|---|---|
| First-layer weights and sums | int16 | 255 |
| Pair product | `(a * b) >> 9`, 0 to 127 | 127 |
| Stack weights (all three layers) | int8 | 64 |
| Stack layer outputs | `>> 6`, clamped to 0..127 | 127 |
| PSQT | int32 | 400 x 64 |

- **Training recipe.**
  - Loss: squared error of `sigmoid(output)` against `0.75 x (Q + 1) / 2 + 0.25 x game result`.
  - Optimiser: AdamW, batch 16,384, cosine learning rate from 0.001 to 0.001 x 0.3^5.
  - One superbatch is 6,104 batches (100 million positions).
  - Filter: no positions in check, no captures, en passant or promotions as the played move.
  - Weight limits: +-1.98 everywhere (first layer +-0.99 per table, +-1.98 after folding the
    shared table in).
  - No quantisation in the training loop.
- **Data.** Lc0 test80 games relabelled with a large Lc0 net (score = Q x 32000), the public
  binpacks `xushawn/train-binpacks-bt6` and `xushawn/test80-bt4-relabel`.

## Net 1: "run-1" (net file bullet1)

A standard king-bucketed design.

- **Inputs:** 10 buckets x 2 colours x 6 piece types x 64 squares = 7,680 per side. A shared
  768-row table is trained alongside and folded into the buckets at export.
- **First layer:** 7,680 -> 1,024 per side, updated incrementally.
- **Size:** 8.06 million parameters, 16.1 MB.
- **Training:** 400 superbatches (40 billion positions drawn) from four BT6 files, Oct 2023 to
  Jan 2024.

## Net 2: "Quad-4b" (net Q1)

The 1,024 first-layer values per side are split into a trunk and four bands.

- **Trunk, 768 values:** exactly run-1's first layer, only narrower. 7,680 king-bucketed piece
  inputs, updated incrementally. The PSQT comes from these inputs only.
- **Four bands, 64 values each:** one per board quadrant (files a-d / e-h times ranks 1-4 / 5-8,
  in the view's frame). A band is fed only by inputs that belong to its own quadrant. All four
  bands share one weight table of 17,184 rows x 64 int8 weights (limit +-127/255); each band has
  its own biases.
- **Pairing:** trunk value i with trunk value i + 384; inside each band, value k with value
  k + 32. So 384 + 4 x 32 = 512 products per side, as in run-1.

Band inputs (not king-bucketed; colour means own side or other side):

| Group | Count | One input per |
|---|---|---|
| Piece | 768 | piece: colour x type x square (pawns and kings included) |
| Pawn structure | 672 | pawn and role it holds: colour x square x 7 roles (supported, rammed, lever, passed, isolated, backward, doubled) |
| Pawn space | 192 | square attacked by pawns: square x (own only, enemy only, both) |
| Piece freedom | 192 | knight, bishop, rook or queen: kind x colour x quadrant x 6 count buckets. The count is the squares it attacks inside its own quadrant that hold no own piece and are not attacked by an enemy pawn of that quadrant (buckets 0, 1, 2, 3-4, 5-7, 8+) |
| Piece-pawn pair | 15,360 | non-pawn piece together with each pawn in the same quadrant: quadrant x 5 kinds x piece colour x pawn colour x 16 piece cells x 12 pawn cells |

- **How the engine computes the bands.** Not incrementally. Every band input depends either on
  the pawns alone or on the contents of one quadrant, so the band sums come from two caches: one
  keyed by the pawn structure, one per quadrant keyed by that quadrant's contents.
- **Size:** 7.20 million parameters, 13.3 MB.
- **Training:** 800 superbatches (80 billion positions drawn) from eleven files, seven BT6
  (Aug 2023 to Feb 2024) and four BT4 (Mar to Jun 2024): about 38.6 billion positions, roughly
  23 to 24 billion after the filter (estimate).
- **Predecessor, "Quad-4" (net file quad4a).** The same idea, but the piece inputs to the bands
  were king-bucketed (24,096 band rows), every band input had PSQT values, and the freedom count
  covered the whole board. Trained like
  bullet1 (400 superbatches, the same four files). Quad-4b is its faster form.

## Results so far

Matches: 8+0.08, 1 thread, 16 MB hash, 8-move book, the same engine version on both sides.

| Match | Result | Games |
|---|---|---|
| quad4a against bullet1, equal time | -11.1 +/- 5.5 Elo | 2,372 |
| quad4a against bullet1, equal nodes | +3.8 +/- 11.5 Elo | 1,000 |
| Q1 against quad4a, equal time | +16.0 +/- 6.1 Elo | 1,872 |
| Q1 against bullet1, equal time (running when this was written) | +3.7 +/- 8.0 Elo | 1,120 |
| bullet1 against Reckless 0.9.0 (older search version) | -85 +/- 16 Elo | 400 |
| bullet1 against Stockfish 19 (older search version) | -120 +/- 18 Elo | 400 |

Speed, nodes per second relative to run-1: Quad-4 80%, Quad-4b 93%.

Training loss of each net's integer evaluation on the same 100,000 positions per file (paired
95% intervals about +-0.0001):

| Positions from | bullet1 | quad4a | Q1 |
|---|---|---|---|
| BT6 Nov 2023 (all three nets trained on it) | 0.012377 | 0.012199 | 0.012257 |
| BT6 Aug 2023 (new to bullet1 and quad4a) | 0.013908 | 0.013528 | 0.013421 |
| BT4 Apr 2024 (new to bullet1 and quad4a) | 0.011442 | 0.011273 | 0.011044 |

Integer conversion of Q1, on 200,000 other training positions: the float net has loss
0.011319, the integer net 0.011547. Rounding the 1024 -> 16 weights to steps of 1/64 is the
largest part. A conversion that rounds with error feedback from position statistics brings it to
0.011402; its match is still to be played.

## What we read from this

- The three nets differ by only 1% to 5% in loss. The extra inputs help a little; about three
  times the data and twice the training length helped little more.
- Quad-4b's gain over Quad-4 at equal time is about what its speed alone would explain.
- The gap to Reckless and Stockfish is far larger than anything these changes move.

## Questions

1. For a first layer of this size (1,024 per side, about 1.1 million nodes per second on one
   thread), is 23 to 24 billion filtered relabelled Lc0 positions already more than it can use?
   What would you change first: the data, the filter, or the result weight (fixed at 0.25)?
2. Is the 1024 -> 16 layer with int8 weights at scale 64 a known weak point? How do you keep the
   integer net close to the float net: limits, a different scale, or the rounding in the
   training loop?
3. Where would you spend parameters at this speed: a wider first layer, more king buckets,
   threat inputs, or wider stack layers? Is the quadrant split a dead end in your experience?
4. Is there something in the training recipe above that you would call plainly wrong?
