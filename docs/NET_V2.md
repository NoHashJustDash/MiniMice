<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Net v2: compile-time options, threat features, router, training stages

The v1 net (HalfKA-style, 1024-wide feature transformer, 8 stacks chosen by piece
count) is the default. Net v2 adds four optional parts. Every option is chosen at
build time, and the defaults reproduce the v1 architecture and file format exactly.

## 1. Compile-time options

CMake cache variables:

| Variable | Values | Default | Meaning |
| --- | --- | --- | --- |
| `MINIMICE_NET_FT_DIM` | `1024`, `1536`, `2048` | `1024` | width of the feature transformer |
| `MINIMICE_NET_THREATS` | `0`, `1` | `0` | add the threat input features (section 2) |
| `MINIMICE_NET_ROUTER` | `0`, `1` | `0` | choose the stack with the learned router (section 3) |

```
cmake -S . -B build-v2 -DCMAKE_BUILD_TYPE=Release \
    -DMINIMICE_NET_FT_DIM=1536 -DMINIMICE_NET_THREATS=1 -DMINIMICE_NET_ROUTER=1
cmake --build build-v2 -j2
```

The engine and the trainer must be built with the same values. A net is only
valid for the architecture it was trained with.

File format:

- With all three options at their defaults a net is written as format version 1,
  byte for byte as before, and every existing net file still loads.
- With any other value a net is written as format version 2. Version 2 has an
  architecture block in the header that records the feature transformer width,
  whether threat features are present and whether the router is present.
- A binary refuses a net whose architecture block differs from its own, with an
  error that names both architectures. A version 1 net loads only in a default build.

## 2. Threat input features

Threat features tell the net which pieces attack which. For every piece A on the
board (any colour, kings included) and every square attacked by A that holds a
piece V (any colour, kings included, defended own pieces count) there is one
feature:

```
index = (attacker_slot * 12 + victim_slot) * 64 + oriented_victim_square
```

- `slot` is 0..5 for the own pawn, knight, bishop, rook, queen, king and 6..11 for
  the same pieces of the opponent, both seen from the perspective being computed.
- `oriented_victim_square` is `orient_square(perspective, square)`, then mirrored
  horizontally (`^ 7`) when `king_needs_mirror(perspective, own king square)`,
  exactly like the existing piece features (`src/nnue/architecture.h`).
- Attacks: pawns hit their two capture squares, knights and kings their usual
  squares, sliders use the full occupancy and stop at the first blocker (no x-rays).
- There are `kNumThreatFeatures = 12 * 12 * 64 = 9216` indices. A position has at
  most `kMaxThreatFeatures = 256` active features per perspective. The lists are
  sorted but not unique: two identical attackers of one victim (for example two
  rooks of one colour on one file hitting the same piece from either side) give the
  same index twice, and that weight row is added twice. A move is applied as a
  multiset difference of the before and after lists (`diff_threat_features` gives
  the added and removed features).
- The engine keeps the threat part in its own accumulator. At evaluation it is
  built from the nearest ancestor whose threat accumulator is computed, by
  diffing the two lists, or from scratch. This is not optimised yet: in a test
  build the threat inputs ran at about 0.34 times the speed of the default build.

The threat features feed the same feature transformer through their own weight
rows. The code is in `src/nnue/threat_features.h`; `tests/nnue_threat_features_test.cpp`
checks the ordering, the colour symmetry, the diff and a hand-computed index.

## 3. Mixture-of-experts router

With `MINIMICE_NET_ROUTER=1` the 8 output stacks are experts and a small router
picks one of them instead of the piece count.

- Inference: the router is an int8 linear layer over the same activation bytes as
  the first stack layer. It gives one logit per expert, and the expert with the
  highest logit is used (top-1, ties to the lowest index). Only that expert runs.
  The code is in `src/nnue/router.h`; the AVX2 path gives the same result as scalar.
- Training: the routing is a softmax over the logits with a temperature that is
  annealed from `router_temp_start` to `router_temp_end`, so training starts with a
  soft mixture and ends close to the hard top-1 choice. A load-balancing
  auxiliary loss, weighted by `router_aux_weight`, keeps the experts from
  collapsing onto one.
- Trainer keys: `router_aux_weight` (default 0.01), `router_temp_start` (1.0),
  `router_temp_end` (0.1). The temperature is annealed over the whole run.
- Export check: the integer router of the engine can pick a different expert than
  the float router of the trainer when two logits are almost equal. The export
  check measures the evaluation error with the engine's expert on both sides,
  counts these flips (`router_flips` in the "Export verified" line), and fails the
  export when more than 5% of the checked positions flip.
- Decision rule (design): the router must beat the fixed piece-count baseline by
  SPRT within three tries, or the baseline ships.

## 4. Training stages and data mixing

The trainer can run up to four stages, each with its own learning rate and data.

Sources:

- `train_sources = "path:weight; path:weight"` lists the data files with a mixing
  weight each (weights > 0). A path ends in `.binpack` or `.mmdata`. Every batch
  holds positions of each source in proportion to its weight.
- With `train_sources`, a validation file (`validation_file` or `val_data`) is
  required.
- `stageN_sources` (N = 1..4) overrides `train_sources` for stage N, in the same
  format.

Stages:

- `stage1_steps` .. `stage4_steps` give the number of steps of each stage (> 0).
  Stages are numbered without gaps: the first missing `stageN_steps` ends the
  list, and a later stage that is configured anyway is an error. Without any
  stage keys the run is one stage with the global `lr`, `lr_min` and steps.
- `stageN_lr` is the learning rate at the start of stage N and `stageN_lr_min` the
  rate at its end (cosine decay over the stage; the defaults are the global `lr`
  and `lr_min`). The warm-up runs only in stage 1.

Example (a long stage on the main data, a shorter one on a mix):

```
train_sources = <data-dir>/a.q.binpack:1; <data-dir>/b.q.binpack:1
stage1_steps = 40000
stage1_lr = 0.001
stage1_lr_min = 0.0002
stage2_steps = 10000
stage2_lr = 0.0002
stage2_lr_min = 0.00002
stage2_sources = <data-dir>/a.q.binpack:3; <data-dir>/x.mmdata:1
```

Write full paths of your own machine in place of `<data-dir>` (the trainer does
not expand `~`); none belongs in a file that ships.

## 5. Small net

A second, smaller net can evaluate lopsided positions, where the big net is not
needed.

- Architecture: 768 piece-square inputs (no king buckets), 128 hidden units per
  perspective with clipped ReLU, one output over both perspectives. It has no accumulator and is evaluated from scratch on
  each call. File format `.mmsmall` (magic `MMSMALL1`).
- UCI option `EvalFileSmall` loads the small net. Without it the feature is inert.
- Switch `use_small_net` (default 0) turns it on. Parameter `small_net_threshold`
  (default 7) is the material imbalance in pawns (P=1, N=B=3, R=5, Q=9) from which
  the small net is used.
- The trainer `minimice_train_small` trains the small net. It has its own config
  keys (`train_binpack`, `validation_file`, `output_net`, `steps`, `lr`,
  `min_imbalance` and others; see the top of `src/trainer/train_small_main.cpp`).
  `min_imbalance` keeps only positions with at least that imbalance.
- Test it with `scripts/sprt.ps1 -NewOptions use_small_net=1,EvalFileSmall=<file.mmsmall>`; see
  `docs/TUNING.md` section 7.

## 6. Pawn-pair inputs

Pawn-pair inputs tell the net which pawns stand in a relationship. They are MiniMice's own
design. Build option: `MINIMICE_NET_PAWN_PAIRS=1` (default 0). It can be combined with every
option of section 1.

Inputs:

- A pair is an anchor pawn and a partner pawn at a fixed offset, in the frame of the
  perspective (the same orientation and mirror as the piece inputs). There are 31 offsets
  ("slots") and 48 anchor squares, so `31 * 48 = 1488` inputs. A position has at most 120
  active ones.

  | Slots | Pair | Meaning |
  | --- | --- | --- |
  | 0 | own pawn, own pawn | side by side |
  | 1, 2 | own, own | the anchor supports the partner |
  | 3–7 | own, own | doubled: the partner is 1 to 5 ranks ahead on the file |
  | 8–15 | enemy, enemy | the same eight for the enemy's pawns |
  | 16–30 | own, enemy | an enemy pawn 1 to 5 ranks ahead on the same or the next file |

- `index = slot * 48 + anchor square`. The own–enemy slots cover the ram, the lever and
  every enemy pawn that stops the anchor from being passed. A passed pawn is a pawn with no
  own–enemy pair.
- The slot table is `kPawnPairSlotTable` in `src/nnue/pawn_pair_features.cpp`. The pair set
  is changed there and nowhere else.

The pawn band:

- The pawn-pair rows feed only the first `kPawnBandDim = 256` values of each perspective's
  input layer. Those values also receive the piece inputs.
- The rows are stored full width in the net file, with zeros outside the band. The loader
  refuses a net with a non-zero pawn-pair weight outside the band. Both trainers train the
  rows only inside the band.

In the search:

- The pawn part of a position (the sum of its active rows over the band) is added into the
  band of the accumulator. Each entry of the evaluation stack remembers which pawn part its
  band contains. A child inherits it from its parent.
- At evaluation, if the pawns and the mirror are those of the part in the band, nothing is
  done. Otherwise the band is corrected: the new part is added and the old one removed.
- The new part comes from a per-thread cache (`PawnCache`, 4,096 entries, about 2.6 MB). An
  entry is matched on both pawn bitboards, the perspective and the mirror, exactly, so it
  can never be the part of another structure. On a miss the part is built from the old one
  by adding and removing only the rows of the pairs that changed.
- The cache persists between searches and is cleared when a net is loaded.
- A statistics build (`MINIMICE_SEARCH_STATS=ON`) prints `pawn_cache_probes`,
  `pawn_cache_hits` and `pawn_cache_hit_pct` with `bench`.

File format and trainer:

- A net with pawn pairs is format version 3. Its architecture block is the version 2 block
  plus one field, `pawn_pairs`. Versions 1 and 2 are unchanged.
- In the trainers the threat inputs and the pawn-pair inputs share one list of "extra"
  inputs per position: the threat inputs first, then the pawn-pair inputs. Checkpoints of a
  pawn-pair build are version 3.
