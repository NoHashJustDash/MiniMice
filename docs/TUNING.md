<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Tuning search parameters with SPSA

Every search constant lives in `src/search/params.h`. The SPSA tuner
(`minimice_spsa`) plays fastchess matches between two copies of the engine
whose parameters differ slightly, and moves the parameters toward the better
copy. Technique: simultaneous perturbation stochastic approximation (Spall,
1992 and 1998).

## 1. Build

Tuning needs an engine that exposes every search parameter as a UCI option:

```
cmake -S . -B build-tuning -DCMAKE_BUILD_TYPE=Release -DMINIMICE_TUNING=ON
cmake --build build-tuning --target minimice minimice_spsa -j2
```

Use a Release build of the same compiler and flags as the build you intend to
ship. A tuning build is for tuning only; do not ship it.

You also need fastchess, an opening book and a net (see `scripts/README.md`).

## 2. Configure

Copy `scripts/spsa/spsa_example.cfg` somewhere outside the repository and fill
in the placeholders. The parameter list is `scripts/spsa/search_first.csv`:
one line per parameter, `name, int|float, start, min, max, c_end, r_end`. Edit
a copy to add or remove parameters. Recommended starting values: `tc = 8+0.08`,
`hash = 16`, `threads = 1`, `pairs_per_iteration = 16`, `iterations = 2000`.
Set `concurrency` so that at least two CPU threads stay free.

## 3. Run

```
build-tuning/minimice_spsa <config-file>
```

Each iteration plays `2 * pairs_per_iteration` games between a "plus" engine
and a "minus" engine, then updates all parameters from the result. The state
file is written after every iteration.

## 4. Resume

Run the same command again with the same `state_file`. The tuner reads the
iteration number, the seed and the current parameter values from it and
continues. Do not change `params_file`, `iterations`, `alpha`, `gamma` or
`a_ratio` between runs of one tuning session: the state file only holds the
values, and the schedule depends on those settings. A state file whose
parameter names do not match the parameter file is rejected.

## 5. Apply the result

1. Take the final values from the log (or from the state file).
2. Copy them into the defaults in `src/search/params.h` (the second column of
   each `X(...)` entry). Round integers.
3. Build the tuned engine with the normal (non-tuning) configuration and run
   `bench`; the node count will change.
4. Run an SPRT of the tuned build against the previous build with
   `scripts/sprt.sh` or `scripts/sprt.ps1`, at a longer time control than the
   tuning used (for example 10+0.1 or 30+0.3), with bounds 0 and 5. Only a
   passing SPRT justifies committing the new defaults.
5. Record the commands, the tuner log and the SPRT result.

A tuning run can overfit the short time control or the book. Repeat the SPRT
with a different book or time control before relying on the gain.

## 6. Reading `minimice_pgn_stats`

`minimice_pgn_stats` reads a fastchess PGN (with move comments) and prints
one fact per line:

- games and mean length in plies;
- per engine: number of moves, mean search depth, mean time per move, mean
  clock use per game, wins, losses, draws (book moves are excluded from depth
  and time);
- the eval comparison for the focus engine: the median ratio between the
  focus engine's evaluation of its move and the opponent's evaluation of the
  reply (both in the focus engine's view), the number of samples, and the
  median focus eval for each bucket of the opponent's eval. A ratio far above
  1 means the focus engine is more optimistic than its opponents;
- decisive games: games the focus engine did not win, the median ply at which
  the opponent's own eval first reached +1.5, and the focus engine's median
  eval at that moment. An eval that is still high there means the focus
  engine did not see the loss coming;
- game-end reasons, most frequent first.

Compare the report of the new build against the old build on the same book.

## 7. Testing a switch

A switch is a search parameter `X(name, 0, 0, 1)` in `src/search/params.h`, 0 (off) by default.
With every switch at 0 the search, the node counts and `bench` are unchanged. In a
`MINIMICE_TUNING` build every switch is a UCI option, so one binary tests it against itself:

```
.\scripts\sprt.ps1 -Fastchess <fastchess.exe> -NewEngine <tuning-build.exe> -BaseEngine <tuning-build.exe> `
    -NewNet <net> -BaseNet <net> -NewOptions <switch>=1 -Book <book.pgn> -Tc 8+0.08 -Concurrency 12
```

The switch `use_small_net` also needs `EvalFileSmall` (pass `EvalFileSmall=<file.mmsmall>` in
`-NewOptions`; see `docs/NET_V2.md`).

A switch passes when its SPRT accepts H1. Set the default of a passing switch to 1 in
`src/search/params.h` only after the result is recorded with the commands and output. Test a
failing switch again only with a changed parameter, not with the same settings. Tune the numeric
parameters of a feature only after its switch passed, and with the switch on (`fixed_options` of
the tuner configuration): a parameter of a switched-off feature has no effect, so the tuner would
only see noise.
