<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Match scripts

Shell and PowerShell scripts launch fastchess (CPU only) for strength and
robustness testing. The shell scripts need only bash, coreutils and fastchess;
the `.ps1` versions run on Windows PowerShell 5.1.

| Script | Purpose |
| --- | --- |
| `sprt.sh` | SPRT of a new engine build against a base build |
| `gauntlet.sh` | 1,000-game self-play test for crashes, illegal moves and time losses |
| `sprt.ps1` | PowerShell version of `sprt.sh` (parameters instead of arguments) |
| `gauntlet.ps1` | PowerShell version of `gauntlet.sh` |
| `smp_scaling.ps1` | bench nodes/second and speed-up for 1, 2, 4, 8 threads; optional N-threads-vs-1 match |
| `pgo-build.sh` | release build with GCC or Clang: Quad-4b, LTO, PGO, constant search parameters |
| `release-build.ps1` | release build with cl.exe or clang-cl: Quad-4b, LTO, PGO, constant search parameters |
| `spsa/search_first.csv` | first parameter set for the SPSA tuner (see `docs/TUNING.md`) |
| `spsa/spsa_example.cfg` | example `minimice_spsa` configuration |

## Installing fastchess

fastchess is a separate, public project and is not part of this repository.
Two ways to get it:

1. Build it from its public source (needs a C++ compiler and make):
   clone the fastchess repository, run `make -j2` in it, and copy the
   resulting `fastchess` binary somewhere on `PATH`.
2. Download a release binary from the fastchess releases page and mark it
   executable.

Either way, point the scripts at it with `FASTCHESS=/path/to/fastchess` or put
it on `PATH`. Record the fastchess version (`fastchess --version`) with every
result.

## Opening book

An opening book is required; the scripts stop if it is missing. The format is
taken from the file extension:

- `.epd`: one position per line (a FEN with optional operations). Preferred.
- `.pgn`: short opening lines.

The book should be balanced (positions close to equal, as judged by a strong
engine) so that results are not driven by the openings. Pass the path as the
last argument or set `MM_BOOK`. Openings are taken in random order with a fixed
seed (`MM_SEED`, default 20261128), and every opening is played twice with
colours reversed.

## sprt.sh

```
scripts/sprt.sh <new-engine> <base-engine> <tc> <elo0> <elo1> [concurrency] [book]
```

Settings fixed by the script: alpha = beta = 0.05, `Threads=1` for both
engines, `Hash` from `MM_HASH` (default 16 MB), adjudication off, recover off.
Output goes to `runs/<date>_<new>_vs_<base>/` (override the parent with
`MM_RUNS`): `games.pgn`, `fastchess.log`, `output.txt`, and `command.txt`
holding the exact command, which is also printed before the run. Record that
command with the result.

The script refuses to start if `nproc - concurrency` is below 2, so that two
CPU threads stay idle for the rest of the system.

### SPRT bounds used by the project

- Changes that should gain strength: `elo0 = 0`, `elo1 = 5`.
- Simplifications (removing code or a feature at no cost): `elo0 = -5`,
  `elo1 = 0`.

Examples:

```
scripts/sprt.sh build/minimice build-base/minimice 10+0.1 0 5 6 books/balanced.epd
scripts/sprt.sh build/minimice build-base/minimice 10+0.1 -5 0 6 books/balanced.epd
```

## gauntlet.sh

```
scripts/gauntlet.sh <engine> <tc> [concurrency] [book] [games]
```

Plays the engine against itself (two fastchess entries of the same binary,
`Threads=1`) for `games` games (default 1000). It prints counts of finished
games, results, crashes, illegal moves and time losses, and exits non-zero if
any crash, illegal move or time loss occurs, if any game has no result, or if
the number of finished games differs from the number requested.

## fastchess syntax

The scripts use the syntax verified against fastchess 1.8.2:
`-engine cmd= name= option.Name=`, `-each tc= option.Hash= option.Threads=`,
`-openings file= format= order=random`, `-srand`, `-games 2 -repeat`,
`-rounds`, `-concurrency`, `-sprt elo0= elo1= alpha= beta= model=normalized`
and `-pgnout file=`. Other versions may differ; run `fastchess --help`.
`MM_NET` (shell) or `-Net` (PowerShell) passes a net as `EvalFile`.

`gauntlet.sh` and `gauntlet.ps1` find problems by a heuristic: they search
the PGN and the console output case-insensitively for "disconnect", "crash",
"illegal", "loses on time" and "timeout". Normal game endings ("White mates",
"Draw by 3-fold repetition", "Draw by insufficient mating material") do not
match. The heuristic has not been checked against a deliberately broken
engine; do that before relying on the gate.
