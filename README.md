# MiniMice

MiniMice is a CPU-only UCI chess engine written in C++20: an alpha-beta search with principal
variation search and an NNUE evaluation. It uses no GPU when it plays.

This is an early public snapshot (version 0.1.0). It is an experiment in net design more than a
finished engine.

## Nets

Three net architectures can be built. They share everything after the first layer.

| Build | CMake switches | Net |
|---|---|---|
| Quad-4b | default | **Q1**, the released net |
| Quad-4 | `-DMINIMICE_NET_QUAD4=1 -DMINIMICE_NET_QUAD4B=0` | `quad4a` (comparison net, not published) |
| run-1 (768x10hm -> 1024, pairwise, 8 stacks of 16-32-1, PSQT) | `-DMINIMICE_NET_QUAD4B=0` | `bullet1` (comparison net, not published) |

**Q1** is the first released net of the Quad architecture (file `Q1.mmnnue`, published with the
release). The working documents under `docs/` call it `quad4b`.

A net file is loaded with the UCI option `EvalFile`, or embedded at build time with
`-DMINIMICE_EMBED_NET=<file>`. A build refuses a net of another architecture.

`docs/QUAD4B_SPEC.md` and `docs/QUAD4_SPEC.md` define the Quad nets
exactly.

## Strength

Measured at 8+0.08 on one thread unless noted:

- Net Q1 against net `quad4a`, equal time: +16.0 +/- 6.1 Elo (1,872 games).
- Net `quad4a` against net `bullet1`, equal time: -11.1 +/- 5.5 Elo (2,372 games).
- With net `bullet1` and an earlier search version, at 10+0.1: -85 +/- 16 Elo against Reckless
  0.9.0 and -120 +/- 18 Elo against Stockfish 19 (400 games each).

## CPU requirement

MiniMice requires an **x86-64 CPU with x86-64-v3 (AVX2) support** (AVX, AVX2, FMA, BMI1, BMI2,
LZCNT, POPCNT, MOVBE, F16C, and OS YMM state support). Startup detects CPU features before any
AVX2 code runs and fails loudly with `info string CRITICAL ERROR startup: ...` on unsupported
hardware. AVX-512 kernels are used when the CPU has them.

## Building and testing

Configure, build, and test with CMake (C++20). The default build is the one for net Q1:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows with Visual Studio:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Release engines (Quad-4b net, link-time and profile-guided optimisation, constant search
parameters) are built by `scripts/release-build.ps1` (cl.exe or clang-cl) and
`scripts/pgo-build.sh` (GCC or Clang); both take the net used for the profiling bench and an
output directory.

Other build options: `MINIMICE_TUNING` exposes every search parameter as a UCI option,
`MINIMICE_ATTACKS_PEXT=OFF` uses magic multiplication for slider attacks (for CPUs with slow
PEXT), `MINIMICE_BUILD_TESTS=OFF` skips the tests.

## Using it

MiniMice speaks UCI. Options: `Hash`, `Threads`, `Move Overhead`, `MultiPV`, `Ponder`,
`UCI_Chess960`, `UCI_ShowWDL`, `NormalizeEval`, `Large Pages`, `EvalFile`, `Clear Hash`.

Extra commands: `bench [depth]` (a fixed set of positions; prints nodes and speed), `eval`
(static evaluation of the current position), `perft <depth>`.

## Training

The bullet programs that trained the nets, with the checking and conversion tools and a guide
from data to net file, are in the companion repository `MiniMice-Training`. The net importers
(`minimice_bullet_import*`) and the data tools (`minimice_binpack_interleave`,
`minimice_binpack_stats`) are built here.

## Documents

`docs/` holds the technical specifications and tuning documentation:

- `docs/NET_ARCHITECTURES.md` — overview of the net architectures
- `docs/NET_LAYOUTS.md` — binary net file layouts
- `docs/QUAD4B_SPEC.md` — Quad-4b (Q1) engine specification
- `docs/QUAD4_SPEC.md` — Quad-4 engine specification
- `docs/NET_V2.md` — threat and pawn-pair feature specifications
- `docs/TUNING.md` — SPSA search tuning guide

## Credits

MiniMice is written and maintained by `NoHashJustDash`, including the C++ engine code, the
Quad-4 / Q1 NNUE architecture design, experimentation, and tuning, with AI tools (Claude and
Gemini) used as coding assistants during development.

The search takes strong inspiration from Reckless 0.9.0 (including several tuned search
parameters) and incorporates ideas from Stockfish 19; all code is written in C++20 without
copying source text.

| Project | Licence | What MiniMice owes it |
|---|---|---|
| [Reckless](https://github.com/codedeliveryservice/Reckless) 0.9.0 | AGPL-3.0 | the search design and many tuned constants |
| [Stockfish](https://github.com/official-stockfish/Stockfish) 19 | GPL-3.0 | further search and history ideas; the binpack training-data format (from its format document) |
| [bullet](https://github.com/jw1912/bullet) | MIT | the trainer used for every released net |
| Leela Chess Zero | ODbL (data) | the test80 training games |
| `xushawn/train-binpacks-bt6`, `xushawn/test80-bt4-relabel` (Hugging Face) | ODbL | the relabelled binpacks the nets were trained on |
| [fastchess](https://github.com/Disservin/fastchess) | MIT | used for match testing and SPRTs |
| Chessprogramming wiki | | descriptions of the standard techniques |

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
