#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# SPRT strength test of a new engine against a base engine, using fastchess.
#
# Usage: sprt.sh <new-engine> <base-engine> <tc> <elo0> <elo1> [concurrency] [book]
#   tc           fastchess time control, e.g. 10+0.1 or 60+0.6
#   elo0, elo1   SPRT bounds, e.g. 0 5 for a gain, -5 0 for a simplification
#   concurrency  parallel games (default 1); must leave at least two CPU threads idle
#   book         opening book (.epd or .pgn); default is the MM_BOOK variable
#
# Environment:
#   MM_NET    net file passed as EvalFile to both engines (default: none)
#   MM_HASH   hash size in MB for both engines (default 16)
#   MM_SEED   random seed for the opening order (default 20261128)
#   MM_RUNS   directory that receives the run directories (default ./runs)
#   FASTCHESS path of the fastchess binary (default: fastchess from PATH)
set -euo pipefail

die() {
    echo "sprt.sh: error: $*" >&2
    exit 1
}

if [ "$#" -lt 5 ] || [ "$#" -gt 7 ]; then
    die "usage: sprt.sh <new-engine> <base-engine> <tc> <elo0> <elo1> [concurrency] [book]"
fi

new_engine=$1
base_engine=$2
tc=$3
elo0=$4
elo1=$5
concurrency=${6:-1}
book=${7:-${MM_BOOK:-}}

net=${MM_NET:-}
net_opt=()
if [ -n "$net" ]; then
    [ -f "$net" ] || die "net file not found: $net"
    net_opt=("option.EvalFile=$net")
fi
hash_mb=${MM_HASH:-16}
seed=${MM_SEED:-20261128}
runs_dir=${MM_RUNS:-./runs}
fastchess=${FASTCHESS:-fastchess}

[ -f "$new_engine" ] || die "new engine not found: $new_engine"
[ -x "$new_engine" ] || die "new engine is not executable: $new_engine"
[ -f "$base_engine" ] || die "base engine not found: $base_engine"
[ -x "$base_engine" ] || die "base engine is not executable: $base_engine"
command -v "$fastchess" >/dev/null 2>&1 || die "fastchess not found (set FASTCHESS or see scripts/README.md)"

[[ "$elo0" =~ ^-?[0-9]+([.][0-9]+)?$ ]] || die "elo0 is not a number: $elo0"
[[ "$elo1" =~ ^-?[0-9]+([.][0-9]+)?$ ]] || die "elo1 is not a number: $elo1"
[[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || die "concurrency must be a positive integer: $concurrency"
[[ "$hash_mb" =~ ^[1-9][0-9]*$ ]] || die "MM_HASH must be a positive integer: $hash_mb"
[[ "$seed" =~ ^[0-9]+$ ]] || die "MM_SEED must be a non-negative integer: $seed"

[ -n "$book" ] || die "no opening book given (pass it as the 7th argument or set MM_BOOK)"
[ -f "$book" ] || die "opening book not found: $book"
case "$book" in
    *.epd | *.EPD) book_format=epd ;;
    *.pgn | *.PGN) book_format=pgn ;;
    *) die "opening book must end in .epd or .pgn: $book" ;;
esac

cpus=$(nproc)
if [ $((cpus - concurrency)) -lt 2 ]; then
    die "concurrency $concurrency would leave fewer than two of the $cpus CPU threads idle"
fi

new_name=$(basename "$new_engine")
base_name=$(basename "$base_engine")
if [ "$new_name" = "$base_name" ]; then
    new_name="${new_name}-new"
    base_name="${base_name}-base"
fi

stamp=$(date +%Y%m%d-%H%M%S)
run_dir="$runs_dir/${stamp}_${new_name}_vs_${base_name}"
mkdir -p "$run_dir"

# Rounds is an upper limit only; the SPRT stops the match when it reaches a
# decision. Each round plays two games from the same opening with colours
# reversed (-games 2 -repeat).
cmd=(
    "$fastchess"
    -engine "cmd=$new_engine" "name=$new_name" "${net_opt[@]}"
    -engine "cmd=$base_engine" "name=$base_name" "${net_opt[@]}"
    -each "tc=$tc" "option.Hash=$hash_mb" "option.Threads=1"
    -openings "file=$book" "format=$book_format" "order=random"
    -srand "$seed"
    -games 2 -repeat
    -rounds 100000
    -concurrency "$concurrency"
    -sprt "elo0=$elo0" "elo1=$elo1" "alpha=0.05" "beta=0.05" "model=normalized"
    -pgnout "file=$run_dir/games.pgn"
)

# Adjudication (-resign, -draw, -maxmoves) and -recover are deliberately not
# passed: they are off by default, and the test must see every game to the end.

printf '%q ' "${cmd[@]}" | sed 's/ $//' >"$run_dir/command.txt"
echo >>"$run_dir/command.txt"

echo "Run directory: $run_dir"
echo "Command (record this with the result):"
cat "$run_dir/command.txt"

"${cmd[@]}" 2>&1 | tee "$run_dir/output.txt"
