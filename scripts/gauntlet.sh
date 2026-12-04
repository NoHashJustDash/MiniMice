#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Crash, illegal-move and time-loss test: one engine plays a fixed number of
# games against itself with fastchess (the M2 gate is 1,000 games).
#
# Usage: gauntlet.sh <engine> <tc> [concurrency] [book] [games]
#   tc           fastchess time control, e.g. 10+0.1
#   concurrency  parallel games (default 1); must leave at least two CPU threads idle
#   book         opening book (.epd or .pgn); default is the MM_BOOK variable
#   games        number of games, even (default 1000)
#
# Exit status: 0 only if all games finished and no crash, illegal move or time
# loss was found; non-zero otherwise.
#
# Environment: MM_HASH (default 16), MM_SEED (default 20261128), MM_RUNS
# (default ./runs), MM_NET (EvalFile for both engines), FASTCHESS (default: fastchess from PATH).
set -euo pipefail

die() {
    echo "gauntlet.sh: error: $*" >&2
    exit 2
}

if [ "$#" -lt 2 ] || [ "$#" -gt 5 ]; then
    die "usage: gauntlet.sh <engine> <tc> [concurrency] [book] [games]"
fi

engine=$1
tc=$2
concurrency=${3:-1}
book=${4:-${MM_BOOK:-}}
games=${5:-1000}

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

[ -f "$engine" ] || die "engine not found: $engine"
[ -x "$engine" ] || die "engine is not executable: $engine"
command -v "$fastchess" >/dev/null 2>&1 || die "fastchess not found (set FASTCHESS or see scripts/README.md)"

[[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || die "concurrency must be a positive integer: $concurrency"
[[ "$games" =~ ^[1-9][0-9]*$ ]] || die "games must be a positive integer: $games"
[ $((games % 2)) -eq 0 ] || die "games must be even (each opening is played with both colours): $games"
[[ "$hash_mb" =~ ^[1-9][0-9]*$ ]] || die "MM_HASH must be a positive integer: $hash_mb"
[[ "$seed" =~ ^[0-9]+$ ]] || die "MM_SEED must be a non-negative integer: $seed"

[ -n "$book" ] || die "no opening book given (pass it as the 4th argument or set MM_BOOK)"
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

name=$(basename "$engine")
stamp=$(date +%Y%m%d-%H%M%S)
run_dir="$runs_dir/${stamp}_gauntlet_${name}"
mkdir -p "$run_dir"

cmd=(
    "$fastchess"
    -engine "cmd=$engine" "name=${name}-a" "${net_opt[@]}"
    -engine "cmd=$engine" "name=${name}-b" "${net_opt[@]}"
    -each "tc=$tc" "option.Hash=$hash_mb" "option.Threads=1"
    -openings "file=$book" "format=$book_format" "order=random"
    -srand "$seed"
    -games 2 -repeat
    -rounds $((games / 2))
    -concurrency "$concurrency"
    -pgnout "file=$run_dir/games.pgn"
)

printf '%q ' "${cmd[@]}" | sed 's/ $//' >"$run_dir/command.txt"
echo >>"$run_dir/command.txt"

echo "Run directory: $run_dir"
echo "Command (record this with the result):"
cat "$run_dir/command.txt"

# fastchess may exit non-zero on its own when an engine misbehaves; the
# verdict comes from the counts below, so do not stop here.
fastchess_status=0
"${cmd[@]}" 2>&1 | tee "$run_dir/output.txt" || fastchess_status=$?

[ -f "$run_dir/games.pgn" ] || die "fastchess produced no PGN file (exit status $fastchess_status)"

# Counts come from the PGN [Result] tags; crash words are searched in the PGN
# and console output as a heuristic.
finished=$(grep -c '^\[Result "' "$run_dir/games.pgn" || true)
white_wins=$(grep -c '^\[Result "1-0"' "$run_dir/games.pgn" || true)
black_wins=$(grep -c '^\[Result "0-1"' "$run_dir/games.pgn" || true)
draws=$(grep -c '^\[Result "1/2-1/2"' "$run_dir/games.pgn" || true)
unfinished=$(grep -c '^\[Result "\*"' "$run_dir/games.pgn" || true)

crash_re='disconnect|crash'
illegal_re='illegal'
time_re='loses on time|timeout'

count_matches() {
    local pattern=$1
    local tags logs
    # Heuristic: game-end reasons appear in PGN move comments and console output.
    tags=$(grep -ciE "($pattern)" "$run_dir/games.pgn" || true)
    logs=$(grep -ciE "($pattern)" "$run_dir/output.txt" 2>/dev/null || true)
    if [ "$tags" -gt "$logs" ]; then
        echo "$tags"
    else
        echo "$logs"
    fi
}

crashes=$(count_matches "$crash_re")
illegal=$(count_matches "$illegal_re")
timeouts=$(count_matches "$time_re")

echo
echo "Gauntlet summary for $name"
echo "  games requested : $games"
echo "  games finished  : $finished"
echo "  white wins      : $white_wins"
echo "  black wins      : $black_wins"
echo "  draws           : $draws"
echo "  unfinished      : $unfinished"
echo "  crashes         : $crashes"
echo "  illegal moves   : $illegal"
echo "  time losses     : $timeouts"
echo "  fastchess status: $fastchess_status"

failed=0
if [ "$finished" -ne "$games" ]; then
    echo "FAIL: $finished games finished, $games requested" >&2
    failed=1
fi
if [ "$unfinished" -ne 0 ]; then
    echo "FAIL: $unfinished games have no result" >&2
    failed=1
fi
if [ "$crashes" -ne 0 ]; then
    echo "FAIL: $crashes crash or disconnect events" >&2
    failed=1
fi
if [ "$illegal" -ne 0 ]; then
    echo "FAIL: $illegal illegal moves" >&2
    failed=1
fi
if [ "$timeouts" -ne 0 ]; then
    echo "FAIL: $timeouts time losses" >&2
    failed=1
fi
if [ "$fastchess_status" -ne 0 ]; then
    echo "FAIL: fastchess exited with status $fastchess_status" >&2
    failed=1
fi

if [ "$failed" -ne 0 ]; then
    exit 1
fi
echo "PASS"
