#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Builds the release engine with GCC or Clang: the Quad-4b net architecture with link-time
# optimisation, profile-guided optimisation and constant search parameters. Three steps in one
# build directory: an instrumented build, a training run of the bench, the optimised build.
# Fails if the bench node counts of the two builds differ (the optimisations must not change the
# search). Prints the SHA-256 and the bench line of the result.
#
# Usage: pgo-build.sh <out-dir> <net-file> [gcc|clang]
#   out-dir   created if missing. The build tree is <out-dir>/build, the profile
#             <out-dir>/pgo-profile; the engine is copied to <out-dir>/minimice and the
#             instrumented one to <out-dir>/minimice-pgo-generate
#   net-file  trained Quad-4b .mmnnue network used for the training run and both bench runs
#   compiler  gcc (gcc/g++) or clang (clang/clang++); without it CC and CXX choose, or CMake
#
# Environment:
#   CC, CXX       compilers, when the compiler argument is not given (both GCC or both Clang)
#   MM_JOBS       parallel build jobs (default: all CPUs)
#   MM_CMAKE_ARGS extra arguments for both cmake configure steps (e.g. -DMINIMICE_EMBED_NET=...)
#
# Both builds use the same build directory: GCC names its profile files after the object file
# paths, so the optimised build must compile the same object paths as the instrumented one.
set -euo pipefail

die() {
    echo "pgo-build.sh: error: $*" >&2
    exit 1
}

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    die "usage: pgo-build.sh <out-dir> <net-file> [gcc|clang]"
fi

case "${3:-}" in
    "") ;;
    gcc) export CC=gcc CXX=g++ ;;
    clang) export CC=clang CXX=clang++ ;;
    *) die "compiler must be gcc or clang (got $3)" ;;
esac

command -v cmake >/dev/null 2>&1 || die "cmake not found"

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$1"
out_dir=$(cd "$1" && pwd)
build_dir="$out_dir/build"
[ -f "$2" ] || die "net file not found: $2"
net_file=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
profile_dir="$out_dir/pgo-profile"
jobs=${MM_JOBS:-$(nproc)}

# shellcheck disable=SC2206 # intentional word splitting of the extra arguments
extra_args=(${MM_CMAKE_ARGS:-})

configure() {
    cmake -S "$source_dir" -B "$build_dir" \
        -DCMAKE_BUILD_TYPE=Release \
        -DMINIMICE_NET_QUAD4=0 \
        -DMINIMICE_NET_QUAD4B=1 \
        -DMINIMICE_LTO=ON \
        -DMINIMICE_CONST_PARAMS=ON \
        -DMINIMICE_TUNING=OFF \
        -DMINIMICE_SEARCH_STATS=OFF \
        -DMINIMICE_PGO_DIR="$profile_dir" \
        -DMINIMICE_BUILD_TESTS=OFF \
        -DMINIMICE_ENABLE_CUDA=OFF \
        "${extra_args[@]}" \
        "$@"
}

build() {
    cmake --build "$build_dir" --target minimice --parallel "$jobs" "$@"
}

# The bench prints "Nodes searched: <n>"; the network is loaded the way a GUI would load it.
run_bench() {
    local engine=$1 out
    out=$("$engine" "setoption name EvalFile value $net_file" bench)
    printf "%s\n" "$out" >&2
    local nodes
    nodes=$(printf "%s\n" "$out" | sed -n "s/^Nodes searched: \([0-9][0-9]*\)\$/\1/p" | tail -n 1)
    [ -n "$nodes" ] || die "no \"Nodes searched\" line in the bench output of $engine"
    echo "$nodes"
}

echo "== Step 1/3: instrumented build =="
rm -rf "$profile_dir"
mkdir -p "$profile_dir"
configure -DMINIMICE_PGO=GENERATE
build --clean-first

compiler_id=$(sed -n "s/^set(CMAKE_CXX_COMPILER_ID \"\(.*\)\")\$/\1/p" "$build_dir"/CMakeFiles/*/CMakeCXXCompiler.cmake | head -n 1)
[ -n "$compiler_id" ] || die "cannot determine the C++ compiler id from the CMake configuration"

generate_engine="$out_dir/minimice-pgo-generate"
cp "$build_dir/minimice" "$generate_engine"

echo "== Step 2/3: training run (bench) =="
case "$compiler_id" in
    GNU)
        generate_nodes=$(run_bench "$generate_engine")
        ls "$profile_dir"/*.gcda >/dev/null 2>&1 || die "the training run wrote no .gcda files to $profile_dir"
        ;;
    *Clang)
        command -v llvm-profdata >/dev/null 2>&1 || die "llvm-profdata not found (needed to merge the Clang profile)"
        generate_nodes=$(LLVM_PROFILE_FILE="$profile_dir/minimice-%p.profraw" run_bench "$generate_engine")
        ls "$profile_dir"/*.profraw >/dev/null 2>&1 || die "the training run wrote no .profraw files to $profile_dir"
        llvm-profdata merge -output="$profile_dir/minimice.profdata" "$profile_dir"/*.profraw
        ;;
    *)
        die "unsupported compiler $compiler_id (GCC and Clang only)"
        ;;
esac

echo "== Step 3/3: optimised build =="
configure -DMINIMICE_PGO=USE
build --clean-first

use_nodes=$(run_bench "$build_dir/minimice")

echo "bench nodes, instrumented build: $generate_nodes"
echo "bench nodes, optimised build:    $use_nodes"
if [ "$generate_nodes" != "$use_nodes" ]; then
    die "bench node counts differ"
fi

cp "$build_dir/minimice" "$out_dir/minimice"
echo "engine:  $out_dir/minimice"
echo "sha256:  $(sha256sum "$out_dir/minimice" | cut -d ' ' -f 1)"
echo "bench:   Nodes searched: $use_nodes"
