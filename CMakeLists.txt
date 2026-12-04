# SPDX-License-Identifier: AGPL-3.0-or-later
cmake_minimum_required(VERSION 3.21)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(MiniMice VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(FATAL_ERROR "MiniMice requires an x86-64 target processor (got '${CMAKE_SYSTEM_PROCESSOR}').")
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    message(FATAL_ERROR "CMAKE_BUILD_TYPE must be set for single-configuration generators (e.g. -DCMAKE_BUILD_TYPE=Release).")
endif()

option(MINIMICE_WERROR "Treat compiler warnings as errors" OFF)
option(MINIMICE_BUILD_TESTS "Build MiniMice unit and integration tests" ON)
option(MINIMICE_ENABLE_CUDA "Build CUDA GPU trainer kernels when nvcc is available" ON)
option(MINIMICE_TUNING "Expose every search parameter as a UCI option (SPSA tuning builds)" OFF)
option(MINIMICE_SEARCH_STATS "Count search events for bench statistics" OFF)
option(MINIMICE_LTO "Link-time optimisation of the AVX2 engine libraries (never the baseline-ISA startup code)" OFF)
set(MINIMICE_PGO "OFF" CACHE STRING "Profile-guided optimisation (GCC, Clang, clang-cl, and cl.exe with MINIMICE_LTO): OFF, GENERATE or USE")
set_property(CACHE MINIMICE_PGO PROPERTY STRINGS OFF GENERATE USE)
set(MINIMICE_PGO_DIR "${CMAKE_BINARY_DIR}/pgo-profile" CACHE PATH "Directory holding the PGO profile (.gcda files, minimice.profdata for Clang, minimice.pgd for cl.exe)")
option(MINIMICE_CONST_PARAMS "Search parameters are compile-time constants (release builds)" OFF)
set(MINIMICE_EMBED_NET "" CACHE FILEPATH "Optional path to a trained .mmnnue file to embed in the binary")
# Constant parameters cannot be set, so they exclude the tuning options and the tests (which set
# parameters).
if(MINIMICE_CONST_PARAMS AND (MINIMICE_TUNING OR MINIMICE_BUILD_TESTS))
    message(FATAL_ERROR "MINIMICE_CONST_PARAMS=ON needs MINIMICE_TUNING=OFF and MINIMICE_BUILD_TESTS=OFF.")
endif()

# Compile-time net architecture (src/nnue/architecture.h). The defaults are the original
# architecture and file format. They are passed to EVERY target (kernel libraries, trainer, tests),
# so a build tree is one architecture; nets of another architecture are rejected at load time.
set(MINIMICE_NET_FT_DIM 1024 CACHE STRING "Feature transformer width per perspective: 1024, 1536 or 2048")
set_property(CACHE MINIMICE_NET_FT_DIM PROPERTY STRINGS 1024 1536 2048)
set(MINIMICE_NET_THREATS 0 CACHE STRING "1 adds threat input features to the net (format version 2)")
set_property(CACHE MINIMICE_NET_THREATS PROPERTY STRINGS 0 1)
set(MINIMICE_NET_ROUTER 0 CACHE STRING "1 selects the output stack with a learned router (format version 2)")
set_property(CACHE MINIMICE_NET_ROUTER PROPERTY STRINGS 0 1)
set(MINIMICE_NET_PAWN_PAIRS 0 CACHE STRING "1 adds pawn-pair input features to the net (format version 3)")
set_property(CACHE MINIMICE_NET_PAWN_PAIRS PROPERTY STRINGS 0 1)
set(MINIMICE_NET_QUAD4 0 CACHE STRING "1 builds the Quad-4 net: four quadrant bands with piece-pawn pair inputs (format version 4); needs MINIMICE_NET_QUAD4B=0. With both at 0 the run-1 architecture is built")
set_property(CACHE MINIMICE_NET_QUAD4 PROPERTY STRINGS 0 1)
# Quad-4b (format version 5) is the default build: it is the architecture of the released net Q1.
# Quad-4: -DMINIMICE_NET_QUAD4=1 -DMINIMICE_NET_QUAD4B=0. run-1: -DMINIMICE_NET_QUAD4B=0.
set(MINIMICE_NET_QUAD4B 1 CACHE STRING "1 (the default) builds the Quad-4b net, the architecture of net Q1: trunk-only piece rows and int8 band rows written at every evaluation (format version 5); needs MINIMICE_NET_QUAD4=0")
set_property(CACHE MINIMICE_NET_QUAD4B PROPERTY STRINGS 0 1)
if(NOT MINIMICE_NET_FT_DIM MATCHES "^(1024|1536|2048)$")
    message(FATAL_ERROR "MINIMICE_NET_FT_DIM must be 1024, 1536 or 2048 (got ${MINIMICE_NET_FT_DIM}).")
endif()
foreach(_mm_opt MINIMICE_NET_THREATS MINIMICE_NET_ROUTER MINIMICE_NET_PAWN_PAIRS MINIMICE_NET_QUAD4 MINIMICE_NET_QUAD4B)
    if(NOT ${_mm_opt} MATCHES "^[01]$")
        message(FATAL_ERROR "${_mm_opt} must be 0 or 1 (got ${${_mm_opt}}).")
    endif()
endforeach()
if(MINIMICE_NET_QUAD4 AND (NOT MINIMICE_NET_FT_DIM EQUAL 1024 OR MINIMICE_NET_THREATS OR MINIMICE_NET_ROUTER OR MINIMICE_NET_PAWN_PAIRS))
    message(FATAL_ERROR "MINIMICE_NET_QUAD4=1 needs MINIMICE_NET_FT_DIM=1024 and MINIMICE_NET_THREATS, MINIMICE_NET_ROUTER and MINIMICE_NET_PAWN_PAIRS at 0.")
endif()
if(MINIMICE_NET_QUAD4B AND (MINIMICE_NET_QUAD4 OR NOT MINIMICE_NET_FT_DIM EQUAL 1024 OR MINIMICE_NET_THREATS OR MINIMICE_NET_ROUTER OR MINIMICE_NET_PAWN_PAIRS))
    message(FATAL_ERROR "MINIMICE_NET_QUAD4B=1 needs MINIMICE_NET_QUAD4=0, MINIMICE_NET_FT_DIM=1024 and MINIMICE_NET_THREATS, MINIMICE_NET_ROUTER and MINIMICE_NET_PAWN_PAIRS at 0.")
endif()
add_compile_definitions(
    MINIMICE_NET_FT_DIM=${MINIMICE_NET_FT_DIM}
    MINIMICE_NET_THREATS=${MINIMICE_NET_THREATS}
    MINIMICE_NET_ROUTER=${MINIMICE_NET_ROUTER}
    MINIMICE_NET_PAWN_PAIRS=${MINIMICE_NET_PAWN_PAIRS}
    MINIMICE_NET_QUAD4=${MINIMICE_NET_QUAD4}
    MINIMICE_NET_QUAD4B=${MINIMICE_NET_QUAD4B}
)

# Slider attack lookup (src/board/attacks.h). Both index functions give the same attack sets, so
# the search is the same; the magic multiply is faster on CPUs whose PEXT is slow microcode.
option(MINIMICE_ATTACKS_PEXT "Slider attacks indexed by PEXT; OFF uses the magic multiply (for CPUs with slow PEXT, such as AMD Zen 1 and Zen 2)" ON)
if(NOT MINIMICE_ATTACKS_PEXT)
    add_compile_definitions(MINIMICE_ATTACKS_PEXT=0)
endif()

include(cmake/MiniMiceFlags.cmake)
include(cmake/MiniMicePgo.cmake)
include(FetchContent)
include(CheckLanguage)

find_package(Threads REQUIRED)

set(MINIMICE_HAS_CUDA OFF)
if(MINIMICE_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        set(MINIMICE_HAS_CUDA ON)
    endif()
endif()

find_package(ZLIB QUIET)
if(NOT ZLIB_FOUND)
    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        zlib
        URL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
        URL_HASH SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23
    )
    FetchContent_MakeAvailable(zlib)
    target_include_directories(zlibstatic INTERFACE "${zlib_SOURCE_DIR}" "${zlib_BINARY_DIR}")
    set_target_properties(zlibstatic PROPERTIES
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}"
    )
    add_library(ZLIB::ZLIB ALIAS zlibstatic)
endif()

if(MINIMICE_EMBED_NET)
    set(MINIMICE_EMBEDDED_NET_CPP "${CMAKE_BINARY_DIR}/generated/embedded_net.cpp")
    add_custom_command(
        OUTPUT "${MINIMICE_EMBEDDED_NET_CPP}"
        COMMAND ${CMAKE_COMMAND}
            -DINPUT_FILE="${MINIMICE_EMBED_NET}"
            -DOUTPUT_FILE="${MINIMICE_EMBEDDED_NET_CPP}"
            -P "${CMAKE_SOURCE_DIR}/cmake/EmbedNet.cmake"
        DEPENDS "${MINIMICE_EMBED_NET}" "${CMAKE_SOURCE_DIR}/cmake/EmbedNet.cmake"
        COMMENT "Embedding NNUE network ${MINIMICE_EMBED_NET}"
    )
else()
    set(MINIMICE_EMBEDDED_NET_CPP "${CMAKE_SOURCE_DIR}/src/nnue/embedded_net.cpp")
endif()

# Compiled without AVX2 flags so startup CPU detection runs safely on any x86-64 CPU.
add_library(minimice_platform STATIC
    src/platform/cpu_features.cpp
)
target_include_directories(minimice_platform PUBLIC src)
minimice_warnings(minimice_platform)
minimice_pgo(minimice_platform)

# Separate ISA translation units for runtime dispatch (each compiled with its own target ISA).
# router.cpp (route_scalar) lives in the scalar kernel library, not minimice_core: the scalar
# kernel set refers to it, and a static library may not depend on a later one in link order.
add_library(minimice_nnue_scalar STATIC src/nnue/kernels_scalar.cpp src/nnue/router.cpp)
target_include_directories(minimice_nnue_scalar PUBLIC src)
minimice_warnings(minimice_nnue_scalar)
minimice_pgo(minimice_nnue_scalar)

add_library(minimice_nnue_avx2 STATIC src/nnue/kernels_avx2.cpp src/nnue/router_avx2.cpp)
target_include_directories(minimice_nnue_avx2 PUBLIC src)
minimice_warnings(minimice_nnue_avx2)
minimice_isa_avx2(minimice_nnue_avx2)
minimice_optimize(minimice_nnue_avx2)
minimice_pgo(minimice_nnue_avx2)

add_library(minimice_nnue_avx512 STATIC src/nnue/kernels_avx512.cpp)
# Every SIMD kernel set uses route_avx2 (router_avx2.cpp, in the AVX2 library).
target_link_libraries(minimice_nnue_avx512 PUBLIC minimice_nnue_avx2)
target_include_directories(minimice_nnue_avx512 PUBLIC src)
minimice_warnings(minimice_nnue_avx512)
minimice_isa_avx512(minimice_nnue_avx512)
minimice_optimize(minimice_nnue_avx512)
minimice_pgo(minimice_nnue_avx512)

add_library(minimice_nnue_avx512vnni STATIC src/nnue/kernels_avx512vnni.cpp)
target_link_libraries(minimice_nnue_avx512vnni PUBLIC minimice_nnue_avx2)
target_include_directories(minimice_nnue_avx512vnni PUBLIC src)
minimice_warnings(minimice_nnue_avx512vnni)
minimice_isa_avx512vnni(minimice_nnue_avx512vnni)
minimice_optimize(minimice_nnue_avx512vnni)
minimice_pgo(minimice_nnue_avx512vnni)

add_library(minimice_core STATIC
    src/board/attacks.cpp
    src/board/fen.cpp
    src/board/movegen.cpp
    src/board/perft.cpp
    src/board/position.cpp
    src/board/see.cpp
    src/board/types.cpp
    src/board/zobrist.cpp
    src/nnue/accumulator.cpp
    src/nnue/evaluator.cpp
    src/nnue/network.cpp
    src/nnue/pawn_cache.cpp
    src/nnue/pawn_pair_features.cpp
    src/nnue/quad4_features.cpp
    src/nnue/quad4_part.cpp
    src/nnue/quad4b_features.cpp
    src/nnue/quad4b_part.cpp
    src/nnue/threat_features.cpp
    src/nnue/small_net.cpp
    src/util/sha256.cpp
    "${MINIMICE_EMBEDDED_NET_CPP}"
)
target_include_directories(minimice_core PUBLIC src)
target_link_libraries(minimice_core PUBLIC
    minimice_platform
    minimice_nnue_scalar
    minimice_nnue_avx2
    minimice_nnue_avx512
    minimice_nnue_avx512vnni
)
minimice_warnings(minimice_core)
minimice_isa_avx2(minimice_core)
minimice_lto(minimice_core)
minimice_lto_consumers(minimice_core)
minimice_optimize(minimice_core)
minimice_pgo(minimice_core)

# The search, the thread pool, the UCI command loop and the engine entry point. Everything here
# runs after the startup CPU check, so it is compiled with the AVX2 flags (never the baseline-ISA
# startup code: that stays in minimice_platform and src/main.cpp). It depends on minimice_core,
# not the other way round, which is why command_loop.cpp and engine_entry.cpp live here.
add_library(minimice_search STATIC
    src/cli/bench.cpp
    src/cli/command_loop.cpp
    src/engine_entry.cpp
    src/platform/large_pages.cpp
    src/search/cuckoo.cpp
    src/search/eval_stack.cpp
    src/search/history.cpp
    src/search/movepick.cpp
    src/search/search.cpp
    src/search/search_main.cpp
    src/search/search_qs.cpp
    src/search/threads.cpp
    src/search/timeman.cpp
    src/search/tt.cpp
    src/search/wdl.cpp
)
target_include_directories(minimice_search PUBLIC src)
target_link_libraries(minimice_search PUBLIC minimice_core Threads::Threads)
if(WIN32)
    # AdjustTokenPrivileges / LookupPrivilegeValue for SeLockMemoryPrivilege (large pages).
    target_link_libraries(minimice_search PUBLIC advapi32)
endif()
if(MINIMICE_TUNING)
    target_compile_definitions(minimice_search PUBLIC MINIMICE_TUNING=1)
endif()
if(MINIMICE_SEARCH_STATS)
    target_compile_definitions(minimice_search PUBLIC MINIMICE_SEARCH_STATS=1)
endif()
if(MINIMICE_CONST_PARAMS)
    target_compile_definitions(minimice_search PUBLIC MINIMICE_CONST_PARAMS=1)
endif()
target_compile_definitions(minimice_search PRIVATE MINIMICE_VERSION_STRING="${PROJECT_VERSION}")
minimice_warnings(minimice_search)
minimice_isa_avx2(minimice_search)
minimice_lto(minimice_search)
minimice_optimize(minimice_search)
minimice_pgo(minimice_search)

# main.cpp is compiled without AVX2 flags; see src/main.cpp for linker COMDAT notes.
add_executable(minimice
    src/main.cpp
)
target_include_directories(minimice PRIVATE src)
target_link_libraries(minimice PRIVATE minimice_search minimice_core minimice_platform)
if(MSVC)
    # Search recursion plus per-thread buffers need more than the 1 MiB default thread stack.
    target_link_options(minimice PRIVATE /STACK:8388608)
endif()
minimice_warnings(minimice)
minimice_pgo(minimice)

add_library(minimice_data STATIC
    src/util/config.cpp
    src/data/lc0_reader.cpp
    src/data/binpack.cpp
)
target_include_directories(minimice_data PUBLIC src)
target_link_libraries(minimice_data PUBLIC minimice_core ZLIB::ZLIB)
minimice_warnings(minimice_data)
minimice_isa_avx2(minimice_data)

add_executable(minimice_binpack_stats
    src/tools/binpack_stats.cpp
)
target_include_directories(minimice_binpack_stats PRIVATE src)
target_link_libraries(minimice_binpack_stats PRIVATE minimice_data minimice_platform)
minimice_warnings(minimice_binpack_stats)
minimice_isa_avx2(minimice_binpack_stats)

add_executable(minimice_binpack_interleave
    src/tools/binpack_interleave.cpp
)
target_include_directories(minimice_binpack_interleave PRIVATE src)
target_link_libraries(minimice_binpack_interleave PRIVATE minimice_data)
minimice_warnings(minimice_binpack_interleave)

add_executable(minimice_convert
    src/tools/convert_data.cpp
)
target_include_directories(minimice_convert PRIVATE src)
target_link_libraries(minimice_convert PRIVATE minimice_data minimice_platform)
minimice_warnings(minimice_convert)
minimice_isa_avx2(minimice_convert)

# Imports a net trained with the bullet trainer as an .mmnnue file: the run-1 architecture, or
# (in a Quad-4 build) the Quad-4 net, or (in a Quad-4b build) the Quad-4b net. A build tree is one
# architecture, so it has one of the three.
if(MINIMICE_NET_QUAD4)
    add_executable(minimice_bullet_import_quad4
        src/tools/bullet_import_quad4.cpp
    )
    target_include_directories(minimice_bullet_import_quad4 PRIVATE src)
    target_link_libraries(minimice_bullet_import_quad4 PRIVATE minimice_core minimice_platform)
    minimice_warnings(minimice_bullet_import_quad4)
    minimice_isa_avx2(minimice_bullet_import_quad4)
elseif(MINIMICE_NET_QUAD4B)
    add_executable(minimice_bullet_import_quad4b
        src/tools/bullet_import_quad4b.cpp
    )
    target_include_directories(minimice_bullet_import_quad4b PRIVATE src)
    target_link_libraries(minimice_bullet_import_quad4b PRIVATE minimice_core minimice_platform)
    minimice_warnings(minimice_bullet_import_quad4b)
    minimice_isa_avx2(minimice_bullet_import_quad4b)
else()
    add_executable(minimice_bullet_import
        src/tools/bullet_import.cpp
    )
    target_include_directories(minimice_bullet_import PRIVATE src)
    target_link_libraries(minimice_bullet_import PRIVATE minimice_core minimice_platform)
    minimice_warnings(minimice_bullet_import)
    minimice_isa_avx2(minimice_bullet_import)
endif()

# Host-side tools: the SPSA tuner driver and PGN statistics. They only need util/config and
# util/result, so they link the data library (which holds util/config.cpp).
add_library(minimice_tools STATIC
    src/tools/spsa/spsa.cpp
    src/tools/spsa/match_runner.cpp
    src/tools/pgnstats/pgn_stats.cpp
)
target_include_directories(minimice_tools PUBLIC src)
target_link_libraries(minimice_tools PUBLIC minimice_data)
minimice_warnings(minimice_tools)
minimice_isa_avx2(minimice_tools)

add_executable(minimice_spsa
    src/tools/spsa/spsa_main.cpp
)
target_include_directories(minimice_spsa PRIVATE src)
target_link_libraries(minimice_spsa PRIVATE minimice_tools minimice_platform)
minimice_warnings(minimice_spsa)
minimice_isa_avx2(minimice_spsa)

add_executable(minimice_pgn_stats
    src/tools/pgnstats/pgn_stats_main.cpp
)
target_include_directories(minimice_pgn_stats PRIVATE src)
target_link_libraries(minimice_pgn_stats PRIVATE minimice_tools minimice_platform)
minimice_warnings(minimice_pgn_stats)
minimice_isa_avx2(minimice_pgn_stats)

add_library(minimice_trainer STATIC
    src/trainer/data_loader.cpp
    src/trainer/model_cpu.cpp
    src/trainer/binpack_loader.cpp
    src/trainer/mixed_loader.cpp
)
target_include_directories(minimice_trainer PUBLIC src)
target_link_libraries(minimice_trainer PUBLIC minimice_core minimice_data)
minimice_warnings(minimice_trainer)
minimice_isa_avx2(minimice_trainer)

if(MINIMICE_HAS_CUDA)
    add_library(minimice_trainer_cuda STATIC
        src/trainer/model_cuda.cu
    )
    target_include_directories(minimice_trainer_cuda PUBLIC src)
    target_link_libraries(minimice_trainer_cuda PUBLIC minimice_trainer)
    target_compile_definitions(minimice_trainer_cuda PUBLIC MINIMICE_ENABLE_CUDA=1)
endif()

add_executable(minimice_train
    src/trainer/train_main.cpp
)
target_include_directories(minimice_train PRIVATE src)
target_link_libraries(minimice_train PRIVATE minimice_trainer minimice_platform)
if(MINIMICE_HAS_CUDA)
    target_link_libraries(minimice_train PRIVATE minimice_trainer_cuda)
endif()
minimice_warnings(minimice_train)
minimice_isa_avx2(minimice_train)

# CPU-only trainer for the small net used in lopsided positions (src/nnue/small_net.h).
add_executable(minimice_train_small
    src/trainer/train_small_main.cpp
)
target_include_directories(minimice_train_small PRIVATE src)
target_link_libraries(minimice_train_small PRIVATE minimice_trainer minimice_platform)
minimice_warnings(minimice_train_small)
minimice_isa_avx2(minimice_train_small)

# Fits the win-draw-loss model (src/search/wdl.h) to MiniMice's own evaluations. It sets the
# eval_scale search parameter, so it is not built with constant parameters.
if(NOT MINIMICE_CONST_PARAMS)
    add_executable(minimice_wdl_fit
        src/tools/wdlfit/wdl_fit_main.cpp
    )
    target_include_directories(minimice_wdl_fit PRIVATE src)
    target_link_libraries(minimice_wdl_fit PRIVATE minimice_search minimice_core minimice_data minimice_platform)
    minimice_warnings(minimice_wdl_fit)
    minimice_isa_avx2(minimice_wdl_fit)
endif()

if(MINIMICE_BUILD_TESTS)
    enable_testing()

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    )
    FetchContent_MakeAvailable(googletest)

    if(TARGET gtest)
        get_target_property(_gtest_includes gtest INTERFACE_INCLUDE_DIRECTORIES)
        if(_gtest_includes)
            set_target_properties(gtest PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_gtest_includes}"
            )
        endif()
    endif()

    add_executable(minimice_tests
        tests/test_main.cpp
        tests/board_perft_test.cpp
        tests/board_position_test.cpp
        tests/board_movegen_test.cpp
        tests/board_see_test.cpp
        tests/platform_cpu_test.cpp
        tests/cli_test.cpp
        tests/util_sha256_test.cpp
        tests/nnue_test.cpp
        tests/data_reader_test.cpp
        tests/trainer_cpu_test.cpp
        tests/board_gives_check_test.cpp
        tests/search_eval_stack_test.cpp
        tests/search_tt_test.cpp
        tests/search_movepick_test.cpp
        tests/search_cuckoo_test.cpp
        tests/search_timeman_test.cpp
        tests/cli_uci_test.cpp
        tests/data_binpack_test.cpp
        tests/nnue_kernels_test.cpp
        tests/search_threats_test.cpp
        tests/spsa_test.cpp
        tests/pgn_stats_test.cpp
        tests/search_eval_scale_test.cpp
        tests/search_wdl_test.cpp
        tests/nnue_threat_features_test.cpp
        tests/nnue_router_test.cpp
        tests/search_defaults_test.cpp
        tests/nnue_small_net_test.cpp
        tests/nnue_pawn_pair_features_test.cpp
        tests/nnue_format_v3_test.cpp
        tests/nnue_pawn_cache_test.cpp
        tests/search_pawn_cache_test.cpp
        tests/nnue_quad4_features_test.cpp
        tests/nnue_quad4_part_test.cpp
        tests/nnue_quad4_eval_test.cpp
        tests/nnue_format_v4_test.cpp
        tests/search_quad4_eval_stack_test.cpp
        tests/nnue_quad4b_features_test.cpp
        tests/nnue_quad4b_part_test.cpp
        tests/nnue_quad4b_eval_test.cpp
        tests/search_quad4b_eval_stack_test.cpp
        tests/nnue_format_v5_test.cpp
    )
    target_include_directories(minimice_tests PRIVATE src)
    target_link_libraries(minimice_tests PRIVATE minimice_search minimice_core minimice_data minimice_tools minimice_trainer minimice_platform GTest::gtest)
    if(MSVC)
        target_link_options(minimice_tests PRIVATE /STACK:8388608)
    endif()
    if(MINIMICE_HAS_CUDA)
        target_sources(minimice_tests PRIVATE tests/trainer_gpu_test.cpp)
        target_link_libraries(minimice_tests PRIVATE minimice_trainer_cuda)
    endif()
    target_compile_definitions(minimice_tests PRIVATE
        MINIMICE_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data"
    )
    minimice_warnings(minimice_tests)
    minimice_isa_avx2(minimice_tests)

    include(GoogleTest)
    gtest_discover_tests(minimice_tests DISCOVERY_MODE PRE_TEST)

    add_test(NAME cli_perft_startpos
        COMMAND minimice "position startpos" "perft 4"
    )
    set_tests_properties(cli_perft_startpos PROPERTIES
        PASS_REGULAR_EXPRESSION "Nodes searched: 197281"
    )

    add_test(NAME cli_bad_command
        COMMAND minimice frobnicate
    )
    set_tests_properties(cli_bad_command PROPERTIES
        PASS_REGULAR_EXPRESSION "info string CRITICAL ERROR frobnicate: unknown command"
    )

    add_test(NAME cli_eval_no_net
        COMMAND minimice eval
    )
    set_tests_properties(cli_eval_no_net PROPERTIES
        PASS_REGULAR_EXPRESSION "info string CRITICAL ERROR eval: no network loaded"
    )
endif()
