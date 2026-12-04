# SPDX-License-Identifier: AGPL-3.0-or-later

# Compiler families. MSVC is true for both cl.exe and clang-cl (the Clang driver with the
# cl.exe command line); the two are told apart where their flags differ.
#   MINIMICE_COMPILER_CL        cl.exe
#   MINIMICE_COMPILER_CLANG_CL  clang-cl
#   MINIMICE_COMPILER_CLANG_WIN clang++ with the GNU command line, targeting Windows
set(MINIMICE_COMPILER_CL OFF)
set(MINIMICE_COMPILER_CLANG_CL OFF)
set(MINIMICE_COMPILER_CLANG_WIN OFF)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(MINIMICE_COMPILER_CL ON)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(MINIMICE_COMPILER_CLANG_CL ON)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND WIN32)
    set(MINIMICE_COMPILER_CLANG_WIN ON)
endif()

function(minimice_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            /wd4324
            /permissive-
            /utf-8
            /Zc:__cplusplus
            /EHsc
        )
        if(MINIMICE_WERROR)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wconversion
            -Wsign-conversion
        )
        if(MINIMICE_WERROR)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# Instruction sets. clang-cl gets the same feature flags as GCC and Clang (through /clang:):
# its /arch:AVX512 does not enable VNNI, and Clang, unlike cl.exe, refuses the intrinsics of an
# instruction set that is not enabled.
function(minimice_isa_avx2 target)
    if(MINIMICE_COMPILER_CLANG_CL)
        target_compile_options(${target} PRIVATE /clang:-march=x86-64-v3)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /arch:AVX2)
    else()
        target_compile_options(${target} PRIVATE -march=x86-64-v3)
    endif()
endfunction()

function(minimice_isa_avx512 target)
    if(MINIMICE_COMPILER_CLANG_CL)
        target_compile_options(${target} PRIVATE
            /clang:-march=x86-64-v3 /clang:-mavx512f /clang:-mavx512bw)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /arch:AVX512)
    else()
        target_compile_options(${target} PRIVATE -march=x86-64-v3 -mavx512f -mavx512bw)
    endif()
endfunction()

function(minimice_isa_avx512vnni target)
    if(MINIMICE_COMPILER_CLANG_CL)
        target_compile_options(${target} PRIVATE
            /clang:-march=x86-64-v3 /clang:-mavx512f /clang:-mavx512bw /clang:-mavx512vnni)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /arch:AVX512)
    else()
        target_compile_options(${target} PRIVATE -march=x86-64-v3 -mavx512f -mavx512bw -mavx512vnni)
    endif()
endfunction()

# Code generation of the engine's hot libraries (board, NNUE, search and the SIMD kernels) in
# cl.exe Release builds: /GS- drops the stack-cookie check from every function with a local
# array, /Gw lets the linker drop unused global data. Neither changes what the code computes.
# GCC and Clang get nothing here: they add no stack cookies by default.
function(minimice_optimize target)
    if(MINIMICE_COMPILER_CL)
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:/GS->
            $<$<CONFIG:Release>:/Gw>
        )
    endif()
endfunction()

# ---------------------------------------------------------------------------------------------
# Link-time optimisation (MINIMICE_LTO).
#
# Only targets that are compiled with one uniform ISA and run strictly after the startup CPU
# check may opt in (minimice_core and minimice_search, both x86-64-v3). The baseline-ISA code
# (minimice_platform, src/main.cpp) and the per-ISA NNUE kernel libraries are never compiled
# with LTO flags, so they stay ordinary object files: the link-time optimiser cannot inline
# AVX2/AVX-512 code into them, cannot inline their code into the AVX2 code, and cannot merge
# their weak (COMDAT) functions across ISAs. See the notes in src/main.cpp.
#
#   GCC, Clang          CMake's LTO flags on the libraries and on every consumer's link line.
#   cl.exe              /GL on the libraries (CMake archives them with lib /LTCG); consumers
#                       link with /LTCG.
#   clang-cl            -flto=thin on the libraries; lld-link reads the bitcode by itself, so
#                       consumers need no flag. Needs lld-link and llvm-lib (CMake picks them for
#                       clang-cl with the Ninja and Makefile generators).
#   clang++ (Windows)   as Clang, linked by lld: configure with -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld.
# ---------------------------------------------------------------------------------------------
if(MINIMICE_LTO)
    if(MINIMICE_COMPILER_CLANG_CL)
        if(NOT CMAKE_LINKER MATCHES "lld-link" OR NOT CMAKE_AR MATCHES "llvm-lib")
            message(FATAL_ERROR "MINIMICE_LTO=ON with clang-cl needs lld-link and llvm-lib (CMAKE_LINKER is '${CMAKE_LINKER}', CMAKE_AR is '${CMAKE_AR}'); use the Ninja generator or pass -DCMAKE_LINKER=lld-link -DCMAKE_AR=llvm-lib.")
        endif()
    elseif(MINIMICE_COMPILER_CLANG_WIN)
        if(NOT CMAKE_EXE_LINKER_FLAGS MATCHES "-fuse-ld=lld")
            message(FATAL_ERROR "MINIMICE_LTO=ON with clang++ on Windows needs the lld linker: pass -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld.")
        endif()
    endif()
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _mm_ipo_ok OUTPUT _mm_ipo_output LANGUAGES CXX)
    if(NOT _mm_ipo_ok)
        message(FATAL_ERROR "MINIMICE_LTO=ON but the toolchain does not support interprocedural optimisation: ${_mm_ipo_output}")
    endif()
    if(NOT MSVC AND NOT CMAKE_CXX_COMPILE_OPTIONS_IPO)
        message(FATAL_ERROR "MINIMICE_LTO=ON but CMake provides no LTO flags for ${CMAKE_CXX_COMPILER_ID}")
    endif()
endif()

# Marks an AVX2-uniform engine target for LTO. A no-op unless MINIMICE_LTO is ON.
function(minimice_lto target)
    if(MINIMICE_LTO)
        set_target_properties(${target} PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
endfunction()

# Makes every consumer of a target link in LTO mode. The consumers (the engine executable, the
# tests, the tools) are not themselves marked for LTO, because the executable contains the
# baseline-ISA main.cpp; they only need the matching link flags to read the LTO objects of the
# libraries (see the table above).
function(minimice_lto_consumers target)
    if(MINIMICE_LTO)
        if(MINIMICE_COMPILER_CL)
            target_link_options(${target} INTERFACE /LTCG)
        elseif(NOT MINIMICE_COMPILER_CLANG_CL)
            target_link_options(${target} INTERFACE ${CMAKE_CXX_COMPILE_OPTIONS_IPO})
        endif()
    endif()
endfunction()
