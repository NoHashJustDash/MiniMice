# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Profile-guided optimisation (MINIMICE_PGO = OFF | GENERATE | USE). MINIMICE_PGO_DIR holds the
# profile. scripts/pgo-build.sh (GCC, Clang) and scripts/release-build.ps1 (cl.exe, clang-cl) run
# the whole sequence: GENERATE build, training run, USE build.
#
#   GCC        GENERATE: -fprofile-generate=<dir>; the run writes <dir>/*.gcda, named after the
#                        object file paths, so the USE build must use the same build directory.
#              USE:      -fprofile-use=<dir>.
#   Clang      GENERATE: -fprofile-instr-generate; the run writes raw profiles (set
#   (Linux)              LLVM_PROFILE_FILE to <dir>/minimice-%p.profraw), which
#                        "llvm-profdata merge" turns into <dir>/minimice.profdata.
#              USE:      -fprofile-instr-use=<dir>/minimice.profdata.
#   clang-cl,  GENERATE: -fprofile-generate=<dir> (IR-level instrumentation); the run writes
#   clang++              <dir>/*.profraw, merged with "llvm-profdata merge" into
#   (Windows)            <dir>/minimice.profdata. clang-cl links the profile runtime library
#                        given by MINIMICE_CLANG_PROFILE_RT (found automatically when empty).
#              USE:      -fprofile-use=<dir>/minimice.profdata.
#   cl.exe     Needs MINIMICE_LTO=ON: only /GL code is instrumented and optimised, which is
#              minimice_core and minimice_search (the baseline-ISA code and the SIMD kernel
#              libraries stay as they are).
#              GENERATE: the engine executable links with /GENPROFILE:PGD=<dir>/minimice.pgd; the
#                        run writes minimice!N.pgc files (to <dir> when VCPROFILE_PATH is <dir>),
#                        which "pgomgr /merge" adds to the .pgd.
#              USE:      the engine executable links with /USEPROFILE:PGD=<dir>/minimice.pgd. The
#                        compile flags are the same in both steps, so only the link is redone.

set(MINIMICE_CLANG_PROFILE_RT "" CACHE FILEPATH "clang-cl PGO: the Clang profile runtime library (clang_rt.profile*.lib); empty = look in the compiler's resource directory")

set(MINIMICE_PGO_COMPILE_OPTIONS "")
set(MINIMICE_PGO_LINK_OPTIONS "")       # every consumer of a PGO library, and the engine
set(MINIMICE_PGO_EXE_LINK_OPTIONS "")   # the engine executable only

if(NOT MINIMICE_PGO STREQUAL "OFF")
    if(NOT MINIMICE_PGO STREQUAL "GENERATE" AND NOT MINIMICE_PGO STREQUAL "USE")
        message(FATAL_ERROR "MINIMICE_PGO must be OFF, GENERATE or USE (got ${MINIMICE_PGO}).")
    endif()
    if(NOT MINIMICE_PGO_DIR)
        message(FATAL_ERROR "MINIMICE_PGO=${MINIMICE_PGO} requires MINIMICE_PGO_DIR.")
    endif()
    get_filename_component(_mm_pgo_dir "${MINIMICE_PGO_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
    set(_mm_pgo_profdata "${_mm_pgo_dir}/minimice.profdata")

    if(MINIMICE_COMPILER_CL)
        if(NOT MINIMICE_LTO)
            message(FATAL_ERROR "MINIMICE_PGO=${MINIMICE_PGO} with cl.exe needs MINIMICE_LTO=ON (only /GL code is profiled).")
        endif()
        file(TO_NATIVE_PATH "${_mm_pgo_dir}/minimice.pgd" _mm_pgo_pgd)
        if(MINIMICE_PGO STREQUAL "GENERATE")
            file(MAKE_DIRECTORY "${_mm_pgo_dir}")  # the linker writes the .pgd there
            set(MINIMICE_PGO_EXE_LINK_OPTIONS "/GENPROFILE:PGD=${_mm_pgo_pgd}")
        else()
            if(NOT EXISTS "${_mm_pgo_dir}/minimice.pgd")
                message(FATAL_ERROR "MINIMICE_PGO=USE but ${_mm_pgo_dir}/minimice.pgd does not exist; run a MINIMICE_PGO=GENERATE build and its training run first.")
            endif()
            set(MINIMICE_PGO_EXE_LINK_OPTIONS "/USEPROFILE:PGD=${_mm_pgo_pgd}")
        endif()
    elseif(MINIMICE_COMPILER_CLANG_CL OR MINIMICE_COMPILER_CLANG_WIN)
        if(MINIMICE_PGO STREQUAL "GENERATE")
            set(MINIMICE_PGO_COMPILE_OPTIONS "-fprofile-generate=${_mm_pgo_dir}")
            if(MINIMICE_COMPILER_CLANG_WIN)
                # The clang++ driver adds the profile runtime to the link.
                set(MINIMICE_PGO_LINK_OPTIONS "-fprofile-generate=${_mm_pgo_dir}")
            else()
                # clang-cl objects are linked by lld-link directly, so the runtime is named here.
                set(_mm_profile_rt "${MINIMICE_CLANG_PROFILE_RT}")
                if(NOT _mm_profile_rt)
                    execute_process(
                        COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
                        OUTPUT_VARIABLE _mm_clang_resource_dir
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        RESULT_VARIABLE _mm_clang_resource_result
                    )
                    if(_mm_clang_resource_result EQUAL 0 AND _mm_clang_resource_dir)
                        file(TO_CMAKE_PATH "${_mm_clang_resource_dir}" _mm_clang_resource_dir)
                        file(GLOB _mm_profile_rt_candidates
                            "${_mm_clang_resource_dir}/lib/windows/clang_rt.profile-x86_64.lib"
                            "${_mm_clang_resource_dir}/lib/x86_64-pc-windows-msvc/clang_rt.profile.lib"
                        )
                        if(_mm_profile_rt_candidates)
                            list(GET _mm_profile_rt_candidates 0 _mm_profile_rt)
                        endif()
                    endif()
                endif()
                if(NOT _mm_profile_rt OR NOT EXISTS "${_mm_profile_rt}")
                    message(FATAL_ERROR "MINIMICE_PGO=GENERATE with clang-cl: the Clang profile runtime library was not found; pass -DMINIMICE_CLANG_PROFILE_RT=<path to clang_rt.profile-x86_64.lib>.")
                endif()
                set(MINIMICE_PGO_LINK_OPTIONS "${_mm_profile_rt}" "/INCLUDE:__llvm_profile_runtime")
            endif()
        else()
            if(NOT EXISTS "${_mm_pgo_profdata}")
                message(FATAL_ERROR "MINIMICE_PGO=USE but ${_mm_pgo_profdata} does not exist; run a MINIMICE_PGO=GENERATE build, then llvm-profdata merge -output=<that file> <dir>/*.profraw.")
            endif()
            # Functions without profile data are expected (the bench does not reach every path).
            set(MINIMICE_PGO_COMPILE_OPTIONS
                "-fprofile-use=${_mm_pgo_profdata}"
                -Wno-profile-instr-unprofiled
                -Wno-profile-instr-missing
            )
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(MINIMICE_PGO STREQUAL "GENERATE")
            # prefer-atomic keeps the counters correct when the engine runs several search threads.
            set(MINIMICE_PGO_COMPILE_OPTIONS -fprofile-generate=${_mm_pgo_dir} -fprofile-update=prefer-atomic)
            set(MINIMICE_PGO_LINK_OPTIONS -fprofile-generate=${_mm_pgo_dir})
        else()
            file(GLOB_RECURSE _mm_pgo_gcda "${_mm_pgo_dir}/*.gcda")
            if(NOT _mm_pgo_gcda)
                message(FATAL_ERROR "MINIMICE_PGO=USE but ${_mm_pgo_dir} contains no .gcda profile files; run a MINIMICE_PGO=GENERATE build first.")
            endif()
            # -fprofile-correction repairs counters that are inconsistent after multi-threaded runs.
            # -fprofile-partial-training optimises code the training run never executed for speed, not
            # size (the bench does not exercise every search path). -Wno-missing-profile silences the
            # warning for objects that were not linked into the profiled binary. A profile that does
            # not match the source stays an error (-Wcoverage-mismatch is an error by default).
            set(MINIMICE_PGO_COMPILE_OPTIONS
                -fprofile-use=${_mm_pgo_dir}
                -fprofile-correction
                -fprofile-partial-training
                -Wno-missing-profile
            )
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        if(MINIMICE_PGO STREQUAL "GENERATE")
            set(MINIMICE_PGO_COMPILE_OPTIONS -fprofile-instr-generate)
            set(MINIMICE_PGO_LINK_OPTIONS -fprofile-instr-generate)
        else()
            if(NOT EXISTS "${_mm_pgo_profdata}")
                message(FATAL_ERROR "MINIMICE_PGO=USE but ${_mm_pgo_profdata} does not exist; run a MINIMICE_PGO=GENERATE build, then llvm-profdata merge -output=<that file> <dir>/*.profraw.")
            endif()
            # Functions without profile data are expected (the bench does not reach every path), so
            # the unprofiled and missing-profile warnings are off. A profile that is out of date for
            # a function is an error.
            set(MINIMICE_PGO_COMPILE_OPTIONS
                -fprofile-instr-use=${_mm_pgo_profdata}
                -Wno-profile-instr-unprofiled
                -Wno-profile-instr-missing
                -Werror=profile-instr-out-of-date
            )
        endif()
    else()
        message(FATAL_ERROR "MINIMICE_PGO=${MINIMICE_PGO}: unsupported compiler ${CMAKE_CXX_COMPILER_ID} (GCC, Clang, clang-cl and cl.exe only).")
    endif()
endif()

# Applies the PGO flags to an engine target (library or executable). A no-op when MINIMICE_PGO=OFF.
# Libraries pass their link flags on to their consumers so every executable links the profiling
# runtime; the executable-only flags (cl.exe) go to executables.
function(minimice_pgo target)
    if(MINIMICE_PGO_COMPILE_OPTIONS)
        target_compile_options(${target} PRIVATE ${MINIMICE_PGO_COMPILE_OPTIONS})
    endif()
    get_target_property(_mm_pgo_type ${target} TYPE)
    if(_mm_pgo_type STREQUAL "EXECUTABLE")
        if(MINIMICE_PGO_LINK_OPTIONS OR MINIMICE_PGO_EXE_LINK_OPTIONS)
            target_link_options(${target} PRIVATE ${MINIMICE_PGO_LINK_OPTIONS} ${MINIMICE_PGO_EXE_LINK_OPTIONS})
        endif()
    elseif(MINIMICE_PGO_LINK_OPTIONS)
        target_link_options(${target} INTERFACE ${MINIMICE_PGO_LINK_OPTIONS})
    endif()
endfunction()
