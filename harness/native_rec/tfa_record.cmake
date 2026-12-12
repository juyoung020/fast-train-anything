# tfa_record.cmake - CMake toolchain file that builds a user's C/C++ reference for `tfa baseline`
# without touching its sources. `tfa baseline` configures two builds of the same sources:
#
#   cmake -S <src> -B .tfa/native/record -G Ninja -DCMAKE_TOOLCHAIN_FILE=<this> -DTFA_REC_MODE=record ...
#   cmake -S <src> -B .tfa/native/speed  -G Ninja -DCMAKE_TOOLCHAIN_FILE=<this> -DTFA_REC_MODE=speed  ...
#
# record: -O0 -g, every user function instrumented (-finstrument-functions; system headers excluded),
#         every random draw routed through the runtime (-include tfa_rng.h), no FP contraction.
#         Boundary tensors are read from frame slots, so the record build must be -O0.
# speed:  the user's own optimisation (CMAKE_BUILD_TYPE, default Release) plus -g1 (names only) and
#         -fpatchable-function-entry=5,0 (5 NOPs per function entry; only the driver's is patched at
#         run time to count steps). Code generation is otherwise unchanged.
# Both link the runtime objects (tfa_rec.o, tfa_rec_stubs.o); it is inert without TFA_REC_MODE.
#
# Cache variables (set by tfa): TFA_REC_MODE, TFA_REC_DIR (this directory), TFA_REC_RT_OBJS (runtime
# objects, ;-list), TFA_REC_SPECS (optional gcc specs file), TFA_REC_CXX / TFA_REC_CC (compilers).
# Compilers: GCC or Clang (x86-64). MSVC is not supported by this toolchain file.
# try_compile projects re-read this file: forward our variables to them
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES TFA_REC_MODE TFA_REC_DIR TFA_REC_RT_OBJS TFA_REC_SPECS TFA_REC_CXX TFA_REC_CC)
set(TFA_REC_MODE "${TFA_REC_MODE}" CACHE STRING "record | speed")
set(TFA_REC_DIR "${TFA_REC_DIR}" CACHE PATH "harness/native_rec")
set(TFA_REC_RT_OBJS "${TFA_REC_RT_OBJS}" CACHE STRING "runtime objects")
set(TFA_REC_SPECS "${TFA_REC_SPECS}" CACHE STRING "gcc specs file")
if(TFA_REC_CXX)
  set(CMAKE_CXX_COMPILER "${TFA_REC_CXX}")
endif()
if(TFA_REC_CC)
  set(CMAKE_C_COMPILER "${TFA_REC_CC}")
endif()

set(_tfa_link "-static-libgcc -static-libstdc++")
if(TFA_REC_SPECS)
  string(APPEND _tfa_link " \"-specs=${TFA_REC_SPECS}\"")
endif()
set(_tfa_libs "")
foreach(o IN LISTS TFA_REC_RT_OBJS)
  string(APPEND _tfa_libs " \"${o}\"")
endforeach()

if(TFA_REC_MODE STREQUAL "record")
  set(_tfa_flags "-O0 -g -fno-omit-frame-pointer -ffp-contract=off -finstrument-functions -finstrument-functions-exclude-file-list=include/c++,mingw64,mingw32,/usr/include,/usr/lib,tfa_rng.h \"-include${TFA_REC_DIR}/tfa_rng.h\"")
  set(CMAKE_C_FLAGS_INIT "${_tfa_flags}")
  set(CMAKE_PROJECT_INCLUDE "${TFA_REC_DIR}/tfa_project.cmake")
  # adapters in static libraries are linked only when referenced
  string(APPEND _tfa_link " -Wl,-u,tfa_roots_jsbsim_anchor")
  set(CMAKE_CXX_FLAGS_INIT "${_tfa_flags}")
  # every configuration of the record build is -O0: the per-config flags must not add -O2 after ours
  foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL TFARECORD)
    set(CMAKE_C_FLAGS_${cfg}_INIT "-O0")
    set(CMAKE_CXX_FLAGS_${cfg}_INIT "-O0")
  endforeach()
elseif(TFA_REC_MODE STREQUAL "speed")
  set(CMAKE_C_FLAGS_INIT "-g1 -fpatchable-function-entry=5,0")
  set(CMAKE_CXX_FLAGS_INIT "-g1 -fpatchable-function-entry=5,0")
else()
  message(FATAL_ERROR "tfa_record.cmake: TFA_REC_MODE must be record or speed (got '${TFA_REC_MODE}')")
endif()
set(CMAKE_EXE_LINKER_FLAGS_INIT "${_tfa_link}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_tfa_link}")
set(CMAKE_CXX_STANDARD_LIBRARIES "${_tfa_libs}" CACHE STRING "" FORCE)
# the runtime is C++: a C link (gcc driver) needs libstdc++ explicitly (static, like -static-libstdc++)
if(WIN32)
  set(CMAKE_C_STANDARD_LIBRARIES "${_tfa_libs} -Wl,-Bstatic -lstdc++ -lpthread -Wl,-Bdynamic" CACHE STRING "" FORCE)
else()
  set(CMAKE_C_STANDARD_LIBRARIES "${_tfa_libs} -Wl,-Bstatic -lstdc++ -Wl,-Bdynamic -lm" CACHE STRING "" FORCE)
endif()
