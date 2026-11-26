cmake_minimum_required(VERSION 3.20)
project(jit_harden CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# ---------------------------------------------------------------------------
# Hardening policy knobs (mirror of include/jit/config.h).
# ---------------------------------------------------------------------------
set(JIT_HARDEN_BLIND_COST 2 CACHE STRING "Max extra insns per blinded constant")
set(JIT_HARDEN_PAD_MAX     3 CACHE STRING "Max filler insns per eligible boundary")
set(JIT_HARDEN_ASLR_MAX   64 CACHE STRING "Max random entry-gap bytes")
set(JIT_HARDEN_WX_MODE     2 CACHE STRING "0=off 1=per-slab 2=dual-map 3=apple-jit")
set(JIT_HARDEN_STRESS_THREADS 8 CACHE STRING "Stress-test worker threads")
set(JIT_HARDEN_BENCH_SECONDS  3 CACHE STRING "Benchmark wall-clock seconds")

add_library(jit_harden STATIC
  src/rng.cpp
  src/blinding.cpp
  src/layout.cpp
  src/code_arena.cpp
  src/ic.cpp
  src/compiler.cpp
)
target_include_directories(jit_harden PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(jit_harden PUBLIC
  JIT_HARDEN_BLIND_COST=${JIT_HARDEN_BLIND_COST}
  JIT_HARDEN_PAD_MAX=${JIT_HARDEN_PAD_MAX}
  JIT_HARDEN_ASLR_MAX=${JIT_HARDEN_ASLR_MAX}
  JIT_HARDEN_WX_MODE=${JIT_HARDEN_WX_MODE}
  JIT_HARDEN_STRESS_THREADS=${JIT_HARDEN_STRESS_THREADS}
  JIT_HARDEN_BENCH_SECONDS=${JIT_HARDEN_BENCH_SECONDS}
)
target_compile_options(jit_harden PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(APPLE)
  # The demo executes hand-emitted AArch64; nothing here needs the hardened
  # runtime that would otherwise reject W^X toggles.  Keep default entitlements.
  target_link_libraries(jit_harden PUBLIC "-lpthread")
else()
  find_package(Threads REQUIRED)
  target_link_libraries(jit_harden PUBLIC Threads::Threads)
endif()

enable_testing()

foreach(t smoke encoder_blinding encoder_oracle spray wx stress layout compiler x86)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_${t}.cpp)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE jit_harden)
    add_test(NAME ${t} COMMAND test_${t})
  endif()
endforeach()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_hotloop.cpp)
  add_executable(bench_hotloop bench/bench_hotloop.cpp)
  target_link_libraries(bench_hotloop PRIVATE jit_harden)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/report.cpp)
  add_executable(jit_report bench/report.cpp)
  target_link_libraries(jit_report PRIVATE jit_harden)
endif()
