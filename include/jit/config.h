// jit-harden: build configuration and hardening policy knobs.
//
// Every knob here can be overridden at CMake configure time (see CMakeLists.txt)
// so a release build can ship with a different posture than a debug build
// without touching source.
#pragma once

#include <cstddef>
#include <cstdint>

namespace jit {

// ---------------------------------------------------------------------------
// Architecture selection
// ---------------------------------------------------------------------------
#if defined(__aarch64__) || defined(_M_ARM64)
#define JIT_ARCH_AARCH64 1
#define JIT_ARCH_X86_64 0
#elif defined(__x86_64__) || defined(_M_X64)
#define JIT_ARCH_AARCH64 0
#define JIT_ARCH_X86_64 1
#else
#error "jit-harden: unsupported host architecture (need AArch64 or x86-64)"
#endif

// ---------------------------------------------------------------------------
// JIT-HARDEN-CONST: constant blinding
// ---------------------------------------------------------------------------
// JIT_HARDEN_BLIND_COST: upper bound on the number of *extra* instructions the
// blind() routine is allowed to spend hiding one immediate.  The blinder
// enumerates the cheapest encodings for the target width and trims schemes
// whose cost exceeds this budget.  Default 2 keeps hot-loop frame cost flat.
#ifndef JIT_HARDEN_BLIND_COST
#define JIT_HARDEN_BLIND_COST 2
#endif

// ---------------------------------------------------------------------------
// JIT-HARDEN-LAYOUT: per-function layout randomisation
// ---------------------------------------------------------------------------
// JIT_HARDEN_PAD_MAX: maximum number of bytes of random filler (1 instruction
// = 4 bytes on AArch64) emitted at each eligible basic-block boundary.
#ifndef JIT_HARDEN_PAD_MAX
#define JIT_HARDEN_PAD_MAX 3
#endif

// JIT_HARDEN_ASLR_MAX: maximum random byte offset inserted between compiled
// functions inside a slab.  The offset is also emitted as a jump so the slab
// stays a valid code stream from entry to exit.
#ifndef JIT_HARDEN_ASLR_MAX
#define JIT_HARDEN_ASLR_MAX 64
#endif

// JIT-HARDEN-WX: W^X enforcement mode.
//   0 = off (benchmarking / bring-up only)
//   1 = per-slab (coarse, Linux pkey-free fallback)
//   2 = per-page alias (POSIX dual mapping; the default)
//   3 = pthread_jit_write_protect (macOS arm64 upper bound)
#ifndef JIT_HARDEN_WX_MODE
#define JIT_HARDEN_WX_MODE 2
#endif

// ---------------------------------------------------------------------------
// JIT-HARDEN-STUB: inline-cache / deopt write-back protocol
// ---------------------------------------------------------------------------
// When 1 the compiler emits each IC patch point as a 16-byte relocation stub
// (4x NOP) instead of patching the site in place.  This removes the need for
// RIP-relative patching, permits 4-byte atomic single-copy patching, and makes
// every hot-site update O(1) regardless of address skew.
#ifndef JIT_HARDEN_STUB_IC
#define JIT_HARDEN_STUB_IC 1
#endif

// Number of worker threads used by the concurrent write-back stress test.
#ifndef JIT_HARDEN_STRESS_THREADS
#define JIT_HARDEN_STRESS_THREADS 8
#endif

// Seconds of wall-clock for the benchmark / stress harnesses.
#ifndef JIT_HARDEN_BENCH_SECONDS
#define JIT_HARDEN_BENCH_SECONDS 3
#endif

// ---------------------------------------------------------------------------
// Sanity checks on the knobs above
// ---------------------------------------------------------------------------
#if JIT_HARDEN_BLIND_COST < 0 || JIT_HARDEN_BLIND_COST > 8
#error "JIT_HARDEN_BLIND_COST must be in [0, 8]"
#endif
#if JIT_HARDEN_PAD_MAX < 0 || JIT_HARDEN_PAD_MAX > 16
#error "JIT_HARDEN_PAD_MAX must be in [0, 16]"
#endif
#if JIT_HARDEN_ASLR_MAX < 0 || JIT_HARDEN_ASLR_MAX > 4096
#error "JIT_HARDEN_ASLR_MAX must be in [0, 4096]"
#endif
#if JIT_HARDEN_WX_MODE < 0 || JIT_HARDEN_WX_MODE > 3
#error "JIT_HARDEN_WX_MODE must be in [0, 3]"
#endif

// Mechanics this build relies on:
#if JIT_ARCH_AARCH64
// AArch64 has a single-instruction atomic store (`str`) and no split-lock
// in the decoder; 4-byte-aligned single-copy patching is always safe.
#define JIT_HAS_SINGLE_COPY_PATCH 1
#endif

#if JIT_ARCH_X86_64 && !defined(JIT_X86_64_ANYWAY)
// x86-64 has no compiler-reliable way to emit a transparently atomic store in
// portable C++.  The in-place patch path is therefore compiled out on x86 and
// only the stub path is available; this is a correctness guard, not a
// performance statement.
#define JIT_HAVE_INPLACE_PATCH 0
#else
#define JIT_HAVE_INPLACE_PATCH 1
#endif

}  // namespace jit
