# jit-harden

Four layered defences for a scripting engine's JIT against JIT spraying, added
without measurably raising hot-loop frame cost:

| # | Defence | Where |
|---|---------|-------|
| 1 | **Constant blinding** — a script constant never appears in the instruction stream as the attacker chose it | `src/blinding.cpp`, `include/jit/blinding.h` |
| 2 | **Strict W^X** — no thread can write and execute the same code page at once, so an out-of-bounds write cannot become a code write | `src/code_arena.cpp` |
| 3 | **Layout randomisation + random filler** — no fixed offset from the entry to anything | `src/layout.cpp` |
| 4 | **Race-free IC / deopt write-back** — published code is patched one atomic word at a time, no stop-the-world | `src/ic.cpp` |

The design, its trade-offs, and — importantly — **what it does not protect
against** are in [`docs/DESIGN.md`](docs/DESIGN.md). Performance numbers, with
the measurement methodology, are in [`docs/PERF.md`](docs/PERF.md).

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure    # 9 tests
./build/jit_report                            # posture + self-check
./build/bench_hotloop                         # frame-cost benchmark
```

Requires a C++20 compiler. The AArch64 path is the fully executed one; the
x86-64 encoder is byte-verified against the assembler but its execution tests
only run on an x86-64 host (see `tests/test_x86.cpp`, which says so).

## The four pieces in one paragraph each

**Constant blinding.** A JIT lowers `let k = 0x1122334455667788` into
`movz/movk`, and the immediate bytes land in the code page verbatim. An attacker
with a separate out-of-bounds write picks constants whose bytes decode as
instructions at a known offset. Blinding materialises `value ^ K` instead and
folds `K` back with one register-operand instruction; `K` is fresh 128-bit CSPRNG
output per compiled function. The cost is one instruction per materialisation —
and zero on the hot path once it is hoisted or pooled.

**W^X.** The naive way to let a JIT patch code (`mprotect` the executing page to
RW) races every thread inside it. Instead the executor writes through a *second
virtual alias* that is never executable (Linux `memfd` double mapping) or uses
the platform's per-thread hardware switch (macOS `MAP_JIT` +
`pthread_jit_write_protect_np`). The executing view's permissions are set once
and never change.

**Layout randomisation.** Each function gets a random entry gap filled with
`BRK` (so a jump to the region base traps instead of sliding into the body),
random no-op filler at block boundaries, and a fresh layout on every recompile.
Same source, same values, different bytes every time.

**IC / deopt write-back.** Each inline-cache site is a guard plus a branch to an
always-correct generic path. Arming, re-keying and deopting are each a sequence
whose every single-word intermediate state is safe, so a thread executing the
site sees the old world or the new one — never a torn instruction, never a wrong
fast path. No thread is ever stopped.

## Honest limitations

These are real and documented in full in `docs/DESIGN.md §7`. The short version:

- Blinding hides immediates; it does **not** stop an attacker who can *read* the
  generated code (the key is in registers) — the threat model is a write
  primitive plus an execution redirection, not a read oracle.
- W^X raises the cost of turning a write into code execution; it does not stop
  the write itself. Pair it with a real bounds check on the bug that provides the
  write.
- The random filler is a no-op, not a decoy: it perturbs byte offsets, it does
  not create fake gadgets.
- macOS `MAP_JIT` pages are RWX in the page table; W^X there is enforced
  per-thread by the hardware, and the test proves it by faulting a protected
  write rather than pretending the page is RX.
- The demo IR is small; integration into a real engine touches the register
  allocator (key registers), the code cache (region lifecycle) and the IC
  profiler (patch ordering). See `docs/DESIGN.md §6`.
