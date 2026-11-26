# Design

## 1. Threat model

The engine runs script uploaded by level authors. The attacker can:

- **write arbitrary integer literals** into script source, compiled by a hot-path
  JIT that lowers them to `MOVZ/MOVK` (AArch64) or `mov imm` (x86-64);
- **cause an out-of-bounds write** in the engine (the bugs that reach a server
  are not all known), giving a write-what-where of limited size;
- **redirect execution** into the generated code at an offset of their choosing
  (a corrupted function pointer or return address).

The attacker **cannot**:

- read the generated code back out (no read oracle);
- upload or influence host binaries;
- observe the CSPRNG or the process's register state between compilations.

What the attacker wants: turn chosen integers into a *usable instruction
sequence* at a *known address*, then jump into it. This is JIT spraying. Every
defence below removes one of the "usable" / "known address" / "writable and
executable" preconditions.

**Explicitly out of scope.** A read oracle on process memory; a compromised host;
side channels on the superclass (Spectre-class); attacks that do not involve the
JIT at all. §7 says more.

## 2. Defence 1 — constant blinding

### The attack, precisely

AArch64 instruction words are 4-byte aligned, and `MOVZ/MOVK` place their 16-bit
immediate in bits `[20:5]`. An attacker's constant is therefore present as
predictable 16-bit chunks in predictable instruction positions. A branch to an
aligned offset lands on one of those instructions; with the right constants the
decoder sees a chain the attacker built. x86-64 is worse: `mov r32, imm32` puts
four chosen bytes contiguously after `B8+rd`, with no alignment to help the
defender — the literal *is* the instruction sequence.

### The defence

For a value `v` and a per-function random key `K` of matching width, emit:

```
materialise (v ^ K)        ; MOVZ/MOVK, the immediate bytes are v^K
EOR   rd, rd, Kreg         ; register operand: no attacker-chosen bytes at all
```

`rd` ends holding exactly `v`. `K` is 64-bit for 64-bit values, the low 32 bits of
`K64` for 32-bit values, and a separate 16-bit `K16` for 16-bit values — the key
is always applied at the value's full width, so *no* chunk of `v` survives
unchanged (this was a bug caught by the spray test: a 16-bit key against a 32-bit
value left the high half `0xDEAD` untouched).

Keys come from the OS CSPRNG (128 bits per function), domain-separated into
`K16`/`K64`, with zero remapped so the fixup is never a no-op. A function with no
script-visible constants pays nothing.

### Cost

One extra register-operand instruction per materialisation. Not on the hot path
once hoisted or pooled; see `PERF.md`.

### What it does *not* do

It does not hide the key. `K` lives in a pinned register during execution and is
materialised as `MOVZ/MOVK` immediates in the prologue. An attacker who can read
code can recover it and undo the blinding. The threat model explicitly excludes a
read oracle; if that assumption is wrong, key handling must move to a
hardware-protected channel (e.g. a read-only data page loaded by `LDR` literal,
which the code already supports via `emitKeySetupFromPool`). The *write* primitive
the attacker has cannot read the key.

## 3. Defence 2 — strict W^X

### Why the obvious approach fails

The JIT must patch code it has published — that is what inline caches and
deoptimisation are. The textbook approach, `mprotect(executing_page, RW)`, races
every thread currently executing that page: stale TLB entries, half-written
instruction windows. Wrapping it in a stop-the-world safepoint removes the race
but stops a game server, which is unacceptable.

### The approach

Write through a **different virtual alias** of the same physical memory, leaving
the executing alias's permissions alone forever. Three backends, chosen by a
runtime probe:

| backend | platform | how W^X is enforced |
|---------|----------|---------------------|
| `kDualMap` | Linux | one `memfd`, mapped RW (write-only use) and RX (execute-only use); no page is ever RWX |
| `kAppleJit` | macOS arm64 | `MAP_JIT` + `pthread_jit_write_protect_np`, which toggles write permission for the *calling thread* only (hardware APRR) |
| `kFreshFlip` | fallback | a staging page flipped RW→RX once; never executed while writable; hot patching refused |

The macOS case is worth stating plainly: the page *is* RWX in the page table,
because that is what Apple's sanctioned JIT API requires. W^X is enforced by the
hardware per thread. `tests/test_wx.cpp` proves it the only honest way — by
arming write protection and catching the `SIGBUS` a write then raises — instead
of asserting a page permission that is not what protects you.

### Race-freedom of hot patching

A single aligned 32-bit store is atomic on AArch64. Through the dual-map alias
the executing view observes the whole old word or the whole new word, never a
mix. The Apple path makes the same stat, visible atomically, while other threads
keep executing. This is what lets §5 patch live code without stopping anything.

## 4. Defence 3 — layout randomisation and filler

Three independent uncertainties, all re-drawn per compilation:

1. **Entry gap.** A random multiple of 4 bytes between the region base and the
   true entry, filled with `BRK`. A branch to the page base now traps instead of
   sliding into the function, and the gap is not useful gadget space.
2. **Block filler.** Random no-op instructions at eligible block boundaries.
3. **Re-randomisation.** Every recompile (and every deopt-and-recompile) gets a
   fresh gap, filler, *and* key. The same source never produces the same bytes
   twice; `tests/test_spray.cpp` checks 16 compiles give 16 distinct images.

### The filler bug that mattered

The tempting filler — a random word from the AArch64 HINT encoding space — is
**wrong**, and the test suite caught it as an intermittent `SIGILL`. That space is
not all unallocated: it contains `PACIASP`, `AUTIASP`, `BTI` and the other
pointer-authentication hints. Emitting `AUTIASP` as "filler" validates x30 and
faults. The safe family is instructions that provably cannot fault and touch
nothing observable: `NOP`, and `ADD Xn, Xn, #0` for a randomised register. The
lesson is recorded in `layout.h` next to the code.

## 5. Defence 4 — IC and deopt write-back

Each inline-cache site is laid out as:

```
  ldr   wT, [Rn]        ; load the receiver tag
  cmp   wT, #<TAG>      ; patch point 1: the tag
  b.ne  .generic        ; patch point 2: the branch (unconditional until armed)
  <specialised body>    ; reached only when the tag matched
.generic:
  <always-correct path>
```

Every transition is a short sequence whose *every single-word intermediate state*
is safe, because the generic path is always correct and one aligned store is
atomic:

- **arm** (→ tag): branch to generic (idempotent), write the tag, branch to
  `b.ne generic`. The site can only ever run the fast body on a matching tag.
- **deopt**: one word, `b .generic`.
- **megamorphic**: same one-word transition; a separate polymorphic stub takes
  over.

No state runs the specialised body on a non-matching tag; the worst transient
outcome is "took the slow path", a performance event, never a correctness event.
A thread already inside a fast body finishes with the assumptions it entered
with — deopt does not yank the code from under it.

This is the direct answer to *"switching page permissions conflicts with threads
that are executing"*: **we never switch page permissions.** We change one aligned
word through a write alias, which no thread can observe half-done.

Measured: `tests/test_stress.cpp` — 8 mutator threads, 7.6 billion invocations,
15.5 million live patches and 5.2 thousand deopts by a concurrent compiler
thread, **zero** results outside the known-correct set.

## 6. Integrating with a real engine

The demo IR is small on purpose; the integration points are what matter.

- **Register allocator.** The blinding keys need pinned registers (`x19`, `x20` in
  the demo; any callee-saved pair works). Reserve them for the whole function;
  never spill them. If you cannot spare two, `JIT_HARDEN_BLIND_COST`-style policy
  should route 64-bit constants through the pool instead.
- **Constant pool.** Put it in a **non-executable** read-only page and load with
  `LDR` from a base register set once per function. Do *not* co-locate the pool
  with code — pool words derived from attacker constants would become executable
  spray material. This was a bug caught in review; `DataArena` exists for exactly
  this reason.
- **Code cache.** Regions are owned by `CodeArena`; eviction calls
  `ReleaseRegion` after the engine guarantees no thread can execute the region.
  In-place patching is only legal while that guarantee holds for the *patching*
  thread (dual-map / Apple), not for readers.
- **IC profiler.** Arm/deopt through `InlineCache`; do not write raw words. The
  ordering in `Arm()` is the safety proof, not an implementation detail.
- **Deopt.** Mark the function invalid and let in-flight executions finish; do
  not edit code a thread is inside.
- **Switch at startup.** Call `ProbeWx()` and log `WxBackendName()` — a server
  that silently fell back to `kFreshFlip` lost hot patching and should alarm.

## 7. Residual risk, stated plainly

- **Blinding is not encryption.** It removes attacker-chosen immediates from
  code. It does not stop a read primitive; see §2.
- **W^X does not fix the bug.** The out-of-bounds write still happens. W^X makes
  the write non-executable, so it can corrupt data but not become code. Fix the
  write as well.
- **Filler is not a decoy.** Random no-ops perturb offsets; they do not create
  fake gadgets. Do not claim they do.
- **Apple page permissions are RWX.** See §3. The guarantee is per-thread, and
  only holds for code you reach through the JIT's own pointers.
- **The JIT must still validate constants.** Blinding is about *where* bytes land,
  not *what* a script computes. A script that does something dangerous with a
  constant does it just as dangerously, blinded.
- **`kFreshFlip` loses in-place patching.** On a host without dual-map or
  MAP_JIT, `Patch32` returns false and the engine must deopt and recompile. That
  is a correctness-preserving degradation, not a silent one: the stress test
  asserts `Arm()` is refused rather than faked.
- **Timing channels.** Blinding and pooling are branch-free; but key generation
  and layout randomisation have data-dependent timing only through the CSPRNG,
  which is not attacker-observable here.
- **Not defended:** a read oracle, a compromised host, Spectre-class side
  channels, and anything that does not go through the JIT.
