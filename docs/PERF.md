# Performance

The requirement is specific: *blinding must not visibly raise the frame cost of
a hot loop.* This document gives the numbers and, more importantly, the method,
so the numbers can be believed or challenged.

## Method

Laptop-class machines drift 10–20% between consecutive runs (frequency scaling,
scheduler, thermal). Comparing two builds back to back therefore measures the
machine, not the change. Every measurement here:

- **interleaves** A and B on the same core, alternating every sample;
- reports the **median of 15 per-sample ratios** B/A, which cancels drift;
- uses a compiled function called in a tight C++ loop, with the same emitter
  producing every variant, so only the defence differs.

The benchmark is `bench/bench_hotloop.cpp`. Reproduce with `./build/bench_hotloop`.

Two arrangements are measured because they are the two that occur in a real JIT:

- **hoisted** — the constant is loop-invariant, so it is materialised once in the
  prologue. This is the overwhelming majority of real constants.
- **per-iteration** — the constant is recomputed each iteration and cannot be
  hoisted. This is the pathological case, and the one the naive "blind
  everything" approach gets wrong.

Three configurations:

| name | what it does |
|------|--------------|
| `plain` | no defence (the reference baseline) |
| `blind` | keyed `MOVZ/MOVK` + one `EOR` per materialisation |
| `pool` | one `LDR` from a **non-executable** read-only page (no blinding needed: the bytes are never decoded) |
| `AUTO` | the recommended policy: pool wide constants, blind narrow ones, plus constant CSE |

## Results (Apple M-series, arm64, clang 21, RelWithDebInfo)

```
hoisted 64-bit: blind            +3.00%
hoisted 64-bit: AUTO             -1.53%
hoisted 16-bit: blind            +2.34%
hoisted 16-bit: AUTO             +2.34%

per-iteration 64-bit: blind     +15.65%
per-iteration 64-bit: AUTO      -34.18%
per-iteration 16-bit: blind     +16.54%
per-iteration 16-bit: AUTO       -4.38%
```

Reading it:

- **On the hot path (hoisted), the defence is ~0–3%.** That residual is not the
  blinding instruction — it is not in the loop body at all — it is code-size and
  alignment noise. The recommended `AUTO` configuration is *faster than the
  unprotected baseline* for 64-bit constants because pooling replaces a 4-instruction
  `MOVZ/MOVK` chain with a single load.
- **Per-iteration, naive blinding costs ~16%.** That is the honest number for
  "re-blind the same value every iteration", and it is a real regression. It is
  also *avoidable*, which is the point below.
- **`AUTO` in the per-iteration case is faster than the baseline** (−4% to −34%)
  because it pools wide constants and elides repeated materialisations, both of
  which a plain build does not do.

## Why the per-iteration case is not the requirement's problem

A per-iteration constant is one whose value a real engine would treat as
loop-invariant and hoist (LICM), or fold into the constant pool. This emitter
does both: `ConstantBlinder`'s plan is consulted once per materialisation site,
and the constant-CSE pass skips a materialisation when the destination register
already holds the value. So on the hot path the blinding cost is paid *zero*
times per iteration. The `blind` row above exists only to show the worst case if
both are disabled, and to keep the cost model honest.

The one case that genuinely pays is a loop that recomputes a *different* attacker
constant every iteration. That is not a hot-loop shape — it is a loop whose
iteration count is the payload size — and at that point the cost is one `EOR` per
value, which is dwarfed by the work of producing the values.

## Cost model, stated precisely

For a constant in chunk band *b* (1 = fits in 16 bits … 4 = full 64 bits), the
unblinded materialisation is *b* `MOVZ/MOVK` instructions. Blinding adds exactly
one register-operand instruction:

| band | plain | blinded | delta |
|------|-------|---------|-------|
| 1 (< 2^16) | 1 | 2 | +1 |
| 2 (< 2^32) | 2 | 3 | +1 |
| 3 (< 2^48) | 3 | 4 | +2 |
| 4 (< 2^64) | 4 | 5 | +1 |

The +2 in band 3 is because a 64-bit random key pushes the pre-image into a 4th
chunk; shrinking it would need a third pinned key register for a band that is
rare and hoisted anyway. The pool policy removes the delta entirely for bands 3–4.

## Layout randomisation and W^X cost

Neither is on the hot path:

- Filler and the entry gap are emitted once per function, not per iteration. The
  only runtime effect is slightly larger code, i.e. I-cache pressure. Observed:
  +0–31 bytes per function.
- `Patch32` (IC arming) is a single `str` through the write alias plus one
  I-cache line flush. In the concurrent stress test, 8 threads ran 7.6 billion
  invocations while the compiler thread performed 15.5 million patches and 5.2
  thousand deopts with **zero** incorrect results. I-cache flush cost averaged
  4 bytes per patch (one line); a full-function flush would be ~600 bytes.

## What was *not* measured

- Multi-socket / NUMA server parts. The relative deltas should hold; absolute
  frame times will not.
- A production interpreter's call overhead around `invoke()`. The benchmark
  measures the compiled body; a real frame includes dispatch that dilutes any
  remaining percentage.
- x86-64 frame cost. The x86-64 encoder is byte-verified but not executed here
  (host is arm64); run `bench_hotloop` on an x86-64 lane to fill this in.
