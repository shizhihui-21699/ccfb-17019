// jit-harden: per-function code layout randomisation and random filler.
//
// GOAL
//   Spraying depends on knowing *where* a chosen immediate will land.  Even with
//   perfect constant blinding, a deterministic layout lets an attacker line up a
//   gadget at a fixed offset from a known entry.  Layout randomisation adds two
//   independent sources of uncertainty:
//
//     (1) a random byte offset (a multiple of 4) between the function entry and
//         its first executable instruction, and between basic blocks;
//     (2) random *filler* instructions whose bytes are drawn at compile time
//         from a family of semantically inert instructions, so the byte pattern
//         a spray hopes to cross is itself unpredictable.
//
//   Both are per-function, drawn from the thread-local RandomSource, and both
//   are re-derived whenever a function is recompiled (e.g. after a deopt).
//
// WHAT FILLER CANNOT BE
//   Filler is *executed* unless it sits behind an unconditional branch.  Two
//   families are used:
//     * Trailing filler after a terminal instruction (RET/B/BR): the bytes are
//       never fetched, so any 4-byte value is safe *and* never appears because
//       we only place it after `ret`, i.e. off the hot path and unreachable.
//       We still restrict it to NOP-family encodings so a stray fallthrough
//       (mis-predicted branch into it) does not fault under a hardened ABL.
//     * Inline filler in straight-line code: only true NOP-space encodings
//       (PACIASP-family we avoid; we use the architecturally-hinted NOP space:
//       NOP, and the unallocated hint space HINT #n, which execute as NOP on
//       every implemented core).  This keeps semantics exact.
//
//   The unallocated HINT encodings (0xD503201F | (imm<<5) with imm in the
//   reserved range) are guaranteed to execute as NOP, so the *bytes* vary while
//   behaviour does not.  That is exactly what we want: the byte stream is
//   random, the instruction stream is a no-op.
#pragma once

#include <cstdint>
#include <vector>

#include "jit/a64_encoder.h"
#include "jit/config.h"
#include "jit/rng.h"

namespace jit {

// A semantically-inert filler instruction with varying bytes.
//
// The obvious idea — pick a random word from the HINT encoding space — is
// WRONG and was caught by an intermittent SIGILL during testing: that space is
// not all unallocated.  It contains PACIASP (0xD503233F), AUTIASP, BTI
// (0xD503245F) and the other pointer-authentication hints.  Emitting those as
// "filler" corrupts or checks x30 and faults.
//
// The safe family is instructions that provably do nothing and touch no
// architecturally-observable state except a register with its own value:
//
//   NOP                 (0xD503201F)
//   ADD Xn, Xn, #0      (0x91000000 | rn<<5 | rn)   -- adds zero to itself
//
// Both are guaranteed no-ops on every AArch64 implementation.  Varying the
// register number between r9..r15 gives 7 distinct byte patterns times NOP,
// which is enough to break byte-pattern assumptions.  Position and count are
// also randomised by the caller, which is what actually defeats fixed-offset
// gadgets.
inline uint32_t RandomNopHint(RandomSource& r) {
  // 0 = NOP, 1..7 = ADD Xn, Xn, #0 for Xn in r9..r15.
  const uint32_t pick = r.below(8);
  if (pick == 0) return 0xD503201Fu;                      // NOP
  const uint32_t n = 9u + (pick - 1u);                    // x9..x15
  return 0x91000000u | (n << 5) | n;                      // add Xn, Xn, #0
}

// Random filler of `max_insns` NOP-space instructions.  Called at the start of a
// function (before the prologue) and at basic-block boundaries that are not
// targets of a fallthrough.  Returns instructions emitted.
uint32_t EmitRandomFiller(CodeBuffer& buf, RandomSource& r, uint32_t max_insns);

// Layout plan for one function.  Computed once, before emission, from the
// thread-local RNG, then honoured by the emitter.
struct LayoutPlan {
  uint32_t entry_pad_insns = 0;   // NOP hints between entry and prologue
  uint32_t bb_pad_max_insns = 0;  // max filler per basic block
  uint32_t pool_gap_insns = 0;    // filler between last insn and pool

  static LayoutPlan Generate(RandomSource& r) {
    LayoutPlan p;
#if JIT_HARDEN_PAD_MAX > 0
    p.entry_pad_insns = r.below(JIT_HARDEN_PAD_MAX + 1);
    p.bb_pad_max_insns = r.below(JIT_HARDEN_PAD_MAX + 1);
    p.pool_gap_insns = r.below(JIT_HARDEN_PAD_MAX + 1);
#endif
    return p;
  }
};

}  // namespace jit
