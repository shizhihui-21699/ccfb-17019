// jit-harden: inline-cache and deoptimisation write-back.
//
// THE TENSION
//   Inline caches and deopts exist precisely because a JIT must rewrite code it
//   has already published, and they do it constantly: every site that goes
//   monomorphic, every bailout.  This is the case that makes naive W^X
//   (mprotect-to-RW on the executing page) unusable: other threads are executing
//   the page while the compiler wants to change a word in it.
//
// THE SITE
//   Each IC site is emitted as a guard plus a conditional branch to the generic
//   path, with the specialised path as the fall-through:
//
//       ldr   wT, [Rn]          ; load the receiver's type tag
//       cmp   wT, #<TAG>        ; <-- PATCH POINT 1 (immediate; the tag)
//       b.ne  .generic          ; <-- PATCH POINT 2 (the branch)
//       <specialised body>      ; fall-through when the tag matches
//     .generic:
//       <generic helper path>   ; always correct
//
//   Unarmed, PATCH POINT 2 holds an *unconditional* `b .generic`; armed, it
//   holds `b.ne .generic`.  Both target the same place — only the condition
//   differs — so arming is a one-word change.  The specialised body is never
//   entered unless the guard matched.
//
// WHY THIS IS RACE-FREE WITHOUT STOPPING THE WORLD
//   Two facts:
//     (1) The generic path is always correct.
//     (2) A single aligned 32-bit store is atomic on AArch64, and the dual-map
//         / Apple backends make that store visible to the executing alias
//         atomically (see code_arena.h).  A thread sees the whole old word or
//         the whole new word, never a torn instruction.
//
//   Every transition is ordered so that *every single-word intermediate state*
//   is safe:
//
//     ARM  (uninit -> mono, tag T):
//         POINT2 := b .generic          (already unarmed; still safe)
//         POINT1 := cmp wT, #T          (safe: still routed to generic)
//         POINT2 := b.ne .generic       <- atomic; from now on T takes fast path
//
//     REARM (T1 -> T2):
//         POINT2 := b .generic          (safe: everything goes generic)
//         POINT1 := cmp wT, #T2
//         POINT2 := b.ne .generic
//
//     DEOPT (mono -> generic):
//         POINT2 := b .generic          <- one atomic word
//
//   No intermediate state can run the specialised body with a tag it does not
//   match; the worst transient outcome is "took the slow path", which is a
//   performance event, never a correctness event.
//
// DEOPT IS NOT SPECIAL
//   A deopt is the one-word DEOPT transition plus a jump target for the
//   interpreter.  A thread already inside the specialised body is unaffected: it
//   finishes with the assumptions it entered with.  Invalidating a function for
//   *all* threads is a map swap (CompiledFunction::DeoptAll marking it invalid),
//   not a code edit.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "jit/code_arena.h"

namespace jit {

enum class IcState : uint8_t {
  kUninitialized = 0,  // failsafe generic path
  kMonomorphic = 1,    // guard passes for one tag
  kMegamorphic = 2,    // moved to a polymorphic stub; site always generic here
};

const char* IcStateName(IcState s);

// Offsets of a site's patch points within its region, filled in by the compiler
// as it emits.  All offsets are byte offsets into the Region.
struct IcSiteLayout {
  size_t cmp_off = 0;     // `cmp wT, #imm`
  size_t branch_off = 0;  // `b.ne` / `b` to the generic path
  size_t generic_off = 0; // region-relative target block offset
  uint8_t tag_reg = 0;    // W register number T
};

// One inline cache.  Mutated only by the compiler/profiler thread; other threads
// interact with it only indirectly, by executing the patched code.
class InlineCache {
 public:
  InlineCache() = default;
  InlineCache(Region* region, IcSiteLayout layout)
      : region_(region), layout_(layout) {}

  IcState state() const { return state_.load(std::memory_order_acquire); }

  // uninit/rearm -> monomorphic, assuming `tag`.  False if this backend cannot
  // hot-patch (the caller then leaves the site generic and records a fallback).
  bool Arm(uint32_t tag);

  // monomorphic -> generic, one atomic word.  Safe vs concurrent execution.
  bool Deopt();

  // monomorphic -> megamorphic; the site becomes permanently generic here.
  bool DegradeToMegamorphic();

  uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
  void note_hit() { hits_.fetch_add(1, std::memory_order_relaxed); }
  uint32_t expected_tag() const { return expected_tag_; }
  const IcSiteLayout& layout() const { return layout_; }

 private:
  bool SetBranchUnconditional();
  bool SetBranchCompare();
  bool SetCmpTag(uint32_t tag);

  Region* region_ = nullptr;
  IcSiteLayout layout_;
  std::atomic<IcState> state_{IcState::kUninitialized};
  uint32_t expected_tag_ = 0;
  std::atomic<uint64_t> hits_{0};
};

}  // namespace jit
