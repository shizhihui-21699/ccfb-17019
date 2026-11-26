#include "jit/ic.h"

#include "jit/a64_encoder.h"

namespace jit {

const char* IcStateName(IcState s) {
  switch (s) {
    case IcState::kUninitialized: return "uninit";
    case IcState::kMonomorphic: return "mono";
    case IcState::kMegamorphic: return "mega";
  }
  return "?";
}

// Unconditional `b .generic`.
bool InlineCache::SetBranchUnconditional() {
  const int32_t delta = static_cast<int32_t>(layout_.generic_off) -
                        static_cast<int32_t>(layout_.branch_off);
  return region_->Patch32(layout_.branch_off, A64_B(delta));
}

// `b.ne .generic` (cond NE = 1).
bool InlineCache::SetBranchCompare() {
  const int32_t delta = static_cast<int32_t>(layout_.generic_off) -
                        static_cast<int32_t>(layout_.branch_off);
  return region_->Patch32(layout_.branch_off, A64_BCond(/*NE=*/1, delta));
}

bool InlineCache::SetCmpTag(uint32_t tag) {
  return region_->Patch32(
      layout_.cmp_off,
      A64_CmpImm(static_cast<uint32_t>(layout_.tag_reg), tag & 0xFFFu, false,
                 /*is64=*/false));
}

bool InlineCache::Arm(uint32_t tag) {
  if (state_.load(std::memory_order_acquire) == IcState::kMegamorphic) {
    return false;  // terminal: a polymorphic stub owns this site now
  }
  // Step 1: route everything to the generic path (idempotent, always safe).
  if (!SetBranchUnconditional()) return false;
  // Step 2: install the new tag.  Safe: still routed generic.
  if (!SetCmpTag(tag)) return false;
  // Step 3: arm.  One atomic word.  From here, tag -> fast, anything -> generic.
  if (!SetBranchCompare()) return false;
  expected_tag_ = tag;
  state_.store(IcState::kMonomorphic, std::memory_order_release);
  return true;
}

bool InlineCache::Deopt() {
  if (!SetBranchUnconditional()) return false;
  state_.store(IcState::kUninitialized, std::memory_order_release);
  return true;
}

bool InlineCache::DegradeToMegamorphic() {
  if (!SetBranchUnconditional()) return false;
  state_.store(IcState::kMegamorphic, std::memory_order_release);
  return true;
}

}  // namespace jit
