#include "jit/layout.h"

namespace jit {

uint32_t EmitRandomFiller(CodeBuffer& buf, RandomSource& r, uint32_t max_insns) {
  if (max_insns == 0) return 0;
  const uint32_t n = r.below(max_insns + 1);
  for (uint32_t i = 0; i < n; ++i) buf.emit32(RandomNopHint(r));
  return n;
}

}  // namespace jit
