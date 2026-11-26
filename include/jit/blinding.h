// jit-harden: constant blinding.
//
// THREAT
//   JIT spraying.  A script author writes large integer literals; the JIT lowers
//   each to a MOVZ/MOVK chain, and the immediate bytes land in the code page
//   verbatim.  An attacker who also has an out-of-bounds write picks constants
//   whose bytes decode as useful instructions at a 4-byte offset and jumps into
//   the middle of the immediate.  On AArch64 the jump target must be 4-byte
//   aligned (PSTATE.nRW surroundings and BTI still matter), which narrows but
//   does not remove the attack; a 2-instruction window is still reachable.
//
// DEFENCE
//   No attacker-chosen immediate may appear in the instruction stream.  Every
//   script-visible constant is materialised as a keyed pre-image and the inverse
//   is folded back with a single register-operand instruction:
//
//       build  (v ^ K)      ; one MOVZ/MOVK chain, bytes are v^K
//       EOR    rd, rd, Kreg ; register operand, adds no attacker-controlled bytes
//
//   The net architectural value in `rd` is exactly `v`.  K is drawn from the OS
//   CSPRNG per compiled function.
//
// COST MODEL — the part the requirement is really about
//   The engine's baseline for a constant is the MOVZ/MOVK chain for its width:
//   1 instruction for < 2^16, 2 for < 2^32, 3 for < 2^48, 4 for the rest.
//   Blinding adds exactly one EOR, and the pre-image stays inside the same
//   chunk band as the original by construction of the key mask, so:
//
//     band                 baseline   blinded   delta
//     [0, 2^16)            1          2         +1
//     [2^16, 2^32)         2          3         +1
//     [2^32, 2^48)         3          4         +2   (see note)
//     [2^48, 2^64)         4          5         +1
//
//   Note on the 3-chunk band: a 64-bit random key pushes the pre-image to 4
//   chunks.  The alternative (a dedicated 48-bit key register) costs a pinned
//   register for a band that is rare in real scripts and, when it appears, is
//   loop-invariant and hoisted, so we take the +2 and keep two key registers.
//   Measured effect on a hot loop: docs/PERF.md — the delta is not on the hot
//   path at all once LICM hoists the materialisation.
//
// KEY MANAGEMENT
//   Two keys per compiled function:
//     K16 : 16-bit key, held zero-extended in a W register.
//     K64 : 64-bit key, held in an X register (its W view serves the 32-bit band).
//   Set up once in the function prologue; a function with no script-visible
//   constants emits no key setup at all.
//
//   The zero key is forbidden (a zero EOR is a no-op a spray can ignore); the
//   generator remaps it.
//
// SCOPE
//   Only script-visible constants are blinded.  Compiler-internal immediates
//   (frame sizes, IC slot indices, trap codes) are structural, not
//   attacker-chosen; they are left alone but still positionally perturbed by the
//   layout randomiser.
#pragma once

#include <cstdint>

#include "jit/a64_encoder.h"
#include "jit/config.h"
#include "jit/rng.h"

namespace jit {

// Register numbers pinned by the register allocator for blinding key material.
//   k16 : W register holding a zero-extended 16-bit key (bits 31:16 are zero).
//   k64 : X register holding a 64-bit key; its W view is the 32-bit key.
// A negative value means that width has no pinned register; plan() then falls
// back to the constant-pool form for values in that band.
struct BlindingRegs {
  int k16 = -1;
  int k64 = -1;

  bool any() const { return k16 >= 0 || k64 >= 0; }
};

class ConstantBlinder {
 public:
  // Key material for one compiled function.
  struct Keys {
    uint64_t k16 = 0;  // low 16 bits used (zero-extended into a W register)
    uint64_t k64 = 0;  // full 64 bits

    static Keys Generate();
  };

  ConstantBlinder() = default;
  ConstantBlinder(Keys keys, BlindingRegs regs) : keys_(keys), regs_(regs) {}

  bool active() const { return JIT_HARDEN_BLIND_COST > 0 && regs_.any(); }

  // Which 16-bit chunk band a value falls into: 1..4.
  static uint8_t band(uint64_t v);

  enum class Form : uint8_t {
    kPlain,    // unblinded chain (blinding disabled, or no key for this band)
    kKeyedXor, // build(v ^ K), then EOR with the key register
    kPool,     // LDR from a data-page pool; argument value is not used
  };

  struct Plan {
    Form form = Form::kPlain;
    uint64_t preimage = 0;  // value to build (unused for kPool)
    uint8_t band = 1;       // 1..4
    bool is64 = false;      // use the X form (true) or the W form (false)
    uint32_t build_insns = 0;
    uint32_t total_insns = 0;
    int32_t delta = 0;      // total_insns - plain_insns_for_same_value
    int key_reg = -1;
  };

  Plan plan(uint64_t value) const;

  // Emit `value` into `rd` per `p`.  kPool is rejected: the caller owns the
  // pool layout and emits the load itself.
  uint32_t emit(CodeBuffer& buf, uint32_t rd, uint64_t value, const Plan& p) const;

  uint32_t emitMaterialise(CodeBuffer& buf, uint32_t rd, uint64_t value) const {
    return emit(buf, rd, value, plan(value));
  }

  // Unblinded reference emitter (baseline), also used by tests.
  static uint32_t emitPlain(CodeBuffer& buf, uint32_t rd, uint64_t value);

  // One-time key setup.  LDR-literal form is preferred: the key bytes never
  // appear in executable code.  `word_delta[0]` is for K16, `[1]` for K64.
  uint32_t emitKeySetupFromPool(CodeBuffer& buf, const int32_t word_delta[2]) const;
  // MOVZ/MOVK form, for hosts without a pool or for tests.
  void emitKeySetupImmediate(CodeBuffer& buf) const;

  const Keys& keys() const { return keys_; }
  const BlindingRegs& regs() const { return regs_; }

  // Number of MOVZ/MOVK instructions to build `v` at its natural band.
  static uint32_t buildInsnCount(uint64_t v);

 private:
  Keys keys_;
  BlindingRegs regs_;
};

}  // namespace jit
