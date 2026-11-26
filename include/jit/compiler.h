// jit-harden: the compilation pipeline that assembles the four defences.
//
// This is a deliberately small but *complete* backend for a typed, expression-
// oriented scripting language — the shape a game's hot-path JIT actually has
// (arithmetic over tagged values, property loads through inline caches,
// branches, calls back to the runtime).  It exists to demonstrate, end to end,
// how blinding, W^X, layout randomisation and the IC/deopt protocol compose
// inside one emitter, and to be the thing the tests and benchmarks measure.
//
// IR
//   A function is a list of basic blocks; each block is a list of ops.  Values
//   are 64-bit; the runtime is responsible for tag checking.  Constants in the
//   IR are exactly the "attacker-chosen integers" from the threat model.
//
// REGISTER POLICY
//   The emitter uses a fixed, small allocation so the generated code is easy to
//   audit and the blinding key registers are never clobbered:
//     x19 = blinding key K64
//     x20 = blinding key K16 (W view)
//     x21 = accumulator / first temp
//     x22..x27 = further temps (callee-saved, so calls cannot clobber them)
//   The runtime callee-saved range x19..x28 is what we pin, so a call to the
//   interpreter helper cannot destroy key or accumulator state.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "jit/blinding.h"
#include "jit/code_arena.h"
#include "jit/ic.h"
#include "jit/layout.h"

namespace jit {

// ---------------------------------------------------------------------------
// IR
// ---------------------------------------------------------------------------
enum class OpCode : uint8_t {
  kConst,     // dst = imm (script-visible constant: gets blinded)
  kAdd,       // dst = a + b
  kSub,       // dst = a - b
  kMul,       // dst = a * b
  kXor,       // dst = a ^ b
  kLoadField, // dst = [obj + imm]  (imm is structural, small field offset)
  kIcCheck,   // guard on obj's tag at an inline cache site; dst = tag
  kBranchZero,// if a == 0 goto target
  kJump,      // goto target
  kReturn,    // return a
  kCallHelper,// call runtime helper index with arg a
};

struct Instr {
  OpCode op;
  uint8_t dst = 0;
  uint8_t a = 0;
  uint8_t b = 0;
  uint8_t target_block = 0;
  uint16_t helper = 0;
  uint64_t imm = 0;  // for kConst / kLoadField; for kConst this is attacker data
};

struct BasicBlock {
  std::vector<Instr> body;
};

struct FunctionIR {
  std::string name;
  uint8_t num_regs = 8;      // virtual registers v0..vN-1
  uint8_t num_params = 1;
  std::vector<BasicBlock> blocks;
  uint32_t ic_sites = 0;     // number of kIcCheck ops (for preallocation)
};

// ---------------------------------------------------------------------------
// Compiled function: owns its region and ICs, exposes an entry pointer.
// ---------------------------------------------------------------------------
struct HardeningReport {
  uint32_t constants_blinded = 0;
  uint32_t constants_plain = 0;
  uint32_t constants_pooled = 0;
  // Materialisations removed by common-subexpression elimination (the constant
  // was already live in the same register).  This is what keeps a hot loop from
  // re-paying the blindness cost every iteration.
  uint32_t constants_cse_elided = 0;
  uint32_t blinding_delta_insns = 0;   // total extra instructions vs plain
  uint32_t layout_pad_insns = 0;       // filler instructions emitted
  uint32_t prologue_insns = 0;
  uint32_t body_insns = 0;
  uint32_t ic_sites = 0;
  uint32_t pool_entries = 0;
  bool wx_enforced = false;
  WxBackend wx_backend = WxBackend::kFreshFlip;
  uint64_t entry_offset = 0;           // layout offset of real entry within region
  std::string key_fingerprint;         // first 6 hex of K64, for ops correlation
};

class CompiledFunction {
 public:
  CompiledFunction() = default;
  ~CompiledFunction() = default;

  // Signature of a compiled function in the demo engine:
  //   uint64_t fn(uint64_t a0, uint64_t a1, ...)   (up to 4 args in x0..x3)
  using EntryFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);

  EntryFn entry() const {
    return reinterpret_cast<EntryFn>(entry_ptr_);
  }
  const uint8_t* code_base() const { return code_base_; }
  size_t code_size() const { return code_size_; }

  const HardeningReport& report() const { return report_; }
  Region* region() const { return region_; }
  const std::vector<std::unique_ptr<InlineCache>>& ics() const { return ics_; }

  // Install a monomorphic assumption at IC `site`.  Safe against concurrent
  // execution; returns false if hot patching is unavailable and the site must
  // stay generic.
  bool ArmIc(size_t site, uint32_t tag);

  // Force a deopt of the whole function: all ICs to generic and the entry
  // marked invalid so the caller falls back to the interpreter for new
  // invocations.  Existing in-flight executions finish on their current path.
  void DeoptAll();
  bool invalid() const { return invalid_.load(std::memory_order_acquire); }

  // The runtime resolves calls through this map; see Compiler.
  uint64_t invoke(uint64_t a0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0) const;

 private:
  friend class Compiler;
  uint8_t* entry_ptr_ = nullptr;
  const uint8_t* code_base_ = nullptr;
  size_t code_size_ = 0;
  Region* region_ = nullptr;
  HardeningReport report_;
  std::vector<std::unique_ptr<InlineCache>> ics_;
  std::atomic<bool> invalid_{false};
  // Literal/pool base pointer, so the pool LDR-literal offsets stay valid even
  // if the region is a distinct mapping from the code.
  int32_t pool_delta_words_[2] = {0, 0};
};

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------
struct CompilerOptions {
  BlindingRegs blinding_regs{/*k16=*/20, /*k64=*/19};
  bool enable_blinding = true;
  bool enable_layout_randomisation = true;
  bool enable_pool = true;  // pool for key setup and for over-budget constants
  uint32_t pool_bytes = 512;

  // How to place script constants.  A constant in a read-only NON-EXECUTABLE
  // page is not spray material (its bytes are never decoded), so pooling needs
  // no blinding.  But an LDR has memory latency on the dependency chain while a
  // single MOVZ does not, so pooling is only a win for *wide* values, where it
  // replaces a 3-4 instruction MOVZ/MOVK chain.  Measured numbers in
  // docs/PERF.md.
  enum class PoolPolicy {
    kNever,   // materialise as (blinded) immediates
    kAlways,  // every constant via the pool
    kAuto,    // pool when the plain chain would be >= 3 insns (band >= 3),
              // blinded immediate otherwise.  Recommended.
  };
  PoolPolicy pool_policy = PoolPolicy::kNever;

  // Elide a constant materialisation when the destination register already
  // holds exactly that value (constant CSE).  Real JITs get this from LICM; the
  // effect on the hot path is the same and it is what keeps a loop that
  // re-states a literal from re-paying the blinding cost every iteration.
  bool enable_const_cse = true;
};

// A helper the generated code may call by index (e.g. "generic property get").
// The address is baked into the pool as a literal, never as an immediate in
// code, so it cannot be used as an absolute address gadget either.
using HelperFn = uint64_t (*)(uint64_t, uint64_t);

class Compiler {
 public:
  // `arena` must outlive the compiler.  `helper` resolves helper indices.
  Compiler(CodeArena* arena, DataArena* data, HelperFn helper,
           CompilerOptions opts);

  // Compile one function.  Returns nullptr on failure (arena full, etc.).
  std::unique_ptr<CompiledFunction> Compile(const FunctionIR& ir);

  // Recompile with a fresh key and layout (used after a hard deopt that wants
  // new blinding, or as periodic re-randomisation).  Frees the old region.
  std::unique_ptr<CompiledFunction> Recompile(const FunctionIR& ir,
                                              CompiledFunction* old);

  // Runtime helper registry (indices are baked into code as small immediates).
  uint64_t CallHelper(uint16_t index, uint64_t a, uint64_t b) const;

 private:
  CodeArena* arena_;
  DataArena* data_;
  HelperFn helper_;
  CompilerOptions opts_;
};

}  // namespace jit
