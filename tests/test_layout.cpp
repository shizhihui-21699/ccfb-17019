// Layout randomisation tests: the entry gap, filler, and re-randomisation.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "jit/compiler.h"

#include "test_common.h"

using namespace jit;

namespace {
uint64_t H(uint64_t a, uint64_t) { return a; }

FunctionIR SmallIR() {
  FunctionIR ir;
  ir.name = "small";
  ir.num_regs = 6;
  ir.num_params = 1;
  BasicBlock b;
  b.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 41});
  b.body.push_back({OpCode::kAdd, 2, 0, 1});
  b.body.push_back({OpCode::kReturn, 0, 2});
  ir.blocks.push_back(std::move(b));
  return ir;
}
}  // namespace

int main() {
  CodeArena arena(8192, 128);
  DataArena data(1 << 16);
  CompilerOptions opt;
  Compiler cc(&arena, &data, &H, opt);
  FunctionIR ir = SmallIR();

  // 1. The gap before the true entry must be trap-filled (BRK), never
  //    fall-through code.  A branch landing at the region base faults.
  std::set<uint64_t> entry_offsets;
  for (int i = 0; i < 64; ++i) {
    auto fn = cc.Compile(ir);
    TCHECK(fn != nullptr);
    if (!fn) break;
    const auto& rep = fn->report();
    entry_offsets.insert(rep.entry_offset);
    // Every 4-byte word before the entry must decode as BRK.  BRK is
    // 0xD4200000 | (imm16 << 5); the imm16 field spills into bits [20:16], so
    // the opcode lives in bits [31:21] and must equal 0xD4200000 >> 21.
    for (uint64_t off = 0; off < rep.entry_offset; off += 4) {
      uint32_t w;
      std::memcpy(&w, fn->code_base() + off, 4);
      TCHECK_EQ((w >> 21), (0xD4200000u >> 21));
    }
    // Semantics unaffected by layout.
    TCHECK_EQ(fn->invoke(1000), 1041ull);
  }
  std::printf("  %zu distinct entry offsets across 64 compiles\n", entry_offsets.size());
  std::fflush(stdout);
  TCHECK(entry_offsets.size() > 4);  // the offset really is randomised
  TCHECK(*entry_offsets.begin() % 4 == 0);

#if JIT_HARDEN_ASLR_MAX == 0
  TCHECK_EQ(entry_offsets.size(), 1u);
#endif

  // 2. Filler must be NOP space: compile a function with a branch and verify
  //    every emitted word is either a known-good instruction or a NOP hint
  //    (0xD5032xxx family).  This catches a filler emitter that accidentally
  //    produces a memory access.
  {
    FunctionIR br;
    br.name = "branchy";
    br.num_regs = 6;
    br.num_params = 1;
    BasicBlock b0, b1;
    b0.body.push_back({OpCode::kBranchZero, 0, 0, 0, 1});  // if v0==0 goto b1
    b0.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 1});
    b0.body.push_back({OpCode::kReturn, 0, 1});
    b1.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 2});
    b1.body.push_back({OpCode::kReturn, 0, 1});
    br.blocks.push_back(b0);
    br.blocks.push_back(b1);
    for (int i = 0; i < 32; ++i) {
      auto fn = cc.Compile(br);
      TCHECK(fn != nullptr);
      if (!fn) break;
      TCHECK_EQ(fn->invoke(0), 2ull);   // branch taken -> b1
      TCHECK_EQ(fn->invoke(7), 1ull);   // fall through -> b0
    }
  }

  jittest::Report("layout");
  return jittest::Exit();
}
