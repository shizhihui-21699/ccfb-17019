// End-to-end compiler semantics under hardening: branches, loops, calls, ICs,
// recompilation.  Each function is *executed* and checked against an
// interpreter reference, with hardening fully on.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "jit/compiler.h"

#include "test_common.h"

using namespace jit;

namespace {

uint64_t g_helper_arg = 0;
uint64_t H(uint64_t a, uint64_t b) {
  g_helper_arg = a;
  return a * 2 + b;
}

// A register-machine reference interpreter for the same IR, so the test does
// not just check the compiler against itself.
uint64_t Interpret(const FunctionIR& ir, uint64_t a0) {
  uint64_t v[8] = {0};
  v[0] = a0;
  size_t pc = 0;
  for (int steps = 0; steps < 100000; ++steps) {
    if (pc >= ir.blocks.size()) return ~0ull;
    const BasicBlock& b = ir.blocks[pc];
    size_t next = pc + 1;
    bool jumped = false;
    for (const Instr& in : b.body) {
      switch (in.op) {
        case OpCode::kConst: v[in.dst] = in.imm; break;
        case OpCode::kAdd: v[in.dst] = v[in.a] + v[in.b]; break;
        case OpCode::kSub: v[in.dst] = v[in.a] - v[in.b]; break;
        case OpCode::kMul: v[in.dst] = v[in.a] * v[in.b]; break;
        case OpCode::kXor: v[in.dst] = v[in.a] ^ v[in.b]; break;
        case OpCode::kLoadField:
          v[in.dst] = *reinterpret_cast<uint64_t*>(v[in.a] + in.imm);
          break;
        case OpCode::kIcCheck: v[in.dst] = *reinterpret_cast<uint32_t*>(v[in.a]); break;
        case OpCode::kBranchZero:
          if (v[in.a] == 0) { pc = in.target_block; jumped = true; }
          break;
        case OpCode::kJump: pc = in.target_block; jumped = true; break;
        case OpCode::kReturn: return v[in.a];
        case OpCode::kCallHelper: v[in.dst] = H(v[in.a], in.helper); break;
      }
      if (jumped) break;
    }
    if (!jumped) pc = next;
  }
  return ~0ull;
}

struct Case {
  const char* name;
  FunctionIR ir;
};

// A loop: sum 1..n with a wide constant folded in, exercising backward branches.
FunctionIR LoopIR() {
  FunctionIR ir;
  ir.name = "loop";
  ir.num_regs = 6;
  ir.num_params = 1;  // v0 = n
  //   pre:  i=0 (v1); acc=0 (v2); step=1 (v3); goto head
  //   head: if n-i == 0 goto done
  //   body: acc += i*WIDE; i += step; goto head
  //   done: return acc
  BasicBlock pre, head, body, done;
  pre.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 0});  // i
  pre.body.push_back({OpCode::kConst, 2, 0, 0, 0, 0, 0});  // acc
  pre.body.push_back({OpCode::kConst, 3, 0, 0, 0, 0, 1});  // step
  pre.body.push_back({OpCode::kJump, 0, 0, 0, /*target=*/1});

  head.body.push_back({OpCode::kSub, 5, 0, 1});            // v5 = n - i
  head.body.push_back({OpCode::kBranchZero, 0, 5, 0, /*target=*/3});

  body.body.push_back({OpCode::kConst, 4, 0, 0, 0, 0, 0x1122334455667788ull});
  body.body.push_back({OpCode::kMul, 4, 1, 4});            // v4 = i * WIDE
  body.body.push_back({OpCode::kAdd, 2, 2, 4});            // acc += v4
  body.body.push_back({OpCode::kAdd, 1, 1, 3});            // i += step
  body.body.push_back({OpCode::kJump, 0, 0, 0, /*target=*/1});

  done.body.push_back({OpCode::kReturn, 0, 2});
  ir.blocks = {pre, head, body, done};
  return ir;
}

void RunAll(const FunctionIR& ir, const char* name, uint64_t arg_lo,
            uint64_t arg_hi) {
  CodeArena arena(1 << 16, 256);
  DataArena data(1 << 16);
  CompilerOptions opt;  // hardening defaults: all on
  Compiler cc(&arena, &data, &H, opt);
  auto fn = cc.Compile(ir);
  TCHECK(fn != nullptr);
  if (!fn) return;
  for (uint64_t a = arg_lo; a <= arg_hi; ++a) {
    const uint64_t want = Interpret(ir, a);
    const uint64_t got = fn->invoke(a);
    if (got != want) {
      std::printf("  %s: invoke(%llu) = %llu, want %llu\n", name,
                  (unsigned long long)a, (unsigned long long)got,
                  (unsigned long long)want);
      ++jittest::failures();
    }
  }
}

}  // namespace

int main() {
  CodeArena arena(1 << 16, 256);
  DataArena data(1 << 16);
  CompilerOptions opt;
  Compiler cc(&arena, &data, &H, opt);

  // 1. Loops with a wide constant, over many iterations and many recompiles
  //    (each with a fresh key and layout).
  {
    FunctionIR loop = LoopIR();
    for (int r = 0; r < 8; ++r) {
      auto fn = cc.Compile(loop);
      TCHECK(fn != nullptr);
      if (!fn) break;
      for (uint64_t n = 0; n < 20; ++n) {
        const uint64_t want = Interpret(loop, n);
        TCHECK_EQ(fn->invoke(n), want);
      }
    }
  }

  // 2. Helper calls inside hardened code.
  {
    FunctionIR ir;
    ir.name = "call";
    ir.num_regs = 6;
    ir.num_params = 1;
    BasicBlock b;
    b.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 5});
    b.body.push_back({OpCode::kCallHelper, 2, 0, 0, 0, /*helper=*/7});
    b.body.push_back({OpCode::kReturn, 0, 2});
    ir.blocks.push_back(std::move(b));
    RunAll(ir, "call", 0, 10);
  }

  // 3. IC: armed and unarmed paths both produce correct values.
  {
    FunctionIR ir;
    ir.name = "ic";
    ir.num_regs = 6;
    ir.num_params = 2;
    BasicBlock fast, generic;
    fast.body.push_back({OpCode::kIcCheck, 2, 0, 0, /*target=*/1});
    fast.body.push_back({OpCode::kConst, 3, 0, 0, 0, 0, 0xAAAA});
    fast.body.push_back({OpCode::kReturn, 0, 3});
    generic.body.push_back({OpCode::kConst, 3, 0, 0, 0, 0, 0xBBBB});
    generic.body.push_back({OpCode::kReturn, 0, 3});
    ir.blocks = {fast, generic};
    auto fn = cc.Compile(ir);
    TCHECK(fn != nullptr);
    if (fn) {
      alignas(8) uint64_t obj[2] = {7, 0};
      TCHECK_EQ(fn->invoke(reinterpret_cast<uint64_t>(obj), 0), 0xBBBBull);
      TCHECK(fn->ArmIc(0, 7));
      TCHECK_EQ(fn->invoke(reinterpret_cast<uint64_t>(obj), 0), 0xAAAAull);
      obj[0] = 9;
      TCHECK_EQ(fn->invoke(reinterpret_cast<uint64_t>(obj), 0), 0xBBBBull);
      fn->DeoptAll();
      TCHECK(fn->invalid());
      obj[0] = 7;
      TCHECK_EQ(fn->invoke(reinterpret_cast<uint64_t>(obj), 0), 0xBBBBull);
    }
  }

  // 4. Recompile frees the old region and produces a working function.
  {
    FunctionIR ir = LoopIR();
    auto a = cc.Compile(ir);
    TCHECK(a != nullptr);
    if (a) {
      auto b = cc.Recompile(ir, a.get());
      TCHECK(b != nullptr);
      if (b) TCHECK_EQ(b->invoke(10), Interpret(ir, 10));
    }
  }

  jittest::Report("compiler");
  return jittest::Exit();
}
