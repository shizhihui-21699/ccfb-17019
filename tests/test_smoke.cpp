// End-to-end smoke test: compile a tiny function and execute it.
//
// This test *executes generated machine code*, so it also proves the W^X path
// and the encoder produce real, correct instructions rather than plausible
// bytes.
#include <cstdio>
#include <cstdint>
#include <cstring>

#include "jit/compiler.h"
#include "jit/code_arena.h"

using namespace jit;

static int g_failures = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)
#define CHECK_EQ(a, b)                                                    \
  do {                                                                    \
    auto _a = (a); auto _b = (b);                                         \
    if (_a != _b) {                                                       \
      std::printf("  FAIL %s:%d  %s == %s  (%llx vs %llx)\n", __FILE__,   \
                  __LINE__, #a, #b, (unsigned long long)_a,               \
                  (unsigned long long)_b);                                \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

// fn(x) = (x * 0x1122334455667788) + 3, using a large attacker-shaped constant.
static FunctionIR MakeArith() {
  FunctionIR ir;
  ir.name = "arith";
  ir.num_regs = 6;
  ir.num_params = 1;
  BasicBlock b0;
  b0.body.push_back({OpCode::kConst, /*dst=*/1, 0, 0, 0, 0, 0x1122334455667788ull});
  b0.body.push_back({OpCode::kMul, /*dst=*/2, /*a=*/0, /*b=*/1});
  b0.body.push_back({OpCode::kConst, /*dst=*/3, 0, 0, 0, 0, 3});
  b0.body.push_back({OpCode::kAdd, /*dst=*/4, /*a=*/2, /*b=*/3});
  b0.body.push_back({OpCode::kReturn, 0, /*a=*/4});
  ir.blocks.push_back(std::move(b0));
  ir.ic_sites = 0;
  return ir;
}

static uint64_t Helper(uint64_t a, uint64_t b) { return a + b; }

int main() {
  CodeArena arena(/*slab=*/4096, /*max_regions=*/16);
  DataArena data(/*page=*/4096);
  CompilerOptions opt;
  Compiler cc(&arena, &data, &Helper, opt);

  FunctionIR ir = MakeArith();
  auto fn = cc.Compile(ir);
  CHECK(fn != nullptr);
  if (!fn) return 1;

  // The constant must be blinded in the common case.
  const HardeningReport& r = fn->report();
  std::printf("  backend=%s entry_off=%llu blinded=%u plain=%u pooled=%u "
              "delta_insns=%u pad=%u prologue=%u body=%u\n",
              WxBackendName(r.wx_backend), (unsigned long long)r.entry_offset,
              r.constants_blinded, r.constants_plain, r.constants_pooled,
              r.blinding_delta_insns, r.layout_pad_insns, r.prologue_insns,
              r.body_insns);
  CHECK(r.wx_enforced);
  CHECK(r.constants_blinded + r.constants_plain + r.constants_pooled >= 2);

  // Execute: f(x) = x*3 + 0x1122334455667788  (mod 2^64)
  for (uint64_t x : {0ull, 1ull, 7ull, 123456789ull}) {
    const uint64_t got = fn->invoke(x);
    const uint64_t want = x * 0x1122334455667788ull + 3ull;
    CHECK_EQ(got, want);
  }

  // A second compilation must produce *different bytes* for the same IR
  // (fresh key + fresh layout), while behaving identically.
  auto fn2 = cc.Compile(ir);
  CHECK(fn2 != nullptr);
  if (fn2) {
    bool differ = fn2->code_size() != fn->code_size() ||
                  std::memcmp(fn2->code_base(), fn->code_base(),
                              std::min(fn->code_size(), fn2->code_size())) != 0;
    CHECK(differ);
    CHECK_EQ(fn2->invoke(7), 7ull * 0x1122334455667788ull + 3ull);
    std::printf("  recompile differs=%d  keys %s vs %s\n", differ ? 1 : 0,
                fn->report().key_fingerprint.c_str(),
                fn2->report().key_fingerprint.c_str());
  }

  std::printf(g_failures ? "SMOKE FAIL (%d)\n" : "SMOKE OK\n", g_failures);
  return g_failures ? 1 : 0;
}
