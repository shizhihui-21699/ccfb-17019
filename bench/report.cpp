// jit_report: print the hardening posture and self-check results of this build.
//
// This is what an ops operator runs on a server node, and what a security
// reviewer reads to see *what the running binary actually enforces* rather than
// what the design document claims.  It is deliberately boring: fixed layout,
// stable field names, exit code 0 only if every invariant holds.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "jit/blinding.h"
#include "jit/code_arena.h"
#include "jit/compiler.h"
#include "jit/layout.h"

using namespace jit;

namespace {

int g_fail = 0;
void Check(bool ok, const char* what) {
  std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
  if (!ok) ++g_fail;
}

const char* Bool(bool b) { return b ? "yes" : "no"; }

uint64_t Helper(uint64_t a, uint64_t b) { return a + b; }

void Section(const char* name) {
  std::printf("\n== %s ==\n", name);
}

}  // namespace

int main() {
  std::printf("jit-harden posture report\n");
  std::printf("build: %s %s\n", __DATE__, __TIME__);

  Section("architecture");
#if JIT_ARCH_AARCH64
  std::printf("  host target: AArch64\n");
#else
  std::printf("  host target: x86-64\n");
#endif

  Section("policy (compile-time)");
  std::printf("  JIT_HARDEN_BLIND_COST   = %d\n", JIT_HARDEN_BLIND_COST);
  std::printf("  JIT_HARDEN_PAD_MAX      = %d\n", JIT_HARDEN_PAD_MAX);
  std::printf("  JIT_HARDEN_ASLR_MAX     = %d\n", JIT_HARDEN_ASLR_MAX);
  std::printf("  JIT_HARDEN_WX_MODE      = %d\n", JIT_HARDEN_WX_MODE);
  std::printf("  JIT_HARDEN_STRESS_THREADS = %d\n", JIT_HARDEN_STRESS_THREADS);
  Check(JIT_HARDEN_BLIND_COST >= 0, "constant blinding configured");
  Check(JIT_HARDEN_WX_MODE != 0, "W^X enforcement not disabled");

  Section("constant blinding");
  {
    ConstantBlinder::Keys k = ConstantBlinder::Keys::Generate();
    Check(k.k16 != 0, "16-bit key non-zero");
    Check(k.k64 != 0, "64-bit key non-zero");
    BlindingRegs regs{20, 19};
    ConstantBlinder b(k, regs);
    Check(b.active(), "blinder active with pinned registers");

    // Cost accounting across the bands.
    std::printf("  per-band instruction delta (blinded vs plain):\n");
    for (uint64_t v : {0x12ull, 0x1234ull, 0x12345678ull, 0x123456789Aull,
                       0x1122334455667788ull}) {
      auto p = b.plan(v);
      std::printf("    value 0x%-16llx band=%u plain=%u blinded=%u delta=%+d\n",
                  (unsigned long long)v, p.band, ConstantBlinder::buildInsnCount(v),
                  p.total_insns, p.delta);
      Check(p.delta <= JIT_HARDEN_BLIND_COST, "delta within policy budget");
    }
    // Every keyed plan must differ in its immediate bytes from the plain value.
    bool any_unblinded_leak = false;
    for (int i = 0; i < 64; ++i) {
      auto key = ConstantBlinder::Keys::Generate();
      ConstantBlinder bb(key, regs);
      for (uint64_t v : {0xDEADull, 0xCAFEull, 0x41414141ull}) {
        auto p = bb.plan(v);
        if (p.form == ConstantBlinder::Form::kPlain) any_unblinded_leak = true;
      }
    }
    Check(!any_unblinded_leak, "all sampled constants took a keyed/pool form");
  }

  Section("W^X");
  {
    const WxCapability& c = ProbeWx();
    std::printf("  selected backend : %s\n", WxBackendName(ActiveWxBackend()));
    std::printf("  hot patch capable: %s\n", Bool(c.supports_hot_patch));
    std::printf("  thread-local toggle: %s\n", Bool(c.thread_local_toggle));
    std::printf("  reason: %s\n", c.reason.c_str());
    Check(!c.reason.empty(), "backend probe produced a reason");
    if (JIT_HARDEN_WX_MODE != 0)
      Check(c.supports_hot_patch || ActiveWxBackend() == WxBackend::kFreshFlip,
            "no unsupported backend combination");
  }

  Section("end-to-end compile + execute");
  {
    CodeArena arena(1 << 16, 8);
    DataArena data(1 << 14);
    CompilerOptions opt;
    Compiler cc(&arena, &data, &Helper, opt);
    FunctionIR ir;
    ir.name = "report";
    ir.num_regs = 6;
    ir.num_params = 1;
    BasicBlock b;
    b.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, 0x1122334455667788ull});
    b.body.push_back({OpCode::kAdd, 2, 0, 1});
    b.body.push_back({OpCode::kReturn, 0, 2});
    ir.blocks.push_back(std::move(b));

    auto fn = cc.Compile(ir);
    Check(fn != nullptr, "compiled a function");
    if (fn) {
      const auto& r = fn->report();
      std::printf("  entry_offset=%llu prologue=%u body=%u pad=%u blinded=%u "
                  "pooled=%u delta=%u key=%s\n",
                  (unsigned long long)r.entry_offset, r.prologue_insns,
                  r.body_insns, r.layout_pad_insns, r.constants_blinded,
                  r.constants_pooled, r.blinding_delta_insns,
                  r.key_fingerprint.c_str());
      Check(r.wx_enforced, "W^X enforced for this compilation");
      bool correct = true;
      for (uint64_t x = 0; x < 200; ++x) {
        if (fn->invoke(x) != x + 0x1122334455667788ull) correct = false;
      }
      Check(correct, "generated code produces correct results");
      Check(r.constants_blinded + r.constants_pooled > 0,
            "the attacker-shaped constant was blinded or pooled");
    }
  }

  Section("summary");
  if (g_fail == 0) {
    std::printf("  ALL CHECKS PASSED\n");
  } else {
    std::printf("  %d CHECK(S) FAILED\n", g_fail);
  }
  return g_fail == 0 ? 0 : 1;
}
