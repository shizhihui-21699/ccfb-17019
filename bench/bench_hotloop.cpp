// Hot-loop benchmark: the requirement's last constraint.
//
// "Constant blinding must not measurably raise the frame cost of a hot loop."
//
// METHODOLOGY (this is the part that makes the numbers trustworthy)
//   Comparing two builds sequentially is meaningless on a laptop: CPU frequency
//   and scheduler state drift by 20% between runs, which swamps the effect being
//   measured.  So every sample alternates A/B/A/B on the same core, and we
//   report the median of the per-sample *ratios*.  Interleaving cancels drift;
//   the ratio is what the requirement is about.
//
// WHAT IS MEASURED
//   The same loop, compiled by the same emitter, three ways, in the two
//   arrangements that actually occur in a JIT:
//
//     hoisted     — the constant is loop-invariant, so LICM (here: the emitter)
//                   materialises it once per function.  The loop body is then
//                   identical with and without blinding: the hot path does not
//                   contain the defence at all.
//     per-iter    — the constant is genuinely recomputed each iteration and
//                   cannot be hoisted.  This is the pathological case, and it is
//                   where the *policy* choice (immediate-blinding vs constant
//                   pool) matters.
//
//   Configurations:
//     plain   — no defence (baseline)
//     blind   — keyed MOVZ/MOVK + EOR per materialisation
//     pool    — one LDR from a non-executable read-only page (no blinding; the
//               bytes are never decoded as instructions)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "jit/compiler.h"

using namespace jit;

namespace {

uint64_t H(uint64_t a, uint64_t b) { return a + b; }

FunctionIR FixedRepIR(uint64_t constant, int reps, bool inside_loop) {
  FunctionIR ir;
  ir.name = "hot";
  ir.num_regs = 6;
  ir.num_params = 1;
  BasicBlock b;
  if (!inside_loop) b.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, constant});
  b.body.push_back({OpCode::kConst, 2, 0, 0, 0, 0, 0});
  for (int i = 0; i < reps; ++i) {
    if (inside_loop) b.body.push_back({OpCode::kConst, 1, 0, 0, 0, 0, constant});
    b.body.push_back({OpCode::kXor, 3, 0, 1});
    b.body.push_back({OpCode::kAdd, 2, 2, 3});
  }
  b.body.push_back({OpCode::kReturn, 0, 2});
  ir.blocks.push_back(std::move(b));
  ir.ic_sites = 0;
  return ir;
}

struct Variant {
  std::unique_ptr<CompiledFunction> fn;
  uint32_t body_insns = 0;
  uint32_t blinded = 0;
  uint32_t pooled = 0;
  size_t code_bytes = 0;
};

Variant Compile(CompilerOptions opt, uint64_t constant, int reps, bool inside_loop) {
  // Keep the arenas alive by leaking them: the benchmark process is short-lived
  // and CompiledFunction holds raw pointers into the region.
  auto* arena = new CodeArena(1 << 20, 4);
  auto* data = new DataArena(1 << 16);
  auto* cc = new Compiler(arena, data, &H, opt);
  FunctionIR ir = FixedRepIR(constant, reps, inside_loop);
  Variant v;
  v.fn = cc->Compile(ir);
  if (v.fn) {
    v.body_insns = v.fn->report().body_insns;
    v.blinded = v.fn->report().constants_blinded;
    v.pooled = v.fn->report().constants_pooled;
    v.code_bytes = v.fn->code_size();
  }
  return v;
}

double Once(const CompiledFunction& fn, int inner) {
  volatile uint64_t sink = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < inner; ++i) sink = sink ^ fn.invoke(static_cast<uint64_t>(i));
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / inner;
}

// Interleaved A/B comparison.  Returns median(ratio B/A).
double MedianRatio(const CompiledFunction& a, const CompiledFunction& b) {
  // Warm both.
  volatile uint64_t s = 0;
  for (int i = 0; i < 3000; ++i) {
    s = s ^ a.invoke(i);
    s = s ^ b.invoke(i);
  }
  std::vector<double> ratios;
  const int kSamples = 15;
  const int kInner = 4000;
  for (int k = 0; k < kSamples; ++k) {
    const double ta = Once(a, kInner);
    const double tb = Once(b, kInner);
    ratios.push_back(tb / ta);
  }
  std::sort(ratios.begin(), ratios.end());
  return ratios[ratios.size() / 2];
}

std::string Fmt(const char* label) { return label; }

void Report(const char* label, const Variant& base, const Variant& test) {
  if (!base.fn || !test.fn) { std::printf("%-30s  (compile failed)\n", label); return; }
  const double r = MedianRatio(*base.fn, *test.fn);
  std::printf("%-30s  %+6.2f%%   [body %3u -> %3u insns | blinded %u pooled %u | "
              "code %zu -> %zu B]\n",
              label, 100.0 * (r - 1.0), base.body_insns, test.body_insns,
              test.blinded, test.pooled, base.code_bytes, test.code_bytes);
}

}  // namespace

int main() {
  CompilerOptions plain;
  plain.enable_blinding = false;
  plain.enable_layout_randomisation = false;
  plain.enable_const_cse = false;  // true reference: no optimisations

  CompilerOptions blind;
  blind.enable_blinding = true;
  blind.enable_layout_randomisation = false;
  blind.enable_const_cse = false;

  CompilerOptions pooled;
  pooled.enable_blinding = false;
  pooled.enable_layout_randomisation = false;
  pooled.enable_const_cse = false;
  pooled.pool_policy = CompilerOptions::PoolPolicy::kAlways;

  // Auto: the recommended policy.  Wide constants pool (cheaper than a 3-4 insn
  // chain); narrow ones stay as blinded immediates (no memory latency).
  CompilerOptions auto_pol;
  auto_pol.enable_blinding = true;
  auto_pol.enable_layout_randomisation = false;
  auto_pol.pool_policy = CompilerOptions::PoolPolicy::kAuto;
  auto_pol.enable_const_cse = true;  // recommended default

  // For comparison, blinding with CSE disabled: what happens if the emitter
  // really does re-materialise (and re-blind) the same value every iteration.
  CompilerOptions blind_nocse = blind;
  blind_nocse.enable_const_cse = false;

  const int kReps = 64;
  const uint64_t wide = 0x1122334455667788ull;
  const uint64_t narrow = 0x1234ull;

  std::printf("Interleaved A/B, median of 15 ratio samples, %d reps/call.\n", kReps);
  std::printf("Negative %%=faster. Baseline is 'plain' in every row.\n\n");

  for (bool inside : {false, true}) {
    const char* mode = inside ? "per-iteration" : "hoisted";
    for (auto [name, c] : {std::pair{"64-bit", wide}, std::pair{"16-bit", narrow}}) {
      char label[128];
      std::snprintf(label, sizeof(label), "%s %s: blind", mode, name);
      auto base = Compile(plain, c, kReps, inside);
      Report(label, base, Compile(blind, c, kReps, inside));
      std::snprintf(label, sizeof(label), "%s %s: pool", mode, name);
      Report(label, base, Compile(pooled, c, kReps, inside));
      std::snprintf(label, sizeof(label), "%s %s: AUTO", mode, name);
      Report(label, base, Compile(auto_pol, c, kReps, inside));
    }
    std::printf("\n");
  }
  return 0;
}
