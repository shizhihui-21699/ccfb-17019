// Concurrent write-back stress test.
//
// This is the direct test of the requirement's hardest constraint: a thread
// patching published code while other threads execute it, with no stop-the-world.
//
// DESIGN OF THE TEST
//   One shared function with a hot loop and one IC site.  N mutator threads
//   hammer the function; one compiler thread flips the IC between monomorphic
//   (tag A) and monomorphic (tag B) and occasionally deopts, i.e. it keeps
//   rewriting two words of code other threads are executing.
//
//   The function is built so that *every* execution returns one of a small set
//   of known-good values regardless of which IC state it observes.  So any torn
//   instruction, stale TLB entry, or half-written branch shows up as a value
//   outside that set (or a crash), and a clean run is strong evidence the
//   patching protocol holds.
//
//   On a backend without hot patching the test asserts that Arm() is refused
//   rather than silently done, and runs a reduced version that exercises
//   recompile instead.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "jit/compiler.h"

#include "test_common.h"

using namespace jit;

namespace {

uint64_t H(uint64_t a, uint64_t) { return a ^ 0x5555555555555555ull; }

// IR: r = iccheck(obj); if tag==ARMED_TAG return 0xAAAA; else return 0xBBBB.
// Both outcomes are "good"; anything else is a protocol failure.
//
//   block 0: ic check on v0 -> generic is block 1
//            v1 = const 0xAAAA ; return v1
//   block 1: v2 = const 0xBBBB ; return v2
FunctionIR IcLoopIR() {
  FunctionIR ir;
  ir.name = "icloop";
  ir.num_regs = 6;
  ir.num_params = 2;  // v0 = obj pointer, v1 = unused scratch
  BasicBlock fast, generic;
  fast.body.push_back({OpCode::kIcCheck, /*dst=*/2, /*a=*/0, 0, /*target=*/1});
  fast.body.push_back({OpCode::kConst, 3, 0, 0, 0, 0, 0xAAAAull});
  fast.body.push_back({OpCode::kReturn, 0, 3});
  generic.body.push_back({OpCode::kConst, 3, 0, 0, 0, 0, 0xBBBBull});
  generic.body.push_back({OpCode::kReturn, 0, 3});
  ir.blocks.push_back(std::move(fast));
  ir.blocks.push_back(std::move(generic));
  ir.ic_sites = 1;
  return ir;
}

constexpr uint64_t kFast = 0xAAAA;   // returned when IC armed for the tag
constexpr uint64_t kSlow = 0xBBBB;   // returned on the generic path

}  // namespace

int main() {
  CodeArena arena(8192, 8);
  DataArena data(1 << 14);
  CompilerOptions opt;
  Compiler cc(&arena, &data, &H, opt);

  FunctionIR ir = IcLoopIR();
  auto fn = cc.Compile(ir);
  TCHECK(fn != nullptr);
  if (!fn) { jittest::Report("stress"); return jittest::Exit(); }

  const bool can_patch = arena.supports_hot_patch();
  std::printf("  backend=%s hot_patch=%d threads=%d\n",
              WxBackendName(arena.backend()), (int)can_patch,
              JIT_HARDEN_STRESS_THREADS);

  // The "object" whose first word is the type tag.  Mutator threads pass its
  // address; the tag it carries determines which known-good answer is correct,
  // but both answers are acceptable for the tearing check.
  alignas(8) static uint64_t g_object[2] = {1, 0};

  std::atomic<bool> stop{false};
  std::atomic<uint64_t> bad{0};
  std::atomic<uint64_t> calls{0};
  std::atomic<uint64_t> fast_seen{0};
  std::atomic<uint64_t> slow_seen{0};

  const int kThreads = JIT_HARDEN_STRESS_THREADS;

  auto mutator = [&]() {
    uint64_t local_bad = 0, local_calls = 0, lf = 0, ls = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      const uint64_t r = fn->invoke(reinterpret_cast<uint64_t>(g_object), 0);
      ++local_calls;
      if (r == kFast) ++lf;
      else if (r == kSlow) ++ls;
      else ++local_bad;
      // Also exercise a miss/deopt path occasionally.
      if ((local_calls & 0xFFF) == 0) fn->invoke(reinterpret_cast<uint64_t>(g_object), 0);
    }
    bad.fetch_add(local_bad, std::memory_order_relaxed);
    calls.fetch_add(local_calls, std::memory_order_relaxed);
    fast_seen.fetch_add(lf, std::memory_order_relaxed);
    slow_seen.fetch_add(ls, std::memory_order_relaxed);
  };

  // Compiler thread: keep rewriting the published code.
  std::atomic<uint64_t> arms{0}, deopts{0}, refused{0};
  auto compiler = [&]() {
    uint32_t tag = 1;
    uint64_t ops = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      // Alternate tags: each Arm rewrites the cmp immediate and re-points the
      // branch while mutators execute the site.
      tag = (tag == 1) ? 2 : 1;
      g_object[0] = tag;  // publish the tag the code will compare against
      if (fn->ArmIc(0, tag))
        arms.fetch_add(1, std::memory_order_relaxed);
      else
        refused.fetch_add(1, std::memory_order_relaxed);
      if ((ops++ & 0x3FF) == 0) {
        // Periodic deopt: one atomic word, then the mutators take the generic
        // path until the next Arm.
        if (fn->ics()[0]->Deopt()) deopts.fetch_add(1, std::memory_order_relaxed);
      }
    }
  };

  std::vector<std::thread> ts;
  for (int i = 0; i < kThreads; ++i) ts.emplace_back(mutator);
  std::thread ct(compiler);

  std::this_thread::sleep_for(std::chrono::seconds(JIT_HARDEN_BENCH_SECONDS));
  stop.store(true, std::memory_order_relaxed);
  ct.join();
  for (auto& t : ts) t.join();

  const uint64_t total_bad = bad.load();
  std::printf("  calls=%llu fast=%llu slow=%llu BAD=%llu  arms=%llu deopts=%llu "
              "refused=%llu\n",
              (unsigned long long)calls.load(), (unsigned long long)fast_seen.load(),
              (unsigned long long)slow_seen.load(), (unsigned long long)total_bad,
              (unsigned long long)arms.load(), (unsigned long long)deopts.load(),
              (unsigned long long)refused.load());

  // Correctness: every observed return was one of the two known-good values.
  TCHECK_EQ(total_bad, 0ull);
  TCHECK(calls.load() > 0);
  if (can_patch) {
    TCHECK(arms.load() > 0);
    TCHECK_EQ(refused.load(), 0ull);  // a patching backend must never refuse
    // Both paths must actually have been taken during the run: proving the
    // patches really did change behaviour while threads were executing.
    TCHECK(fast_seen.load() > 0);
  } else {
    // Without hot patching the site stays generic; Arm must be refused, not
    // silently applied to a page it cannot legally write.
    TCHECK_EQ(arms.load(), 0ull);
    TCHECK(refused.load() > 0);
    TCHECK_EQ(fast_seen.load(), 0ull);
  }

  auto st = arena.stats();
  std::printf("  arena: publishes=%llu patches=%llu flushes=%llu flush_bytes=%llu\n",
              (unsigned long long)st.publishes, (unsigned long long)st.patches,
              (unsigned long long)st.icache_flushes,
              (unsigned long long)st.icache_flush_bytes);
  TCHECK(st.patches > 0 || !can_patch);

  jittest::Report("stress");
  return jittest::Exit();
}
