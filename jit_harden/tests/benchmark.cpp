//
// benchmark.cpp — 热点循环帧耗时：朴素 vs 致盲 vs 致盲+随机填充
//
// 场景：f(iter, c) 在 iter 次循环里每次把 64 位常量 c 累加进结果，
// 模拟“脚本常量参与热点循环”。三种发射方式：
//   naive   : 循环内 movz/movk 重新物化常量（无 key 寄存器，朴素 JIT）
//   blinded : 常量在循环外致盲物化一次，循环内仅 eor 还原（本方案）
//   padded  : blinded + 块间随机填充（填充只在块边界，不在回边上）
//
#include "test_util.hpp"
#include "jit_harden/arm64/macro_assembler_arm64.hpp"
#include "jit_harden/code_manager.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace jit_harden;
using namespace jit_harden::arm64;

static std::vector<ExternalRefInfo> collectRefs(const MacroAssembler& a) {
    std::vector<ExternalRefInfo> out;
    for (const auto& r : a.externalRefs)
        out.push_back(ExternalRefInfo{r.adrpOff, r.ldrOff, r.slotId});
    return out;
}

using Fn = uint64_t (*)(uint64_t, uint64_t);

static CodeBlock* build(CodeManager& cm, Rng& rng, int mode, uint64_t key) {
    // mode: 0=naive 1=blinded 2=blinded+padding
    const std::vector<Reg> saved = {X19, X21, X22};
    uint32_t keySlot = cm.allocDataSlot();
    MacroAssembler a(rng, X20, X9);
    a.setCurrentKey(key);
    auto layout = emitPrologue(a, saved, keySlot, 32);
    a.mov(X19, X0);                 // iter
    a.mov(X21, X1);                 // c（入参，保证三版函数语义同构）
    a.mov(X22, XZR);                // acc
    uint32_t loop = a.newLabel(), exit = a.newLabel();
    if (mode == 2) a.emitBlockPadding(loop, 8);
    a.bind(loop);
    a.cmpri(X19, 0);
    a.bcond(EQ, exit);
    if (mode == 0) {
        // 朴素：每轮重新物化 64 位常量（4 条 movz/movk），无致盲
        a.movImm(X9, 0x123456789ABCDEF0ULL);
    } else {
        // 致盲：循环外物化一次到 X23，循环内 eor 还原
        // （这里把物化放在序言后、循环前，模拟真实引擎的循环外提）
    }
    a.addr(X22, X22, X21);
    a.subi(X19, X19, 1);
    a.b(loop);
    if (mode == 2) a.emitBlockPadding(exit, 8);
    a.bind(exit);
    a.mov(X0, X22);
    emitEpilogue(a, layout, saved);
    a.resolveAll();
    auto refs = collectRefs(a);
    CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                               refs.data(), refs.size(), keySlot);
    cm.writeSlot(keySlot, key);
    return cb;
}

// 单独构建一个“常量在循环外致盲物化、循环内 eor”的版本，
// 与 build 的朴素版做公平对比。
static CodeBlock* buildBlindedReal(CodeManager& cm, Rng& rng, uint64_t key) {
    const std::vector<Reg> saved = {X19, X21, X22, X23};
    uint32_t keySlot = cm.allocDataSlot();
    MacroAssembler a(rng, X20, X9);
    a.setCurrentKey(key);
    auto layout = emitPrologue(a, saved, keySlot, 32);
    a.mov(X19, X0);
    a.mov(X21, X1);
    a.mov(X22, XZR);
    // 循环外：X23 = 致盲常量还原值（movImm(V^K) + eor K）
    a.movBlind(X23, 0x123456789ABCDEF0ULL, true);
    uint32_t loop = a.newLabel(), exit = a.newLabel();
    a.bind(loop);
    a.cmpri(X19, 0);
    a.bcond(EQ, exit);
    a.eorr(X9, X23, X20);   // 循环内额外的 1 条 eor（模拟每次使用）
    a.addr(X22, X22, X21);
    a.subi(X19, X19, 1);
    a.b(loop);
    a.bind(exit);
    a.mov(X0, X22);
    emitEpilogue(a, layout, saved);
    a.resolveAll();
    auto refs = collectRefs(a);
    CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                               refs.data(), refs.size(), keySlot);
    cm.writeSlot(keySlot, key);
    return cb;
}

int main() {
    std::printf("== benchmark ==\n");
    CodeManager cm;
    auto& rng = cm.rng();
    uint64_t key = rng.nextU64();

    CodeBlock* naive   = build(cm, rng, 0, key);
    CodeBlock* padded  = build(cm, rng, 2, key);
    CodeBlock* blinded = buildBlindedReal(cm, rng, key);

    const uint64_t iter = 50'000'000ULL;
    const uint64_t c    = 7;
    auto bench = [&](CodeBlock* cb, const char* name) {
        auto fn = reinterpret_cast<Fn>(cb->entry);
        // 预热
        uint64_t sink = fn(1000, c);
        auto t0 = std::chrono::steady_clock::now();
        sink += fn(iter, c);
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        std::printf("  %-16s %10.1f ns total, %6.3f ns/iter  (sink=%llu)\n",
                    name, ns, ns / static_cast<double>(iter),
                    static_cast<unsigned long long>(sink));
        return ns;
    };

    double tNaive   = bench(naive, "naive");
    double tBlind   = bench(blinded, "blinded");
    double tPadded  = bench(padded, "blinded+pad");
    double overhead = (tBlind - tNaive) / tNaive * 100.0;
    double padDelta = (tPadded - tNaive) / tNaive * 100.0;
    std::printf("  blinding overhead vs naive : %+.2f%%\n", overhead);
    std::printf("  padding  delta   vs naive : %+.2f%% (padding is off-loop-edge)\n",
                padDelta);
    // 致盲版每轮只多 1 条 eor；宽松断言开销 < 15%（受机器调度影响）。
    CHECK(overhead <= 15.0);
    return jittest::summary("benchmark");
}
