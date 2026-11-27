//
// test_wx.cpp — W^X 互斥、数据槽 IC 原子补丁、去优化
//
#include "test_util.hpp"
#include "jit_harden/arm64/macro_assembler_arm64.hpp"
#include "jit_harden/code_manager.hpp"

using namespace jit_harden;
using namespace jit_harden::arm64;

static std::vector<ExternalRefInfo> collectRefs(const MacroAssembler& a) {
    std::vector<ExternalRefInfo> out;
    for (const auto& r : a.externalRefs)
        out.push_back(ExternalRefInfo{r.adrpOff, r.ldrOff, r.slotId});
    return out;
}

// 两个 IC 目标：返回 11 / 返回 22。
static uint64_t icTargetA() { return 11; }
static uint64_t icTargetB() { return 22; }

int main() {
    std::printf("== test_wx ==\n");
    CodeManager cm;
    auto& rng = cm.rng();

    const char* modeName = cm.wxMode() == WxMode::MapJitThreadSwitch ? "MAP_JIT+thread-switch"
                         : cm.wxMode() == WxMode::DualMapping        ? "dual-mapping"
                         :                                              "mprotect+safepoint";
    std::printf("  W^X mode: %s\n", modeName);

    // ---------- 1. 代码页直接写必须触发保护异常 ----------
    {
        uint32_t keySlot = cm.allocDataSlot();
        MacroAssembler a(rng);
        a.nop(); a.ret();
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot);
        jittest::ScopedFaultGuard guard;
        bool faulted = false;
        if (setjmp(jittest::faultJmp()) == 0) {
            // MAP_JIT 执行态 / RX 别名 / mprotect 后的 RX 页：写即崩。
            volatile uint8_t* p = const_cast<volatile uint8_t*>(cb->entry);
            *p = 0x00;
        } else {
            faulted = true;
        }
        CHECK(faulted);
    }

    // ---------- 2. 数据槽 IC：补丁不改代码页，执行结果即时切换 ----------
    {
        uint32_t keySlot = cm.allocDataSlot();
        uint32_t icSlot  = cm.allocDataSlot();
        cm.writeSlot(icSlot, reinterpret_cast<uint64_t>(&icTargetA));

        MacroAssembler a(rng);
        // 无致盲常量，序言仍加载 key（保持寄存器约定一致）
        emitPrologue(a, keySlot, 32);
        a.callSlot(icSlot, X17);   // blr [icSlot]
        emitEpilogue(a, 32);
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot);
        using Fn = uint64_t (*)();
        auto fn = reinterpret_cast<Fn>(cb->entry);
        CHECK(fn() == 11);

        // IC 补丁：一次数据页原子写。代码页字节保持不变。
        std::vector<uint8_t> before(cb->size);
        std::memcpy(before.data(), cb->entry, cb->size);
        cm.patchDataSlot(icSlot, reinterpret_cast<uint64_t>(&icTargetB));
        CHECK(fn() == 22);
        std::vector<uint8_t> after(cb->size);
        std::memcpy(after.data(), cb->entry, cb->size);
        CHECK(before == after);  // 代码页零改动

        // ---------- 3. 去优化：把槽改成解释器入口（这里用 icTargetA 模拟）
        cm.patchDataSlot(icSlot, reinterpret_cast<uint64_t>(&icTargetA));
        CHECK(fn() == 11);
    }

    // ---------- 4. 代码页补丁走 WriteGuard，补丁后语义生效 ----------
    {
        uint32_t keySlot = cm.allocDataSlot();
        // 初始返回 100（movz x0, #100），补丁后返回 200。
        MacroAssembler a(rng);
        a.movz(0, 100, X0);
        a.ret();
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot);
        using Fn = uint64_t (*)();
        auto fn = reinterpret_cast<Fn>(cb->entry);
        CHECK(fn() == 100);

        Arm64Assembler p;
        p.movz(0, 200, X0);
        p.ret();
        p.resolveAll();
        cm.patchCode(cb, 0, p.buf.code.data(), p.buf.code.size());
        CHECK(fn() == 200);
    }

    return jittest::summary("wx");
}
