//
// test_layout.cpp — 入口随机偏移 + 块间随机填充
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

int main() {
    std::printf("== test_layout ==\n");
    CodeManager cm;
    auto& rng = cm.rng();

    // 同一份“脚本”（同样的发射序列）编译 8 次，比较入口地址与镜像。
    std::vector<CodeBlock*> blocks;
    std::vector<size_t> offsets;
    for (int i = 0; i < 8; ++i) {
        uint32_t keySlot = cm.allocDataSlot();
        MacroAssembler a(rng);
        a.movz(0, 42, X0);
        a.ret();
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot,
                                   /*maxSlackNops=*/16);
        blocks.push_back(cb);
        offsets.push_back(cb->slack);
    }

    // 至少出现两个不同的 slack 值（17 种取值，8 次采样全碰撞概率极低；
    // 用 DeterministicRng 风格的强断言这里放宽为“存在差异”，避免偶发）。
    bool hasVariation = false;
    for (size_t i = 1; i < offsets.size(); ++i)
        if (offsets[i] != offsets[0]) hasVariation = true;
    CHECK(hasVariation);

    // 入口地址互不相同
    for (size_t i = 0; i < blocks.size(); ++i)
        for (size_t j = i + 1; j < blocks.size(); ++j)
            CHECK(blocks[i]->entry != blocks[j]->entry);

    // 所有入口都可执行且语义正确（填充和重定位没破坏控制流）
    using Fn = uint64_t (*)();
    for (auto* cb : blocks)
        CHECK(reinterpret_cast<Fn>(cb->entry)() == 42);

    // ---- 块间填充：带前向跳转的函数，填充后标签仍正确绑定 ----
    {
        uint32_t keySlot = cm.allocDataSlot();
        MacroAssembler a(rng);
        emitPrologue(a, keySlot, 32);
        uint32_t target = a.newLabel();
        a.b(target);                       // 跳过填充区
        a.emitBlockPadding(target, 12);    // 随机 nop
        a.bind(target);
        a.movz(0, 7, X0);
        emitEpilogue(a, 32);
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot);
        CHECK(reinterpret_cast<Fn>(cb->entry)() == 7);
    }

    return jittest::summary("layout");
}
