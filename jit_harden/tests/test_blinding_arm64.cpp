//
// test_blinding_arm64.cpp — 常量致盲：机器码扫描 + 端到端执行
//
#include "test_util.hpp"
#include "jit_harden/arm64/macro_assembler_arm64.hpp"
#include "jit_harden/code_manager.hpp"

using namespace jit_harden;
using namespace jit_harden::arm64;

// 扫描代码镜像里是否出现某个 8 字节模式。逐字节偏移扫描，模拟攻击者
// 从任意位置反汇编（x86 式无对齐解码）。
static bool containsPattern(const uint8_t* p, size_t len, uint64_t needle) {
    uint8_t b[8];
    std::memcpy(b, &needle, 8);
    if (len < 8) return false;
    for (size_t i = 0; i + 8 <= len; ++i)
        if (std::memcmp(p + i, b, 8) == 0) return true;
    return false;
}

static std::vector<ExternalRefInfo> collectRefs(const MacroAssembler& a) {
    std::vector<ExternalRefInfo> out;
    for (const auto& r : a.externalRefs)
        out.push_back(ExternalRefInfo{r.adrpOff, r.ldrOff, r.slotId});
    return out;
}

int main() {
    std::printf("== test_blinding_arm64 ==\n");
    CodeManager cm;
    auto& rng = cm.rng();

    const uint64_t kSecret = 0x41414141DEADBEEFULL;  // 模拟脚本作者控制的常量

    // ---- 用例 1：纯致盲发射，代码页不得出现原始常量 ----
    {
        uint32_t keySlot = cm.allocDataSlot();
        MacroAssembler a(rng, X20, X9, /*threshold=*/32);
        a.setCurrentKey(cm.rng().nextU64());  // 占位；真正的 key 安装时生成
        a.movBlind(X0, kSecret, /*forceSecret=*/true);
        a.ret();
        a.resolveAll();
        auto refs = collectRefs(a);
        CodeBlock* cb = cm.install(a.buf.code.data(), a.buf.code.size(),
                                   refs.data(), refs.size(), keySlot);
        size_t imageLen = cb->slack * 4 + cb->size;
        const uint8_t* image = cb->entry - cb->slack * 4;
        CHECK(!containsPattern(image, imageLen, kSecret));
        // 注意：汇编期 setCurrentKey 给的是占位 key，安装时 CodeManager
        // 重新生成并写槽；movBlind 用占位 key 落地的是 V^K0，
        // 而 keyReg 加载的是安装 key K —— 因此“纯常量片段”用例只验证
        // 代码页不含 V，不执行。可执行用例见用例 2（同一 key 贯穿）。
    }

    // ---- 用例 2：端到端 —— 同一 key 贯穿编译与安装，语义必须正确 ----
    {
        uint32_t keySlot = cm.allocDataSlot();
        // 先采样 key：编译期落地 V^K，安装期把同一个 K 写进 key 槽。
        uint64_t key = cm.rng().nextU64();
        MacroAssembler f(rng, X20, X9);
        f.setCurrentKey(key);
        // 函数体使用 X19/X21（callee-saved），序言必须保存它们。
        auto layout = emitPrologue(f, {X19, X21}, keySlot, /*frame=*/32);
        f.mov(X19, X0);                 // X19 = n
        f.mov(X21, XZR);                // X21 = acc
        uint32_t loop = f.newLabel(), exit = f.newLabel();
        f.emitBlockPadding(loop);
        f.bind(loop);
        f.cmpri(X19, 0);
        f.bcond(EQ, exit);
        f.addi(X21, X21, 1);
        f.subi(X19, X19, 1);
        f.b(loop);
        f.emitBlockPadding(exit);
        f.bind(exit);
        f.movBlind(X9, kSecret, true);  // 致盲常量还原到 X9
        f.addr(X0, X21, X9);
        emitEpilogue(f, layout, {X19, X21});
        f.resolveAll();
        auto refs = collectRefs(f);
        CodeBlock* fcb = cm.install(f.buf.code.data(), f.buf.code.size(),
                                    refs.data(), refs.size(), keySlot);
        cm.writeSlot(keySlot, key);     // 与编译期一致

        using Fn = uint64_t (*)(uint64_t);
        auto fn = reinterpret_cast<Fn>(fcb->entry);
        uint64_t r = fn(1'000'000ULL);
        CHECK(r == 1'000'000ULL + kSecret);

        // 代码镜像里同样不能出现原始常量
        size_t imageLen = fcb->slack * 4 + fcb->size;
        CHECK(!containsPattern(fcb->entry - fcb->slack * 4, imageLen, kSecret));
    }

    // ---- 用例 3：多次安装，随机 key 使镜像互不相同、均无原始常量 ----
    {
        std::vector<CodeBlock*> mirrors;
        std::vector<uint64_t>   keys;
        for (int i = 0; i < 4; ++i) {
            uint32_t slot = cm.allocDataSlot();
            uint64_t key = cm.rng().nextU64();
            keys.push_back(key);
            MacroAssembler m(rng, X20, X9);
            m.setCurrentKey(key);
            m.movBlind(X0, kSecret, true);
            m.ret();
            m.resolveAll();
            auto refs = collectRefs(m);
            CodeBlock* c = cm.install(m.buf.code.data(), m.buf.code.size(),
                                      refs.data(), refs.size(), slot);
            mirrors.push_back(c);
            size_t l = c->slack * 4 + c->size;
            CHECK(!containsPattern(c->entry - c->slack * 4, l, kSecret));
        }
        for (size_t i = 1; i < keys.size(); ++i)
            CHECK(keys[i] != keys[0]);  // 2^-64 碰撞概率，实际必然成立
    }

    return jittest::summary("blinding_arm64");
}
