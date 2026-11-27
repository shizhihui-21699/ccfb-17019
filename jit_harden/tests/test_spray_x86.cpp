//
// test_spray_x86.cpp — JIT 喷射攻击复现与常量致盲的对照
//
// 背景：x86_64 上 `movabs r64, imm64` 把 8 字节立即数原样写入代码页，
// 而 x86 指令变长、可从任意字节开始解码。脚本作者把想执行的机器码
// 编码成一组整数常量大量“喷射”，再借助越界写跳进代码页，从某个
// 常量中间开始解码就能执行到注入序列。
//
// 本测试在不执行任何注入代码的前提下验证两点：
//   1. 朴素发射：目标 8 字节 gadget 确实完整出现在代码镜像里；
//   2. 致盲发射：镜像中不存在该 8 字节模式，喷射面被消除。
//
#include "test_util.hpp"
#include "jit_harden/x86_64/assembler_x86_64.hpp"

using namespace jit_harden;
using namespace jit_harden::x86_64;

static bool containsBytes(const std::vector<uint8_t>& img,
                          const uint8_t* needle, size_t nlen) {
    if (img.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= img.size(); ++i)
        if (std::memcmp(img.data() + i, needle, nlen) == 0) return true;
    return false;
}

int main() {
    std::printf("== test_spray_x86 ==\n");

    // 攻击者挑选的“常量”。举个真实可执行的例子，这 8 字节解码为：
    //   48 31 c0          xor rax, rax
    //   c3                ret
    //   90 90 ...         nop 填充
    // （实验性质的无害 gadget，仅用于证明“数据即指令”的喷射原语）
    const uint64_t kSprayConst = 0x90909090C3C03148ULL;
    uint8_t needle[8];
    std::memcpy(needle, &kSprayConst, 8);
    constexpr int kCopies = 256;

    // ---- 朴素 JIT：常量原样落地 ----
    {
        X64Assembler a;
        for (int i = 0; i < kCopies; ++i)
            a.movabsImm(RAX, kSprayConst);  // 每条 10 字节，含完整 8 字节常量
        a.ret();
        a.resolveAll();
        CHECK(containsBytes(a.buf.code, needle, 8));
        std::printf("  naive  : spray gadget present in code image  (VULNERABLE)\n");
    }

    // ---- 致盲 JIT：落地的是 V^K，代码页扫描找不到 V ----
    {
        DeterministicRng rng(0xC0FFEE);
        uint64_t key = rng.nextU64();
        X64Assembler a;
        a.setCurrentKey(key);
        // key 寄存器选 callee-saved RBX，模拟函数序言加载一次。
        for (int i = 0; i < kCopies; ++i)
            a.movBlind(RAX, RBX, kSprayConst);
        a.ret();
        a.resolveAll();
        CHECK(!containsBytes(a.buf.code, needle, 8));

        // 进一步：V 的任意 4 字节子串也不应出现（防止短 gadget 拼接）。
        bool halfFound = false;
        for (int off = 0; off <= 4; ++off) {
            if (containsBytes(a.buf.code, needle + off, 4)) halfFound = true;
        }
        CHECK(!halfFound);
        std::printf("  blinded: spray gadget absent from code image (HARDENED)\n");
    }

    // ---- 随机填充：同一致盲序列两次编译布局不同 ----
    {
        DeterministicRng r1(1), r2(2);
        X64Assembler a1, a2;
        a1.setCurrentKey(r1.nextU64());
        a2.setCurrentKey(r2.nextU64());
        for (int i = 0; i < 32; ++i) {
            a1.movBlind(RAX, RBX, kSprayConst);
            a2.movBlind(RAX, RBX, kSprayConst);
            a1.multiNop(r1.nextBounded(8));
            a2.multiNop(r2.nextBounded(8));
        }
        a1.ret(); a2.ret();
        a1.resolveAll(); a2.resolveAll();
        CHECK(a1.buf.code != a2.buf.code);
    }

    return jittest::summary("spray_x86");
}
