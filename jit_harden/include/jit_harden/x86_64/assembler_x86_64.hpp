#pragma once
//
// x86_64/assembler_x86_64.hpp — x86_64 机器码发射层（精简版）
//
// x86_64 是 JIT 喷射的经典战场：movabs rax, imm64 把完整 8 字节
// 攻击者常量原样写进代码页，而 x86 指令长度可变、任意字节对齐都可能
// 被解码成指令。本文件同时提供朴素 movabs 与致盲版本，供喷射对照
// 实验使用（tests/test_spray_x86 验证两种模式下代码页的可利用性差异）。
//
#include "../assembler.hpp"
#include "../rng.hpp"

namespace jit_harden::x86_64 {

enum R64 : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5,
    RSI = 6, RDI = 7, R8 = 8, R9 = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum XRelocKind { RELOC_REL32 = 1 };  // 通用 rel32（jmp/call/jcc）

class X64Assembler : public AssemblerBase {
public:
    void ret() { buf.emit8(0xC3); }
    void nop() { buf.emit8(0x90); }

    // 多字节 nop（Intel SDM 推荐编码），块间填充用，避免大块 0x90。
    void multiNop(size_t len) {
        static const uint8_t kNops[][9] = {
            {},
            {0x90},
            {0x66, 0x90},
            {0x0F, 0x1F, 0x00},
            {0x0F, 0x1F, 0x40, 0x00},
            {0x0F, 0x1F, 0x44, 0x00, 0x00},
            {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00},
            {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00},
            {0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
        };
        while (len >= 8) { for (int i = 0; i < 8; ++i) buf.emit8(kNops[8][i]); len -= 8; }
        if (len) for (size_t i = 0; i < len; ++i) buf.emit8(kNops[len][i]);
    }

    void push(R64 r) {
        if (r >= R8) buf.emit8(0x41);
        buf.emit8(static_cast<uint8_t>(0x50 + (r & 7)));
    }
    void pop(R64 r) {
        if (r >= R8) buf.emit8(0x41);
        buf.emit8(static_cast<uint8_t>(0x58 + (r & 7)));
    }

    // movabs r64, imm64 —— 喷射漏洞点：imm64 原样落盘。
    void movabsImm(R64 r, uint64_t v) {
        buf.emit8(r >= R8 ? 0x49 : 0x48);
        buf.emit8(static_cast<uint8_t>(0xB8 + (r & 7)));
        buf.emit64(v);
    }

    // 致盲版本：落地的是 v^key（同样 8 字节，但已是随机值），
    // 再 xor r, keyReg 还原。代码页里永远找不到原始 v。
    void movBlind(R64 r, R64 keyReg, uint64_t v) {
        movabsImm(r, v ^ currentKey());
        rexRr(0x31, keyReg, r);  // xor r64, r64
    }
    void setCurrentKey(uint64_t k) { key_ = k; }
    uint64_t currentKey() const { return key_; }

    // xor r64, rm64 : REX.W 31 /r
    void rexRr(uint8_t op, R64 reg, R64 rm) {
        uint8_t rex = 0x48 | ((reg >= R8) << 2) | ((rm >= R8) << 0);
        buf.emit8(rex);
        buf.emit8(op);
        buf.emit8(static_cast<uint8_t>(((reg & 7) << 3) | (rm & 7)));
    }
    void xorRr(R64 dst, R64 src) { rexRr(0x31, src, dst); }

    // 32 位相对跳转/调用
    void jmpLabel(uint32_t labelId) {
        recordReloc(labelId, RELOC_REL32);
        buf.emit8(0xE9); buf.emit32(0);
    }
    void callLabel(uint32_t labelId) {
        recordReloc(labelId, RELOC_REL32);
        buf.emit8(0xE8); buf.emit32(0);
    }
    void jcc(uint8_t cc, uint32_t labelId) {
        recordReloc(labelId, RELOC_REL32);
        buf.emit8(0x0F); buf.emit8(static_cast<uint8_t>(0x80 + cc));
        buf.emit32(0);
    }

    void cmpRegImm32(R64 r, int32_t imm) {
        uint8_t rex = 0x48 | ((r >= R8) << 0);
        buf.emit8(rex); buf.emit8(0x81);
        buf.emit8(static_cast<uint8_t>(0xF8 + (r & 7)));
        buf.emit32(static_cast<uint32_t>(imm));
    }

    void fixup(int kind, size_t instrOff, size_t targetOff) override {
        assert(kind == RELOC_REL32);
        // rel32 字段在指令末尾 4 字节；opcode(+modrm) 长度不定，
        // 因此用“目标 - 字段末尾”计算。
        size_t fieldOff = instrOff;
        // 回退定位：字段就是该指令最后 4 字节。
        // 记录时 instrOff 指向指令首字节，这里简单按当前布局：
        // E9/E8 rel32 -> 字段在 off+1；0F 8x rel32 -> 字段在 off+3；
        // 81 形式不产生重定位。用首字节判断。
        uint8_t op0 = buf.code[instrOff];
        fieldOff = (op0 == 0x0F) ? instrOff + 3 : instrOff + 1;
        ptrdiff_t rel = static_cast<ptrdiff_t>(targetOff) -
                        static_cast<ptrdiff_t>(fieldOff + 4);
        assert(rel >= INT32_MIN && rel <= INT32_MAX);
        buf.patch32(fieldOff, static_cast<uint32_t>(rel));
    }

private:
    uint64_t key_ = 0;
};

}  // namespace jit_harden::x86_64
