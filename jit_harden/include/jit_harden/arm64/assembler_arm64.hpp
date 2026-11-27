#pragma once
//
// arm64/assembler_arm64.hpp — AArch64 机器码发射层
//
// 设计要点（与加固目标对应）：
//   1. 不发射 literal pool（没有任何可喷射的 8 字节内联数据）；
//      所有 64 位常量都走 movz/movk 立即数序列，再由致盲层异或还原。
//   2. 所有控制流都通过 Label 重定位，随机 nop 填充可以插在未绑定
//      标签之前而不破坏跳转。
//   3. 对数据页（IC 间接槽）的访问用 adrp+ldr 对，记录为外部重定位，
//      代码装入可执行内存、数据槽地址确定后再回填。
//
#include "../assembler.hpp"
#include "../rng.hpp"
#include <stdexcept>

namespace jit_harden::arm64 {

struct Reg {
    uint8_t n;
    constexpr explicit Reg(uint8_t v) : n(v) {}
    static constexpr Reg x(int i) { return Reg(static_cast<uint8_t>(i)); }
};

constexpr Reg X0(0), X1(1), X2(2), X3(3), X4(4), X5(5), X6(6), X7(7);
constexpr Reg X8(8), X9(9), X10(10), X11(11), X12(12), X13(13), X14(14), X15(15);
constexpr Reg X16(16), X17(17), X18(18), X19(19), X20(20), X21(21), X22(22), X23(23);
constexpr Reg X24(24), X25(25), X26(26), X27(27), X28(28), FP(29), LR(30), SP(31), XZR(31);

// 条件码（ARM ARM 编码顺序）
enum Cond : uint8_t {
    EQ = 0, NE = 1, CS = 2, CC = 3, MI = 4, PL = 5, VS = 6, VC = 7,
    HI = 8, LS = 9, GE = 10, LT = 11, GT = 12, LE = 13, AL = 14, NV = 15
};

enum RelocKind { RELOC_B = 1, RELOC_BL = 2, RELOC_BCOND = 3 };

// 外部重定位：adrp+ldr 对，指向 RW 数据页里的间接槽。
// 代码安装（地址确定）后由 CodeManager 回填。
struct ExternalRef {
    size_t adrpOff;
    size_t ldrOff;
    uint32_t slotId;
};

class Arm64Assembler : public AssemblerBase {
public:
    std::vector<ExternalRef> externalRefs;

    // ---- 基础指令 ----
    void nop() { buf.emit32(0xD503201F); }
    void ret() { buf.emit32(0xD65F03C0); }
    void br(Reg rn)  { buf.emit32(0xD61F0000 | (rn.n << 5)); }
    void blr(Reg rn) { buf.emit32(0xD63F0000 | (rn.n << 5)); }

    // ---- 立即数移动 ----
    void movz(uint8_t hw, uint16_t imm16, Reg rd) {
        buf.emit32(0xD2800000 | (hw << 21) | (imm16 << 5) | rd.n);
    }
    void movn(uint8_t hw, uint16_t imm16, Reg rd) {
        buf.emit32(0x12800000 | (hw << 21) | (imm16 << 5) | rd.n);
    }
    void movk(uint8_t hw, uint16_t imm16, Reg rd) {
        buf.emit32(0xF2800000 | (hw << 21) | (imm16 << 5) | rd.n);
    }

    // 最短 movz/movk(/movn) 序列。绝不使用 literal pool。
    void movImm(Reg rd, uint64_t value) {
        if (value == 0) { movz(0, 0, rd); return; }
        uint64_t inv = ~value;
        // 判断 movn 能否更短：高 16 位全为 1 时，movn 可以省一条。
        bool useMovn = (value >> 48) == 0xFFFF;
        if (useMovn) {
            // 确认 movn 形式确实不短于/长于 movz 形式（取 chunk 数更少者）。
            int movnChunks = 0;
            for (int i = 0; i < 4; ++i)
                if (static_cast<uint16_t>(inv >> (16 * i)) != 0) ++movnChunks;
            int movzChunks = 0;
            for (int i = 0; i < 4; ++i)
                if (static_cast<uint16_t>(value >> (16 * i)) != 0) ++movzChunks;
            useMovn = movnChunks < movzChunks;
        }
        if (useMovn) {
            bool first = true;
            for (int i = 0; i < 4; ++i) {
                uint16_t chunk = static_cast<uint16_t>(inv >> (16 * i));
                if (chunk == 0) continue;
                if (first) { movn(static_cast<uint8_t>(i), chunk, rd); first = false; }
                else       { movk(static_cast<uint8_t>(i), chunk, rd); }
            }
        } else {
            bool first = true;
            for (int i = 0; i < 4; ++i) {
                uint16_t chunk = static_cast<uint16_t>(value >> (16 * i));
                if (chunk == 0) continue;
                if (first) { movz(static_cast<uint8_t>(i), chunk, rd); first = false; }
                else       { movk(static_cast<uint8_t>(i), chunk, rd); }
            }
        }
    }

    // ---- 算术/逻辑（寄存器） ----
    void eorr(Reg rd, Reg rn, Reg rm) {  // eor rd, rn, rm (LSL #0)
        buf.emit32(0xCA000000 | (rm.n << 16) | (rn.n << 5) | rd.n);
    }
    void orrr(Reg rd, Reg rn, Reg rm) {
        buf.emit32(0xAA000000 | (rm.n << 16) | (rn.n << 5) | rd.n);
    }
    void mov(Reg rd, Reg rm) { orrr(rd, XZR, rm); }  // mov rd, rm
    void addr(Reg rd, Reg rn, Reg rm) {
        buf.emit32(0x8B000000 | (rm.n << 16) | (rn.n << 5) | rd.n);
    }
    void subr(Reg rd, Reg rn, Reg rm) {
        buf.emit32(0xCB000000 | (rm.n << 16) | (rn.n << 5) | rd.n);
    }
    void mul(Reg rd, Reg rn, Reg rm) {            // mul = madd rd, rn, rm, xzr
        buf.emit32(0x9B000000 | (rm.n << 16) | (XZR.n << 10) | (rn.n << 5) | rd.n);
    }

    // ---- 算术（立即数，12 位） ----
    void addi(Reg rd, Reg rn, uint32_t imm12) {
        assert(imm12 < 4096);
        buf.emit32(0x91000000 | (imm12 << 10) | (rn.n << 5) | rd.n);
    }
    void subi(Reg rd, Reg rn, uint32_t imm12) {
        assert(imm12 < 4096);
        buf.emit32(0xD1000000 | (imm12 << 10) | (rn.n << 5) | rd.n);
    }
    void cmpri(Reg rn, uint32_t imm12) {         // subs xzr, rn, #imm
        assert(imm12 < 4096);
        buf.emit32(0xF1000000 | (imm12 << 10) | (rn.n << 5) | XZR.n);
    }
    void cmprr(Reg rn, Reg rm) {                 // subs xzr, rn, rm
        buf.emit32(0xEB000000 | (rm.n << 16) | (rn.n << 5) | XZR.n);
    }
    void cset(Reg rd, Cond cc) {                 // csinc rd, xzr, xzr, !cc
        Cond inv = static_cast<Cond>(cc ^ 1);
        buf.emit32(0x9A800000 | (XZR.n << 16) | (inv << 12) | (0x1 << 10) | rd.n);
    }

    // ---- load/store（unsigned offset，SP 相对寻址可用） ----
    void str64(Reg rt, Reg base, uint32_t off) {
        assert(off % 8 == 0 && off / 8 < 4096);
        buf.emit32(0xF9000000 | ((off / 8) << 10) | (base.n << 5) | rt.n);
    }
    void ldr64(Reg rt, Reg base, uint32_t off) {
        assert(off % 8 == 0 && off / 8 < 4096);
        buf.emit32(0xF9400000 | ((off / 8) << 10) | (base.n << 5) | rt.n);
    }
    void str32(Reg rt, Reg base, uint32_t off) {
        assert(off % 4 == 0 && off / 4 < 4096);
        buf.emit32(0xB9000000 | ((off / 4) << 10) | (base.n << 5) | rt.n);
    }
    void ldr32(Reg rt, Reg base, uint32_t off) {
        assert(off % 4 == 0 && off / 4 < 4096);
        buf.emit32(0xB9400000 | ((off / 4) << 10) | (base.n << 5) | rt.n);
    }
    void ldrb(Reg rt, Reg base, uint32_t off) {
        assert(off < 4096);
        buf.emit32(0x39400000 | (off << 10) | (base.n << 5) | rt.n);
    }

    // ---- 寄存器对 load/store（64 位，预索引/回写形式用于序言尾声） ----
    // STP（有符号偏移，写回=预索引）: opc=10, 基址 0x29800000，bit23=1 写回
    void stpPre(Reg rt, Reg rt2, Reg base, int32_t imm) {
        assert(imm % 8 == 0 && imm / 8 >= -64 && imm / 8 < 64);
        uint32_t imm7 = static_cast<uint32_t>(imm / 8) & 0x7F;
        buf.emit32(0xA9800000 | (imm7 << 15) | (rt2.n << 10) |
                   (base.n << 5) | rt.n);
    }
    // LDP（有符号偏移，写回=后索引）: opc=01, 基址 0xA8C00000，bit23=1 写回。
    // 关键：LDP 与 STP 仅差 bit22（L 位，load=1）。
    //   STP post-index 64bit = 0xA8800000（L=0）
    //   LDP post-index 64bit = 0xA8C00000（L=1）  <- 本指令
    void ldpPost(Reg rt, Reg rt2, Reg base, int32_t imm) {
        assert(imm % 8 == 0 && imm / 8 >= -64 && imm / 8 < 64);
        uint32_t imm7 = static_cast<uint32_t>(imm / 8) & 0x7F;
        buf.emit32(0xA8C00000 | (imm7 << 15) | (rt2.n << 10) |
                   (base.n << 5) | rt.n);
    }

    // ---- adrp（外部重定位的一半） ----
    void adrp(Reg rd, uint32_t slotId) {
        externalRefs.push_back(ExternalRef{buf.size(), 0, slotId});
        buf.emit32(0x90000000 | rd.n);  // 占位，安装时回填
    }
    // 64 位 ldr，配合上一条 adrp；记录 ldr 偏移到同一个 ExternalRef。
    void ldr64Slot(Reg rt, Reg base) {
        assert(!externalRefs.empty() && externalRefs.back().ldrOff == 0);
        externalRefs.back().ldrOff = buf.size();
        buf.emit32(0xF9400000 | (base.n << 5) | rt.n);  // imm12 占位为 0
    }

    // ---- 控制流（Label 重定位） ----
    void b(uint32_t labelId) {
        recordReloc(labelId, RELOC_B);
        buf.emit32(0x14000000);
    }
    void bl(uint32_t labelId) {
        recordReloc(labelId, RELOC_BL);
        buf.emit32(0x94000000);
    }
    void bcond(Cond cc, uint32_t labelId) {
        recordReloc(labelId, RELOC_BCOND);
        buf.emit32(0x54000000 | cc);
    }
    void cbnz32(Reg rt, uint32_t labelId) {
        recordReloc(labelId, RELOC_BCOND);  // 同样是 19 位相对偏移
        buf.emit32(0x35000000 | rt.n);
    }

    void fixup(int kind, size_t instrOff, size_t targetOff) override {
        ptrdiff_t delta = static_cast<ptrdiff_t>(targetOff - instrOff);
        uint32_t* instr = reinterpret_cast<uint32_t*>(buf.at(instrOff));
        switch (kind) {
            case RELOC_B:
            case RELOC_BL: {
                assert(delta % 4 == 0);
                int64_t imm26 = delta / 4;
                assert(imm26 >= -(1LL << 25) && imm26 < (1LL << 25));
                uint32_t base = (kind == RELOC_B) ? 0x14000000 : 0x94000000;
                *instr = base | (static_cast<uint32_t>(imm26) & 0x03FFFFFF);
                break;
            }
            case RELOC_BCOND: {
                assert(delta % 4 == 0);
                int64_t imm19 = delta / 4;
                assert(imm19 >= -(1LL << 18) && imm19 < (1LL << 18));
                uint32_t word = *instr;
                *instr = (word & ~(0x7FFFFu << 5)) |
                         ((static_cast<uint32_t>(imm19) & 0x7FFFF) << 5);
                break;
            }
            default:
                throw std::runtime_error("arm64: unknown reloc kind");
        }
    }

    // ---- 安装期外部重定位回填（CodeManager 调用） ----
    // codeBase: adrp/ldr 所在可执行内存的基址；target: 数据槽绝对地址。
    static void fixAdrpLdr(uint8_t* codeBase, const ExternalRef& ref, void* target) {
        uintptr_t pc  = reinterpret_cast<uintptr_t>(codeBase + ref.adrpOff);
        uintptr_t tgt = reinterpret_cast<uintptr_t>(target);
        uintptr_t pcPage = pc & ~uintptr_t(0xFFF);
        uintptr_t tgtPage = tgt & ~uintptr_t(0xFFF);
        int64_t pageDelta = static_cast<int64_t>(tgtPage - pcPage);
        assert(pageDelta >= -(1LL << 32) && pageDelta < (1LL << 32) &&
               "data arena must be within +-4GB of code arena");
        uint32_t imm = static_cast<uint32_t>(pageDelta >> 12);
        uint32_t* adrp = reinterpret_cast<uint32_t*>(codeBase + ref.adrpOff);
        uint32_t* ldr  = reinterpret_cast<uint32_t*>(codeBase + ref.ldrOff);
        uint32_t rd = *adrp & 0x1F;
        uint32_t immlo = imm & 0x3;
        uint32_t immhi = (imm >> 2) & 0x7FFFF;
        *adrp = 0x90000000 | (immlo << 29) | (immhi << 5) | rd;
        // ldr 的 Rt/Rn 保留，imm12 填页内偏移/8
        uint32_t pageOff = static_cast<uint32_t>(tgt & 0xFFF);
        assert(pageOff % 8 == 0);
        *ldr = (*ldr & 0xFFC003FF) | ((pageOff / 8) << 10);
    }
};

}  // namespace jit_harden::arm64
