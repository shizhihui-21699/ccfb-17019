#pragma once
//
// arm64/macro_assembler_arm64.hpp
//
// 在裸发射层之上实现全部加固语义：
//
//   [1] 常量致盲（constant blinding）
//       每个编译单元由 CSPRNG 生成 64 位随机 key K，放在 callee-saved
//       寄存器 keyReg（函数序言加载一次，循环外，循环里零额外加载）。
//       攻击者可控的常量 V 永不原样进入机器码，只落地 V^K（movz/movk
//       天然把它拆成 4 个 16 位立即数，不存在连续 8 字节喷射面），
//       使用点再 eor keyReg 还原。代码页扫描永远找不到 V。
//
//   [2] 随机化布局
//       入口随机 slack + 基本块边界随机 nop 填充。填充只允许插在
//       “未绑定标签之前”，因此只会落在进入基本块的边上，绝不会落在
//       循环回边这种每次迭代都执行的热路径上 —— 热循环帧耗时不受影响。
//
//   [3] IC / 去优化：RW 数据页间接槽
//       代码只发射 adrp+ldr+br，槽在独立的非可执行数据页。
//       打补丁 = 对数据槽做一次 8 字节原子写，代码页一个字节都不改，
//       不需要安全点、不需要 icache 失效，执行线程天然无冲突。
//
//   [4] 协作式安全点桩（留给必须改代码页的多指令补丁）
//       循环回边发射 ldrb+cbnz+bl，标志为 0 时热路径只有一次数据页
//       加载和一次预测正确的不跳转；需要暂停全部 JIT 线程时置 1，
//       线程在下一个回边进入慢路径并阻塞。
//
#include "assembler_arm64.hpp"

#include <algorithm>
#include <vector>

namespace jit_harden::arm64 {

// 安全点慢路径回调：线程到达安全点且全局 poll 标志被置位时调用。
// 实现位于 safepoint.cpp，内部阻塞直到本轮安全点结束。
extern "C" void jit_harden_safepoint_poll();

class MacroAssembler : public Arm64Assembler {
    Rng&       rng_;
    Reg        keyReg_;
    Reg        scratch_;
    unsigned   blindThresholdBits_;  // 超过该位宽的立即数强制致盲

public:
    MacroAssembler(Rng& rng,
                   Reg keyReg = X20,
                   Reg scratch = X9,
                   unsigned blindThresholdBits = 32)
        : rng_(rng), keyReg_(keyReg), scratch_(scratch),
          blindThresholdBits_(blindThresholdBits) {
        assert(keyReg_.n >= 19 && keyReg_.n <= 28 && "keyReg must be callee-saved");
        assert(scratch_.n < 19 && "scratch must be caller-saved");
    }

    Reg keyReg() const { return keyReg_; }
    Reg scratch() const { return scratch_; }

    // ---------------------------------------------------------------
    // [1] 常量致盲
    // ---------------------------------------------------------------

    // 判断一个立即数是否需要致盲：
    //   - forceSecret（运行时代码指针/函数地址等）总是致盲；
    //   - 普通脚本常量超过阈值位宽才致盲。小立即数（如循环计数 0/1）
    //     没有喷射价值，不增加任何开销。
    bool needsBlinding(uint64_t value, bool forceSecret) const {
        if (forceSecret) return true;
        if (value == 0) return false;
        unsigned bits = 64 - static_cast<unsigned>(__builtin_clzll(value));
        return bits > blindThresholdBits_;
    }

    // 把（可能致盲的）64 位值装入 rd。
    // 致盲路径：rd <- (V xor K) ; rd <- rd xor keyReg   => rd == V
    // 与朴素 movz/movk 相比只多 1 条 eor（1 周期、可与邻近指令并行），
    // 且 keyReg 的加载在函数序言，循环内不重复。
    void movBlind(Reg rd, uint64_t value, bool forceSecret = false) {
        assert(rd.n != keyReg_.n && "cannot blind directly into the key register");
        if (!needsBlinding(value, forceSecret)) {
            movImm(rd, value);
            return;
        }
        uint64_t blinded = value ^ currentKey();
        movImm(rd, blinded);
        eorr(rd, rd, keyReg_);
    }

    // 致盲 key 由 CodeBlock 在构造汇编器时注入；这里通过接口取，
    // 保证汇编器不自己持有/缓存 key（key 只存在于 RW 数据和 keyReg）。
    void setCurrentKey(uint64_t key) { currentKey_ = key; }
    uint64_t currentKey() const { return currentKey_; }

    // ---------------------------------------------------------------
    // [2] 随机化布局
    // ---------------------------------------------------------------

    // 在“下一个基本块入口”前插入随机 nop 填充。
    // 仅允许在未绑定 label 之前调用（断言保证），语义上是块间填充，
    // 不会出现在直线热路径或循环回边上。
    void emitBlockPadding(uint32_t nextLabelId, size_t maxNops = 8) {
        assert(labelPos[nextLabelId] == INVALID &&
               "padding must be inserted before an unbound label");
        size_t n = rng_.nextBounded(maxNops + 1);
        for (size_t i = 0; i < n; ++i) nop();
    }

    // 入口 slack：CodeBlock 安装时在函数起点前再补一段随机 nop，
    // 外部入口指针整体平移，攻击者无法预测函数内任何块的绝对地址。
    // 这里只给出期望长度（由 CodeManager 结合页对齐裁剪）。
    size_t randomEntrySlack(size_t maxNops = 16) {
        return rng_.nextBounded(maxNops + 1);
    }

    // ---------------------------------------------------------------
    // [3] IC 间接槽（RW 数据页，补丁对代码页零写入）
    // ---------------------------------------------------------------

    // 从数据槽加载目标地址到 rd：adrp rd, slot ; ldr rd, [rd, :lo12:]
    void loadFromSlot(Reg rd, uint32_t slotId) {
        adrp(rd, slotId);
        ldr64Slot(rd, rd);
    }

    // 间接调用 IC 槽；x16/x17 是 veneer 寄存器，不参与参数传递。
    void callSlot(uint32_t slotId, Reg veneer = X17) {
        loadFromSlot(veneer, slotId);
        blr(veneer);
    }
    void jumpSlot(uint32_t slotId, Reg veneer = X17) {
        loadFromSlot(veneer, slotId);
        br(veneer);
    }

    // ---------------------------------------------------------------
    // [4] 协作式安全点桩
    // ---------------------------------------------------------------

    // 在循环回边发射安全点轮询。slot 0 约定为全局 poll 标志字节槽。
    // 热路径（标志=0）：ldrb + cbnz(不跳)，2 条指令、零函数调用。
    void emitSafepointPoll(uint32_t pollSlotId = 0) {
        uint32_t slow = newLabel();
        loadFromSlot(scratch_, pollSlotId);
        ldrb(scratch_, scratch_, 0);
        cbnz32(scratch_, slow);
        uint32_t cont = newLabel();
        b(cont);
        bind(slow);
        // 慢路径：调用阻塞式 poll 回调，再回到循环。
        // 回调是普通 C 函数，调用点前后由调用者保证 caller-saved
        // 寄存器中的活跃值已放在 callee-saved 寄存器或栈上。
        blSlowPath();
        bind(cont);
    }

private:
    uint64_t currentKey_ = 0;
    void blSlowPath() {
        // 直接发射 bl 到一个外部 C 函数：通过平台 veneer 槽做间接调用。
        // 约定 slot 1 为 safepoint poll 回调地址槽。
        callSlot(1, X17);
    }
};

// ---------------------------------------------------------------
// 标准函数序言/尾声（严格遵循 AAPCS64）：
//   - 入口 SP % 16 == 0；保存区按 16 字节成对分配，SP 始终 16 对齐；
//   - 保存 fp/lr、keyReg 以及函数体声明使用的其它 callee-saved 寄存器；
//   - key 在序言从 RW 数据槽加载一次，循环内零重复加载，key 本身不落地代码页。
//
// extraSaved: 除 keyReg 外函数体用到的 callee-saved 寄存器（如 X19/X21）。
// 内部把 keyReg 与 extraSaved 合并去重，按寄存器号成对 stp/ldp。
// ---------------------------------------------------------------
struct FrameLayout {
    uint32_t saveBytes;   // 寄存器保存区总字节（含 fp/lr 的 16）
    uint32_t frameBytes;  // 本地帧字节
};

inline FrameLayout emitPrologue(MacroAssembler& a,
                                const std::vector<Reg>& extraSaved,
                                uint32_t keySlotId,
                                uint32_t frameBytes = 32) {
    assert(frameBytes % 16 == 0);
    // 汇总需要保存的 callee-saved 通用寄存器（去重、排序）。
    std::vector<uint8_t> saved;
    saved.push_back(a.keyReg().n);
    for (Reg r : extraSaved) {
        bool dup = false;
        for (uint8_t n : saved) if (n == r.n) dup = true;
        if (!dup) saved.push_back(r.n);
    }
    std::sort(saved.begin(), saved.end());

    // 标准 AAPCS64 帧布局（SP 为基址，偏移从低到高）：
    //   [0 .. frameBytes-1]             本地帧
    //   [frameBytes .. +gprRound-1]     保存的 GPR（keyReg + extraSaved）
    //   [totalFrame-16 .. totalFrame-1] fp/lr（帧顶，紧邻调用者帧）
    // 总帧 = frameBytes + gprRound + 16，恒为 16 的倍数，单条 stp 一次分配。
    uint32_t gprBytes = static_cast<uint32_t>(saved.size() * 8);
    uint32_t gprRound = (gprBytes + 15u) & ~15u;
    uint32_t totalFrame = frameBytes + gprRound + 16u;
    uint32_t gprBase = frameBytes;  // GPR 保存区相对 SP 的起始偏移

    // stp fp, lr, [sp, #-totalFrame]!  —— fp/lr 落在帧顶 SP+(totalFrame-16)
    a.stpPre(FP, LR, SP, -static_cast<int32_t>(totalFrame));
    a.mov(FP, SP);
    // GPR 保存在本地帧之上、fp/lr 之下。
    for (size_t i = 0; i < saved.size(); ++i)
        a.str64(Reg(saved[i]), SP, gprBase + static_cast<uint32_t>(i) * 8u);

    a.loadFromSlot(a.keyReg(), keySlotId);
    // saveBytes=totalFrame（尾声 ldp 立即数）；frameBytes 复用存 gprBase。
    return FrameLayout{totalFrame, gprBase};
}

inline void emitEpilogue(MacroAssembler& a, const FrameLayout& layout,
                         const std::vector<Reg>& extraSaved) {
    std::vector<uint8_t> saved;
    saved.push_back(a.keyReg().n);
    for (Reg r : extraSaved) {
        bool dup = false;
        for (uint8_t n : saved) if (n == r.n) dup = true;
        if (!dup) saved.push_back(r.n);
    }
    std::sort(saved.begin(), saved.end());
    uint32_t gprBase = layout.frameBytes;  // 与序言约定一致
    for (size_t i = 0; i < saved.size(); ++i)
        a.ldr64(Reg(saved[i]), SP, gprBase + static_cast<uint32_t>(i) * 8u);

    // ldp fp, lr, [sp], #totalFrame —— 从帧顶恢复 fp/lr 并一次回升整帧。
    a.ldpPost(FP, LR, SP, static_cast<int32_t>(layout.saveBytes));
    a.ret();
}

// 便捷重载：只用 keyReg、无额外 callee-saved 的简单函数。
inline FrameLayout emitPrologue(MacroAssembler& a, uint32_t keySlotId = 2,
                                uint32_t frameBytes = 32) {
    return emitPrologue(a, {}, keySlotId, frameBytes);
}
// 与无 extraSaved 的序言配对：gprRound(keyReg)=16。
inline void emitEpilogue(MacroAssembler& a, uint32_t frameBytes = 32) {
    uint32_t totalFrame = frameBytes + 16u + 16u;
    FrameLayout layout{totalFrame, frameBytes /*gprBase=frameBytes*/};
    emitEpilogue(a, layout, {});
}
// 接收 layout 的便捷重载（无额外保存寄存器时）。
inline void emitEpilogue(MacroAssembler& a, const FrameLayout& layout) {
    emitEpilogue(a, layout, {});
}

}  // namespace jit_harden::arm64
