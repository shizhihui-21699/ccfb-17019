#include "jit_harden/code_manager.hpp"

#include <cassert>
#include <cstring>
#include <stdexcept>

// 安全点轮询桩的 C 入口（实现在 safepoint.cpp；汇编层在
// macro_assembler_arm64.hpp 里也有同一份声明）。
extern "C" void jit_harden_safepoint_poll();

#if defined(__APPLE__) && defined(__arm64__)
#include "jit_harden/arm64/assembler_arm64.hpp"  // fixAdrpLdr
#endif

namespace jit_harden {

CodeManager::CodeManager(size_t codeCapacity, size_t dataCapacity)
    : mem_(std::make_unique<WXMemory>(codeCapacity, dataCapacity)),
      rng_(std::make_unique<SecureRng>()) {
    installBootstrapSlots();
}

void CodeManager::installBootstrapSlots() {
    // 槽位顺序必须与 kPollSlotId / kPollCallbackSlot 一致。
    uint32_t s0 = mem_->allocDataSlot();
    uint32_t s1 = mem_->allocDataSlot();
    assert(s0 == kPollSlotId && s1 == kPollCallbackSlot);
    mem_->writeSlot(s0, 0);  // poll 标志初始为 0
    mem_->writeSlot(s1, reinterpret_cast<uint64_t>(&jit_harden_safepoint_poll));
}

uint32_t CodeManager::allocDataSlot() {
    std::lock_guard<std::mutex> lk(mtx_);
    return mem_->allocDataSlot();
}

void* CodeManager::slotAddr(uint32_t id) { return mem_->slotAddr(id); }

void CodeManager::writeSlot(uint32_t id, uint64_t value) {
    mem_->writeSlot(id, value);
}

CodeBlock* CodeManager::install(const uint8_t* machineCode, size_t len,
                                const ExternalRefInfo* extRefs, size_t extRefCount,
                                uint32_t keySlot, size_t maxSlackNops) {
    std::lock_guard<std::mutex> lk(mtx_);

    // 入口随机 slack（arm64 指令固定 4 字节）。每次安装独立采样，
    // 同一脚本重复编译得到的布局也不同。
    size_t slackInstrs = rng_->nextBounded(maxSlackNops + 1);
    size_t slackBytes  = slackInstrs * 4;
    size_t total       = slackBytes + len;

    if (codeUsed_ + total > mem_->codeCapacity())
        throw std::runtime_error("CodeManager: code arena exhausted");

    auto cb = std::make_unique<CodeBlock>();
    cb->slack     = slackInstrs;
    cb->size      = len;
    cb->blindKey  = rng_->nextU64();
    cb->keySlot   = keySlot;
    mem_->writeSlot(keySlot, cb->blindKey);

    size_t off = codeUsed_;
    codeUsed_ += total;
    uint8_t* wdst = mem_->writeBase() + off;
    cb->writeAddr = wdst;

    {
        WXMemory::WriteGuard guard(*mem_);
        // slack 区填规范 nop（arm64 0xD503201F）。x86 平台由对应
        // 汇编器提供多字节 nop，这里用 0xCC 之外的 1 字节 nop=0x90。
#if defined(__aarch64__)
        constexpr uint32_t kNop = 0xD503201F;
        for (size_t i = 0; i < slackInstrs; ++i)
            std::memcpy(wdst + i * 4, &kNop, sizeof(kNop));
#else
        std::memset(wdst, 0x90, slackBytes);
#endif
        std::memcpy(wdst + slackBytes, machineCode, len);

        // 解析外部重定位：adrp+ldr 指向数据槽绝对地址。
#if defined(__APPLE__) && defined(__arm64__)
        for (size_t i = 0; i < extRefCount; ++i) {
            arm64::Arm64Assembler::fixAdrpLdr(
                wdst + slackBytes,
                arm64::ExternalRef{extRefs[i].adrpOff, extRefs[i].ldrOff,
                                   extRefs[i].slotId},
                mem_->slotAddr(extRefs[i].slotId));
        }
#else
        (void)extRefs; (void)extRefCount;
#endif
    }  // WriteGuard 析构：刷 icache 并恢复执行态

    cb->entry = mem_->execBase() + off + slackBytes;
    CodeBlock* raw = cb.get();
    blocks_.push_back(std::move(cb));
    return raw;
}

void CodeManager::patchDataSlot(uint32_t slotId, uint64_t newValue) {
    // 数据页始终可写（且不可执行），一次 release 原子存储即可。
    // 执行线程下一次 adrp+ldr 读到新值；代码页完全不参与。
    mem_->writeSlot(slotId, newValue);
}

void CodeManager::patchCode(CodeBlock* cb, size_t offset,
                            const uint8_t* newCode, size_t size) {
    assert(offset + size <= cb->size);
    uint8_t* dst = cb->writeAddr + cb->slack * 4 + offset;

    switch (mem_->mode()) {
        case WxMode::MapJitThreadSwitch:
        case WxMode::DualMapping: {
            // 无进程级冲突：MAP_JIT 只翻转当前线程开关；双映射写的是
            // 独立 RW 别名。其他线程可以继续在 RX 侧执行。
            // 注意：多指令非原子补丁期间，其他线程理论上可能取指到
            // 半新半旧的指令 —— 引擎应保证代码页补丁只用于“执行线程
            // 不会并发进入该块”的场景（如已通过数据槽去优化摘链），
            // 或改用单指令原子补丁/安全点。
            WXMemory::WriteGuard guard(*mem_);
            std::memcpy(dst, newCode, size);
            break;
        }
        case WxMode::MprotectSafepoint: {
            // mprotect 是进程级操作：先把所有 JIT 线程停在安全点。
            auto sp = SafepointManager::instance().requestSafepoint();
            SafepointManager::instance().assertAllMutatorsParked();
            WXMemory::WriteGuard guard(*mem_);
            std::memcpy(dst, newCode, size);
            break;  // 先析构 WriteGuard（恢复 RX），再析构 Safepoint
        }
    }
}

}  // namespace jit_harden
