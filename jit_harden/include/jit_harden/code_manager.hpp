#pragma once
//
// code_manager.hpp — JIT 代码块的安装、随机化布局与补丁入口
//
// 职责：
//   - 在 WXMemory 的代码 arena 里分配 CodeBlock，安装入口随机 slack；
//   - 管理数据槽（poll 标志、安全点回调、每个 CodeBlock 的致盲 key、IC 槽）；
//   - 解析 adrp/ldr 外部重定位；
//   - 提供两类补丁原语：
//       patchDataSlot : 8 字节原子写数据页（IC 命中更新、去优化主路径，
//                       任何平台都无需安全点、无需改代码页）
//       patchCode     : 改写代码页（MAP_JIT/双映射下直接开写窗口；
//                       mprotect 平台自动包一层全局安全点）
//
#include "jit_harden/wx_memory.hpp"
#include "jit_harden/safepoint.hpp"
#include "jit_harden/rng.hpp"
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>
#include <memory>

namespace jit_harden {

// 数据槽约定（CodeManager 构造时按顺序分配，id 必须与汇编层约定一致）：
constexpr uint32_t kPollSlotId       = 0;  // 安全点 poll 标志字节
constexpr uint32_t kPollCallbackSlot = 1;  // safepoint C 回调地址
constexpr uint32_t kFirstUserSlot    = 2;  // 2 号开始给 key / IC 使用

class CodeBlock {
public:
    uint8_t* entry = nullptr;   // 可执行入口（含随机 slack 后的真正起点）
    uint8_t* writeAddr = nullptr; // 对应写映射中的同一位置
    size_t   size = 0;          // 实际机器码（不含 slack）
    size_t   slack = 0;         // 入口随机 nop 数（条，每条 4 字节 arm64）
    uint64_t blindKey = 0;      // 本编译单元的致盲 key
    uint32_t keySlot = 0;       // key 所在数据槽
};

class CodeManager {
public:
    CodeManager(size_t codeCapacity = 64 * 1024 * 1024,
                size_t dataCapacity = 1 * 1024 * 1024);

    // 安装一个新编译单元。
    //   machineCode : 已 resolveAll() 的完整机器码
    //   len         : 机器码字节数
    //   extRefs     : adrp/ldr 外部重定位（slotId 必须来自 allocDataSlot）
    //   keySlot     : 编译期分配、序言加载致盲 key 的槽；安装时写入随机 key
    //   maxSlackNops: 入口随机填充上限
    // 返回的 CodeBlock 生命周期由 CodeManager 持有。
    CodeBlock* install(const uint8_t* machineCode, size_t len,
                       const struct ExternalRefInfo* extRefs, size_t extRefCount,
                       uint32_t keySlot,
                       size_t maxSlackNops = 16);

    // 为编译期分配数据槽（致盲 key 槽、IC 槽都走这里）。
    uint32_t allocDataSlot();
    void*    slotAddr(uint32_t id);
    // 安装后写入 key / IC 初始目标。
    void     writeSlot(uint32_t id, uint64_t value);

    // ---- 补丁原语 ----

    // IC 更新 / 去优化：只动数据页，原子、无安全点、无 icache 失效。
    void patchDataSlot(uint32_t slotId, uint64_t newValue);

    // 代码页多指令补丁：按平台自动选择写窗口策略。
    // offset/size 相对 CodeBlock 机器码起点。
    void patchCode(CodeBlock* cb, size_t offset, const uint8_t* newCode,
                   size_t size);

    WXMemory&   memory() { return *mem_; }
    Rng&        rng() { return *rng_; }
    WxMode      wxMode() const { return mem_->mode(); }

private:
    std::unique_ptr<WXMemory> mem_;
    std::unique_ptr<Rng>      rng_;
    std::mutex                mtx_;
    size_t                    codeUsed_ = 0;
    std::vector<std::unique_ptr<CodeBlock>> blocks_;

    void installBootstrapSlots();
};

// 与平台汇编器 ExternalRef 结构解耦的安装期描述。
struct ExternalRefInfo {
    size_t   adrpOff;
    size_t   ldrOff;
    uint32_t slotId;
};

}  // namespace jit_harden
