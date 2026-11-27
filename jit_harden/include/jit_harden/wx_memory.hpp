#pragma once
//
// wx_memory.hpp — W^X（写/执行互斥）代码与数据内存管理
//
// 三种平台策略，统一接口：
//
//  A. macOS arm64（本仓库验证平台）：
//       MAP_JIT 单映射 + pthread_jit_write_protect_np。
//       页的 PTE 同时带 W 和 X，但每线程有一个“写使能”开关：
//       线程 A 打补丁时打开自己的写开关，线程 B 仍处于执行态、
//       对 B 而言该页只读可执行 —— 天然解决多线程冲突，
//       不需要 mprotect（全局 IP IPI）也不需要暂停其他线程。
//
//  B. Linux（含 Android/云主机）：
//       memfd_create + 双虚拟映射。同一块物理页映射两个别名：
//       别名 1 = PROT_READ|PROT_WRITE（只写，绝不跳转过去）
//       别名 2 = PROT_READ|PROT_EXEC（只执行，绝不写入）
//       补丁写 RW 别名，icache 刷新后 RX 别名立即可见。
//
//  C. 其他平台（兜底）：
//       单映射 PROT_READ|PROT_EXEC，补丁时 mprotect 临时加 PROT_WRITE。
//       mprotect 是进程级操作，必须配合 SafepointManager 暂停所有
//       JIT 线程后再调用（CodePatcher 会强制走安全点路径）。
//
// 数据页（IC 间接槽、致盲 key、poll 标志）始终是普通 PROT_READ|WRITE，
// 与可执行内存严格分离，永不带 PROT_EXEC。
//
#include <cstddef>
#include <cstdint>

namespace jit_harden {

enum class WxMode {
    MapJitThreadSwitch,  // A: MAP_JIT + 每线程写保护
    DualMapping,         // B: 双映射
    MprotectSafepoint,   // C: mprotect + 全局安全点
};

class WXMemory {
public:
    WXMemory(size_t codeCapacity, size_t dataCapacity);
    ~WXMemory();

    WXMemory(const WXMemory&) = delete;
    WXMemory& operator=(const WXMemory&) = delete;

    // 可执行映射基址（对外只暴露 RX 视角）。
    uint8_t* execBase() const { return execBase_; }
    // 可写映射基址：A 模式下与 execBase 相同（受线程开关保护），
    // B 模式下是另一个虚拟地址，C 模式下也相同（补丁时临时提权）。
    uint8_t* writeBase() const { return writeBase_; }
    uint8_t* dataBase() const { return dataBase_; }
    size_t   codeCapacity() const { return codeCap_; }
    size_t   dataCapacity() const { return dataCap_; }
    WxMode   mode() const { return mode_; }

    // RAII 写窗口：构造期间当前线程允许写代码页，析构自动恢复执行态。
    // C 模式下构造/析构会触发 mprotect —— 调用方必须持有全局安全点
    // （CodePatcher 已保证），直接裸用会在 debug 断言里报错。
    class WriteGuard {
    public:
        explicit WriteGuard(WXMemory& mem);
        ~WriteGuard();
        WriteGuard(const WriteGuard&) = delete;
        WriteGuard& operator=(const WriteGuard&) = delete;
    private:
        WXMemory& mem_;
    };

    // 刷新指令缓存（写入完成、恢复执行前调用）。
    static void flushIcache(uint8_t* addr, size_t len);

    // 数据槽分配（8 字节对齐），返回槽 id 与地址。
    uint32_t allocDataSlot();
    void*    slotAddr(uint32_t id) const;
    void     writeSlot(uint32_t id, uint64_t value);  // 8 字节原子写

private:
    size_t   codeCap_ = 0;
    size_t   dataCap_ = 0;
    size_t   dataUsed_ = 0;
    uint8_t* execBase_ = nullptr;
    uint8_t* writeBase_ = nullptr;
    uint8_t* dataBase_ = nullptr;
    int      memfd_ = -1;          // B 模式持有
    WxMode   mode_ = WxMode::MprotectSafepoint;

    void initMapJit();
    void initMapJitRwCycle();      // A 回退：MAP_JIT 纯 RW + mprotect 翻转
    void initDualMapping();
    void initMprotectFallback();
    void initDataArena(size_t capacity);
};

}  // namespace jit_harden
