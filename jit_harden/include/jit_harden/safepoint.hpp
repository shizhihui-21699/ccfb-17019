#pragma once
//
// safepoint.hpp — 协作式 JIT 安全点
//
// 仅在“必须改写代码页且平台不支持无冲突写”（WxMode::MprotectSafepoint）
// 时需要。MAP_JIT / 双映射模式以及纯数据槽 IC 补丁不经过这里。
//
// 机制（与 V8/HotSpot 的 safepoint 同一思路）：
//   - 每个执行 JIT 的线程通过 MutatorScope 登记自己；
//   - JIT 代码在循环回边发射轮询桩（见 MacroAssembler::emitSafepointPoll），
//     检查数据页里的全局 poll 标志；
//   - 请求安全点时把标志置 1，线程在下一个回边进入
//     jit_harden_safepoint_poll()，把自己标记为 parked 并阻塞在条件变量；
//   - 请求方等到所有线程 parked 后执行 mprotect 补丁，结束后唤醒。
//
// 热路径开销：一次数据页加载 + 一次（预测正确的）不跳转分支，无系统调用。
//
#include <atomic>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>

namespace jit_harden {

class SafepointManager {
public:
    static SafepointManager& instance();

    // JIT 线程进入/退出引擎时登记。
    void registerThread();
    void unregisterThread();

    // 轮询桩回调（C 链接，JIT 代码 bl 到这里）。
    void poll();

    // 阻塞直到所有已登记 JIT 线程都停在安全点，返回一个 RAII 句柄，
    // 析构时恢复执行。补丁代码必须放在句柄生命周期内。
    class Safepoint {
    public:
        explicit Safepoint(SafepointManager& m);
        ~Safepoint();
        Safepoint(const Safepoint&) = delete;
        Safepoint& operator=(const Safepoint&) = delete;
    private:
        SafepointManager& m_;
    };
    Safepoint requestSafepoint();

    // debug 断言：mprotect 写窗口里调用，确认当前确实处于安全点。
    void assertAllMutatorsParked();

    // poll 标志字节的地址（写入数据槽 0，供 JIT 轮询桩读取）。
    uint8_t* pollFlagAddress() { return reinterpret_cast<uint8_t*>(&pollFlag_); }

private:
    std::mutex              mtx_;
    std::condition_variable cvParked_;
    std::condition_variable cvResume_;
    std::atomic<uint8_t>    pollFlag_{0};
    bool                    resuming_ = false;

    struct ThreadState {
        std::thread::id id;
        bool            parked = false;
    };
    std::vector<ThreadState> threads_;
    int                      activeSafepoints_ = 0;

    ThreadState& myState();
};

}  // namespace jit_harden
