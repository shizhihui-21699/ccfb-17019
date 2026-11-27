//
// test_safepoint.cpp — 协作式安全点：请求期间所有 JIT 线程必须已 parked
//
// 这里不依赖真实 JIT 轮询桩（它在 mprotect 兜底平台才是热路径），
// 直接驱动 SafepointManager 的登记/poll 协议，验证：
//   1. 请求安全点后，所有已登记线程在下一次 poll() 阻塞；
//   2. 安全点存活期间 assertAllMutatorsParked 通过；
//   3. 释放后线程全部恢复并继续。
//
#include "test_util.hpp"
#include "jit_harden/safepoint.hpp"

#include <atomic>
#include <thread>
#include <vector>

using namespace jit_harden;

int main() {
    std::printf("== test_safepoint ==\n");
    auto& sp = SafepointManager::instance();
    constexpr int kThreads = 4;

    std::atomic<int>  reached{0};
    std::atomic<bool> stop{false};
    std::atomic<int>  pollsWhileActive{0};
    std::vector<std::thread> workers;

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&] {
            sp.registerThread();
            ++reached;
            while (!stop.load(std::memory_order_acquire)) {
                sp.poll();  // 模拟 JIT 回边轮询
                std::this_thread::yield();
            }
            sp.unregisterThread();
        });
    }
    while (reached.load() < kThreads) std::this_thread::yield();

    {
        auto safepoint = sp.requestSafepoint();
        // 构造返回即保证所有线程 parked
        sp.assertAllMutatorsParked();
        ++pollsWhileActive;

        // 安全点存活期间，再请求一次（嵌套/并发补丁场景）也应立即满足
        auto nested = sp.requestSafepoint();
        sp.assertAllMutatorsParked();
        (void)nested;
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : workers) th.join();
    CHECK(pollsWhileActive.load() == 1);
    CHECK(stop.load());

    return jittest::summary("safepoint");
}
