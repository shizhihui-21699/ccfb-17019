#include "jit_harden/safepoint.hpp"

#include <algorithm>
#include <cassert>

namespace jit_harden {

SafepointManager& SafepointManager::instance() {
    static SafepointManager mgr;
    return mgr;
}

void SafepointManager::registerThread() {
    std::lock_guard<std::mutex> lk(mtx_);
    threads_.push_back(ThreadState{std::this_thread::get_id(), false});
}

void SafepointManager::unregisterThread() {
    std::unique_lock<std::mutex> lk(mtx_);
    auto id = std::this_thread::get_id();
    // 如果线程在安全点期间退出登记（极端情况），先等本轮结束。
    cvResume_.wait(lk, [&] { return activeSafepoints_ == 0; });
    threads_.erase(std::remove_if(threads_.begin(), threads_.end(),
                                  [&](const ThreadState& s) { return s.id == id; }),
                   threads_.end());
}

SafepointManager::ThreadState& SafepointManager::myState() {
    auto id = std::this_thread::get_id();
    for (auto& s : threads_)
        if (s.id == id) return s;
    // 未登记的线程（例如测试线程直接调用）：给一个线程局部临时状态。
    thread_local ThreadState fallback{std::this_thread::get_id(), false};
    return fallback;
}

void SafepointManager::poll() {
    // 快路径：标志没置位直接返回（JIT 桩在调用前已做过一次 ldrb+cbnz，
    // 这里再读一次以消除与置位线程的竞态窗口）。
    if (pollFlag_.load(std::memory_order_acquire) == 0) return;

    std::unique_lock<std::mutex> lk(mtx_);
    if (activeSafepoints_ == 0) {
        // 标志是上一轮残留的滞后唤醒：清掉并返回。
        pollFlag_.store(0, std::memory_order_release);
        return;
    }
    ThreadState& s = myState();
    s.parked = true;
    cvParked_.notify_all();
    // 阻塞直到补丁完成、请求方释放安全点。
    cvResume_.wait(lk, [&] { return resuming_; });
    s.parked = false;
}

SafepointManager::Safepoint SafepointManager::requestSafepoint() {
    return Safepoint(*this);
}

SafepointManager::Safepoint::Safepoint(SafepointManager& m) : m_(m) {
    std::unique_lock<std::mutex> lk(m_.mtx_);
    m_.resuming_ = false;
    m_.activeSafepoints_++;
    // release：JIT 线程在回边看到标志后，其之前的所有内存操作
    // 对本线程后续补丁可见。
    m_.pollFlag_.store(1, std::memory_order_release);
    // 等所有已登记线程 parked。线程若正处于 native 调用中，
    // 会在返回 JIT 后的下一个回边到达（引擎可接受的停顿模型）。
    m_.cvParked_.wait(lk, [&] {
        for (const auto& s : m_.threads_)
            if (!s.parked) return false;
        return true;
    });
}

SafepointManager::Safepoint::~Safepoint() {
    std::lock_guard<std::mutex> lk(m_.mtx_);
    m_.resuming_ = true;
    m_.activeSafepoints_--;
    if (m_.activeSafepoints_ == 0)
        m_.pollFlag_.store(0, std::memory_order_release);
    m_.cvResume_.notify_all();
}

void SafepointManager::assertAllMutatorsParked() {
    std::lock_guard<std::mutex> lk(mtx_);
    assert(activeSafepoints_ > 0 &&
           "mprotect write window opened without an active safepoint");
    for (const auto& s : threads_)
        assert(s.parked && "mutator thread not parked at code patch");
}

}  // namespace jit_harden

// JIT 轮询桩 bl 到这里（macro_assembler 里 slot 1 存放该地址）。
extern "C" void jit_harden_safepoint_poll() {
    jit_harden::SafepointManager::instance().poll();
}
