#include "jit_harden/wx_memory.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <stdexcept>

#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#include <pthread.h>
#include <errno.h>

#if defined(__APPLE__)
#include <mach/vm_statistics.h>
#include <dlfcn.h>
#include <libkern/OSCacheControl.h>  // sys_icache_invalidate
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/memfd.h>
#include <fcntl.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

namespace jit_harden {

// ---------------------------------------------------------------------
// 平台能力探测
// ---------------------------------------------------------------------
#if defined(__APPLE__) && defined(__arm64__)
using JitProtectFn = void (*)(int);
static JitProtectFn resolveJitProtect() {
    return reinterpret_cast<JitProtectFn>(
        dlsym(RTLD_DEFAULT, "pthread_jit_write_protect_np"));
}
static JitProtectFn g_jitProtect = resolveJitProtect();

// 注意：不要用“故意写受保护页 + 信号捕获 longjmp”来探测能力。Apple Silicon
// 上这种写触发的是 Mach 内存异常，其投递先于 BSD 信号，siglongjmp 恢复在
// 不同内核/调试器下不可靠。能力探测一律只看系统调用返回码，绝不故意制造故障。

// 探测 A（仅在显式开启时编译）：每线程写开关快路径。
// 现行 Apple Silicon 内核（含本机 macOS 26 / M 系列）禁止给带 PROT_EXEC 的
// 区域叠加写权限，pthread_jit_write_protect_np 对这种区域无效，因此默认不
// 尝试该模式。若部署目标是支持它的旧内核/虚拟化环境，可定义
// JIT_HARDEN_ENABLE_THREAD_SWITCH 并由集成方自行验证。
static bool probeThreadSwitchWritable() {
#ifdef JIT_HARDEN_ENABLE_THREAD_SWITCH
    // 即便启用，也只在能确认语义的环境使用；这里保持保守返回 false，
    // 由集成方替换为其平台的确定性探测。
    (void)g_jitProtect;
    return false;
#else
    return false;
#endif
}

// 探测 B（本机主路径）：MAP_JIT 纯 RW 映射 + RW<->RX mprotect 翻转。
// 全程只检查系统调用返回码，不产生任何内存故障：
//   禁止“可执行页再加 W”，但允许在纯 RW 与纯 RX 两个状态间切换，
//   从而严格维持 W^X。
static bool probeMprotectCycle() {
    const size_t kPage = 4096;
    void* p = ::mmap(nullptr, kPage, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (p == MAP_FAILED) return false;
    bool ok = false;
    if (::mprotect(p, kPage, PROT_READ | PROT_EXEC) == 0 &&
        ::mprotect(p, kPage, PROT_READ | PROT_WRITE) == 0 &&
        ::mprotect(p, kPage, PROT_READ | PROT_EXEC) == 0) {
        ok = true;
    }
    ::munmap(p, kPage);
    return ok;
}
#endif

static void die(const char* what) {
    std::perror(what);
    std::abort();
}

// ---------------------------------------------------------------------
// 构造：按平台选择策略
// ---------------------------------------------------------------------
WXMemory::WXMemory(size_t codeCapacity, size_t dataCapacity)
    : codeCap_(codeCapacity), dataCap_(dataCapacity) {
#if defined(__APPLE__) && defined(__arm64__)
    if (probeThreadSwitchWritable()) {
        // 快路径：MAP_JIT + 每线程写开关，补丁不影响其他执行线程。
        mode_ = WxMode::MapJitThreadSwitch;
        initMapJit();
    } else if (probeMprotectCycle()) {
        // 本机路径：MAP_JIT 纯 RW 映射，靠 RW<->RX mprotect 翻转。
        // 复用 MprotectSafepoint 的 WriteGuard 逻辑，但区域带 MAP_JIT。
        mode_ = WxMode::MprotectSafepoint;
        initMapJitRwCycle();
    } else {
        // 最后兜底：普通匿名 RW 映射（无 MAP_JIT），同样靠 mprotect。
        mode_ = WxMode::MprotectSafepoint;
        initMprotectFallback();
    }
#elif defined(__linux__)
    mode_ = WxMode::DualMapping;
    initDualMapping();
#else
    mode_ = WxMode::MprotectSafepoint;
    initMprotectFallback();
#endif
    initDataArena(dataCapacity);
}

WXMemory::~WXMemory() {
    // 双映射模式下 exec/write 是两个不同虚拟地址，各自 munmap；
    // 单映射模式（MAP_JIT 线程开关、mprotect 翻转）两者相同，只解映射一次。
    if (execBase_ && execBase_ != writeBase_) {
        ::munmap(execBase_, codeCap_);
    }
    if (writeBase_) ::munmap(writeBase_, codeCap_);
    if (dataBase_) ::munmap(dataBase_, dataCap_);
    if (memfd_ >= 0) ::close(memfd_);
}
// ---------------------------------------------------------------------
// A. macOS arm64: MAP_JIT + 每线程写保护
// ---------------------------------------------------------------------
#if defined(__APPLE__) && defined(__arm64__)
void WXMemory::initMapJit() {
    // 快路径模式：带 PROT_EXEC 的 MAP_JIT 区域，写由每线程开关使能。
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT;
    void* p = ::mmap(nullptr, codeCap_,
                     PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0);
    if (p == MAP_FAILED) die("mmap MAP_JIT");
    execBase_ = writeBase_ = static_cast<uint8_t*>(p);
    g_jitProtect(0);  // 主线程默认进入执行态（写关闭）
}

void WXMemory::initMapJitRwCycle() {
    // 本机 W^X 路径：MAP_JIT 区域以纯 RW 建立（无 PROT_EXEC）。
    // 静态状态下它可写不可执行；WriteGuard 在安装/补丁后 mprotect 转 RX。
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT;
    void* p = ::mmap(nullptr, codeCap_, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (p == MAP_FAILED) die("mmap MAP_JIT (RW cycle)");
    execBase_ = writeBase_ = static_cast<uint8_t*>(p);
    if (::mprotect(p, codeCap_, PROT_READ | PROT_EXEC) != 0)
        die("mprotect MAP_JIT initial RX");
}
#endif

// ---------------------------------------------------------------------
// B. Linux: memfd 双映射
// ---------------------------------------------------------------------
#if defined(__linux__)
static int createMemfd(size_t size) {
    int fd = static_cast<int>(::syscall(SYS_memfd_create, "jit_harden_code",
                                        MFD_CLOEXEC));
    if (fd < 0) die("memfd_create");
    if (::ftruncate(fd, static_cast<off_t>(size)) != 0) die("ftruncate");
    return fd;
}

void WXMemory::initDualMapping() {
    memfd_ = createMemfd(codeCap_);
    void* rw = ::mmap(nullptr, codeCap_, PROT_READ | PROT_WRITE,
                      MAP_SHARED, memfd_, 0);
    if (rw == MAP_FAILED) die("mmap rw alias");
    void* rx = ::mmap(nullptr, codeCap_, PROT_READ | PROT_EXEC,
                      MAP_SHARED, memfd_, 0);
    if (rx == MAP_FAILED) die("mmap rx alias");
    writeBase_ = static_cast<uint8_t*>(rw);
    execBase_  = static_cast<uint8_t*>(rx);
}
#endif

// ---------------------------------------------------------------------
// C. 兜底：单映射。初始映射为 RW（可写、不可执行），每次写入经
//    WriteGuard 在写前临时加 PROT_WRITE|EXEC、写后降回 RX。
//    这样静态状态下代码页永远不是 RWX：要么 RW（无 X），要么 RX（无 W）。
// ---------------------------------------------------------------------
void WXMemory::initMprotectFallback() {
    void* p = ::mmap(nullptr, codeCap_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("mmap rw code");
    execBase_ = writeBase_ = static_cast<uint8_t*>(p);
    // 立即降为 RX，建立 W^X 不变量；后续写入由 WriteGuard 临时提权。
    if (::mprotect(p, codeCap_, PROT_READ | PROT_EXEC) != 0)
        die("mprotect initial RX");
}

// ---------------------------------------------------------------------
// 数据 arena：普通 RW、绝不可执行。
// ---------------------------------------------------------------------
void WXMemory::initDataArena(size_t capacity) {
    void* hint = execBase_ + codeCap_;
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(MAP_FIXED_NOREPLACE)
    void* p = ::mmap(hint, capacity, PROT_READ | PROT_WRITE,
                     flags | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED)
        p = ::mmap(nullptr, capacity, PROT_READ | PROT_WRITE, flags, -1, 0);
#else
    void* p = ::mmap(hint, capacity, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (p == MAP_FAILED)
        p = ::mmap(nullptr, capacity, PROT_READ | PROT_WRITE, flags, -1, 0);
#endif
    if (p == MAP_FAILED) die("mmap data arena");
    dataBase_ = static_cast<uint8_t*>(p);
}

// ---------------------------------------------------------------------
// 写窗口
// ---------------------------------------------------------------------
WXMemory::WriteGuard::WriteGuard(WXMemory& mem) : mem_(mem) {
    switch (mem_.mode_) {
#if defined(__APPLE__) && defined(__arm64__)
        case WxMode::MapJitThreadSwitch:
            // 只影响当前线程；其他正在执行 JIT 的线程完全无感。
            g_jitProtect(1);
            break;
#endif
        case WxMode::DualMapping:
            // RW 别名始终可写，无需任何系统调用。
            break;
        case WxMode::MprotectSafepoint:
            // 进程级权限翻转。CodePatcher 在调用前已 requestSafepoint()，
            // debug 构建由 assertAllMutatorsParked() 校验所有 JIT 线程已停车。
            // 关键：进入写态用“纯 RW”（不带 PROT_EXEC），而不是 RWX ——
            // 现行 Apple Silicon 内核禁止给可执行页叠加写权限，但允许
            // 在纯 RW 与纯 RX 两个状态间切换，从而严格维持 W^X。
            if (::mprotect(mem_.writeBase_, mem_.codeCap_,
                           PROT_READ | PROT_WRITE) != 0)
                die("mprotect add write (RW)");
            break;
    }
}

WXMemory::WriteGuard::~WriteGuard() {
    switch (mem_.mode_) {
#if defined(__APPLE__) && defined(__arm64__)
        case WxMode::MapJitThreadSwitch:
            flushIcache(mem_.execBase_, mem_.codeCap_);
            g_jitProtect(0);
            break;
#endif
        case WxMode::DualMapping:
            flushIcache(mem_.execBase_, mem_.codeCap_);
            break;
        case WxMode::MprotectSafepoint:
            flushIcache(mem_.execBase_, mem_.codeCap_);
            if (::mprotect(mem_.writeBase_, mem_.codeCap_,
                           PROT_READ | PROT_EXEC) != 0)
                die("mprotect remove write");
            break;
    }
}

void WXMemory::flushIcache(uint8_t* addr, size_t len) {
#if defined(__aarch64__)
#  if defined(__APPLE__)
    sys_icache_invalidate(addr, len);
#  else
    __builtin___clear_cache(reinterpret_cast<char*>(addr),
                           reinterpret_cast<char*>(addr + len));
#  endif
#else
    (void)addr; (void)len;
#endif
}

// ---------------------------------------------------------------------
// 数据槽（IC 槽 / key 槽 / poll 槽）—— 8 字节原子写
// ---------------------------------------------------------------------
uint32_t WXMemory::allocDataSlot() {
    constexpr size_t kSlot = 8;
    if (dataUsed_ + kSlot > dataCap_)
        throw std::runtime_error("WXMemory: data arena exhausted");
    uint32_t id = static_cast<uint32_t>(dataUsed_ / kSlot);
    dataUsed_ += kSlot;
    return id;
}

void* WXMemory::slotAddr(uint32_t id) const {
    return dataBase_ + static_cast<size_t>(id) * 8;
}

void WXMemory::writeSlot(uint32_t id, uint64_t value) {
    auto* p = reinterpret_cast<std::atomic<uint64_t>*>(slotAddr(id));
    std::atomic_store_explicit(p, value, std::memory_order_release);
}

}  // namespace jit_harden
