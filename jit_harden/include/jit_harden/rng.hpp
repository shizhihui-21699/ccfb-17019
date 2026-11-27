#pragma once
//
// rng.hpp — 随机数来源
//
// 加固逻辑里所有“不可预测”的东西（致盲 key、代码随机偏移、填充长度、
// 寄存器选择）都必须来自密码学安全随机源，绝不能用 rand()/时间戳，
// 否则攻击者可以预测 key，直接还原常量、预测代码布局。
//
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#if defined(__APPLE__)
#include <Security/Security.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace jit_harden {

// 统一的 CSPRNG 接口。生产环境优先使用平台 CSPRNG；
// 测试环境可注入 DeterministicRng 做可复现的单元测试。
class Rng {
public:
    virtual ~Rng() = default;
    virtual uint64_t nextU64() = 0;

    uint32_t nextU32() { return static_cast<uint32_t>(nextU64() >> 32); }

    // 返回 [0, bound) 内的均匀值（拒绝采样，避免取模偏置）。
    uint64_t nextBounded(uint64_t bound) {
        if (bound <= 1) return 0;
        const uint64_t mask = ~uint64_t(0);
        const uint64_t limit = mask - (mask % bound);
        for (;;) {
            uint64_t v = nextU64();
            if (v < limit) return v % bound;
        }
    }
};

// 平台 CSPRNG：
//   macOS : SecRandomCopyBytes
//   Linux : getrandom(2)
// 两者都是内核支持的安全随机源，失败直接终止进程（降级成弱随机源
// 会让整个致盲机制失去意义，宁可拒绝服务也不能静默继续）。
class SecureRng final : public Rng {
public:
    uint64_t nextU64() override {
        uint64_t value = 0;
#if defined(__APPLE__)
        if (SecRandomCopyBytes(kSecRandomDefault, sizeof(value),
                               reinterpret_cast<uint8_t*>(&value)) != errSecSuccess) {
            std::fprintf(stderr, "[jit_harden] CSPRNG failure, aborting\n");
            std::abort();
        }
#elif defined(__linux__)
        ssize_t off = 0;
        while (off < static_cast<ssize_t>(sizeof(value))) {
            ssize_t n = ::syscall(SYS_getrandom,
                                  reinterpret_cast<uint8_t*>(&value) + off,
                                  sizeof(value) - off, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                std::perror("getrandom");
                std::abort();
            }
            off += n;
        }
#else
#error "SecureRng: unsupported platform"
#endif
        return value;
    }
};

// 仅用于测试的确定性 RNG（xorshift128+）。严禁在生产代码里使用。
class DeterministicRng final : public Rng {
    uint64_t s_[2];
public:
    explicit DeterministicRng(uint64_t seed) {
        // 用 splitmix64 把任意种子扩散成两个非零状态字。
        uint64_t x = seed;
        auto splitmix = [&] {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        do { s_[0] = splitmix(); } while (s_[0] == 0);
        do { s_[1] = splitmix(); } while (s_[1] == 0);
    }

    uint64_t nextU64() override {
        uint64_t x = s_[0];
        uint64_t y = s_[1];
        s_[0] = y;
        x ^= x << 23;
        s_[1] = x ^ y ^ (x >> 17) ^ (y >> 26);
        return s_[1] + y;
    }
};

}  // namespace jit_harden
