#pragma once
// 极简测试框架：断言 + 计数，不引入外部依赖。
// 注意：所有系统头必须在命名空间外包含，否则标准声明会被嵌套进命名空间。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <csignal>
#include <setjmp.h>

namespace jittest {

inline int& failures() { static int n = 0; return n; }
inline int& checks() { static int n = 0; return n; }

#define CHECK(cond) do { \
    ++jittest::checks(); \
    if (!(cond)) { \
        ++jittest::failures(); \
        std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
    } } while (0)

inline int summary(const char* suite) {
    std::printf("[%s] %d checks, %d failures\n",
                suite, checks(), failures());
    return failures() == 0 ? 0 : 1;
}

// 在代码页上做一次“预期失败”的写访问（W^X 验证用）。
// 信号处理把控制流弹回 setjmp 点。
inline jmp_buf& faultJmp() { static jmp_buf b; return b; }

inline void faultHandler(int) { longjmp(faultJmp(), 1); }

struct ScopedFaultGuard {
    ScopedFaultGuard() {
        std::signal(SIGBUS, faultHandler);
        std::signal(SIGSEGV, faultHandler);
    }
    ~ScopedFaultGuard() {
        std::signal(SIGBUS, SIG_DFL);
        std::signal(SIGSEGV, SIG_DFL);
    }
};

}  // namespace jittest
