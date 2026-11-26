// Tiny assertion harness shared by the tests.  No framework dependency.
#pragma once

#include <cstdio>
#include <cstdint>

namespace jittest {

inline int& failures() {
  static int f = 0;
  return f;
}

inline void Report(const char* name) {
  if (failures() == 0) {
    std::printf("[PASS] %s\n", name);
  } else {
    std::printf("[FAIL] %s (%d checks failed)\n", name, failures());
  }
}

inline int Exit() { return failures() == 0 ? 0 : 1; }

}  // namespace jittest

#define TCHECK(cond)                                                          \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);           \
      ++jittest::failures();                                                  \
    }                                                                         \
  } while (0)

#define TCHECK_EQ(a, b)                                                       \
  do {                                                                        \
    auto _a = (a);                                                            \
    auto _b = (b);                                                            \
    if (!(_a == _b)) {                                                        \
      std::printf("  FAIL %s:%d  %s == %s  (0x%llx vs 0x%llx)\n", __FILE__,   \
                  __LINE__, #a, #b, (unsigned long long)_a,                   \
                  (unsigned long long)_b);                                    \
      ++jittest::failures();                                                  \
    }                                                                         \
  } while (0)

#define TCHECK_NE(a, b)                                                       \
  do {                                                                        \
    auto _a = (a);                                                            \
    auto _b = (b);                                                            \
    if ((_a == _b)) {                                                         \
      std::printf("  FAIL %s:%d  %s != %s  (both 0x%llx)\n", __FILE__,        \
                  __LINE__, #a, #b, (unsigned long long)_a);                  \
      ++jittest::failures();                                                  \
    }                                                                         \
  } while (0)
