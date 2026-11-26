#include "jit/rng.h"

#include <cstdio>
#include <cstdlib>

#if defined(__APPLE__)
#include <stdlib.h>
#elif defined(__linux__)
#include <sys/random.h>
#include <unistd.h>
#endif

namespace jit {

namespace {

[[noreturn]] void EntropyFail(const char* why) {
  std::fprintf(stderr,
               "[jit-harden] FATAL: no OS entropy (%s). Refusing to compile "
               "code with predictable blinding keys.\n",
               why);
  std::abort();
}

}  // namespace

bool OsRandomFillTry(void* dst, size_t n) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
#if defined(__APPLE__)
  // arc4random_buf never fails and is fork-safe.
  arc4random_buf(p, n);
  (void)done;
  return true;
#elif defined(__linux__)
  while (done < n) {
    const ssize_t r = getrandom(p + done, n - done, 0);
    if (r > 0) {
      done += static_cast<size_t>(r);
      continue;
    }
    if (r < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
#else
  return false;
#endif
}

void OsRandomFill(void* dst, size_t n) {
  if (!OsRandomFillTry(dst, n)) EntropyFail("getrandom");
}

RandomSource& RandomSource::ThreadLocal() {
  // Intentionally leaked: RandomSource holds no resources that need orderly
  // destruction, and a static destructor here would race with detached
  // compiler threads during interpreter shutdown.
  thread_local RandomSource* src = new RandomSource();
  return *src;
}

}  // namespace jit
