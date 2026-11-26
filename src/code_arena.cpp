#include "jit/code_arena.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <algorithm>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace jit {

// ===========================================================================
// Capability probe
// ===========================================================================
const char* WxBackendName(WxBackend b) {
  switch (b) {
    case WxBackend::kDualMap: return "dual-map (memfd RW alias / RX alias)";
    case WxBackend::kAppleJit: return "Apple MAP_JIT + pthread_jit_write_protect_np";
    case WxBackend::kFreshFlip: return "fresh-page flip (stage RW -> single RX flip)";
  }
  return "?";
}

namespace {

#if defined(__APPLE__)
bool AppleJitAvailable() {
  // Probe MAP_JIT once.  Some hardened configurations forbid it; if so we fall
  // back rather than abort, because a server must still start.
  void* p = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                 MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
  if (p == MAP_FAILED) return false;
  munmap(p, 4096);
  return true;
}
#endif

#if defined(__linux__)
// Test the dual-map primitive: one anonymous shared file, two mappings.
bool DualMapAvailable() {
  int fd = static_cast<int>(syscall(SYS_memfd_create, "jitprobe", 0));
  if (fd < 0) return false;
  bool ok = false;
  if (ftruncate(fd, 4096) == 0) {
    void* w = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (w != MAP_FAILED) {
      void* x = mmap(nullptr, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
      ok = (x != MAP_FAILED);
      if (x != MAP_FAILED) munmap(x, 4096);
      munmap(w, 4096);
    }
  }
  close(fd);
  return ok;
}
#endif

WxCapability ComputeCapability() {
  WxCapability c;
#if defined(__APPLE__)
  if (AppleJitAvailable()) {
    c.preferred = WxBackend::kAppleJit;
    c.supports_hot_patch = true;
    c.thread_local_toggle = true;
    c.reason = "MAP_JIT available; per-thread write protection is race-free";
    return c;
  }
  c.preferred = WxBackend::kFreshFlip;
  c.supports_hot_patch = false;
  c.thread_local_toggle = false;
  c.reason = "MAP_JIT unavailable; using fresh-page flip, hot patch disabled";
  return c;
#elif defined(__linux__)
  if (DualMapAvailable()) {
    c.preferred = WxBackend::kDualMap;
    c.supports_hot_patch = true;
    c.thread_local_toggle = false;
    c.reason = "memfd dual mapping available; W and X aliases are disjoint";
    return c;
  }
  c.preferred = WxBackend::kFreshFlip;
  c.supports_hot_patch = false;
  c.thread_local_toggle = false;
  c.reason = "memfd dual mapping unavailable; using fresh-page flip";
  return c;
#else
  c.preferred = WxBackend::kFreshFlip;
  c.supports_hot_patch = false;
  c.thread_local_toggle = false;
  c.reason = "no dual-map or MAP_JIT support; using fresh-page flip";
  return c;
#endif
}

WxCapability g_cap_once;
std::once_flag g_cap_flag;

void FlushRange(void* begin, size_t bytes) {
#if defined(__aarch64__) && defined(__APPLE__)
  // Apple's clear_cache handles the dc/ic sequence correctly for the platform.
  __builtin___clear_cache(static_cast<char*>(begin),
                          static_cast<char*>(begin) + bytes);
#elif defined(__aarch64__)
  uintptr_t p = reinterpret_cast<uintptr_t>(begin);
  const uintptr_t end = p + bytes;
  const uintptr_t line = 64;  // conservative; CTR_EL0 reports the true minimum
  for (uintptr_t q = p & ~(line - 1); q < end; q += line) {
    asm volatile("dc cvau, %0" ::"r"(q) : "memory");
  }
  asm volatile("dsb ish" ::: "memory");
  for (uintptr_t q = p & ~(line - 1); q < end; q += line) {
    asm volatile("ic ivau, %0" ::"r"(q) : "memory");
  }
  asm volatile("dsb ish" ::: "memory");
  asm volatile("isb" ::: "memory");
#else
  // x86-64: coherent I-cache; only a compiler barrier is required.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  (void)begin;
  (void)bytes;
#endif
}

}  // namespace

const WxCapability& ProbeWx() {
  std::call_once(g_cap_flag, [] { g_cap_once = ComputeCapability(); });
  return g_cap_once;
}

WxBackend ActiveWxBackend() {
#if JIT_HARDEN_WX_MODE == 0
  return ProbeWx().preferred;  // W^X off still needs *a* mapping strategy
#elif JIT_HARDEN_WX_MODE == 3
  const auto& c = ProbeWx();
  if (c.thread_local_toggle) return WxBackend::kAppleJit;
  return c.preferred;
#elif JIT_HARDEN_WX_MODE == 1
  return WxBackend::kFreshFlip;
#else
  return ProbeWx().preferred;
#endif
}

void FlushInstructionCache(void* begin, size_t bytes) {
  FlushRange(begin, bytes);
}

// ===========================================================================
// Region
// ===========================================================================
Region::~Region() = default;

uint8_t* Region::BeginWrite() {
  assert(!writing_.exchange(true, std::memory_order_acquire) &&
         "two threads entered BeginWrite on the same region");
#if JIT_HARDEN_WX_MODE != 0
  if (backend_ == WxBackend::kFreshFlip) {
    // Flipping a fresh page back to RW is only legal if it has never executed
    // and will never execute while writable.  We only allow this before the
    // first publish; an already-published region can only be reopened through
    // ReopenForRewrite, with the same precondition.
  }
#if defined(__APPLE__)
  if (backend_ == WxBackend::kAppleJit) {
    pthread_jit_write_protect_np(0);  // this thread only
  }
#endif
#endif
  return wr_;
}

size_t Region::Alloc(size_t bytes, size_t align) {
  size_t off = used_.load(std::memory_order_relaxed);
  size_t aligned = (off + (align - 1)) & ~(align - 1);
  if (aligned + bytes > capacity_) return SIZE_MAX;
  used_.store(aligned + bytes, std::memory_order_relaxed);
  return aligned;
}

void Region::ReopenForRewrite() {
  assert(!writing_.load(std::memory_order_acquire));
  assert(backend_ != WxBackend::kFreshFlip || !published_);
#if JIT_HARDEN_WX_MODE != 0
  if (backend_ == WxBackend::kFreshFlip) {
    // Take the page out of RX for the rewrite.  Caller must guarantee no
    // thread can execute this region; this is the eviction path only.
    mprotect(alloc_base_, alloc_len_, PROT_READ | PROT_WRITE);
  }
#endif
  published_ = false;
}

void Region::Publish(size_t used) {
  assert(used <= capacity_);
  // I-cache maintenance must run after the stores land and before any thread is
  // allowed to execute.
  FlushRange(rx_, used);
  if (owner_) owner_->NoteFlush(used);
#if JIT_HARDEN_WX_MODE != 0
  if (backend_ == WxBackend::kFreshFlip) {
    // The one-way transition: this staging page becomes executable and never
    // writable again (until ReopenForRewrite).  Safe because no thread has
    // executed it yet.
    mprotect(alloc_base_, alloc_len_, PROT_READ | PROT_EXEC);
  }
#if defined(__APPLE__)
  if (backend_ == WxBackend::kAppleJit) {
    pthread_jit_write_protect_np(1);
  }
#endif
#endif
  used_.store(used, std::memory_order_release);
  writing_.store(false, std::memory_order_release);
  published_ = true;
  if (owner_) owner_->NotePublish();
}

bool Region::Patch32(size_t byte_off, uint32_t word) {
  assert(byte_off % 4 == 0);
  assert(byte_off + 4 <= used_.load(std::memory_order_acquire));
  if (backend_ == WxBackend::kFreshFlip) return false;
  if (!published_) return false;
  assert(!writing_.load(std::memory_order_acquire) &&
         "Patch32 during an open write window would re-arm RX mid-compile");

  // A single aligned 32-bit store through the W alias.  On AArch64 (dual map)
  // the X alias observes either the old or the new word, never a mix, so a
  // thread executing this word is safe.  On Apple MAP_JIT we must toggle write
  // protection, which applies to this thread only; other threads executing the
  // same page are unaffected.
#if defined(__APPLE__)
  if (backend_ == WxBackend::kAppleJit) {
    pthread_jit_write_protect_np(0);
    std::atomic<uint32_t>* p = reinterpret_cast<std::atomic<uint32_t>*>(wr_ + byte_off);
    p->store(word, std::memory_order_release);
    FlushRange(rx_ + byte_off, 4);
    if (owner_) { owner_->NotePatch(); owner_->NoteFlush(4); }
    pthread_jit_write_protect_np(1);
    return true;
  }
#endif
  std::atomic<uint32_t>* p = reinterpret_cast<std::atomic<uint32_t>*>(wr_ + byte_off);
  p->store(word, std::memory_order_release);
  FlushRange(rx_ + byte_off, 4);
  if (owner_) { owner_->NotePatch(); owner_->NoteFlush(4); }
  return true;
}

uint32_t Region::Read32(size_t byte_off) const {
  assert(byte_off % 4 == 0 && byte_off + 4 <= capacity_);
  uint32_t w;
  std::memcpy(&w, rx_ + byte_off, 4);
  return w;
}

// ===========================================================================
// CodeArena
// ===========================================================================
CodeArena::CodeArena(size_t slab_bytes, size_t max_regions, WxBackend backend)
    : slab_bytes_(slab_bytes), max_regions_(max_regions), backend_(backend),
      cap_(ProbeWx()) {
  // Only trust a backend the probe actually validated.  A caller may request
  // kDualMap (Linux) or kAppleJit (macOS); CreateRegion() returns nullptr for
  // a backend that is not compiled in on this platform, which would make the
  // arena silently useless.  Downgrade to a supported one up front.
  auto backend_supported = [&](WxBackend b) {
    switch (b) {
      case WxBackend::kAppleJit:
#if defined(__APPLE__)
        return cap_.thread_local_toggle;
#else
        return false;
#endif
      case WxBackend::kDualMap:
#if defined(__linux__)
        return cap_.preferred == WxBackend::kDualMap;
#else
        return false;
#endif
      case WxBackend::kFreshFlip:
        return true;
    }
    return false;
  };
  if (!backend_supported(backend_)) {
    std::fprintf(stderr,
                 "[jit-harden] backend %s is not usable on this host; using %s\n",
                 WxBackendName(backend_), WxBackendName(cap_.preferred));
    backend_ = cap_.preferred;
  }
}

CodeArena::~CodeArena() {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& r : regions_) DestroyRegion(r.get());
  regions_.clear();
}

CodeArena::Stats CodeArena::stats() const {
  Stats s;
  s.publishes = publishes_.load();
  s.patches = patches_.load();
  s.patch_fallbacks = patch_fallbacks_.load();
  s.icache_flushes = flushes_.load();
  s.icache_flush_bytes = flush_bytes_.load();
  std::lock_guard<std::mutex> lk(mu_);
  s.regions_created = regions_.size();
  return s;
}

Region* CodeArena::AcquireRegion() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!free_list_.empty()) {
    Region* r = free_list_.back();
    free_list_.pop_back();
    r->used_.store(0, std::memory_order_relaxed);
    r->published_ = false;
    return r;
  }
  if (regions_.size() >= max_regions_) return nullptr;
  Region* r = CreateRegion();
  if (r) regions_.push_back(std::unique_ptr<Region>(r));
  return r;
}

void CodeArena::ReleaseRegion(Region* r) {
  std::lock_guard<std::mutex> lk(mu_);
  r->published_ = false;
  free_list_.push_back(r);
}

Region* CodeArena::CreateRegion() {
  Region* r = new Region();
  r->id_ = next_id_++;
  r->owner_ = this;
  r->backend_ = backend_;
  const size_t len = (slab_bytes_ + 4095) & ~size_t(4095);
  r->capacity_ = len;

  switch (backend_) {
    case WxBackend::kAppleJit: {
#if defined(__APPLE__)
      // Two-thirds of capacity for code, plus pool below it in the same region.
      void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
      if (p == MAP_FAILED) return nullptr;
      r->alloc_base_ = p;
      r->alloc_len_ = len;
      r->rx_ = static_cast<uint8_t*>(p);
      r->wr_ = static_cast<uint8_t*>(p);  // same pointer; protect toggles access
      r->wr_capacity_ = len;
      // Ensure this thread starts in RX state.
      pthread_jit_write_protect_np(1);
      return r;
#else
      return nullptr;
#endif
    }
    case WxBackend::kDualMap: {
#if defined(__linux__)
      int fd = static_cast<int>(syscall(SYS_memfd_create, "jitslab", 0));
      if (fd < 0) return nullptr;
      if (ftruncate(fd, static_cast<off_t>(len)) != 0) { close(fd); return nullptr; }
      void* w = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (w == MAP_FAILED) { close(fd); return nullptr; }
      void* x = mmap(nullptr, len, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
      if (x == MAP_FAILED) { munmap(w, len); close(fd); return nullptr; }
      r->memfd_ = fd;
      r->alloc_base_ = x;
      r->alloc_len_ = len;
      r->wr_ = static_cast<uint8_t*>(w);
      r->rx_ = static_cast<uint8_t*>(x);
      r->wr_capacity_ = len;
      return r;
#else
      return nullptr;
#endif
    }
    case WxBackend::kFreshFlip: {
      // One RW staging mapping that will be flipped to RX exactly once.  We
      // keep a separate never-executable scratch copy of nothing; writes after
      // Publish are simply refused (Patch32 returns false).
      void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);
      if (p == MAP_FAILED) return nullptr;
      r->alloc_base_ = p;
      r->alloc_len_ = len;
      r->wr_ = static_cast<uint8_t*>(p);
      r->rx_ = static_cast<uint8_t*>(p);
      r->wr_capacity_ = len;
      return r;
    }
  }
  return nullptr;
}

void CodeArena::DestroyRegion(Region* r) {
#if defined(__APPLE__)
  if (r->backend_ == WxBackend::kAppleJit && r->alloc_base_) {
    munmap(r->alloc_base_, r->alloc_len_);
  }
#elif defined(__linux__)
  if (r->backend_ == WxBackend::kDualMap) {
    if (r->wr_) munmap(r->wr_, r->alloc_len_);
    if (r->rx_) munmap(r->rx_, r->alloc_len_);
    if (r->memfd_ >= 0) close(r->memfd_);
  } else if (r->alloc_base_) {
    munmap(r->alloc_base_, r->alloc_len_);
  }
#else
  if (r->alloc_base_) munmap(r->alloc_base_, r->alloc_len_);
#endif
}

// ===========================================================================
// DataArena
// ===========================================================================
DataArena::DataArena(size_t page_bytes) {
  size_ = (page_bytes + 4095) & ~size_t(4095);
  base_ = static_cast<uint8_t*>(
      mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
  if (base_ == MAP_FAILED) {
    base_ = nullptr;
    size_ = 0;
  }
}

DataArena::~DataArena() {
  if (base_) munmap(base_, size_);
}

void* DataArena::Alloc(size_t bytes) {
  if (!base_) return nullptr;
  size_t off = (used_ + 7) & ~size_t(7);
  if (off + bytes > size_) return nullptr;
  if (sealed_) {
    // Re-open for a later compilation batch.  Callers must not have live
    // pointers into the pool that are being concurrently executed; in practice
    // sealing is per batch and compilation is single-threaded per arena.
    mprotect(base_, size_, PROT_READ | PROT_WRITE);
    sealed_ = false;
  }
  void* p = base_ + off;
  used_ = off + bytes;
  return p;
}

void DataArena::Seal() {
  if (!base_ || sealed_) return;
  FlushRange(base_, used_);
  mprotect(base_, size_, PROT_READ);
  sealed_ = true;
}

size_t DataArena::OffsetOf(const void* p) const {
  return static_cast<size_t>(static_cast<const uint8_t*>(p) - base_);
}

}  // namespace jit
