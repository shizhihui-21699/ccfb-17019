// jit-harden: executable memory with strict W^X and race-free hot patching.
//
// THE PROBLEM
//   A JIT that generates code into a page and later patches that same page
//   (inline caches, deoptimisation) has three options, all with sharp edges:
//
//     (a) Map RWX.  Violates W^X; an OOB write anywhere becomes code exec, and
//         hardened allocators / OS policy (macOS, SELinux) forbid it.
//     (b) Map RW, mprotect to RX, and mprotect back to RW to patch.  The
//         mprotect that makes an *executing* page writable races with every
//         thread currently inside it (stale TLB, half-written instruction
//         windows, SIGSEGV on some kernels).  Even with a stop-the-world or a
//         safepoint, patching stops the world — fatal for a game server.
//     (c) Write through a *different virtual alias* of the same physical pages
//         and never change the permissions of the executing alias.
//
// THE DESIGN HERE IS (c), with a platform-native variant where the OS provides
// one.  There are three backends, selected at runtime by capability probe:
//
//   kDualMap   Linux: one memfd, mapped twice — a PROT_READ|WRITE alias used
//              only for writing, and a PROT_READ|EXEC alias used only for
//              executing.  Neither alias is ever W+X.  New code is written via
//              the W alias and becomes visible to the X alias as soon as the
//              writer releases it (plus an explicit I-cache maintenance pass).
//              Patching an *already published* site is a 4-byte aligned atomic
//              store through the W alias; AArch64 guarantees a reader of an
//              aligned 32-bit location sees wholly-old or wholly-new, so a
//              thread executing there is never torn.
//
//   kAppleJit  macOS arm64: MAP_JIT plus pthread_jit_write_protect_np(), which
//              flips write permission for *the calling thread only* (APRR /
//              per-thread TCR under the hood).  Other threads keep executing
//              the RX view while the compiler writes.  This is Apple's
//              hardware version of the dual-map idea and is the only sanctioned
//              way to JIT on the platform.
//
//   kFreshFlip Fallback (other POSIX, or coarse policy): code is emitted into
//              a never-executed staging page, then flipped to RX *once*.  A
//              page that has never been executed by any thread can be flipped
//              safely.  Hot patching of published code is not supported in this
//              mode; Patch32() returns false and the caller must deopt.  This
//              keeps W^X absolute at the cost of losing in-place IC update.
//
// INVARIANTS (checked by tests/test_wx.cpp, aborted on in debug builds)
//   I1. No virtual page is ever mapped writable and executable at once.
//   I2. The executable alias's permissions are set once at creation and never
//       changed (except kFreshFlip's single staging->RX transition).
//   I3. Published code cannot be reached by a thread before Publish() returns.
//   I4. Patch32() is safe against concurrent execution of the same word.
//
// THREADING
//   * Only one thread may be inside BeginWrite for a given Region at a time;
//     the compiler owns a region for the duration of compiling one function.
//     Regions from the same arena may be written concurrently.
//   * Patch32() is safe to call concurrently from any number of mutator
//     threads, including while other threads execute the same code, and it does
//     not block them.
//   * Publish() must not overlap a Patch32() on the same region; the compiler
//     does not publish and patch concurrently by construction.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "jit/config.h"

namespace jit {

enum class WxBackend {
  kDualMap,
  kAppleJit,
  kFreshFlip,
};

const char* WxBackendName(WxBackend b);

// Result of the runtime capability probe, computed once.
struct WxCapability {
  WxBackend preferred;
  bool supports_hot_patch;  // in-place 4-byte patching of published code
  bool thread_local_toggle; // permission toggle is per-thread (Apple only)
  std::string reason;       // human-readable, for startup logs
};
const WxCapability& ProbeWx();

// Convenience accessor used by the compiler's hardening report.
WxBackend ActiveWxBackend();

// ---------------------------------------------------------------------------
// Region: a contiguous run of code bytes with two views.
// ---------------------------------------------------------------------------
class Region {
 public:
  Region() = default;
  ~Region();

  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;

  // Writable view.  Valid between BeginWrite and the matching Publish.
  uint8_t* wr() const { return wr_; }
  // Executable view.  Stable for the region's lifetime.
  uint8_t* rx() const { return rx_; }

  size_t capacity() const { return capacity_; }
  size_t used() const { return used_.load(std::memory_order_acquire); }
  uint32_t id() const { return id_; }
  WxBackend backend() const { return backend_; }

  // Open the write window.  On the Apple backend this turns write protection
  // off for the *calling thread only*; on every backend it asserts that no
  // other thread is writing this region.  Returns the writable base pointer.
  uint8_t* BeginWrite();

  // Reserve `bytes` at the region's bump pointer.  Returns the offset of the
  // reservation, or SIZE_MAX if the region is full.  Only valid between
  // BeginWrite and Publish.
  size_t Alloc(size_t bytes, size_t align = 4);

  // Close the write window: I-cache maintenance, publication fence, and (on
  // the Apple backend) re-arm RX for this thread.  `used` is the high-water
  // byte count that becomes visible.  No thread may be allowed to execute the
  // new bytes before Publish returns; the release store of `used_` provides
  // that ordering for callers that publish-before-handoff.
  void Publish(size_t used);

  // Reopen a published region for a full rewrite (used only by the code-cache
  // eviction path, after the caller guarantees no thread can execute it).
  void ReopenForRewrite();

  // Atomically replace the aligned 4-byte word at `byte_off` (offset within the
  // region) in already-published code.  Returns false if this backend cannot
  // hot-patch; the caller must then deopt and recompile.
  bool Patch32(size_t byte_off, uint32_t word);

  // Read back a published 32-bit word through the *executable* view (what the
  // CPU actually sees).  For tests and the verifier.
  uint32_t Read32(size_t byte_off) const;

 private:
  friend class CodeArena;
  void* base_;        // pointer to the exec alias base (rx_ == base_ + layout)
  uint8_t* wr_ = nullptr;
  uint8_t* rx_ = nullptr;
  size_t capacity_ = 0;
  size_t wr_capacity_ = 0;
  std::atomic<size_t> used_{0};
  std::atomic<bool> writing_{false};
  uint32_t id_ = 0;
  WxBackend backend_ = WxBackend::kFreshFlip;
  class CodeArena* owner_ = nullptr;  // for telemetry counters
  void* alloc_base_ = nullptr;   // for munmap on teardown
  size_t alloc_len_ = 0;
  int memfd_ = -1;               // kDualMap
  bool published_ = false;
};

// ---------------------------------------------------------------------------
// CodeArena: owns one slab of executable memory, hands out Regions, and hosts
// the per-function constant pool.
// ---------------------------------------------------------------------------
class CodeArena {
 public:
  // `slab_bytes` is the size of one region (one compiled function's code plus
  // its pool).  `max_regions` bounds the number of live functions.
  explicit CodeArena(size_t slab_bytes, size_t max_regions,
                     WxBackend backend = ActiveWxBackend());
  ~CodeArena();

  CodeArena(const CodeArena&) = delete;
  CodeArena& operator=(const CodeArena&) = delete;

  // Obtain an unused region for compiling one function.  Thread-safe; different
  // threads get different regions.  Returns nullptr when the arena is full.
  Region* AcquireRegion();

  // Return a region for reuse (after the function has been evicted and is no
  // longer reachable by any thread).  The caller must guarantee the region's
  // code cannot be executing.  This is not used by the demo but is the hook a
  // real engine needs for code-cache eviction.
  void ReleaseRegion(Region* r);

  bool supports_hot_patch() const { return cap_.supports_hot_patch; }
  WxBackend backend() const { return backend_; }

  // Telemetry sinks, called by Region on publish / patch / flush.
  void NotePublish() const { publishes_.fetch_add(1, std::memory_order_relaxed); }
  void NotePatch() const { patches_.fetch_add(1, std::memory_order_relaxed); }
  void NoteFlush(size_t bytes) const {
    flushes_.fetch_add(1, std::memory_order_relaxed);
    flush_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }

  // Telemetry for the hardening report / ops dashboards.
  struct Stats {
    uint64_t regions_created = 0;
    uint64_t publishes = 0;
    uint64_t patches = 0;
    uint64_t patch_fallbacks = 0;  // Patch32 refused -> caller deopted
    uint64_t icache_flushes = 0;
    uint64_t icache_flush_bytes = 0;
  };
  Stats stats() const;

 private:
  Region* CreateRegion();
  void DestroyRegion(Region* r);

  size_t slab_bytes_;
  size_t max_regions_;
  WxBackend backend_;
  WxCapability cap_;
  mutable std::mutex mu_;
  std::vector<std::unique_ptr<Region>> regions_;
  std::vector<Region*> free_list_;
  uint32_t next_id_ = 1;
  // Mutable so the const telemetry sinks below can bump them from a Region that
  // only holds a CodeArena*.
  mutable std::atomic<uint64_t> publishes_{0};
  mutable std::atomic<uint64_t> patches_{0};
  mutable std::atomic<uint64_t> patch_fallbacks_{0};
  mutable std::atomic<uint64_t> flushes_{0};
  mutable std::atomic<uint64_t> flush_bytes_{0};
};

// I-cache maintenance primitive.  On AArch64 this is dc cvau / ic ivau / dsb /
// isb for the range; on x86 it is a compiler barrier.  Exposed so the tests can
// reason about cost.
void FlushInstructionCache(void* begin, size_t bytes);

// ---------------------------------------------------------------------------
// DataArena: read-only-at-runtime pages for constant pools and literal
// addresses.
//
// WHY A SEPARATE, NON-EXECUTABLE ARENA
//   A "constant pool" for a JIT tempts you to put the pool in the same slab as
//   the code.  That is a mistake under this threat model: the pool holds values
//   derived from attacker-chosen constants, so if the pool shares an RX page,
//   those bytes are *executable spray material* and the pool becomes the very
//   surface blinding was meant to close.  Pools therefore live in ordinary
//   non-executable memory, mapped writable only while a function is being
//   compiled and published read-only thereafter.  Only compiler-chosen
//   addresses (helper entry points) and keyed pre-images (v^K) go in there; a
//   pre-image is safe to expose because the attacker cannot undo K without
//   reading the key, and a *read* oracle distinct from the write primitive is
//   not in the threat model (see docs/DESIGN.md).
// ---------------------------------------------------------------------------
class DataArena {
 public:
  explicit DataArena(size_t page_bytes);
  ~DataArena();

  DataArena(const DataArena&) = delete;
  DataArena& operator=(const DataArena&) = delete;

  // Reserve `bytes` of pool space, 8-byte aligned.  Returns a host pointer
  // usable for writing during compilation, or nullptr if full.  The page stays
  // writable until Seal() is called.
  void* Alloc(size_t bytes);

  // Drop write permission on every page.  Called once after a batch of
  // compilations; subsequent Alloc() calls re-open (copy-on-write style) if the
  // engine compiles more functions later.
  void Seal();

  // Offset of `p` from the arena base, in bytes.  Used to turn a pool pointer
  // into an LDR-literal delta relative to code in a different mapping — which
  // it cannot do, hence pools are addressed by absolute address materialised
  // through a code literal, not by LDR-literal across mappings.
  size_t OffsetOf(const void* p) const;

  uint8_t* base() const { return base_; }
  size_t size() const { return size_; }
  size_t used() const { return used_; }

 private:
  uint8_t* base_ = nullptr;
  size_t size_ = 0;
  size_t used_ = 0;
  bool sealed_ = false;
};

}  // namespace jit
