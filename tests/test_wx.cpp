// W^X invariant tests.
//
// WHAT W^X MEANS ON EACH PLATFORM (this matters; the naive "no page is RWX"
// assertion is wrong on macOS and right on Linux):
//
//   Linux dual-map: two virtual mappings of one physical page — a RW alias and
//     an RX alias.  No *page* is ever RWX, and we assert that from
//     /proc/self/maps.
//
//   macOS MAP_JIT: the page is mapped PROT_READ|PROT_WRITE|PROT_EXEC because
//     that is what Apple's sanctioned JIT API requires; W^X is enforced by the
//     hardware per-thread (APRR) via pthread_jit_write_protect_np().  So the
//     invariant is not "the page is not RWX" but "the *calling thread* can
//     never write and execute the same page at the same instant": writes fault
//     while write protection is armed.  We assert that directly by catching the
//     fault.
//
//   Fresh-page flip: a staging page is RW, flipped once to RX.  No page is ever
//     RWX, and hot patching is refused.
//
// The test therefore checks the *platform's actual guarantee*, not a
// lowest-common-denominator proxy.
#include <csignal>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "jit/code_arena.h"

#include "test_common.h"

using namespace jit;

namespace {

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>

struct Perm { uintptr_t start, end; bool r, w, x; };

std::vector<Perm> QueryMappings() {
  std::vector<Perm> out;
  mach_vm_address_t addr = 0;
  for (;;) {
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t cnt = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t obj = MACH_PORT_NULL;
    kern_return_t kr = mach_vm_region(
        mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
        reinterpret_cast<vm_region_info_t>(&info), &cnt, &obj);
    if (kr != KERN_SUCCESS || size == 0) break;
    out.push_back({static_cast<uintptr_t>(addr), static_cast<uintptr_t>(addr + size),
                   (info.protection & VM_PROT_READ) != 0,
                   (info.protection & VM_PROT_WRITE) != 0,
                   (info.protection & VM_PROT_EXECUTE) != 0});
    addr += size;
  }
  return out;
}
#else
#include <fstream>
struct Perm { uintptr_t start, end; bool r, w, x; };
std::vector<Perm> QueryMappings() {
  std::vector<Perm> out;
  std::ifstream f("/proc/self/maps");
  std::string line;
  while (std::getline(f, line)) {
    unsigned long a = 0, b = 0; char perms[5] = {0};
    if (std::sscanf(line.c_str(), "%lx-%lx %4s", &a, &b, perms) == 3)
      out.push_back({a, b, perms[0] == 'r', perms[1] == 'w', perms[2] == 'x'});
  }
  return out;
}
#endif

bool PermsFor(uintptr_t p, Perm* out) {
  for (const Perm& m : QueryMappings())
    if (p >= m.start && p < m.end) { *out = m; return true; }
  return false;
}

// ---------------------------------------------------------------------------
// Fault harness: try to write a byte and report whether it faulted.
// ---------------------------------------------------------------------------
sigjmp_buf g_jb;
volatile sig_atomic_t g_caught = 0;

void FaultHandler(int sig, siginfo_t*, void*) {
  g_caught = sig;
  siglongjmp(g_jb, 1);
}

struct FaultGuard {
  struct sigaction old_bus{}, old_seg{};
  FaultGuard() {
    struct sigaction sa{};
    sa.sa_sigaction = FaultHandler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGBUS, &sa, &old_bus);
    sigaction(SIGSEGV, &sa, &old_seg);
  }
  ~FaultGuard() {
    sigaction(SIGBUS, &old_bus, nullptr);
    sigaction(SIGSEGV, &old_seg, nullptr);
  }
};

// Returns true if the write faulted.
bool WriteFaults(volatile uint8_t* p) {
  g_caught = 0;
  if (sigsetjmp(g_jb, 1) == 0) {
    *p = 0x90;
    return false;
  }
  return g_caught != 0;
}

void TestBackendReport() {
  const WxCapability& c = ProbeWx();
  std::printf("  backend=%s hot_patch=%d thread_local=%d  (%s)\n",
              WxBackendName(ActiveWxBackend()), (int)c.supports_hot_patch,
              (int)c.thread_local_toggle, c.reason.c_str());
  TCHECK(!c.reason.empty());
}

// ---------------------------------------------------------------------------
// Linux dual-map: no page RWX, ever.
// ---------------------------------------------------------------------------
void TestDualMapNoWxPage() {
  CodeArena arena(4096, 2, WxBackend::kDualMap);
  // The page-permission model below is specific to the Linux dual mapping.  On
  // other hosts the arena downgrades and the guarantee is proved by faulting in
  // TestAppleJitWriteProtection instead.
  if (arena.backend() != WxBackend::kDualMap) {
    std::printf("  (dual-map unavailable here; page-permission check skipped)\n");
    return;
  }
  Region* r = arena.AcquireRegion();
  TCHECK(r != nullptr);
  if (!r) return;
  r->BeginWrite();
  std::memcpy(r->wr(), "\x1f\x20\x03\xd5", 4);
  Perm pw{}, px{};
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->wr()), &pw));
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &px));
  TCHECK(pw.w); TCHECK(!pw.x);
  TCHECK(px.x); TCHECK(!px.w);
  r->Publish(4);
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &px));
  TCHECK(px.x); TCHECK(!px.w);
  arena.ReleaseRegion(r);
}

// ---------------------------------------------------------------------------
// macOS MAP_JIT: write protection is per-thread and enforced by faulting.
// ---------------------------------------------------------------------------
void TestAppleJitWriteProtection() {
#if defined(__APPLE__)
  CodeArena arena(4096, 2, WxBackend::kAppleJit);
  if (arena.backend() != WxBackend::kAppleJit) {
    std::printf("  (MAP_JIT unavailable; skipping)\n");
    return;
  }
  Region* r = arena.AcquireRegion();
  TCHECK(r != nullptr);
  if (!r) return;

  FaultGuard guard;

  // While write protection is armed (default), a write through the JIT pointer
  // must fault: the thread cannot write and execute at once.
  pthread_jit_write_protect_np(1);
  TCHECK(WriteFaults(r->rx()));

  // While it is disarmed for this thread, the write succeeds.
  pthread_jit_write_protect_np(0);
  TCHECK(!WriteFaults(r->rx()));

  // Publish re-arms it; writes fault again.
  std::memcpy(r->wr(), "\x1f\x20\x03\xd5", 4);
  r->Publish(4);
  TCHECK(WriteFaults(r->rx()));

  // Stratospheric check: the page may be RWX in the page table (Apple's model),
  // but the thread protection is what matters, and we proved it above.
  Perm p{};
  if (PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &p)) {
    std::printf("  MAP_JIT page perms from kernel: r=%d w=%d x=%d "
                "(W^X enforced per-thread, not by page perms)\n",
                (int)p.r, (int)p.w, (int)p.x);
    TCHECK(p.x);  // must be executable
  }
  arena.ReleaseRegion(r);
#else
  std::printf("  (not macOS; skipping MAP_JIT test)\n");
#endif
}

// ---------------------------------------------------------------------------
// Hot patch must not change page permissions on the executing alias.
// ---------------------------------------------------------------------------
void TestPatchDoesNotChangePerms() {
  CodeArena arena(4096, 2);
  Region* r = arena.AcquireRegion();
  TCHECK(r != nullptr);
  if (!r) return;
  r->BeginWrite();
  for (int i = 0; i < 4; ++i) {
    r->Alloc(4);
    std::memcpy(r->wr() + i * 4, "\x1f\x20\x03\xd5", 4);
  }
  r->Publish(16);

  Perm before{}, after{};
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &before));
  const bool patched = r->Patch32(0, 0xD503201Fu);
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &after));
  TCHECK_EQ(before.x, after.x);
  TCHECK_EQ(before.w, after.w);
  if (arena.supports_hot_patch()) TCHECK(patched);
  TCHECK_EQ(r->Read32(0), 0xD503201Fu);  // visible through the exec view
  arena.ReleaseRegion(r);
}

void TestFreshFlipRefusesPatch() {
  CodeArena arena(4096, 2, WxBackend::kFreshFlip);
  Region* r = arena.AcquireRegion();
  TCHECK(r != nullptr);
  if (!r) return;
  r->BeginWrite();
  std::memcpy(r->wr(), "\x1f\x20\x03\xd5", 4);
  r->Publish(4);
  TCHECK(!r->Patch32(0, 0xD503201Fu));  // refuse, never silently RWX
  Perm p{};
  TCHECK(PermsFor(reinterpret_cast<uintptr_t>(r->rx()), &p));
  TCHECK(p.x);
#if !defined(__APPLE__)
  TCHECK(!p.w);  // on Linux the flipped page is strictly RX
#endif
  arena.ReleaseRegion(r);
}

}  // namespace

int main() {
  TestBackendReport();
  TestDualMapNoWxPage();
  TestAppleJitWriteProtection();
  TestPatchDoesNotChangePerms();
  TestFreshFlipRefusesPatch();
  jittest::Report("wx");
  return jittest::Exit();
}
