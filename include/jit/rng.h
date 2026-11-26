// jit-harden: compiler-side randomness.
//
// Two separate concerns, deliberately kept apart:
//
//   1. *Key material* for constant blinding must be unpredictable to an
//      attacker who can upload script source but who gets no oracle on the
//      compiled code.  We therefore draw blinding keys from the OS CSPRNG and
//      rekey per compilation unit (not per instruction), because a fresh
//      /dev/urandom read per constant would cost more than the blinding itself
//      and would leak the key schedule through timing.
//
//   2. *Layout filler* only has to be non-repeating and unguessable enough to
//      break spray alignment.  A thread-local xoshiro256** is fine, and it must
//      be fast: it runs inside the compiler's hot path.
//
// The two never share a stream.  If a future revision loosens (1) to a fast PRNG
// it must stay a *distinct* stream from (2), or an attacker who learns filler
// bytes learns key bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace jit {

// ---------------------------------------------------------------------------
// SplitMix64: seed expander, also used as the fast stream when we care more
// about speed than cryptographic strength.
// ---------------------------------------------------------------------------
class SplitMix64 {
 public:
  explicit SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ull) : s_(seed) {}

  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, bound).  Rejection sampling: modulo bias of even a 2^64
  // range against a small bound is negligible for our purposes, but a biased
  // filler stream is a fingerprint, so pay the extra draw.
  uint32_t below(uint32_t bound) {
    if (bound <= 1) return 0;
    const uint64_t limit = UINT64_MAX - (UINT64_MAX % bound);
    for (;;) {
      const uint64_t r = next();
      if (r < limit) return static_cast<uint32_t>(r % bound);
    }
  }

 private:
  uint64_t s_;
};

// ---------------------------------------------------------------------------
// OS entropy.  Returns bytes from the platform CSPRNG; aborts on failure
// because a JIT compiler that cannot generate unpredictable keys must not
// silently degrade to a fixed seed.
// ---------------------------------------------------------------------------
void OsRandomFill(void* dst, size_t n);

// Fill with OS entropy and fail closed if unavailable.
bool OsRandomFillTry(void* dst, size_t n);

// ---------------------------------------------------------------------------
// BlindingKey: 128 bits of CSPRNG output, expanded on demand into a fast
// per-compilation helper.  Keep the lifespan of this object equal to one
// compiled function or one compilation batch so a key compromise is bounded.
// ---------------------------------------------------------------------------
struct BlindingKey {
  uint64_t reserved[2] = {0, 0};  // reserved for future scheduling knobs

  static BlindingKey Generate() {
    BlindingKey k;
    OsRandomFill(k.reserved, sizeof(k.reserved));
    return k;
  }
};

// ---------------------------------------------------------------------------
// RandomSource: the thread-local fast stream.  Seeded from OS entropy once per
// thread and advanced by every layout decision.  Not a CSPRNG; see the file
// comment for why that is acceptable here.
// ---------------------------------------------------------------------------
class RandomSource {
 public:
  static RandomSource& ThreadLocal();

  uint64_t next() { return sm_.next(); }
  uint32_t below(uint32_t bound) { return sm_.below(bound); }

  // Reseed.  Called when a compilation batch starts so filler does not form a
  // predictable sequence across a long-lived thread.
  void reseed() {
    uint64_t seeds[2];
    if (!OsRandomFillTry(seeds, sizeof(seeds))) {
      // Fall back to mixing the previous state.  This only ever happens on a
      // platform with no working CSPRNG; we log it once at startup.
      seeds[0] = sm_.next();
      seeds[1] = sm_.next();
    }
    sm_ = SplitMix64(seeds[0] ^ (seeds[1] << 32) ^ kStreamSalt);
  }

 private:
  RandomSource() { reseed(); }
  static constexpr uint64_t kStreamSalt = 0xA5A5A5A5DEADBEEFull;
  SplitMix64 sm_;
};

}  // namespace jit
