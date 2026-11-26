// jit-harden: x86-64 encoders and blinding.
//
// WHY BOTH ARCHITECTURES EXIST HERE
//   Game servers are split roughly evenly between x86-64 and AArch64, and the
//   spray mechanics differ enough that a defence designed on one can be wrong on
//   the other.  The x86-64 side is a real encoder (verified against the
//   assembler) but its *execution* tests are compiled out on an AArch64 host;
//   see tests/test_x86.cpp for how that is handled honestly.
//
// X86-64 SPRAY IS WORSE THAN AARCH64
//   `mov r32, imm32` is B8+rd followed by four contiguous immediate bytes, so an
//   attacker's literal IS a four-byte instruction sequence, at an offset they
//   control (entry + 1, or entry + 2 for the REX.W form).  There is no
//   alignment restriction to help the defender.  This is why x86-64 JIT spraying
//   is the canonical demo, and why blinding matters even more here.
//
// BLINDING ON X86-64
//   Same shape as AArch64: build a keyed pre-image, then fold the key back with
//   a register operand.  Note the extra subtlety that `xor r32, imm32` is itself
//   an imm32 instruction (81 /6), so for narrow values we use a register key
//   (`xor r32, r32`) which has no immediate at all.
#pragma once

#include <cstdint>
#include <cassert>
#include <vector>

#include "jit/config.h"

namespace jit {

// The encoder is host-independent: correctness of the bytes is testable (and
// tested) on any host by comparing against a cross-assembler.  Only *executing*
// the output requires an x86-64 host, and that gate lives in the tests.

// Register numbers (0..15).  The low 8 need no REX; r8..r15 need REX.B.
enum X64Reg : uint32_t {
  rax = 0, rcx = 1, rdx = 2, rbx = 3,
  rsp = 4, rbp = 5, rsi = 6, rdi = 7,
  r8 = 8, r9 = 9, r10 = 10, r11 = 11,
  r12 = 12, r13 = 13, r14 = 14, r15 = 15,
};

class CodeBufferX64 {
 public:
  size_t size() const { return bytes_.size(); }
  void clear() { bytes_.clear(); }
  void emit8(uint8_t b) { bytes_.push_back(b); }
  void emit32(uint32_t v) {
    for (int i = 0; i < 4; ++i) bytes_.push_back(static_cast<uint8_t>(v >> (8 * i)));
  }
  void emit64(uint64_t v) {
    for (int i = 0; i < 8; ++i) bytes_.push_back(static_cast<uint8_t>(v >> (8 * i)));
  }
  const uint8_t* data() const { return bytes_.data(); }
  std::vector<uint8_t>& bytes() { return bytes_; }

 private:
  std::vector<uint8_t> bytes_;
};

// REX prefix byte.  W = 64-bit operand, R/X/B extend ModRM/opcode reg fields.
inline void EmitRex(CodeBufferX64& b, bool w, bool r, bool x, bool bb) {
  const uint8_t rex = 0x40 | (w ? 8 : 0) | (r ? 4 : 0) | (x ? 2 : 0) | (bb ? 1 : 0);
  if (rex != 0x40) b.emit8(rex);
}

// mov r32, imm32  (B8+rd).  The attacker-favoured form.
inline void X64_MovR32Imm32(CodeBufferX64& b, uint32_t rd, uint32_t imm) {
  assert(rd < 16);
  EmitRex(b, false, false, false, rd >= 8);
  b.emit8(static_cast<uint8_t>(0xB8 + (rd & 7)));
  b.emit32(imm);
}

// mov r64, imm64  (REX.W B8+rd, 8-byte immediate).
inline void X64_MovR64Imm64(CodeBufferX64& b, uint32_t rd, uint64_t imm) {
  assert(rd < 16);
  EmitRex(b, true, false, false, rd >= 8);
  b.emit8(static_cast<uint8_t>(0xB8 + (rd & 7)));
  b.emit64(imm);
}

// mov r64, imm32 sign-extended (REX.W C7 /0).  Useful when the value fits.
inline void X64_MovR64Imm32(CodeBufferX64& b, uint32_t rd, int32_t imm) {
  assert(rd < 16);
  EmitRex(b, true, false, false, rd >= 8);
  b.emit8(0xC7);
  b.emit8(static_cast<uint8_t>(0xC0 | (rd & 7)));
  b.emit32(static_cast<uint32_t>(imm));
}

// xor r32, r32  (31 /r) — no immediate at all, the cleanest keying fixup.
inline void X64_XorR32R32(CodeBufferX64& b, uint32_t rd, uint32_t rs) {
  assert(rd < 16 && rs < 16);
  EmitRex(b, false, rs >= 8, false, rd >= 8);
  b.emit8(0x31);
  b.emit8(static_cast<uint8_t>(0xC0 | ((rs & 7) << 3) | (rd & 7)));
}
inline void X64_XorR64R64(CodeBufferX64& b, uint32_t rd, uint32_t rs) {
  assert(rd < 16 && rs < 16);
  EmitRex(b, true, rs >= 8, false, rd >= 8);
  b.emit8(0x31);
  b.emit8(static_cast<uint8_t>(0xC0 | ((rs & 7) << 3) | (rd & 7)));
}

// add/sub r, r (01 /r, 29 /r).
inline void X64_AddR64R64(CodeBufferX64& b, uint32_t rd, uint32_t rs) {
  EmitRex(b, true, rs >= 8, false, rd >= 8);
  b.emit8(0x01);
  b.emit8(static_cast<uint8_t>(0xC0 | ((rs & 7) << 3) | (rd & 7)));
}
inline void X64_SubR64R64(CodeBufferX64& b, uint32_t rd, uint32_t rs) {
  EmitRex(b, true, rs >= 8, false, rd >= 8);
  b.emit8(0x29);
  b.emit8(static_cast<uint8_t>(0xC0 | ((rs & 7) << 3) | (rd & 7)));
}

inline void X64_Ret(CodeBufferX64& b) { b.emit8(0xC3); }
inline void X64_Nop(CodeBufferX64& b) { b.emit8(0x90); }
inline void X64_Int3(CodeBufferX64& b) { b.emit8(0xCC); }

// ---------------------------------------------------------------------------
// X86-64 constant blinding, analogous to the AArch64 blinder.
// ---------------------------------------------------------------------------
struct X64BlindingKeys {
  uint64_t k64 = 0;
  uint64_t k32 = 0;
};

struct X64BlindingRegs {
  int k64 = -1;  // holds keys().k64
  int k32 = -1;  // holds keys().k32 (low 32 bits suffice)
};

// Emit `value` into `rd` with the value keyed through `kreg`.  Returns the
// number of bytes emitted.  The emitted code leaves exactly `value` in rd.
inline size_t X64_EmitBlindedMov(CodeBufferX64& b, uint32_t rd, uint64_t value,
                                 int kreg, const X64BlindingKeys& keys) {
  const uint64_t pre = value ^ keys.k64;
  size_t start = b.size();
  if (pre <= 0xFFFFFFFFull && value <= 0xFFFFFFFFull) {
    // 32-bit build: mov rd32, pre ; xor rd32, kreg32
    X64_MovR32Imm32(b, rd, static_cast<uint32_t>(pre));
    X64_XorR32R32(b, rd, static_cast<uint32_t>(kreg));
  } else if (pre <= 0x7FFFFFFFull) {
    // Sign-extended mov is shorter.
    X64_MovR64Imm32(b, rd, static_cast<int32_t>(pre));
    X64_XorR64R64(b, rd, static_cast<uint32_t>(kreg));
  } else {
    X64_MovR64Imm64(b, rd, pre);
    X64_XorR64R64(b, rd, static_cast<uint32_t>(kreg));
  }
  return b.size() - start;
}

// Unblinded reference: mov r64, imm64.  Baseline for cost comparison.
inline size_t X64_EmitPlainMov(CodeBufferX64& b, uint32_t rd, uint64_t value) {
  size_t start = b.size();
  if (value <= 0xFFFFFFFFull) X64_MovR32Imm32(b, rd, static_cast<uint32_t>(value));
  else X64_MovR64Imm64(b, rd, value);
  return b.size() - start;
}

}  // namespace jit
