// jit-harden: minimal, auditable instruction encoders.
//
// We deliberately do *not* pull in LLVM's MC layer.  A scripting-engine JIT
// emits a small, fixed instruction repertoire; an in-house encoder of ~300
// lines is easier to audit for the properties that matter here (every emitted
// word is derived from a whitelist of instruction forms, never from raw
// attacker data).
//
// Conventions used throughout:
//   - All addresses are byte addresses; branch offsets are *relative to the
//     instruction being emitted* (i.e. the PC of that instruction).
//   - `emit()` returns the byte offset of the instruction in the buffer.
//   - Encoders never fail; the caller is responsible for legality (register
//     numbers in range, immediates in range).  Debug builds assert.
#pragma once

#include <cstdint>
#include <cassert>
#include <vector>

#include "jit/config.h"

namespace jit {

// AArch64 general-purpose register numbers.  x31 is SP in some contexts and
// XZR in others; we expose both spellings so call sites read clearly.
enum XReg : uint32_t {
  x0 = 0, x1, x2, x3, x4, x5, x6, x7,
  x8, x9, x10, x11, x12, x13, x14, x15,
  x16, x17, x18, x19, x20, x21, x22, x23,
  x24, x25, x26, x27, x28, x29, x30,
  xzr = 31, sp = 31,
};

// ---------------------------------------------------------------------------
// Byte buffer that collects emitted 32-bit instruction words.
// ---------------------------------------------------------------------------
class CodeBuffer {
 public:
  size_t size() const { return words_.size() * 4; }
  bool empty() const { return words_.empty(); }
  void clear() { words_.clear(); }

  // Byte offset at which the next instruction will be placed.
  size_t pc() const { return size(); }

  void emit32(uint32_t w) { words_.push_back(w); }

  // Patch an already-emitted 32-bit word.
  void patch32(size_t byte_off, uint32_t w) {
    assert(byte_off % 4 == 0 && byte_off < size());
    words_[byte_off / 4] = w;
  }

  uint32_t word_at(size_t byte_off) const {
    assert(byte_off % 4 == 0 && byte_off < size());
    return words_[byte_off / 4];
  }

  const uint32_t* data() const { return words_.data(); }
  const uint8_t* bytes() const {
    return reinterpret_cast<const uint8_t*>(words_.data());
  }
  std::vector<uint32_t>& words() { return words_; }

 private:
  std::vector<uint32_t> words_;
};

#if JIT_ARCH_AARCH64

// ===========================================================================
// AArch64 encoders
// ===========================================================================
//
// Bit layout of the forms we use (ARM ARM DDI 0487):
//   ADD/SUB (immediate)   31   sf | 30 29 op | 28:24 100010 | 23:22 S | 21:10 sh+imm12 | 9:5 Rn | 4:0 Rd
//   ADD/SUB (shifted reg) 31 sf | 30 29 op | 28:24 01011 | 23:22 S | 21 shift | 20:16 Rm | 15:10 imm6 | 9:5 Rn | 4:0 Rd
//   Logical (shifted reg) sf | 30 29 opc | 28:24 01010 | 21 shift | 20:16 Rm | 15:10 imm6 | 9:5 Rn | 4:0 Rd
//   MOVZ/MOVN            sf | 30:29 opc | 28:23 100101 | 22:21 hw | 20:5 imm16 | 4:0 Rd
//   MOVK                 sf | 30:29 11 | 28:23 100101 | 22:21 hw | 20:5 imm16 | 4:0 Rd
//   LDR (imm unsigned)   31:30 size | 29:27 111 | 26 V | 25:24 01 | 23:22 opc | 21:10 imm12 | 9:5 Rn | 4:0 Rt
//   LDR (literal)        31:30 opc | 29:27 011 | 26 V | 25:24 00 | 23:5 imm19 | 4:0 Rt
//   B                    op | 30:26 00101 | 25:0 imm26
//   B.cond               0101010 0 | 23:5 imm19 | 3:0 cond | 4 0
//   CBZ/CBNZ             sf | 30:25 011010 | 24 op | 23:5 imm19 | 4:0 Rt
//   BR                  1101011 0000 11111 000000 Rn 00000
//   BLR                 1101011 0001 11111 000000 Rn 00000
//   RET                 1101011 0010 11111 000000 Rn 00000
//   MADD                 sf | 00 011 000 | 31 0 | Rm | 0 | Ra | Rn | Rd   (MUL = MADD with Ra=xzr)
//   UBFM (LSL alias)     sf | 10 100110 | N | immr | imms | Rn | Rd
//   CSEL                 sf | 30 0 11010100 | Rm | cond | 0 0 | Rn | Rd

inline uint32_t A64_AddSubImm(bool sub, bool setflags, uint32_t rd, uint32_t rn,
                              uint32_t imm12, bool shift12, bool is64 = true) {
  assert(imm12 < 4096 && rd < 32 && rn < 32);
  uint32_t w = is64 ? 0x91000000u : 0x11000000u;
  w |= (sub ? 0x40000000u : 0u);
  w |= (setflags ? 0x20000000u : 0u);
  w |= (shift12 ? 0x00400000u : 0u);
  w |= (imm12 << 10);
  w |= (rn << 5);
  w |= rd;
  return w;
}

inline uint32_t A64_AddSubReg(bool sub, uint32_t rd, uint32_t rn, uint32_t rm,
                              uint32_t shift /*0..3: LSL,LSR,ASR,ROR*/,
                              uint32_t amount, bool is64 = true) {
  assert(rd < 32 && rn < 32 && rm < 32 && shift < 4 && amount < 64);
  uint32_t w = is64 ? 0x8B000000u : 0x0B000000u;
  w |= (sub ? 0x40000000u : 0u);
  w |= (shift << 22);
  w |= (rm << 16);
  w |= (amount << 10);
  w |= (rn << 5);
  w |= rd;
  return w;
}

inline uint32_t A64_LogicalReg(uint32_t opc /*0=AND,1=ORR,2=EOR,3=ANDS*/,
                               uint32_t rd, uint32_t rn, uint32_t rm,
                               uint32_t shift, uint32_t amount, bool is64 = true) {
  assert(rd < 32 && rn < 32 && rm < 32 && shift < 4 && amount < 64);
  uint32_t w = is64 ? 0x8A000000u : 0x4A000000u;
  w |= (opc << 29);
  w |= (shift << 22);
  w |= (rm << 16);
  w |= (amount << 10);
  w |= (rn << 5);
  w |= rd;
  return w;
}

// Move 16-bit chunk into bits [16*hw +: 16):  hw=0 -> bits 15:0, hw=1 -> 31:16, ...
inline uint32_t A64_Movz(uint32_t rd, uint16_t imm16, uint32_t hw) {
  assert(rd < 32 && hw < 4);
  return 0xD2800000u | (hw << 21) | (static_cast<uint32_t>(imm16) << 5) | rd;
}
inline uint32_t A64_Movk(uint32_t rd, uint16_t imm16, uint32_t hw) {
  assert(rd < 32 && hw < 4);
  return 0xF2800000u | (hw << 21) | (static_cast<uint32_t>(imm16) << 5) | rd;
}
inline uint32_t A64_Movn(uint32_t rd, uint16_t imm16, uint32_t hw) {
  assert(rd < 32 && hw < 4);
  return 0x92800000u | (hw << 21) | (static_cast<uint32_t>(imm16) << 5) | rd;
}

// LDR/STR (immediate, unsigned offset).  `byte_off` must be a multiple of the
// access size; the encoded imm12 counts in units of the access size, not bytes.
inline uint32_t A64_LdrUoff(uint32_t rt, uint32_t rn, uint32_t byte_off, bool is64) {
  assert(rt < 32 && rn < 32);
  const uint32_t scale = is64 ? 8u : 4u;
  assert(byte_off % scale == 0 && byte_off / scale < 4096);
  uint32_t w = is64 ? 0xF9400000u : 0xB9400000u;  // size=11/10, V=0, opc=01
  w |= ((byte_off / scale) << 10);
  w |= (rn << 5);
  w |= rt;
  return w;
}
inline uint32_t A64_StrUoff(uint32_t rt, uint32_t rn, uint32_t byte_off, bool is64) {
  assert(rt < 32 && rn < 32);
  const uint32_t scale = is64 ? 8u : 4u;
  assert(byte_off % scale == 0 && byte_off / scale < 4096);
  uint32_t w = is64 ? 0xF9000000u : 0xB9000000u;  // opc=00
  w |= ((byte_off / scale) << 10);
  w |= (rn << 5);
  w |= rt;
  return w;
}
// Scaled form for callers that already computed the imm12 field.
inline uint32_t A64_LdrUoffRaw(uint32_t rt, uint32_t rn, uint32_t imm12, bool is64) {
  assert(rt < 32 && rn < 32 && imm12 < 4096);
  return (is64 ? 0xF9400000u : 0xB9400000u) | (imm12 << 10) | (rn << 5) | rt;
}
// LDR (literal): imm19 is the signed word offset from *this* instruction.
// is64 selects the X (opc=01) or W (opc=00) form.
inline uint32_t A64_LdrLiteral(uint32_t rt, int32_t word_delta, bool is64 = true) {
  assert(rt < 32 && word_delta >= -(1 << 18) && word_delta < (1 << 18));
  const uint32_t base = is64 ? 0x58000000u : 0x18000000u;
  return base | ((static_cast<uint32_t>(word_delta) & 0x7FFFFu) << 5) | rt;
}

// Unconditional B: imm26 in units of 4 bytes, relative to this instruction.
inline uint32_t A64_B(int32_t byte_delta) {
  assert(byte_delta % 4 == 0 && byte_delta >= -(1 << 27) && byte_delta < (1 << 27));
  return 0x14000000u |
         (static_cast<uint32_t>(byte_delta >> 2) & 0x03FFFFFFu);
}
inline uint32_t A64_Bl(int32_t byte_delta) {
  assert(byte_delta % 4 == 0 && byte_delta >= -(1 << 27) && byte_delta < (1 << 27));
  return 0x94000000u |
         (static_cast<uint32_t>(byte_delta >> 2) & 0x03FFFFFFu);
}

// cond codes: EQ=0 NE=1 CS=2 CC=3 MI=4 PL=5 VS=6 VC=7 HI=8 LS=9 GE=10 LT=11 GT=12 LE=13 AL=14
inline uint32_t A64_BCond(uint32_t cond, int32_t byte_delta) {
  assert(byte_delta % 4 == 0 && byte_delta >= -(1 << 20) && byte_delta < (1 << 20));
  return 0x54000000u |
         ((static_cast<uint32_t>(byte_delta >> 2) & 0x7FFFFu) << 5) |
         (cond & 0xF);
}

// CBZ/CBNZ (64-bit form).
inline uint32_t A64_Cbz(uint32_t rt, int32_t byte_delta, bool nonzero) {
  assert(rt < 32 && byte_delta % 4 == 0 && byte_delta >= -(1 << 20) && byte_delta < (1 << 20));
  return 0xB4000000u | (nonzero ? 0x01000000u : 0u) |
         ((static_cast<uint32_t>(byte_delta >> 2) & 0x7FFFFu) << 5) | rt;
}

inline uint32_t A64_Br(uint32_t rn) { return 0xD61F0000u | (rn << 5); }
inline uint32_t A64_Blr(uint32_t rn) { return 0xD63F0000u | (rn << 5); }
inline uint32_t A64_Ret(uint32_t rn = x30) { return 0xD65F0000u | (rn << 5); }
inline uint32_t A64_Nop() { return 0xD503201Fu; }
inline uint32_t A64_BtiC() { return 0xD503245Fu; }   // BTI c
inline uint32_t A64_Brk(uint16_t imm16) { return 0xD4200000u | (static_cast<uint32_t>(imm16) << 5); }
inline uint32_t A64_Hlt(uint16_t imm16) { return 0xD4400000u | (static_cast<uint32_t>(imm16) << 5); }
// UDF is unusual: its imm16 lives in the low 16 bits of the word.
inline uint32_t A64_Udf(uint16_t imm16) { return static_cast<uint32_t>(imm16); }

// MUL rd, rn, rm  ==  MADD rd, rn, rm, xzr
inline uint32_t A64_Mul(uint32_t rd, uint32_t rn, uint32_t rm, bool is64 = true) {
  assert(rd < 32 && rn < 32 && rm < 32);
  uint32_t w = is64 ? 0x9B000000u : 0x1B000000u;
  w |= (rm << 16) | (xzr << 10) | (rn << 5) | rd;
  return w;
}
inline uint32_t A64_Madd(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t ra, bool is64 = true) {
  assert(rd < 32 && rn < 32 && rm < 32 && ra < 32);
  uint32_t w = is64 ? 0x9B000000u : 0x1B000000u;
  w |= (rm << 16) | (ra << 10) | (rn << 5) | rd;
  return w;
}

// LSL rd, rn, #shift  ==  UBFM rd, rn, #(-shift mod 64), #(63-shift)
inline uint32_t A64_LslImm(uint32_t rd, uint32_t rn, uint32_t shift, bool is64 = true) {
  assert(rd < 32 && rn < 32 && shift < (is64 ? 64u : 32u));
  if (shift == 0) return A64_LogicalReg(1, rd, xzr, rn, 0, 0);  // MOV
  const uint32_t width = is64 ? 64u : 32u;
  uint32_t immr = (width - shift) % width;
  uint32_t imms = width - 1 - shift;
  uint32_t w = is64 ? 0xD3400000u : 0x53000000u;  // sf, opc=10, 100110
  w |= (immr << 16) | (imms << 10) | (rn << 5) | rd;
  return w;
}

// CSEL rd, rn, rm, cond
inline uint32_t A64_Csel(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t cond, bool is64 = true) {
  assert(rd < 32 && rn < 32 && rm < 32 && cond < 16);
  uint32_t w = is64 ? 0x9A800000u : 0x1A800000u;
  w |= (rm << 16) | (cond << 12) | (rn << 5) | rd;
  return w;
}

// MOV rd, rm  ==  ORR rd, xzr, rm
inline uint32_t A64_MovReg(uint32_t rd, uint32_t rm, bool is64 = true) {
  return A64_LogicalReg(1, rd, xzr, rm, 0, 0) & ~(is64 ? 0u : 0x80000000u);
}

inline uint32_t A64_CmpImm(uint32_t rn, uint32_t imm12, bool shift12 = false,
                           bool is64 = true) {
  return A64_AddSubImm(/*sub=*/true, /*setflags=*/true, xzr, rn, imm12, shift12, is64);
}
inline uint32_t A64_CmpReg(uint32_t rn, uint32_t rm, bool is64 = true) {
  return A64_AddSubReg(/*sub=*/true, xzr, rn, rm, 0, 0, is64) | 0x20000000u;
}

// STP/LDP pre/post-index and signed-offset variants, 64-bit.
inline uint32_t A64_StpPre(uint32_t rt, uint32_t rt2, uint32_t rn, int32_t byte_off) {
  assert(rt < 32 && rt2 < 32 && rn < 32 && byte_off % 8 == 0);
  int32_t imm7 = byte_off / 8;
  assert(imm7 >= -64 && imm7 <= 63);
  uint32_t w = 0xA9800000u;  // STP 64-bit, pre-index
  w |= ((static_cast<uint32_t>(imm7) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt;
  return w;
}
inline uint32_t A64_StpOff(uint32_t rt, uint32_t rt2, uint32_t rn, int32_t byte_off) {
  assert(rt < 32 && rt2 < 32 && rn < 32 && byte_off % 8 == 0);
  int32_t imm7 = byte_off / 8;
  assert(imm7 >= -64 && imm7 <= 63);
  uint32_t w = 0xA9000000u;  // STP 64-bit, signed offset
  w |= ((static_cast<uint32_t>(imm7) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt;
  return w;
}
inline uint32_t A64_LdpOff(uint32_t rt, uint32_t rt2, uint32_t rn, int32_t byte_off) {
  assert(rt < 32 && rt2 < 32 && rn < 32 && byte_off % 8 == 0);
  int32_t imm7 = byte_off / 8;
  assert(imm7 >= -64 && imm7 <= 63);
  uint32_t w = 0xA9400000u;  // LDP 64-bit, signed offset
  w |= ((static_cast<uint32_t>(imm7) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt;
  return w;
}

inline uint32_t A64_LdpPost(uint32_t rt, uint32_t rt2, uint32_t rn, int32_t byte_off) {
  assert(rt < 32 && rt2 < 32 && rn < 32 && byte_off % 8 == 0);
  int32_t imm7 = byte_off / 8;
  assert(imm7 >= -64 && imm7 <= 63);
  uint32_t w = 0xA8C00000u;  // LDP 64-bit, post-index
  w |= ((static_cast<uint32_t>(imm7) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt;
  return w;
}

#endif  // JIT_ARCH_AARCH64

}  // namespace jit
