#include "jit/blinding.h"

#include <cassert>

namespace jit {

namespace {

// Emit MOVZ(chunk0) + MOVK for chunks 1..n-1.  `is64` selects the X or W form.
// Always emits exactly `chunks` instructions.
uint32_t EmitBuild(CodeBuffer& buf, uint32_t rd, uint64_t v, uint32_t chunks,
                   bool is64) {
  // 32-bit MOVZ/MOVK bases, verified against the assembler:
  //   movz w0, #imm  -> 0x52800000 | (hw<<21) | (imm<<5) | rd
  //   movk w0, #imm  -> 0x72800000 | (hw<<21) | (imm<<5) | rd
  const uint32_t z = 0x52800000u;
  const uint32_t k = 0x72800000u;
  if (is64) {
    buf.emit32(A64_Movz(rd, static_cast<uint16_t>(v), 0));
    for (uint32_t hw = 1; hw < chunks; ++hw)
      buf.emit32(A64_Movk(rd, static_cast<uint16_t>(v >> (16 * hw)), hw));
  } else {
    buf.emit32(z | ((static_cast<uint32_t>(v) & 0xFFFFu) << 5) | rd);
    for (uint32_t hw = 1; hw < chunks; ++hw)
      buf.emit32(k | ((static_cast<uint32_t>(v >> (16 * hw)) & 0xFFFFu) << 5) | rd);
  }
  return chunks;
}

// 32-bit forms (sf=0), verified against the assembler in tests/test_encoder.cpp.
inline uint32_t EorW(uint32_t rd, uint32_t rn, uint32_t rm) {
  return 0x4A000000u | (rm << 16) | (rn << 5) | rd;  // EOR Wd, Wn, Wm
}
inline uint32_t EorX(uint32_t rd, uint32_t rn, uint32_t rm) {
  return 0xCA000000u | (rm << 16) | (rn << 5) | rd;  // EOR Xd, Xn, Xm
}
inline uint32_t MovzW(uint32_t rd, uint16_t imm, uint32_t hw) {
  return 0x52800000u | (hw << 21) | (static_cast<uint32_t>(imm) << 5) | rd;
}

}  // namespace

uint8_t ConstantBlinder::band(uint64_t v) {
  if ((v >> 16) == 0) return 1;
  if ((v >> 32) == 0) return 2;
  if ((v >> 48) == 0) return 3;
  return 4;
}

uint32_t ConstantBlinder::buildInsnCount(uint64_t v) { return band(v); }

ConstantBlinder::Keys ConstantBlinder::Keys::Generate() {
  uint64_t raw[2];
  OsRandomFill(raw, sizeof(raw));
  SplitMix64 sm(raw[0] ^ (raw[1] * 0x9E3779B97F4A7C15ull));
  Keys k;
  k.k16 = sm.next() & 0xFFFFull;
  k.k64 = sm.next();
  if (k.k16 == 0) k.k16 = 0x5A5Aull;
  if (k.k64 == 0) k.k64 = 0x5A5A5A5A5A5A5A5Aull;
  return k;
}

ConstantBlinder::Plan ConstantBlinder::plan(uint64_t value) const {
  Plan p;
  p.band = band(value);
  p.is64 = (p.band >= 3);
  const uint32_t plain = p.band;

  if (!active()) {
    p.form = Form::kPlain;
    p.preimage = value;
    p.build_insns = plain;
    p.total_insns = plain;
    p.delta = 0;
    return p;
  }

  // Band 1/2 -> the 16-bit key's register is used only for band 1; band 2 uses
  // the k64 register's W view (low 32 bits of k64), which is an independent
  // 32-bit random value.  Band 3/4 -> the k64 register's X view.  The key is
  // applied at the value's *full width*: a narrower key would leave the upper
  // chunks of the pre-image equal to the attacker's chunks, which is exactly
  // the spray hole (e.g. 0xDEAD0000 ^ k16 keeps 0xDEAD in a high chunk).
  int key_reg;
  uint64_t key, mask;
  if (p.band == 1) {
    key_reg = regs_.k16;
    key = keys_.k16;   // zero-extended, fits the W form
    mask = 0xFFFFull;
  } else if (p.band == 2) {
    key_reg = regs_.k64;               // W view = low 32 bits of k64
    key = keys_.k64 & 0xFFFFFFFFull;
    mask = 0xFFFFFFFFull;
  } else {
    key_reg = regs_.k64;
    key = keys_.k64;
    mask = ~0ull;
  }

  if (key_reg < 0) {
    // No register for this band: remove the immediate from code via the pool.
    p.form = Form::kPool;
    p.preimage = value;
    p.build_insns = 0;
    p.total_insns = 1;
    p.delta = 1 - static_cast<int32_t>(plain);
    return p;
  }

  const uint64_t pre = (value ^ key) & mask;
  const uint32_t pre_chunks = band(pre);
  // The pre-image may need one more chunk than the original (bands 3 and, in
  // rare cases, 1/2).  Emit at whichever width covers both, but never wider
  // than needed for the pre-image.
  const bool use64 = p.is64 || pre_chunks >= 3;
  p.form = Form::kKeyedXor;
  p.preimage = pre;
  p.band = pre_chunks;
  p.is64 = use64;
  p.build_insns = pre_chunks;
  p.total_insns = pre_chunks + 1;
  p.delta = static_cast<int32_t>(p.total_insns) - static_cast<int32_t>(plain);
  p.key_reg = key_reg;
  return p;
}

uint32_t ConstantBlinder::emitPlain(CodeBuffer& buf, uint32_t rd, uint64_t value) {
  const uint8_t b = band(value);
  const uint32_t chunks = b;
  const bool is64 = (b >= 3);
  const size_t start = buf.size();
  EmitBuild(buf, rd, value, chunks, is64);
  return static_cast<uint32_t>(buf.size() - start) / 4;
}

uint32_t ConstantBlinder::emit(CodeBuffer& buf, uint32_t rd, uint64_t value,
                               const Plan& p) const {
  assert(p.form != Form::kPool && "pool form must be emitted by the caller");
  const size_t start = buf.size();
  if (p.form == Form::kPlain) {
    emitPlain(buf, rd, value);
    return static_cast<uint32_t>(buf.size() - start) / 4;
  }

  assert(p.form == Form::kKeyedXor);
  EmitBuild(buf, rd, p.preimage, p.build_insns, p.is64);
  if (p.is64) {
    buf.emit32(EorX(rd, rd, static_cast<uint32_t>(p.key_reg)));
  } else {
    buf.emit32(EorW(rd, rd, static_cast<uint32_t>(p.key_reg)));
  }
  return static_cast<uint32_t>(buf.size() - start) / 4;
}

void ConstantBlinder::emitKeySetupImmediate(CodeBuffer& buf) const {
  if (regs_.k16 >= 0) {
    buf.emit32(MovzW(static_cast<uint32_t>(regs_.k16),
                     static_cast<uint16_t>(keys_.k16), 0));
  }
  if (regs_.k64 >= 0) {
    const uint32_t r = static_cast<uint32_t>(regs_.k64);
    // A 64-bit key may need up to 4 chunks.  Emit MOVZ chunk0 then MOVK for
    // the nonzero remainder; for a fully random key that is 4 instructions.
    buf.emit32(A64_Movz(r, static_cast<uint16_t>(keys_.k64), 0));
    for (uint32_t hw = 1; hw < 4; ++hw)
      buf.emit32(A64_Movk(r, static_cast<uint16_t>(keys_.k64 >> (16 * hw)), hw));
  }
}

uint32_t ConstantBlinder::emitKeySetupFromPool(CodeBuffer& buf,
                                               const int32_t word_delta[2]) const {
  uint32_t n = 0;
  if (regs_.k16 >= 0) {
    buf.emit32(A64_LdrLiteral(static_cast<uint32_t>(regs_.k16), word_delta[0]));
    ++n;
  }
  if (regs_.k64 >= 0) {
    buf.emit32(A64_LdrLiteral(static_cast<uint32_t>(regs_.k64), word_delta[1]));
    ++n;
  }
  return n;
}

}  // namespace jit
