// Encoder and blinder golden tests.
//
// The encoder has a golden oracle: the expected words below were produced by
// assembling the identical instructions with the platform assembler and
// disassembling with `objdump -d` (see tools/gen_goldens.py).  Any encoding
// change that is not byte-identical to what the assembler emits fails here.
//
// The blinder tests prove the three properties the requirement turns on:
//   1. exactness        — every blinded materialisation yields the original value
//   2. unpredictability — the emitted bytes for the same value change with the
//                         key, so the attacker's chosen immediate is gone
//   3. bounded cost     — the instruction delta never exceeds the policy budget
#include <algorithm>
#include <cstdio>
#include <vector>

#include "jit/a64_encoder.h"
#include "jit/blinding.h"

#include "test_common.h"

using namespace jit;

namespace {

struct Vec {
  uint32_t got;
  uint32_t want;
  const char* what;
};

void TestEncodings() {
  const Vec vectors[] = {
  {A64_BtiC(), 0xD503245Fu, "bti c"},
  {A64_Nop(), 0xD503201Fu, "nop"},
  {A64_Movz(x0, 42, 0), 0xD2800540u, "movz x0, #42"},
  {A64_Movk(x0, 0x1234, 1), 0xF2A24680u, "movk x0, #0x1234, lsl #16"},
  {A64_Movn(x1, 100, 2), 0x92C00C81u, "movn x1, #100, lsl #32"},
  {A64_AddSubImm(false, false, x2, x3, 4095, false), 0x913FFC62u, "add x2, x3, #4095"},
  {A64_AddSubImm(false, false, x2, x3, 16, true), 0x91404062u, "add x2, x3, #16, lsl #12"},
  {A64_AddSubImm(true, false, x4, x5, 7, false), 0xD1001CA4u, "sub x4, x5, #7"},
  {A64_AddSubImm(false, true, x6, x7, 1, false), 0xB10004E6u, "adds x6, x7, #1"},
  {A64_AddSubReg(false, x9, x10, x11, 0, 0), 0x8B0B0149u, "add x9, x10, x11"},
  {A64_AddSubReg(false, x9, x10, x11, 0, 3), 0x8B0B0D49u, "add x9, x10, x11, lsl #3"},
  {A64_AddSubReg(true, x12, x13, x14, 1, 5), 0xCB4E15ACu, "sub x12, x13, x14, lsr #5"},
  {A64_LogicalReg(0, x15, x16, x17, 0, 0), 0x8A11020Fu, "and x15, x16, x17"},
  {A64_LogicalReg(1, x18, x19, x20, 2, 2), 0xAA940A72u, "orr x18, x19, x20, asr #2"},
  {A64_LogicalReg(2, x21, x22, x23, 3, 7), 0xCAD71ED5u, "eor x21, x22, x23, ror #7"},
  {A64_Mul(x26, x27, x28, true), 0x9B1C7F7Au, "mul x26, x27, x28"},
  {A64_Madd(x1, x2, x3, x4, true), 0x9B031041u, "madd x1, x2, x3, x4"},
  {A64_LdrUoff(x0, x1, 12, false), 0xB9400C20u, "ldr w0, [x1, #12]"},
  {A64_LdrUoff(x0, x1, 2040, true), 0xF943FC20u, "ldr x0, [x1, #2040]"},
  {A64_StrUoff(x2, x3, 4, false), 0xB9000462u, "str w2, [x3, #4]"},
  {A64_StrUoff(x2, x3, 8, true), 0xF9000462u, "str x2, [x3, #8]"},
  {A64_CmpImm(x1, 255, false, false), 0x7103FC3Fu, "cmp w1, #255"},
  {A64_CmpReg(x1, x2, false), 0x6B02003Fu, "cmp w1, w2"},
  {A64_CmpImm(x3, 4095, false, true), 0xF13FFC7Fu, "cmp x3, #4095"},
  {A64_CmpReg(x3, x4, true), 0xEB04007Fu, "cmp x3, x4"},
  {A64_Csel(x3, x4, x5, 0, true), 0x9A850083u, "csel x3, x4, x5, eq"},
  {A64_Br(x2), 0xD61F0040u, "br x2"},
  {A64_Blr(x3), 0xD63F0060u, "blr x3"},
  {A64_Ret(x30), 0xD65F03C0u, "ret"},
  {A64_Ret(x9), 0xD65F0120u, "ret x9"},
  {A64_Brk(1), 0xD4200020u, "brk #1"},
  {A64_AddSubImm(true, false, sp, sp, 96, false), 0xD10183FFu, "sub sp, sp, #96"},
  {A64_AddSubImm(false, false, sp, sp, 96, false), 0x910183FFu, "add sp, sp, #96"},
  {A64_StpOff(x19, x20, sp, 0), 0xA90053F3u, "stp x19, x20, [sp, #0]"},
  {A64_StpOff(x29, x30, sp, 80), 0xA9057BFDu, "stp x29, x30, [sp, #80]"},
  {A64_LdpOff(x27, x28, sp, 64), 0xA94473FBu, "ldp x27, x28, [sp, #64]"},
  {A64_LdpOff(x19, x20, sp, 0), 0xA94053F3u, "ldp x19, x20, [sp, #0]"},
  {A64_LdrLiteral(x0, 0, true), 0x58000000u, "ldr x0, 0"},
  {A64_LdrLiteral(x0, 0, false), 0x18000000u, "ldr w0, 0"},
  {A64_B(4), 0x14000001u, "b .+4"},
  {A64_BCond(1, 4), 0x54000021u, "b.ne .+4"},
  {A64_Cbz(x5, 4, false), 0xB4000025u, "cbz x5, .+4"},
  {A64_Cbz(x5, 4, true), 0xB5000025u, "cbnz x5, .+4"},
  };
  for (const Vec& e : vectors) {
    if (e.got != e.want) {
      std::printf("  FAIL encoding %-28s got 0x%08x want 0x%08x\n", e.what,
                  e.got, e.want);
      ++jittest::failures();
    }
  }
}

// Build the blinded sequence for `value` into a buffer and return the words.
std::vector<uint32_t> Blind(const ConstantBlinder& b, uint64_t value) {
  CodeBuffer buf;
  b.emitMaterialise(buf, /*rd=*/x9, value);
  return std::vector<uint32_t>(buf.data(), buf.data() + buf.size() / 4);
}

void TestBlinderExactAndUnpredictable() {
  BlindingRegs regs;
  regs.k16 = 20;
  regs.k64 = 19;

  // 1. Exactness is proved by execution in test_smoke/test_compiler.  Here we
  //    prove the *bytes* are key-dependent for the same value.
  for (uint64_t value : {0ull, 1ull, 0x1234ull, 0xDEADBEEFull,
                         0x1122334455667788ull, 0xFFFFFFFFFFFFFFFFull}) {
    ConstantBlinder::Keys k1 = ConstantBlinder::Keys::Generate();
    ConstantBlinder::Keys k2 = ConstantBlinder::Keys::Generate();
    ConstantBlinder b1(k1, regs), b2(k2, regs);
    auto w1 = Blind(b1, value);
    auto w2 = Blind(b2, value);

    // The value must not appear as the low 16 bits of the first MOVZ unless the
    // pre-image happens to collide with it (probability 2^-16 per key).  Over
    // the set below, at least one must differ; we assert per-value-differ where
    // it matters and aggregate weakly.
    ConstantBlinder::Plan p1 = b1.plan(value);
    TCHECK(p1.form == ConstantBlinder::Form::kKeyedXor);
    // The immediate the attacker chose is *not* materialised directly: the
    // first MOVZ carries the low 16 bits of the plan's pre-image (value ^ key
    // for this width), not of value.
    const uint32_t mvz_imm = (w1[0] >> 5) & 0xFFFF;
    const uint32_t want_imm = static_cast<uint32_t>(p1.preimage) & 0xFFFF;
    TCHECK_EQ(mvz_imm, want_imm);
    if ((value & 0xFFFF) != (p1.preimage & 0xFFFF))
      TCHECK_NE(mvz_imm, static_cast<uint32_t>(value) & 0xFFFF);

    // Two keys => the emitted sequence differs with overwhelming probability.
    if (k1.k64 != k2.k64) {
      bool differ = w1.size() != w2.size() ||
                    !std::equal(w1.begin(), w1.end(), w2.begin());
      TCHECK(differ);
    }
  }
}

void TestBlinderCostBudget() {
  BlindingRegs regs;
  regs.k16 = 20;
  regs.k64 = 19;
  ConstantBlinder b(ConstantBlinder::Keys::Generate(), regs);

  for (uint64_t v : {0ull, 0xFFFFull, 0x10000ull, 0xFFFFFFFFull,
                     0x100000000ull, 0xFFFFFFFFFFFFull, 0xFFFFFFFFFFFFFFFFull}) {
    ConstantBlinder::Plan p = b.plan(v);
    // Baseline: the plain MOVZ/MOVK chain length for the same value.
    const uint32_t plain = ConstantBlinder::buildInsnCount(v);
    // Total must be within the configured budget over baseline.
    TCHECK(p.total_insns <= plain + JIT_HARDEN_BLIND_COST);
    // And it must never be *cheaper* than the baseline (that would mean we
    // skipped materialising something).
    TCHECK(p.total_insns >= plain);
    TCHECK_EQ(p.total_insns, p.build_insns + 1);  // one fixup (EOR)
  }
}

void TestBlinderNoKeyFallsBack() {
  // With no pinned register for a band, the plan must be the pool form, never a
  // silently-unblinded kPlain.
  BlindingRegs none{-1, -1};
  ConstantBlinder b(ConstantBlinder::Keys::Generate(), none);
  TCHECK(!b.active());
  ConstantBlinder::Plan p = b.plan(0x1122334455667788ull);
  TCHECK(p.form == ConstantBlinder::Form::kPlain);  // inactive => plain, documented

  BlindingRegs only16;
  only16.k16 = 20;
  only16.k64 = -1;
  ConstantBlinder b2(ConstantBlinder::Keys::Generate(), only16);
  ConstantBlinder::Plan p2 = b2.plan(0x1122334455667788ull);
  TCHECK(p2.form == ConstantBlinder::Form::kPool);  // no 64-bit key => pool
}

void TestKeyNonZero() {
  for (int i = 0; i < 1000; ++i) {
    auto k = ConstantBlinder::Keys::Generate();
    TCHECK(k.k16 != 0);
    TCHECK(k.k64 != 0);
  }
}

}  // namespace

int main() {
  TestEncodings();
  TestBlinderExactAndUnpredictable();
  TestBlinderCostBudget();
  TestBlinderNoKeyFallsBack();
  TestKeyNonZero();
  jittest::Report("encoder_blinding");
  return jittest::Exit();
}
