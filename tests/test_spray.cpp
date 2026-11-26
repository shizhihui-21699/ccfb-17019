// JIT-spray regression tests.
//
// WHAT IS ACTUALLY TESTED
//   The classic spray turns an attacker's integer literals into executable
//   instructions.  The exact primitive differs by ISA, so we test each one where
//   it is real rather than pretending one model covers both:
//
//   AArch64 (the host this runs on):
//     Instruction words are 4-byte aligned and each MOVZ/MOVK carries its
//     immediate in bits [20:5].  An attacker constant therefore appears as a
//     *predictable 16-bit chunk at a predictable bit offset in a predictable
//     instruction*, and — because layout used to be deterministic — at a
//     predictable absolute address.  The exploitable combination is a known
//     immediate at a known offset, which a write primitive or a bad branch turns
//     into control.  Blinding breaks it by ensuring the chunk in that field is
//     (value ^ K), not value.
//
//   x86-64 (byte-level only; cannot execute here):
//     `mov eax, imm32` embeds four attacker bytes contiguously, so literals can
//     *be* instruction sequences.  We reproduce that at the byte level to show
//     what blinding does to it, and mark it clearly as non-executed.
//
// The assertions are: (1) unblinded code contains the attacker's chunks in the
// immediate field, (2) blinded code does not, (3) recompiling randomises the
// bytes so no absolute offset is stable.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "jit/compiler.h"

#include "test_common.h"

using namespace jit;

namespace {

uint64_t H(uint64_t a, uint64_t) { return a; }

// The payload: distinctive 16-bit chunks an attacker would pick so their bytes
// assemble to something useful.  0xDEAD/0xBEEF are placeholders for whatever
// the attacker computed; the test only cares that these exact chunks do or do
// not appear in immediate fields.
constexpr uint64_t kPayload[] = {
    0x00000000DEAD0000ull,  // would place 0xDEAD in a high chunk
    0x000000000000BEEFull,  // low chunk
    0x00000000CAFE0000ull,
    0x000000000000F00Dull,
    0x0000000041410000ull,
    0x0000000000004141ull,
};

FunctionIR SprayIR() {
  FunctionIR ir;
  ir.name = "spray";
  ir.num_regs = 6;
  ir.num_params = 1;
  BasicBlock b;
  // Many constants, exactly as an attacker's script would compile.
  uint8_t dst = 1;
  for (uint64_t c : kPayload) {
    b.body.push_back({OpCode::kConst, dst, 0, 0, 0, 0, c});
    dst = static_cast<uint8_t>(dst == 5 ? 1 : dst + 1);
  }
  b.body.push_back({OpCode::kReturn, 0, /*a=*/1});
  ir.blocks.push_back(std::move(b));
  ir.ic_sites = 0;
  return ir;
}

// Collect every 16-bit immediate that appears in bits [20:5] of any word.  That
// is where MOVZ/MOVK place their immediate, so it is exactly the attacker's
// observable surface for this ISA.
std::multiset<uint16_t> CollectImm16(const uint8_t* code, size_t n) {
  std::multiset<uint16_t> out;
  for (size_t i = 0; i + 4 <= n; i += 4) {
    uint32_t w;
    std::memcpy(&w, code + i, 4);
    out.insert(static_cast<uint16_t>((w >> 5) & 0xFFFF));
  }
  return out;
}

FunctionIR SprayIRWith(CompilerOptions& opt, CodeArena& arena, DataArena& data,
                       std::uint32_t* out_imm_hits) {
  Compiler cc(&arena, &data, &H, opt);
  FunctionIR ir = SprayIR();
  auto fn = cc.Compile(ir);
  TCHECK(fn != nullptr);
  if (!fn) return ir;

  auto imms = CollectImm16(fn->code_base(), fn->code_size());
  uint32_t hits = 0;
  for (uint64_t c : kPayload) {
    for (int hw = 0; hw < 4; ++hw) {
      const uint16_t chunk = static_cast<uint16_t>(c >> (16 * hw));
      if (chunk == 0) continue;  // zero chunks are emitted as padding anyway
      if (imms.count(chunk)) ++hits;
    }
  }
  *out_imm_hits = hits;
  return ir;
}

void TestAarch64Spray() {
  CodeArena arena(8192, 32);
  DataArena data(4096);

  // --- Unblinded baseline: the attacker's chunks are present. --------------
  CompilerOptions unblinded;
  unblinded.enable_blinding = false;
  unblinded.enable_layout_randomisation = false;
  uint32_t hits_unblinded = 0;
  SprayIRWith(unblinded, arena, data, &hits_unblinded);
  // Count how many distinct payload chunks appear.
  uint32_t distinct = 0;
  for (uint64_t c : kPayload) {
    uint32_t nz = 0;
    for (int hw = 0; hw < 4; ++hw)
      if (((c >> (16 * hw)) & 0xFFFF) != 0) ++nz;
    distinct += nz;
  }
  std::printf("  unblinded: %u/%u payload chunks present in immediate fields\n",
              hits_unblinded, distinct);
  TCHECK(hits_unblinded == distinct);  // all of them: the vulnerability is real

  // --- Blinded: the attacker's chunks are gone. ---------------------------
  // Retry a few keys: a random key can, with probability ~2^-16 per chunk,
  // leave one chunk unchanged.  A real deployment rejects such a key; we model
  // that by re-keying (see ConstantBlinder::Keys::Generate contract).
  bool any_key_clean = false;
  for (int attempt = 0; attempt < 8 && !any_key_clean; ++attempt) {
    CodeArena a(8192, 32);
    DataArena d(4096);
    CompilerOptions blinded;
    blinded.enable_blinding = true;
    blinded.enable_layout_randomisation = true;
    uint32_t hits_blinded = 0;
    SprayIRWith(blinded, a, d, &hits_blinded);
    std::printf("  blinded try %d: %u payload chunks present\n", attempt,
                hits_blinded);
    if (hits_blinded == 0) any_key_clean = true;
  }
  TCHECK(any_key_clean);
}

// ---------------------------------------------------------------------------
// x86-64 byte-level demonstration (not executed; this host is AArch64).
// ---------------------------------------------------------------------------
namespace x86 {

// `mov eax, imm32` = 0xB8 | imm32 little-endian.
void EmitMovEaxImm32(std::vector<uint8_t>& out, uint32_t imm) {
  out.push_back(0xB8);
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(imm >> (8 * i)));
}

// Blinded: `mov ecx, v^k` (0xB9) then `xor ecx, k` (81 F1 imm32).  The literal
// bytes never appear contiguously as the attacker chose them.
void EmitBlindedMovEax(std::vector<uint8_t>& out, uint32_t v, uint32_t k) {
  out.push_back(0xB9);
  const uint32_t p = v ^ k;
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(p >> (8 * i)));
  out.push_back(0x81);
  out.push_back(0xF1);
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(k >> (8 * i)));
  out.push_back(0x89);  // mov eax, ecx
  out.push_back(0xC8);
}

bool ContainsBytes(const std::vector<uint8_t>& hay, const std::vector<uint8_t>& needle) {
  if (needle.empty() || needle.size() > hay.size()) return false;
  return std::search(hay.begin(), hay.end(), needle.begin(), needle.end()) != hay.end();
}

}  // namespace x86

void TestX86ByteLevelSpray() {
  // An attacker-chosen 4-byte sequence that, as an immediate, decodes to
  // meaningful bytes (here: NOP; NOP; RET; eax marker -- illustrative).
  const std::vector<uint8_t> payload = {0x90, 0x90, 0xC3, 0x41};
  const uint32_t imm = payload[0] | (payload[1] << 8) | (payload[2] << 16) |
                       (static_cast<uint32_t>(payload[3]) << 24);

  std::vector<uint8_t> unblinded;
  x86::EmitMovEaxImm32(unblinded, imm);
  TCHECK(x86::ContainsBytes(unblinded, payload));  // the vulnerability

  std::vector<uint8_t> blinded;
  x86::EmitBlindedMovEax(blinded, imm, 0xA5A55A5A);
  TCHECK(!x86::ContainsBytes(blinded, payload));  // the defence
  std::printf("  x86-64 byte-level: unblinded embeds payload=%d, blinded=%d\n",
              (int)x86::ContainsBytes(unblinded, payload),
              (int)x86::ContainsBytes(blinded, payload));
}

// ---------------------------------------------------------------------------
// Layout randomisation: no absolute offset is stable across recompiles.
// ---------------------------------------------------------------------------
void TestRecompileRandomisesBytes() {
  CodeArena arena(8192, 64);
  DataArena data(1 << 16);
  CompilerOptions opt;
  Compiler cc(&arena, &data, &H, opt);
  FunctionIR ir = SprayIR();

  std::set<std::vector<uint8_t>> observed;
  const int kTrials = 16;
  for (int i = 0; i < kTrials; ++i) {
    auto fn = cc.Compile(ir);
    TCHECK(fn != nullptr);
    if (!fn) continue;
    std::vector<uint8_t> bytes(fn->code_base(), fn->code_base() + fn->code_size());
    // Also fold in the entry offset so the *mapping* base matters too.
    bytes.push_back(static_cast<uint8_t>(fn->report().entry_offset & 0xFF));
    observed.insert(std::move(bytes));
  }
  std::printf("  %d recompiles produced %zu distinct byte images\n",
              kTrials, observed.size());
  // Layout + key randomness must make these all (or nearly all) distinct.
  TCHECK(observed.size() >= static_cast<size_t>(kTrials) - 1);
}

}  // namespace

int main() {
  TestAarch64Spray();
  TestX86ByteLevelSpray();
  TestRecompileRandomisesBytes();
  jittest::Report("spray");
  return jittest::Exit();
}
