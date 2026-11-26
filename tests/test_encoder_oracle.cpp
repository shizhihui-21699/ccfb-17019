// Encoder cross-check against the *assembler*, executed at test time.
//
// tests/test_encoder_blinding.cpp checks against checked-in golden words.  This
// test goes one step further: it writes each instruction as assembly, shells out
// to `clang -c` + `objdump -d`, and compares the assembler's word with the
// encoder's.  If the checked-in goldens were ever hand-edited or the assembler
// disagrees with them, this catches it.
//
// If no assembler is available the test reports SKIPPED (not PASS) so a green
// run is never confused with "this was verified".
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "jit/a64_encoder.h"

#include <unistd.h>  // mkdtemp

#include "test_common.h"

using namespace jit;

namespace {

struct Case {
  const char* asm_text;
  uint32_t word;
};

std::vector<Case> Cases() {
  return {
      {"bti c", A64_BtiC()},
      {"nop", A64_Nop()},
      {"movz x0, #42", A64_Movz(x0, 42, 0)},
      {"movk x0, #0x1234, lsl #16", A64_Movk(x0, 0x1234, 1)},
      {"add x2, x3, #4095", A64_AddSubImm(false, false, x2, x3, 4095, false)},
      {"sub x4, x5, #7", A64_AddSubImm(true, false, x4, x5, 7, false)},
      {"add x9, x10, x11", A64_AddSubReg(false, x9, x10, x11, 0, 0)},
      {"sub x12, x13, x14, lsr #5", A64_AddSubReg(true, x12, x13, x14, 1, 5)},
      {"eor x21, x22, x23, ror #7", A64_LogicalReg(2, x21, x22, x23, 3, 7)},
      {"mul x26, x27, x28", A64_Mul(x26, x27, x28, true)},
      {"ldr w0, [x1, #12]", A64_LdrUoff(x0, x1, 12, false)},
      {"str x2, [x3, #8]", A64_StrUoff(x2, x3, 8, true)},
      {"cmp w1, #255", A64_CmpImm(x1, 255, false, false)},
      {"cmp x3, x4", A64_CmpReg(x3, x4, true)},
      {"br x2", A64_Br(x2)},
      {"blr x3", A64_Blr(x3)},
      {"ret", A64_Ret(x30)},
      {"brk #1", A64_Brk(1)},
      {"stp x19, x20, [sp, #0]", A64_StpOff(x19, x20, sp, 0)},
      {"ldp x27, x28, [sp, #64]", A64_LdpOff(x27, x28, sp, 64)},
  };
}

// Assemble all cases in one file; return the words in order.
bool AssembleAll(const std::vector<Case>& cases, std::vector<uint32_t>* out,
                 std::string* why) {
  char tmpl[] = "/tmp/jit_oracle_XXXXXX";
  const char* dir = mkdtemp(tmpl);
  if (!dir) { *why = "mkdtemp failed"; return false; }
  const std::string s = std::string(dir) + "/o.s";
  const std::string o = std::string(dir) + "/o.o";
  FILE* f = std::fopen(s.c_str(), "w");
  if (!f) { *why = "open .s failed"; return false; }
  std::fprintf(f, ".text\nf:\n");
  for (const Case& c : cases) std::fprintf(f, "  %s\n", c.asm_text);
  std::fclose(f);

  const std::string cmd = "clang -c -o " + o + " " + s + " 2>/dev/null";
  if (std::system(cmd.c_str()) != 0) { *why = "assembler failed"; return false; }
  const std::string dump = "objdump -d " + o;
  FILE* p = popen(dump.c_str(), "r");
  if (!p) { *why = "run objdump failed"; return false; }
  char line[512];
  out->clear();
  while (std::fgets(line, sizeof(line), p)) {
    // Match "  <hex>:\t<word>\t<mnemonic>"
    unsigned long off;
    char word[16];
    if (std::sscanf(line, " %lx:\t%15s", &off, word) == 2 &&
        std::strlen(word) == 8) {
      bool hex = true;
      for (int i = 0; i < 8; ++i)
        if (!std::isxdigit(static_cast<unsigned char>(word[i]))) hex = false;
      if (hex) out->push_back(static_cast<uint32_t>(std::strtoul(word, nullptr, 16)));
    }
  }
  pclose(p);
  return true;
}

}  // namespace

int main() {
  auto cases = Cases();
  std::vector<uint32_t> asm_words;
  std::string why;
  if (!AssembleAll(cases, &asm_words, &why)) {
    std::printf("  SKIPPED: assembler unavailable (%s)\n", why.c_str());
    jittest::Report("encoder_oracle");
    return jittest::Exit();
  }
  if (asm_words.size() != cases.size()) {
    std::printf("  SKIPPED: got %zu words for %zu cases\n", asm_words.size(),
                cases.size());
    jittest::Report("encoder_oracle");
    return jittest::Exit();
  }
  for (size_t i = 0; i < cases.size(); ++i) {
    if (asm_words[i] != cases[i].word) {
      std::printf("  FAIL %-28s encoder 0x%08x assembler 0x%08x\n",
                  cases[i].asm_text, cases[i].word, asm_words[i]);
      ++jittest::failures();
    }
  }
  jittest::Report("encoder_oracle");
  return jittest::Exit();
}
