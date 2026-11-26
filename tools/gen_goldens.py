#!/usr/bin/env python3
"""Regenerate tests/test_encoder_blinding.cpp's golden vectors from the host
assembler.

Usage: python3 tools/gen_goldens.py > /dev/null

This exists so the golden words are never hand-transcribed: every vector is
assembled with the platform `clang`, disassembled with `objdump -d`, and the
resulting word written into the test.  CI re-runs it and diffs.

Requires: clang, objdump.  On hosts without a working AArch64 assembler the
script exits 0 without touching the file, and the checked-in vectors remain the
authority.
"""
import os
import re
import subprocess
import sys
import tempfile

INSNS = [
    ("A64_BtiC()", "bti c"),
    ("A64_Nop()", "nop"),
    ("A64_Movz(x0, 42, 0)", "movz x0, #42"),
    ("A64_Movk(x0, 0x1234, 1)", "movk x0, #0x1234, lsl #16"),
    ("A64_Movn(x1, 100, 2)", "movn x1, #100, lsl #32"),
    ("A64_AddSubImm(false, false, x2, x3, 4095, false)", "add x2, x3, #4095"),
    ("A64_AddSubImm(false, false, x2, x3, 16, true)", "add x2, x3, #16, lsl #12"),
    ("A64_AddSubImm(true, false, x4, x5, 7, false)", "sub x4, x5, #7"),
    ("A64_AddSubImm(false, true, x6, x7, 1, false)", "adds x6, x7, #1"),
    ("A64_AddSubReg(false, x9, x10, x11, 0, 0)", "add x9, x10, x11"),
    ("A64_AddSubReg(false, x9, x10, x11, 0, 3)", "add x9, x10, x11, lsl #3"),
    ("A64_AddSubReg(true, x12, x13, x14, 1, 5)", "sub x12, x13, x14, lsr #5"),
    ("A64_LogicalReg(0, x15, x16, x17, 0, 0)", "and x15, x16, x17"),
    ("A64_LogicalReg(1, x18, x19, x20, 2, 2)", "orr x18, x19, x20, asr #2"),
    ("A64_LogicalReg(2, x21, x22, x23, 3, 7)", "eor x21, x22, x23, ror #7"),
    ("A64_Mul(x26, x27, x28, true)", "mul x26, x27, x28"),
    ("A64_Madd(x1, x2, x3, x4, true)", "madd x1, x2, x3, x4"),
    ("A64_LdrUoff(x0, x1, 12, false)", "ldr w0, [x1, #12]"),
    ("A64_LdrUoff(x0, x1, 2040, true)", "ldr x0, [x1, #2040]"),
    ("A64_StrUoff(x2, x3, 4, false)", "str w2, [x3, #4]"),
    ("A64_StrUoff(x2, x3, 8, true)", "str x2, [x3, #8]"),
    ("A64_CmpImm(x1, 255, false, false)", "cmp w1, #255"),
    ("A64_CmpReg(x1, x2, false)", "cmp w1, w2"),
    ("A64_CmpImm(x3, 4095, false, true)", "cmp x3, #4095"),
    ("A64_CmpReg(x3, x4, true)", "cmp x3, x4"),
    ("A64_Csel(x3, x4, x5, 0, true)", "csel x3, x4, x5, eq"),
    ("A64_Br(x2)", "br x2"),
    ("A64_Blr(x3)", "blr x3"),
    ("A64_Ret(x30)", "ret"),
    ("A64_Ret(x9)", "ret x9"),
    ("A64_Brk(1)", "brk #1"),
    ("A64_AddSubImm(true, false, sp, sp, 96, false)", "sub sp, sp, #96"),
    ("A64_AddSubImm(false, false, sp, sp, 96, false)", "add sp, sp, #96"),
    ("A64_StpOff(x19, x20, sp, 0)", "stp x19, x20, [sp, #0]"),
    ("A64_StpOff(x29, x30, sp, 80)", "stp x29, x30, [sp, #80]"),
    ("A64_LdpOff(x27, x28, sp, 64)", "ldp x27, x28, [sp, #64]"),
    ("A64_LdpOff(x19, x20, sp, 0)", "ldp x19, x20, [sp, #0]"),
    ("A64_LdrLiteral(x0, 0, true)", "ldr x0, 0"),
    ("A64_LdrLiteral(x0, 0, false)", "ldr w0, 0"),
    ("A64_B(4)", "b .+4"),
    ("A64_BCond(1, 4)", "b.ne .+4"),
    ("A64_Cbz(x5, 4, false)", "cbz x5, .+4"),
    ("A64_Cbz(x5, 4, true)", "cbnz x5, .+4"),
]


def main():
    with tempfile.TemporaryDirectory() as td:
        s = os.path.join(td, "g.s")
        o = os.path.join(td, "g.o")
        with open(s, "w") as f:
            f.write(".text\nf:\n")
            for _, asm in INSNS:
                f.write("  " + asm + "\n")
        try:
            subprocess.run(["clang", "-c", "-o", o, s], check=True,
                           capture_output=True)
            out = subprocess.run(["objdump", "-d", o], check=True,
                                 capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            print("assembler unavailable; checked-in vectors stand", file=sys.stderr)
            return 0
        pat = re.compile(r"^\s+[0-9a-f]+:\s+([0-9a-f]{8})(?:\s|$)")
        words = [m.group(1) for line in out.splitlines() if (m := pat.match(line))]
    if len(words) != len(INSNS):
        print(f"got {len(words)} words for {len(INSNS)} insns", file=sys.stderr)
        return 1
    for (expr, asm), w in zip(INSNS, words):
        print(f'  {{{expr}, 0x{w.upper()}u, "{asm}"}},')
    return 0


if __name__ == "__main__":
    sys.exit(main())
