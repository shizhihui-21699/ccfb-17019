#!/usr/bin/env python3
"""Disassemble a blob of machine code and report any instruction stream.

Used by tests/test_spray.cpp to scan compiled code for attacker-chosen gadget
patterns.  Reads a binary from stdin, disassembles as aarch64, and prints one
line per decoded instruction:  <offset> <hex> <mnemonic> <operands>

Because `objdump` decodes a *sequential* instruction stream, we additionally
run it at every 4-byte offset in scan mode (see --offsets N), which is how a
spray attacker would slide into the middle of the code.  The test only needs to
know whether a specific 4-byte pattern is *decodable as an instruction* at any
4-byte offset, which the raw-word check in the test does directly; this script
is the human-readable companion for investigating a hit.
"""
import re
import subprocess
import sys
import tempfile
import os

PAT = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)$")


def main() -> int:
    blob = sys.stdin.buffer.read()
    offsets = [0]
    args = sys.argv[1:]
    if "--offsets" in args:
        n = int(args[args.index("--offsets") + 1])
        offsets = list(range(0, n, 4))
    with tempfile.TemporaryDirectory() as td:
        for off in offsets:
            p = os.path.join(td, "b.bin")
            with open(p, "wb") as f:
                f.write(blob[off:])
            r = subprocess.run(["objdump", "-D", "-b", "binary", "-m",
                                "aarch64", p], capture_output=True, text=True)
            # Apple objdump rejects -b binary; fall back to raw word decode.
            if r.returncode != 0:
                words = [blob[i:i + 4] for i in range(off, len(blob) - 3, 4)]
                for i, w in enumerate(words):
                    print(f"{(off + i * 4):08x} {w[::-1].hex()}")
                return 0
            for line in r.stdout.splitlines():
                m = PAT.match(line)
                if m:
                    print(f"{int(m.group(1), 16):08x} {m.group(2)} "
                          f"{m.group(3)} {m.group(4)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
