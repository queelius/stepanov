#!/usr/bin/env python3
"""Compile and run every complete program in the README and the posts.

Usage: scripts/check_programs.py [compiler]

A complete program is a C++ block that has its own main. Most blocks in the
posts are fragments and are left alone.
"""
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parent.parent
compiler = sys.argv[1] if len(sys.argv) > 1 else "c++"
results = []

with tempfile.TemporaryDirectory() as folder:
    source, program = pathlib.Path(folder, "program.cpp"), pathlib.Path(folder, "program")
    compile_it = [compiler, "-std=c++20", "-Wall", "-Wextra", f"-I{root}/include", source, "-o", program]
    for page in [root / "README.md", *sorted(root.glob("post/*/index.md"))]:
        for code in re.findall(r"^```cpp\n(.*?)^```", page.read_text(), re.M | re.S):
            if "int main" not in code:
                continue
            source.write_text(code)
            ok = all(subprocess.run(command).returncode == 0 for command in (compile_it, [program]))
            print("ok  " if ok else "FAIL", page.relative_to(root), flush=True)
            results.append(ok)

sys.exit(0 if results and all(results) else 1)
