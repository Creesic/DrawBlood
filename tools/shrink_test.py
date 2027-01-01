"""Compile Buddy's shrink pass from Blood source and check what the compiler refuses."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import buddy_splats
from frontend import BUILD, compiler
from probe import BLOOD, ROOT, run
from verify import require

SOURCE = (ROOT / "kernels/render/texel.blood").read_text() + "\n" + (ROOT / "kernels/buddy/shrink.blood").read_text()


def edit(old, new):
    require(SOURCE.count(old) == 1, f"ambiguous edit: {old}")
    return SOURCE.replace(old, new)


REFUSED = [
    ("fragment", edit("@overflow(wrap)\n", ""), "explicit @overflow(wrap) required"),
    ("fragment", edit("room[10u32]", "room[k0()]").replace("/// @gpu", "fn k0() -> u64 { 10 }\n/// @gpu"),
     "expected the fixed texel prelude and one entry"),
    ("fragment", edit("lane(room[10u32], 0u64)", "lane(room[i0], 0u64)").replace("    let k =", "    let i0 = 10u32\n    let k ="),
     "expected a constant uniform row"),
    ("fragment", edit("room[10u32]", "room[14u32]"), "uniform row out of range"),
    ("fragment", edit("texel(6u32", "texel(k"), "expected a constant texture binding"),
    ("fragment", edit("texel(6u32", "texel(0u32"), "binding 0 is the uniform"),
    ("fragment", edit("sum = sum + texel(6u32, x + i % k, y + i / k)",
                      "sum = sum + texel(6u32, x + i % k, y + i / k) + texel(7u32, x, y)"), "expected one texture"),
    ("fragment", edit("to_f32(k * k)", "to_f32(k * k) % 2.0f32"), "expected u32 remainder"),
    ("fragment", edit("for i in 0u32..k * k {", "let i = 0u32\n    while i < k * k {"), "expected a u32 range loop"),
    ("fragment", edit("        sum = sum + texel(6u32, x + i % k, y + i / k)",
                      "        if i < k { sum = sum + texel(6u32, x + i % k, y + i / k) }"), "expected an accumulator update"),
    ("vertex", edit("@gpu(fragment)", "@gpu(vertex)"), "texel reads require a fragment stage"),
]


def stage(folder, source):
    folder.mkdir()
    (folder / "kernel.blood").write_bytes(source.encode())
    return folder


def refusals(tool, work):
    for i, (stage_name, source, why) in enumerate(REFUSED):
        folder = stage(work / f"invalid-{i}", source)
        result = subprocess.run(["scanopy", "run", "--", tool, "gpu-" + stage_name], cwd=folder,
                                capture_output=True, text=True, timeout=30)
        require(result.returncode and why in result.stderr and not any(folder.glob("*.spv")),
                f"expected refusal {why}, got {result.stderr}")


def main(dest=None):
    tool = compiler()
    work = Path(tempfile.mkdtemp(dir=BUILD))
    base = stage(work / "shrink", SOURCE)
    (base / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [] }\n')
    run(BLOOD, "check", "--offline", "--no-color", "--db", work / "db", cwd=base)
    run(tool, "gpu-fragment", cwd=base)
    path = base / "shrink.spv"
    # The same interface check the hand-built module passes.
    buddy_splats.check(path)
    asm = run("spirv-dis", "--raw-id", path, capture=True)
    floats = set(re.findall(r"(%\d+) = OpF(?:Add|Sub|Mul|Div) ", asm))
    require(floats and floats == set(re.findall(r"OpDecorate (%\d+) NoContraction", asm)), "strict f32 arithmetic")
    require("BuiltIn FragCoord" in asm and asm.count("OpImageFetch") == asm.count("OpLoopMerge") == 1,
            "expected one texel loop over the pixel position")
    refusals(tool, work)
    if dest:
        shutil.copyfile(path, dest)
    print(f"PASS: shrink compiled from Blood source, {len(REFUSED)} invalid variants refused: {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
