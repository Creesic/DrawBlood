"""Check the low-level multi-buffer pass API against the pinned bnaga backend."""
from pathlib import Path
import json
import shutil
import tempfile

from probe import ROOT, WORK, BLOOD, prepare, run, stage

# The existing addition module writes only group 0, binding 2. The first
# three calls must reject the supplied interface before the writer runs.
TEST = """
pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Fs } {
    let correct: Vec<bnaga.ResourceBinding> = [bnaga.ResourceBinding { group:0,binding:2 }]
    let wrong: Vec<bnaga.ResourceBinding> = [bnaga.ResourceBinding { group:1,binding:2 }]
    if emit_pass(addition(), 16, wrong) == 0 { return 1 }
    if emit_pass(addition(), 16, []) == 0 { return 1 }
    if emit_pass(addition(), 0, correct) == 0 { return 1 }
    emit_pass(addition(), 16, correct)
}
"""


def main():
    prepare(["spv"])
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        base = Path(temp)
        stage(base, "spv")
        app = base / "pkg/drawblood"
        shutil.copyfile(ROOT / "gpu/bnaga/compute_pass.blood", app / "compute_pass.blood")
        kernel = app / "kernel.blood"
        before, marker, _ = kernel.read_text().partition("pub fn main()")
        if not marker:
            raise ValueError("missing addition fixture")
        kernel.write_text(before + TEST)
        exe = base / "check-pass.exe"
        run(BLOOD, "build", "drawblood.main", "--offline", "--no-color",
            "--db", base / "db", "-o", exe, cwd=base)
        run(exe, cwd=base)
        path = base / "add_wrap.spv"
        run("spirv-val", "--target-env", "vulkan1.2", path)
        reflection = json.loads(run("spirv-cross", path, "--reflect", capture=True))
        if reflection["entryPoints"][0]["workgroup_size"] != [16, 1, 1]:
            raise ValueError("incorrect compute width")
        print("PASS: wrong set, missing write and zero width rejected, 16-wide shader validated")


if __name__ == "__main__":
    main()
