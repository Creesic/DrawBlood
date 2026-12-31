"""Build the eleven adaptive skin passes into one validated Blood module."""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from probe import WORK, ROOT, BLOOD, prepare, run, stage, sha
from verify import require


BINDINGS = {
    "fit": [0, 1, 25, 26, 30],
    "prepare": [1, 2, 3, 4, 5],
    "survey": [0, 1, 5, 6, 7, 11, 19, 23],
    "scatter": [0, 5, 6, 7, 22],
    "opposite": [0, 4, 5, 6, 7, 8, 9, 10],
    "conform": [0, 1, 6, 7, 17],
    "loading": [0, 1, 5, 6, 7, 11, 12, 17, 24],
    "choose": [7, 12, 13, 14, 15, 16, 18],
    "project": [13, 14, 15, 18, 21],
    "advance": [7, 12, 13, 15, 18, 20, 21],
    "detail": [0, 1, 6, 11, 13, 14, 15],
}


def check(path):
    run("spirv-val", "--target-env", "vulkan1.2", path)
    info = json.loads(run("spirv-cross", path, "--reflect", capture=True))
    widths = {k: [16 if k in ("project", "advance") else 64, 1, 1] for k in BINDINGS}
    require({e["name"]: e["workgroup_size"] for e in info["entryPoints"] if e["mode"] == "comp"} == widths,
            "unexpected adaptive surface workgroups")
    # SPIRV-Cross reflects resources of the first entry. SPIR-V 1.5 lists
    # the global variables of each compute entry directly on OpEntryPoint.
    asm = run("spirv-dis", "--raw-id", path, capture=True)
    slots = dict(re.findall(r"OpDecorate (%\d+) Binding (\d+)", asm))
    sets = dict(re.findall(r"OpDecorate (%\d+) DescriptorSet (\d+)", asm))
    require(sets.keys() == slots.keys() and set(sets.values()) == {"0"}, "unexpected surface bind group")
    entries = re.findall(r'OpEntryPoint GLCompute %\d+ "([^"]+)" (.*)', asm)
    require(len(entries) == len(widths), "missing surface entry")
    for name, ids in entries:
        actual = sorted(int(slots[v]) for v in ids.split() if v in slots)
        require(actual == BINDINGS[name], f"{name}: unexpected buffer layout {actual}")


def main(buddy):
    prepare(["spv"])
    # These shaders only issue direct work. Revisit the strict device flags
    # before introducing any indirect draw or dispatch on this device.
    for root in ("companion/src", "caramel/src"):
        for file in (buddy / root).rglob("*.rs"):
            require(not re.search(r"\.\s*(?:multi_)?(?:draw(?:_indexed)?|dispatch_workgroups)_indirect\w*\s*\(",
                                  file.read_text(encoding="utf8")), f"indirect GPU command in {file}")
    base = Path(tempfile.mkdtemp(prefix="surface-", dir=WORK))
    stage(base, "spv")
    pkg = base / "pkg/drawblood"
    for unit in ("contact", "fold", "geometry", "kernel", "layout", "ops", "passes", "solve"):
        shutil.copyfile(buddy / f"tools/surface_blood/{unit}.blood", pkg / f"{unit}.blood")
    shutil.copyfile(ROOT / "gpu/bnaga/surface_pass.blood", pkg / "surface_pass.blood")
    exe = base / "surface.exe"
    run(BLOOD, "build", "drawblood.main", "--offline", "--no-color", "--db", base / "db", "-o", exe, cwd=base)
    run(exe, cwd=base)
    module = base / "surface.spv"
    check(module)
    out = Path(os.environ["XR_OUT_DIR"])
    shutil.copyfile(module, out / module.name)
    manifest = {"version": 1, "shaders": {"surface": sha(module)}}
    (out / "surface.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Validated Blood surface passes", ", ".join(BINDINGS))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
