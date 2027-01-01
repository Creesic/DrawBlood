"""Compile the desktop splat pipeline and verify its wgpu interfaces."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from probe import WORK, ROOT, BLOOD, prepare, run, stage, sha
from verify import require

# Binding numbers match Splats::encode. Dynamic storage has no fixed prefix.
STAGES = {
    "place": ("comp", {0: 112, 7: 848, 9: 512}, [1, 2, 3, 4, 5, 6, 8, 10], []),
    "disc": ("vert", {0: 144}, [1], []),
    "deep": ("frag", {}, [], []),
    "share": ("frag", {}, [], []),
    "all": ("vert", {}, [], []),
    "light": ("frag", {0: 224}, [], [1, 2, 3, 4]),
    "shrink": ("frag", {0: 224}, [], [6]),
    "settle": ("frag", {0: 96}, [1], []),
}
DISC = ["vec2", "vec3", "vec3", "float", "float", "uint"]


def check(path):
    name = path.stem
    mode, uniforms, storage, textures = STAGES[name]
    run("spirv-val", "--target-env", "vulkan1.2", path)
    info = json.loads(run("spirv-cross", path, "--reflect", capture=True))
    entry, = info["entryPoints"]
    require((entry["name"], entry["mode"]) == (name, mode), f"wrong entry for {name}")
    if name == "place":
        require(entry["workgroup_size"] == [64, 1, 1], "incorrect placement width")
    expected = {"ubos": sorted(uniforms), "ssbos": storage, "separate_images": textures,
                "separate_samplers": [5] if name == "light" else []}
    for kind, bindings in expected.items():
        slots = sorted((r["set"], r["binding"]) for r in info.get(kind, []))
        require(slots == [(0, i) for i in bindings], f"{name}: unexpected {kind} {slots}")
    for r in info.get("ubos", []):
        require(r["block_size"] == uniforms[r["binding"]], f"{name}: incorrect uniform size")
    inputs = {"share": DISC, "deep": DISC[:1]}
    outputs = {"disc": DISC, "share": ["vec4"] * 3, "light": ["vec4"], "shrink": ["vec4"]}
    for key, layout in (("inputs", inputs), ("outputs", outputs)):
        actual = sorted((v["location"], v["type"]) for v in info.get(key, []))
        require(actual == list(enumerate(layout.get(name, []))), f"{name}: unexpected {key} {actual}")


def main(buddy):
    prepare(["spv"])
    base = Path(tempfile.mkdtemp(prefix="splats-", dir=WORK))
    print(base, flush=True)
    stage(base, "spv")
    pkg = base / "pkg/drawblood"
    for file in (ROOT / "kernels/buddy/splats").glob("*.blood"):
        shutil.copyfile(file, pkg / file.name)
    for name in ("builder.blood", "geometry.blood"):
        shutil.copyfile(buddy / "tools/drawblood" / name, pkg / name)
    shutil.copyfile(ROOT / "gpu/bnaga/compute_pass.blood", pkg / "compute_pass.blood")
    shutil.copyfile(ROOT / "kernels/buddy/graphics/shared.blood", pkg / "shared.blood")
    # The light pass queries the extent of its accumulation textures.
    writer = pkg / "emit.blood"
    source = writer.read_text()
    require(source.count("capabilities: .Some([1])") == 1, "unexpected writer capability list")
    writer.write_text(source.replace("capabilities: .Some([1])", "capabilities: .Some([1,50])"))
    exe = base / "splats.exe"
    run(BLOOD, "build", "drawblood.main", "--offline", "--no-color", "--db", base / "db", "-o", exe, cwd=base)
    run(exe, cwd=base)
    out = Path(os.environ["XR_OUT_DIR"])
    modules = [base / f"{name}.spv" for name in STAGES]
    for path in modules:
        check(path)
    for path in modules:
        shutil.copyfile(path, out / path.name)
    manifest = {"version": 1, "shaders": {p.stem: sha(p) for p in modules}}
    (out / "splats.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Validated Buddy splat shaders:", ", ".join(STAGES))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
