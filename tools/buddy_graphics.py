"""Build Buddy's desktop vertex and fragment modules from typed Blood IR."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from probe import WORK, ROOT, BLOOD, prepare, run, stage, sha
from verify import require


def check(path):
    name = path.stem
    vertex = name in ("body", "block")
    run("spirv-val", "--target-env", "vulkan1.2", path)
    info = json.loads(run("spirv-cross", path, "--reflect", capture=True))
    require([(e["name"], e["mode"]) for e in info["entryPoints"]] ==
            [(name, "vert" if vertex else "frag")], f"{name}: wrong stage")
    varying = ["vec3", "vec2", "vec3"]
    inputs = {"body": ["vec3", "vec3", "vec2", "vec3", "uvec4", "vec4", "vec3", "uvec3", "uint", "vec4"],
              "skin": varying, "block": [], "plain": ["vec3", None, "vec3"]}
    for key, types in (("inputs", inputs[name]), ("outputs", varying if vertex else ["vec4"])):
        require({a["location"]: a["type"] for a in info.get(key, [])} ==
                {i: t for i, t in enumerate(types) if t}, f"{name}: wrong {key}")
    expected = {} if name == "plain" else {(0, 0): ("ubos", 432)}
    if name == "body":
        expected.update({(0, 1): ("ssbos", 0), (2, 0): ("ssbos", 0), (2, 1): ("ubos", 848),
                         (2, 2): ("ssbos", 0), (2, 3): ("ssbos", 0)})
    elif name == "block":
        expected[0, 2] = ("ssbos", 0)
    elif name == "skin":
        expected.update({(1, 0): ("ubos", 48), (1, 1): ("separate_images", 0), (1, 2): ("separate_samplers", 0)})
    actual = {(r["set"], r["binding"]): (kind, r.get("block_size", 0))
              for kind in ("ubos", "ssbos", "separate_images", "separate_samplers") for r in info.get(kind, [])}
    require(actual == expected, f"{name}: unexpected resources {actual}")


def main(buddy):
    prepare(["spv"])
    base = Path(tempfile.mkdtemp(prefix="graphics-", dir=WORK))
    print(base, flush=True)
    stage(base, "spv")
    pkg = base / "pkg/drawblood"
    for file in (ROOT / "kernels/buddy/graphics").glob("*.blood"):
        shutil.copyfile(file, pkg / file.name)
    for name in ("builder.blood", "geometry.blood"):
        shutil.copyfile(buddy / "tools/drawblood" / name, pkg / name)
    shutil.copyfile(ROOT / "gpu/bnaga/compute_pass.blood", pkg / "compute_pass.blood")
    exe = base / "graphics.exe"
    run(BLOOD, "build", "drawblood.main", "--offline", "--no-color", "--db", base / "db", "-o", exe, cwd=base)
    run(exe, cwd=base)
    out = Path(os.environ["XR_OUT_DIR"])
    modules = [base / f"{name}.spv" for name in ("body", "skin", "block", "plain")]
    for path in modules:
        check(path)
    for path in modules:
        shutil.copyfile(path, out / path.name)
    manifest = {"version": 1, "shaders": {p.stem: sha(p) for p in modules}}
    (out / "graphics.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Validated Buddy graphics", manifest)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
