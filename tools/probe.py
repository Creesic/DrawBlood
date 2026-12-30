"""Stage isolated Blood packages and exercise the Phase 0 writers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from verify import check_msl, check_spv, fixture, require

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "toolchain.lock.json").read_text())
WORK = Path(os.environ["XR_WORK_DIR"])
BLOOD = Path(os.environ.get("BLOOD_EXE", r"G:\xr\out\blood-0.0.28\bin\blood.exe"))
BGPU = Path(os.environ.get("DRAWBLOOD_BGPU", WORK / "bgpu"))


def command(*args):
    return list(args) if sys.platform == "darwin" else ["scanopy", "run", "--", *args]


def run(*args, cwd=WORK, capture=False):
    return subprocess.run(command(*args), cwd=cwd, check=True,
                          stdout=subprocess.PIPE if capture else None, text=True).stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_toolchain(targets):
    mac = sys.platform == "darwin"
    pin = LOCK["blood"]["macos_arm64"] if mac else LOCK["blood"]
    sysroot = (BLOOD.parent / "std-store/sysroot.k2" if mac else
               BLOOD.parents[1] / "share/blood/std-store/sysroot.k2")
    require(sha(BLOOD) == pin["exe_sha256"], "Blood binary mismatch")
    require(sha(sysroot) == pin["sysroot_sha256"], "Blood sysroot mismatch")
    if "spv" in targets:
        for name, digest in LOCK["vulkan_sdk"]["tools_sha256"].items():
            tool = shutil.which(name)
            require(tool and sha(Path(tool)) == digest, f"Expected pinned SDK tool {name}")
    run(BLOOD, "--version")


def prepare(targets):
    check_toolchain(targets)
    pin = LOCK["bnaga"]
    if not BGPU.exists():
        run("git", "clone", "--depth", "1", "--branch", pin["tag"], pin["url"], BGPU)
    if run("git", "rev-parse", "HEAD", cwd=BGPU, capture=True).strip() != pin["commit"]:
        sys.exit("bnaga revision mismatch")
    if run("git", "status", "--porcelain", "--ignored", "--", "pkg/bnaga", cwd=BGPU, capture=True):
        sys.exit("Expected an unmodified bnaga checkout")


def stage_bnaga(dep, target):
    # Only the chosen writer is present. The shared name allocator references
    # the reserved-word lists of all languages, even in single-target builds.
    src = BGPU / "pkg/bnaga"
    dep.mkdir(parents=True)
    shutil.copyfile(src / "package.blood", dep / "package.blood")
    for directory in ("ir", "proc", "valid", "back", "txt", target):
        if directory != "check":
            shutil.copytree(src / directory, dep / directory,
                            ignore=shutil.ignore_patterns("*tests.blood", "glsl.blood"))
    # Validation uses the scalar/vector width helper from lower/call.blood.
    # Import that single pure function, never the WGSL call lowering machinery.
    calls = (src / "lower/call.blood").read_text(encoding="utf8")
    width, = (line for line in calls.splitlines() if line.startswith("priv fn length_of("))
    (dep / "width.blood").write_text(f"namespace bnaga\n{width}\n")
    shutil.copyfile(src / "lower/special.blood", dep / "special.blood")
    for language in ("msl", "glsl_out", "hlsl", "wgsl_out"):
        if language != target:
            shutil.copyfile(src / language / "keywords.blood", dep / f"{language}_keywords.blood")
    # Preserve the shared diagnostic record definitions, excluding the parser.
    errors = (src / "wgsl/error.blood").read_text(encoding="utf8")
    (dep / "diagnostics.blood").write_text(errors[:errors.index("/// A 1-based")], encoding="utf8")
    shutil.copyfile(src / "wgsl_out/error.blood", dep / "output_error.blood")
    traps = ROOT / "tests/tripwire"
    for name in ("input", "lower", "output"):
        shutil.copyfile(traps / f"{name}.blood", dep / f"{name}.blood")


def stage(base, target):
    stage_bnaga(base / "pkg/bnaga", target)
    app = base / "pkg/drawblood"
    app.mkdir()
    (base / "workspace.blood").write_text('Workspace { members: ["pkg/*"] }\n')
    builder = ROOT / "gpu/bnaga"
    traps = ROOT / "tests/tripwire"
    for name in ("package.blood", "kernel.blood", "common.blood"):
        shutil.copyfile(builder / name, app / name)
    adapter = traps if target == "check" else builder
    shutil.copyfile(adapter / f"{target}.blood", app / "emit.blood")


def probe(base, target, layout):
    print(f"Building {target} in {base}", flush=True)
    stage(base, target)
    exe = base / "probe.exe"
    run(BLOOD, "build", "drawblood.main", "--offline", "--no-color",
        "--db", base / "db", "-o", exe, cwd=base)
    run(exe, cwd=base)
    if target == "check":
        print("PASS: all four WGSL tripwires fired")
        return []
    if target == "spv":
        artifact = base / "add_wrap.spv"
        asm = artifact.with_suffix(".spvasm")
        reflection = artifact.with_suffix(".reflect.json")
        run("spirv-val", "--target-env", "vulkan1.2", artifact)
        run("spirv-dis", "--raw-id", artifact, "-o", asm)
        run("spirv-cross", artifact, "--reflect", "--output", reflection)
        reflected = json.loads(reflection.read_text())
        assembly = asm.read_text()
        check_spv(layout, reflected, assembly)
        rejected(check_spv, layout, reflected, assembly.replace("OpIAdd", "OpISub"))
        reflected["ssbos"][0]["binding"] = 2
        rejected(check_spv, layout, reflected, assembly)
        files = [artifact, asm, reflection]
    else:
        artifact = base / "add_wrap.metal"
        metal = artifact.read_text()
        check_msl(layout, metal)
        rejected(check_msl, layout, metal.replace("buffer(3)", "buffer(4)"))
        rejected(check_msl, layout, metal.replace("gid.x <", "gid.x <="))
        files = [artifact]
    print(f"PASS: {target} artifact matches add_65")
    return files


def rejected(check, *args):
    """Negative controls only mutate copies of the in-memory observations."""
    try:
        check(*args)
    except ValueError:
        return
    raise AssertionError(f"{check.__name__} accepted a corrupted observation")


def verify_bundle(out, layout, files):
    saved = json.loads((out / (layout["entry"] + ".json")).read_text())
    require(all(saved.get(key) == value for key, value in layout.items()), "stale manifest layout")
    require(saved["sha256"] == {p.name: sha(out / p.name) for p in files}, "artifact mismatch")


def main(selection):
    targets = ["spv", "msl", "check"] if selection == "all" else [selection]
    require(set(targets) <= {"spv", "msl", "check"}, "unknown target")
    prepare(targets)
    vectors = ROOT / "tests/conformance/Blood-GPU-Test-Vectors.json"
    layout = fixture(vectors)
    build = Path(tempfile.mkdtemp(dir=os.environ["XR_BUILD_DIR"]))
    files = []
    for target in targets:
        files.extend(probe(build / target, target, layout))
    if not files:
        return
    out = Path(os.environ["XR_OUT_DIR"]) / selection
    out.mkdir(exist_ok=True)
    manifest = {
        **layout, "fixture": "add_65", "vectors_sha256": sha(vectors),
        "toolchain": LOCK, "targets": [t for t in targets if t != "check"],
        "tripwires_tested": "check" in targets, "device_execution": "not run",
        "sha256": {p.name: sha(p) for p in files},
    }
    for path in files:
        shutil.copyfile(path, out / path.name)
    (out / "add_wrap.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_bundle(out, layout, files)
    wrong = {**layout, "bindings": [dict(b) for b in layout["bindings"]]}
    wrong["bindings"][0]["stride"] = 8
    rejected(verify_bundle, out, wrong, files)
    print(f"Verified outputs: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
