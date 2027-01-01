"""Build a local extension of the locked Blood compiler. Never edit the checkout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from probe import BLOOD, LOCK, ROOT, WORK, prepare, run, sha, stage_bnaga
from verify import require

SOURCE = WORK / "blood"
FRONTEND = ROOT / "compiler/gpu_frontend"
WRITERS = ROOT / "gpu/bnaga"
GROUP_OPS = ROOT / "kernels/workgroup/ops.blood"
TEXTURE_OPS = ROOT / "kernels/render/texture.blood"
TEXEL_OPS = ROOT / "kernels/render/texel.blood"
BUILD = Path(os.environ["XR_BUILD_DIR"])


def splice(path, anchor, replacement):
    text = path.read_text(encoding="utf8")
    require(text.count(anchor) == 1, f"Blood adapter hook changed: {anchor}")
    path.write_text(text.replace(anchor, replacement), encoding="utf8")


def stage_workgroup_layout(base):
    # Workgroup arrays use implicit layout in core Vulkan. The checked subset
    # keeps these fixed-size tiles distinct from runtime storage arrays.
    stride = "if !has_bool { decorate(mut w, id, DECO_ARRAY_STRIDE, [stride]) }"
    splice(base / "pkg/bnaga/spv/types.blood", stride, """let shared_tile = false
                for g in m.globals {
                    if g.space is .WorkGroup && g.ty.ix == ty.ix { shared_tile = true }
                }
                if !has_bool && !shared_tile { decorate(mut w, id, DECO_ARRAY_STRIDE, [stride]) }""")


def stage_compiler(base):
    pin = LOCK["blood"]
    if not SOURCE.exists():
        run("git", "clone", "--depth", "1", "--branch", "v" + pin["version"],
            "https://github.com/anomalyco/blood.git", SOURCE)
    require(run("git", "rev-parse", "HEAD", cwd=SOURCE, capture=True).strip() == pin["release_commit"]
            and not run("git", "status", "--porcelain", "--ignored", cwd=SOURCE, capture=True),
            "expected a clean, pinned Blood source checkout")
    members = ["compiler", "pkg/core", "pkg/verify", "pkg/binfmt", "pkg/diff"]
    for member in members:
        shutil.copytree(SOURCE / member, base / member)
    stage_bnaga(base / "pkg/bnaga", "spv")
    # Attach SPIR-V NoContraction at the arithmetic result ID while the
    # writer still knows the operand type. The SIMD subset uses explicit splats.
    binary = "    put(mut b.body, code, [ty, id, x, y])"
    splice(base / "pkg/bnaga/spv/expr.blood", binary,
           "    if float && op is .Add | .Subtract | .Multiply | .Divide { decorate(mut w, id, 42, []) }\n" + binary)
    stage_workgroup_layout(base)
    members.append("pkg/bnaga")
    (base / "workspace.blood").write_text("Workspace { members: " + json.dumps(members) + " }\n")
    shutil.copyfile(SOURCE / "package.blood", base / "package.blood")
    # Blood requires an executable using check_subject_with_sig to link the
    # complete compiler stage graph. Extend the CLI before ordinary routing.
    splice(base / "compiler/package.blood", "deps: [", 'deps: [Dep { name: "bnaga" }, ')
    splice(base / "compiler/drive/cli.blood", "pub fn main() -> u8 {", '''pub fn main() -> u8 {
    let args_gpu = provide { std.sys.SystemEnv } { std.os.args() }
    if args_gpu.len() == 1 && args_gpu[0] == "gpu-vertex" { return provide { std.sys.Host } { blood.gpu.compile_graphics(.Vertex) } }
    if args_gpu.len() == 1 && args_gpu[0] == "gpu-fragment" { return provide { std.sys.Host } { blood.gpu.compile_graphics(.Fragment) } }
    if args_gpu.len() == 1 && args_gpu[0] == "gpu-group" { return provide { std.sys.Host } { blood.gpu.compile_group() } }
    if args_gpu.len() == 1 && args_gpu[0] == "gpu-float" { return provide { std.sys.Host } { blood.gpu.compile_float() } }
    if args_gpu.len() == 1 && args_gpu[0] == "gpu" { return provide { std.sys.Host } { blood.gpu.compile() } }''')
    adapter = base / "compiler/gpu"
    shutil.copytree(FRONTEND, adapter)
    (adapter / "ops.blood").write_text(
        "namespace blood.gpu\nconst GROUP_OPS: str = " + json.dumps(GROUP_OPS.read_text()) +
        "\nconst TEXTURE_OPS: str = " + json.dumps(TEXTURE_OPS.read_text()) +
        "\nconst TEXEL_OPS: str = " + json.dumps(TEXEL_OPS.read_text()) + "\n")
    # Preserve the exact intrinsic signatures and their order in the adapter's
    # closed symbol table. Only declarations from the locked std are trusted.
    simd = (SOURCE / "std/simd.blood").read_text(encoding="utf8").splitlines()
    declarations = ["namespace std;"]
    for intrinsic in ("lane", "splat", "from_array"):
        declaration, = (line for line in simd if line.startswith(f"pub fn std.simd.f32x4.{intrinsic}("))
        declarations.append(declaration)
    (adapter / "simd.blood").write_text(
        "namespace blood.gpu\nconst SIMD_DECLS: str = " + json.dumps("\n".join(declarations)) + "\n")
    for file in ("common.blood", "spv.blood"):
        shutil.copyfile(WRITERS / file, adapter / file)
        splice(adapter / file, "namespace drawblood", "namespace blood.gpu")


def compiler():
    prepare(["spv"])
    sources = [Path(__file__), ROOT / "tools/probe.py", ROOT / "toolchain.lock.json", GROUP_OPS, TEXTURE_OPS, TEXEL_OPS,
               WRITERS / "common.blood", WRITERS / "spv.blood", *sorted(FRONTEND.glob("*.blood")),
               *sorted((ROOT / "tests/tripwire").glob("*.blood"))]
    key = hashlib.sha256("".join(sha(p) for p in sources).encode()).hexdigest()
    cache = BUILD / "compilers" / key
    cache.mkdir(exist_ok=True, parents=True)
    exe = cache / "drawblood.exe"
    stamp = cache / "sha256"
    if stamp.exists() and exe.exists() and stamp.read_text() == sha(exe):
        return exe
    base = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Building the Blood compiler with GPU support in {base}", flush=True)
    stage_compiler(base)
    run(BLOOD, "build", "blood.drive.main", "--db", base / "db", "--offline",
        "--no-color", "-o", exe, cwd=base)
    stamp.write_text(sha(exe))
    return exe
