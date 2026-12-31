"""Build a local, asset-free Win32 player and run Buddy's live Vulkan path."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from buddy_gpu import capture, pack, kernels, native, KERNELS
from buddy_animation import animation_shaders, prepare_animation, verify_animation
from compile_gpu import compile_kernel
from frontend import BUILD, TEXTURE_OPS, compiler
from probe import ROOT, run, sha
from render_gpu import png
from verify import require
from vulkan import OUT


def graphics(work, tool, animated=False):
    shaders = {}
    for stage, entry in (("vertex", "buddy_mesh"), ("fragment", "buddy_surface")):
        src = (KERNELS / f"live_{stage}.blood").read_bytes()
        vertex = stage == "vertex"
        if vertex and animated:
            src = (KERNELS / "skinned_vertex.blood").read_bytes()
            entry = "buddy_skinned"
        if not vertex:
            src = TEXTURE_OPS.read_bytes() + b"\n" + src
        spec = dict(entry=entry, stage=stage, tissue=vertex, outputs=["vec4"],
                    inputs=["vec4"]*3 + ["uint"]*4 + ["vec4"]*(3+animated) if vertex else ["vec4"],
                    resources=[] if vertex else ["texture2D", "sampler"])
        folder = work / stage
        manifest = compile_kernel(tool, folder, src, spec, None)
        binary = folder / (entry + ".spv")
        shaders[binary.name] = binary, manifest["sha256"][binary.name]
        if vertex:
            bad = work / "unbounded"
            bad.mkdir()
            (bad / "kernel.blood").write_bytes(src.replace(b"a % 6000u32", b"a"))
            result = subprocess.run(["scanopy", "run", "--", tool, "gpu-vertex"], cwd=bad,
                                    capture_output=True, text=True, timeout=30)
            require(result.returncode and "expected vertex index modulo" in result.stderr and
                    not list(bad.glob("*.spv")), "unbounded vertex storage access accepted")
    return shaders


def build_player(work, dest):
    sdk = Path(shutil.which("spirv-val")).parents[1]
    exe = dest / "BuddyLive.exe"
    run("clang++", "-std=c++20", "-O2", "-DNOMINMAX", "-I", sdk/"Include",
        ROOT/"runtime/live/main.cpp", sdk/"Lib/vulkan-1.lib", "-luser32", "-lgdi32",
        "-o", exe, "-Xlinker", "/subsystem:windows", "-Xlinker", "/entry:wmainCRTStartup", cwd=work)
    return exe


def stage_textures(dest):
    """A twilight backdrop and a shaded platform at the solver's contact plane."""
    y, x = np.mgrid[:1024, :1024].astype(np.float32) / 1024
    rgba = np.full((1024, 1024, 4), 255, np.uint8)
    rgb = rgba[:, :, :3]
    palette = np.array([[16, 27, 60], [41, 78, 119], [117, 147, 177], [253, 186, 147], [62, 90, 124]])
    for i in range(3):
        rgb[..., i] = np.interp(y, [0, .33, .53, .68, 1], palette[:, i])
    rng = np.random.default_rng(81)
    stars = rng.random(x.shape) < .00042
    rgb[stars & (y < .43)] = (193, 226, 251)
    r = np.hypot(x-.804, y-.236)
    rgb[:] = np.minimum(255, rgb + np.exp(-15*r[..., None])*[80, 80, 65])
    rgb[r < .049] = (255, 244, 218)
    for i, color in enumerate(((92, 109, 147), (59, 82, 120), (37, 58, 91), (24, 40, 66))):
        line = .64 + i*.069 + .045*np.sin(8*x + i*3)
        for n in (9, 24, 64, 171):
            line += np.interp(x, np.linspace(0, 1, n), rng.uniform(-.37/n, .37/n, n))
        rgb[y > line] = color
    rgba.tofile(dest / "sky.rgba")
    shadow = np.exp(-((x-.5)**2*73 + (y-.88)**2*12))
    rgb[:] = np.clip((.89+.11*y-.42*shadow)[..., None] * [148, 172, 198], 0, 255)
    rgb[y > .984] = (195, 216, 229)
    rgba.tofile(dest / "ledge.rgba")


def prepare_live(folder, verify=False, animated=False):
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Live work: {work}", flush=True)
    data = capture(folder)
    layout, stages, upload = pack(data, 3000)
    tool = compiler()
    shaders = graphics(work, tool, animated)
    if animated:
        shaders.update(animation_shaders(work, tool))
    shaders.update(kernels(work, stages))
    root = OUT / "live"
    root.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=root, prefix="buddy-"))
    exe = build_player(work, dest)
    stage_textures(dest)
    if animated:
        prepare_animation(folder, dest)
    for name, (shader, digest) in shaders.items():
        shutil.copyfile(shader, dest / name)
        require(sha(dest / name) == digest, "shader changed during staging")
    bindings = layout["bindings"]
    # The host consumes the same verified slice layout as the Phase 5 replay.
    slots = [[next(i for i, b in enumerate(bindings) if b["name"] == v["name"])
              for v in stage["bindings"]] for stage in stages]
    offsets = [b["offset"] for b in bindings]
    (dest / "layout.txt").write_text(" ".join(map(str, offsets + sum(slots, []))))
    (dest / "initial.bin").write_bytes(upload)
    data["drives"].tofile(dest / "drives.bin")
    if verify:
        cpu = native(work, layout)
        (work / "upload.bin").write_bytes(upload)
        (work / "frames.bin").write_bytes(b"\1" + data["drives"].tobytes())
        run(cpu, cwd=work)
    meta = dict(work=str(work), capture=str(folder), pose=sha(folder / "sit_and_stand.pose"), animated=animated,
                frames=data["frames"]-1, offsets=offsets, passes=slots,
                shaders={name: digest for name, (_, digest) in shaders.items()}, player=sha(exe))
    (dest / "build.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Live player: {exe}", flush=True)
    return exe


def verify_run(dest):
    meta = json.loads((dest / "build.json").read_text())
    lines = (dest / "viewer.log").read_text().splitlines()
    require("VALIDATION|sync" in lines and not any(s.startswith("ISSUE|") for s in lines), "validation issue")
    require(any(s.startswith("GPU|NVIDIA GeForce RTX 4090|") for s in lines), "wrong GPU")
    frames = []
    for line in lines:
        if line.startswith("SNAP|"):
            _, label, w, h = line.split("|")
            pixels = np.fromfile(dest / (label + ".bgra"), "u1").reshape(int(h), int(w), 4)
            png(dest / (label + ".png"), pixels[:, :, [2, 1, 0, 3]])
            frames.append(pixels)
    total = 1020 if meta["animated"] else 510
    require(len(frames) == 3 and lines[-1].startswith(f"DONE|{total}|")
            and len(set(s for s in lines if s.startswith("SWAPCHAIN|"))) >= 2,
            "incomplete presentation test")
    for a, b in zip(frames, frames[1:]):
        require(np.count_nonzero(np.any(a != b, axis=2)) > a.shape[0]*a.shape[1]*.02, "static output")
    cpu = np.memmap(Path(meta["work"]) / "cpu.bin", "<f4", "r", shape=(600, 3000, 8))
    gpu = np.memmap(dest / "state.bin", "<f4", "r", shape=(510, 3000, 8))
    error = 0.0
    for i, state in enumerate(gpu):
        ref = cpu[min(i % (meta["frames"] + 59), 599)]
        diff = np.abs(state - ref)
        require(np.all(diff <= 1e-6 + 1e-5 * np.abs(ref)), f"simulation mismatch at frame {i}")
        error = max(error, float(diff[:, :3].max()))
    report = dict(status="passed", frames=total, solver_steps=len(gpu), position_max_m=error, validation_issues=0,
                  presentation=[s for s in lines if s.startswith(("PRESENT|", "SWAPCHAIN|", "DONE|"))])
    if meta["animated"]:
        report["animation"] = verify_animation(dest, meta)
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {dest / 'results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--animated", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build-only", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    player = prepare_live(args.capture.resolve(), args.verify, args.animated)
    if not args.build_only:
        mode = "verify" if args.verify else "live"
        run(player, args.capture.resolve(), mode + ("9" if args.animated else ""), cwd=player.parent)
        if args.verify:
            verify_run(player.parent)
