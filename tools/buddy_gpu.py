"""Replay Buddy's motion-contact capture on native Blood and Vulkan."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from compile_gpu import compile_kernel
from frontend import BUILD, compiler
from probe import BLOOD, LOCK, ROOT, run, sha
from verify import require
from vulkan import OUT, build_host, dispatch, stage_host

KERNELS = ROOT / "kernels/buddy"
STAGES = dict(predict=["state", "drive", "predicted"], gather=["predicted", "links", "gathered"],
              seat=["gathered", "drive", "projected"], velocity=["projected", "state"])
DT = 1 / 60
STEPS = 600
WARMUP = 100
TIMED = 1000


def capture(folder):
    # Buddy motion/capture.rs writes affine palette rows and 22 joint records.
    nodes = np.fromfile(folder / "nodes.bin", "<f4").reshape(3000, 8)
    bones, starts, degree = nodes.view("<u4")[:, 3:6].T
    edges = np.fromfile(folder / "links.bin", "<u4").reshape(-1, 2)
    cells = np.fromfile(folder / "cells.bin", "<f4").reshape(9600, 8)
    ids = cells.view("<u4")[:, :4].copy()
    require(bones.max() < 22 and ids.max() < len(nodes) and np.all(cells[:, 4] > 0), "invalid tissue")
    require(degree.max() <= 14 and degree.min() > 0, "unsupported neighbor degree")
    links = np.repeat(np.arange(len(nodes), dtype="<u4")[:, None], 14, axis=1)
    for i, (start, length) in enumerate(zip(starts.tolist(), degree.tolist())):
        links[i, :length] = edges[start:start+length, 0]
    require(links.max() < len(nodes) and np.all(bones[links] == bones[:, None]), "invalid adjacency")
    pose = np.fromfile(folder / "sit_and_stand.pose", "<f4").reshape(-1, 192*12 + 22*4)
    require(2 <= len(pose) <= STEPS+1, "unexpected clip duration")
    palette = pose[:, :192*12].reshape(-1, 192, 3, 4)
    targets = np.empty((STEPS+1, len(nodes), 3), "<f4")
    state = np.zeros((len(nodes), 8), "<f4")
    for bone in np.unique(bones):
        selected = np.flatnonzero(bones == bone)
        rest = nodes[selected, :3]
        xyz1 = np.column_stack([rest, np.ones(len(rest), "<f4")])
        targets[:len(pose), selected] = np.einsum("tij,nj->tni", palette[:, bone], xyz1)
        # Each patch has one fixed central attachment. Compliance increases radially.
        r = np.linalg.norm((rest-rest.mean(axis=0))/np.ptp(rest, axis=0), axis=1)
        state[selected, 3] = 1
        state[selected[r.argmin()], 3] = 0
        state[selected, 7] = .16 + .44 * r / r.max()
    targets[len(pose):] = targets[len(pose)-1]
    require(np.isfinite(targets).all(), "nonfinite skin palette")
    speed = np.diff(targets, axis=0) / DT
    accel = np.diff(speed, axis=0, prepend=np.zeros_like(speed[:1])) / DT
    accel *= np.minimum(1, 85 / np.maximum(1e-6, np.linalg.norm(accel, axis=2)))[:, :, None]
    drives = np.empty((STEPS, len(nodes), 4), "<f4")
    drives[:, :, :3] = -.52 * accel
    drives[:, :, 1] -= 9.81
    # Buddy stage::blocks ledge top at y=0, z in [-.70,0]. Only the pelvis
    # is a seat contact patch. Other limbs can swing below the ledge.
    x, y, z = np.moveaxis(targets[1:], 2, 0)
    seat = (bones == 0) & (z >= -.70) & (z <= 0) & (np.abs(x) <= 5)
    drives[:, :, 3] = np.where(seat, -y, -10)
    return dict(state=state, links=links, drives=drives, targets=targets[1:], cells=ids,
                volumes=cells[:, 4], seat=seat, frames=len(pose), edges=int(degree.sum()))


def pack(data, n):
    selected = np.arange(n) % len(data["state"])
    links = data["links"][selected] + (np.arange(n, dtype="<u4") - selected.astype("<u4"))[:, None]
    # A truncated final patch in a synthetic scaling run receives self edges.
    links = np.where(links < n, links, np.arange(n, dtype="<u4")[:, None])
    require(links.shape == (n, 14) and links.max() < n and links.itemsize == 4, "bad links")
    upload = bytearray()
    bindings = []
    for i, name in enumerate(("state", "drive", "links", "predicted", "gathered", "projected", "params")):
        upload.extend(bytes.fromhex("efbeadde") * ((-len(upload) % 256) // 4))
        typ, stride, elements = {"drive": ("vec4", 16, 1), "links": ("uint", 4, 14),
                                 "params": ("Params", 16, 1)}.get(name, ("Particle", 32, 1))
        size = 16 if name == "params" else n*stride*elements
        bindings.append(dict(name=name, set=0, binding=i, offset=len(upload), stride=stride,
                             elements=elements, bytes=size, type=typ,
                             access="read" if i < 3 else ("write" if i < 6 else "uniform")))
        if name == "state":
            upload.extend(data["state"][selected].tobytes())
        elif name == "links":
            upload.extend(links.tobytes())
        elif name == "params":
            upload.extend(struct.pack("<IfII", n, DT, 0, 0))
        else:
            upload.extend(bytes(size))
        if name != "params":
            upload.extend(bytes.fromhex("efbeadde") * 16)
    layout = dict(capacity=n, dynamic=False, feedback="state", strides=[32, 16, 56, 32, 32, 32], bindings=bindings)
    stages = []
    for name, slots in STAGES.items():
        views = []
        for j, key in enumerate(slots + ["params"]):
            b = next(b for b in bindings if b["name"] == key)
            access = "uniform" if key == "params" else ("write" if key == slots[-1] else "read")
            views.append(dict(b, binding=j, access=access))
        stages.append(dict(entry="buddy_"+name, capacity=n, dynamic=True, workgroup=[64, 1, 1],
                           math="strict-f32", params_offsets=dict(count=0, dt=4, pad0=8, pad1=12), bindings=views))
    return layout, stages, upload


def kernels(work, stages):
    tool = compiler()
    prefix = (KERNELS / "particle.blood").read_bytes() + b"\n"
    cpu = work / "cpu"
    cpu.mkdir()
    # Compile the shared definitions exactly once in the CPU package.
    combined = prefix
    shaders = {}
    for name, stage in zip(STAGES, stages, strict=True):
        body = (KERNELS / (name + ".blood")).read_bytes()
        combined += body + b"\n"
        base = work / name
        manifest = compile_kernel(tool, base, prefix + body, stage, None)
        shader = base / (stage["entry"] + ".spv")
        shaders[shader.name] = (shader, manifest["sha256"][shader.name])
    # An out-of-row link is valid Blood syntax. Reject it before SPIR-V emission.
    invalid = work / "bad-lane"
    invalid.mkdir()
    source = (work / "gather/kernel.blood").read_bytes().replace(b"+ 13u32", b"+ 14u32")
    (invalid / "kernel.blood").write_bytes(source)
    proc = subprocess.run(["scanopy", "run", "--", tool, "gpu-float"], cwd=invalid,
                          capture_output=True, text=True, timeout=30)
    require(proc.returncode == 1 and "bounded neighbor" in proc.stderr and not list(invalid.glob("*.spv")),
            "accepted an out-of-row neighbor")
    (cpu / "solver.blood").write_bytes(combined)
    return shaders


def native(work, layout):
    cpu = work / "cpu"
    offsets = [b["offset"] for b in layout["bindings"]]
    (cpu / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [.Fs] }\n')
    (cpu / "layout.blood").write_text(f"namespace kernels\nconst OFFSETS: [u64; 7] = {offsets}\n")
    shutil.copyfile(ROOT / "tests/conformance/buddy_cpu.blood", cpu / "cpu.blood")
    exe = cpu / "cpu.exe"
    run(BLOOD, "build", "kernels.main", "--no-color", "--offline", "--db", work / "cpu-db", "-o", exe, cwd=cpu)
    return exe


def build(work, layout, stages, upload):
    base = work / str(layout["capacity"])
    base.mkdir()
    stage_host(base)
    return build_host(base, layout, [b["offset"] for b in layout["bindings"]], len(upload),
                      stages, WARMUP+TIMED)


def stats(ns):
    median, p95 = np.percentile(ns, (50, 95))
    return dict(median_ms=float(median/1e6), p95_ms=float(p95/1e6))


def gpu(base, host, shaders, layout, upload, drives, audit):
    base.mkdir()
    n = layout["capacity"]
    for name, (path, digest) in shaders.items():
        shutil.copyfile(path, base / name)
        require(sha(base / name) == digest, "shader changed after validation")
    (base / "upload.bin").write_bytes(upload)
    with (base / "frames.bin").open("wb") as out:
        out.write(bytes([int(audit)]))
        drives.tofile(out)
    offsets = [b["offset"] for b in layout["bindings"]]
    report = dict(passes=["buddy_"+s for s in STAGES], points=n)
    actual = dispatch(base, host, report, offsets, {"groups_x": (n+63)//64})
    report.pop("vectors_sha256")
    lines = (base / "runner.log").read_text().splitlines()
    expected = len(drives) if audit else WARMUP+TIMED
    require(f"FRAMES|{expected}" in lines and len(actual) == len(upload), "incomplete run")
    require([s for s in lines if s.startswith("DEPENDENCY|")] ==
            [f"DEPENDENCY|{i}|{i+1}|{i+3}|{32*n}" for i in range(3)], "missing inter-pass dependency")
    for i in range(6):
        end = offsets[i]+layout["bindings"][i]["bytes"]
        require(actual[end:offsets[i+1]] == upload[end:offsets[i+1]], "damaged guard")
    require(actual[offsets[2]:offsets[3]] == upload[offsets[2]:offsets[3]]
            and actual[offsets[6]:] == upload[offsets[6]:], "immutable buffer modified")
    require(actual[offsets[1]:offsets[1]+n*16] == drives[(expected-1) % len(drives)].tobytes(),
            "unexpected last motion sample")
    require(np.isfinite(np.frombuffer(actual, "<f4", n*8)).all(), "nonfinite final state")
    period, = [float(line.split("|")[1]) for line in lines if line.startswith("TIMESTAMP_NS|")]
    times = np.fromfile(base / "timing.bin", "<u8").reshape(expected, 5)[0 if audit else WARMUP:]
    require(np.all(times[:, 1] > times[:, 0]) and period > 0, "invalid timestamps")
    report.update(steps=expected, warmup=0 if audit else WARMUP, timestamp_ns=period,
                  pipeline_ms=sum(int(s.split("|")[1]) for s in lines if s.startswith("PIPELINE_NS|"))/1e6,
                  gpu=stats((times[:, 1]-times[:, 0])*period), drive_upload=stats(times[:, 2]),
                  submit=stats(times[:, 3]), frame=stats(times[:, 4]))
    return report


def physics(data, trajectory):
    pos = trajectory[:, :, :3]
    pins = data["state"][:, 3] == 0
    # Compare signed six-volumes in the animated frame, in short batches.
    worst = 0.
    inverted = 0
    total = 0.
    for start in range(0, STEPS, 16):
        span = slice(start, start+16)
        p = (data["targets"][span] + pos[span])[:, data["cells"]]
        a, b, c = np.moveaxis(p[:, :, 1:] - p[:, :, :1], 2, 0)
        ratio = np.einsum("...i,...i->...", a, np.cross(b, c)) / data["volumes"]
        inverted += int((ratio <= 0).sum())
        error = np.abs(ratio - 1)
        total += float(error.sum(dtype="f8"))
        worst = max(worst, float(error.max()))
    gap = pos[:, :, 1] - data["drives"][:, :, 3]
    # After motion stops, measure positive overshoot above the settled hip
    # and the first time all offsets remain within 0.1 mm of their final value.
    tail = pos[data["frames"]-2:]
    delta = tail - tail[-1]
    moving = np.flatnonzero(np.linalg.norm(delta, axis=2).max(axis=1) > .0001)
    return dict(pinned_drift_m=float(abs(pos[:, pins]).max()), seat_penetration_m=float(max(0, -gap.min())),
                contact_samples=int(((gap == 0) & data["seat"]).sum()), inverted_cells=inverted,
                mean_volume_error=total / (STEPS * len(data["cells"])), peak_volume_error=worst,
                rebound_m=float(delta[:, data["seat"].any(axis=0), 1].max()),
                settling_s=(int(moving[-1])+1)*DT if moving.size else 0.)


def compare(base, data):
    cpu, vk = [np.memmap(base / file, dtype="<f4", mode="r", shape=(STEPS, 3000, 8))
               for file in ("cpu.bin", "history.bin")]
    require(np.isfinite(cpu).all() and np.isfinite(vk).all(), "nonfinite trajectory")
    diff = abs(cpu-vk)
    require(np.all(diff <= 1e-6 + 1e-5 * abs(cpu)), "trajectory exceeds tolerance")
    require(np.all(vk[:, :, [3, 7]] == data["state"][:, [3, 7]]), "changed mass or softness")
    reference, observed = physics(data, cpu), physics(data, vk)
    for values in [reference, observed]:
        require(values["pinned_drift_m"] <= 1e-6 and values["seat_penetration_m"] <= 1e-6
                and values["contact_samples"] > 0 and not values["inverted_cells"], "invalid tissue replay")
    require(observed["peak_volume_error"] <= reference["peak_volume_error"]+1e-4
            and observed["rebound_m"] <= reference["rebound_m"]+1e-5
            and observed["settling_s"] <= reference["settling_s"]+DT, "CPU replay regression")
    return dict(position_max_m=float(diff[:, :, :3].max()), velocity_max_m_s=float(diff[:, :, 4:7].max()),
                first_step_max=float(diff[0].max()), cpu=reference, vulkan=observed,
                cpu_solve=stats(np.fromfile(base / "cpu-time.bin", "<u8")))


def reference_shaders(work):
    shaders = {}
    for name in STAGES:
        entry = "buddy_" + name
        path = work / (entry + ".spv")
        run("glslangValidator", "-V", "--target-env", "vulkan1.2", "--source-entrypoint", "main",
            "-e", entry, "-D" + name.upper(), ROOT / "tests/conformance/buddy_reference.comp", "-o", path)
        run("spirv-val", "--target-env", "vulkan1.2", path)
        shaders[path.name] = (path, sha(path))
    return shaders


def benchmark(work, data, host, shaders):
    controls = reference_shaders(work)
    result = {}
    for n in (1024, 16384, 65536, 3000):
        layout, stages, upload = pack(data, n)
        exe = host if n == 3000 else build(work, layout, stages, upload)
        drives = data["drives"] if n == 3000 else data["drives"][240:304, np.arange(n) % 3000]
        row = {}
        states = []
        for name, binaries in [("blood", shaders), ("glsl", controls)]:
            base = work / f"{name}-{n}"
            row[name] = gpu(base, exe, binaries, layout, upload, drives, False)
            states.append(np.fromfile(base / "readback.bin", "<f4", n * 8))
        require(np.allclose(*states, rtol=1e-5, atol=1e-6), "control shader result mismatch")
        row["median_gap_percent"] = 100 * (row["blood"]["gpu"]["median_ms"]/row["glsl"]["gpu"]["median_ms"]-1)
        result[str(n)] = row
        print(n, row["blood"]["gpu"], row["glsl"]["gpu"], flush=True)
    return result


def main(folder, full):
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print("Buddy work:", work, flush=True)
    data = capture(folder)
    layout, stages, upload = pack(data, 3000)
    shaders = kernels(work, stages)
    host = build(work, layout, stages, upload)
    cpu = native(work, layout)
    base = work / "audit"
    audit = gpu(base, host, shaders, layout, upload, data["drives"], True)
    run(cpu, cwd=base)
    accuracy = compare(base, data)
    print("CPU vs GPU:", accuracy, flush=True)
    inputs = {f: sha(folder / f) for f in ("nodes.bin", "cells.bin", "links.bin", "sit_and_stand.pose")}
    result = dict(work=str(work), inputs=inputs, pose_frames=data["frames"], dt=DT, directed_links=data["edges"],
                  toolchain=LOCK, host_sha256=sha(host), cpu_sha256=sha(cpu),
                  compiler_sha256=json.loads((work / "gather/buddy_gather.json").read_text())["compiler_sha256"],
                  math="strict-f32", flags=["--offline", "Vulkan 1.2", "SPIR-V 1.5", "NoContraction"],
                  steps=STEPS, cells=len(data["cells"]), pinned=int((data["state"][:, 3] == 0).sum()),
                  audit=audit, accuracy=accuracy)
    if full:
        result["gpu_info"] = run("nvidia-smi", "--query-gpu=name,driver_version,pstate,power.limit",
                                 "--format=csv", capture=True).strip()
        result["benchmark"] = benchmark(work, data, host, shaders)
    dest = OUT / "buddy"
    dest.mkdir(exist_ok=True)
    path = dest / ("benchmark.json" if full else "replay.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS:", path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--benchmark" in sys.argv)
