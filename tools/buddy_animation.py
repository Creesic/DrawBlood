"""Prepare parent-relative keys and immutable per-vertex inputs for Buddy."""
from pathlib import Path
import subprocess

import numpy as np

from buddy_gpu import KERNELS
from compile_gpu import compile_kernel
from verify import require

ROWS = 194 * 3  # 192 skin matrices, identity parent, blink channel
N = 24951


def animation_shaders(work, tool):
    shaders = {}
    for name, count, specs in (
        ("keyframe", ROWS, [("previous", "vec4", ROWS), ("next", "vec4", ROWS)]),
        ("hierarchy", ROWS, [("pose", "vec4", ROWS), ("ancestors", "uint", ROWS*4)]),
        ("skin", N*2, [("bind", "vec4", N*6), ("indices", "uint", N*24), ("palette", "vec4", ROWS)]),
    ):
        bindings = []
        for slot, (label, ty, size) in enumerate(specs + [("output", "vec4", count), ("params", "Params", 1)]):
            stride = 4 if ty == "uint" else 16
            access = "read" if slot < len(specs) else "write" if label == "output" else "uniform"
            bindings.append(dict(name=label, type=ty, binding=slot, set=0, access=access, offset=0,
                                 bytes=stride*size, stride=stride))
        entry = "buddy_" + name
        layout = dict(entry=entry, capacity=count, workgroup=[64, 1, 1], math="strict-f32", dynamic=True,
                      params_offsets=dict(count=0, dt=4, pad0=8, pad1=12), bindings=bindings)
        src = (KERNELS / (name + ".blood")).read_bytes()
        manifest = compile_kernel(tool, work / name, src, layout, None)
        binary = work / name / (entry + ".spv")
        shaders[binary.name] = binary, manifest["sha256"][binary.name]
        if name == "skin":
            for i, (a, b, why) in enumerate(((b"11u32]", b"12u32]", "expected bounded animation row"),
                                              (b"% 582u32", b"% 583u32", "expected palette index modulo"),
                                              (b"i < count", b"i <= count", "expected id < count"))):
                bad = work / f"invalid-skin-{i}"
                bad.mkdir()
                (bad / "kernel.blood").write_bytes(src.replace(a, b, 1))
                result = subprocess.run(["scanopy", "run", "--", tool, "gpu-float"], cwd=bad,
                                        capture_output=True, text=True, timeout=30)
                require(result.returncode and why in result.stderr and not list(bad.glob("*.spv")),
                        f"expected refusal {why}, got {result.stderr}")
    return shaders


def hierarchy(folder):
    sk = np.fromfile(folder / "skeleton.bin", "<f4")
    require(sk.size == 302 and np.isfinite(sk).all(), "invalid skeleton")
    # Capture stores the 22 body parents and the owning body bone for every
    # additional palette slot (finger, twist, eye or spring).
    raw = np.r_[sk[3:110:5], sk[132:]]
    require(np.all(raw == np.floor(raw)) and raw.min() >= 0 and raw.max() < 22
            and raw[0] == 0 and np.all(raw[1:22] < np.arange(1, 22)), "invalid skeleton parent")
    parent = np.r_[raw, 192, 192].astype("<u4")
    parent[0] = 192
    return parent


def prepare_animation(folder, dest):
    parents = hierarchy(folder)
    pose = np.fromfile(folder / "sit_and_stand.pose", "<f4").reshape(-1, 2392)[1:]
    require(np.isfinite(pose).all(), "nonfinite pose")
    world = np.broadcast_to(np.eye(4), (len(pose), 194, 4, 4)).copy()
    world[:, :192, :3] = pose[:, :2304].reshape(-1, 192, 3, 4)
    world[:, 193, 0, 3] = pose[:, 2307]
    # Decode the recorded affine palettes once. The live player reconstructs
    # world transforms from these local keys by doubling the ancestor distance.
    local = np.linalg.inv(world[:, parents]) @ world
    require(np.isfinite(local).all(), "singular animation palette")
    padded = np.zeros((len(pose), 592, 4), "<f4")  # 256-byte dynamic offset alignment
    padded[:, :ROWS] = local[:, :, :3].reshape(-1, ROWS, 4)
    padded.tofile(dest / "keys.bin")
    ids = np.arange(ROWS, dtype="<u4")
    with (dest / "parents.bin").open("wb") as out:
        for _ in range(4):
            # One parent row and all three rows of the child transform.
            np.column_stack([3*parents[ids//3]+ids%3, (ids//3*3)[:, None]+np.arange(3, dtype="<u4")]).tofile(out)
            parents = parents[parents]
    require(np.all(parents == 192), "hierarchy exceeds four passes")
    mesh = np.fromfile(folder / "vertices.bin", "<f4").reshape(N, 32)
    bones = mesh.view("<u4")[:, 12:16]
    require(bones.max() < 192 and np.isfinite(mesh).all()
            and np.allclose(mesh[:, 16:20].sum(axis=1), 1), "invalid skin weights or bone indices")
    records = np.zeros((N, 2, 3, 4), "<f4")
    records[:, 0, 0, :3] = mesh[:, :3]
    records[:, 0, 0, 3] = 1
    records[:, 1, 0, :3] = mesh[:, 4:7]
    records[:, 0, 1, :3] = mesh[:, 28:31]
    records[:, :, 2] = mesh[:, None, 16:20]
    records.tofile(dest / "bind.bin")
    rows = bones[:, :, None]*3 + np.arange(3, dtype="<u4")
    np.repeat(rows, 2, axis=0).tofile(dest / "bones.bin")
    # Camera tracking uses the captured joint bounds, never a skinned mesh readback.
    joints = pose[:, 2304:].reshape(-1, 22, 4)[:, :, :3]
    low, high = joints.min(axis=1), joints.max(axis=1)
    low[:, 1] -= .055
    high[:, 1] += .245
    np.column_stack((low, high)).astype("<f4").tofile(dest / "bounds.bin")


def verify_animation(dest, meta):
    """Check key poses against the original capture and midpoints by serial FK."""
    folder = Path(meta["capture"])
    pose = np.fromfile(folder / "sit_and_stand.pose", "<f4").reshape(-1, 2392)[1:]
    count = len(pose)
    parent = hierarchy(folder)
    original = np.broadcast_to(np.eye(4), (count, 194, 4, 4)).copy()
    original[:, :192, :3] = pose[:, :2304].reshape(-1, 192, 3, 4)
    original[:, 193, 0, 3] = pose[:, 2307]
    # Use the capture directly, independent of packed keys and jump tables.
    local = np.linalg.solve(original[:, parent], original)
    half = (local + local[np.minimum(np.arange(count)+1, count-1)]) * .5
    for i in range(192):
        half[:, i] = half[:, parent[i]] @ half[:, i]
    observed = np.fromfile(dest / "palettes.bin", "<f4").reshape(1020, 194, 3, 4)
    mesh = np.fromfile(folder / "vertices.bin", "<f4").reshape(N, 32)
    bones = mesh.view("<u4")[:, 12:16]
    weights = mesh[:, 16:20].astype(float)
    maxima = np.zeros(4)
    tested = 0
    for i, palette in enumerate(observed):
        frame = min((i // 2) % (count+59), count-1)
        ref = (half if i % 2 else original)[frame, :, :3]
        err = np.abs(palette-ref).max()
        require(err < 5e-6, f"palette mismatch at presentation {i}: {err}")
        maxima[i % 2] = max(maxima[i % 2], err)
        if i % 60 >= 2:
            continue
        # Independent CPU linear blend: weight the matrices before transforming.
        blended = np.einsum("nkij,nk->nij", ref[bones], weights)
        bind = mesh[:, :3].astype(float) + mesh[:, 28:31] * ref[193, 0, 3]
        pos = np.einsum("nij,nj->ni", blended[:, :, :3], bind) + blended[:, :, 3]
        normal = np.einsum("nij,nj->ni", blended[:, :, :3], mesh[:, 4:7])
        normal /= np.sqrt((normal**2).sum(axis=1, keepdims=True) + 1e-10)
        actual = np.fromfile(dest / f"skinOutput-{i}.bin", "<f4").reshape(N, 8)
        require(np.all(actual[:, 3] == 1) and np.all(actual[:, 7] == 0), "bad surface layout")
        p = np.linalg.norm(actual[:, :3]-pos, axis=1).max()
        n = np.linalg.norm(actual[:, 4:7]-normal, axis=1).max()
        require(p < 1e-5 and n < 1e-4, f"skin mismatch at presentation {i}: {p}, {n}")
        maxima[2:] = np.maximum(maxima[2:], [p, n])
        tested += 1
    times = np.loadtxt(dest / "animation-us.csv", delimiter=",")
    require(times.shape == (1020, 2) and np.isfinite(times).all() and np.all(times >= 0), "bad GPU timestamps")
    return dict(palettes=len(observed), surfaces=tested, vertices_per_surface=N,
                key_max=float(maxima[0]), half_max=float(maxima[1]),
                position_max_m=float(maxima[2]), normal_max=float(maxima[3]),
                gpu_median_us=dict(zip(("pose", "skin"), np.median(times[60:], axis=0).tolist())))
