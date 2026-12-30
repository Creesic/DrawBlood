"""Check cooperative Blood reductions against independent integer sums on Vulkan."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile

from compile_gpu import compile_kernel
from frontend import BUILD, GROUP_OPS, compiler
from probe import command, LOCK, rejected, sha
from verify import check_collective, require
from vulkan import OUT, build_host, check_group_features, dispatch, stage_host

COUNTS = (0, 1, 63, 64, 65, 257, 65537)
CAPACITY = max(COUNTS)
RESERVE = (CAPACITY + 4 + 63) // 64 * 256
OFFSETS = [0, RESERVE, 2 * RESERVE]
LENGTH = OFFSETS[-1] + 16
MASK = 0xffffffff
SEED = 0xfffffffd
ENTRIES = ("tree", "local_sum", "direct", "combined")


def source(entry, before=None, after=None):
    stem = "local" if entry == "local_sum" else entry
    body = GROUP_OPS.with_name(stem + ".blood").read_text()
    if before:
        require(before in body, "stale negative test")
        body = body.replace(before, after, 1)
    return (GROUP_OPS.read_text() + "\n" + body).encode()


def layout_for(entry):
    tree = entry in ("tree", "combined")
    local = entry == "local_sum"
    device = entry in ("direct", "combined")
    spec = dict(tree=tree, local_counter=local, shared_bytes=256 if tree else 4 if local else 0,
                scope="device" if device else "workgroup" if local else "none",
                barriers=7 if tree else 2 if local else 0)
    features = ["workgroup_memory", "workgroup_barrier"] if spec["shared_bytes"] else []
    if device or local:
        features.append("storage_atomic_add_u32" if device else "workgroup_atomic_add_u32")
    access = ["read", "atomic" if device else "write", "uniform"]
    ranges = ["count * 4", "4" if device else "groups_x * 4", "16"]
    bindings = [dict(name=name, set=0, binding=i, access=access[i], offset=0, range=ranges[i],
                     bytes=16 if i == 2 else None, stride=16 if i == 2 else 4)
                for i, name in enumerate(("src", "dst", "params"))]
    return dict(entry=entry, math="u32-mod-2^32", workgroup=[64, 1, 1], capacity=CAPACITY,
                dynamic=True, strides=[4, 4], bindings=bindings, collective=spec,
                required_features=features, params_offsets=dict(count=0, dt=4, pad0=8, pad1=12))


def inputs(folder, words, device, replays):
    count = len(words)
    upload = bytearray(struct.pack("<I", 0xdeadbeef) * (LENGTH // 4))
    struct.pack_into(f"<{count}I", upload, 0, *words)
    struct.pack_into("<4I", upload, OFFSETS[2], count, 0, 0, 0)
    if device:
        struct.pack_into("<I", upload, OFFSETS[1], SEED)
    (folder / "upload.bin").write_bytes(upload)
    # No tree, atomics or per-lane masking in this mathematical reference.
    if device:
        expected = [(SEED + sum(words) * replays) & MASK]
    else:
        expected = [sum(words[i:i+64]) & MASK for i in range(0, count, 64)]
    struct.pack_into(f"<{len(expected)}I", upload, OFFSETS[1], *expected)
    return upload


def compare(expected, observed):
    require(len(observed) == LENGTH, "incorrect readback size")
    if observed != expected:
        pos = next(i for i, (a, b) in enumerate(zip(expected, observed)) if a != b)
        raise ValueError(f"byte {pos}: expected {expected[pos]}, got {observed[pos]}")


def profile(folder, report, groups, replays):
    lines = (folder / "runner.log").read_text(errors="replace").splitlines()
    limits, = [line.split("|")[1:] for line in lines if line.startswith("LIMITS|")]
    report["limits"] = dict(zip(("shared_bytes", "invocations", "size_x", "groups_x", "storage_bytes"),
                                map(int, limits), strict=True))
    calls = [line for line in lines if line.startswith(("DISPATCH|", "FRAMES|"))]
    require(calls == ([f"DISPATCH|0|{groups}", f"FRAMES|{replays}"] if groups else []),
            "unexpected dispatch or replay count")
    timing = folder / "timing.bin"
    if not groups:
        require(not timing.exists(), "zero count submitted work")
        return
    period, = [float(line.split("|")[1]) for line in lines if line.startswith("TIMESTAMP_NS|")]
    samples = [(end - start) * period / 1000
               for start, end, *_ in struct.iter_unpack("<5Q", timing.read_bytes())]
    require(len(samples) == replays and all(t >= 0 for t in samples), "invalid GPU timestamps")
    warmup = min(10, replays // 2)
    measured = sorted(samples[warmup:])
    report["gpu_us"] = dict(warmup=warmup, samples=len(measured), median=statistics.median(measured),
                            p95=measured[math.ceil(.95 * len(measured)) - 1])


def exercise(tool, work, entry, words, replays):
    layout = layout_for(entry)
    spec = layout["collective"]
    rejected(check_group_features, {**layout, "required_features": layout["required_features"] + ["atomic_f32"]})
    rejected(check_group_features, {**layout, "collective": {**spec, "shared_bytes": 1 << 30}})
    base = work / entry
    manifest = compile_kernel(tool, base, source(entry), layout, None)
    asm = (base / f"{entry}.spvasm").read_text()
    if spec["shared_bytes"]:
        rejected(check_collective, {**spec, "shared_bytes": spec["shared_bytes"] + 4}, asm)
        rejected(check_collective, spec, asm.replace("OpControlBarrier", "OpNop", 1))
    if spec["scope"] != "none":
        rejected(check_collective, spec, asm.replace("OpAtomicIAdd", "OpAtomicOr"))
        wrong = "workgroup" if spec["scope"] == "device" else "device"
        rejected(check_collective, {**spec, "scope": wrong}, asm)
    runner = work / (entry + "-host")
    runner.mkdir()
    stage_host(runner)
    host = build_host(runner, layout, OFFSETS, LENGTH, replays=replays)
    results = []
    for count in COUNTS:
        folder = base / str(count)
        folder.mkdir()
        binary = folder / f"{entry}.spv"
        shutil.copyfile(base / binary.name, binary)
        require(sha(binary) == manifest["sha256"][binary.name], "stale shader")
        expected = inputs(folder, words[:count], spec["scope"] == "device", replays)
        groups = (count + 63) // 64
        report = {"pass": entry, "count": count, "collective": spec, "replays": replays if groups else 0}
        observed = dispatch(folder, host, report, OFFSETS, {"groups_x": groups})
        compare(expected, observed)
        damaged = bytearray(observed)
        damaged[OFFSETS[2]-1] ^= 1
        rejected(compare, expected, damaged)
        profile(folder, report, groups, replays)
        report.update(status="passed", bytes_compared=LENGTH, readback_sha256=sha(folder / "readback.bin"))
        results.append(report)
    print(f"PASS {entry}: {len(results)} sizes on {report['device']['name']}, "
          f"{CAPACITY} inputs {report['gpu_us']['median']:.3f} us median", flush=True)
    return results


def negative_cases(tool, work):
    tests = [
        ("tree", "workgroup_barrier()", "if i < count { workgroup_barrier() }", "divergent workgroup barrier"),
        ("tree", "workgroup_barrier()", "", "missing workgroup barrier"),
        ("tree", "32u32", "33u32", "unsafe reduction width"),
        ("tree", "0u32", "1u32", "missing zero padding"),
        ("local_sum", "tile[0u32] = 0u32", "tile[0u32] = 1u32", "unsafe shared access"),
        ("direct", "src[i]", "src[count]", "unsafe atomic"),
        ("combined", "tile[0u32]", "tile[lane]", "unsafe atomic"),
    ]
    diagnostics = []
    for i, (entry, before, after, why) in enumerate(tests):
        folder = work / f"negative-{i}"
        folder.mkdir()
        (folder / "kernel.blood").write_bytes(source(entry, before, after))
        result = subprocess.run(command(tool, "gpu-group"), cwd=folder,
                                capture_output=True, text=True, timeout=30)
        require(result.returncode and why in result.stderr and not any(folder.glob("*.spv")) and not any(folder.glob("*.metal")),
                f"expected refusal {why}, got {result.stderr}")
        diagnostics.append(result.stderr.strip())
    return diagnostics


def main(replays):
    tool = compiler()
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Phase 6 work: {work}", flush=True)
    rng = random.Random(4090)
    words = [MASK, 0, 1, 1 << 31] + [rng.getrandbits(32) for _ in range(CAPACITY - 4)]
    result = dict(utc=datetime.now(timezone.utc).isoformat(), work=str(work), toolchain=LOCK,
                  compiler_sha256=sha(tool), oracle="Python integer sums modulo 2^32", seed=SEED,
                  negative_cases=negative_cases(tool, work))
    runs = {name: exercise(tool, work, name, words, replays) for name in ENTRIES}
    for a, b in (("tree", "local_sum"), ("direct", "combined")):
        require([r["readback_sha256"] for r in runs[a]] == [r["readback_sha256"] for r in runs[b]],
                f"{a} and {b} disagree")
    result.update(status="passed", runs=runs)
    dest = OUT / "workgroup"
    for name in ENTRIES:
        shutil.copytree(work / name, dest / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.bin", "package.blood"))
    (dest / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {dest / 'results.json'}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
