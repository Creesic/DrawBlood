"""Apple silicon conformance tests using the direct bnaga Metal writer."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from probe import ROOT, LOCK, prepare, probe, rejected, run, sha
from verify import fixture, require
from frontend import compiler
from compile_gpu import checked_kernel, cpu_host, negative_cases
import group_gpu as group
import chain_gpu
import float_gpu
from vulkan import VECTORS, pack, pass_table

FLAGS = ["-std=macos-metal2.4", "-fno-fast-math", "-ffp-contract=off", "-Werror"]
KERNELS = ROOT / "kernels"


def apple(*args, capture=False):
    return run("xcrun", "-sdk", "macosx", *args, capture=capture)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def library(folder, stage, source):
    name = stage["entry"]
    text = source.read_text()
    require(f"[[max_total_threads_per_threadgroup(64)]] kernel void {name}(" in text
            and "gid [[thread_position_in_grid]]" in text, "wrong Metal entry")
    slots = [int(slot) for slot in re.findall(r"\[\[buffer\((\d+)\)\]\]", text)]
    dynamic = stage.get("dynamic", False)
    expected = list(range(len(stage["bindings"]))) + ([4] if dynamic else [])
    require(slots == expected, f"unexpected Metal slots {slots}")
    if dynamic:
        require("constant _mslBufferSizes& _buffer_sizes [[buffer(4)]]" in text,
                "expected array lengths at slot 4")
        fields = re.findall(r"uint size(\d+);", text)
        require(fields == list(map(str, range(len(expected)-2))), "bad array lengths table")
    if "collective" in stage:
        spec = stage["collective"]
        require(text.count("metal::threadgroup_barrier(") == spec["barriers"], "barrier count")
        if spec["shared_bytes"]:
            # bnaga emits the shared tile as a single implicit threadgroup argument.
            require(text.count("threadgroup type_") == 1 and text.count("& tile\n") == 1,
                    "unexpected shared tile")
            text = text.replace("& tile\n", "& tile [[threadgroup(0)]]\n")
    if stage["math"] == "strict-f32":
        require(text.count("\n) {\n") == 1, "expected one kernel body")
        text = text.replace("\n) {\n", "\n) {\n#pragma METAL fp contract(off)\n")
    msl = folder / (name + ".metal")
    msl.write_text(text)
    ir = msl.with_suffix(".air")
    lib = msl.with_suffix(".metallib")
    apple("metal", *FLAGS, "-c", msl, "-o", ir)
    apple("metallib", ir, "-o", lib)
    if dynamic:
        stage["sizes_buffer"] = dict(slot=4, fields=fields)
    return {p.name: sha(p) for p in (msl, lib)}


def compile_pass(tool, folder, stage, code):
    base = folder / stage["entry"]
    kernel = checked_kernel(tool, base, code, stage)
    hashes = library(folder, stage, base / (stage["entry"] + ".metal"))
    hashes[str(kernel.relative_to(folder))] = sha(kernel)
    return hashes


def copy_artifacts(folder, base, hashes):
    for key in hashes:
        path = base / key
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(folder / key, path)


def dispatch(host, folder, stages, count, hashes, drive=None, repetitions=1):
    upload = (folder / "upload.bin").read_bytes()
    for stage in stages:
        require(0 <= count <= stage["capacity"] and stage["workgroup"] == [64, 1, 1],
                "invalid dispatch dimensions")
        bindings = stage["bindings"]
        require(bindings[-1]["access"] == "uniform" and
                struct.unpack_from("<I", upload, bindings[-1]["offset"])[0] == count,
                "shader count differs from dispatch count")
        ranges = []
        for i, b in enumerate(bindings):
            start, length = b["offset"], b["bytes"]
            needed = 16 if b["access"] == "uniform" else count*b["stride"]*b.get("elements", 1)
            if "collective" in stage and i == 1:
                needed = 4 if b["access"] == "atomic" else 4*((count+63)//64)
            require(b["binding"] == i and b["set"] == 0 and start % 256 == 0 and
                    0 <= start <= len(upload)-length and length >= needed, "invalid binding range")
            require(all(start+length <= lo or start >= hi for lo, hi in ranges), "aliased bindings")
            ranges.append((start, start+length))
    require(all(sha(folder / key) == value for key, value in hashes.items()), "stale artifact")
    plan = dict(count=count, passes=stages, replay=drive is not None, repetitions=repetitions, drive=drive or 0, sha256=hashes)
    save(folder / "dispatch.json", plan)
    env = dict(os.environ, MTL_DEBUG_LAYER="1", MTL_SHADER_VALIDATION="1")
    with (folder / "metal.log").open("w") as log:
        subprocess.run([host], cwd=folder, env=env, stdout=log, stderr=log, check=True)
    log = (folder / "metal.log").read_text()
    require("Metal API Validation Enabled" in log and "Metal GPU Validation Enabled" in log,
            f"Metal validation unavailable, inspect {folder / 'metal.log'}")
    require(not re.search(r"error|failed|out.of.bounds", log, re.I), "Metal validation failure")
    device = json.loads((folder / "device.json").read_text())
    require(len(device["command_gpu_us"]) == (600 if drive is not None else repetitions * int(count > 0)),
            "incomplete command sequence")
    return (folder / "readback.bin").read_bytes(), device


def addition(host, work, vectors, tool=None):
    folder = work / ("source" if tool else "fixed")
    folder.mkdir()
    stage = fixture(VECTORS)
    if tool:
        stage.update(capacity=257, dynamic=True)
        source = (KERNELS / "add_wrap.blood").read_bytes()
        hashes = compile_pass(tool, folder, stage, source)
    else:
        source, = probe(work / "probe", "msl", stage)
        hashes = library(folder, stage, source)
    offsets = None
    reports = []
    for case in vectors["cases"]:
        if not case["id"].startswith("add_") or (not tool and case["count"] != 65):
            continue
        n = case["count"]
        base = folder / case["id"]
        base.mkdir()
        copy_artifacts(folder, base, hashes)
        starts, expected = pack(base, stage, vectors, case)
        if offsets is None:
            offsets = starts
            if tool:
                cpu = cpu_host(work / "add-cpu", source, offsets)
        require(starts == offsets, "addition offsets changed")
        for b, offset in zip(stage["bindings"], offsets, strict=True):
            b["offset"] = offset
            if b["access"] != "uniform":
                b["bytes"] = n * 4
        if tool:
            run(cpu, cwd=base)
            chain_gpu.compare((base / "cpu.bin").read_bytes(), expected[offsets[2]:offsets[2]+4*n])
        actual, device = dispatch(host, base, [stage], n, hashes)
        chain_gpu.compare(actual, expected)
        wrong = bytearray(actual)
        wrong[offsets[2]+4*case["resources"]["sum"]["allocated_records"]-1] ^= 1
        rejected(chain_gpu.compare, wrong, expected)
        reports.append(dict(case=case["id"], **device))
        print("PASS", folder.name, case["id"], device["device"], flush=True)
    require(len(reports) == (6 if tool else 1), "missing integer cases")
    return reports


def floating(host, work, vectors, tool):
    sources = {entry: (KERNELS / (entry + ".blood")).read_bytes()
               for entry in ("separate_rounding", "predict")}
    results = []
    invalid = work / "invalid-float"
    invalid.mkdir()
    diagnostics = float_gpu.negative_cases(invalid, tool, sources)
    for name in ("separate_rounding_1", "predict_5"):
        case, = [c for c in vectors["cases"] if c["id"] == name]
        stage, offsets, upload, golden = float_gpu.pack_float(vectors, case)
        folder = work / name
        folder.mkdir()
        entry = stage["entry"]
        hashes = compile_pass(tool, folder, stage, sources[entry])
        cpu = float_gpu.cpu_runner(folder / "cpu", sources, entry == "predict")
        (folder / "upload.bin").write_bytes(upload)
        run(cpu, cwd=folder)
        rounding = entry == "separate_rounding"
        float_gpu.compare((folder / "cpu.bin").read_bytes(), golden, 0, len(golden), rounding)
        actual, device = dispatch(host, folder, [stage], case["count"], hashes)
        start = offsets[1]
        upload[start:start+len(golden)] = golden
        float_gpu.compare(actual, upload, start, len(golden), rounding)
        results.append(dict(case=name, **device))
        print("PASS", name, flush=True)
    return dict(cases=results, rejected=diagnostics)


def chain(host, work, vectors, tool):
    case, = [c for c in vectors["cases"] if c["id"] == "two_pass_129"]
    layout, passes, upload, expected = chain_gpu.prepare_chain(vectors, case)
    pass_table(layout, passes)
    rejected(pass_table, layout, passes[::-1])
    folder = work / case["id"]
    folder.mkdir()
    hashes = {}
    for stage in passes:
        code = (KERNELS / (stage["entry"] + ".blood")).read_bytes()
        hashes.update(compile_pass(tool, folder, stage, code))
    offsets = [b["offset"] for b in layout["bindings"]]
    cpu = chain_gpu.cpu_reference(folder, passes, offsets)
    (folder / "upload.bin").write_bytes(upload)
    run(cpu, cwd=folder)
    size = case["count"] * 4
    chain_gpu.compare((folder / "cpu.bin").read_bytes(), b"".join(expected[o:o+size] for o in offsets[2:4]))
    actual, device = dispatch(host, folder, passes, case["count"], hashes)
    chain_gpu.compare(actual, expected)
    print("PASS", case["id"], flush=True)
    return dict(case=case["id"], **device)


def groups(host, work, tool):
    import random

    rng = random.Random(4090)
    words = [group.MASK, 0, 1, 1 << 31] + [rng.getrandbits(32) for _ in range(group.CAPACITY-4)]
    results = {}
    repetitions = 3
    for name in group.ENTRIES:
        folder = work / name
        folder.mkdir()
        stage = group.layout_for(name)
        device_sum = stage["collective"]["scope"] == "device"
        hashes = compile_pass(tool, folder, stage, group.source(name))
        results[name] = []
        for n in group.COUNTS:
            case = folder / str(n)
            case.mkdir()
            copy_artifacts(folder, case, hashes)
            expected = group.inputs(case, words[:n], device_sum, repetitions)
            lengths = (4*n, 4 if device_sum else 4*((n+63)//64), 16)
            for b, offset, length in zip(stage["bindings"], group.OFFSETS, lengths, strict=True):
                b.update(offset=offset, bytes=length)
            actual, device = dispatch(host, case, [stage], n, hashes, repetitions=repetitions)
            group.compare(expected, actual)
            results[name].append(dict(count=n, readback_sha256=sha(case / "readback.bin"), **device))
        print("PASS", name, group.COUNTS, flush=True)
    for a, b in (("tree", "local_sum"), ("direct", "combined")):
        require([r["readback_sha256"] for r in results[a]] ==
                [r["readback_sha256"] for r in results[b]], "reduction mismatch")
    return results


def replay(host, work, tool, capture):
    import buddy_gpu as buddy
    import numpy as np

    folder = work / "buddy"
    folder.mkdir()
    inputs = {name: sha(capture / name) for name in
              ("nodes.bin", "cells.bin", "links.bin", "sit_and_stand.pose")}
    data = buddy.capture(capture)
    n = len(data["state"])
    layout, passes, upload = buddy.pack(data, n)
    pass_table(layout, passes)
    prefix = (buddy.KERNELS / "particle.blood").read_bytes() + b"\n"
    combined = prefix
    hashes = {}
    for name, stage in zip(buddy.STAGES, passes, strict=True):
        body = (buddy.KERNELS / (name + ".blood")).read_bytes()
        combined += body + b"\n"
        hashes.update(compile_pass(tool, folder, stage, prefix + body))
    (folder / "cpu").mkdir()
    (folder / "cpu/solver.blood").write_bytes(combined)
    cpu = buddy.native(folder, layout)
    (folder / "upload.bin").write_bytes(upload)
    (folder / "frames.bin").write_bytes(b"\x01" + data["drives"].tobytes())
    offsets = [b["offset"] for b in layout["bindings"]]
    actual, device = dispatch(host, folder, passes, n, hashes, drive=offsets[1])
    require(len(actual) == len(upload), "incomplete replay readback")
    for b, end in zip(layout["bindings"], offsets[1:] + [len(upload)], strict=True):
        start = b["offset"] + (0 if b["name"] in ("params", "links") else b["bytes"])
        require(actual[start:end] == upload[start:end], "changed input or guard: " + b["name"])
    require(actual[offsets[1]:offsets[1]+16*n] == data["drives"][-1].tobytes(), "wrong motion sample")
    require((folder / "history.bin").stat().st_size == buddy.STEPS*n*32, "short history")
    run(cpu, cwd=folder)
    accuracy = buddy.compare(folder, data)
    accuracy["metal"] = accuracy.pop("vulkan")
    times = np.asarray(device.pop("command_gpu_us"))
    require(np.all(times > 0), "missing GPU timestamps")
    # Repeat with validation instrumentation off. Compare the complete
    # trajectory before reporting timestamps from this second run.
    timed = folder / "timed"
    timed.mkdir()
    copy_artifacts(folder, timed, hashes)
    for name in ("upload.bin", "frames.bin", "dispatch.json"):
        os.link(folder / name, timed / name)
    env = dict(os.environ, MTL_DEBUG_LAYER="0", MTL_SHADER_VALIDATION="0")
    with (timed / "metal.log").open("w") as log:
        subprocess.run([host], cwd=timed, env=env, stdout=log, stderr=log, check=True)
    measured = json.loads((timed / "device.json").read_text())
    require(measured["registry_id"] == device["registry_id"] and
            sha(timed / "history.bin") == sha(folder / "history.bin") and
            sha(timed / "readback.bin") == sha(folder / "readback.bin"), "timed replay diverged")
    (timed / "history.bin").unlink()
    samples = np.asarray(measured["command_gpu_us"])
    require(len(samples) == buddy.STEPS and np.all(samples > 0), "invalid timed replay")
    timings = buddy.stats(samples * 1000)
    print("PASS Buddy replay", n, "points,", buddy.STEPS, "steps,", timings, flush=True)
    return dict(**device, points=n, frames=data["frames"], links=data["edges"], inputs=inputs,
                validated_gpu=buddy.stats(times * 1000), gpu=timings, cpu_sha256=sha(cpu),
                history_sha256=sha(folder / "history.bin"), accuracy=accuracy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="run only the hand-built add_65 probe")
    parser.add_argument("--capture", type=Path, help="Buddy motion-contact capture directory")
    args = parser.parse_args()
    require(not (args.smoke and args.capture), "a replay needs the source compiler")
    work = Path(tempfile.mkdtemp(prefix="metal-", dir=Path(os.environ["XR_OUT_DIR"])))
    print("Metal results:", work, flush=True)
    report = dict(status="failed", toolchain=LOCK, flags=FLAGS, vectors_sha256=sha(VECTORS),
                  system=os.uname().release, target="macos-arm64", metal_validation=True)
    try:
        prepare(["msl"])
        report.update(sdk=apple("--show-sdk-version", capture=True).strip(),
                      metal=apple("metal", "--version", capture=True).strip())
        host = work / "compute"
        apple("clang", "-fobjc-arc", "-Wall", "-O2", "-framework", "Metal", "-framework",
              "Foundation", ROOT / "runtime/metal/compute.m", "-o", host)
        report["host_sha256"] = sha(host)
        vectors = json.loads(VECTORS.read_text())
        probe(work / "tripwire", "check", fixture(VECTORS))
        report["tripwires"] = "passed"
        report["probe"] = addition(host, work, vectors)
        if not args.smoke:
            tool = compiler("msl")
            report["compiler_sha256"] = sha(tool)
            report["rejected_integer"] = negative_cases(tool, work, (KERNELS / "add_wrap.blood").read_text())
            report["rejected_group"] = group.negative_cases(tool, work)
            report["integer"] = addition(host, work, vectors, tool)
            report["float"] = floating(host, work, vectors, tool)
            report["chain"] = chain(host, work, vectors, tool)
            report["workgroups"] = groups(host, work, tool)
            if args.capture:
                report["buddy"] = replay(host, work, tool, args.capture)
        report["status"] = "passed"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        save(work / "result.json", report)


if __name__ == "__main__":
    main()
