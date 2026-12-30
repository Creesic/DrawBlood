"""Phase 4: replay two checked kernels sharing one device-side intermediate."""
import base64
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from compile_gpu import compile_kernel
from frontend import BUILD, compiler
from probe import BLOOD, ROOT, rejected, run, sha, verify_bundle
from verify import require
from vulkan import OUT, VECTORS, build_host, dispatch, pass_table, stage_host

NAMES = ["a", "b", "sum", "ring", "params"]
GUARD = bytes.fromhex("efbeadde")


def prepare_chain(vectors, case):
    count = case["count"]
    require(count == 129 and case["groups_x"] == 3 and vectors["workgroup"] == [64, 1, 1],
            "wrong launch geometry")
    require(case["passes"] == [{"entry": "add_wrap", "bindings": ["a", "b", "sum", "params"]},
                               {"entry": "ring_sum", "bindings": ["sum", "ring", "params"]}],
            "unexpected chain")
    require(int(vectors["guard_u32_hex"], 16) == 0xdeadbeef, "guard value")
    upload = bytearray()
    expected = bytearray()
    resources = []
    for index, name in enumerate(NAMES):
        data = case["resources"][name]
        padding = GUARD * ((-len(upload) % 256) // 4)
        upload.extend(padding)
        expected.extend(padding)
        access = ("read", "read", "write", "write", "uniform")[index]
        size = 16 if name == "params" else 4 * count
        resources.append(dict(name=name, binding=index, set=0, access=access,
                              offset=len(upload), bytes=size, stride=16 if name == "params" else 4))
        if access == "write":
            require(data["allocated_records"] == 196 and data["stride"] == 4, "invalid output layout")
            active = base64.b64decode(data["expected_active"], validate=True)
            require(len(active) == size, "short reference")
            upload.extend(GUARD * 196)
            expected.extend(active + GUARD * (196 - count))
        else:
            initial = base64.b64decode(data["initial"], validate=True)
            require(len(initial) == size, "short input")
            if name == "params":
                require(initial == struct.pack("<4I", count, 0, 0, 0), "invalid params")
            upload.extend(initial)
            expected.extend(initial)
    layout = dict(capacity=count, dynamic=False, bindings=resources, strides=[4]*4)
    passes = []
    for stage in case["passes"]:
        entry = stage["entry"]
        modes = vectors["entries"][entry]["bindings"]
        bindings = [dict(resources[NAMES.index(name)], access=mode, binding=i)
                    for i, (name, mode) in enumerate(zip(stage["bindings"], modes, strict=True))]
        passes.append(dict(entry=entry, bindings=bindings, capacity=count, dynamic=True,
                           workgroup=vectors["workgroup"], math="u32-mod-2^32",
                           params_offsets=dict(count=0, dt=4, pad0=8, pad1=12)))
    return layout, passes, upload, expected


def negative_controls(work, tool, layout, passes):
    rejected(pass_table, layout, list(reversed(passes)))
    rejected(pass_table, layout, passes[:1])
    for key, value in [("stride", 8), ("name", "ring"), ("binding", 9)]:
        wrong = deepcopy(passes)
        wrong[1]["bindings"][0][key] = value
        rejected(pass_table, layout, wrong)
    invalid = work / "invalid"
    invalid.mkdir()
    source = (ROOT / "kernels/ring_sum.blood").read_bytes().replace(b"1u32", b"2u32")
    (invalid / "kernel.blood").write_bytes(source)
    proc = subprocess.run(["scanopy", "run", "--", tool, "gpu"], cwd=invalid,
                          capture_output=True, text=True, timeout=30)
    require(proc.returncode == 1 and "index must be" in proc.stderr and not list(invalid.glob("*.spv")),
            f"expected rejection of unproven index, got {proc.stderr}")


def cpu_reference(work, passes, offsets):
    base = work / "cpu"
    base.mkdir()
    for stage in passes:
        entry = stage["entry"]
        shutil.copyfile(work / entry / "kernel.blood", base / (entry + ".blood"))
    (base / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [.Fs] }\n')
    (base / "layout.blood").write_text(f"namespace kernels\nconst OFFSETS: [u64; 5] = {offsets}\n")
    shutil.copyfile(ROOT / "tests/conformance/chain_cpu.blood", base / "cpu.blood")
    exe = base / "cpu.exe"
    run(BLOOD, "build", "kernels.main", "--offline", "--no-color", "--db", work / "cpu-db",
        "-o", exe, cwd=base)
    return exe


def compare(actual, expected):
    require(len(actual) == len(expected), "readback size")
    if actual != expected:
        pos = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        raise ValueError(f"chain mismatch at byte {pos}: got {actual[pos]}, expected {expected[pos]}")


def main(replays):
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Phase 4 work: {work}", flush=True)
    tool = compiler()
    vectors = json.loads(VECTORS.read_text())
    case, = [c for c in vectors["cases"] if c["id"] == "two_pass_129"]
    layout, passes, upload, expected = prepare_chain(vectors, case)
    offsets = [b["offset"] for b in layout["bindings"]]
    negative_controls(work, tool, layout, passes)
    report = dict(case=case["id"], passes=[p["entry"] for p in passes], backend="vulkan",
                  compiler_sha256=sha(tool), work=str(work), utc=datetime.now(timezone.utc).isoformat())
    session = work / "session"
    session.mkdir()
    for stage in passes:
        entry = stage["entry"]
        source = (ROOT / "kernels" / (entry + ".blood")).read_bytes()
        manifest = compile_kernel(tool, work / entry, source, stage, "OpIAdd" if entry == "add_wrap" else None)
        shader = session / (entry + ".spv")
        shutil.copyfile(work / entry / shader.name, shader)
        require(sha(shader) == manifest["sha256"][shader.name], "shader copy mismatch")
    stage_host(work)
    host = build_host(work, layout, offsets, len(upload), passes, replays)
    cpu = cpu_reference(work, passes, offsets)
    (session / "upload.bin").write_bytes(upload)
    run(cpu, cwd=session)
    size = case["count"] * 4
    compare((session / "cpu.bin").read_bytes(), b"".join(expected[o:o+size] for o in offsets[2:4]))
    for stage in passes:
        base = work / stage["entry"]
        shader = session / (stage["entry"] + ".spv")
        verify_bundle(base, stage, [shader, shader.with_suffix(".spvasm"),
                                    shader.with_suffix(".reflect.json"), Path("kernel.blood")])
        require(sha(shader) == sha(base / shader.name), "stale shader")
    actual = dispatch(session, host, report, offsets, case)
    trace = [line for line in (session / "runner.log").read_text().splitlines()
             if line.startswith(("DISPATCH|", "DEPENDENCY|", "REPLAYS|", "READBACK|"))]
    require(trace == ["DISPATCH|0|3", f"DEPENDENCY|0|1|2|{size}", "DISPATCH|1|3",
                      f"REPLAYS|{replays}", f"READBACK|{len(upload)}"], f"unexpected command trace {trace}")
    compare(actual, expected)
    for offset in offsets[2:4]:
        damaged = bytearray(actual)
        damaged[offset + 196*4 - 1] ^= 1
        rejected(compare, damaged, expected)
    ring = struct.unpack_from("<129I", actual, offsets[3])
    report.update(status="passed", trace=trace, replays=replays, dispatches=2*replays,
                  oracle="Blood CPU + fixture", bytes_compared=len(actual), guards_per_output=67,
                  readback_sha256=sha(session / "readback.bin"), host_sha256=sha(host),
                  ring_boundaries={str(i): ring[i] for i in (63, 127, 128)},
                  negative_controls=["read before write", "missing pass", "stale stride",
                                     "alias", "missing slot", "unproven index", "both last guards"])
    dest = OUT / "chain"
    for name in report["passes"] + ["session"]:
        shutil.copytree(work / name, dest / name, dirs_exist_ok=True)
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: two_pass_129 on {report['device']['name']}, {replays} replays, one final readback")
    print(f"Results: {dest / 'results.json'}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
