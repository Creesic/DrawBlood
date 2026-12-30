"""Phase 3: checked Blood SIMD, particle records and strict float arithmetic."""
import base64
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
from probe import command, BLOOD, LOCK, ROOT, rejected, run, sha, verify_bundle
from verify import check_spv, require
from vulkan import OUT, VECTORS, build_host, dispatch, stage_host

KERNELS = ROOT / "kernels"
GUARD = bytes.fromhex("efbeadde")


def pack_float(vectors, case):
    invocation, = case["passes"]
    entry = invocation["entry"]
    src, dst, params = invocation["bindings"]
    access = vectors["entries"][entry]["bindings"]
    particle = entry == "predict"
    types = ["Particle", "Particle"] if particle else ["vec4", "float"]
    strides = [32, 32] if particle else [16, 4]
    count = case["count"]
    records = case["resources"][dst]["allocated_records"]
    require(entry in ("predict", "separate_rounding") and access == ["read", "write", "uniform"]
            and params == "params" and len(set(invocation["bindings"])) == 3, "invalid bindings")
    require(count == (5 if particle else 1) and case["groups_x"] == 1
            and vectors["workgroup"] == [64, 1, 1], "unexpected workgroup or count")
    require(records == 68 and case["resources"][dst]["stride"] == strides[1]
            and int(vectors["guard_u32_hex"], 16) == 0xdeadbeef, "invalid guards")
    data = case["resources"]
    raw = base64.b64decode(data[src]["initial"], validate=True)
    uniforms = base64.b64decode(data[params]["initial"], validate=True)
    expected = base64.b64decode(data[dst]["expected_active"], validate=True)
    require(len(raw) == count * strides[0] and len(expected) == count * strides[1], "short fixture")
    require(uniforms == struct.pack("<IfII", count, .25 if particle else 0, 0, 0), "wrong uniforms")
    upload = bytearray(raw)
    upload.extend(GUARD * ((-len(upload) % 256) // 4))
    offsets = [0, len(upload)]
    upload.extend(GUARD * (records * strides[1] // 4))
    upload.extend(GUARD * ((-len(upload) % 256) // 4))
    offsets.append(len(upload))
    upload.extend(uniforms)
    layout = dict(entry=entry, capacity=count, workgroup=vectors["workgroup"], math="strict-f32",
                  params_offsets=dict(count=0, dt=4, pad0=8, pad1=12), strides=strides, dynamic=True,
                  bindings=[dict(name=name, set=0, binding=i, access=access[i], offset=offsets[i],
                                 type=types[i] if i < 2 else "Params", stride=strides[i] if i < 2 else 16,
                                 bytes=strides[i]*count if i < 2 else 16)
                            for i, name in enumerate(invocation["bindings"])])
    return layout, offsets, upload, expected


def cpu_runner(base, sources, predict):
    base.mkdir()
    (base / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [.Fs] }\n')
    (base / "layout.blood").write_text(f"namespace kernels\nconst PREDICT: bool = {str(predict).lower()}\n")
    for name, source in sources.items():
        (base / (name + ".blood")).write_bytes(source)
    shutil.copyfile(ROOT / "tests/conformance/float_cpu.blood", base / "cpu.blood")
    exe = base / "cpu.exe"
    run(BLOOD, "build", "kernels.main", "--offline", "--no-color", "--db",
        base.parent / (base.name + "-db"), "-o", exe, cwd=base)
    return exe


def compare(actual, expected, offset, size, rounding):
    require(len(actual) == len(expected), "readback size")
    if rounding and actual[offset:offset+4] == struct.pack("<I", 0x80000000):
        actual = bytearray(actual)
        actual[offset:offset+4] = bytes(4)
    if actual != expected:
        i = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        region = "output" if offset <= i < offset+size else "input, guard or padding"
        raise ValueError(f"{region} mismatch at byte {i}")


def exercise(work, tool, sources, vectors, case, changed=False, custom=False):
    layout, offsets, upload, golden = pack_float(vectors, case)
    entry = layout["entry"]
    tag = "changed" if changed else entry
    base = work / tag
    opcode = None if custom else ("OpFSub" if changed else "OpFAdd")
    manifest = compile_kernel(tool, base, sources[entry], layout, opcode)
    shader = base / (entry + ".spv")
    asm = shader.with_suffix(".spvasm").read_text()
    reflection = json.loads(shader.with_suffix(".reflect.json").read_text())
    rejected(check_spv, layout, reflection, asm.replace("NoContraction", "RelaxedPrecision", 1), opcode)
    rejected(check_spv, layout, {**reflection, "ssbos": reflection["ssbos"][:-1]}, asm, opcode)
    short = json.loads(json.dumps(case))
    short["resources"][layout["bindings"][0]["name"]]["initial"] = ""
    rejected(pack_float, vectors, short)
    stale = json.loads(json.dumps(layout))
    stale["bindings"][1]["stride"] *= 2
    files = [Path(name) for name in manifest["sha256"]]
    rejected(verify_bundle, base, stale, files)
    host_dir = work / (tag + "-vk")
    host_dir.mkdir()
    stage_host(host_dir)
    rejected(build_host, host_dir, layout, [0, 0, offsets[2]], len(upload))
    host = build_host(host_dir, layout, offsets, len(upload))
    cpu = cpu_runner(work / (tag + "-cpu"), sources, entry == "predict")
    (base / "upload.bin").write_bytes(upload)
    run(cpu, cwd=base)
    native = (base / "cpu.bin").read_bytes()
    rounding = entry == "separate_rounding" and not custom
    require(len(native) == len(golden), "bad CPU output length")
    if changed:
        require(native != golden, "helper change did not affect CPU result")
    elif not custom:
        compare(native, golden, 0, len(golden), rounding)
    expected = bytearray(upload)
    start = offsets[1]
    expected[start:start+len(native)] = native
    verify_bundle(base, layout, files)
    report = {"case": case["id"], "pass": entry, "backend": "vulkan", "status": "failed"}
    observed = dispatch(base, host, report, offsets, case)
    compare(observed, expected, start, len(native), rounding)
    corrupted = bytearray(observed)
    corrupted[start + 68 * layout["strides"][1] - 1] ^= 1
    rejected(compare, corrupted, expected, start, len(native), rounding)
    if rounding:
        report["zero_bits"] = observed[start:start+4].hex()
        rejected(compare, struct.pack("<f", -2**-46), golden, 0, 4, True)
    report.update(status="passed", readback_sha256=sha(base / "readback.bin"), host_sha256=sha(host),
                  oracle="Blood CPU" if changed or custom else "Blood CPU + fixture", bytes_compared=len(observed),
                  guard_records=68-case["count"], no_contraction=asm.count("NoContraction"),
                  negative_controls=["missing NoContraction", "missing slot", "short input",
                                     "stale stride", "overlap", "last guard"])
    (base / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {tag} on {report['device']['name']}, {report['guard_records']} guard records", flush=True)
    return report


def negative_cases(work, tool, sources):
    diagnostics = []
    for name, old, new, span, reason in [
        ("predict", b"i < count", b"i <= count", b"i <= count", "expected id < count"),
        ("predict", b"state[i], dt", b"state[count], dt", b"state[count]", "index must be"),
        ("predict", b"lane(q, 2u64)", b"lane(q, 4u64)", b"4u64", "advance: lane out of range"),
        ("predict", b"p + v *", b"advance(p, v, dt) + v *", b"advance(p, v, dt)", "recursive"),
        ("separate_rounding", b"a * b + c", b"a * b % c", b"a * b % c", "unsupported floating"),
        ("separate_rounding", b"-> f32 {", b"-> f32 needs { std.sys.Stdio } { std.sys.Stdio.eprintln(\"host\")",
         b"fn multiply_add", "pure function"),
    ]:
        base = work / f"negative-{len(diagnostics)}"
        base.mkdir()
        source = sources[name].replace(old, new)
        (base / "kernel.blood").write_bytes(source)
        proc = subprocess.run(command(tool, "gpu-float"), cwd=base,
                              capture_output=True, text=True, timeout=30)
        at = source.index(span)
        require(proc.returncode == 1 and reason in proc.stderr and f"byte {at}:" in proc.stderr
                and not any(base.glob("*.spv")) and not any(base.glob("*.metal")), f"expected {reason} at {at}, got {proc.stderr}")
        diagnostics.append(proc.stderr.strip())
    return diagnostics


def main():
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Phase 3 work: {work}", flush=True)
    tool = compiler()
    vectors = json.loads(VECTORS.read_text())
    cases = {c["id"]: c for c in vectors["cases"]}
    sources = {key: (KERNELS / (key + ".blood")).read_bytes() for key in ("predict", "separate_rounding")}
    if len(sys.argv) > 1:
        entry, source = sys.argv[1:]
        key = {"predict": "predict_5", "separate_rounding": "separate_rounding_1"}[entry]
        sources[entry] = Path(source).read_bytes()
        exercise(work, tool, sources, vectors, cases[key], custom=True)
        dest = OUT / "float-custom" / entry
        shutil.copytree(work / entry, dest, dirs_exist_ok=True)
        print(f"PASS: {dest / 'result.json'}")
        return
    results = [exercise(work, tool, sources, vectors, cases[key])
               for key in ("predict_5", "separate_rounding_1")]
    diagnostics = negative_cases(work, tool, sources)
    sources["predict"] = sources["predict"].replace(b"p + v *", b"p - v *")
    changed = exercise(work, tool, sources, vectors, cases["predict_5"], changed=True)
    require(all(changed[k] != results[0][k] for k in ("shader_sha256", "readback_sha256")),
            "helper edit had no effect")
    report = dict(status="passed", cases=results, negative_cases=diagnostics, changed_helper=changed,
                  compiler_sha256=sha(tool), toolchain=LOCK, work=str(work), utc=datetime.now(timezone.utc).isoformat())
    dest = OUT / "float"
    for tag in ("predict", "separate_rounding", "changed"):
        shutil.copytree(work / tag, dest / tag, dirs_exist_ok=True)
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {dest / 'results.json'}")


if __name__ == "__main__":
    main()
