"""Compile one checked kernel, then compare the Vulkan and CPU backends."""
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from frontend import BUILD, compiler
from probe import BLOOD, LOCK, ROOT, run, sha, verify_bundle
from verify import check_graphics, check_spv, fixture, require
from vulkan import OUT, VECTORS, stage_host, build_host, pack, run_case

DEFAULT = ROOT / "kernels/add_wrap.blood"


def compile_kernel(tool, base, source, layout, opcode):
    base.mkdir()
    kernel = base / "kernel.blood"
    kernel.write_bytes(source)
    (base / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [] }\n')
    # The stock driver runs the full ownership checks on the very same file.
    run(BLOOD, "check", "--offline", "--no-color", "--db", base.parent / (base.name + "-db"), cwd=base)
    if "stage" in layout:
        command = "gpu-" + layout["stage"]
    elif "collective" in layout:
        command = "gpu-group"
    else:
        command = "gpu-float" if layout["math"] == "strict-f32" else "gpu"
    run(tool, command, cwd=base)
    require(kernel.read_bytes() == source, "kernel changed while compiling")
    spv = base / (layout["entry"] + ".spv")
    asm = spv.with_suffix(".spvasm")
    reflect = spv.with_suffix(".reflect.json")
    run("spirv-val", "--target-env", "vulkan1.2", spv)
    run("spirv-dis", "--raw-id", spv, "-o", asm)
    run("spirv-cross", spv, "--reflect", "--output", reflect)
    reflection = json.loads(reflect.read_text())
    if "stage" in layout:
        check_graphics(layout, reflection, asm.read_text())
    else:
        check_spv(layout, reflection, asm.read_text(), opcode)
    files = [spv, asm, reflect, kernel]
    manifest = {**layout, "toolchain": LOCK, "compiler_sha256": sha(tool),
                "sha256": {file.name: sha(file) for file in files}}
    spv.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_bundle(base, layout, files)
    return manifest


def cpu_host(base, source, offsets):
    base.mkdir()
    (base / "package.blood").write_text('Package { name: "kernels", src: ".", caps: [.Fs] }\n')
    (base / "kernel.blood").write_bytes(source)
    shutil.copyfile(ROOT / "tests/conformance/cpu.blood", base / "cpu.blood")
    (base / "layout.blood").write_text(f"namespace kernels\nconst OFFSETS: [u64; 4] = {offsets}\n")
    exe = base / "cpu.exe"
    run(BLOOD, "build", "kernels.main", "--offline", "--no-color", "--db", base.parent / (base.name + "-db"),
        "-o", exe, cwd=base)
    return exe


def exercise(base, tool, source, vectors, cases, layout, host, offsets, length, opcode, golden):
    manifest = compile_kernel(tool, base, source, layout, opcode)
    cpu = cpu_host(base.parent / (base.name + "-cpu"), source, offsets)
    results = []
    for case in cases:
        folder = base / case["id"]
        folder.mkdir()
        report = {"case": case["id"], "pass": layout["entry"], "status": "failed", "backend": "vulkan"}
        try:
            starts, expected = pack(folder, layout, vectors, case)
            require(starts == offsets and len(expected) == length, "host packing mismatch")
            run(cpu, cwd=folder)
            values = (folder / "cpu.bin").read_bytes()
            start = offsets[2]
            require(len(values) == case["count"] * 4, "bad CPU output length")
            if golden:
                require(expected[start:start+len(values)] == values, "native Blood disagrees with test vectors")
            expected[start:start+len(values)] = values
            report["oracle"] = "Blood CPU + fixture" if golden else "Blood CPU"
            binary = folder / "add_wrap.spv"
            shutil.copyfile(base / binary.name, binary)
            require(sha(binary) == manifest["sha256"][binary.name], "stale SPIR-V")
            run_case(folder, host, report, offsets, expected, case)
        except Exception as exc:
            report["error"] = str(exc)
            raise
        finally:
            (folder / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        results.append(report)
    return results


def negative_cases(tool, base, text):
    cases = [
        (text.replace("i < count", "i <= count"), "expected id < count"),
        (text.replace("a[i]", "a[count]"), "index must be"),
        (text.replace("@overflow(wrap)", "@overflow(trap)"), "explicit @overflow"),
        (text.replace("a[i] + b[i]", "a[i] / b[i]"), "unsupported u32 operation"),
        (text.replace("workgroup: 64", "workgroup: 32"), "expected /// @gpu"),
    ]
    diagnostics = []
    for i, (source, why) in enumerate(cases):
        work = base / f"invalid-{i}"
        work.mkdir()
        (work / "kernel.blood").write_text(source, encoding="utf8")
        result = subprocess.run(["scanopy", "run", "--", tool, "gpu"], cwd=work, capture_output=True, text=True)
        require(result.returncode and why in result.stderr and not (work / "add_wrap.spv").exists(),
                f"expected refusal {why}, got {result.stderr}")
        diagnostics.append(result.stderr.strip())
        (work / "diagnostic.txt").write_text(result.stderr)
    return diagnostics


def main():
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Phase 2 work: {work}", flush=True)
    custom = len(sys.argv) > 1
    source = (Path(sys.argv[1]) if custom else DEFAULT).read_bytes()
    tool = compiler()
    vectors = json.loads(VECTORS.read_text())
    cases = [c for c in vectors["cases"] if c["id"].startswith("add_")]
    require([c["count"] for c in cases] == [0, 1, 63, 64, 65, 257], "incomplete addition suite")
    layout = fixture(VECTORS)
    layout.update(capacity=257, dynamic=True)
    for binding in layout["bindings"][:3]:
        binding["bytes"] = None
        binding["range"] = "count * 4"
    stage_host(work)
    offsets, example = pack(work, layout, vectors, cases[-1])
    host = build_host(work, layout, offsets, len(example))
    dest = OUT / ("custom" if custom else "addition")
    result = {"source": str(DEFAULT if not custom else Path(sys.argv[1]).resolve()), "work": str(work),
              "utc": datetime.now(timezone.utc).isoformat(), "compiler_sha256": sha(tool),
              "host_sha256": sha(host), "toolchain": LOCK}
    result["cases"] = exercise(work / "kernel", tool, source, vectors, cases, layout, host, offsets,
                               len(example), None if custom else "OpIAdd", not custom)
    if not custom:
        result["negative_cases"] = negative_cases(tool, work, source.decode("utf8"))
        modified = source.replace(b"a[i] + b[i]", b"b[i] - a[i]")
        changed, = exercise(work / "changed", tool, modified, vectors, [cases[4]], layout, host,
                            offsets, len(example), "OpISub", False)
        original = result["cases"][4]
        require(changed["shader_sha256"] != original["shader_sha256"] and
                changed["readback_sha256"] != original["readback_sha256"], "source edit had no effect")
        result["changed_operation"] = changed
    result["status"] = "passed"
    shutil.copytree(work / "kernel", dest, dirs_exist_ok=True)
    if not custom:
        shutil.copytree(work / "changed", dest / "changed", dirs_exist_ok=True)
    (dest / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {dest / 'results.json'}")


if __name__ == "__main__":
    main()
