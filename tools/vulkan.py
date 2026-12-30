"""Run add_65 on the desktop RTX 4090, with no runtime shader translator."""
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from probe import BLOOD, LOCK, ROOT, check_toolchain, run, sha, verify_bundle
from verify import check_spv, fixture, require

BGPU = Path(os.environ["DRAWBLOOD_BGPU"])
BUNDLE = Path(os.environ.get("DRAWBLOOD_SPV", os.environ["XR_OUT_DIR"]))
VECTORS = ROOT / "tests/conformance/Blood-GPU-Test-Vectors.json"
OUT = Path(os.environ["XR_OUT_DIR"])


def stage(base):
    check_toolchain(["spv"])
    layout = fixture(VECTORS)
    manifest = json.loads((BUNDLE / "add_wrap.json").read_text())
    require(manifest["fixture"] == "add_65" and manifest["targets"] == ["spv"]
            and manifest["vectors_sha256"] == sha(VECTORS) and manifest["toolchain"] == LOCK,
            "stale Vulkan bundle")
    verify_bundle(BUNDLE, layout, [Path("add_wrap" + s) for s in (".spv", ".spvasm", ".reflect.json")])
    binary = base / "add_wrap.spv"
    shutil.copyfile(BUNDLE / binary.name, binary)
    require(sha(binary) == manifest["sha256"][binary.name], "SPIR-V changed during copy")
    run("spirv-val", "--target-env", "vulkan1.2", binary)
    reflection = json.loads(run("spirv-cross", binary, "--reflect", capture=True))
    check_spv(layout, reflection, run("spirv-dis", "--raw-id", binary, capture=True))
    stage_host(base)
    return layout


def stage_host(base):
    require(run("git", "rev-parse", "HEAD", cwd=BGPU, capture=True).strip() == LOCK["bnaga"]["commit"]
            and not run("git", "status", "--porcelain", "--ignored", "--", "pkg/bgpu-vk",
                        cwd=BGPU, capture=True), "unexpected bgpu-vk checkout")
    (base / "workspace.blood").write_text('Workspace { members: ["pkg/*"] }\n')
    shutil.copytree(BGPU / "pkg/bgpu-vk", base / "pkg/bgpu-vk", ignore=shutil.ignore_patterns("*tests.blood"))
    shutil.copytree(ROOT / "runtime/vulkan", base / "pkg/drawblood_vk")


def pack(base, layout, vectors, case):
    count = case["count"]
    require(0 <= count <= layout["capacity"] and case["groups_x"] == (count + 63) // 64,
            "invalid launch dimensions")
    inputs = max(count, 1)
    records = case["resources"]["sum"]["allocated_records"]
    require(records == max(1, case["groups_x"]) * 64 + 4
            and case["resources"]["sum"]["stride"] == 4, "guard allocation")
    passes = [{"entry": layout["entry"], "bindings": [b["name"] for b in layout["bindings"]]}]
    require(case["passes"] == (passes if count else []), "unexpected fixture pass")
    guard = struct.pack("<I", int(vectors["guard_u32_hex"], 16))
    require(guard == bytes.fromhex("efbeadde"), "unexpected guard word")
    upload = bytearray()
    offsets = []
    for binding in layout["bindings"]:
        upload.extend(guard * ((-len(upload) % 256) // 4))
        offsets.append(len(upload))
        data = case["resources"][binding["name"]]
        if binding["access"] == "write":
            upload.extend(guard * records)
            expected = base64.b64decode(data["expected_active"], validate=True)
            require(len(expected) == count * 4, "short expected output")
            reserve = ((layout["capacity"] + 63) // 64 * 64 + 4) * 4
        else:
            initial = base64.b64decode(data["initial"], validate=True)
            uniform = binding["access"] == "uniform"
            require(len(initial) == (16 if uniform else inputs * 4), "short input")
            if uniform:
                require(initial == struct.pack("<4I", count, 0, 0, 0), "invalid parameter block")
            upload.extend(initial)
            reserve = 16 if uniform else layout["capacity"] * 4
        upload.extend(guard * ((offsets[-1] + reserve - len(upload)) // 4))
    (base / "upload.bin").write_bytes(upload)
    reference = bytearray(upload)
    reference[offsets[2]:offsets[2]+len(expected)] = expected
    return offsets, reference


def mismatch(offsets, reference, observed, count, records):
    require(len(observed) == len(reference), "truncated or oversized readback")
    # Compare the complete allocation, including the alignment gaps.
    for pos in range(0, len(reference), 4):
        want, = struct.unpack_from("<I", reference, pos)
        got, = struct.unpack_from("<I", observed, pos)
        if want == got:
            continue
        slot = max(i for i, start in enumerate(offsets) if start <= pos)
        index = (pos - offsets[slot]) // 4
        name = ["a", "b", "sum", "params"][slot]
        if index >= [max(count, 1), max(count, 1), records, 4][slot]:
            name += " padding"
        return {"resource": name, "index": index, "byte_offset": pos,
                "expected": f"0x{want:08X}", "observed": f"0x{got:08X}"}
    return None


def pass_table(layout, passes):
    # Resource order defines allocation slices. Shader-local binding order
    # comes from each verified manifest and can differ between passes.
    resources = {b["name"]: i for i, b in enumerate(layout["bindings"])}
    require(len(resources) == len(layout["bindings"]) and passes, "duplicate resources or empty chain")
    initialized = {b["name"] for b in layout["bindings"] if b["access"] != "write"}
    rows = []
    for step, stage in enumerate(passes):
        entry = stage["entry"]
        require(re.fullmatch(r"[a-z][a-z0-9_]*", entry), "invalid entry")
        slots = []
        writes = []
        for n, binding in enumerate(stage["bindings"]):
            name = binding["name"]
            require(name in resources and binding["set"] == 0 and binding["binding"] == n, "missing binding")
            slot = resources[name]
            spec = layout["bindings"][slot]
            require(slot not in slots and binding["stride"] == spec["stride"], "alias or stale stride")
            slots.append(slot)
            access = binding["access"]
            if slot == len(resources) - 1:
                require(access == "uniform", "expected params")
            elif access == "atomic":
                require(layout.get("collective", {}).get("scope") == "device"
                        and len(passes) == 1 and slot == 1 and spec["access"] == "atomic",
                        "expected a single initialized atomic accumulator")
                writes.append(name)
            elif access == "write":
                feedback = layout.get("feedback") == name and step == len(passes) - 1
                require(name not in initialized or feedback, "resource already initialized")
                writes.append(name)
            else:
                require(access == "read" and name in initialized, "read before write")
        require(len(writes) == 1 and len(resources) - 1 in slots, "expected one output and params")
        initialized.update(writes)
        rows.append(f'Pass {{ entry: bgpu_vk.CStrPtr.of(c"{entry}"), words: read_shader("{entry}.spv")?, '
                    f'slots: {slots}, output: {resources[writes[0]]} }}')
    require(len(initialized) == len(resources), "unwritten output")
    return ",\n".join(rows)


def check_group_features(layout):
    # Vulkan 1.2 compute guarantees workgroup memory, control barriers
    # and 32-bit integer atomics. Physical limits are checked on the device.
    group = layout["collective"]
    local = group["local_counter"]
    tree = group["tree"]
    require(not (local and tree) and group["shared_bytes"] == (256 if tree else 4 if local else 0)
            and group["barriers"] == (7 if tree else 2 if local else 0), "unsupported shared layout")
    features = {"workgroup_memory", "workgroup_barrier"} if tree or local else set()
    if local:
        require(group["scope"] == "workgroup", "expected shared atomic counter")
        features.add("workgroup_atomic_add_u32")
    elif group["scope"] == "device":
        features.add("storage_atomic_add_u32")
    else:
        require(group["scope"] == "none" and tree, "unsupported atomic scope")
    require(set(layout["required_features"]) == features, "unsupported collective features")


def build_host(base, layout, offsets, length, passes=None, replays=1):
    strides = layout.get("strides", [4, 4, 4])
    require(len(offsets) == len(strides) + 1 == len(layout["bindings"]) and 1 <= replays <= 10000,
            "invalid binding or replay count")
    require(strides == [b["stride"] * b.get("elements", 1) for b in layout["bindings"][:-1]], "host stride mismatch")
    motion = layout.get("feedback") is not None
    group = layout.get("collective")
    graphics = layout.get("render")
    if graphics:
        require(not group and not motion and passes is None and replays == 1
                and layout["entry"] == "predict" and strides == [32, 32] and layout["dynamic"]
                and layout["capacity"] == 12 and offsets == [0, 512, 1024]
                and graphics["texture"] >= offsets[2] + 16
                and graphics["color"] == graphics["texture"] + 4 * graphics["side"] ** 2
                and graphics["depth"] == graphics["color"] + 4 * graphics["width"] * graphics["height"]
                and length == graphics["depth"] + 4 * graphics["width"] * graphics["height"],
                "invalid simulation or render layout")
    if group:
        check_group_features(layout)
        require(not motion and passes is None and strides == [4, 4] and layout["workgroup"] == [64, 1, 1]
                and layout["bindings"][1]["access"] == ("atomic" if group["scope"] == "device" else "write"),
                "invalid collective layout")
    if motion:
        require([s["entry"] for s in passes] == ["buddy_predict", "buddy_gather", "buddy_seat", "buddy_velocity"]
                and layout["feedback"] == "state" and offsets[0] == 0 and strides == [32, 16, 56, 32, 32, 32]
                and layout["capacity"] <= 65536 and not layout["dynamic"], "invalid Buddy bindings")
    table = pass_table(layout, [layout] if passes is None else passes)
    sizes = [layout["capacity"] * stride for stride in strides] + [16]
    for offset, size, end in zip(offsets, sizes, offsets[1:] + [length]):
        require(0 <= offset < offset + size <= end, "short or overlapping binding")
    (base / "pkg/drawblood_vk/layout.blood").write_text(
        f"namespace drawblood_vk\nconst OFFSETS: [u64; {len(offsets)}] = {offsets}\n"
        f"const STRIDES: [u64; {len(strides)}] = {strides}\nconst UNIFORM: u32 = {len(strides)}\n"
        f"const REPLAYS: u32 = {replays}\n"
        f"const MOTION: bool = {str(motion).lower()}\n"
        f"const PROFILE: bool = {str(motion or bool(group)).lower()}\n"
        f"const GRAPHICS: bool = {str(bool(graphics)).lower()}\n"
        + "".join(f"const DRAW_{key.upper()}: {ty} = {(graphics or {}).get(key, 1)}\n"
                  for key, ty in (("width", "u32"), ("height", "u32"), ("side", "u32"),
                                  ("texture", "u64"), ("color", "u64"), ("depth", "u64"))) +
        f"const COLLECTIVE: bool = {str(bool(group)).lower()}\n"
        f"const SHARED_BYTES: u32 = {group['shared_bytes'] if group else 0}\n"
        f"const ACCUMULATE: bool = {str(bool(group and group['scope'] == 'device')).lower()}\n"
        "fn load_passes() -> Vec<Pass> needs { std.sys.Fs } fails { Unavailable, std.sys.IoError } {\n"
        f"    [{table}]\n}}\n"
        f"const TOTAL_BYTES: u64 = {length}\nconst CAPACITY: u64 = {layout['capacity']}\n"
        f"const DYNAMIC: bool = {str(layout.get('dynamic', False)).lower()}\n")
    exe = base / "drawblood_vk.exe"
    run(BLOOD, "build", "drawblood_vk.main", "--offline", "--no-color",
        "--db", base / "db", "-o", exe, cwd=base)
    return exe


def dispatch(base, exe, report, offsets, case):
    if "passes" in report:
        report["shader_sha256"] = {name: sha(base / (name + ".spv")) for name in report["passes"]}
    else:
        report["shader_sha256"] = sha(base / (report["pass"] + ".spv"))
    report.update(offsets=offsets, workgroup=[64, 1, 1],
                  groups=[case["groups_x"], 1, 1])
    if "collective" not in report and "render" not in report:
        report["vectors_sha256"] = sha(VECTORS)
    (base / "vk_layer_settings.txt").write_text(
        "khronos_validation.validate_sync = true\n"
        "khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG\n"
        "khronos_validation.log_filename = validation.log\n"
        "khronos_validation.report_flags = error,warn,info\n")
    process = subprocess.run(["scanopy", "run", "--", exe], cwd=base, text=True,
                             capture_output=True, timeout=45, errors="replace",
                             env={**os.environ, "VK_LAYER_SETTINGS_PATH": str(base)})
    (base / "runner.log").write_text(process.stdout + process.stderr, encoding="utf8")
    if process.returncode:
        print(process.stdout, process.stderr, file=sys.stderr)
        if "Unavailable: RTX 4090 with Vulkan 1.2 compute" in process.stderr:
            report["status"] = "skipped"
    process.check_returncode()
    require(f"GROUPS|{case['groups_x']}" in process.stderr.splitlines(), "wrong dispatch count")
    device, = [line for line in process.stderr.splitlines() if line.startswith("DEVICE|")]
    _, name, vendor, model, driver, api, family = device.split("|")
    require((int(vendor), int(model)) == (0x10DE, 0x2684), "wrong physical device")
    version = int(api)
    report["device"] = dict(name=name, vendor_id=hex(int(vendor)), device_id=hex(int(model)),
                            driver=driver, queue_family=int(family),
                            api=f"{version >> 22}.{version >> 12 & 1023}.{version & 4095}")
    log = (base / "validation.log").read_text(errors="replace")
    sync = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT" in log
    issues = re.findall(r"^Validation (?!Information:).*", log, re.MULTILINE)
    report["validation"] = {"synchronization": sync, "issues": issues}
    require("Khronos Validation Layer Active" in log and sync and "Current Disables: None" in log,
            "missing full Khronos and synchronization validation")
    require(not issues, f"validation reported {issues}")
    return (base / "readback.bin").read_bytes()


def run_case(base, exe, report, offsets, reference, case):
    count = case["count"]
    records = case["resources"]["sum"]["allocated_records"]
    observed = dispatch(base, exe, report, offsets, case)
    name = report["device"]["name"]
    report["mismatch"] = mismatch(offsets, reference, observed, count, records)
    require(report["mismatch"] is None, f"GPU mismatch: {report['mismatch']}")
    # Mutate a copy after readback. The last guard is followed by alignment padding.
    damaged = bytearray(observed)
    damaged[offsets[2] + (records - 1) * 4] ^= 1
    failure = mismatch(offsets, reference, damaged, count, records)
    require(failure and failure["resource"] == "sum" and failure["index"] == records - 1,
            "missed last-guard corruption")
    active = struct.unpack_from(f"<{count}I", observed, offsets[2])
    report.update(active_words=len(active), guard_words=records-count, immutable_bytes=max(1, count)*8+16,
                  bytes_compared=len(observed), first=active[0] if count else None, last=active[-1] if count else None,
                  last_guard_negative_test="passed", readback_sha256=sha(base / "readback.bin"))
    report["status"] = "passed"
    print(f"PASS: {case['id']} on {name}, {count} active, {records-count} guards, inputs unchanged")


def execute(base, report):
    layout = stage(base)
    vectors = json.loads(VECTORS.read_text())
    case, = [c for c in vectors["cases"] if c["id"] == "add_65"]
    offsets, reference = pack(base, layout, vectors, case)
    exe = build_host(base, layout, offsets, len(reference))
    run_case(base, exe, report, offsets, reference, case)
    for file in ("drawblood_vk.exe", "add_wrap.spv", "upload.bin", "readback.bin", "vk_layer_settings.txt"):
        shutil.copyfile(base / file, OUT / file)
    shutil.copyfile(BGPU / "LICENSE", OUT / "bgpu-LICENSE.txt")


def main():
    base = Path(tempfile.mkdtemp(dir=os.environ["XR_BUILD_DIR"]))
    print(f"Vulkan work directory: {base}", flush=True)
    report = {"case": "add_65", "pass": "add_wrap", "backend": "vulkan", "status": "failed",
              "utc": datetime.now(timezone.utc).isoformat(), "work": str(base), "toolchain": LOCK}
    try:
        execute(base, report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        for file in ("runner.log", "validation.log"):
            if (base / file).exists():
                shutil.copyfile(base / file, OUT / file)
        result = OUT / "add_65.json"
        result.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Result: {result}")


if __name__ == "__main__":
    main()
