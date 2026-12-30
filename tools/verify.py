"""Independent ABI, control-flow and arithmetic checks for DrawBlood kernels."""
import base64
import json
import re
import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixture(path):
    vectors = json.loads(path.read_text())
    case, = [item for item in vectors["cases"] if item["id"] == "add_65"]
    resources = case["resources"]
    invocation, = case["passes"]
    names = invocation["bindings"]
    access = vectors["entries"][invocation["entry"]]["bindings"]
    require(invocation["entry"] == "add_wrap" and names == ["a", "b", "sum", "params"]
            and access == ["read", "read", "write", "uniform"], "fixture bindings")
    require(case["count"] == 65 and vectors["workgroup"] == [64, 1, 1]
            and case["groups_x"] == 2, "fixture dimensions")

    def initial(name):
        return base64.b64decode(resources[name]["initial"], validate=True)

    require(initial("params") == struct.pack("<IfII", 65, 0, 0, 0), "fixture parameters")
    a, b = (struct.unpack("<65I", initial(name)) for name in names[:2])
    expected = base64.b64decode(resources["sum"]["expected_active"], validate=True)
    reference = [(x + y) & 0xffffffff for x, y in zip(a, b)]
    require(reference[0] == 4 and reference[-1] == 3460
            and struct.pack("<65I", *reference) == expected, "CPU wrapping-add oracle")
    require(resources["sum"]["stride"] == 4 and resources["sum"]["allocated_records"] == 132,
            "guard allocation")
    return {
        "entry": invocation["entry"], "workgroup": vectors["workgroup"],
        "capacity": case["count"], "required_features": [], "math": "u32-mod-2^32",
        "bindings": [
            {"name": name, "set": 0, "binding": i, "metal_buffer": i, "access": access[i],
             "offset": 0, "bytes": 260 if i < 3 else 16, "stride": 4 if i < 3 else 16}
            for i, name in enumerate(names)
        ],
        "params_offsets": {"count": 0, "dt": 4, "pad0": 8, "pad1": 12},
    }


def check_spv(layout, reflection, asm, opcode="OpIAdd"):
    entry, = reflection["entryPoints"]
    require(entry["name"] == layout["entry"] and entry["mode"] == "comp"
            and entry["workgroup_size"] == layout["workgroup"]
            and not any(entry["workgroup_size_is_spec_constant_id"]), "compute entry")
    slots = len(layout["bindings"])
    require(len(reflection["ssbos"]) == slots - 1 and len(reflection["ubos"]) == 1
            and asm.count(" DescriptorSet ") == slots, "descriptor count")
    buffers = sorted(reflection["ssbos"], key=lambda b: b["binding"]) + reflection["ubos"]
    for item, spec in zip(buffers, layout["bindings"], strict=True):
        runtime = layout.get("dynamic", False) and spec["access"] != "uniform"
        require((item["set"], item["binding"], item["block_size"]) ==
                (spec["set"], spec["binding"], 0 if runtime else spec["bytes"]), "Vulkan binding mismatch")
        member, = reflection["types"][item["type"]]["members"]
        require(member["offset"] == 0, "block offset")
        if spec["access"] == "uniform":
            fields = reflection["types"][member["type"]]["members"]
            require([f["offset"] for f in fields] == list(layout["params_offsets"].values())
                    and [f["type"] for f in fields] == ["uint", "float", "uint", "uint"], "Params")
        else:
            if spec.get("type") == "Particle":
                fields = reflection["types"][member["type"]]["members"]
                require([(v["offset"], v["type"]) for v in fields] == [(0, "vec4"), (16, "vec4")],
                        "Particle field layout")
            else:
                require(member["type"] == spec.get("type", "uint"), "storage element type")
            require(member["array"] == [0 if runtime else layout["capacity"]]
                    and member["array_stride"] == spec["stride"]
                    and item.get("readonly", False) == (spec["access"] == "read"), "storage ABI")
    require(re.findall(r"OpCapability (\w+)", asm) == ["Shader"]
            and "BuiltIn GlobalInvocationId" in asm and "; Version: 1.5" in asm, "SPIR-V profile")
    # Count and gid must be the only loads before the unsigned branch.
    before, after = asm.split("OpBranchConditional")
    condition, active, merge = after.splitlines()[0].split()
    require(f"{condition} = OpULessThan" in before and f"OpSelectionMerge {merge} None" in before
            and before.count("OpLoad") == 2, "unguarded input load or wrong condition")
    body, _ = after.split(f"{merge} = OpLabel")
    loads = body.count("OpLoad")
    if layout["entry"] == "ring_sum":
        require(loads == 2 and body.count("OpIAdd") == 2 and body.count("OpIEqual") == 1
                and body.count("OpSelect ") == 1, "expected guarded ring successor and wrapping sum")
        valid_loads = True
    elif layout.get("math") == "strict-f32":
        arithmetic = re.findall(r"(%\d+) = (OpF(?:Add|Sub|Mul|Div)) (%\d+)", body)
        precise = set(re.findall(r"OpDecorate (%\d+) NoContraction", asm))
        require((arithmetic or layout["entry"] == "buddy_seat" and "OpFOrdLessThan" in body)
                and all(result in precise for result, _, _ in arithmetic)
                and "Fma" not in asm and "FPFastMathMode" not in asm, "strict f32 arithmetic")
        if layout["entry"] == "buddy_gather":
            require(asm.count("OpUMod") == 1 and body.count("OpFunctionCall") == 14
                    and loads >= 29, "expected 14 guarded neighbor reads")
        if opcode and layout["entry"] == "predict":
            float_id, = re.findall(r"(%\d+) = OpTypeFloat 32", asm)
            vec_id, = re.findall(rf"(%\d+) = OpTypeVector {float_id} 4", asm)
            require(all(ty == vec_id for _, _, ty in arithmetic) and "OpSelect " in body,
                    "expected SIMD arithmetic and pinned-particle selection")
        if opcode:
            require([op for _, op, _ in arithmetic] == ["OpFMul", opcode], "wrong arithmetic")
        minimum = 2 if layout["entry"] == "predict" else 1
        valid_loads = loads >= minimum if opcode is None else loads == minimum
    else:
        valid_loads = loads >= 2 if opcode is None else loads == 2
    require(f"{active} = OpLabel" in body and valid_loads
            and (opcode is None or body.count(opcode) == 1)
            and body.count("OpStore") == asm.count("OpStore") == 1, "guarded arithmetic")


def check_msl(layout, source):
    text = " ".join(source.split())
    require(text.startswith("// language: metal2.4 ") and
            f"[[max_total_threads_per_threadgroup(64)]] kernel void {layout['entry']}(" in text
            and "metal::uint3 gid [[thread_position_in_grid]]" in text, "Metal entry")
    array = re.search(r"struct (\w+) \{ uint inner\[(\d+)\]; \};", text)
    require(array and int(array[2]) == layout["capacity"], "Metal storage layout")
    require("struct Params { uint count; float dt; uint pad0_; uint pad1_; };" in text,
            "Metal constant layout")
    require(text.count("[[buffer(") == 4, "unexpected Metal buffer")
    for spec in layout["bindings"]:
        prefix = {"read": f"device {array[1]} const&", "write": f"device {array[1]}&",
                  "uniform": "constant Params&"}[spec["access"]]
        require(f"{prefix} {spec['name']} [[buffer({spec['metal_buffer']})]]" in text,
                "Metal binding mismatch")
    require(re.search(r"uint (\w+) = params\.count; if \(gid\.x < \1\) \{ "
                      r"uint (\w+) = a\.inner\[gid\.x\]; uint (\w+) = b\.inner\[gid\.x\]; "
                      r"sum\.inner\[gid\.x\] = \2 \+ \3; \}", text)
            and text.count(".inner[") == 3, "Metal guarded wrapping addition")
