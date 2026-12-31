"""Compile the two live Buddy mesh passes for wgpu's SPIR-V reader."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

from buddy_gpu import KERNELS
from compile_gpu import compile_kernel
from frontend import BUILD, compiler

# The GPU buffers are runtime arrays. The host checks the actual mesh size
# before dispatch. Each vertex has two lanes of three float4s and twelve ids.
MAX_VERTICES = 1_000_000


def compile_desktop(dest):
    tool = compiler()
    tmp = Path(tempfile.mkdtemp(dir=BUILD))
    dest.mkdir(parents=True, exist_ok=True)
    lanes = MAX_VERTICES * 2
    hashes = {}
    for entry, count, inputs in (
        ("desktop_morph", lanes*3, [("base", "vec4", lanes*3), ("delta", "vec4", lanes*3)]),
        ("desktop_skin", lanes, [("moved", "vec4", lanes*3), ("ids", "uint", lanes*12), ("palette", "vec4", 582)]),
    ):
        bindings = []
        for i, (name, ty, size) in enumerate(inputs + [("output", "vec4", count), ("params", "Params", 1)]):
            stride = 4 if ty == "uint" else 16
            access = "read" if i < len(inputs) else "write" if name == "output" else "uniform"
            bindings.append(dict(name=name, type=ty, binding=i, set=0, access=access,
                                 offset=0, bytes=stride*size, stride=stride))
        layout = dict(entry=entry, capacity=count, workgroup=[64, 1, 1], math="strict-f32", dynamic=True,
                      params_offsets=dict(count=0, dt=4, pad0=8, pad1=12), bindings=bindings)
        src = (KERNELS / (entry + ".blood")).read_bytes()
        manifest = compile_kernel(tool, tmp / entry, src, layout, None)
        name = entry + ".spv"
        hashes[entry] = manifest["sha256"][name]
        shutil.copyfile(tmp / entry / name, dest / name)
    (dest / "desktop.json").write_text(json.dumps(dict(version=1, shaders=hashes), indent=2) + "\n")
    print("Buddy desktop shaders:", dest)


if __name__ == "__main__":
    compile_desktop(Path(sys.argv[1]))
