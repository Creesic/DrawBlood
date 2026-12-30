"""Vulkan offscreen graphics conformance with GPU-resident simulation output."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zlib

import numpy as np

from compile_gpu import compile_kernel
from frontend import BUILD, TEXTURE_OPS, compiler
from probe import LOCK, ROOT, rejected, sha
from verify import check_graphics, require
from vulkan import OUT, build_host, dispatch, stage_host

WIDTH, HEIGHT, SIDE = 768, 512, 512
OFFSETS = [0, 512, 1024]
TEXTURE = 1280
COLOR = TEXTURE + SIDE * SIDE * 4
DEPTH = COLOR + WIDTH * HEIGHT * 4
LENGTH = DEPTH + WIDTH * HEIGHT * 4
SOURCES = TEXTURE_OPS.parent


def layout():
    bindings = [dict(name=name, set=0, binding=i, access=access, offset=OFFSETS[i],
                     type="Particle" if i < 2 else "Params", stride=32 if i < 2 else 16,
                     bytes=384 if i < 2 else 16)
                for i, (name, access) in enumerate(zip(("state", "vertices", "params"), ("read", "write", "uniform")))]
    return dict(entry="predict", capacity=12, workgroup=[64, 1, 1], math="strict-f32", dynamic=True,
                bindings=bindings, strides=[32, 32], params_offsets=dict(count=0, dt=4, pad0=8, pad1=12),
                render=dict(width=WIDTH, height=HEIGHT, side=SIDE, texture=TEXTURE, color=COLOR, depth=DEPTH))


def shaders(work, tool):
    manifests = {}
    for variant in ("mesh", "color", "textured", "offset"):
        name = "textured" if variant == "offset" else variant
        stage = "vertex" if name == "mesh" else "fragment"
        src = (SOURCES / (variant + ".blood")).read_bytes()
        if name == "textured":
            src = TEXTURE_OPS.read_bytes() + b"\n" + src
        spec = dict(entry=name, stage=stage, inputs=["vec4"] * (2 if stage == "vertex" else 1),
                    outputs=["vec4"], resources=["texture2D", "sampler"] if name == "textured" else [],
                    interpolation="perspective", origin="upper-left", depth_range=[0, 1])
        manifests[variant] = compile_kernel(tool, work / variant, src, spec, None)
    require(manifests["textured"]["sha256"]["textured.spv"] != manifests["offset"]["sha256"]["textured.spv"],
            "changing the fragment source had no effect")
    manifests["predict"] = compile_kernel(tool, work / "predict", (ROOT / "kernels/predict.blood").read_bytes(),
                                           layout(), "OpFAdd")
    return manifests


def atlas():
    """Two original landscapes, one in each half of a nearest-filtered atlas."""
    y, x = np.mgrid[:SIDE, :SIDE // 2]
    rng = np.random.default_rng(7)
    stars = rng.random(y.shape) < .002
    image = np.full((SIDE, SIDE, 4), 255, dtype=np.uint8)
    for i, palette in enumerate((
        ["1d1753", "9d388c", "ff795d", "ffdf83", "fe5481", "702d80", "391b63", "211947", "ff8c71"],
        ["0b1a44", "17598a", "51d8ce", "edffdc", "71eaea", "236d92", "123f6e", "081e48", "65eee5"],
    )):
        c = np.array([list(bytes.fromhex(hex_rgb)) for hex_rgb in palette], dtype=float)
        px = image[:, i*SIDE//2:(i+1)*SIDE//2, :3]
        for channel in range(3):
            px[..., channel] = np.interp(y, [0, 132, 286], c[:3, channel])
        px[stars & (y < 204)] = (247, 235, 222)
        cx = 155 if i == 0 else 100
        disc = ((x - cx) * 1.55)**2 + (y - 199)**2 < 101**2
        disc &= (y < 210) | ((y % 13) > 3)
        t = ((y[disc] - 98) / 202)[:, None]
        px[disc] = c[3] * (1 - t) + c[4] * t
        for j in range(3):
            ridge = np.interp(x, np.arange(0, 273, 16), rng.integers(-30, 31, 18))
            ridge += 242 + j * 40 - .65 * np.abs(x - 128) + 18 * np.sin(x / 39 + i + j)
            px[y >= ridge] = c[5 + j]
        lake = y > 313
        px[lake] = c[7]
        wave = rng.integers(-20, 21, SIDE)[y]
        light = (np.abs(x - cx + wave) < 12 + (y - 313) * .28) & (y % 9 < 3)
        px[lake & light] = c[8]
        px[lake & (y % 23 == 0) & ~light] = c[6]
        px[(x < 3) | (x > 252) | (y < 5) | (y > 506)] = c[3]
    return image


def geometry(textured, gradients):
    if not textured:
        return np.array([[389, 40, .25, 1, 1, .18, .28, 1],
                         [100, 450, .5, 1, .05, .95, .85, 1],
                         [676, 450, .75, 1, .39, .26, 1, 1]], dtype="<f4")
    # Near card first. The later, farther card must lose the overlap test.
    rows = []
    for i, corners in enumerate((
        [(92, 86), (394, 46), (452, 412), (138, 472)],
        [(354, 69), (685, 126), (639, 472), (302, 406)],
    )):
        for j in (0, 1, 2, 0, 2, 3):
            u = int(j in (1, 2))
            v = int(j >= 2)
            if gradients:
                # Axis-aligned quads make both derivatives exactly one texel per pixel.
                rows.append([120 + 192*i + 256*u, 64 + 384*v, .25 + i*.5, 1, (u+i)/2, .75*v, 0, 1])
            else:
                rows.append([*corners[j], .25 + i * .5, 1 + u * .125, (u+i)/2, v, 0, 1])
    return np.array(rows, dtype="<f4")


def pack_scene(folder, vertices, texture, dt):
    # Reuse Particle's vec4 pair as clip coordinates and color/UV respectively.
    # Its positive inverse mass supplies clip w. The predictor advances xyz.
    target = vertices.copy()
    target[:, :2] = (vertices[:, :2] / [WIDTH, HEIGHT] * 2 - 1) * vertices[:, 3:4]
    target[:, 2] *= target[:, 3]
    state = target.copy()
    state[:, :3] -= .25 * target[:, 4:7]
    expected = state.copy()
    expected[:, :3] += dt * state[:, 4:7]
    upload = bytearray(bytes.fromhex("efbeadde") * (LENGTH // 4))
    upload[:state.nbytes] = state.tobytes()
    struct.pack_into("<IfII", upload, OFFSETS[2], len(state), dt, 0, 0)
    upload[TEXTURE:COLOR] = texture.tobytes()
    (folder / "upload.bin").write_bytes(upload)
    upload[OFFSETS[1]:OFFSETS[1]+expected.nbytes] = expected.tobytes()
    return upload[:COLOR], expected


def png(path, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    h, w, channels = pixels.shape
    require(channels == 4 and pixels.dtype == np.uint8, "expected RGBA8")
    header = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                     + chunk(b"IEND", b""))


def render(work, manifests, host, name, texture, dt):
    folder = work / name
    folder.mkdir()
    textured = name != "triangle"
    gradients = name == "gradient_check"
    vertices = geometry(textured, gradients)
    expected, predicted = pack_scene(folder, vertices, texture, dt)
    stages = ["predict", "mesh", "textured" if textured else "color"]
    for stage in stages:
        variant = "offset" if gradients and stage == "textured" else stage
        binary = stage + ".spv"
        shutil.copyfile(work / variant / binary, folder / binary)
        require(sha(folder / binary) == manifests[variant]["sha256"][binary], "stale shader")
    report = dict(render=name, passes=stages, vertices=len(vertices), dt=dt)
    raw = dispatch(folder, host, report, OFFSETS, {"groups_x": 1})
    require(len(raw) == LENGTH and raw[:COLOR] == expected, "simulation, texture or guard mismatch")
    lines = (folder / "runner.log").read_text().splitlines()
    require([s for s in lines if s.startswith(("DRAW|", "DISPATCH|", "REPLAYS|"))] ==
            ["DISPATCH|0|1", f"DRAW|{len(vertices)}|{WIDTH}|{HEIGHT}", "REPLAYS|1"], "command order")
    rgba = np.frombuffer(raw[COLOR:DEPTH], np.uint8).reshape(HEIGHT, WIDTH, 4)
    depth = np.frombuffer(raw[DEPTH:], "<f4").reshape(HEIGHT, WIDTH)
    png(folder / (name + ".png"), rgba)
    report.update(readback_sha256=sha(folder / "readback.bin"), preview_sha256=sha(folder / (name + ".png")))
    bits, = [int(s.split("|")[1]) for s in lines if s.startswith("SUBPIXEL_BITS|")]
    require(4 <= bits <= 24, "unexpected rasterizer precision")
    report["subpixel_bits"] = bits
    if gradients:
        # The shader offsets the lookup by 8 screen pixels right and 5 down.
        predicted[:, 4:6] += np.array([8, 5]) / SIDE
    reference = rasterize(predicted, texture if textured else None, bits)
    report.update(compare(reference, rgba, depth))
    rejected(compare, reference, rgba[::-1], depth)
    rejected(compare, reference, rgba, 1 - depth)
    return report


def rasterize(predicted, texture, bits):
    """Independent pixel-center barycentrics, perspective divide and LESS depth test."""
    points = predicted.astype(np.float64)
    points[:, :3] /= points[:, 3:4]
    points[:, :2] = (points[:, :2] + 1) * [WIDTH/2, HEIGHT/2]
    # Snap vertices to the device's fixed-point grid before evaluating edges.
    scale = 1 << bits
    points[:, :2] = np.rint(points[:, :2] * scale) / scale
    rgba = np.empty((HEIGHT, WIDTH, 4), np.uint8)
    rgba[:] = [7, 11, 22, 255]
    depth = np.ones((HEIGHT, WIDTH))
    stable = np.ones_like(depth, dtype=bool)
    occluded = 0
    for tri in points.reshape(-1, 3, 8):
        x0, y0 = np.maximum(np.floor(tri[:, :2].min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri[:, :2].max(axis=0)).astype(int), [WIDTH, HEIGHT])
        y, x = np.ogrid[y0:y1, x0:x1]
        weights = []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            bx, by = tri[b, :2]
            dx, dy = tri[c, :2] - tri[b, :2]
            edge = (x + .5 - bx)*dy - (y + .5 - by)*dx
            weights.append(edge / ((tri[a, 0] - bx)*dy - (tri[a, 1] - by)*dx))
            # Exclude only ambiguous subpixel coverage and nearest-texel ties.
            stable[y0:y1, x0:x1] &= np.abs(edge) > .008 * np.hypot(dx, dy)
        inside = np.minimum.reduce(weights) > 0
        iy, ix = np.nonzero(inside)
        iy += y0
        ix += x0
        bary = np.stack([w[inside] for w in weights], axis=1)
        z = (bary * tri[:, 2]).sum(axis=1)
        visible = z < depth[iy, ix]
        occluded += np.count_nonzero(~visible)
        iy, ix = iy[visible], ix[visible]
        depth[iy, ix] = z[visible]
        w = bary[visible] / tri[:, 3]
        w /= w.sum(axis=1, keepdims=True)
        varying = sum(w[:, j:j+1] * tri[j, 4:] for j in range(3))
        if texture is None:
            rgba[iy, ix] = np.rint(varying.clip(0, 1) * 255).astype(np.uint8)
        else:
            xy = varying[:, :2] * SIDE
            stable[iy, ix] &= (np.abs(xy - np.rint(xy)) > .001).all(axis=1)
            tx, ty = np.floor(xy).astype(int).clip(0, SIDE - 1).T
            rgba[iy, ix] = texture[ty, tx]
    require(stable.mean() > .99 and np.count_nonzero(depth < 1) > 90000, "inadequate raster coverage")
    require(texture is None or occluded > 10000, "missing depth overlap")
    return rgba, depth, stable, occluded, texture is not None


def compare(reference, rgba, depth):
    expected, z, stable, occluded, textured = reference
    require(np.isfinite(depth).all() and depth.min() >= 0 and depth.max() <= 1, "invalid depth values")
    color_error = np.abs(rgba.astype(np.int16) - expected).max(axis=2)
    depth_error = np.abs(depth - z)
    bad = stable & ((color_error > (0 if textured else 1)) | (depth_error > 1e-6))
    if bad.any():
        y, x = np.argwhere(bad)[0]
        raise ValueError(f"{bad.sum()} mismatched pixels, first ({x}, {y}): expected {expected[y,x]} "
                         f"depth {z[y,x]}, got {rgba[y,x]} depth {depth[y,x]}")
    return dict(pixels_compared=int(stable.sum()), foreground_compared=int((stable & (z < 1)).sum()),
                ambiguous_pixels=int((~stable).sum()), occluded_fragments=int(occluded),
                max_depth_error=float(depth_error[stable].max()), max_channel_error=int(color_error[stable].max()))


def negative_cases(work, tool, manifests):
    mesh = (work / "mesh/kernel.blood").read_text()
    color = (work / "color/kernel.blood").read_text()
    textured = (work / "textured/kernel.blood").read_text()
    tests = [
        ("fragment", mesh, "expected /// @gpu(fragment)"),
        ("vertex", color.replace("@gpu(fragment)", "@gpu(vertex)"), "graphics input count"),
        ("vertex", mesh.replace("varying", "uv"), "expected clip and varying"),
        ("vertex", textured.replace("@gpu(fragment)", "@gpu(vertex)"), "texture gradients require a fragment stage"),
        ("fragment", color.replace("fragment)", "fragment) @gpu(vertex)"), "expected a single graphics stage"),
        ("fragment", color.replace("-> simd<f32, 4> { tint }", "-> f32 { 1.0f32 }"), "expected float4 color"),
    ]
    diagnostics = []
    for i, (stage, src, why) in enumerate(tests):
        folder = work / f"invalid-{i}"
        folder.mkdir()
        (folder / "kernel.blood").write_bytes(src.encode())
        result = subprocess.run(["scanopy", "run", "--", tool, "gpu-" + stage], cwd=folder,
                                capture_output=True, text=True, timeout=30)
        require(result.returncode and why in result.stderr and not any(folder.glob("*.spv")),
                f"expected refusal {why}, got {result.stderr}")
        diagnostics.append(result.stderr.strip())
    for name, token in (("mesh", "BuiltIn Position"), ("textured", "OpDPdy"), ("color", "OriginUpperLeft")):
        folder = work / name
        asm = (folder / (name + ".spvasm")).read_text()
        reflection = json.loads((folder / (name + ".reflect.json")).read_text())
        rejected(check_graphics, manifests[name], reflection, asm.replace(token, "missing"))
        reflection["inputs"][0]["location"] = 3
        rejected(check_graphics, manifests[name], reflection, asm)
    return diagnostics


def main():
    tool = compiler()
    work = Path(tempfile.mkdtemp(dir=BUILD))
    print(f"Phase 7 work: {work}", flush=True)
    manifests = shaders(work, tool)
    diagnostics = negative_cases(work, tool, manifests)
    stage_host(work)
    host = build_host(work, layout(), OFFSETS, LENGTH)
    texture = atlas()
    png(work / "atlas.png", texture)
    scenes = {}
    for name, dt in (("triangle", .25), ("before", 0), ("cards", .25), ("gradient_check", .25)):
        result = render(work, manifests, host, name, texture, dt)
        scenes[name] = result
        print(f"PASS {name} on {result['device']['name']}: {result['pixels_compared']} pixels, "
              f"max color error {result['max_channel_error']}, max depth error {result['max_depth_error']:.3g}")
    require(scenes["before"]["preview_sha256"] != scenes["cards"]["preview_sha256"],
            "changing the simulation step had no effect")
    dest = OUT / "render"
    dest.mkdir(exist_ok=True)
    for name in manifests:
        shutil.copytree(work / name, dest / name, dirs_exist_ok=True)
    for name in scenes:
        shutil.copyfile(work / name / (name + ".png"), dest / (name + ".png"))
        for log in ("runner.log", "validation.log"):
            shutil.copyfile(work / name / log, dest / (name + "-" + log))
    shutil.copyfile(work / "atlas.png", dest / "atlas.png")
    report = dict(status="passed", work=str(work), utc=datetime.now(timezone.utc).isoformat(), toolchain=LOCK,
                  host_sha256=sha(host), compiler_sha256=sha(tool), texture_sha256=sha(work / "atlas.png"),
                  scenes=scenes, negative_cases=diagnostics, layout=layout())
    (dest / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {dest / 'results.json'}")


if __name__ == "__main__":
    main()
