"""Export a numeric DrawBlood fixture from a local Buddy checkout on macOS."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def dependencies(buddy):
    # Ask Cargo for this exact build. A deps folder may have stale copies of
    # the same crate built with different feature sets or compiler versions.
    build = subprocess.run(["cargo", "build", "--locked", "-p", "companion", "--lib",
                            "--message-format=json-render-diagnostics"],
                           cwd=buddy, check=True, stdout=subprocess.PIPE, text=True)
    native = set()
    crates = {}
    for message in map(json.loads, build.stdout.splitlines()):
        native.update(message.get("linked_paths", []))
        name = message.get("target", {}).get("name")
        if name in ("glam", "motion", "companion"):
            for path in message.get("filenames", []):
                if path.endswith(".rlib"):
                    if name in crates and crates[name] != path:
                        raise ValueError(f"ambiguous {name} dependency")
                    crates[name] = path
    args = ["-L", "dependency=" + str(Path(crates["motion"]).parent)]
    for name in ("companion", "glam", "motion"):
        args.extend(["--extern", name + "=" + crates[name]])
    for path in sorted(native):
        args.extend(["-L", path])
    return args


def capture(buddy, dest):
    motion = buddy / "tools/flesh-bench/portable/character/motion"
    assets = buddy / "assets"
    source = (motion / "capture.rs").read_text()
    # Recent Buddy versions store sparse expression deltas separately from
    # the vertices. Expand the blink over its original index range.
    if "&v.blink" in source:
        source = source.replace("for v in &avatar.vertices {", """
    let shifts = avatar.shift(1.0, &Default::default());
    for (index, v) in avatar.vertices.iter().enumerate() {
        let blink = shifts.get(index.wrapping_sub(avatar.first() as usize)).unwrap_or(&[0.; 3]);""")
        source = source.replace("&v.blink", "blink")
    # Only the triangle IDs are needed for the fit. The extra seam parts
    # can have no texture. Never export textures into the fixture.
    start = source.index("        let tex=")
    end = source.index("    let mut owner=", start)
    source = source[:start] + "    }\n    drop(faces);\n" + source[end:]
    source = source.replace("    let mut sizes=Vec::new();", "")
    args = dependencies(buddy)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        entry = work / "capture.rs"
        entry.write_text(source)
        subprocess.run(["rustc", "--edition=2024", "-C", "link-arg=-Wl,-rpath,/usr/lib/swift",
                        entry, "-o", work / "capture", *args], cwd=buddy, check=True)
        subprocess.run([work / "capture", assets, assets / "moves/sit_and_stand.json"],
                       cwd=work, check=True)
        subprocess.run([sys.executable, "-B", motion / "fit.py"], cwd=work, check=True)
        files = ["nodes.bin", "cells.bin", "links.bin", "sit_and_stand.pose"]
        if not all((work / name).stat().st_size for name in files):
            raise ValueError("incomplete Buddy capture")
        dest.mkdir()
        for name in files:
            shutil.move(work / name, dest / name)
    print("Capture:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("buddy", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.dest.exists():
        parser.error("select a new output directory")
    capture(args.buddy.resolve(), args.dest.resolve())
