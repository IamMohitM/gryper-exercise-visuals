"""Write portable, self-contained Blender sources without workstation metadata."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import bpy


def save_source(destination):
    scene = bpy.context.scene
    for key in list(scene.keys()):
        del scene[key]
    for obj in scene.objects:
        for key in ("contract", "status", "source", "headSource", "bodyRig", "bodyRigReport"):
            if key in obj:
                del obj[key]
    # The Shading workspace remembers a local directory even in factory startup.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"/tmp/"
    base = Path("/tmp/exercise-visuals/sources")
    base.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as folder:
        tmp = Path(folder) / destination.name
        bpy.ops.wm.save_as_mainfile(filepath=str(tmp), compress=True, relative_remap=False)
        shutil.move(tmp, destination)


def clean(source, destination, expected):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source hash for {source.name}")
    checks = json.loads((source.parent / "checks.json").read_text())
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    save_source(destination)
    for key in ("glb", "profile", "renderOrbit"):
        checks.pop(key, None)
    checks.update(blendFile=destination.name, blendSha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_name("checks.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    for src, dst, digest in zip(*[iter(args)] * 3, strict=True):
        clean(Path(src), Path(dst), digest)
