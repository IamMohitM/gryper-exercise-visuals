"""One Blender process per source, with isolated scene and module state."""
import json
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.paths import exercises, source

job = json.loads(sys.argv[sys.argv.index("--") + 1])
asset, athlete = job["id"], job["athlete"]
output = Path(job["output"])
output.mkdir(parents=True, exist_ok=True)
if job["command"] == "build":
    build = runpy.run_path(str(exercises()[asset].with_name("build.py")))["build"]
    build(output, gender=athlete, quick=job["quick"])
else:
    import bpy
    from engine.brand import configure
    configure(Path(job["brand"]))
    path, checks = source(asset, athlete)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    if job["command"] == "export":
        from model import export
        export(asset, athlete, output)
    else:
        from render import render
        render(job, checks, output)
