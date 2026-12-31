#!/usr/bin/env python3
"""Build, inspect and publish the exercise library."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from engine.paths import ENGINE, ROOT, SOURCES, LIBRARY, exercises, read, source, write


def blender():
    app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return os.environ.get("BLENDER") or (str(app) if app.is_file() else shutil.which("blender"))


def doctor():
    from engine.brand import transform_cli
    checks = [
        ("Python", [sys.executable, "--version"], "Install Python 3.11 or newer", sys.version_info >= (3, 11)),
        ("Blender", [blender(), "--version"], "Set BLENDER to a Blender 5.2 executable", True),
        ("ffmpeg", ["ffmpeg", "-version"], "Install ffmpeg with libx264", True),
        ("Node", ["node", "--version"], "Install Node.js", True),
        ("Pillow", [sys.executable, "-c", "import PIL; print(PIL.__version__)"], "Install Pillow with pip", True),
        ("meshopt", [transform_cli(), "--version"], "Run npm install in player/", True),
    ]
    ok = True
    for name, args, fix, valid in checks:
        try:
            version = subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).splitlines()[0]
            valid &= name != "Blender" or "Blender 5.2" in version
        except (OSError, TypeError, subprocess.CalledProcessError, IndexError):
            valid = False
        print(name, version if valid else fix)
        ok &= valid
    return int(not ok)


def resolve(ids, paths):
    lookup = {}
    for key, path in paths.items():
        lookup.update({key: key, str(int(key[2:])): key, path.parent.name[7:]: key})
    if "all" in ids:
        return list(paths)
    unknown = [key for key in ids if key not in lookup]
    if unknown:
        close = [name for name in lookup if name[0] not in "e0123456789" and any(word in name for word in unknown)]
        raise ValueError(f"No lift called {', '.join(unknown)}. " +
                         (f"Did you mean {', '.join(close)}?" if close else "Run `visuals.py list` to see them all."))
    return list(dict.fromkeys(lookup[key] for key in ids))


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("doctor", "check", "index", "package"):
        commands.add_parser(cmd)
    new = commands.add_parser("new")
    new.add_argument("id")
    new.add_argument("slug")
    new.add_argument("--from", dest="base", required=True)
    for cmd in ("list", "show", "build", "export", "render"):
        p = commands.add_parser(cmd)
        if cmd != "list":
            p.add_argument("ids", nargs="+")
        if cmd in ("list", "show"):
            p.add_argument("--json", action="store_true")
            continue
        p.add_argument("--athlete", choices=["male", "female"])
        if cmd == "build":
            p.add_argument("--quick", action="store_true")
            continue
        p.add_argument("--out", type=Path)
        p.add_argument("--brand", default="neutral")
        if cmd == "render":
            p.add_argument("--theme", choices=["dark", "light"])
            p.add_argument("--view", choices=["diag", "front", "side", "rear", "rear-diag"], default="diag")
            p.add_argument("--still", action="store_true")
            p.add_argument("--muscles", action="store_true", help="also save a version with the muscles highlighted")
            p.add_argument("--only-muscles", action="store_true", help="save the highlighted version and nothing else")
    return parser.parse_args()


def create(args, paths):
    base, = resolve([args.base], paths)
    key = f"ev{int(args.id.removeprefix('ev')):04d}"
    if key in paths or not re.fullmatch(r"ev\d{4}", key) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", args.slug):
        raise ValueError("Choose an unused four-digit ID and a lowercase hyphenated slug")
    folder = ROOT / "exercises" / f"{key}-{args.slug}"
    shutil.copytree(paths[base].parent, folder, ignore=shutil.ignore_patterns("__pycache__"))
    data = read(paths[base])
    data.update(assetId=key, slug=args.slug, name=args.slug.replace("-", " ").title(), status="draft")
    write(folder / "exercise.json", data)
    script = folder / "build.py"
    script.write_text(script.read_text().replace(base, key).replace(read(paths[base])["name"], data["name"]))
    print(folder)


def launch(job):
    subprocess.run([blender(), "-b", "--factory-startup", "--python-exit-code", "1",
                    "-P", str(ENGINE / "motion/run.py"), "--", json.dumps(job)], check=True)


def process(args, key, athlete):
    start = monotonic()
    job = dict(id=key, athlete=athlete, command=args.command)
    if args.command == "build":
        dest = SOURCES / key / athlete
        with TemporaryDirectory() as tmp:
            launch(dict(job, output=tmp, quick=args.quick))
            dest.mkdir(parents=True, exist_ok=True)
            for file in Path(tmp).iterdir():
                shutil.move(file, dest / file.name)
    else:
        source(key, athlete)  # stop with a clear message before starting Blender
        from engine.brand import prepare
        brand, output = prepare(args.brand, args.out, args.command == "render")
        job.update(brand=str(brand))
        if args.command == "export":
            launch(dict(job, output=str(output / "models")))
        else:
            from media import finish
            data = read(exercises()[key])
            # Back lifts show their muscles from behind. The normal loop keeps the front view.
            muscle_view = data.get("muscleView", "diag") if args.view == "diag" else args.view
            passes = [] if args.only_muscles else [(args.view, args.muscles and muscle_view == args.view, True)]
            if args.only_muscles or (args.muscles and muscle_view != args.view):
                passes.append((muscle_view, True, False))
            for theme in ([args.theme] if args.theme else ["dark", "light"]):
                for view, muscles, clean in passes:
                    with TemporaryDirectory() as tmp:
                        task = dict(job, output=tmp, theme=theme, view=view, still=args.still, muscles=muscles,
                                    clean=clean, suffix="" if args.view == "diag" else "-" + args.view,
                                    frame=data["stillFrame"])
                        launch(task)
                        finish(task, output)
    print(f"{args.command} {key} {athlete}: {monotonic()-start:.1f}s", flush=True)


def main():
    args = parse()
    paths = exercises()
    if args.command == "doctor":
        return doctor()
    if args.command == "new":
        return create(args, paths)
    if args.command in ("check", "index", "package"):
        from library_tools import run
        return run(args.command)
    ids = resolve(getattr(args, "ids", ["all"]), paths)
    if args.command in ("list", "show"):
        rows = []
        for key in ids:
            data = read(paths[key])
            data.update(directory=str(paths[key].parent), sources=str(SOURCES / key), library=str(LIBRARY))
            if args.command == "show" and (LIBRARY / "index.json").exists():
                data["athletes"] = read(LIBRARY / "index.json")["exercises"].get(key, {}).get("athletes", {})
            if args.command == "list":
                data = {k: data[k] for k in ("assetId", "slug", "name", "status", "directory")}
            rows.append(data)
        if args.json or args.command == "show":
            print(json.dumps(rows[0] if args.command == "show" and len(rows) == 1 else rows, indent=2, ensure_ascii=False))
        else:
            for row in rows:
                print(row["assetId"], row["name"], row["status"], row["directory"])
        return
    for key in ids:
        for athlete in ([args.athlete] if args.athlete else ["male", "female"]):
            process(args, key, athlete)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
