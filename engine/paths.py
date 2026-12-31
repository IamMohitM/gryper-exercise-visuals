"""Shared paths for command-line tools and Blender's embedded Python."""
from pathlib import Path
import hashlib
import json
import sys

ENGINE = Path(__file__).resolve().parent
ROOT = ENGINE.parent
LIBRARY = ROOT / "library"
CREDIT = "Exercise visuals by Gryper (https://gryper.fit), CC BY 4.0"
SOURCES = ROOT / "sources"
sys.path[:0] = [str(ENGINE / name) for name in ("body", "motion", "equipment", "studio", "export")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def coaching(filename):
    data = read(Path(filename).with_name("exercise.json"))
    return {**data, "primaryKeys": data["muscleKeys"]["primary"],
            "supportingKeys": data["muscleKeys"]["supporting"]}


def exercises():
    return {path.parent.name.split("-", 1)[0]: path for path in
            sorted((ROOT / "exercises").glob("*/exercise.json"))}


def source(asset, athlete):
    folder = SOURCES / asset / athlete
    if not (folder / "checks.json").is_file():
        raise ValueError(f"No Blender file for {asset} {athlete} yet. Make one with `python3 visuals.py build {asset} "
                         f"--athlete {athlete} --quick` (1 to 2 minutes), or unzip sources.zip from the releases page here.")
    checks = read(folder / "checks.json")
    path = folder / checks["blendFile"]
    if (checks["assetId"] != asset or checks["gender"] != athlete or checks["fps"] != 24
            or not checks["pass"] or checks["failedFrames"] or checks["blendSha256"] != digest(path)):
        raise ValueError(f"Failed checks or changed source: {path}")
    return path, checks
