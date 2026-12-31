"""Generate the app index, validate local assets and assemble release archives."""
import json
import re
import struct
import zipfile

from engine.paths import CREDIT, ROOT, LIBRARY, SOURCES, digest, exercises, read, source, write
from engine.brand import validate

INDEX = LIBRARY / "index.json"
ATHLETES = ("male", "female")


def validate_exercise(path):
    x = read(path)
    key = x["assetId"]
    if not re.fullmatch(r"ev\d{4}", key) or path.parent.name != f"{key}-{x['slug']}":
        raise ValueError(f"ID or slug does not match {path}")
    if x["status"] not in {"draft", "reviewed"} or not path.with_name("build.py").is_file():
        raise ValueError(f"Invalid status or missing builder for {key}")
    for field in ("name", "category", "equipment", "slug"):
        if not isinstance(x[field], str) or not x[field]:
            raise ValueError(f"Missing {field} for {key}")
    for field in ("learn", "setup", "execution", "breathing", "cues", "commonMistakes"):
        if not isinstance(x[field], list):
            raise ValueError(f"Expected a list of {field} for {key}")
    for field in ("muscles", "muscleKeys"):
        for role in ("primary", "supporting"):
            groups = x[field][role]
            if not isinstance(groups, list) or not all(isinstance(g, str) and g for g in groups):
                raise ValueError(f"Invalid {field} for {key}")
    total = x["frames"]
    if total != x["tempo"]["frames"] or x["tempo"]["fps"] != 24:
        raise ValueError(f"Inconsistent timing for {key}")
    frames = [x["posterFrame"], x["stillFrame"], x["focus"]["frame"]]
    if x["tempo"].get("turnFrame") is not None:
        frames.append(x["tempo"]["turnFrame"])
    for step in x["learn"] + x["tempo"]["phases"]:
        if step["start"] > step["end"]:
            raise ValueError(f"Reversed interval for {key}")
        frames.extend([step["start"], step["end"]])
    if not all(type(f) is int and 1 <= f <= total for f in frames):
        raise ValueError(f"Invalid frame for {key}: {frames}")
    return x


def athlete_entry(key, athlete, previous, frames):
    stem = f"{key}-{athlete}"
    data = {}
    checks_path = SOURCES / key / athlete / "checks.json"
    if checks_path.exists():
        _, checks = source(key, athlete)
        if checks["exportFrames"] != frames:
            raise ValueError(f"Timing changed for {key}. Rebuild the source.")
        cam = checks["camera"]
        data["camera"] = dict(target=cam["target"], position=cam["position"], ortho=cam["orthoScale"])
        data["sourceBlendSha256"] = checks["blendSha256"]
    else:
        for field in ("camera", "sourceBlendSha256"):
            if field in previous:
                data[field] = previous[field]
    model = LIBRARY / "models" / f"{stem}.glb"
    if model.exists():
        data["model"] = dict(file=model.relative_to(LIBRARY).as_posix(), bytes=model.stat().st_size,
                             sha256=digest(model))
    for theme in ("dark", "light"):
        poster = f"posters/{stem}-{theme}.webp"
        if (LIBRARY / poster).exists():
            data.setdefault("posters", {})[theme] = poster
        for suffix in ("", "-muscles"):
            loop = f"loops/{stem}-{theme}{suffix}.mp4"
            if (LIBRARY / loop).exists() or loop in previous.get("loops", {}).values():
                data.setdefault("loops", {})[theme + ("Muscles" if suffix else "")] = loop
    return data


def generate():
    old = read(INDEX)["exercises"] if INDEX.exists() else {}
    items = {}
    for key, path in exercises().items():
        row = validate_exercise(path)
        for field in ("assetId", "muscleKeys", "posterFrame", "stillFrame"):
            row.pop(field)
        row["athletes"] = {}
        for athlete in ATHLETES:
            previous = old.get(key, {}).get("athletes", {}).get(athlete, {})
            data = athlete_entry(key, athlete, previous, row["frames"])
            if data:
                row["athletes"][athlete] = data
        items[key] = row
    return dict(schemaVersion=1, version="1.0.0", license="CC-BY-4.0", credit=CREDIT, fps=24, brand="neutral",
                exercises=items)


def check_model(path):
    raw = path.read_bytes()
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError(f"Invalid GLB header: {path}")
    doc = json.loads(raw[20:20 + size])
    for group in ("nodes", "meshes", "materials"):
        for item in doc.get(group, []):
            if re.search("brand|logo|wordmark", item.get("name", ""), re.I):
                raise ValueError(f"Unexpected logo in {path}: {item['name']}")
    if doc["asset"].get("copyright") != CREDIT:
        raise ValueError(f"Missing credit in {path}")
    primitives = [p for mesh in doc["meshes"] for p in mesh["primitives"]]
    if not (doc.get("skins") and doc.get("animations") and
            "EXT_meshopt_compression" in doc["extensionsUsed"] and
            any(p.get("targets") and "COLOR_0" in p["attributes"] for p in primitives)):
        raise ValueError(f"Missing skin, motion, compression or muscle data: {path}")


def authored_files():
    yield ROOT / "visuals.py"
    for folder in ("engine", "exercises", "tests", "brands"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".py", ".json") and "makehuman" not in path.parts:
                yield path


def check():
    for path in authored_files():
        if len(path.read_text().splitlines()) >= 400:
            raise ValueError(f"File too long: {path}")
    for path in (ROOT / "brands").glob("*/brand.json"):
        validate(path.parent)
    for item in read(ROOT / "engine/data/makehuman-source-v2.json")["files"]:
        if digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Changed body input: {item['path']}")
    index = read(INDEX)
    if index != generate():
        raise ValueError("Index differs from sources or local media. Inspect changes before running index.")
    for path in LIBRARY.rglob("*.glb"):
        check_model(path)
    print(f"Verified {len(index['exercises'])} exercises and {len(list(LIBRARY.rglob('*.glb')))} models")


def package():
    check()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    groups = {"models": [INDEX], "loops": [], "sources": []}
    for key, row in read(INDEX)["exercises"].items():
        for athlete in ATHLETES:
            data = row["athletes"].get(athlete, {})
            if "model" not in data or len(data.get("posters", {})) != 2 or len(data.get("loops", {})) != 4:
                raise ValueError(f"Missing release media for {key} {athlete}")
            groups["models"].extend(LIBRARY / name for name in [data["model"]["file"], *data["posters"].values()])
            groups["loops"].extend(LIBRARY / name for name in data["loops"].values())
            blend, checks = source(key, athlete)
            if checks["checkedFrames"] != row["frames"] + 1:
                raise ValueError(f"Run a full build for {key} {athlete}")
            groups["sources"].extend([blend, blend.with_name("checks.json")])
    player = ROOT / "player/dist/exercise-player.js"
    if not player.is_file():
        raise ValueError("Run npm run build in player/ first")
    groups["player"] = [player]
    sums = []
    for name, files in groups.items():
        target = dist / f"{name}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in [*files, ROOT / "CREDIT.md", ROOT / ("LICENSE-CODE" if name == "player" else "LICENSE-VISUALS")]:
                archive.write(file, file.relative_to(ROOT))
        sums.append(f"{digest(target)}  {target.name}\n")
    (dist / "SHA256SUMS").write_text("".join(sums))


def run(command):
    if command == "index":
        write(INDEX, generate())
        print(INDEX)
    elif command == "check":
        check()
    else:
        package()
