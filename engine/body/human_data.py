"""Read pinned graphical data with original, small parsing/retargeting code."""
import hashlib
import json
import math


def verified_sources(root, manifest_path="engine/data/makehuman-source-v2.json"):
    manifest = json.loads((root/manifest_path).read_text())
    for entry in manifest["files"]:
        path = root/entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source asset hash mismatch: {path}")
    return root/"engine/data/makehuman"/manifest["commit"]


def read_obj(path):
    vertices, groups, group = [], {}, None
    for line in path.read_text().splitlines():
        values = line.split()
        if not values or values[0].startswith("#"):
            continue
        if values[0] == "v":
            vertices.append([float(value) for value in values[1:4]])
        elif values[0] == "g":
            group = values[1]
            groups.setdefault(group, [])
        elif values[0] == "f":
            groups[group].append(tuple(int(value.split("/")[0])-1 for value in values[1:]))
    if not vertices or "body" not in groups:
        raise ValueError("Missing MakeHuman body data")
    return vertices, groups


def apply_target(vertices, path, factor):
    for line in path.read_text().splitlines():
        values = line.split()
        if not values or values[0].startswith("#"):
            continue
        index = int(values[0])
        for axis in range(3):
            vertices[index][axis] += float(values[axis+1])*factor


def load(root, appearance):
    manifest_path = appearance["bodySource"].get("manifest", "engine/data/makehuman-source-v2.json")
    source = verified_sources(root, manifest_path)
    vertices, groups = read_obj(source/"makehuman/data/3dobjs/base.obj")
    for target in appearance["bodySource"]["targets"]:
        apply_target(vertices, source/"makehuman/data/targets"/target["path"], target["factor"])
    body_indices = {index for face in groups["body"] for index in face}
    floor = min(vertices[index][1] for index in body_indices)
    height = max(vertices[index][1] for index in body_indices)-floor
    scale = appearance["bodySource"]["heightMetres"]/height
    # MakeHuman Y-up/+Z-front -> Blender Z-up/-Y-front; handedness preserved.
    vertices = [[x*scale, -z*scale, (y-floor)*scale] for x, y, z in vertices]
    relief = appearance.get("sculpt", {}).get("abdominalReliefMetres", 0)
    for index in body_indices:
        x, y, z = vertices[index]
        if abs(x) < .115 and y < -.035 and 1.08 < z < 1.34:
            amount = sum(math.exp(-((abs(x)-.04)/.033)**4-((z-row)/.033)**4)
                         for row in [1.13, 1.205, 1.28])
            vertices[index][1] -= relief*amount
    skeleton = json.loads((source/"makehuman/data/rigs/default.mhskel").read_text())
    native = {}
    for name, definition in skeleton["bones"].items():
        endpoints = []
        for key in ["head", "tail"]:
            indices = skeleton["joints"][definition[key]]
            endpoints.append([sum(vertices[index][axis] for index in indices)/len(indices)
                              for axis in range(3)])
        native[name] = endpoints
    weights = json.loads((source/"makehuman/data/rigs/default_weights.mhw").read_text())["weights"]
    return vertices, groups["body"], native, weights
