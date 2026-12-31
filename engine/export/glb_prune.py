"""Zero the normal deltas of the pose-corrective morph targets of a GLB and repack it.

The body's corrective keys move skin by millimetres, so their normal deltas change shading
imperceptibly but doubled their size. Garments keep theirs: pulling a strap onto the shoulder
rotates the fabric, and without normal deltas it shades as crumpled. The exported normals of the keys (hip flexion,
squat seat and so on) are kept. Unused accessors and buffer views are removed, and every
reference is remapped. Plain Python, no Blender needed.
"""
import json
import struct
from pathlib import Path


def _read(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + n])
    off = 20 + n
    blen = struct.unpack_from("<I", raw, off)[0]
    return gltf, raw[off + 8:off + 8 + blen]


def _write(path, gltf, binary):
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(text), 0x4E4F534A)
                           + text + struct.pack("<II", len(binary), 0x004E4942) + binary)


def _accessor_refs(gltf):
    """Yield (container, key) pairs that hold an accessor index."""
    for mesh in gltf.get("meshes", []):
        for prim in mesh["primitives"]:
            for k in prim["attributes"]:
                yield prim["attributes"], k
            if "indices" in prim:
                yield prim, "indices"
            for t in prim.get("targets", []):
                for k in t:
                    yield t, k
    for anim in gltf.get("animations", []):
        for s in anim["samplers"]:
            yield s, "input"
            yield s, "output"
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            yield skin, "inverseBindMatrices"


def _view_refs(gltf):
    for acc in gltf.get("accessors", []):
        if "bufferView" in acc:
            yield acc, "bufferView"
        if "sparse" in acc:
            yield acc["sparse"]["indices"], "bufferView"
            yield acc["sparse"]["values"], "bufferView"
    for img in gltf.get("images", []):
        if "bufferView" in img:
            yield img, "bufferView"
    for mesh in gltf.get("meshes", []):
        for prim in mesh["primitives"]:
            ext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
            if ext:
                yield ext, "bufferView"


def stamp(path, credit):
    """Write the credit into the file's own copyright field, so it travels with the model."""
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + size])
    gltf["asset"]["copyright"] = credit
    text = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    rest = raw[20 + size:]
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(rest)) + struct.pack("<I4s", len(text), b"JSON")
                     + text + rest)


def prune(path, prefix="pose_fix.", keep_meshes=("Racerback", "clothing")):
    gltf, binary = _read(path)
    dropped, zeros = 0, {}
    for mesh in gltf.get("meshes", []):
        names = mesh.get("extras", {}).get("targetNames", [])
        for prim in mesh["primitives"]:
            for name, target in zip(names, prim.get("targets", [])):
                acc = gltf["accessors"][target.get("NORMAL", 0)]
                if not name.startswith(prefix) or "NORMAL" not in target or ("bufferView" not in acc and "sparse" not in acc):
                    continue
                if any(mesh.get("name", "").startswith(k) for k in keep_meshes):
                    continue  # garments keep their corrective normals: the straps rotate a lot
                # Point at an all-zero accessor (no buffer data) rather than deleting the normal:
                # three.js substitutes the base normal for a missing morph normal, which would
                # rescale normals by (1 + weight) on these relative targets.
                count = acc["count"]
                if count not in zeros:
                    zeros[count] = len(gltf["accessors"])
                    gltf["accessors"].append({"componentType": 5126, "count": count, "type": "VEC3"})
                target["NORMAL"] = zeros[count]
                dropped += 1
    used = sorted({c[k] for c, k in _accessor_refs(gltf)})
    amap = {old: new for new, old in enumerate(used)}
    gltf["accessors"] = [gltf["accessors"][i] for i in used]
    for c, k in _accessor_refs(gltf):
        c[k] = amap[c[k]]
    views = sorted({c[k] for c, k in _view_refs(gltf)})
    vmap, out = {}, bytearray()
    for new, old in enumerate(views):
        bv = gltf["bufferViews"][old]
        out += b"\0" * (-len(out) % 4)
        start = bv.get("byteOffset", 0)
        chunk = binary[start:start + bv["byteLength"]]
        bv["byteOffset"] = len(out)
        out += chunk
        vmap[old] = new
    gltf["bufferViews"] = [gltf["bufferViews"][i] for i in views]
    for c, k in _view_refs(gltf):
        c[k] = vmap[c[k]]
    gltf["buffers"] = [{"byteLength": len(out) + (-len(out) % 4)}]
    before = Path(path).stat().st_size
    _write(path, gltf, bytes(out))
    return {"normalTargetsDropped": dropped, "bytesBefore": before, "bytesAfter": Path(path).stat().st_size}
