"""Map each skinned garment vertex to the subdivided reference surface using barycentric coordinates."""
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

SUFFIX = ".gymref"
BODY = "body.surface.continuous-candidate"
# Rest surface used for the mapping: fabric tension + subdivision (garments); subdivision and
# displacement relief (body).
REST_KEEP = {"garment": {"SMOOTH", "SUBSURF"}, "body": {"SUBSURF", "DISPLACE"}}


def keep_references(scene):
    """Copy the body and each garment that has a strap shrinkwrap, before anything changes them.
    The body's render surface (subdivided, with relief) is what the straps hug, so the 3D body is
    put on that surface too; otherwise the coarser cage bulges through strap edges."""
    refs = {}
    for obj in list(scene.objects):
        if obj.type != "MESH" or obj.name.endswith(SUFFIX):
            continue
        strapped = obj.name.startswith("clothing") and any(m.type == "SHRINKWRAP" for m in obj.modifiers)
        if not (strapped or obj.name == BODY):
            continue
        ref = obj.copy()
        ref.data = obj.data.copy()
        ref.name = obj.name + SUFFIX
        ref.hide_render = True
        scene.collection.objects.link(ref)
        hem = ref.modifiers.get("Hem thickness")
        if hem is not None:
            hem.show_viewport = False
        refs[obj.name] = ref
    return refs


def _evaluated(obj, dg):
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    tris = [tuple(p.vertices) for p in mesh.polygons]
    ev.to_mesh_clear()
    return co.reshape(-1, 3), tris


def build_mapping(garment, ref, scene):
    """Barycentric location of every GLB garment vertex on the reference's rest surface."""
    saved = {m.name: m.show_viewport for m in ref.modifiers}
    keep = REST_KEEP["body" if garment.name == BODY else "garment"]
    for m in ref.modifiers:
        if m.type not in keep:
            m.show_viewport = False
    blocks = list(ref.data.shape_keys.key_blocks)[1:] if ref.data.shape_keys else []
    muted = [kb.mute for kb in blocks]
    for kb in blocks:  # rest surface without pose shape keys (hip flexion etc.), like the GLB basis
        kb.mute = True
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    rest, polys = _evaluated(ref, dg)
    for m in ref.modifiers:
        m.show_viewport = saved[m.name]
    for kb, was in zip(blocks, muted):
        kb.mute = was
    tris = []
    for p in polys:
        tris += [(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)]
    tris = np.array(tris)
    tree = BVHTree.FromPolygons([tuple(v) for v in rest], tris.tolist())
    base = garment.data.shape_keys.key_blocks[0].data if garment.data.shape_keys else garment.data.vertices
    idx = np.empty((len(base), 3), dtype=np.int64)
    bary = np.empty((len(base), 3))
    worst = 0.0
    for i, v in enumerate(base):
        loc, _, face, dist = tree.find_nearest(v.co)
        a, b, c = (rest[j] for j in tris[face])
        w = barycentric_transform(loc, a, b, c, (1, 0, 0), (0, 1, 0), (0, 0, 1))
        idx[i], bary[i] = tris[face], (w.x, w.y, w.z)
        worst = max(worst, dist)
    return {"idx": idx, "bary": bary, "restGapMm": round(worst * 1000, 2)}


def reference_coords(ref, dg, mapping):
    posed, _ = _evaluated(ref, dg)
    return (posed[mapping["idx"]] * mapping["bary"][..., None]).sum(axis=1)


def drop_references(refs):
    for ref in refs.values():
        mesh = ref.data
        bpy.data.objects.remove(ref)
        bpy.data.meshes.remove(mesh)
