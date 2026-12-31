import subprocess

import bpy
from mathutils.bvhtree import BVHTree

from engine.brand import transform_cli
from engine.paths import CREDIT
from garment_smooth import apply_deferred, smooth_garments
from pose_correctives import bake_pose_correctives, validate
from glb_prune import prune, stamp
from shorts_rise import raise_shorts, retint, snapshot
from garment_reference import drop_references, keep_references
from equipment_brand import brand_equipment

SMOOTH_ITERATIONS = 6
MASKS = {"body.surface.continuous-candidate": ("EV.mask.primary", "EV.mask.supporting"),
         "clothing.shorts.fitted": ("EV.shorts.primary", "EV.shorts.supporting"),
         "clothing.sports_bra.fitted": ("EV.bra.primary", "EV.bra.supporting")}


def _smooth(mesh, values, iterations=SMOOTH_ITERATIONS):
    """Feather a per-vertex mask across mesh edges so highlight borders read as soft gradients
    on the unsubdivided GLB mesh instead of jagged triangle steps (3D viewer only)."""
    nbrs = [[] for _ in mesh.vertices]
    for e in mesh.edges:
        a, b = e.vertices
        nbrs[a].append(b)
        nbrs[b].append(a)
    vals = list(values)
    for _ in range(iterations):
        vals = [0.45 * v + 0.55 * (sum(vals[j] for j in nb) / len(nb)) if nb else v
                for v, nb in zip(vals, nbrs)]
    peak = max(vals) or 1.0
    return [min(1.0, v / peak) for v in vals]


GARMENTS = ("clothing.sports_bra.fitted", "clothing.shorts.fitted")
# How far inside a garment's open edge hidden skin must stay. The body and bra both follow the
# render surfaces (garment_reference), so near bra edges skin is kept (hiding it left holes as the
# shoulder skin slid); at the waistband the flank skin slides up past the edge overhead.
EDGE_MARGIN = {"clothing.sports_bra.fitted": 0.02, "clothing.shorts.fitted": 0.022}
_EDGES = {}  # garment name -> KDTree of points along its open edges (hems, straps), rest pose


def capture_garment_edges(scene, step=0.003):
    """Sample each garment's open edges before smoothing/thickening closes them (solidify rims)."""
    from mathutils.kdtree import KDTree
    for name in GARMENTS:
        g = scene.objects.get(name)
        if g is None:
            continue
        count = {}
        for poly in g.data.polygons:
            for k in poly.edge_keys:
                count[k] = count.get(k, 0) + 1
        pts = []
        for (a, b), c in count.items():
            if c != 1:
                continue
            pa, pb = g.matrix_world @ g.data.vertices[a].co, g.matrix_world @ g.data.vertices[b].co
            n = max(1, int((pb - pa).length / step))
            pts += [pa.lerp(pb, i / n) for i in range(n + 1)]
        tree = KDTree(len(pts))
        for i, co in enumerate(pts):
            tree.insert(co, i)
        tree.balance()
        _EDGES[name] = tree


def _covered_by_garments(scene, body, reach=0.012, margin=None):
    """Body vertices lying under the sports bra or shorts (rest pose, exported meshes) whose
    covering point is at least EDGE_MARGIN inside the garment's open edges, so the hidden patch
    always ends under the fabric. The viewer discards these skin fragments, so skin cannot poke
    through tight clothing. (A topological erosion of the coarse body mesh used to remove the
    whole mask under narrow straps, letting the shoulders show through.)"""
    trees = []
    for name in GARMENTS:
        g = scene.objects.get(name)
        if g is None:
            continue
        verts = [g.matrix_world @ v.co for v in g.data.vertices]
        trees.append((BVHTree.FromPolygons(verts, [tuple(p.vertices) for p in g.data.polygons]), _EDGES.get(name),
                      EDGE_MARGIN[name] if margin is None else margin))
    covered = [False] * len(body.data.vertices)
    for v in body.data.vertices:
        co = body.matrix_world @ v.co
        for tree, edges, need in trees:
            hit = tree.find_nearest(co, reach)[0]
            if hit is not None and (edges is None or edges.find(hit)[2] >= need):
                covered[v.index] = True
                break
    return covered


def refresh_hidden(scene):
    """Recompute the covered-skin flag against the smoothed garments (their hems and straps
    sit slightly inside the base mesh after subdivision)."""
    body = scene.objects["body.surface.continuous-candidate"]
    attr = body.data.color_attributes["EV.muscle"]
    flat = [0.0] * (len(body.data.vertices) * 4)
    attr.data.foreach_get("color", flat)
    hidden = _covered_by_garments(scene, body, reach=0.009)
    for i, h in enumerate(hidden):
        flat[i * 4 + 2] = 1.0 if h else 0.0
    attr.data.foreach_set("color", flat)
    return sum(hidden)


def uncover_exposed_skin(scene, step=4, reach=0.014):
    """Show skin again wherever the shorts slide off it during the rep.

    The hidden patch is worked out in the rest pose. The male shorts are raised for 3D, so their
    waistband moves over the belly when he sits or leans, and hidden skin above it showed as dark
    notches. A vertex stays hidden only if cloth lies over it, and over the halfway point to every
    visible neighbour, in all sampled frames. Returns the number of vertices shown again.
    """
    body, shorts = (scene.objects[n] for n in ("body.surface.continuous-candidate", "clothing.shorts.fitted"))
    attr = body.data.color_attributes["EV.muscle"]
    flat = [0.0] * (len(body.data.vertices) * 4)
    attr.data.foreach_get("color", flat)
    hidden = {i for i in range(len(body.data.vertices)) if flat[i * 4 + 2] > 0.5}
    neighbours = {i: set() for i in hidden}
    for edge in body.data.edges:
        for i, j in (edge.vertices, reversed(edge.vertices)):
            if i in neighbours:
                neighbours[i].add(j)
    start, keep = scene.frame_current, set(hidden)
    # Pose both meshes as the 3D model does: skinning and shape keys only.
    shown = {m: m.show_viewport for obj in (body, shorts) for m in obj.modifiers}
    for m in shown:
        m.show_viewport = m.type == "ARMATURE"
    for frame in range(scene.frame_start, scene.frame_end + 1, step):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        skin, cloth = body.evaluated_get(graph), shorts.evaluated_get(graph)
        mesh = skin.to_mesh()
        if len(mesh.vertices) != len(body.data.vertices):
            raise ValueError("The posed body no longer matches the exported mesh")
        points = [skin.matrix_world @ v.co for v in mesh.vertices]
        normals = [(skin.matrix_world.to_3x3() @ v.normal).normalized() for v in mesh.vertices]
        skin.to_mesh_clear()
        cover = cloth.to_mesh()
        tree = BVHTree.FromPolygons([cloth.matrix_world @ v.co for v in cover.vertices],
                                    [tuple(f.vertices) for f in cover.polygons])
        cloth.to_mesh_clear()

        def covered(point, normal):
            return tree.ray_cast(point - normal * 0.004, normal, reach)[0] is not None

        changed = True
        while changed:
            exposed = {i for i in keep if not covered(points[i], normals[i]) or any(
                j not in keep and not covered((points[i] + points[j]) / 2, (normals[i] + normals[j]).normalized())
                for j in neighbours[i])}
            keep -= exposed
            changed = bool(exposed)
    for m, state in shown.items():
        m.show_viewport = state
    scene.frame_set(start)
    for i in hidden - keep:
        flat[i * 4 + 2] = 0.0
    attr.data.foreach_set("color", flat)
    return len(hidden) - len(keep)


def add_muscle_colours(scene):
    painted = {}
    for name, (pri_name, sup_name) in MASKS.items():
        obj = scene.objects.get(name)
        if obj is None or pri_name not in obj.data.attributes:
            continue
        mesh = obj.data
        n = len(mesh.vertices)
        pri, sup = [0.0] * n, [0.0] * n
        mesh.attributes[pri_name].data.foreach_get("value", pri)
        mesh.attributes[sup_name].data.foreach_get("value", sup)
        pri, sup = _smooth(mesh, pri), _smooth(mesh, sup)
        attr = mesh.color_attributes.get("EV.muscle") or mesh.color_attributes.new("EV.muscle", "FLOAT_COLOR", "POINT")
        hidden = (_covered_by_garments(scene, obj, reach=0.012, margin=0.0) if name.startswith("body")
                  else [False] * n)
        flat = []
        for p, s, h in zip(pri, sup, hidden):
            flat += (p, s, 1.0 if h else 0.0, 1.0)
        attr.data.foreach_set("color", flat)
        mesh.color_attributes.active_color = attr
        painted[name] = {"primaryVerts": sum(v > 0.5 for v in pri), "supportingVerts": sum(v > 0.5 for v in sup),
                         "hiddenUnderClothing": sum(hidden)}
    return painted


def meshopt(path):
    """Compress with meshopt (keeps vertex order, compresses morph targets). 16-bit positions and
    weights: 8-bit weights left visible steps where 4 bones meet over the shoulders."""
    tmp = path.with_suffix(".meshopt.glb")
    subprocess.run([transform_cli(), "meshopt", str(path), str(tmp),
                    "--quantize-weight", "16", "--quantize-position", "16", "--quantize-normal", "12"],
                   check=True)
    before = path.stat().st_size
    tmp.replace(path)
    return {"bytesBefore": before, "bytesAfter": path.stat().st_size}


def export(asset_id, gender, out_dir):
    scene = bpy.context.scene
    capture_garment_edges(scene)
    add_muscle_colours(scene)
    if gender == "male":
        shorts = scene.objects.get("clothing.shorts.fitted")
        before = snapshot(shorts)
        raise_shorts(scene)
        retint(shorts, before)
    refs = keep_references(scene)
    smooth_garments(scene)
    bake_pose_correctives(scene, refs=refs)
    drop_references(refs)
    print("Pose errors (mm)", validate(scene))
    apply_deferred(scene)
    refresh_hidden(scene)
    if gender == "male":
        uncover_exposed_skin(scene)
    brand_equipment(scene)  # logos on the plates, pads and machines
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if obj.type in {"CAMERA", "LIGHT"} or obj.name in {"StudioFloor", "Plane"} or obj.is_shadow_catcher:
            continue
        obj.select_set(True)
    out = out_dir / f"{asset_id}-{gender}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(out), export_format="GLB", use_selection=True,
        export_draco_mesh_compression_enable=False,  # Draco reorders vertices under the morph targets
        export_animations=True, export_frame_range=True, export_force_sampling=True,
        export_def_bones=True, export_lights=False, export_cameras=False,
        export_vertex_color="ACTIVE", export_all_vertex_colors=False)
    prune(out)
    sizes = meshopt(out)
    stamp(out, CREDIT)
    print(out.name, sizes, flush=True)
