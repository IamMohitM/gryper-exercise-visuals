"""Raise the waistband with a tapered offset and copy skin weights to keep it fitted during motion."""
from collections import Counter
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SHORTS, BODY = "clothing.shorts.fitted", "body.surface.continuous-candidate"
LIFT_FRONT, LIFT_BACK = 0.06, 0.03     # metres at the top edge
BAND = 0.13                            # lift fades to zero this far below the top edge


def _top_edge(mesh):
    count = Counter(k for p in mesh.polygons for k in p.edge_keys)
    boundary = {v for k, c in count.items() if c == 1 for v in k}
    top_z = max(mesh.vertices[i].co.z for i in boundary)
    return [mesh.vertices[i].co.copy() for i in boundary if mesh.vertices[i].co.z > top_z - 0.08]


def _smooth_field(mesh, moved, tree, to_body, to_shorts, iterations=40, clearance=0.0015):
    """Average each lifted vertex's displacement with its neighbours (projection onto the curved
    lower back can send neighbouring rows to different spots and leave a ragged edge), then make
    sure nothing ends up inside the skin."""
    nbrs = {i: [] for i in moved}
    for e in mesh.edges:
        a, b = e.vertices
        if a in nbrs:
            nbrs[a].append(b)
        if b in nbrs:
            nbrs[b].append(a)
    zero = Vector()
    field = dict(moved)
    for _ in range(iterations):
        field = {i: (field[i] + sum((field.get(j, zero) for j in nb), Vector())) / (1 + len(nb)) if nb else field[i]
                 for i, nb in nbrs.items()}
    out = {}
    for i, off in field.items():
        p = to_body @ (mesh.vertices[i].co + off)
        hit, normal, _, _ = tree.find_nearest(p)
        inside = (p - hit).dot(normal)
        p0 = to_body @ mesh.vertices[i].co
        h0, n0, _, _ = tree.find_nearest(p0)
        was_outside = (p0 - h0).dot(n0) > 0
        if was_outside and inside < clearance:
            p = hit + normal * clearance
        out[i] = (to_shorts @ p) - mesh.vertices[i].co
    return out


def raise_shorts(scene):
    shorts, body = scene.objects.get(SHORTS), scene.objects.get(BODY)
    if shorts is None or body is None:
        return {}
    mesh, bmesh_ = shorts.data, body.data
    to_body = body.matrix_world.inverted() @ shorts.matrix_world
    to_shorts = to_body.inverted()
    tree = BVHTree.FromPolygons([v.co for v in bmesh_.vertices], [tuple(p.vertices) for p in bmesh_.polygons])
    ys = [v.co.y for v in mesh.vertices]
    y_mid, y_span = (max(ys) + min(ys)) / 2, (max(ys) - min(ys)) / 2
    top = _top_edge(mesh)

    def lift(co):
        near = min(top, key=lambda t: (t.x - co.x) ** 2 + (t.y - co.y) ** 2)
        below = near.z - co.z
        if below >= BAND:
            return 0.0
        front = min(1.0, max(0.0, (y_mid - co.y) / y_span))  # -y is the front
        amount = LIFT_BACK + (LIFT_FRONT - LIFT_BACK) * front
        return amount * (1.0 - max(0.0, below) / BAND) ** 1.5

    moved = {}
    for v in mesh.vertices:
        dz = lift(v.co)
        if dz <= 0.0005:
            continue
        p0 = to_body @ v.co
        hit0, normal0, _, _ = tree.find_nearest(p0)
        signed = (p0 - hit0).dot(normal0)  # keep the waistband's inward-turned lip inside
        hit, normal, _, _ = tree.find_nearest(p0 + Vector((0, 0, dz)))
        moved[v.index] = (to_shorts @ (hit + normal * signed)) - v.co
    moved = _smooth_field(mesh, moved, tree, to_body, to_shorts)
    blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else [mesh]
    for kb in blocks:
        data = kb.data if mesh.shape_keys else kb.vertices
        for i, off in moved.items():
            data[i].co += off
    if mesh.shape_keys:
        for i, off in moved.items():
            mesh.vertices[i].co += off

    # Bone weights from the skin under each lifted vertex (inverse-distance over 3 neighbours).
    kd = KDTree(len(bmesh_.vertices))
    for bv in bmesh_.vertices:
        kd.insert(bv.co, bv.index)
    kd.balance()
    bones = {b.name for b in body.find_armature().data.bones} if body.find_armature() else set()
    bgroups = {g.index: g.name for g in body.vertex_groups if g.name in bones}
    for i in moved:
        near = kd.find_n(to_body @ mesh.vertices[i].co, 3)
        total = sum(1.0 / (d + 1e-4) for _, _, d in near)
        weights = Counter()
        for _, j, d in near:
            for g in bmesh_.vertices[j].groups:
                if g.group in bgroups:
                    weights[bgroups[g.group]] += g.weight * (1.0 / (d + 1e-4)) / total
        for g in shorts.vertex_groups:
            if g.name in bones:
                g.remove([i])
        for name, w in weights.items():
            group = shorts.vertex_groups.get(name) or shorts.vertex_groups.new(name=name)
            group.add([i], w, "REPLACE")
    return {"liftedVertices": len(moved), "liftFrontMm": LIFT_FRONT * 1000, "liftBackMm": LIFT_BACK * 1000,
            "maxMoveMm": round(max((o.length for o in moved.values()), default=0) * 1000, 1)}


def retint(obj, original):
    """Re-sample the shorts' muscle colour from the original (pre-lift) vertex positions, so the
    highlight stays on the same body location after the band moves up."""
    attr = obj.data.color_attributes.get("EV.muscle")
    if attr is None or not original:
        return
    cos, cols = original
    kd = KDTree(len(cos))
    for i, co in enumerate(cos):
        kd.insert(co, i)
    kd.balance()
    flat = []
    for v in obj.data.vertices:
        _, j, _ = kd.find(v.co)
        flat += cols[j]
    attr.data.foreach_set("color", flat)


def snapshot(obj):
    attr = obj.data.color_attributes.get("EV.muscle") if obj else None
    if attr is None:
        return None
    flat = [0.0] * (len(obj.data.vertices) * 4)
    attr.data.foreach_get("color", flat)
    return [v.co.copy() for v in obj.data.vertices], [flat[i:i + 4] for i in range(0, len(flat), 4)]
