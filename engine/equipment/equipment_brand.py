import math
import re

import bpy
from mathutils import Matrix, Vector

from engine.brand import CONFIG, KEYS

FONT = CONFIG["font"]
LIFT = 0.0008
INKS = {"equipment.brand." + k: CONFIG["colors"]["equipment"][k] for k in KEYS}
MARK = CONFIG["mark"] or {"viewBox": [32, 20], "shapes": []}
CAP = 0.70  # Space Grotesk cap height in em

# (object name, how to brand it). Text on "sides" faces +-X, "ends" faces +-Y, in the object's own axes.
RULES = (
    (r"(Barbell|Sled) plate\.\w+(\.\d)?|Thrust weight plate\.\d", "disc"),
    (r"Dumbbell weight\.[LR]\.\d", "dumbbell"),
    (r".* tower top|.* header", "beam"),
    (r"Pull-up post\.[LR]", "post-front"),
    (r"(Lat|Row|Pulldown|Pushdown|Crunch|Cable) tower\.[LR]|Rail upper support\.[LR]", "post"),
    (r"Press bench back pad|Backrest", "upright"),
    (r"Thrust footplate", "deck"),
    (r"Seat", "front"),  # leg press: the backrest covers the sides
    (r".*[Bb]ench pad|Row bench|Curl prone pad|.* seat|Calf step block|Calf shoulder pad\.[LR]", "pad"),
    (r"Rack base\.[LR]", "rail"),
)


def _linear(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels] + [1.0]


def _materials():
    out = []
    for name, colour in INKS.items():
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            bsdf.inputs["Base Color"].default_value = _linear(colour)
            bsdf.inputs["Roughness"].default_value = 0.55
            bsdf.inputs["Metallic"].default_value = 0.0
            mat.diffuse_color = _linear(colour)
        out.append(mat)
    return out


def _glyph(char):
    """Flat mesh data for one letter: vertices, faces and advance width, in em."""
    curve = bpy.data.curves.new("ev.brand.glyph", "FONT")
    curve.font = bpy.data.fonts.load(str(FONT), check_existing=True)
    curve.body, curve.size, curve.resolution_u, curve.fill_mode = char, 1.0, 4, "FRONT"
    obj = bpy.data.objects.new("ev.brand.glyph", curve)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    verts = [(v.co.x, v.co.y) for v in mesh.vertices]
    faces = [tuple(p.vertices) for p in mesh.polygons]
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.curves.remove(curve)
    return verts, faces, max((x for x, _ in verts), default=0.25)  # a space has no outline


def _letters():
    """wordmark as positioned letters: (vertices, faces, x offset), plus total width, in em."""
    out, x = [], 0.0
    for char in CONFIG["wordmark"]:
        verts, faces, width = _glyph(char)
        out.append((verts, faces, x))
        x += width + 0.2
    return out, x - 0.2


def _rounded(x, y, w, h, r, steps=4):
    pts = []
    for cx, cy, a0 in ((x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180), (x + w - r, y + r, 270)):
        pts += [(cx + r * math.cos(math.radians(a0 + 90 * i / steps)), cy + r * math.sin(math.radians(a0 + 90 * i / steps)))
                for i in range(steps + 1)]
    return pts


class _Sheet:
    """Collects flat shapes (z = 0, facing +Z) into one mesh with the three brand colours."""

    def __init__(self):
        self.verts, self.faces, self.slots = [], [], []

    def add(self, points, faces, slot):
        base = len(self.verts)
        self.verts += [(x, y, 0.0) for x, y in points]
        self.faces += [tuple(base + i for i in f) for f in faces]
        self.slots += [slot] * len(faces)

    def mark(self, cx, cy, width):
        vw, vh = MARK["viewBox"]
        shapes = MARK["shapes"]
        if not shapes:
            return
        s = width / (max(a["x"] + a["w"] for a in shapes) - min(a["x"] for a in shapes))
        for shape in shapes:
            x, y, w, h, r = (shape[k] for k in ("x", "y", "w", "h", "r"))
            slot = KEYS.index(shape["color"])
            pts = _rounded(cx + (x - vw / 2) * s, cy + (vh / 2 - y - h) * s, w * s, h * s, r * s)
            self.add(pts, [tuple(range(len(pts)))], slot)

    def mesh(self, name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        for mat in _materials():
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.update()
        return mesh


def _cached(name, build):
    mesh = bpy.data.meshes.get(name)
    if mesh is None:
        sheet = _Sheet()
        extra = build(sheet) or {}
        mesh = sheet.mesh(name)
        xs, ys = [v[0] for v in sheet.verts], [v[1] for v in sheet.verts]
        mesh["w"], mesh["h"] = max(xs) - min(xs), max(ys) - min(ys)
        for k, v in extra.items():
            mesh[k] = v
    return mesh


def _lockup():
    """Mark + wordmark on one line, centred, cap height 1."""
    def build(sheet):
        letters, width = _letters()
        s = 1 / CAP
        mark_w, gap = 2.9, 0.62
        total = mark_w + gap + width * s
        sheet.mark(-total / 2 + mark_w / 2, 0.0, mark_w)
        x0 = -total / 2 + mark_w + gap
        for verts, faces, x in letters:
            sheet.add([(x0 + (x + a) * s, b * s - 0.5) for a, b in verts], faces, 0)
    return _cached("ev.brand.lockup", build)


def _disc():
    """Plate face at radius 1: wordmark around the top and bottom, the mark left and right, iris ring."""
    def build(sheet):
        letters, width = _letters()
        r0, cap = 0.60, 0.17
        s = cap / CAP
        # A long name would run into its copy on the other half of the plate, so shrink it to fit.
        fit = min(1.0, 2.6 * (r0 + cap / 2) / (width * s))
        s, r0 = s * fit, r0 + cap * (1 - fit) / 2
        cap *= fit
        for turn in (0.0, math.pi):
            for verts, faces, x in letters:
                if not verts:
                    continue
                centre = max(a for a, _ in verts) / 2
                angle = turn - (x + centre - width / 2) * s / (r0 + cap / 2)
                c, n = math.cos(angle), math.sin(angle)
                sheet.add([((a - centre) * s * c - (r0 + b * s) * n, (a - centre) * s * n + (r0 + b * s) * c)
                           for a, b in verts], faces, 0)
        steps = 96
        ring = [(r * math.cos(2 * math.pi * i / steps), r * math.sin(2 * math.pi * i / steps))
                for r in (0.875, 0.905) for i in range(steps)]
        sheet.add(ring, [(i, steps + i, steps + (i + 1) % steps, (i + 1) % steps) for i in range(steps)], 1)
    return _cached("ev.brand.disc", build)


def _cap_mark():
    """Dumbbell end: the mark at width 1 (drawn in ink and iris, readable on the dark head)."""
    return _cached("ev.brand.mark", lambda sheet: sheet.mark(0.0, 0.0, 1.0))


def _ring():
    def build(sheet):
        steps = 72
        pts = [(r * math.cos(2 * math.pi * i / steps), r * math.sin(2 * math.pi * i / steps))
               for r in (0.93, 1.0) for i in range(steps)]
        sheet.add(pts, [(i, steps + i, steps + (i + 1) % steps, (i + 1) % steps) for i in range(steps)], 1)
    return _cached("ev.brand.ring", build)


def _bounds(obj):
    xs, ys, zs = zip(*obj.bound_box)
    lo, hi = Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))
    return (lo + hi) / 2, hi - lo


def _place(obj, mesh, normal, up, scale, along=0.0, rise=0.0, lift=LIFT):
    """Put a flat logo on the face of obj's bounding box that points along `normal` (object axes)."""
    centre, size = _bounds(obj)
    right = up.cross(normal)
    pos = centre + normal * (abs(size.dot(Vector(map(abs, normal)))) / 2 + lift) + right * along + up * rise
    decal = bpy.data.objects.new(f"Brand {obj.name}", mesh)
    for col in obj.users_collection:
        col.objects.link(decal)
    decal.parent = obj
    decal.matrix_parent_inverse = Matrix.Identity(4)
    decal.matrix_local = (Matrix.Translation(pos)
                          @ Matrix((right, up, normal)).transposed().to_4x4()
                          @ Matrix.Scale(scale, 4))
    return decal


def _text(obj, normal, up, fill_h, fill_w=0.72, along=0.0, rise=0.0):
    _, size = _bounds(obj)
    right = up.cross(normal)
    height, length = abs(size.dot(Vector(map(abs, up)))), abs(size.dot(Vector(map(abs, right))))
    mesh = _lockup()
    return _place(obj, mesh, normal, up, min(height * fill_h, length * fill_w / mesh["w"]), along * length, rise * height)


X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def _brand(obj, kind):
    _, size = _bounds(obj)
    outward = X if obj.matrix_world.translation.x >= 0 else -X
    if kind == "disc":
        # Both faces: the outer one reads from the side, the inner one from behind the bar.
        for normal in (X, -X):
            _place(obj, _disc(), normal, Z, size.z / 2)
    elif kind == "dumbbell":
        normal = X if obj.location.x > 0 else -X
        cap = bpy.context.scene.objects.get(obj.name.replace("weight", "cap"))
        _place(obj, _ring(), normal, Z, size.z / 2 * 0.80)
        if cap is not None:
            _place(cap, _cap_mark(), normal, Z, 0.044)
    elif kind == "beam":
        for normal in ((Y, -Y) if size.x >= size.y else (X, -X)):
            _text(obj, normal, Z, 0.52, 0.80)
    elif kind in ("post", "post-front"):
        faces = (outward, -Y) if kind == "post-front" else (outward,)
        for normal in faces:
            # Reads bottom to top, a little above the middle.
            _text(obj, normal, Z.cross(normal), 0.50, 0.30, along=0.12)
    elif kind == "rail":
        _text(obj, outward, Z, 0.50, 0.5)
    elif kind == "upright":
        _text(obj, Y, Z, 0.30, 0.74, rise=0.43)  # behind the lifter, above the frame
    elif kind == "front":
        _text(obj, -Y, Z, 0.36, 0.62)
    elif kind == "deck":
        _text(obj, Z, Y, 0.12, 0.42, rise=-0.38)  # on the floor plate, ahead of the toes
    elif kind == "pad":
        for normal, length in ((X, size.y), (-X, size.y), (Y, size.x), (-Y, size.x)):
            if length > 0.26 and size.z < length:
                _text(obj, normal, Z, 0.36, 0.62)


def brand_equipment(scene):
    """Add logos to every known piece of equipment in the open scene; returns {name: count}."""
    bpy.context.view_layer.update()
    apply_colors(scene)
    if not CONFIG["show"]["equipment"]:
        return {}
    done = {}
    for obj in [o for o in scene.objects if o.type == "MESH" and not o.name.startswith("Brand ")]:
        for pattern, kind in RULES:
            if re.fullmatch(pattern, obj.name):
                before = len(obj.children)
                _brand(obj, kind)
                done[obj.name] = kind if len(obj.children) >= before else None
                break
    bpy.context.view_layer.update()
    return done


def apply_colors(scene):
    colors = CONFIG["garments"]
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.active_material:
            continue
        key = {"clothing.shorts.fitted": "shorts", "clothing.sports_bra.fitted": "top"}.get(obj.name)
        if any(kind in ("disc", "dumbbell") and re.fullmatch(pattern, obj.name) for pattern, kind in RULES):
            key = "plates"
        if not colors.get(key):
            continue
        mat = obj.active_material.copy()
        obj.active_material = mat
        mat.diffuse_color = _linear(colors[key])
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Base Color"].default_value = mat.diffuse_color
