import math

import bpy

from environments import _link, _make_box


def materials():
    def principled(name, color, rough, metal=0.0):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        b = mat.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = color
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        return mat

    return {
        "frame": principled("gym.frame", (0.016, 0.017, 0.019, 1.0), 0.42, 0.55),
        "rubber": principled("gym.rubber", (0.010, 0.010, 0.011, 1.0), 0.68),
        "chrome": principled("gym.chrome", (0.62, 0.63, 0.65, 1.0), 0.18, 1.0),
        "pad": principled("gym.pad", (0.020, 0.021, 0.023, 1.0), 0.55),
        "stack": principled("gym.stack", (0.20, 0.20, 0.21, 1.0), 0.35, 0.9),
        "ball": principled("gym.ball", (0.012, 0.012, 0.013, 1.0), 0.80),
    }


def _cyl(col, name, r, depth, loc, rot, mat, verts=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, vertices=verts, location=loc, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return _link(col, obj)


def _sphere(col, name, r, loc, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=24, ring_count=12, location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return _link(col, obj)


def _torus(col, name, R, r, loc, rot, mat):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=24,
                                     minor_segments=10, location=loc, rotation=rot)
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return _link(col, obj)


def _rot_xy(dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return dx * c - dy * s, dx * s + dy * c


def plate_tree(col, m, x, y, yaw=0.0):
    """Vertical plate tree with bumper plates facing into the room."""
    _make_box(col, "Prop_PlateTree_Base", (0.7, 0.5, 0.06), (x, y, 0.03), m["frame"])
    _make_box(col, "Prop_PlateTree_Post", (0.07, 0.07, 1.55), (x, y, 0.80), m["frame"])
    face_rot = (math.pi / 2, 0.0, yaw)
    for i, (z, r) in enumerate(((0.32, 0.225), (0.80, 0.225), (1.26, 0.20))):
        for side in (-1, 1):
            ox, oy = _rot_xy(0.0, -0.09 * side, yaw)
            _cyl(col, f"Prop_Plate_{i}_{side}", r, 0.065, (x + ox, y + oy, z), face_rot, m["rubber"], 48)
            _cyl(col, f"Prop_PlateHub_{i}_{side}", 0.05, 0.07, (x + ox * 1.05, y + oy * 1.05, z),
                 face_rot, m["chrome"], 24)


def flat_bench(col, m, x, y, yaw=0.0):
    pad = _make_box(col, "Prop_Bench_Pad", (1.20, 0.30, 0.08), (x, y, 0.44), m["pad"], bevel=0.02)
    pad.rotation_euler[2] = yaw
    for sx in (-0.48, 0.48):
        dx, dy = _rot_xy(sx, 0.0, yaw)
        leg = _make_box(col, f"Prop_Bench_Leg_{sx:+.1f}", (0.06, 0.36, 0.40), (x + dx, y + dy, 0.20), m["frame"])
        leg.rotation_euler[2] = yaw
    rail = _make_box(col, "Prop_Bench_Rail", (0.96, 0.06, 0.06), (x, y, 0.36), m["frame"])
    rail.rotation_euler[2] = yaw


def cable_station(col, m, x, y, yaw=0.0):
    """Functional trainer: two columns, top beam, weight stacks and guide rods."""
    for side in (-1, 1):
        dx, dy = _rot_xy(side * 0.62, 0.0, yaw)
        cx, cy = x + dx, y + dy
        _make_box(col, f"Prop_Cable_Col_{side}", (0.12, 0.12, 2.25), (cx, cy, 1.125), m["frame"])
        _make_box(col, f"Prop_Cable_Stack_{side}", (0.30, 0.16, 0.55), (cx, cy, 0.30), m["stack"], bevel=0.004)
        for rx in (-0.09, 0.09):
            rdx, rdy = _rot_xy(rx, 0.0, yaw)
            _cyl(col, f"Prop_Cable_Rod_{side}_{rx:+.2f}", 0.008, 1.9, (cx + rdx, cy + rdy, 1.0),
                 (0, 0, 0), m["chrome"], 12)
    beam = _make_box(col, "Prop_Cable_Beam", (1.40, 0.14, 0.12), (x, y, 2.28), m["frame"])
    beam.rotation_euler[2] = yaw
    _make_box(col, "Prop_Cable_Base", (1.50, 0.55, 0.05), (x, y, 0.025), m["frame"]).rotation_euler[2] = yaw
    bar = _cyl(col, "Prop_Cable_Bar", 0.014, 0.9, (x, y, 1.15), (0, math.pi / 2, yaw), m["chrome"], 16)
    bar.rotation_mode = "XYZ"


def pullup_tower(col, m, x, y, yaw=0.0):
    """Knee-raise / dip / pull-up tower silhouette."""
    for side in (-1, 1):
        dx, dy = _rot_xy(side * 0.42, 0.0, yaw)
        _make_box(col, f"Prop_Tower_Up_{side}", (0.08, 0.08, 2.30), (x + dx, y + dy, 1.15), m["frame"])
        fdx, fdy = _rot_xy(side * 0.42, -0.45, yaw)
        _make_box(col, f"Prop_Tower_Foot_{side}", (0.08, 1.10, 0.06), (x + dx, y + dy - 0.2, 0.03),
                  m["frame"]).rotation_euler[2] = yaw
        _make_box(col, f"Prop_Tower_Dip_{side}", (0.06, 0.50, 0.06), (x + fdx, y + fdy, 1.20),
                  m["frame"]).rotation_euler[2] = yaw
    _make_box(col, "Prop_Tower_Back", (0.40, 0.08, 0.55), (x, y, 1.35), m["pad"], bevel=0.02).rotation_euler[2] = yaw
    _make_box(col, "Prop_Tower_Top", (1.30, 0.07, 0.07), (x, y - 0.05, 2.30), m["frame"]).rotation_euler[2] = yaw


def rower(col, m, x, y, yaw=0.0):
    rail = _make_box(col, "Prop_Rower_Rail", (2.30, 0.10, 0.06), (x, y, 0.34), m["frame"])
    rail.rotation_euler[2] = yaw
    fdx, fdy = _rot_xy(1.05, 0.0, yaw)
    _cyl(col, "Prop_Rower_Fly", 0.27, 0.22, (x + fdx, y + fdy, 0.50), (math.pi / 2, 0, yaw), m["frame"], 40)
    sdx, sdy = _rot_xy(-0.2, 0.0, yaw)
    _make_box(col, "Prop_Rower_Seat", (0.30, 0.28, 0.06), (x + sdx, y + sdy, 0.42), m["pad"],
              bevel=0.02).rotation_euler[2] = yaw
    for ex in (-1.1, 0.7):
        ldx, ldy = _rot_xy(ex, 0.0, yaw)
        _make_box(col, f"Prop_Rower_Leg_{ex:+.1f}", (0.06, 0.50, 0.32), (x + ldx, y + ldy, 0.16),
                  m["frame"]).rotation_euler[2] = yaw


def kettlebell(col, m, name, x, y, z, s=1.0):
    _sphere(col, f"{name}_Bell", 0.11 * s, (x, y, z + 0.11 * s), m["ball"])
    _torus(col, f"{name}_Handle", 0.075 * s, 0.017 * s, (x, y, z + 0.235 * s), (math.pi / 2, 0, 0), m["ball"])


def kb_shelf(col, m, x, y, yaw=0.0):
    for i, z in enumerate((0.32, 0.78)):
        _make_box(col, f"Prop_Shelf_Tier_{i}", (1.30, 0.45, 0.04), (x, y, z), m["frame"]).rotation_euler[2] = yaw
    for sx in (-0.63, 0.63):
        dx, dy = _rot_xy(sx, 0.0, yaw)
        _make_box(col, f"Prop_Shelf_Side_{sx:+.1f}", (0.05, 0.45, 1.25), (x + dx, y + dy, 0.62),
                  m["frame"]).rotation_euler[2] = yaw
    for i, (ox, s) in enumerate(((-0.42, 0.85), (-0.12, 1.0), (0.18, 1.0), (0.45, 1.15))):
        dx, dy = _rot_xy(ox, 0.0, yaw)
        kettlebell(col, m, f"Prop_KB_{i}", x + dx, y + dy, 0.34, s)
    for i, ox in enumerate((-0.30, 0.25)):
        dx, dy = _rot_xy(ox, 0.0, yaw)
        _sphere(col, f"Prop_MedBall_{i}", 0.17, (x + dx, y + dy, 0.97), m["ball"])


def dumbbell_rack(col, m, x, y, yaw=0.0):
    for i, z in enumerate((0.45, 0.78)):
        _make_box(col, f"Prop_DBRack_Tier_{i}", (1.80, 0.34, 0.04), (x, y, z), m["frame"]).rotation_euler[2] = yaw
    for sx in (-0.88, 0.88):
        dx, dy = _rot_xy(sx, 0.0, yaw)
        _make_box(col, f"Prop_DBRack_Leg_{sx:+.1f}", (0.06, 0.40, 0.80), (x + dx, y + dy, 0.40),
                  m["frame"]).rotation_euler[2] = yaw
    for tier, z in enumerate((0.45, 0.78)):
        for i in range(5):
            ox = -0.72 + i * 0.36
            dx, dy = _rot_xy(ox, 0.0, yaw)
            r = 0.075 - 0.006 * tier + 0.004 * i
            for e in (-0.11, 0.11):
                edx, edy = _rot_xy(0.0, e, yaw)
                _cyl(col, f"Prop_DB_{tier}_{i}_{e:+.2f}", r, 0.06, (x + dx + edx, y + dy + edy, z + r + 0.02),
                     (math.pi / 2, 0, yaw), m["rubber"], 6)


def dress_gym(col, room):
    """Place props along the back walls seen by the front/back diagonal and side cameras."""
    m = materials()
    n, s, w = room["north"], room["south"], room["west"]
    # North wall: background of front_diag (sightline meets wall near x = -3.7)
    cable_station(col, m, -5.0, n - 0.55, 0.0)
    pullup_tower(col, m, -2.4, n - 0.70, 0.0)
    rower(col, m, -0.2, n - 1.30, math.radians(-20))
    # South wall: background of back_diag
    plate_tree(col, m, -4.9, s + 0.55, 0.0)
    flat_bench(col, m, -2.9, s + 1.25, math.radians(12))
    kb_shelf(col, m, -1.1, s + 0.40, 0.0)
    # West wall: background of side view
    dumbbell_rack(col, m, w + 0.45, -1.2, math.pi / 2)
    flat_bench(col, m, w + 1.4, 1.5, math.radians(80))
    plate_tree(col, m, w + 0.55, 3.3, math.pi / 2)
    kb_shelf(col, m, w + 0.40, -3.6, math.pi / 2)
    return m
