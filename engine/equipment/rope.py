"""Triceps rope for cable lifts: two gripped ends plus a flexible run of short links to the hook.

Every link is a rigid keyed object, so the rope bends the same in Blender and in the 3D model.
"""

import bpy
from mathutils import Matrix, Vector

from equipment import _cyl_z, _empty

LINKS = 9


def create_rope(mats, radius=0.0135, grip_len=0.125, prefix="Rope"):
    root = _empty(f"{prefix} root")
    sides = {}
    for side in "LR":
        end = _empty(f"{prefix} end.{side}", root)  # local +Z runs from the knob towards the hook
        grip = _cyl_z(f"{prefix} grip.{side}", radius, grip_len, (0, 0, 0), mats["rubber"], end, verts=32, bevel=0.0)
        _cyl_z(f"{prefix} knob.{side}", radius + 0.013, 0.036, (0, 0, -grip_len / 2 - 0.012), mats["rubber"], end,
               verts=32, bevel=0.009)
        links = []
        for i in range(LINKS):
            # Open sleeve, a little longer than its span, so neighbours overlap without visible caps.
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=1.12, end_fill_type="NOTHING")
            link = bpy.context.object
            link.name = f"{prefix} link.{side}.{i}"
            for poly in link.data.polygons:
                poly.use_smooth = True
            link.data.materials.append(mats["rubber"])
            link.parent = root
            links.append(link)
        sides[side] = {"end": end, "grip": grip, "links": links}
    hook = _empty(f"{prefix} hook", root)
    _cyl_z(f"{prefix} hook ring", 0.017, 0.050, (0, 0, 0.012), mats["chrome"], hook, verts=24, bevel=0.006)
    return {"root": root, "sides": sides, "hook": hook, "gripLen": grip_len, "radius": radius}


def _bezier(p, t):
    a, b, c, d = p
    s = 1 - t
    return a * s ** 3 + b * (3 * s * s * t) + c * (3 * s * t * t) + d * t ** 3


def _run(start, axis, hook, down, side_x):
    """Curve from the top of the fist to the hook, leaving along the gripped end."""
    span = (hook - start).length
    return (start, start + axis * span * 0.20 + Vector((side_x * span * 0.05, 0, 0)),
            hook + down * span * 0.42 + Vector((side_x * span * 0.30, 0, 0)), hook)


def _length(curve, n=24):
    pts = [_bezier(curve, i / n) for i in range(n + 1)]
    return sum((b - a).length for a, b in zip(pts, pts[1:]))


def key_rope(rope, frame, centres, axes, pulley, length):
    """Hands hold the ends at `centres` along `axes` (towards the hook). Returns the hook position.

    The hook slides along the hands-to-pulley line until each run has the rope's fixed length.
    """
    starts = {s: centres[s] + axes[s] * rope["gripLen"] / 2 for s in "LR"}
    middle = (starts["L"] + starts["R"]) / 2
    up = (pulley - middle).normalized()
    lo, hi = 0.02, length * 1.3
    for _ in range(30):
        mid = (lo + hi) / 2
        if _length(_run(starts["L"], axes["L"], middle + up * mid, -up, 1)) < length:
            lo = mid
        else:
            hi = mid
    hook = middle + up * lo

    def key(obj, loc, z, scale=None):
        ref = Vector((1, 0, 0)) if abs(z.x) < 0.9 else Vector((0, 1, 0))
        x = (ref - z * ref.dot(z)).normalized()
        obj.location = loc
        obj.rotation_mode = "QUATERNION"
        quat = Matrix((x, z.cross(x), z)).transposed().to_quaternion()
        if "q" in obj and Vector(obj["q"]).dot(Vector(quat)) < 0:
            quat.negate()
        obj["q"] = list(quat)
        obj.rotation_quaternion = quat
        obj.keyframe_insert(data_path="location", frame=frame)
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        if scale is not None:
            obj.scale = (1, 1, scale)
            obj.keyframe_insert(data_path="scale", frame=frame)

    for side, sign in (("L", 1), ("R", -1)):
        part = rope["sides"][side]
        key(part["end"], centres[side], axes[side])
        curve = _run(starts[side], axes[side], hook, -up, sign)
        pts = [_bezier(curve, i / LINKS) for i in range(LINKS + 1)]
        for link, a, b in zip(part["links"], pts, pts[1:]):
            key(link, (a + b) / 2, (b - a).normalized(), (b - a).length)
    key(rope["hook"], hook, up)
    return hook + up * 0.036
