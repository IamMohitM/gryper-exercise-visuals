"""A curling spine for crunch movements, added to one exercise's own scene only.

The Athletic rig has one rigid spine bone. Here its weights are divided by height between two new
lower segments ("spine_low", "spine_mid") and the original "spine" bone, which keeps the ribcage,
shoulders and head. The shared mannequin files, weights and scenes are not touched.
"""
import math

import bpy
from mathutils import Matrix, Vector

from common import place
from shoulders import stored, targets

SEGMENTS = ("spine_low", "spine_mid", "spine")


def _smooth(x, centre, half):
    t = max(0.0, min(1.0, (x - centre + half) / (2 * half)))
    return t * t * (3 - 2 * t)


def split_spine(rig, rest, cuts=(0.17, 0.37), half=0.13):
    """Create the two segments and share out every mesh's "spine" weights by rest height."""
    base, line = rest["hip"], rest["neck"] - rest["hip"]
    length = line.length
    joints = [base, base + line * cuts[0], base + line * cuts[1]]
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    source = rig.data.edit_bones["spine"]
    direction, roll, parent = (source.tail - source.head).normalized(), source.roll, source.parent
    for name, head, tail in ((SEGMENTS[0], joints[0], joints[1]), (SEGMENTS[1], joints[1], joints[2])):
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = head, head + direction * (tail - head).length
        bone.roll, bone.parent, bone.use_deform = roll, parent, True
    bpy.ops.object.mode_set(mode="OBJECT")

    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or "spine" not in obj.vertex_groups:
            continue
        spine = obj.vertex_groups["spine"]
        low, mid = (obj.vertex_groups.new(name=n) for n in SEGMENTS[:2])
        for v in obj.data.vertices:
            w = next((g.weight for g in v.groups if g.group == spine.index), 0.0)
            if w <= 0:
                continue
            h = (obj.matrix_world @ v.co - base).dot(line) / length ** 2
            above_low, above_mid = _smooth(h, cuts[0], half), _smooth(h, cuts[1], half)
            shares = (1 - above_low, above_low * (1 - above_mid), above_low * above_mid)
            for group, share in zip((low, mid, spine), shares):
                group.add([v.index], w * share, "REPLACE")
    bpy.context.view_layer.update()
    return joints


def pose_curl(rig, rest, joints, hip, pelvis, bends, head, frame, protraction=0.0, elevation=0.0):
    """Pose pelvis, three spine segments (absolute forward pitch in radians), head and shoulders."""
    def rot(angle):
        return Matrix.Rotation(angle, 3, "X")

    place(rig, "root", Vector(), Matrix.Identity(3), rig.data.bones["root"].length, frame)
    bpy.context.view_layer.update()

    def put(name, at, turn):
        bone = rig.data.bones[name]
        place(rig, name, at, turn @ bone.matrix_local.to_3x3(), bone.length, frame)
        bpy.context.view_layer.update()

    put("pelvis", hip + rot(pelvis) @ (rig.data.bones["pelvis"].head_local - rest["hip"]), rot(pelvis))
    at = [hip.copy()]
    for i in range(2):
        at.append(at[i] + rot(bends[i]) @ (joints[i + 1] - joints[i]))
    put(SEGMENTS[0], at[0], rot(bends[0]))
    put(SEGMENTS[1], at[1], rot(bends[1]))
    top = rot(bends[2])
    virtual_hip = at[2] + top @ (rest["hip"] - joints[2])  # where a rigid torso's hip would be
    put("spine", virtual_hip + top @ (rig.data.bones["spine"].head_local - rest["hip"]), top)
    out = {k: hip + rot(pelvis) @ (rest[k] - rest["hip"]) for k in ("hip", "hip.L", "hip.R")}
    out["neck"] = virtual_hip + top @ (rest["neck"] - rest["hip"])
    put("head", out["neck"], rot(head))
    segments, shoulders, turns = targets(stored(rig), rest["hip"], virtual_hip, bends[2], protraction, elevation=elevation)
    out.update(shoulders)
    for part in ("clavicle", "shoulder01"):
        for side in "LR":
            name = f"{part}.{side}"
            a, b = segments[name]
            place(rig, name, a, turns[name] @ rig.data.bones[name].matrix_local.to_3x3(), (b - a).length, frame)
        bpy.context.view_layer.update()
    return out


def blend(a, b, t):
    return [math.radians(x * (1 - t) + y * t) for x, y in zip(a, b)]
