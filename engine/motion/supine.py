import math
from mathutils import Vector
from common import place_leg, pose_torso
TOE_OUT = math.radians(12.0)


def add_bodybuilding_arch(scene, rest, dims, lift_metres=0.036):
    """Apply identical exercise-local thoracic/lumbar arch to body and fitted garments so zero crossings occur."""
    z0 = rest["hip"].z - 0.01
    z1 = rest["hip"].z + 0.77 * dims["torsoH"]
    x_lim = 0.22 * dims["shScale"]
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        sk = obj.shape_key_add(name="BenchThoracicArch", from_mix=False)
        sk.value = 1.0
        for i, v in enumerate(obj.data.vertices):
            co = v.co.copy()
            if z0 < co.z < z1 and abs(co.x) < x_lim:
                t = (co.z - z0) / (z1 - z0)
                w = math.sin(math.pi * t) ** 1.5
                co.y -= lift_metres * w
            sk.data[i].co = co


def pose_supine_body(rig, rest, dims, hip_z, frame):
    pitch = -math.pi / 2.0
    hip_y = -0.34 if not dims["isFemale"] else -0.30
    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch, protraction=-0.055)

    ankle_x_abs = round(0.26 * (dims["hipHalf"] / 0.1142), 3)
    ankle_y = -0.68 if not dims["isFemale"] else -0.60
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * ankle_x_abs
        ankle.y = ankle_y
        hip_s = joints[f"hip.{side}"]
        pole = hip_s + Vector((sign * 0.12, -0.35, 0.60))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, None, frame, toe_out=TOE_OUT)
    return joints


def measure_torso_bounds(scene, graph):
    min_back_z, max_chest_z = 99.0, -99.0
    torso_groups = {"pelvis", "spine"}
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body"):
                    if not any(names.get(g.group) in torso_groups and g.weight > 0.35 for g in v.groups):
                        continue
                p = ev.matrix_world @ v.co
                if abs(p.x) < 0.15 and -0.45 <= p.y <= 0.35:
                    min_back_z = min(min_back_z, p.z)
                if obj_name != "clothing.shorts.fitted" and abs(p.x) < 0.15 and -0.18 <= p.y <= 0.14:
                    max_chest_z = max(max_chest_z, p.z)
        finally:
            ev.to_mesh_clear()
    return min_back_z, max_chest_z
