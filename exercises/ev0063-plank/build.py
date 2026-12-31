"""Plank."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from common import (
    clear_scene,
    curl_relaxed_fingers,
    defer_meshes,
    foot_toe_rest,
    linearize_keys,
    load_athlete,
    place_arm_with_grip,
    place_leg,
    pose_torso,
    verify_source,
)
from arm_frames import bend_direction, medial, perpendicular


COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_frame(rig, rest, dims, toes, hip_z_base, foot_z_offset, frame, breath):
    pitch = math.radians(79.0)
    hip = Vector((0.0, 0.06, hip_z_base + 0.0025 * breath))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch - math.radians(8.0), protraction=0.05)

    foot_pitch = Matrix.Rotation(math.radians(78.0), 3, "X")
    ankle_x_abs = round(0.135 * (dims["hipHalf"] / 0.1142), 3)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        ft_bone = rig.data.bones[f"foot.{side}"]
        toe_to_ankle = foot_pitch @ (rest[f"ankle.{side}"] - toes[side])
        leg_len = dims["legLen"] * 0.992
        ankle_x = sign * ankle_x_abs
        ankle_z = toe_to_ankle.z + foot_z_offset
        dx = ankle_x - hip_s.x
        dz = ankle_z - hip_s.z
        dy = math.sqrt(max(0.01, leg_len * leg_len - dx * dx - dz * dz))
        ankle = Vector((ankle_x, hip_s.y + dy, ankle_z))
        pole = hip_s + Vector((0.0, dy * 0.5, -0.5))
        ft_origin = ankle + foot_pitch @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_pitch @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper_len = rig.data.bones[f"upper_arm.{side}"].length
        lower_len = rig.data.bones[f"forearm.{side}"].length

        elbow = Vector((shoulder.x + sign * 0.015, shoulder.y + 0.01, shoulder.z - upper_len))
        fore_dir = Vector((-sign * 0.14, -1.0, 0.015)).normalized()
        wrist = elbow + fore_dir * lower_len
        axis = fore_dir
        posterior = perpendicular(bend_direction(shoulder, elbow, wrist), axis).normalized()
        roll = math.radians(96.0)
        palm = (-posterior * math.cos(roll) + medial(axis, posterior, side) * math.sin(roll)).normalized()
        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, None, None, frame)
        curl_relaxed_fingers(rig, side, 62.0, frame)


def floor_contact_report(scene, body, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    groups = {"forearms": ("forearm.", "forearm_twist.", "hand.", "finger"), "feet": ("foot.",)}
    res = {}
    try:
        for label, prefixes in groups.items():
            zs = [(ev.matrix_world @ v.co).z for v in mesh.vertices
                  if any(names[g.group].startswith(prefixes) and g.weight > 0.35 for g in v.groups)]
            res[label] = {"minZ": round(min(zs), 5), "within6mm": sum(abs(z) < 0.006 for z in zs)}
        low_v = min(mesh.vertices, key=lambda v: (ev.matrix_world @ v.co).z)
        low_z = (ev.matrix_world @ low_v.co).z
        low_grp = max(low_v.groups, key=lambda g: g.weight).group if low_v.groups else -1
        res["bodyMinZ"] = round(low_z, 5)
        res["lowestGroup"] = names.get(low_grp, "none")
    finally:
        ev.to_mesh_clear()
    return res


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    toes = {side: foot_toe_rest(body, side) for side in "LR"}
    hip_z_base = 0.275 if not dims["isFemale"] else 0.250
    foot_z_offset = 0.004
    for _ in range(3):
        scene.frame_set(1)
        pose_frame(rig, rest, dims, toes, hip_z_base, foot_z_offset, 1, 0.0)
        bpy.context.view_layer.update()
        rep = floor_contact_report(scene, body, bpy.context.evaluated_depsgraph_get())
        hip_z_base -= rep["forearms"]["minZ"] - 0.001
        foot_z_offset -= rep["feet"]["minZ"] - 0.001

    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            breath = math.sin(2.0 * math.pi * (frame - 1) / CYCLE_FRAMES)
            pose_frame(rig, rest, dims, toes, hip_z_base, foot_z_offset, frame, breath)
    linearize_keys()

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        rep = floor_contact_report(sc, b, graph)
        ok = (
            rep["bodyMinZ"] >= -0.004
            and abs(rep["forearms"]["minZ"]) < 0.008
            and abs(rep["feet"]["minZ"]) < 0.008
        )
        return ok, rep

    scale = 2.08 if dims["isFemale"] else 2.24
    cam_hero = {"position": [3.55, -1.75, 0.54], "target": [0.0, 0.05, 0.22], "orthoScale": scale}
    cam_side = {"position": [4.40, 0.05, 0.43], "target": [0.0, 0.05, 0.24], "orthoScale": scale + 0.06}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
