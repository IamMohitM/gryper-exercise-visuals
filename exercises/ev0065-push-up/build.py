"""Push-Up."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from common import (
    asymmetric_cycle_wave,
    clear_scene,
    defer_meshes,
    foot_toe_rest,
    linearize_keys,
    load_athlete,
    place_leg,
    pose_torso,
    sync_arm_proximal,
    verify_source,
)
from arm_frames import arm_rotations, bend_direction, medial, perpendicular
from mannequin import place, two_bone


COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def flat_floor_hand_rot(side, sign):
    hand_y = Vector((sign * 0.14, -1.0, 0.0)).normalized()
    hand_z = Vector((0.0, 0.0, -1.0))
    hand_x = hand_y.cross(hand_z).normalized()
    return Matrix((hand_x, hand_y, hand_z)).transposed()


def place_flat_pushup_arm(rig, side, sign, shoulder, elbow, wrist, frame):
    segments = {f"upper_arm.{side}": (shoulder, elbow), f"forearm.{side}": (elbow, wrist)}
    axis = (wrist - elbow).normalized()
    posterior = perpendicular(bend_direction(shoulder, elbow, wrist), axis).normalized()
    roll = math.radians(148.0)
    palm_ref = (-posterior * math.cos(roll) + medial(axis, posterior, side) * math.sin(roll)).normalized()
    rotations, twist, _ = arm_rotations(rig, segments, side, palm_ref, hand_rotation=None)
    h_rot = flat_floor_hand_rot(side, sign)
    for part, start, end, rot in (
        ("upper_arm", shoulder, elbow, rotations[f"upper_arm.{side}"]),
        ("forearm", elbow, wrist, rotations[f"forearm.{side}"]),
        ("forearm_twist", twist, wrist, rotations[f"forearm_twist.{side}"]),
        ("hand", wrist, wrist, h_rot),
    ):
        place(rig, f"{part}.{side}", start, rot, (end - start).length, frame)
        bpy.context.view_layer.update()
    sync_arm_proximal(rig, side, frame)
    for digit in (1, 2, 3, 4, 5):
        for p in (1, 2, 3):
            pb = rig.pose.bones[f"finger{digit}-{p}.{side}"]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Matrix.Identity(3).to_quaternion()
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def pose_frame(rig, rest, dims, toes, toe_anchor_y, hand_y, wrist_z, foot_z_offset,
               hand_half_x, top_pitch_deg, bot_pitch_deg, frame, phase):
    pitch = math.radians(top_pitch_deg + (bot_pitch_deg - top_pitch_deg) * phase)
    foot_pitch_deg = (top_pitch_deg + 0.9) + (bot_pitch_deg - top_pitch_deg) * phase
    foot_pitch = Matrix.Rotation(math.radians(foot_pitch_deg), 3, "X")

    leg_len = dims["legLen"] * 0.992
    ankle_x = round(0.135 * (dims["hipHalf"] / 0.1142), 3)
    toe_to_ankle = foot_pitch @ (rest["ankle.L"] - toes["L"])
    ankle_z = toe_to_ankle.z + foot_z_offset
    ankle_y = toe_anchor_y + toe_to_ankle.y

    body_elev = math.pi / 2.0 - pitch
    hip_z = ankle_z + leg_len * math.sin(body_elev)
    hip_y = ankle_y - leg_len * math.cos(body_elev)
    hip = Vector((0.0, hip_y, hip_z))

    protract = 0.045 * (1.0 - phase) - 0.020 * phase
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch - math.radians(6.0), protraction=protract)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        ft_bone = rig.data.bones[f"foot.{side}"]
        t2a = foot_pitch @ (rest[f"ankle.{side}"] - toes[side])
        az = t2a.z + foot_z_offset
        ax = sign * ankle_x
        dx = ax - hip_s.x
        dz = az - hip_s.z
        dy = math.sqrt(max(0.01, leg_len * leg_len - dx * dx - dz * dz))
        ankle = Vector((ax, hip_s.y + dy, az))
        pole = hip_s + Vector((0.0, dy * 0.5, -0.5))
        ft_origin = ankle + foot_pitch @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_pitch @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)

    if hand_y is None:
        hand_y = joints["shoulder.L"].y - 0.015

    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        wrist = Vector((sign * hand_half_x, hand_y, wrist_z))
        pole = shoulder + Vector((sign * 0.58, 0.72, 0.25))
        elbow = two_bone(shoulder, wrist, upper, lower, pole)
        place_flat_pushup_arm(rig, side, sign, shoulder, elbow, wrist, frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        el_deg = math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2)))))
        hum = Vector((abs(elbow.x - shoulder.x), elbow.y - shoulder.y, 0.0))
        tuck = math.degrees(math.atan2(hum.x, max(1e-6, hum.y)))
        metrics[side] = {"elbowDeg": round(el_deg, 1), "tuckDeg": round(tuck, 1)}
    return metrics, hand_y


def floor_report(scene, body, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    res = {}
    try:
        for label, prefixes in (("hands", ("hand.", "finger")), ("feet", ("foot.",)), ("chest", ("spine",))):
            zs = [(ev.matrix_world @ v.co).z for v in mesh.vertices
                  if any(names[g.group].startswith(prefixes) and g.weight > 0.35 for g in v.groups)]
            res[label] = {"minZ": round(min(zs), 5)}
        res["bodyMinZ"] = round(min((ev.matrix_world @ v.co).z for v in mesh.vertices), 5)
    finally:
        ev.to_mesh_clear()
    bra = scene.objects.get("clothing.sports_bra.fitted")
    if bra is not None:
        ev_b = bra.evaluated_get(graph)
        m_b = ev_b.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            bra_min = min((ev_b.matrix_world @ v.co).z for v in m_b.vertices)
            res["braMinZ"] = round(bra_min, 5)
            res["chest"]["minZ"] = min(res["chest"]["minZ"], round(bra_min, 5))
        finally:
            ev_b.to_mesh_clear()
    return res


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    hand_half_x = round(max(0.220, min(0.290, dims["shHalf"] * 1.40)), 3)
    toes = {side: foot_toe_rest(body, side) for side in "LR"}
    toe_anchor_y = 0.88 if not dims["isFemale"] else 0.80
    wrist_z = 0.066 * dims["armScale"]
    foot_z_offset = 0.004

    # Calibrate top lockout pitch (~166° elbow) and bottom chest clearance (~3.5 cm above floor)
    top_pitch_deg = 72.1 if not dims["isFemale"] else 75.8
    bot_pitch_deg = 85.2 if not dims["isFemale"] else 84.8

    scene.frame_set(1)
    hand_y = None
    # Ensure initial top pitch is within arm reach before floor calibration
    for _ in range(10):
        try:
            top_m, hand_y = pose_frame(rig, rest, dims, toes, toe_anchor_y, None, wrist_z, foot_z_offset,
                                       hand_half_x, top_pitch_deg, bot_pitch_deg, 1, 0.0)
            break
        except ValueError:
            top_pitch_deg += 0.8

    for _ in range(3):
        top_m, hand_y = pose_frame(rig, rest, dims, toes, toe_anchor_y, None, wrist_z, foot_z_offset,
                                   hand_half_x, top_pitch_deg, bot_pitch_deg, 1, 0.0)
        bpy.context.view_layer.update()
        rep = floor_report(scene, body, bpy.context.evaluated_depsgraph_get())
        wrist_z -= rep["hands"]["minZ"] - 0.001
        foot_z_offset -= rep["feet"]["minZ"] - 0.001

    # Fine-tune top pitch so arms reach ~164–169° crisp lockout without hyperextension
    for _ in range(8):
        try:
            top_m, hand_y = pose_frame(rig, rest, dims, toes, toe_anchor_y, None, wrist_z, foot_z_offset,
                                       hand_half_x, top_pitch_deg, bot_pitch_deg, 1, 0.0)
        except ValueError:
            top_pitch_deg += 0.6
            continue
        if top_m["L"]["elbowDeg"] > 171.0:
            top_pitch_deg += 0.5
        elif top_m["L"]["elbowDeg"] < 161.0:
            top_pitch_deg -= 0.5
        else:
            break

    # Fine-tune bottom pitch so chest/sports-bra sits cleanly ~3.0–4.5 cm above floor
    for _ in range(8):
        pose_frame(rig, rest, dims, toes, toe_anchor_y, hand_y, wrist_z, foot_z_offset,
                   hand_half_x, top_pitch_deg, bot_pitch_deg, 1, 1.0)
        bpy.context.view_layer.update()
        rep_b = floor_report(scene, body, bpy.context.evaluated_depsgraph_get())
        chest_z = rep_b["chest"]["minZ"]
        if chest_z < 0.026:
            bot_pitch_deg -= 0.6
        elif chest_z > 0.052:
            bot_pitch_deg += 0.5
        else:
            break

    top_m, bot_m = None, None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            m, _ = pose_frame(rig, rest, dims, toes, toe_anchor_y, hand_y, wrist_z, foot_z_offset,
                              hand_half_x, top_pitch_deg, bot_pitch_deg, frame, phase)
            if frame == 1:
                top_m = m
            elif frame == 50:
                bot_m = m
    linearize_keys()
    scene.frame_set(50)
    bpy.context.view_layer.update()
    bot_rep = floor_report(scene, body, bpy.context.evaluated_depsgraph_get())
    print(
        f"ev0065[{gender}] pitch={top_pitch_deg:.1f}->{bot_pitch_deg:.1f} handX={hand_half_x} "
        f"TOP={top_m['L']} BOT={bot_m['L']} botFloor={bot_rep}",
        flush=True,
    )

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        rep = floor_report(sc, b, graph)
        ok = (
            rep["bodyMinZ"] >= -0.005
            and abs(rep["hands"]["minZ"]) < 0.009
            and abs(rep["feet"]["minZ"]) < 0.009
            and rep["chest"]["minZ"] >= 0.015
        )
        return ok, rep

    scale = 2.10 if dims["isFemale"] else 2.28
    cam_hero = {"position": [3.35, -2.35, 0.88], "target": [0.0, 0.05, 0.26], "orthoScale": scale}
    cam_side = {"position": [4.50, 0.05, 0.40], "target": [0.0, 0.05, 0.26], "orthoScale": scale + 0.02}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
