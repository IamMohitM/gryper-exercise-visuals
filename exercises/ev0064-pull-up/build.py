"""Pull-Up."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from common import (
    ARM_CONTACT_TOLERANCE_METRES,
    asymmetric_cycle_wave,
    check_handle_grip,
    clear_scene,
    defer_meshes,
    linearize_keys,
    load_athlete,
    place_arm_with_grip,
    place_leg,
    pose_torso,
    verify_source,
)
from equipment import create_pullup_rig, studio_materials
from grip import hand_matrix, solve_both
from mannequin import two_bone
from shoulders import elevation_for_angle_deg

HANDLE_RADIUS = 0.016

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_body_and_arms(rig, rest, grips, bar_z, grip_half_x, hip_y, hip_z, pitch, frame, phase):
    protract = 0.015 * (1.0 - phase) - 0.045 * phase

    elev = elevation_for_angle_deg(165.0 * (1.0 - phase) + 40.0 * phase)
    joints = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), pitch, frame,
                        head_pitch=pitch * 0.25, protraction=protract, elevation=elev)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        thigh_len = rig.data.bones[f"thigh.{side}"].length
        shin_len = rig.data.bones[f"shin.{side}"].length
        # Clean straight athletic hang (near-full ~176° knee extension, relaxed plantarflexed toes)
        leg_dir = Vector((sign * 0.015, -0.025, -1.0)).normalized()
        ankle = hip_s + leg_dir * ((thigh_len + shin_len) * 0.9992)
        pole = hip_s + Vector((sign * 0.03, -0.60, -0.45))
        ft_bone = rig.data.bones[f"foot.{side}"]
        foot_rot = Matrix.Rotation(math.radians(26.0), 3, "X")
        ft_origin = ankle + foot_rot @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_rot @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)

    palm0 = Vector((0.0, -1.0, 0.035 * (1.0 - phase))).normalized()
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * grip_half_x, 0.0, bar_z))
        # Scapular-plane natural overhead elbow orientation at hang -> down & slightly forward to ribs at top
        px = 0.90 * (1.0 - phase) + 0.72 * phase
        py = -0.46 * (1.0 - phase) - 0.58 * phase
        pz = -0.20 * (1.0 - phase) - 0.65 * phase
        pole = shoulder + Vector((sign * px, py, pz))

        palm = palm0
        for _ in range(4):
            cands = [hand_matrix(grips[side], Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = Vector((1.0, 0.0, 0.0)).cross(fore_dir).normalized()
            if palm.y > 0:
                palm = -palm
        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        metrics[side] = {
            "elbowDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return joints, metrics


def solve_dead_hang_hip_z(rig, rest, grips, bar_z, grip_half_x, hip_y, target_elbow_deg=177.0):
    sh_z_rel = rest["shoulder.L"].z - rest["hip"].z
    arm_reach = rig.data.bones["upper_arm.L"].length + rig.data.bones["forearm.L"].length
    est = bar_z - sh_z_rel - arm_reach * 0.96
    hi = est + 0.16
    lo = est - 0.40
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        try:
            _, m = pose_body_and_arms(rig, rest, grips, bar_z, grip_half_x, hip_y, mid, 0.0, 1, phase=0.0)
            if m["L"]["elbowDeg"] < target_elbow_deg and m["L"]["wristDevDeg"] <= 24.6:
                hi = mid
            else:
                lo = mid
        except ValueError:
            lo = mid
    _, solved = pose_body_and_arms(rig, rest, grips, bar_z, grip_half_x, hip_y, hi, 0.0, 1, phase=0.0)
    if any(abs(m["elbowDeg"] - target_elbow_deg) > 0.5 for m in solved.values()):
        raise ValueError(f"Could not reach the full hang: {solved}")
    return hi


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    bar_z = 2.36 if not dims["isFemale"] else 2.22
    grip_half_x = round(max(0.178, min(0.215, dims["shHalf"] * 1.05)), 3)

    mats = studio_materials()
    rig_eq = create_pullup_rig(bar_z=bar_z, handle_radius=HANDLE_RADIUS, width=1.22, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    scene.frame_set(1)
    bot_y = 0.035
    with defer_meshes():
        bot_z = solve_dead_hang_hip_z(rig, rest, grips, bar_z, grip_half_x, bot_y, target_elbow_deg=177.0)
        top_y = 0.145 if not dims["isFemale"] else 0.130
        # Set the finish independently so the chin clears the top of the bar.
        top_z = bar_z - (0.557 if dims["isFemale"] else 0.579)

        m_bot, m_top = None, None
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            hip_y = bot_y * (1.0 - phase) + top_y * phase
            hip_z = bot_z * (1.0 - phase) + top_z * phase
            pitch = math.radians(-8.0 * phase)
            _, m = pose_body_and_arms(rig, rest, grips, bar_z, grip_half_x, hip_y, hip_z, pitch, frame, phase)
            if frame == 1:
                m_bot = m
            elif frame == 27:
                m_top = m
    linearize_keys()
    print(
        f"ev0064[{gender}] barZ={bar_z} grip={2*grip_half_x:.3f} hipZ={bot_z:.3f}->{top_z:.3f} "
        f"BOT={m_bot['L']} TOP={m_top['L']}",
        flush=True,
    )

    frame_names = rig_eq["frame"]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {"L": sc.objects["Pull-up bar"], "R": sc.objects["Pull-up bar"]}
        extras = [sc.objects[n] for n in frame_names if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        # Measure the saved skeleton as well as the IK targets.
        bones = r.pose.bones
        angles = {}
        for side in "LR":
            upper, lower = (bones[f"{part}.{side}"] for part in ("upper_arm", "forearm"))
            angles[side] = round(math.degrees((-upper.vector).angle(lower.vector)), 2)
        floor_gap = min(v.co.z for v in b.evaluated_get(graph).data.vertices)
        ok = (
            floor_gap > 0.02
            and (frame not in (1, 78, 79, 80, 81) or min(angles.values()) >= 176.0)
            and all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
        )
        return ok, {"handles": hand_res, "elbowDeg": angles, "floorGapM": round(floor_gap, 5)}

    cam_z = 1.20 if dims["isFemale"] else 1.28
    scale = 2.78 if dims["isFemale"] else 2.98
    cam_hero = {"position": [2.85, -4.45, cam_z + 0.44], "target": [0.0, 0.06, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, 0.06, cam_z + 0.10], "target": [0.0, 0.06, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
