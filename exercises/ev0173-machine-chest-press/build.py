"""Machine Chest Press. Two low levers beside the seat keep the chest in view."""
import math

import bpy
from engine.paths import coaching
from mathutils import Vector

from arms_seat import BODY, elbow_angles, flat_feet, grip_arm, hands_ok, surface_points
from common import (asymmetric_cycle_wave, check_floor_feet, check_handle_grip, clear_scene, defer_meshes,
                    linearize_keys, load_athlete, pose_torso, verify_source)
from equipment import studio_materials
from grip import solve_both
from machines_press_row import box_face_gap, check_overlaps_fast, chest_press_handle_pose, create_chest_press_machine
from machines_upper import key_stack
from cable_machines import place_cable_segment

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]
HANDLE_RADIUS = 0.0155
BACK_DEG = 8.0
LEAN = -math.radians(BACK_DEG)
HIP_Y = 0.02
TOE_OUT = math.radians(12.0)
CONV_DEG = 9.0
GRIP_YAW_DEG = 26.0
PIVOT_Z = 0.22
HANDLE_IN_X = -0.105
THETA_START = math.radians(-6.0)  # levers lean back at the stretch, forward at the end
STACK_TRAVEL = 0.28


def wrist_devs(rig):
    return {s: round(math.degrees(rig.pose.bones[f"forearm.{s}"].vector.angle(rig.pose.bones[f"hand.{s}"].vector)), 1)
            for s in "LR"}


def arm_abduction_deg(rig, side="L"):
    ua = rig.pose.bones[f"upper_arm.{side}"].vector
    sign = 1.0 if side == "L" else -1.0
    return round(math.degrees(math.atan2(max(0.0, sign * ua.x), max(1e-5, -ua.z))), 1)


def pose_body(rig, rest, dims, hip_z, frame):
    joints = pose_torso(rig, rest, Vector((0.0, HIP_Y, hip_z)), LEAN, frame,
                        head_pitch=LEAN * 0.85, protraction=-0.032, elevation=-0.008)
    ankle_y = -0.37 if not dims["isFemale"] else -0.33
    flat_feet(rig, rest, joints, 0.20 * dims["hipHalf"] / 0.1142, ankle_y, TOE_OUT, frame)
    return joints


def pose_press(rig, rest, dims, grips, eq, cfg, hip_z, theta, phase, frame):
    joints = pose_body(rig, rest, dims, hip_z, frame)
    conv_rad = math.radians(CONV_DEG)
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        centre, axis, rot = chest_press_handle_pose(
            cfg["px"], cfg["py"], cfg["pz"], conv_rad, cfg["lever"], HANDLE_IN_X, theta, side, grip_yaw_deg=GRIP_YAW_DEG,
        )
        piv = eq["pivots"][side]
        piv.rotation_mode = "QUATERNION"
        piv.rotation_quaternion = rot.to_quaternion()
        piv.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        sh = joints[f"shoulder.{side}"]
        pole = sh + Vector((sign * 0.72, 0.26 * (1.0 - phase) + 0.04 * phase, -0.58 * (1.0 - phase) - 0.50 * phase))
        out[side] = grip_arm(rig, side, grips[side], sh, centre, axis, pole, Vector((0.0, -0.20, -0.98)), frame)

    key_stack(eq, STACK_TRAVEL * phase, frame)
    stack = eq["stack"]
    place_cable_segment(eq["stack_cable"], eq["top_pulley_pos"],
                        Vector((stack.location.x, stack.location.y, stack.location.z + 0.16)), frame)
    return joints, out


def solve_end_theta(rig, rest, dims, grips, eq, cfg, hip_z, target=168.5):
    lo, hi = THETA_START + math.radians(8.0), math.radians(34.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        try:
            _, m = pose_press(rig, rest, dims, grips, eq, cfg, hip_z, mid, 1.0, 1)
            ok = m["L"]["elbowDeg"] <= target
        except ValueError:
            ok = False
        if ok:
            lo = mid
        else:
            hi = mid
    return lo


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, CYCLE_FRAMES
    mats = studio_materials()
    graph = bpy.context.evaluated_depsgraph_get
    grips = solve_both(rig, body, graph(), {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    seat_top_z = 0.47 if not dims["isFemale"] else 0.44
    hip_z = seat_top_z + 0.12
    for _ in range(3):
        pose_body(rig, rest, dims, hip_z, 1)
        bpy.context.view_layer.update()
        pts = [p for p in surface_points(scene, graph(), groups={"pelvis", "thigh.L", "thigh.R"})
               if abs(p.x) < 0.19 and -0.25 < p.y < 0.20]
        hip_z += seat_top_z + 0.0014 - min(p.z for p in pts)

    joints = pose_body(rig, rest, dims, hip_z, 1)
    bpy.context.view_layer.update()
    t_scale = dims["torsoH"] / 0.5979
    sh_l = joints["shoulder.L"]
    start_hx = dims["shHalf"] + 0.195 * dims["armScale"]
    start_hy = sh_l.y - 0.310 * dims["armScale"]
    start_hz = sh_l.z - 0.075 * t_scale

    conv_rad = math.radians(CONV_DEG)
    lever = (start_hz - PIVOT_Z) / math.cos(THETA_START)
    cfg = {
        "lever": lever,
        "px": start_hx - HANDLE_IN_X * math.cos(conv_rad) + lever * math.sin(conv_rad) * math.sin(THETA_START),
        "py": start_hy + HANDLE_IN_X * math.sin(conv_rad) + lever * math.cos(conv_rad) * math.sin(THETA_START),
        "pz": PIVOT_Z,
    }

    back_len = dims["torsoH"] * 1.54
    back_origin = Vector((0.0, HIP_Y + 0.13, seat_top_z + 0.015))
    eq = create_chest_press_machine(
        seat_top_z=seat_top_z, seat_y=HIP_Y - 0.04, back_deg=BACK_DEG, back_origin=back_origin, back_len=back_len,
        pivot_x=cfg["px"], pivot_y=cfg["py"], pivot_z=cfg["pz"], conv_deg=CONV_DEG, lever_len=cfg["lever"],
        handle_in_x=HANDLE_IN_X, handle_radius=HANDLE_RADIUS, grip_yaw_deg=GRIP_YAW_DEG, mats=mats,
    )

    idx_cache = {}
    seat_grps = {"pelvis", "thigh.L", "thigh.R"}
    for _ in range(2):
        pose_body(rig, rest, dims, hip_z, 1)
        bpy.context.view_layer.update()
        sg = box_face_gap(scene, graph(), eq["seat"], 2, 1, seat_grps, idx_cache)
        if sg is not None:
            hip_z += 0.0014 - sg

    pose_press(rig, rest, dims, grips, eq, cfg, hip_z, THETA_START, 0.0, 1)
    bpy.context.view_layer.update()
    back_grps = {"spine", "pelvis"}
    bg = box_face_gap(scene, graph(), eq["backrest"], 1, -1, back_grps, idx_cache)
    if bg is not None:
        shift = eq["backrest"].matrix_world.to_3x3().col[1].normalized() * (-1.0) * (bg - 0.0014)
        eq["back_root"].location += shift
        bpy.context.view_layer.update()
    # Calibrate headrest pad lightly behind occiput (+2 mm) so head rests on pad with zero clipping
    hg = box_face_gap(scene, graph(), scene.objects["ChestPress headrest"], 1, -1, {"head"}, idx_cache)
    if hg is not None:
        scene.objects["ChestPress headrest"].location.y -= (hg - 0.0020)
        bpy.context.view_layer.update()

    with defer_meshes():
        theta_end = solve_end_theta(rig, rest, dims, grips, eq, cfg, hip_z, target=168.5)
        m_start = m_end = None
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            theta = THETA_START * (1.0 - phase) + theta_end * phase
            _, m = pose_press(rig, rest, dims, grips, eq, cfg, hip_z, theta, phase, frame)
            if frame == 1:
                m_start = (m["L"], arm_abduction_deg(rig, "L"),
                           round(m["L"]["elbow"].y - rig.pose.bones["upper_arm.L"].head.y, 3))
            elif frame == COACHING["posterFrame"]:
                m_end = (m["L"], arm_abduction_deg(rig, "L"))
    linearize_keys()
    stack_base_z = eq["stack"]["_base_z"]
    print(f"ev0173[{gender}] hipZ={hip_z:.4f} theta={math.degrees(THETA_START):.1f}->{math.degrees(theta_end):.1f} "
          f"START(elb={m_start[0]['elbowDeg']},w={m_start[0]['wristDevDeg']},abd={m_start[1]},elbDY={m_start[2]}) "
          f"END(elb={m_end[0]['elbowDeg']},w={m_end[0]['wristDevDeg']},abd={m_end[1]})", flush=True)

    static_eq = [*eq["static_objs"], "ChestPress seat", "ChestPress backrest"]
    moving_eq = [*eq["moving_objs"], *eq["stack_objs"], "ChestPress stack cable"]
    bvh_cache = {}

    def extra_check(sc, r, frame):
        g = bpy.context.evaluated_depsgraph_get()
        b = sc.objects[BODY]
        h_objs = {s: sc.objects[f"ChestPress grip.{s}"] for s in "LR"}
        hands, _ = check_handle_grip(sc, r, b, grips, h_objs, None, g)
        eq_hits = check_overlaps_fast(sc, g, static_eq, moving_eq, bvh_cache)
        bad_eq = {k: v for k, v in eq_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        feet = check_floor_feet(sc, b, g)
        seat_gap = box_face_gap(sc, g, sc.objects["ChestPress seat"], 2, 1, {"pelvis", "thigh.L", "thigh.R"}, idx_cache)
        back_gap = box_face_gap(sc, g, sc.objects["ChestPress backrest"], 1, -1, back_grps, idx_cache)
        elbows, wrists = elbow_angles(r), wrist_devs(r)

        phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
        theta = THETA_START * (1.0 - phase) + theta_end * phase
        exp_c, _, _ = chest_press_handle_pose(
            cfg["px"], cfg["py"], cfg["pz"], conv_rad, cfg["lever"], HANDLE_IN_X, theta, "L", grip_yaw_deg=GRIP_YAW_DEG,
        )
        handle_err = (sc.objects["ChestPress grip.L"].matrix_world.translation - exp_c).length
        stack_err = abs((sc.objects["ChestPress stack_moving"].location.z - stack_base_z) - STACK_TRAVEL * phase)

        rng = True
        if frame in (1, 79, 80, 81):
            rng = 55.0 <= min(elbows.values()) and max(elbows.values()) <= 90.0
        elif 24 <= frame <= 30:
            rng = 165.0 <= min(elbows.values()) and max(elbows.values()) <= 172.0

        ok = (
            hands_ok(hands, {}) and not bad_eq and rng and max(wrists.values()) < 15.0
            and seat_gap is not None and -0.004 <= seat_gap <= 0.008
            and back_gap is not None and -0.004 <= back_gap <= 0.008
            and all(-0.004 <= f["minZ"] <= 0.008 for f in feet.values())
            and handle_err < 0.002 and stack_err < 0.002
        )
        return ok, {
            "handles": hands, "badEquip": bad_eq, "feet": feet, "elbowDeg": elbows, "wristDeg": wrists,
            "seatGapM": round(seat_gap, 4) if seat_gap is not None else None,
            "backGapM": round(back_gap, 4) if back_gap is not None else None,
            "syncErrM": round(max(handle_err, stack_err), 5),
        }

    cam_z = 0.90 if not dims["isFemale"] else 0.85
    ortho = 2.32 if not dims["isFemale"] else 2.24
    target = [0.0, 0.08, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                      {"position": [3.0, -4.0, cam_z + 0.58], "target": target, "orthoScale": ortho},
                      {"position": [4.6, 0.08, cam_z + 0.12], "target": target, "orthoScale": ortho},
                      extra_frame_check=extra_check, quick=quick, gender=gender)
