"""Machine Row. The chest stays on the pad while two levers bring the handles to the ribs."""
import math

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector

from arms_seat import BODY, elbow_angles, flat_feet, grip_arm, hands_ok, surface_points
from common import (asymmetric_cycle_wave, check_floor_feet, check_handle_grip, clear_scene, defer_meshes,
                    linearize_keys, load_athlete, pose_torso, verify_source)
from equipment import studio_materials
from grip import hand_matrix, solve_both
from machines_press_row import box_face_gap, check_overlaps_fast, create_row_machine, row_handle_centre
from machines_upper import key_stack
from mannequin import two_bone
from cable_machines import place_cable_segment

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]
HANDLE_RADIUS = 0.0155
CHEST_DEG = 6.0
TORSO_PITCH = math.radians(CHEST_DEG)
HIP_Y = 0.02
TOE_OUT = math.radians(10.0)
DIV_DEG = 11.0
LEVER_LEN = 0.72
HANDLE_IN_X = -0.155
THETA_END = math.radians(-18.0)
STACK_TRAVEL = 0.28


def wrist_devs(rig):
    return {s: round(math.degrees(rig.pose.bones[f"forearm.{s}"].vector.angle(rig.pose.bones[f"hand.{s}"].vector)), 1)
            for s in "LR"}


def arm_abduction_deg(rig, side="L"):
    ua = rig.pose.bones[f"upper_arm.{side}"].vector
    sign = 1.0 if side == "L" else -1.0
    return round(math.degrees(math.atan2(max(0.0, sign * ua.x), max(1e-5, -ua.z))), 1)


def pose_body(rig, rest, dims, hip_z, phase, frame):
    protract = 0.045 * (1.0 - phase) - 0.050 * phase
    joints = pose_torso(rig, rest, Vector((0.0, HIP_Y, hip_z)), TORSO_PITCH, frame,
                        head_pitch=math.radians(2.0), protraction=protract, elevation=-0.006)
    ankle_y = -0.34 if not dims["isFemale"] else -0.31
    flat_feet(rig, rest, joints, 0.20 * dims["hipHalf"] / 0.1142, ankle_y, TOE_OUT, frame)
    return joints


def _best_row_pitch(rig, grip_l, shoulder, centre, pole):
    upper, lower = rig.data.bones["upper_arm.L"].length, rig.data.bones["forearm.L"].length

    def eval_p(rad):
        ba = Vector((0.0, -math.sin(rad), math.cos(rad))).normalized()
        palm, fore = Vector((-1.0, 0.0, 0.0)), (centre - shoulder).normalized()
        for i in range(5):
            h = max((hand_matrix(grip_l, ba * s, palm) for s in (1.0, -1.0)), key=lambda m: m.col[1].dot(fore))
            w = centre - h @ grip_l["centre"]
            line = w - shoulder
            if i < 4 and line.length > (upper + lower) * 0.9998:
                w = shoulder + line.normalized() * (upper + lower) * 0.9998
            elif i == 4 and line.length >= (upper + lower) * 0.9999:
                return 999.0
            fore = (w - two_bone(shoulder, w, upper, lower, pole)).normalized()
            palm = ba.cross(fore).normalized()
            if palm.x > 0:
                palm = -palm
        return math.degrees(h.col[1].angle(fore))

    best_p, best_dev = math.radians(24.0), 999.0
    for deg in range(-12, 61, 4):
        rad = math.radians(deg)
        d = eval_p(rad)
        if d < best_dev:
            best_dev, best_p = d, rad
    for step in (-2.0, -1.0, 1.0, 2.0):
        rad = best_p + math.radians(step)
        d = eval_p(rad)
        if d < best_dev:
            best_dev, best_p = d, rad
    return best_p


def pose_row(rig, rest, dims, grips, eq, cfg, hip_z, theta, phase, frame):
    joints = pose_body(rig, rest, dims, hip_z, phase, frame)
    div_rad = math.radians(DIV_DEG)
    centre_l, _ = row_handle_centre(cfg["px"], cfg["py"], cfg["pz"], div_rad, LEVER_LEN, HANDLE_IN_X, theta, "L")
    pole_off = Vector((0.36 * (1.0 - phase) + 0.42 * phase,
                       0.25 * (1.0 - phase) + 0.85 * phase,
                       -0.74 * (1.0 - phase) - 0.62 * phase))
    h_pitch = _best_row_pitch(rig, grips["L"], joints["shoulder.L"], centre_l, joints["shoulder.L"] + pole_off)
    world_h_rot = Matrix.Rotation(h_pitch, 3, "X")
    bar_axis = (world_h_rot @ Vector((0.0, 0.0, 1.0))).normalized()

    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        centre, lev_rot = row_handle_centre(
            cfg["px"], cfg["py"], cfg["pz"], div_rad, LEVER_LEN, HANDLE_IN_X, theta, side,
        )
        piv = eq["pivots"][side]
        piv.rotation_mode = "QUATERNION"
        piv.rotation_quaternion = lev_rot.to_quaternion()
        piv.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        hpiv = eq["handle_pivots"][side]
        hpiv.rotation_mode = "QUATERNION"
        hpiv.rotation_quaternion = (lev_rot.transposed() @ world_h_rot).to_quaternion()
        hpiv.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        sh = joints[f"shoulder.{side}"]
        pole = sh + Vector((sign * pole_off.x, pole_off.y, pole_off.z))
        out[side] = grip_arm(rig, side, grips[side], sh, centre, bar_axis, pole, Vector((-sign, 0.0, 0.0)), frame)

    key_stack(eq, STACK_TRAVEL * phase, frame)
    stack = eq["stack"]
    place_cable_segment(eq["stack_cable"], eq["top_pulley_pos"],
                        Vector((stack.location.x, stack.location.y, stack.location.z + 0.16)), frame)
    return joints, out


def solve_start_theta(rig, rest, dims, grips, eq, cfg, hip_z, target=171.5):
    lo, hi = THETA_END + math.radians(10.0), math.radians(38.0)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        try:
            _, m = pose_row(rig, rest, dims, grips, eq, cfg, hip_z, mid, 0.0, 1)
            ok = m["L"]["elbowDeg"] < target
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

    seat_top_z = 0.46 if not dims["isFemale"] else 0.43
    hip_z = seat_top_z + 0.12
    for _ in range(3):
        pose_body(rig, rest, dims, hip_z, 0.0, 1)
        bpy.context.view_layer.update()
        pts = [p for p in surface_points(scene, graph(), groups={"pelvis", "thigh.L", "thigh.R"})
               if abs(p.x) < 0.16 and -0.18 < p.y < 0.18]
        hip_z += seat_top_z + 0.0012 - min(p.z for p in pts)

    joints_end = pose_body(rig, rest, dims, hip_z, 1.0, 1)
    bpy.context.view_layer.update()
    t_scale = dims["torsoH"] / 0.5979
    end_hx = dims["shHalf"] + (0.105 if not dims["isFemale"] else 0.125) * dims["armScale"]
    end_hy = HIP_Y - (0.330 if not dims["isFemale"] else 0.240)
    end_hz = joints_end["hip"].z + (0.45 if not dims["isFemale"] else 0.42) * dims["torsoH"]

    div_rad = math.radians(DIV_DEG)
    cfg = {
        "px": end_hx - HANDLE_IN_X * math.cos(div_rad) + LEVER_LEN * math.sin(div_rad) * math.sin(THETA_END),
        "py": end_hy + HANDLE_IN_X * math.sin(div_rad) + LEVER_LEN * math.cos(div_rad) * math.sin(THETA_END),
        "pz": end_hz - LEVER_LEN * math.cos(THETA_END),
    }

    chest_len = 0.31 * t_scale
    chest_z = joints_end["hip"].z + 0.38 * dims["torsoH"]
    chest_origin = Vector((0.0, HIP_Y - 0.18, chest_z))
    eq = create_row_machine(
        seat_top_z=seat_top_z, seat_y=HIP_Y, chest_deg=CHEST_DEG, chest_origin=chest_origin, chest_len=chest_len,
        pivot_x=cfg["px"], pivot_y=cfg["py"], pivot_z=cfg["pz"], div_deg=DIV_DEG, lever_len=LEVER_LEN,
        handle_in_x=HANDLE_IN_X, handle_radius=HANDLE_RADIUS, mats=mats,
    )

    idx_cache = {}
    seat_grps = {"pelvis", "thigh.L", "thigh.R"}
    for _ in range(2):
        pose_body(rig, rest, dims, hip_z, 0.0, 1)
        bpy.context.view_layer.update()
        sg = box_face_gap(scene, graph(), eq["seat"], 2, 1, seat_grps, idx_cache)
        if sg is not None:
            hip_z += 0.0014 - sg

    with defer_meshes():
        theta_start = solve_start_theta(rig, rest, dims, grips, eq, cfg, hip_z, target=171.5)

    chest_grps = {"spine"}
    gaps = []
    for th, ph in ((theta_start, 0.0), (THETA_END, 1.0)):
        pose_row(rig, rest, dims, grips, eq, cfg, hip_z, th, ph, 1)
        bpy.context.view_layer.update()
        g_val = box_face_gap(scene, graph(), eq["chest_pad"], 1, 1, chest_grps, idx_cache)
        if g_val is not None:
            gaps.append(g_val)
    if gaps:
        shift = eq["chest_pad"].matrix_world.to_3x3().col[1].normalized() * (min(gaps) - 0.0014)
        eq["chest_root"].location += shift
        bpy.context.view_layer.update()

    with defer_meshes():
        m_start = m_end = None
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            theta = theta_start * (1.0 - phase) + THETA_END * phase
            _, m = pose_row(rig, rest, dims, grips, eq, cfg, hip_z, theta, phase, frame)
            if frame == 1:
                m_start = (m["L"], arm_abduction_deg(rig, "L"))
            elif frame == COACHING["posterFrame"]:
                m_end = (m["L"], arm_abduction_deg(rig, "L"),
                         round(m["L"]["elbow"].y - rig.pose.bones["upper_arm.L"].head.y, 3))
    linearize_keys()
    stack_base_z = eq["stack"]["_base_z"]
    print(f"ev0180[{gender}] hipZ={hip_z:.4f} theta={math.degrees(theta_start):.1f}->{math.degrees(THETA_END):.1f} "
          f"START(elb={m_start[0]['elbowDeg']},w={m_start[0]['wristDevDeg']},abd={m_start[1]}) "
          f"END(elb={m_end[0]['elbowDeg']},w={m_end[0]['wristDevDeg']},abd={m_end[1]},elbDY={m_end[2]})", flush=True)

    static_eq = [*eq["static_objs"], "RowMachine seat", "RowMachine chest pad"]
    moving_eq = [*eq["moving_objs"], *eq["stack_objs"], "RowMachine stack cable"]
    bvh_cache = {}

    def extra_check(sc, r, frame):
        g = bpy.context.evaluated_depsgraph_get()
        b = sc.objects[BODY]
        h_objs = {s: sc.objects[f"RowMachine grip.{s}"] for s in "LR"}
        hands, _ = check_handle_grip(sc, r, b, grips, h_objs, None, g)
        eq_hits = check_overlaps_fast(sc, g, static_eq, moving_eq, bvh_cache)
        bad_eq = {k: v for k, v in eq_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        feet = check_floor_feet(sc, b, g)
        seat_gap = box_face_gap(sc, g, sc.objects["RowMachine seat"], 2, 1, {"pelvis", "thigh.L", "thigh.R"}, idx_cache)
        chest_gap = box_face_gap(sc, g, sc.objects["RowMachine chest pad"], 1, 1, chest_grps, idx_cache)
        elbows, wrists = elbow_angles(r), wrist_devs(r)

        phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
        theta = theta_start * (1.0 - phase) + THETA_END * phase
        exp_c, _ = row_handle_centre(cfg["px"], cfg["py"], cfg["pz"], div_rad, LEVER_LEN, HANDLE_IN_X, theta, "L")
        handle_err = (sc.objects["RowMachine grip.L"].matrix_world.translation - exp_c).length
        stack_err = abs((sc.objects["RowMachine stack_moving"].location.z - stack_base_z) - STACK_TRAVEL * phase)

        rng = True
        if frame in (1, 79, 80, 81):
            rng = min(elbows.values()) >= 168.0
        elif 24 <= frame <= 30:
            rng = 60.0 <= min(elbows.values()) and max(elbows.values()) <= 92.0

        ok = (
            hands_ok(hands, {}) and not bad_eq and rng and max(wrists.values()) < 15.0
            and seat_gap is not None and -0.004 <= seat_gap <= 0.008
            and chest_gap is not None and -0.004 <= chest_gap <= 0.008
            and all(-0.004 <= f["minZ"] <= 0.008 for f in feet.values())
            and handle_err < 0.002 and stack_err < 0.002
        )
        return ok, {
            "handles": hands, "badEquip": bad_eq, "feet": feet, "elbowDeg": elbows, "wristDeg": wrists,
            "seatGapM": round(seat_gap, 4) if seat_gap is not None else None,
            "chestGapM": round(chest_gap, 4) if chest_gap is not None else None,
            "syncErrM": round(max(handle_err, stack_err), 5),
        }

    cam_z = 0.86 if not dims["isFemale"] else 0.80
    ortho = 2.45 if not dims["isFemale"] else 2.30
    target = [-0.10, -0.24, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                      {"position": [3.0, -4.0, cam_z + 0.58], "target": target, "orthoScale": ortho},
                      {"position": [4.6, -0.24, cam_z + 0.12], "target": target, "orthoScale": ortho},
                      extra_frame_check=extra_check, quick=quick, gender=gender)
