"""Barbell Overhead Press."""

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
from equipment import create_olympic_barbell, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward
from mannequin import two_bone
from shoulders import elevation_for_angle_deg

HANDLE_RADIUS = 0.0145
STANCE_WIDTH = 0.30
TOE_OUT = math.radians(10.0)
GRIP_HALF_X = 0.270

CAMERA_HERO = {"position": [2.75, -4.45, 1.65], "target": [0.0, -0.02, 1.15], "orthoScale": 2.62}
CAMERA_SIDE = {"position": [4.60, -0.02, 1.25], "target": [0.0, -0.02, 1.15], "orthoScale": 2.62}

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def standing_hip_z(rest, stance_width=STANCE_WIDTH):
    lows = [0.0]
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip = rest[f"hip.{side}"]
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_width / 2.0
        length = (hip - rest[f"knee.{side}"]).length + (rest[f"knee.{side}"] - rest[f"ankle.{side}"]).length
        horiz = (hip.x - ankle.x) ** 2 + (hip.y - ankle.y) ** 2
        lows.append(ankle.z + math.sqrt((length * 0.996) ** 2 - horiz) - hip.z)
    return rest["hip"].z + min(lows)


def _smoothstep(x, lo, hi):
    t = max(0.0, min(1.0, (x - lo) / max(hi - lo, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def pose_body(rig, rest, hip_z_stand, frame, phase, use_elevation=False, stance_width=STANCE_WIDTH):
    # Subtle head-clear lean back as bar passes chin/nose (peaks ~phase 0.41), then push head cleanly through into lockout
    mid_clear = math.sin(math.pi * (phase ** 0.78))
    pitch = math.radians(-2.8 * mid_clear + 1.8 * _smoothstep(phase, 0.45, 1.0))
    head_pitch = math.radians(-9.0 * mid_clear)
    pro_t = _smoothstep(phase, 0.0, 0.75)
    protraction = (0.015 * (1.0 - pro_t) - 0.025 * pro_t) if use_elevation else -0.025
    hip = Vector((0.0, rest["hip"].y, hip_z_stand))
    elev = elevation_for_angle_deg(20.0 + 150.0 * phase) if use_elevation else 0.0
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=head_pitch, protraction=protraction, elevation=elev)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_width / 2.0
        hip_s = joints[f"hip.{side}"]
        knee_pole = hip_s + foot_forward(side, TOE_OUT) + Vector((0.0, 0.0, -0.35))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, knee_pole, ft_origin, None, frame, toe_out=TOE_OUT)
    return joints


def pose_bar_and_arms(rig, joints, grips, barbell, bar_y, bar_z, frame, phase, grip_half_x=GRIP_HALF_X):
    barbell.location = Vector((0.0, bar_y, bar_z))
    barbell.rotation_mode = "QUATERNION"
    barbell.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    barbell.keyframe_insert(data_path="location", frame=frame)
    barbell.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    def _blend_oh_pole(shoulder, wrist, raw_pole, sign, ph):
        # Keep elbows tracking smoothly in the scapular plane (~30° forward of coronal)
        # through mid-press; only settle into lateral-forward lockout as the arms straighten.
        t = _smoothstep(ph, 0.78, 1.0)
        if t <= 1e-6:
            return raw_pole
        axis = (wrist - shoulder).normalized()
        cur = (raw_pole - shoulder) - axis * (raw_pole - shoulder).dot(axis)
        des = Vector((sign * 0.88, -0.47, 0.0))
        des = des - axis * des.dot(axis)
        if cur.length < 1e-4 or des.length < 1e-4:
            return raw_pole
        cur.normalize()
        des.normalize()
        return shoulder + cur.slerp(des, t) * 0.5

    palm0 = Vector((0.0, -1.0, 0.0))
    metrics = {}
    s = _smoothstep(phase, 0.0, 1.0)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * grip_half_x, bar_y, bar_z))
        palm = palm0
        bias = Vector((
            sign * (0.08 * (1.0 - s) + 0.025 * s),
            -0.22 * (1.0 - s) - 0.08 * s,
            -0.06 * (1.0 - 0.5 * s),
        ))
        for _ in range(5):
            cands = [hand_matrix(grips[side], Vector((sv, 0.0, 0.0)), palm) for sv in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            pole = _blend_oh_pole(shoulder, wrist, wrist - h_rot.col[1] * lower + bias, sign, phase)
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = Vector((1.0, 0.0, 0.0)).cross(fore_dir).normalized()
            if palm.y > 0:
                palm = -palm
        cands = [hand_matrix(grips[side], Vector((sv, 0.0, 0.0)), palm) for sv in (1.0, -1.0)]
        h_rot = max(cands, key=lambda m: m.col[1].z)
        wrist = grip_centre - h_rot @ grips[side]["centre"]
        pole = _blend_oh_pole(shoulder, wrist, wrist - h_rot.col[1] * lower + bias, sign, phase)
        elbow = two_bone(shoulder, wrist, upper, lower, pole)
        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        metrics[side] = {
            "elbowDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return metrics


def solve_overhead_z(rig, joints, grips, barbell, bar_y, target_elbow_deg=172.0, grip_half_x=GRIP_HALF_X):
    sh = joints["shoulder.L"]
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    cands = [hand_matrix(grips["L"], Vector((s, 0.0, 0.0)), Vector((0.0, -1.0, 0.0))) for s in (1.0, -1.0)]
    grip_off = max(cands, key=lambda m: m.col[1].z) @ grips["L"]["centre"]
    dx = (grip_half_x - grip_off.x) - sh.x
    dy = (bar_y - grip_off.y) - sh.y
    max_d = (upper + lower) * 0.9985
    hi = sh.z + math.sqrt(max(0.05, max_d * max_d - dx * dx - dy * dy)) + grip_off.z
    lo = hi - 0.14
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        try:
            m = pose_bar_and_arms(rig, joints, grips, barbell, bar_y, mid, 1, phase=1.0, grip_half_x=grip_half_x)
            if m["L"]["elbowDeg"] < target_elbow_deg and m["L"]["wristDevDeg"] <= 24.6:
                lo = mid
            else:
                hi = mid
        except ValueError:
            hi = mid
    return lo


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    use_elevation = "upper_arm.prox.L" in rig.pose.bones
    sh_half = 0.5 * (rest["shoulder.L"].x - rest["shoulder.R"].x)
    upper_len = rig.data.bones["upper_arm.L"].length
    grip_half_x = round(max(0.225, min(GRIP_HALF_X, sh_half * 1.38)), 3)
    stance_w = round(max(0.26, min(STANCE_WIDTH, sh_half * 1.52)), 3)

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    mats = studio_materials()
    barbell, bar_shaft, bar_parts = create_olympic_barbell(HANDLE_RADIUS, plate_radius=0.195, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    hip_z_stand = standing_hip_z(rest, stance_width=stance_w)

    # Calibrate front-rack bottom and full straight-up overhead lockout
    with defer_meshes():
        scene.frame_set(1)
        j0 = pose_body(rig, rest, hip_z_stand, 1, 0.0, use_elevation=use_elevation, stance_width=stance_w)
        rack_fwd = round(max(0.195, min(0.230, sh_half * 1.13)), 3)
        bot_y = j0["shoulder.L"].y - rack_fwd
        bot_z = j0["shoulder.L"].z + (round(upper_len * 0.41, 3))

        j1 = pose_body(rig, rest, hip_z_stand, 1, 1.0, use_elevation=use_elevation, stance_width=stance_w)
        top_y = j1["shoulder.L"].y - 0.010
        top_z = solve_overhead_z(rig, j1, grips, barbell, top_y, target_elbow_deg=172.0, grip_half_x=grip_half_x)

        bot_m, top_m = None, None
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            joints = pose_body(rig, rest, hip_z_stand, frame, phase, use_elevation=use_elevation, stance_width=stance_w)
            # Bar travels straight up past face, then shifts subtly back over crown once clearing forehead
            y_t = phase ** 1.85
            bar_y = bot_y * (1.0 - y_t) + top_y * y_t
            bar_z = bot_z * (1.0 - phase) + top_z * phase
            m = pose_bar_and_arms(rig, joints, grips, barbell, bar_y, bar_z, frame, phase, grip_half_x=grip_half_x)
            if frame == 1:
                bot_m = m
            elif frame == 27:
                top_m = m
    linearize_keys()
    print(f"ev0010 OHP ({gender}) bar_z={bot_z:.3f}->{top_z:.3f} BOT={bot_m['L']} TOP={top_m['L']}", flush=True)

    extra_bar_names = [o.name for o in bar_parts if o != bar_shaft]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {"L": sc.objects["Barbell shaft"], "R": sc.objects["Barbell shaft"]}
        extras = [sc.objects[n] for n in extra_bar_names if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 for v in equip_hits.values())
        )
        return ok, {"handles": hand_res}

    out_dir = Path(out_dir).resolve()
    if gender == "female":
        for cam in (CAMERA_HERO, CAMERA_SIDE):
            cam.update(target=[0.0, -0.02, 1.05], orthoScale=2.42)
    verify_source(
        scene, rig, out_dir, COACHING,
        CAMERA_HERO, CAMERA_SIDE, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
