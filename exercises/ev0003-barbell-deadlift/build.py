"""Barbell Deadlift."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from common import (
    ARM_CONTACT_TOLERANCE_METRES,
    asymmetric_cycle_wave,
    check_floor_feet,
    check_handle_grip,
    clear_scene,
    defer_meshes,
    linearize_keys,
    load_athlete,
    place_arm_with_grip,
    place_leg,
    pose_torso,
    standing_hip_z,
    verify_source,
)
from equipment import create_olympic_barbell, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward
from mannequin import two_bone

HANDLE_RADIUS = 0.0145
PLATE_RADIUS = 0.225  # Regulation 450 mm Olympic bumper plates (bar centre z = 0.225 m on floor)
TOE_OUT = math.radians(6.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def _straight_arm_bar_z(rig, sh, grip_l, grip_half_x, bar_y, straight_factor=0.9994):
    """Converge bar_z with the actual gripped hand_matrix so arms hang taut and straight (~174°)."""
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    palm = Vector((0.0, 1.0, 0.0))
    bar_z = PLATE_RADIUS
    for _ in range(6):
        cands = [hand_matrix(grip_l, Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
        h_rot = max(cands, key=lambda m: -m.col[1].z)
        grip_off = h_rot @ grip_l["centre"]
        dx = (grip_half_x - grip_off.x) - sh.x
        dy = (bar_y - grip_off.y) - sh.y
        max_dz = math.sqrt(max(0.05, ((upper + lower) * straight_factor) ** 2 - dx * dx - dy * dy))
        bar_z = sh.z - max_dz + grip_off.z
        wr = Vector((grip_half_x, bar_y, max(PLATE_RADIUS, bar_z))) - grip_off
        fd = (wr - sh).normalized()
        palm = Vector((-1.0, 0.0, 0.0)).cross(fd).normalized()
        if palm.y < 0:
            palm = -palm
    return bar_z, palm


def solve_floor_hip_z(rig, rest, dims, grips, floor_pitch_deg, grip_half_x, bar_y_midfoot):
    """Solve floor hip_z so arms pull the slack taut (~174° straight) with regulation plates on floor."""
    pitch = math.radians(floor_pitch_deg)
    lo = dims["ankleZ"] + 0.58 * dims["legLen"]
    hi = dims["ankleZ"] + 0.78 * dims["legLen"]
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        hip_y = rest["hip"].y + 0.41 * dims["legScale"]
        for _ in range(3):
            joints = pose_torso(rig, rest, Vector((0.0, hip_y, mid)), pitch, 1,
                                head_pitch=pitch * 0.55, protraction=0.03)
            hip_y += (bar_y_midfoot + 0.015 - joints["shoulder.L"].y)
        joints = pose_torso(rig, rest, Vector((0.0, hip_y, mid)), pitch, 1,
                            head_pitch=pitch * 0.55, protraction=0.03)
        bz, _ = _straight_arm_bar_z(rig, joints["shoulder.L"], grips["L"], grip_half_x, bar_y_midfoot)
        if bz < PLATE_RADIUS:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pose_frame(rig, rest, dims, grips, barbell, hip_z_floor, hip_z_stand,
               floor_pitch_deg, stance_w, grip_half_x, bar_y_midfoot, frame, phase):
    # Realistic deadlift kinematics: legs extend earlier so knees clear bar path, then hips drive through
    leg_p = phase ** 0.72
    torso_p = phase ** 1.15
    hip_z = hip_z_floor * (1.0 - leg_p) + hip_z_stand * leg_p
    pitch = math.radians(floor_pitch_deg * (1.0 - torso_p) + 2.0 * torso_p)

    hip_y = (rest["hip"].y + 0.41 * dims["legScale"]) * (1.0 - phase) + rest["hip"].y * phase
    sh_back = (0.145 if not dims["isFemale"] else 0.142) * dims["shScale"]
    for _ in range(3):
        hip = Vector((0.0, hip_y, hip_z))
        joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.55, protraction=0.03 * (1.0 - phase))
        target_sh_y = bar_y_midfoot + 0.015 * (1.0 - phase) + sh_back * (phase ** 0.68)
        hip_y += (target_sh_y - joints["shoulder.L"].y)

    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.55, protraction=0.03 * (1.0 - phase))

    sh = joints["shoulder.L"]
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    bar_z_straight, palm_init = _straight_arm_bar_z(rig, sh, grips["L"], grip_half_x, bar_y_midfoot)
    bar_z = max(PLATE_RADIUS, bar_z_straight)
    bar_y = bar_y_midfoot

    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_w / 2.0
        hip_s = joints[f"hip.{side}"]
        fwd = foot_forward(side, TOE_OUT)
        knee_pole = hip_s + fwd * 0.85 + Vector((0.0, 0.0, -0.25))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, knee_pole, ft_origin, None, frame, toe_out=TOE_OUT)

    barbell.location = Vector((0.0, bar_y, bar_z))
    barbell.rotation_mode = "QUATERNION"
    barbell.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    barbell.keyframe_insert(data_path="location", frame=frame)
    barbell.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    elbow_deg = 0.0
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        grip_centre = Vector((sign * grip_half_x, bar_y, bar_z))
        palm = palm_init.copy()
        bias = Vector((0.0, 0.14, 0.0))
        for _ in range(6):
            cands = [hand_matrix(grips[side], Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: -m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            pole = wrist - h_rot.col[1] * lower + bias
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = Vector((-1.0, 0.0, 0.0)).cross(fore_dir).normalized()
            if palm.y < 0:
                palm = -palm
        cands = [hand_matrix(grips[side], Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
        h_rot = max(cands, key=lambda m: -m.col[1].z)
        wrist = grip_centre - h_rot @ grips[side]["centre"]
        pole = wrist - h_rot.col[1] * lower + bias
        elbow = two_bone(shoulder, wrist, upper, lower, pole)
        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        if side == "L":
            v1 = (shoulder - elbow).normalized()
            v2 = (wrist - elbow).normalized()
            elbow_deg = round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1)
    return {"barZ": round(bar_z, 4), "barY": round(bar_y, 4), "hipZ": round(hip_z, 4), "elbowDeg": elbow_deg}


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    stance_w = 0.195 if dims["isFemale"] else 0.240
    grip_half_x = 0.216 if dims["isFemale"] else 0.255
    floor_pitch_deg = 62.0 if not dims["isFemale"] else 60.5

    mats = studio_materials()
    barbell, bar_shaft, bar_parts = create_olympic_barbell(HANDLE_RADIUS, plate_radius=PLATE_RADIUS, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    hip_z_stand = standing_hip_z(rest, stance_w, factor=0.994)
    bar_y_midfoot = rest["ankle.L"].y - ((0.168 if dims["isFemale"] else 0.155) * dims["legScale"])

    m0, m1 = None, None
    with defer_meshes():
        scene.frame_set(1)
        hip_z_floor = solve_floor_hip_z(rig, rest, dims, grips, floor_pitch_deg, grip_half_x, bar_y_midfoot)
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=27, hold1_end=33, phase2_end=75)
            m = pose_frame(rig, rest, dims, grips, barbell, hip_z_floor, hip_z_stand,
                           floor_pitch_deg, stance_w, grip_half_x, bar_y_midfoot, frame, phase)
            if frame == 1:
                m0 = m
            elif frame == 30:
                m1 = m
    linearize_keys()
    print(f"ev0003[{gender}] stance={stance_w} grip={2*grip_half_x:.3f} FLOOR={m0} TOP={m1}", flush=True)

    extra_bar_names = [o.name for o in bar_parts if o != bar_shaft]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        shaft = sc.objects["Barbell shaft"]
        h_objs = {"L": shaft, "R": shaft}
        extras = [sc.objects[n] for n in extra_bar_names if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        feet = check_floor_feet(sc, b, graph)
        by, bz = shaft.matrix_world.translation.y, shaft.matrix_world.translation.z
        bar_gap = 1.0
        for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted"):
            if obj_name not in sc.objects:
                continue
            ev = sc.objects[obj_name].evaluated_get(graph)
            mesh = ev.to_mesh()
            for v in mesh.vertices:
                w = ev.matrix_world @ v.co
                if abs(w.x) < grip_half_x - 0.075:
                    d = math.hypot(w.y - by, w.z - bz) - HANDLE_RADIUS
                    if d < bar_gap:
                        bar_gap = d
            ev.to_mesh_clear()
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and all(abs(f["minZ"]) < 0.004 and f["within3mm"] > 0 for f in feet.values())
            and bar_gap >= 0.002
        )
        return ok, {"handles": hand_res, "feet": feet, "barBodyGapM": round(bar_gap, 4)}

    cam_z = 0.76 if dims["isFemale"] else 0.82
    scale = 2.26 if dims["isFemale"] else 2.45
    cam_hero = {"position": [2.85, -4.15, cam_z + 0.68], "target": [0.0, 0.05, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, 0.05, cam_z + 0.08], "target": [0.0, 0.05, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, below_knee_pull=True, gender=gender,
    )
