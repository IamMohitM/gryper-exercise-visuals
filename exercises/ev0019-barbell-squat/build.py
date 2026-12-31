"""Barbell Squat."""


import math
from pathlib import Path

import bpy
from engine.paths import coaching
import numpy as np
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
    smoothstep,
    verify_source,
)
from equipment import create_olympic_barbell, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward
from mannequin import two_bone, place
from squat_fit import fit_squat

HANDLE_RADIUS = 0.0145
TOE_OUT = math.radians(15.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def high_bar_shelf_pos(joints, pitch, dims):
    """High-bar shelf coordinate resting solidly across the upper traps behind C7, calibrated against the two saved profiles."""
    height = 0.092 if dims["isFemale"] else 0.151
    lean = (math.degrees(pitch) - 5.0) / 27.0
    back = (0.065 - 0.003 * lean) if dims["isFemale"] else 0.048 + 0.0012 * lean
    up_torso = Vector((0.0, -math.sin(pitch), math.cos(pitch)))
    back_torso = Vector((0.0, math.cos(pitch), math.sin(pitch)))
    sh_mid = 0.5 * (joints["shoulder.L"] + joints["shoulder.R"])
    return sh_mid + up_torso * height + back_torso * back


def set_shoulders(rig, rest, hip, pitch, frame, head_pitch, protraction):
    """Settle the shoulder girdle under load without changing arm or clavicle lengths."""
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch, protraction)
    torso = Matrix.Rotation(pitch, 3, "X")
    for side, sign in (("L", 1), ("R", -1)):
        clav = rig.pose.bones[f"clavicle.{side}"]
        angle = 5.0 if rig.data.bones["thigh.L"].length < 0.42 else 8.0
        lower = torso @ Matrix.Rotation(math.radians(sign * angle), 3, "Y") @ torso.transposed()
        place(rig, clav.name, clav.head.copy(), lower @ clav.matrix.to_3x3(), clav.bone.length, frame)
        bpy.context.view_layer.update()
        scap = rig.pose.bones[f"shoulder01.{side}"]
        extra = 2.0 if rig.data.bones["thigh.L"].length < 0.42 else 6.0
        lower = torso @ Matrix.Rotation(math.radians(sign * extra), 3, "Y") @ torso.transposed() @ lower
        place(rig, scap.name, clav.tail.copy(), lower @ scap.matrix.to_3x3(), scap.bone.length, frame)
        bpy.context.view_layer.update()
        joints[f"shoulder.{side}"] = scap.tail.copy()
    return joints


def rack_gaps(scene, graph):
    """Measure shaft clearance on both traps and across the full upper back, in metres."""
    bar = scene.objects["Barbell shaft"].matrix_world.translation
    gaps = []
    for name in ("body.surface.continuous-candidate", "clothing.sports_bra.fitted"):
        if name not in scene.objects:
            continue
        obj = scene.objects[name].evaluated_get(graph)
        vertices = obj.data.vertices
        points = np.empty((len(vertices), 3), dtype=np.float32)
        vertices.foreach_get("co", points.ravel())
        world = np.asarray(obj.matrix_world, dtype=np.float32)
        x, y, z = (points @ world[:3, :3].T + world[:3, 3] - np.asarray(bar)).T
        clearance = np.hypot(y, z) - HANDLE_RADIUS
        gaps.append(
            [clearance[abs(x) < 0.23].min()]
            + [clearance[(sign * x > 0.04) & (sign * x < 0.115)].min() for sign in (1, -1)]
        )
    return dict(zip(("minimum", "L", "R"), np.min(gaps, axis=0).round(6).tolist()))


def squat_kinematics(phase, hip_z_stand, hip_z_bot):
    """Smooth joint-coordinated squat progression eliminating the near-extension knee-snap singularity.

    Driving vertical hip descent via cosine of a linear knee-flexion progression (15° -> 122°)
    produces a smooth, bell-shaped knee angular velocity throughout initiation, descent, hole,
    and ascent, while torso pitch leads gently into the initial hip break and settles smoothly
    into the bottom without mid-rep stiffness or good-morning hip shoot.
    """
    flex_stand = math.radians(15.0)
    flex_bot = math.radians(122.0)
    flex = flex_stand + (flex_bot - flex_stand) * phase
    c0, c1 = math.cos(0.5 * flex_stand), math.cos(0.5 * flex_bot)
    z_t = (c0 - math.cos(0.5 * flex)) / (c0 - c1)
    hip_z = hip_z_stand * (1.0 - z_t) + hip_z_bot * z_t

    # Coordinated torso pitch: establishes athletic lean smoothly with hip break, settles cleanly in hole
    pitch_t = 0.50 * phase + 0.50 * math.sin(0.5 * math.pi * phase)
    pitch = math.radians(5.0 + 27.0 * pitch_t)
    return hip_z, pitch, z_t


def pose_frame(
    rig, rest, dims, grips, barbell, hip_z_stand, hip_z_bot, stance_w, grip_half_x, bar_y_target, frame, phase
):
    hip_z, pitch, z_t = squat_kinematics(phase, hip_z_stand, hip_z_bot)

    # Solve hip_y analytically so the high-bar shelf stays vertically aligned over midfoot
    hip_y = rest["hip"].y * (1.0 - z_t) + (rest["hip"].y + 0.25 * dims["legScale"]) * z_t
    for _ in range(3):
        hip = Vector((0.0, hip_y, hip_z))
        joints = set_shoulders(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.20, protraction=-0.085)
        shelf = high_bar_shelf_pos(joints, pitch, dims)
        hip_y += bar_y_target - shelf.y
    hip = Vector((0.0, hip_y, hip_z))
    joints = set_shoulders(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.20, protraction=-0.085)
    bar_pos = high_bar_shelf_pos(joints, pitch, dims)

    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_w / 2.0
        hip_s = joints[f"hip.{side}"]
        fwd = foot_forward(side, TOE_OUT)
        # Steady toe-tracking knee pole with zero artificial mid-rep vertical flip
        knee_pole = hip_s + fwd * 0.90 + Vector((0.0, 0.0, 0.02))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        knee = place_leg(rig, side, hip_s, ankle, knee_pole, ft_origin, None, frame, toe_out=TOE_OUT)
        v1 = (hip_s - knee).normalized()
        v2 = (ankle - knee).normalized()
        metrics[side] = {
            "kneeDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "hipMinusKneeZ": round(hip_s.z - knee.z, 3),
            "pitchDeg": round(math.degrees(pitch), 1),
            "barY": round(bar_pos.y, 4),
        }

    barbell.location = Vector((0.0, bar_pos.y, bar_pos.z))
    barbell.rotation_mode = "QUATERNION"
    barbell.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    barbell.keyframe_insert(data_path="location", frame=frame)
    barbell.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # The grip and elbows travel with the rib cage for a stable high-bar rack.
    torso = Matrix.Rotation(pitch, 3, "X")
    pole_angle = math.radians(-3 if dims["isFemale"] else -18)
    palm = torso @ Matrix.Rotation(math.radians(0 if dims["isFemale"] else 2), 3, "X") @ Vector((0.0, -1.0, 0.0))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        grip_centre = Vector((sign * grip_half_x, bar_pos.y, bar_pos.z))
        pole = shoulder + torso @ Vector((0, math.sin(pole_angle), -math.cos(pole_angle)))
        h_rot = hand_matrix(grips[side], Vector((sign, 0.0, 0.0)), palm)
        wrist = grip_centre - h_rot @ grips[side]["centre"]
        elbow = two_bone(shoulder, wrist, dims["uaLen"], dims["faLen"], pole)
        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        metrics[side]["wristDeg"] = round(rep["wristDeviationDegrees"], 2)
    return metrics


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    stance_w = round(0.40 * dims["shScale"], 3) if dims["isFemale"] else 0.40
    stance_w = max(0.33, stance_w)
    grip_half_x = 0.298 if dims["isFemale"] else 0.362

    mats = studio_materials()
    barbell, bar_shaft, bar_parts = create_olympic_barbell(HANDLE_RADIUS, plate_radius=0.215, mats=mats)
    grips = solve_both(
        rig,
        body,
        bpy.context.evaluated_depsgraph_get(),
        {
            "handleRadiusMetres": HANDLE_RADIUS,
            "contactGapMetres": 0.0005,
            "handleProximalOffsetMetres": 0.004,
            "handleAcrossPalmDegrees": 14 if dims["isFemale"] else 17,
        },
    )

    # Natural athletic soft-knee stance (factor=0.990 -> ~166° interior knee angle)
    hip_z_stand = standing_hip_z(rest, stance_w, factor=0.990)
    hip_z_bot = dims["ankleZ"] + 0.436 * dims["legLen"]

    scene.frame_set(1)
    j0 = set_shoulders(
        rig,
        rest,
        Vector((0.0, rest["hip"].y, hip_z_stand)),
        math.radians(5.0),
        1,
        head_pitch=math.radians(1.0),
        protraction=-0.085,
    )
    bar_y_target = high_bar_shelf_pos(j0, math.radians(5.0), dims).y

    top_m, bot_m = None, None
    knee_trace = []
    seat_weights, lean_weights = [], []
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            m = pose_frame(
                rig,
                rest,
                dims,
                grips,
                barbell,
                hip_z_stand,
                hip_z_bot,
                stance_w,
                grip_half_x,
                bar_y_target,
                frame,
                phase,
            )
            seat_weights.append((frame, smoothstep(phase, 0.45, 1.0)))
            lean_weights.append((frame, (m["L"]["pitchDeg"] - 5.0) / 27.0))
            knee_trace.append(m["L"]["kneeDeg"])
            if frame == 1:
                top_m = m
            elif frame == 50:
                bot_m = m
    fit_squat(rig, COACHING["posterFrame"], seat_weights, lean_weights)
    linearize_keys()
    max_step = max(abs(knee_trace[i + 1] - knee_trace[i]) for i in range(len(knee_trace) - 1))
    print(
        f"ev0019[{gender}] stance={stance_w} grip={2 * grip_half_x:.3f} bar_y={bar_y_target:.4f} "
        f"TOP={top_m['L']} BOT={bot_m['L']} maxKneeStep={max_step:.2f}deg/f",
        flush=True,
    )

    extra_bar_names = [o.name for o in bar_parts if o != bar_shaft]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {"L": sc.objects["Barbell shaft"], "R": sc.objects["Barbell shaft"]}
        extras = [sc.objects[n] for n in extra_bar_names if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        feet = check_floor_feet(sc, b, graph)
        rack = rack_gaps(sc, graph)
        ok = (
            rack["minimum"] >= -0.002
            and max(rack["L"], rack["R"]) <= 0.002
            and all(
                v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values()
            )
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and all(abs(f["minZ"]) < 0.004 and f["within3mm"] > 0 for f in feet.values())
        )
        return ok, {"handles": hand_res, "feet": feet, "rackGapM": rack}

    cam_z = 0.78 if dims["isFemale"] else 0.86
    scale = 2.28 if dims["isFemale"] else 2.48
    cam_hero = {"position": [2.85, -4.15, cam_z + 0.69], "target": [0.0, 0.05, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, 0.05, cam_z + 0.10], "target": [0.0, 0.05, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene,
        rig,
        out_dir,
        COACHING,
        cam_hero,
        cam_side,
        extra_frame_check=extra_check,
        quick=quick,
        gender=gender,
    )
