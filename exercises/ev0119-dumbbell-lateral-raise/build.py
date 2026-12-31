"""Dumbbell Lateral Raise."""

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
    standing_hip_z,
    verify_source,
)
from arm_frames import bend_direction, medial, perpendicular
from equipment import create_dumbbell, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward
from shoulders import elevation_for_angle_deg

HANDLE_RADIUS = 0.0155
TOE_OUT = math.radians(10.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_frame(rig, rest, dims, grips, dumbbells, hip_z_stand, stance_w, frame, phase):
    abduct_deg = (15.5 if dims["isFemale"] else 14.0) + (86.0 - (15.5 if dims["isFemale"] else 14.0)) * phase
    abduct = math.radians(abduct_deg)
    elev = elevation_for_angle_deg(abduct_deg)

    hip_centre = Vector((0.0, rest["hip"].y, hip_z_stand))
    joints = pose_torso(rig, rest, hip_centre, math.radians(5.0), frame,
                        head_pitch=0.0, protraction=-0.025, elevation=elev)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        joints[f"shoulder.{side}"] = joints[f"shoulder.{side}"] + Vector((sign * 0.014, 0.0, 0.0))

    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_w / 2.0
        hip = joints[f"hip.{side}"]
        knee_pole = hip + foot_forward(side, TOE_OUT) + Vector((0.0, 0.0, -0.35))
        foot_bone = rig.data.bones[f"foot.{side}"]
        foot_origin = foot_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip, ankle, knee_pole, foot_origin, None, frame, toe_out=TOE_OUT)

    scap_angle = math.radians(24.0)
    elbow_flex = math.radians(16.0 + 6.0 * phase)
    pronation_deg = 88.0 + 8.0 * phase

    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper_len = (rest[f"shoulder.{side}"] - rest[f"elbow.{side}"]).length
        lower_len = (rest[f"elbow.{side}"] - rest[f"wrist.{side}"]).length

        plane_out = Vector((sign * math.cos(scap_angle), -math.sin(scap_angle), 0.0)).normalized()
        down = Vector((0.0, 0.0, -1.0))
        upper_dir = (down * math.cos(abduct) + plane_out * math.sin(abduct)).normalized()
        elbow = shoulder + upper_dir * upper_len

        fwd_ref = Vector((-sign * 0.35 * phase, -1.0, -0.18 * phase)).normalized()
        bend_fwd = perpendicular(fwd_ref, upper_dir).normalized()
        forearm_dir = (upper_dir * math.cos(elbow_flex) + bend_fwd * math.sin(elbow_flex)).normalized()
        wrist = elbow + forearm_dir * lower_len

        axis = forearm_dir
        posterior = perpendicular(bend_direction(shoulder, elbow, wrist), axis).normalized()
        roll = math.radians(pronation_deg)
        palm = (-posterior * math.cos(roll) + medial(axis, posterior, side) * math.sin(roll)).normalized()
        bar_axis = axis.cross(palm).normalized()
        cands = [hand_matrix(grips[side], bar_axis * s, palm) for s in (1.0, -1.0)]
        hand_rot = max(cands, key=lambda m: m.col[1].dot(axis))

        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, hand_rot, grips[side], frame)

        hand_mat = rig.pose.bones[f"hand.{side}"].matrix
        db = dumbbells[side]
        db.location = hand_mat @ grips[side]["centre"]
        db.rotation_mode = "QUATERNION"
        db.rotation_quaternion = Matrix((bar_axis, axis, bar_axis.cross(axis))).transposed().to_quaternion()
        db.keyframe_insert(data_path="location", frame=frame)
        db.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    stance_w = round(max(0.25, 0.30 * dims["shScale"]), 3) if dims["isFemale"] else 0.30
    hip_z_stand = standing_hip_z(rest, stance_w, factor=0.998)

    mats = studio_materials()
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    dumbbells = {}
    for side in "LR":
        unit, _, _ = create_dumbbell(side, HANDLE_RADIUS, mats)
        dumbbells[side] = unit

    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            pose_frame(rig, rest, dims, grips, dumbbells, hip_z_stand, stance_w, frame, phase)
    linearize_keys()

    def extra_check(sc, r, frame):
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Dumbbell handle.{s}"] for s in "LR"}
        w_objs = [sc.objects[f"Dumbbell weight.{s}.{i}"] for s in "LR" for i in (0, 1)]
        hand_res, extra_hits = check_handle_grip(sc, r, b, grips, h_objs, w_objs)
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in extra_hits.values())
        )
        return ok, {"handles": hand_res, "weights": extra_hits}

    cam_z = 0.87 if dims["isFemale"] else 0.96
    scale = 2.18 if dims["isFemale"] else 2.38
    cam_hero = {"position": [2.25, -4.85, cam_z + 0.56], "target": [0.0, -0.05, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, -0.05, cam_z + 0.09], "target": [0.0, -0.05, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
