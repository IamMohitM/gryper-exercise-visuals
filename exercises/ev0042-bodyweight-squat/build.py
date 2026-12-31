"""Bodyweight Squat."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Vector


from common import (
    asymmetric_cycle_wave,
    check_floor_feet,
    clear_scene,
    curl_relaxed_fingers,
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
from leg_frames import foot_forward

TOE_OUT = math.radians(15.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_frame(rig, rest, dims, hip_z_stand, hip_z_bot, stance_w, frame, phase):
    # Smooth knee-flexion-driven descent (eliminates near-extension knee-snap)
    flex_stand, flex_bot = math.radians(15.0), math.radians(122.0)
    flex = flex_stand + (flex_bot - flex_stand) * phase
    c0, c1 = math.cos(0.5 * flex_stand), math.cos(0.5 * flex_bot)
    z_t = (c0 - math.cos(0.5 * flex)) / (c0 - c1)

    hip_z = hip_z_stand * (1.0 - z_t) + hip_z_bot * z_t
    pitch_t = 0.50 * phase + 0.50 * math.sin(0.5 * math.pi * phase)
    hip_y = rest["hip"].y * (1.0 - pitch_t) + (rest["hip"].y + 0.265 * dims["legScale"]) * pitch_t
    hip = Vector((0.0, hip_y, hip_z))
    pitch = math.radians(3.0 + 31.0 * pitch_t)
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.25, protraction=0.05 * phase)

    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_w / 2.0
        hip_s = joints[f"hip.{side}"]
        fwd = foot_forward(side, TOE_OUT)
        knee_pole = hip_s + fwd * 0.90 + Vector((0.0, 0.0, 0.02))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        knee = place_leg(rig, side, hip_s, ankle, knee_pole, ft_origin, None, frame, toe_out=TOE_OUT)
        v1 = (hip_s - knee).normalized()
        v2 = (ankle - knee).normalized()
        metrics[side] = {
            "kneeDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "hipMinusKneeZ": round(hip_s.z - knee.z, 3),
        }

    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper_len = (rest[f"shoulder.{side}"] - rest[f"elbow.{side}"]).length
        lower_len = (rest[f"elbow.{side}"] - rest[f"wrist.{side}"]).length

        down_x = 0.25 if dims["isFemale"] else 0.33
        down_dir = Vector((sign * down_x, -0.10, -1.0)).normalized()
        fwd_dir = Vector((sign * 0.10, -0.97, -0.12)).normalized()
        upper_dir = down_dir.lerp(fwd_dir, phase).normalized()
        elbow = shoulder + upper_dir * upper_len

        flex_e = math.radians(16.0 + 8.0 * phase)
        bend_ref = Vector((-sign * 0.16 * phase, -1.0, 0.35 + 0.65 * phase)).normalized()
        bend_ref = perpendicular(bend_ref, upper_dir).normalized()
        forearm_dir = (upper_dir * math.cos(flex_e) + bend_ref * math.sin(flex_e)).normalized()
        wrist = elbow + forearm_dir * lower_len

        axis = forearm_dir
        posterior = perpendicular(bend_direction(shoulder, elbow, wrist), axis).normalized()
        roll = math.radians(88.0 + 18.0 * phase)
        palm = (-posterior * math.cos(roll) + medial(axis, posterior, side) * math.sin(roll)).normalized()
        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, None, None, frame)
        curl_relaxed_fingers(rig, side, 26.0, frame)
    return metrics


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    stance_w = round(max(0.32, 0.39 * dims["shScale"]), 3) if dims["isFemale"] else 0.39
    hip_z_stand = standing_hip_z(rest, stance_w, factor=0.990)
    hip_z_bot = dims["ankleZ"] + 0.431 * dims["legLen"]

    bot_metrics = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            m = pose_frame(rig, rest, dims, hip_z_stand, hip_z_bot, stance_w, frame, phase)
            if frame == 50:
                bot_metrics = m
    linearize_keys()
    print(f"ev0042[{gender}] stance={stance_w} BOT={bot_metrics['L']}", flush=True)

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        feet = check_floor_feet(sc, b, graph)
        ok = all(abs(f["minZ"]) < 0.004 and f["within3mm"] > 0 for f in feet.values())
        return ok, {"feet": feet}

    cam_z = 0.72 if dims["isFemale"] else 0.80
    scale = 2.06 if dims["isFemale"] else 2.24
    cam_hero = {"position": [2.75, -3.95, cam_z + 0.75], "target": [0.0, 0.07, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, 0.07, cam_z + 0.12], "target": [0.0, 0.07, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
