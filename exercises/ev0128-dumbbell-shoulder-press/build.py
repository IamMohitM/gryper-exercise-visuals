"""Dumbbell Shoulder Press."""
import math

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from arms_seat import (BODY, BRA, SHORTS, elbow_angles, flat_feet, grip_arm, hands_ok, key_object, surface_points)
from common import (asymmetric_cycle_wave, check_floor_feet, check_handle_grip, clear_scene, defer_meshes,
                    linearize_keys, load_athlete, pose_torso, verify_source)
from equipment import create_dumbbell, studio_materials
from grip import solve_both
from machines_upper import create_upright_bench
from shoulders import elevation_for_angle_deg

HANDLE_RADIUS = 0.0155
SEAT_TOP_Z = 0.46
LEAN = math.radians(-12.0)
HIP_Y = 0.04
TOE_OUT = math.radians(14.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_body(rig, rest, dims, hip_z, frame, phase):
    elev = elevation_for_angle_deg(70.0 * (1 - phase) + 165.0 * phase)
    joints = pose_torso(rig, rest, Vector((0, HIP_Y, hip_z)), LEAN, frame, head_pitch=LEAN * 0.45,
                        protraction=-0.030, elevation=elev)
    flat_feet(rig, rest, joints, 0.20 * dims["hipHalf"] / 0.1142, -0.42 if not dims["isFemale"] else -0.37, TOE_OUT, frame)
    return joints


def press_arms(rig, joints, grips, dumbbells, offset, yaw, frame, phase):
    """`offset` is the left handle centre relative to the left shoulder."""
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        centre = shoulder + Vector((sign * offset.x, offset.y, offset.z))
        # Little-finger end forward, thumb end back: the natural diagonal of the scapular plane.
        axis = Vector((math.cos(yaw), -sign * math.sin(yaw), 0.0))
        pole = shoulder + Vector((sign * 0.90, -0.52, -0.75 * (1 - phase) - 0.10 * phase))
        m = grip_arm(rig, side, grips[side], shoulder, centre, axis, pole,
                     Vector((-sign * math.sin(yaw), -math.cos(yaw), 0.0)), frame)
        fore = (m["wrist"] - m["elbow"]).normalized()
        up = (fore - axis * fore.dot(axis)).normalized()
        key_object(dumbbells[side], frame, centre, Matrix((axis, up.cross(axis), up)).transposed())
        out[side] = m
    return out


def solve_lockout(rig, joints, grips, dumbbells, top, yaw, target=170.0):
    lo, hi = 0.40, 0.72
    for _ in range(16):
        mid = (lo + hi) / 2
        try:
            m = press_arms(rig, joints, grips, dumbbells, Vector((top.x, top.y, mid)), yaw, 1, 1.0)["L"]
            ok = m["elbowDeg"] < target
        except ValueError:
            ok = False
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, CYCLE_FRAMES

    mats = studio_materials()
    graph = bpy.context.evaluated_depsgraph_get
    grips = solve_both(rig, body, graph(), {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    dumbbells = {s: create_dumbbell(s, HANDLE_RADIUS, mats)[0] for s in "LR"}

    # Sit the glutes on the pad, then bring the back pad to the back.
    hip_z = SEAT_TOP_Z + 0.11
    for _ in range(3):
        pose_body(rig, rest, dims, hip_z, 1, 0.0)
        bpy.context.view_layer.update()
        seat_pts = [p for p in surface_points(scene, graph(), groups={"pelvis", "thigh.L", "thigh.R"})
                    if abs(p.x) < 0.16 and -0.14 < p.y < 0.20]
        hip_z += SEAT_TOP_Z + 0.001 - min(p.z for p in seat_pts)
    scale = dims["armScale"]
    low = Vector((0.165 * scale, -0.105 * scale, 0.225 * scale))
    top = Vector((0.035 * scale, -0.035 * scale, 0.0))
    yaw_low, yaw_top = math.radians(32.0), math.radians(24.0)
    joints = pose_body(rig, rest, dims, hip_z, 1, 0.0)
    press_arms(rig, joints, grips, dumbbells, low, yaw_low, 1, 0.0)  # raised arms change the shape of the back
    bpy.context.view_layer.update()
    normal = Matrix.Rotation(LEAN, 3, "X") @ Vector((0, 1, 0))  # out of the back
    along = Matrix.Rotation(LEAN, 3, "X") @ Vector((0, 0, 1))
    hip = Vector((0, HIP_Y, hip_z))
    back = [p for p in surface_points(scene, graph(), names=(BODY, SHORTS, BRA), groups={"spine", "pelvis"})
            if abs(p.x) < 0.14 and 0.05 < (p - hip).dot(along) < 0.95 * dims["torsoH"]]
    face = max((p - hip).dot(normal) for p in back) + 0.001
    back_len = dims["torsoH"] * 1.10
    origin = hip + normal * face + along * (SEAT_TOP_Z + 0.015 - hip_z)
    eq = create_upright_bench(SEAT_TOP_Z, HIP_Y - 0.02, 90 + math.degrees(LEAN), origin, back_len, mats)

    with defer_meshes():
        joints_top = pose_body(rig, rest, dims, hip_z, 1, 1.0)
        top.z = solve_lockout(rig, joints_top, grips, dumbbells, top, yaw_top)
        # Fix both ends in space so shoulder movement never bends the dumbbell path.
        world_low = joints["shoulder.L"] + low
        world_top = joints_top["shoulder.L"] + top
        key = {}
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            j = pose_body(rig, rest, dims, hip_z, frame, phase)
            centre = world_low.lerp(world_top, phase)
            centre.x += 0.030 * math.sin(math.pi * phase)  # slight outward arc around the head
            key[frame] = press_arms(rig, j, grips, dumbbells, centre - j["shoulder.L"],
                                    yaw_low * (1 - phase) + yaw_top * phase, frame, phase)["L"]
    linearize_keys()
    print(f"ev0128[{gender}] hipZ={hip_z:.3f} low={ {k: key[1][k] for k in ('elbowDeg', 'wristDevDeg')} } "
          f"top={ {k: key[27][k] for k in ('elbowDeg', 'wristDevDeg')} } "
          f"maxWrist={max(m['wristDevDeg'] for m in key.values())}", flush=True)

    def extra_check(sc, r, frame):
        g = bpy.context.evaluated_depsgraph_get()
        b = sc.objects[BODY]
        weights = [sc.objects[f"Dumbbell weight.{s}.{i}"] for s in "LR" for i in (0, 1)]
        hands, hits = check_handle_grip(sc, r, b, grips, {s: sc.objects[f"Dumbbell handle.{s}"] for s in "LR"}, weights, g)
        feet = check_floor_feet(sc, b, g)
        elbows = elbow_angles(r)
        pad = sc.objects["Press bench back pad"]
        inv = pad.matrix_world.inverted()
        gap = -max(p.y for p in (inv @ q for q in surface_points(sc, g, names=(BODY, SHORTS, BRA), groups={"spine", "pelvis"}))
                   if abs(p.x) < 0.14 and abs(p.z) < back_len / 2) - 0.033
        rng = min(elbows.values()) >= 164.0 if 24 <= frame <= 30 else True
        if frame in (1, 79, 80, 81):
            rng = max(elbows.values()) <= 80.0
        ok = (hands_ok(hands, hits) and rng and -0.004 <= gap <= 0.008
              and all(-0.004 <= f["minZ"] <= 0.008 for f in feet.values()))
        return ok, {"handles": hands, "weights": hits, "feet": feet, "elbowDeg": elbows, "backGapM": round(gap, 4)}

    cam_z = 0.96 if not dims["isFemale"] else 0.90
    ortho = 2.30 if not dims["isFemale"] else 2.12
    target = [0.0, 0.0, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                      {"position": [2.95, -3.95, cam_z + 0.55], "target": target, "orthoScale": ortho},
                      {"position": [4.6, 0.0, cam_z + 0.12], "target": target, "orthoScale": ortho},
                      extra_frame_check=extra_check, quick=quick, gender=gender)
