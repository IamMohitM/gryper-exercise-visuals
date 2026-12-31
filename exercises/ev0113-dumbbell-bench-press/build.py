"""Dumbbell Bench Press."""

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
    verify_source,
)
from supine import add_bodybuilding_arch, measure_torso_bounds, pose_supine_body
from equipment import create_dumbbell, create_flat_bench, studio_materials
from grip import hand_matrix, solve_both
from mannequin import two_bone

HANDLE_RADIUS = 0.0155
BENCH_TOP_Z = 0.45

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_dumbbells_and_arms(rig, joints, grips, dumbbells, half_x, bar_y, bar_z, yaw_rad, frame, phase=0.0):
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * half_x, bar_y, bar_z))

        # Natural ~45° elbow tuck at bottom, slightly wider at top lockout
        px = 1.10 * (1.0 - phase) + 0.80 * phase
        py = -0.22 * (1.0 - phase) - 0.65 * phase
        pole = shoulder + Vector((sign * px, py, -0.35))


        # dumbbell points up towards the head, the little-finger end out towards the feet.
        bar_axis_base = Vector((math.cos(yaw_rad), -sign * math.sin(yaw_rad), 0.0)).normalized()
        palm = Vector((0.0, -1.0, 0.0))
        for _ in range(4):
            cands = [hand_matrix(grips[side], bar_axis_base * s, palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = bar_axis_base.cross(fore_dir).normalized()
            if palm.y > 0:
                palm = -palm

        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)

        # Place dumbbell along grip axis aligned to the solved hand matrix
        hand_mat = rig.pose.bones[f"hand.{side}"].matrix
        db = dumbbells[side]
        db.location = hand_mat @ grips[side]["centre"]
        db_x = bar_axis_base
        db_z = fore_dir - db_x * fore_dir.dot(db_x)
        if db_z.length < 1e-4:
            db_z = Vector((0.0, 0.0, 1.0))
        else:
            db_z.normalize()
        db_y = db_z.cross(db_x).normalized()
        db.rotation_mode = "QUATERNION"
        db.rotation_quaternion = Matrix((db_x, db_y, db_z)).transposed().to_quaternion()
        db.keyframe_insert(data_path="location", frame=frame)
        db.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        el_deg = math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2)))))
        metrics[side] = {
            "elbowDeg": round(el_deg, 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return metrics


def solve_lockout_z(rig, joints, grips, dumbbells, half_x, top_y, yaw_rad, target_elbow_deg=166.0):
    sh = joints["shoulder.L"]
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    bar_axis = Vector((math.cos(yaw_rad), -math.sin(yaw_rad), 0.0)).normalized()
    cands = [hand_matrix(grips["L"], bar_axis * s, Vector((0.0, -1.0, 0.0))) for s in (1.0, -1.0)]
    h_rot = max(cands, key=lambda m: m.col[1].z)
    grip_off = h_rot @ grips["L"]["centre"]
    dx = (half_x - grip_off.x) - sh.x
    dy = (top_y - grip_off.y) - sh.y
    max_d = (upper + lower) * 0.998
    hi = sh.z + math.sqrt(max(0.05, max_d * max_d - dx * dx - dy * dy)) + grip_off.z
    lo = hi - 0.14
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        try:
            m = pose_dumbbells_and_arms(rig, joints, grips, dumbbells, half_x, top_y, mid, yaw_rad, 1, phase=0.0)
            if m["L"]["elbowDeg"] < target_elbow_deg and m["L"]["wristDevDeg"] <= 24.5:
                lo = mid
            else:
                hi = mid
        except ValueError:
            hi = mid
    return lo


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    mats = studio_materials()
    create_flat_bench("Bench", length=1.24, width=0.30, top_z=BENCH_TOP_Z, center_y=-0.04, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    dumbbells = {}
    for side in "LR":
        unit, _, _ = create_dumbbell(side, HANDLE_RADIUS, mats)
        dumbbells[side] = unit

    add_bodybuilding_arch(scene, rest, dims, lift_metres=0.036 if not dims["isFemale"] else 0.028)

    top_half_x = round(max(0.205, min(0.245, dims["shHalf"] * 1.12)), 3)
    bot_half_x = round(max(0.285, min(0.355, dims["shHalf"] * 1.62)), 3)
    yaw_top = math.radians(38.0)
    yaw_bot = math.radians(45.0)

    hip_z = 0.545 if not dims["isFemale"] else 0.525
    for _ in range(3):
        scene.frame_set(1)
        joints_cal = pose_supine_body(rig, rest, dims, hip_z, 1)
        top_y = joints_cal["shoulder.L"].y - 0.02
        with defer_meshes():
            top_z = solve_lockout_z(rig, joints_cal, grips, dumbbells, top_half_x, top_y, yaw_top, target_elbow_deg=167.0)
        pose_dumbbells_and_arms(rig, joints_cal, grips, dumbbells, top_half_x, top_y, top_z, yaw_top, 1)
        bpy.context.view_layer.update()
        min_back_z, _ = measure_torso_bounds(scene, bpy.context.evaluated_depsgraph_get())
        hip_z += (BENCH_TOP_Z + 0.001 - min_back_z)

    scene.frame_set(1)
    joints_cal = pose_supine_body(rig, rest, dims, hip_z, 1)
    top_y = joints_cal["shoulder.L"].y - 0.02
    with defer_meshes():
        top_z = solve_lockout_z(rig, joints_cal, grips, dumbbells, top_half_x, top_y, yaw_top, target_elbow_deg=167.0)
    top_m = pose_dumbbells_and_arms(rig, joints_cal, grips, dumbbells, top_half_x, top_y, top_z, yaw_top, 1)
    bpy.context.view_layer.update()
    _, max_chest_z = measure_torso_bounds(scene, bpy.context.evaluated_depsgraph_get())

    bot_y = joints_cal["shoulder.L"].y - (0.135 * dims["torsoH"] / 0.5979)
    # Bottom height slightly above mid-chest level so elbows tuck comfortably and weights clear ribs/chest
    bot_z = max_chest_z + 0.042

    bot_m = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            joints = pose_supine_body(rig, rest, dims, hip_z, frame)
            half_x = top_half_x * (1.0 - phase) + bot_half_x * phase
            bar_y = top_y * (1.0 - phase) + bot_y * phase
            bar_z = top_z * (1.0 - phase) + bot_z * phase
            yaw = yaw_top * (1.0 - phase) + yaw_bot * phase
            m = pose_dumbbells_and_arms(rig, joints, grips, dumbbells, half_x, bar_y, bar_z, yaw, frame, phase=phase)
            if frame == 50:
                bot_m = m
    linearize_keys()
    print(f"ev0113[{gender}] hip_z={hip_z:.4f} hx={top_half_x:.3f}->{bot_half_x:.3f} z={top_z:.3f}->{bot_z:.3f} TOP={top_m['L']} BOT={bot_m['L']}", flush=True)

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Dumbbell handle.{s}"] for s in "LR"}
        w_objs = [sc.objects[f"Dumbbell weight.{s}.{i}"] for s in "LR" for i in (0, 1)]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, w_objs, graph)
        min_back, _ = measure_torso_bounds(sc, graph)
        bench_gap = min_back - BENCH_TOP_Z
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and -0.003 <= bench_gap <= 0.005
        )
        return ok, {"handles": hand_res, "weights": equip_hits, "benchGap": round(bench_gap, 5)}

    scale = 2.15 if dims["isFemale"] else 2.30
    cam_hero = {"position": [2.85, -3.45, 2.15], "target": [0.0, -0.05, 0.62], "orthoScale": scale}
    cam_side = {"position": [4.50, -0.05, 0.76], "target": [0.0, -0.05, 0.62], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
