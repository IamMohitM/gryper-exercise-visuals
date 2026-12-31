"""Barbell Bench Press."""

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
from equipment import create_flat_bench, create_olympic_barbell, studio_materials
from grip import hand_matrix, solve_both
from mannequin import two_bone

HANDLE_RADIUS = 0.0145
BENCH_TOP_Z = 0.45
TOE_OUT = math.radians(12.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


from supine import add_bodybuilding_arch, measure_torso_bounds, pose_supine_body


def pose_bar_and_arms(rig, joints, grips, barbell, grip_half_x, bar_y, bar_z, frame, phase=0.0):
    barbell.location = Vector((0.0, bar_y, bar_z))
    barbell.rotation_mode = "QUATERNION"
    barbell.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    barbell.keyframe_insert(data_path="location", frame=frame)
    barbell.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    palm0 = Vector((0.0, -1.0, 0.0))
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * grip_half_x, bar_y, bar_z))
        px = 1.15 * (1.0 - phase) + 0.78 * phase
        py = -0.18 * (1.0 - phase) - 0.68 * phase
        pole = shoulder + Vector((sign * px, py, -0.35))

        palm = palm0
        for _ in range(4):
            cands = [hand_matrix(grips[side], Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = Vector((1.0, 0.0, 0.0)).cross(fore_dir).normalized()
        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        el_deg = math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2)))))
        hum = Vector((abs(elbow.x - shoulder.x), -(elbow.y - shoulder.y), 0.0))
        tuck_deg = math.degrees(math.atan2(hum.x, max(1e-6, hum.y)))
        f_vert = math.degrees(math.acos(max(-1.0, min(1.0, fore_dir.dot(Vector((0.0, 0.0, 1.0)))))))
        metrics[side] = {
            "elbowDeg": round(el_deg, 1),
            "tuckDeg": round(tuck_deg, 1),
            "foreVertDeg": round(f_vert, 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return metrics


def solve_lockout_bar_z(rig, joints, grips, barbell, grip_half_x, bar_y, target_elbow_deg=166.0):
    sh = joints["shoulder.L"]
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    cands = [hand_matrix(grips["L"], Vector((s, 0.0, 0.0)), Vector((0.0, -1.0, 0.0))) for s in (1.0, -1.0)]
    h_rot = max(cands, key=lambda m: m.col[1].z)
    grip_off = h_rot @ grips["L"]["centre"]
    dx = (grip_half_x - grip_off.x) - sh.x
    dy = (bar_y - grip_off.y) - sh.y
    max_d = (upper + lower) * 0.9985
    hi = sh.z + math.sqrt(max(0.05, max_d * max_d - dx * dx - dy * dy)) + grip_off.z
    lo = hi - 0.12
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        try:
            m = pose_bar_and_arms(rig, joints, grips, barbell, grip_half_x, bar_y, mid, 1, phase=0.0)
            if m["L"]["elbowDeg"] < target_elbow_deg and m["L"]["wristDevDeg"] <= 24.7:
                lo = mid
            else:
                hi = mid
        except ValueError:
            hi = mid
    return lo


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    grip_half_x = round(max(0.248, min(0.310, dims["shHalf"] * 1.52)), 3)
    mats = studio_materials()
    create_flat_bench("Bench", length=1.24, width=0.30, top_z=BENCH_TOP_Z, center_y=-0.04, mats=mats)
    barbell, bar_shaft, bar_parts = create_olympic_barbell(HANDLE_RADIUS, plate_radius=0.215, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    add_bodybuilding_arch(scene, rest, dims, lift_metres=0.036 if not dims["isFemale"] else 0.028)

    hip_z = 0.545 if not dims["isFemale"] else 0.525
    for _ in range(3):
        scene.frame_set(1)
        joints_cal = pose_supine_body(rig, rest, dims, hip_z, 1)
        top_y = joints_cal["shoulder.L"].y + 0.01
        top_z = solve_lockout_bar_z(rig, joints_cal, grips, barbell, grip_half_x, top_y, target_elbow_deg=168.5)
        pose_bar_and_arms(rig, joints_cal, grips, barbell, grip_half_x, top_y, top_z, 1)
        bpy.context.view_layer.update()
        min_back_z, _ = measure_torso_bounds(scene, bpy.context.evaluated_depsgraph_get())
        hip_z += (BENCH_TOP_Z + 0.001 - min_back_z)
    scene.frame_set(1)
    joints_cal = pose_supine_body(rig, rest, dims, hip_z, 1)
    top_y = joints_cal["shoulder.L"].y + 0.01
    top_z = solve_lockout_bar_z(rig, joints_cal, grips, barbell, grip_half_x, top_y, target_elbow_deg=168.5)
    top_m = pose_bar_and_arms(rig, joints_cal, grips, barbell, grip_half_x, top_y, top_z, 1)
    bpy.context.view_layer.update()
    _, max_chest_z = measure_torso_bounds(scene, bpy.context.evaluated_depsgraph_get())
    bot_y = joints_cal["shoulder.L"].y - (0.145 * dims["torsoH"] / 0.5979)
    bot_z = max_chest_z + HANDLE_RADIUS + 0.008

    bot_m = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            joints = pose_supine_body(rig, rest, dims, hip_z, frame)
            y_t = phase ** 1.05 if frame <= 50 else phase ** 0.72
            bar_y = top_y * (1.0 - y_t) + bot_y * y_t
            bar_z = top_z * (1.0 - phase) + bot_z * phase
            m = pose_bar_and_arms(rig, joints, grips, barbell, grip_half_x, bar_y, bar_z, frame, phase=phase)
            if frame == 50:
                bot_m = m
    linearize_keys()
    print(f"ev0001[{gender}] hip_z={hip_z:.4f} grip={2*grip_half_x:.2f}m bar_z={top_z:.3f}->{bot_z:.3f} TOP={top_m['L']} BOT={bot_m['L']}", flush=True)

    extra_bar_names = [o.name for o in bar_parts if o != bar_shaft]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {"L": sc.objects["Barbell shaft"], "R": sc.objects["Barbell shaft"]}
        extras = [sc.objects[n] for n in extra_bar_names if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        min_back, max_chest = measure_torso_bounds(sc, graph)
        bar_obj = sc.objects["Barbell"]
        chest_clearance = (bar_obj.location.z - HANDLE_RADIUS) - max_chest
        bench_gap = min_back - BENCH_TOP_Z
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and chest_clearance >= 0.004
            and -0.003 <= bench_gap <= 0.005
        )
        return ok, {"handles": hand_res, "chestClearance": round(chest_clearance, 5), "benchGap": round(bench_gap, 5)}

    scale = 2.26 if dims["isFemale"] else 2.42
    cam_hero = {"position": [2.95, -3.45, 2.20], "target": [0.0, -0.05, 0.60], "orthoScale": scale}
    cam_side = {"position": [4.60, -0.05, 0.74], "target": [0.0, -0.05, 0.60], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
