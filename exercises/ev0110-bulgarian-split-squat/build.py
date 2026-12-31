"""Bulgarian Split Squat."""

import json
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
from arm_frames import bend_direction, medial, perpendicular
from contact_checks import inspect_contacts
from equipment import create_dumbbell, create_flat_bench, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward

HANDLE_RADIUS = 0.0155
TOE_OUT = math.radians(6.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_frame(rig, rest, dims, grips, dumbbells, bench_y, rear_ankle_z, frame, phase, lead_side="L"):
    trail_side = "R" if lead_side == "L" else "L"
    ls = 1.0 if lead_side == "L" else -1.0
    ts = -ls
    sc = dims["legScale"]

    hip_z_top = dims["ankleZ"] + 0.874 * dims["legLen"]
    hip_z_bot = dims["ankleZ"] + 0.542 * dims["legLen"]
    hip_y = (0.03 * sc) * (1.0 - phase) + (0.11 * sc) * phase
    hip = Vector((0.0, hip_y, hip_z_top * (1.0 - phase) + hip_z_bot * phase))
    pitch = math.radians(9.0 + 9.0 * phase)
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.30, protraction=0.02)

    ankle_f = rest[f"ankle.{lead_side}"].copy()
    ankle_f.x = ls * round(0.165 * (dims["hipHalf"] / 0.1142), 3)
    ankle_f.y = -0.27 * sc
    hip_f = joints[f"hip.{lead_side}"]
    pole_f = hip_f + foot_forward(lead_side, TOE_OUT) * 0.85 + Vector((0.0, 0.0, 0.02))
    ft_f = rig.data.bones[f"foot.{lead_side}"]
    place_leg(rig, lead_side, hip_f, ankle_f, pole_f, ft_f.head_local + (ankle_f - rest[f"ankle.{lead_side}"]),
              None, frame, toe_out=TOE_OUT)

    ankle_r = Vector((ts * round(0.145 * (dims["hipHalf"] / 0.1142), 3), bench_y - 0.09, rear_ankle_z))
    hip_r = joints[f"hip.{trail_side}"]
    pole_r = hip_r + Vector((ts * 0.03, -0.35, -0.85))
    rear_rot = Matrix.Rotation(math.radians(164.0), 3, "X")
    ft_r = rig.data.bones[f"foot.{trail_side}"]
    ft_r_origin = ankle_r + rear_rot @ (ft_r.head_local - rest[f"ankle.{trail_side}"])
    place_leg(rig, trail_side, hip_r, ankle_r, pole_r, ft_r_origin,
              rear_rot @ ft_r.matrix_local.to_3x3(), frame, toe_out=0.0)

    splay = 0.275 if dims["isFemale"] else 0.305
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper_len = rig.data.bones[f"upper_arm.{side}"].length
        lower_len = rig.data.bones[f"forearm.{side}"].length

        upper_dir = Vector((sign * splay, -0.05, -1.0)).normalized()
        elbow = shoulder + upper_dir * upper_len
        angle = math.radians(14.0)
        fwd = perpendicular(Vector((0.0, -1.0, 0.0)), upper_dir).normalized()
        fore_dir = (upper_dir * math.cos(angle) + fwd * math.sin(angle)).normalized()
        wrist = elbow + fore_dir * lower_len

        axis = fore_dir
        posterior = perpendicular(bend_direction(shoulder, elbow, wrist), axis).normalized()
        roll = math.radians(86.0)
        palm = (-posterior * math.cos(roll) + medial(axis, posterior, side) * math.sin(roll)).normalized()
        bar_axis = axis.cross(palm).normalized()
        cands = [hand_matrix(grips[side], bar_axis * s, palm) for s in (1.0, -1.0)]
        h_rot = max(cands, key=lambda m: m.col[1].dot(axis))

        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        hand_mat = rig.pose.bones[f"hand.{side}"].matrix
        db = dumbbells[side]
        db.location = hand_mat @ grips[side]["centre"]
        db.rotation_mode = "QUATERNION"
        db.rotation_quaternion = Matrix((bar_axis, axis, bar_axis.cross(axis))).transposed().to_quaternion()
        db.keyframe_insert(data_path="location", frame=frame)
        db.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def foot_bounds(scene, body, side, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    try:
        zs = [(ev.matrix_world @ v.co).z for v in mesh.vertices
              if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
        return min(zs)
    finally:
        ev.to_mesh_clear()


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    bench_top_z = 0.44 if not dims["isFemale"] else 0.40
    bench_y = round(0.72 * dims["legScale"], 3)

    mats = studio_materials()
    bench_root, _ = create_flat_bench("Split bench", length=1.08, width=0.30,
                                      top_z=bench_top_z, center_y=0.0, mats=mats)
    bench_root.location = (0.0, bench_y, 0.0)
    bench_root.rotation_euler.z = math.pi / 2.0

    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    dumbbells = {}
    for side in "LR":
        unit, _, _ = create_dumbbell(side, HANDLE_RADIUS, mats)
        dumbbells[side] = unit

    rear_z_top = bench_top_z + 0.075
    scene.frame_set(1)
    pose_frame(rig, rest, dims, grips, dumbbells, bench_y, rear_z_top, 1, 0.0, lead_side="L")
    bpy.context.view_layer.update()
    rear_z_top += (bench_top_z + 0.0012 - foot_bounds(scene, body, "R", bpy.context.evaluated_depsgraph_get()))

    rear_z_bot = rear_z_top
    pose_frame(rig, rest, dims, grips, dumbbells, bench_y, rear_z_bot, 1, 1.0, lead_side="L")
    bpy.context.view_layer.update()
    rear_z_bot += (bench_top_z + 0.0012 - foot_bounds(scene, body, "R", bpy.context.evaluated_depsgraph_get()))

    mirror_results = []
    for label, ph, rz in (("top", 0.0, rear_z_top), ("bottom", 1.0, rear_z_bot)):
        pose_frame(rig, rest, dims, grips, dumbbells, bench_y, rz, 1, ph, lead_side="R")
        bpy.context.view_layer.update()
        guard = inspect_contacts(scene, rig)
        mirror_results.append({
            "pose": label,
            "leadSide": "R",
            "bodyGuardPass": not guard["blockingContactDefect"],
            "rearFootMinZ": round(foot_bounds(scene, body, "L", bpy.context.evaluated_depsgraph_get()), 5),
        })
    mirror_pass = all(m["bodyGuardPass"] for m in mirror_results)

    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            rz = rear_z_top * (1.0 - phase) + rear_z_bot * phase
            pose_frame(rig, rest, dims, grips, dumbbells, bench_y, rz, frame, phase, lead_side="L")
    linearize_keys()

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Dumbbell handle.{s}"] for s in "LR"}
        w_objs = [sc.objects[f"Dumbbell weight.{s}.{i}"] for s in "LR" for i in (0, 1)]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, w_objs, graph)
        front_z = foot_bounds(sc, b, "L", graph)
        rear_z = foot_bounds(sc, b, "R", graph)
        ok = (
            mirror_pass
            and all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                    for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and abs(front_z) < 0.004
            and -0.003 <= (rear_z - bench_top_z) <= 0.006
        )
        return ok, {
            "handles": hand_res,
            "frontFootZ": round(front_z, 5),
            "rearFootGap": round(rear_z - bench_top_z, 5),
            "mirroredStancePass": mirror_pass,
        }

    cam_z = 0.72 if dims["isFemale"] else 0.80
    scale = 2.20 if dims["isFemale"] else 2.38
    cam_hero = {"position": [3.05, -3.65, cam_z + 0.75], "target": [0.0, 0.14, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.65, 0.14, cam_z + 0.12], "target": [0.0, 0.14, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    report = verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
    report["mirroredStanceCheck"] = mirror_results
    (out_dir / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
