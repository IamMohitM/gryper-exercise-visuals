"""Barbell Row."""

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
from equipment import create_olympic_barbell, studio_materials
from grip import hand_matrix, solve_both
from leg_frames import foot_forward
from mannequin import two_bone

HANDLE_RADIUS = 0.0145
TOE_OUT = math.radians(12.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_hinge(rig, rest, dims, hip_z_stand, stance_w, frame, phase):
    pitch = math.radians(56.0)
    hip = Vector((0.0, rest["hip"].y + 0.25 * dims["legScale"], hip_z_stand - 0.075 * dims["legScale"]))
    protract = 0.030 * (1.0 - phase) - 0.045 * phase
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.45, protraction=protract)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_w / 2.0
        hip_s = joints[f"hip.{side}"]
        fwd = foot_forward(side, TOE_OUT)
        knee_pole = hip_s + fwd * 0.85 + Vector((0.0, 0.0, -0.25))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, knee_pole, ft_origin, None, frame, toe_out=TOE_OUT)
    return joints


def pose_bar_and_arms(rig, joints, grips, barbell, grip_half_x, bar_y, bar_z, frame, phase):
    barbell.location = Vector((0.0, bar_y, bar_z))
    barbell.rotation_mode = "QUATERNION"
    barbell.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    barbell.keyframe_insert(data_path="location", frame=frame)
    barbell.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    palm0 = Vector((0.0, 1.0, 0.0))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * grip_half_x, bar_y, bar_z))
        palm = palm0
        bias = Vector((sign * 0.04, 0.14, 0.04 + 0.14 * phase))
        for _ in range(5):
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


def measure_lower_rib_z(scene, graph, bar_y, min_z_band):
    min_rib_z = 99.0
    for obj_name in ("body.surface.continuous-candidate", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        names = {g.index: g.name for g in obj.vertex_groups}
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body"):
                    if not any(names[g.group].startswith(("spine", "chest", "pelvis")) and g.weight > 0.35 for g in v.groups):
                        continue
                p = ev.matrix_world @ v.co
                if abs(p.x) < 0.16 and abs(p.y - bar_y) < 0.08 and p.z > min_z_band:
                    min_rib_z = min(min_rib_z, p.z)
        finally:
            ev.to_mesh_clear()
    return min_rib_z


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    stance_w = round(max(0.28, 0.34 * dims["shScale"]), 3) if dims["isFemale"] else 0.34
    grip_half_x = round(max(0.248, min(0.305, dims["shHalf"] * 1.49)), 3)

    mats = studio_materials()
    barbell, bar_shaft, bar_parts = create_olympic_barbell(HANDLE_RADIUS, plate_radius=0.205, mats=mats)
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    hip_z_stand = standing_hip_z(rest, stance_w)

    scene.frame_set(1)
    j0 = pose_hinge(rig, rest, dims, hip_z_stand, stance_w, 1, 0.0)
    sh = j0["shoulder.L"]
    upper = rig.data.bones["upper_arm.L"].length
    lower = rig.data.bones["forearm.L"].length
    cands0 = [hand_matrix(grips["L"], Vector((s, 0.0, 0.0)), Vector((0.0, 1.0, 0.0))) for s in (1.0, -1.0)]
    grip_off = max(cands0, key=lambda m: -m.col[1].z) @ grips["L"]["centre"]
    bot_y = sh.y - 0.015
    dx = (grip_half_x - grip_off.x) - sh.x
    dy = (bot_y - grip_off.y) - sh.y
    dz_max = math.sqrt(max(0.05, ((upper + lower) * 0.915) ** 2 - dx * dx - dy * dy))
    bot_z = sh.z - dz_max + grip_off.z

    top_y = sh.y + (0.115 * dims["armScale"])
    pose_hinge(rig, rest, dims, hip_z_stand, stance_w, 1, 1.0)
    bpy.context.view_layer.update()
    min_rib_z = measure_lower_rib_z(scene, bpy.context.evaluated_depsgraph_get(), top_y, min_z_band=0.66 * dims["legScale"])
    top_z = min_rib_z - HANDLE_RADIUS - 0.012

    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            joints = pose_hinge(rig, rest, dims, hip_z_stand, stance_w, frame, phase)
            bar_y = bot_y * (1.0 - phase) + top_y * phase
            bar_z = bot_z * (1.0 - phase) + top_z * phase
            pose_bar_and_arms(rig, joints, grips, barbell, grip_half_x, bar_y, bar_z, frame, phase)
    linearize_keys()
    print(f"ev0015[{gender}] grip={2*grip_half_x:.3f} bot=({bot_y:.3f},{bot_z:.3f}) top=({top_y:.3f},{top_z:.3f}) ribZ={min_rib_z:.3f}", flush=True)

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
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
        )
        return ok, {"handles": hand_res}

    cam_z = 0.72 if dims["isFemale"] else 0.80
    scale = 2.22 if dims["isFemale"] else 2.40
    cam_hero = {"position": [2.85, -4.05, cam_z + 0.68], "target": [0.0, 0.02, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, 0.02, cam_z + 0.08], "target": [0.0, 0.02, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
