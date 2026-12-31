"""Lying Leg Curl."""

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
from equipment import studio_materials
from grip import hand_matrix, solve_both
from mannequin import two_bone
from cable_machines import create_lying_leg_curl_machine

HANDLE_RADIUS = 0.0155
PAD_TOP_Z = 0.56
ROLLER_RADIUS = 0.054

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def measure_prone_front_min_z(scene, graph):
    min_z = 99.0
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body"):
                    if not any(names.get(g.group) in {"pelvis", "spine", "thigh.L", "thigh.R"} and g.weight > 0.35 for g in v.groups):
                        continue
                p = ev.matrix_world @ v.co
                if abs(p.x) < 0.18 and -0.58 <= p.y <= 0.22:
                    min_z = min(min_z, p.z)
        finally:
            ev.to_mesh_clear()
    return min_z


def deepest_curl(scene, knee_yz, lever_radius, roller_z_off, clearance=0.006, limit=140):
    """Largest knee flexion (degrees) that keeps the roller just clear of the glutes and thighs."""
    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj_name in ("clothing.shorts.fitted", "body.surface.continuous-candidate"):
        obj = scene.objects[obj_name]
        moving = {g.index for g in obj.vertex_groups if g.name.startswith(("shin", "foot"))}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                if sum(g.weight for g in v.groups if g.group in moving) < 0.05:
                    p = ev.matrix_world @ v.co
                    if abs(p.x) < 0.24:
                        points.append((p.y, p.z))
        finally:
            ev.to_mesh_clear()
    for flex in range(limit, 110, -1):
        c, s = math.cos(math.radians(flex)), math.sin(math.radians(flex))
        y = knee_yz[0] + lever_radius * c - roller_z_off * s
        z = knee_yz[1] + lever_radius * s + roller_z_off * c
        if min(math.hypot(py - y, pz - z) for py, pz in points) > ROLLER_RADIUS + clearance:
            return float(flex)
    raise ValueError("The roller meets the glutes before a full curl")


def pose_prone_curl(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x,
                    knee_flex_deg, frame, phase):
    # Prone: pitch = +pi/2 rotates rest +Z (head) to -Y and rest -Y (front) to -Z (face down onto pad)
    pitch = math.pi / 2.0
    head_pitch = math.radians(76.0)
    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=head_pitch, protraction=0.015)

    # Arms reach forward/down to grip front stabilization handles under the head edge of the pad
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * handle_half_x, handle_y, handle_z))
        pole = Vector((sign * (handle_half_x + 0.04), shoulder.y - 0.14, handle_z - 0.04))

        bar_axis = Vector((0.0, 0.0, 1.0))
        palm = Vector((-sign, 0.0, 0.0))
        fore_dir = Vector((0.0, -1.0, 0.0))
        for _ in range(4):
            cands = [hand_matrix(grips[side], bar_axis * s, palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].dot(fore_dir))
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = bar_axis.cross(fore_dir).normalized()
            if palm.x * sign > 0:
                palm = -palm
        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        metrics[f"wrist_{side}"] = round(rep["wristDeviationDegrees"], 1)

    # Legs: thighs stay flat on pad extending toward +Y; shins curl upward (+Z) around knee axis
    flex_rad = math.radians(knee_flex_deg)
    knee_pos = {}
    ankle_pos = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        thigh_len = rig.data.bones[f"thigh.{side}"].length
        shin_len = rig.data.bones[f"shin.{side}"].length
        # Thigh extends cleanly along +Y with very slight downward rest tilt (-2 deg)
        thigh_dir = Vector((sign * 0.03, math.cos(math.radians(2.0)), -math.sin(math.radians(2.0)))).normalized()
        knee = hip_s + thigh_dir * thigh_len
        # Shin rotates upward from +Y toward +Z by knee_flex_deg
        shin_dir = Vector((0.0, math.cos(flex_rad), math.sin(flex_rad))).normalized()
        ankle = knee + shin_dir * shin_len
        # Knee front (patella) points downward (-Z) in prone lying
        pole = knee + Vector((0.0, 0.0, -0.50))

        # Foot neutral / slightly dorsiflexed relative to shin
        ft_bone = rig.data.bones[f"foot.{side}"]
        # Rotate rest foot (+Z shin -> shin_dir) around X: rest shin points -Z; our shin points (0, cos f, sin f)
        foot_rot = Matrix.Rotation(math.pi / 2.0 + flex_rad + math.radians(10.0), 3, "X")
        ft_origin = ankle + foot_rot @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_rot @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)
        knee_pos[side] = knee
        ankle_pos[side] = ankle

    # Rotate lever pivot synchronously around world X so ankle roller rides cleanly behind lower calves!
    # At local +Y, positive X rotation lifts +Y toward +Z: Rx(theta)*(0, y, z) = (0, y cos t - z sin t, y sin t + z cos t)
    lp = eq["lever_pivot"]
    lp.rotation_mode = "XYZ"
    lp.rotation_euler = (flex_rad, 0.0, 0.0)
    lp.keyframe_insert(data_path="rotation_euler", frame=frame)

    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + 0.24 * phase
    stack.keyframe_insert(data_path="location", frame=frame)

    return joints, knee_pos, ankle_pos, metrics


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    hip_y = -0.18 if not dims["isFemale"] else -0.15
    hip_z = 0.675 if not dims["isFemale"] else 0.655

    # Solve finger wrap in rest pose before posing torso
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    # Compute exact knee axis position and lever radius for this profile before constructing machine
    joints_est = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), math.pi / 2.0, 1, head_pitch=math.radians(76.0))
    thigh_len = rig.data.bones["thigh.L"].length
    shin_len = rig.data.bones["shin.L"].length
    knee_axis_y = round(joints_est["hip.L"].y + thigh_len * math.cos(math.radians(2.0)), 3)
    knee_axis_z = round(joints_est["hip.L"].z - thigh_len * math.sin(math.radians(2.0)), 3)
    lever_radius = round(shin_len * 0.84, 3)

    sh_y = joints_est["shoulder.L"].y
    handle_y = round(sh_y - 0.36, 3)
    handle_z = round(PAD_TOP_Z - 0.02, 3)
    handle_half_x = round(max(0.21, min(0.26, dims["shHalf"] * 1.18)), 3)
    pad_front_y = round(sh_y - 0.12, 3)
    pad_rear_y = round(knee_axis_y - 0.045, 3)

    mats = studio_materials()
    eq = create_lying_leg_curl_machine(
        pad_top_z=PAD_TOP_Z, pad_front_y=pad_front_y, pad_rear_y=pad_rear_y,
        knee_axis_y=knee_axis_y, knee_axis_z=knee_axis_z, lever_radius=lever_radius,
        roller_radius=ROLLER_RADIUS, handle_y=handle_y, handle_z=handle_z,
        handle_half_x=handle_half_x, handle_radius=HANDLE_RADIUS, mats=mats,
    )

    # Calibrate prone body height onto pad top
    for _ in range(3):
        scene.frame_set(1)
        pose_prone_curl(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x, 14.0, 1, 0.0)
        bpy.context.view_layer.update()
        min_z = measure_prone_front_min_z(scene, bpy.context.evaluated_depsgraph_get())
        hip_z += (PAD_TOP_Z + 0.002 - min_z)

    # Re-align lever pivot Z to calibrated knee Z, and calibrate roller Z-offset cleanly above lower calf surface (zero clip)
    scene.frame_set(1)
    _, knees, _, _ = pose_prone_curl(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x, 14.0, 1, 0.0)
    cal_knee_y = 0.5 * (knees["L"].y + knees["R"].y)
    cal_knee_z = 0.5 * (knees["L"].z + knees["R"].z)
    eq["lever_pivot"].location = Vector((0.0, cal_knee_y, cal_knee_z))
    for obj_name in ("Curl pivot hub", "Curl cam wheel"):
        o = scene.objects[obj_name]
        o.location.y = cal_knee_y
        o.location.z = cal_knee_z
    scene.objects["Curl pivot stanchion"].location.y = cal_knee_y

    # Push roller slightly upward along local +Z so it kisses posterior lower calf without overlapping skin
    roller_z_off = ROLLER_RADIUS + (0.041 if dims["isFemale"] else 0.046)
    eq["roller_pad"].location.z = roller_z_off
    scene.objects["Curl roller bar"].location.z = roller_z_off

    # The pad reaches the hips where the torso curves away from the chest support.
    scene.objects["Curl hip bolster"].location.z = PAD_TOP_Z + (0.004 if dims["isFemale"] else 0.005)
    start_flex = 14.0

    peak_flex = deepest_curl(scene, (cal_knee_y, cal_knee_z), lever_radius, roller_z_off)
    m_start = m_peak = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            flex = start_flex * (1.0 - phase) + peak_flex * phase
            _, _, _, m = pose_prone_curl(rig, rest, dims, grips, eq, hip_y, hip_z,
                                         handle_y, handle_z, handle_half_x, flex, frame, phase)
            if frame == 1:
                m_start = m
            elif frame == 27:
                m_peak = m
    linearize_keys()
    print(f"ev0172[{gender}] hipZ={hip_z:.4f} knee=({cal_knee_y:.3f},{cal_knee_z:.3f}) r={lever_radius:.3f} flex={start_flex:.0f}->{peak_flex:.0f} START={m_start} PEAK={m_peak}", flush=True)

    check_extras = [*eq["lever_objs"]]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Curl grip.{s}"] for s in "LR"}
        extras = [sc.objects[n] for n in check_extras if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        shin, thigh = r.pose.bones["shin.L"], r.pose.bones["thigh.L"]
        bend = round(math.degrees(thigh.vector.angle(shin.vector)), 1)
        ok = (
            (bend >= 120.0 if 24 <= frame <= 30 else True) and all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
        )
        return ok, {"handles": hand_res, "lever": equip_hits, "kneeFlexionDeg": bend}

    cam_z = 0.68 if dims["isFemale"] else 0.72
    scale = 2.30 if dims["isFemale"] else 2.46
    # Hero camera from rear-side (+X, +Y angled toward legs/hamstrings) or classic front-diag (+X, -Y) - classic +X/-Y shows full machine + curling legs cleanly!
    cam_hero = {"position": [3.20, -3.20, cam_z + 1.15], "target": [0.0, 0.02, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.55, 0.02, cam_z + 0.14], "target": [0.0, 0.02, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
