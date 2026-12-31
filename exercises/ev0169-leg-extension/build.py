"""Leg Extension."""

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
from machines_lower import check_equip_overlaps, create_leg_extension_machine, solve_grip_tilt
from mannequin import two_bone

HANDLE_RADIUS = 0.0155
ROLLER_RADIUS = 0.052
BACKREST_DEG = 12.0
START_FLEX = 97.0
PEAK_FLEX = 5.0

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def inspect_box_face(scene, graph, pad_obj, axis_idx, sign, allowed_groups=None, band=0.25):
    half = pad_obj.dimensions[axis_idx] / 2.0
    inv = pad_obj.matrix_world.inverted()
    best = None
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        xform = inv @ ev.matrix_world
        try:
            for v in mesh.vertices:
                if allowed_groups is not None and obj_name.startswith("body"):
                    if not any(names.get(g.group) in allowed_groups and g.weight > 0.35 for g in v.groups):
                        continue
                p = xform @ v.co
                if not all(abs(p[i]) <= pad_obj.dimensions[i] / 2.0 + 0.015 for i in range(3) if i != axis_idx):
                    continue
                d = sign * p[axis_idx] - half
                if -band < d < band and (best is None or d < best):
                    best = d
        finally:
            ev.to_mesh_clear()
    return best


def measure_roller_gaps(scene, graph, roller_obj):
    """Exact signed radial distance from shin and foot vertices to the shin roller cylinder surface."""
    inv = roller_obj.matrix_world.inverted()
    body = scene.objects["body.surface.continuous-candidate"]
    names = {g.index: g.name for g in body.vertex_groups}
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    xform = inv @ ev.matrix_world
    half_x = roller_obj.dimensions.x / 2.0 + 0.005
    shin_min, foot_min = 99.0, 99.0
    try:
        for v in mesh.vertices:
            is_shin = any(names.get(g.group) in {"shin.L", "shin.R"} and g.weight > 0.5 for g in v.groups)
            is_foot = any(names.get(g.group) in {"foot.L", "foot.R"} and g.weight > 0.5 for g in v.groups)
            if not (is_shin or is_foot):
                continue
            p = xform @ v.co
            if abs(p.x) > half_x:
                continue
            d = math.hypot(p.y, p.z) - ROLLER_RADIUS
            if is_shin:
                shin_min = min(shin_min, d)
            if is_foot:
                foot_min = min(foot_min, d)
    finally:
        ev.to_mesh_clear()
    return shin_min, foot_min


def measure_knee_flex_deg(rig, side="L"):
    th = rig.pose.bones[f"thigh.{side}"]
    sh = rig.pose.bones[f"shin.{side}"]
    v_th = (th.tail - th.head).normalized()
    v_sh = (sh.tail - sh.head).normalized()
    return math.degrees(math.acos(max(-1.0, min(1.0, v_th.dot(v_sh)))))


def pose_leg_ext(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x,
                 handle_tilt_deg, knee_flex_deg, frame, phase):
    recline = -math.radians(BACKREST_DEG)
    head_pitch = -math.radians(3.0)
    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, recline, frame, head_pitch=head_pitch, protraction=0.0)

    metrics = {}
    tilt = math.radians(handle_tilt_deg)
    bar_axis = Vector((0.0, -math.sin(tilt), math.cos(tilt))).normalized()
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * handle_half_x, handle_y, handle_z))
        pole = shoulder + Vector((sign * 0.30, 0.90, -0.30))
        palm = Vector((-sign, 0.0, 0.0))
        fore_dir = (grip_centre - shoulder).normalized()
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

    # Fixed thighs horizontal along -Y; shins rotate cleanly around knee axis; feet slightly dorsiflexed
    flex_rad = math.radians(knee_flex_deg)
    knee_pos = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        thigh_len = rig.data.bones[f"thigh.{side}"].length
        shin_len = rig.data.bones[f"shin.{side}"].length
        thigh_dir = Vector((sign * 0.025, -1.0, 0.0)).normalized()
        knee = hip_s + thigh_dir * thigh_len
        shin_dir = Vector((0.0, -math.cos(flex_rad), -math.sin(flex_rad))).normalized()
        ankle = knee + shin_dir * shin_len
        pole = knee + Vector((0.0, -0.25, 0.65))

        ft_bone = rig.data.bones[f"foot.{side}"]
        foot_rot = Matrix.Rotation(flex_rad - math.pi / 2.0 - math.radians(8.0), 3, "X")
        ft_origin = ankle + foot_rot @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_rot @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)
        knee_pos[side] = knee

    # Lever arm rotates synchronously around world X at knee axis: Rx(flex_rad) @ (0, -r, 0) = (0, -r cos f, -r sin f)
    lp = eq["lever_pivot"]
    lp.rotation_mode = "XYZ"
    lp.rotation_euler = (flex_rad, 0.0, 0.0)
    lp.keyframe_insert(data_path="rotation_euler", frame=frame)

    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + 0.28 * phase
    stack.keyframe_insert(data_path="location", frame=frame)

    metrics["kneeFlex"] = round(measure_knee_flex_deg(rig, "L"), 1)
    return joints, knee_pos, metrics


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    shin_len = dims["shinLen"]
    thigh_len = dims["thighLen"]
    seat_top_z = round(0.22 + shin_len * 0.90, 3)
    hip_y = 0.04
    hip_z = seat_top_z + (0.135 if dims["isFemale"] else 0.148)

    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    joints_est = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), -math.radians(BACKREST_DEG), 1)
    knee_axis_y = round(joints_est["hip.L"].y - thigh_len, 3)
    knee_axis_z = round(joints_est["hip.L"].z, 3)
    lever_radius = round(shin_len * 0.76, 3)

    seat_front_y = round(knee_axis_y + (0.115 if dims["isFemale"] else 0.132), 3)
    seat_rear_y = round(hip_y + 0.10, 3)
    handle_half_x = round(max(0.262, dims["shHalf"] + 0.088), 3)
    # Low, beside the hips: the arms hang almost straight instead of pulling the elbows back.
    handle_y = round(joints_est["hip.L"].y - 0.02 * dims["armScale"], 3)
    handle_z = round(joints_est["shoulder.L"].z - 1.01 * dims["armLen"], 3)
    handle_tilt_deg = solve_grip_tilt(
        rig, grips, joints_est["shoulder.L"], Vector((handle_half_x, handle_y, handle_z)),
        joints_est["shoulder.L"] + Vector((0.30, 0.90, -0.30)), deg_range=(20, 120),
    )
    back_cx_y = round(hip_y + 0.14 + 0.25 * math.sin(math.radians(BACKREST_DEG)), 3)
    back_cx_z = round(hip_z + 0.27 * dims["torsoH"] / 0.5979, 3)

    mats = studio_materials()
    eq = create_leg_extension_machine(
        seat_top_z=seat_top_z, seat_front_y=seat_front_y, seat_rear_y=seat_rear_y,
        backrest_deg=BACKREST_DEG, back_cx_y=back_cx_y, back_cx_z=back_cx_z,
        knee_axis_y=knee_axis_y, knee_axis_z=knee_axis_z, lever_radius=lever_radius,
        roller_radius=ROLLER_RADIUS, handle_y=handle_y, handle_z=handle_z,
        handle_half_x=handle_half_x, handle_radius=HANDLE_RADIUS, handle_tilt_deg=handle_tilt_deg, mats=mats,
    )

    seat_grps = {"pelvis", "thigh.L", "thigh.R"}
    back_grps = {"spine", "pelvis"}

    # Calibrate seated pelvis height onto seat top (target +1.2 mm)
    for _ in range(3):
        scene.frame_set(1)
        pose_leg_ext(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x, handle_tilt_deg, START_FLEX, 1, 0.0)
        bpy.context.view_layer.update()
        sd = inspect_box_face(scene, bpy.context.evaluated_depsgraph_get(), eq["seat"], 2, 1, seat_grps)
        if sd is not None:
            hip_z += (0.0012 - sd)

    # Calibrate backrest face against dorsal torso (+1.2 mm) and shift backrest support spine together
    scene.frame_set(1)
    _, knees, _ = pose_leg_ext(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x, handle_tilt_deg, START_FLEX, 1, 0.0)
    bpy.context.view_layer.update()
    bd = inspect_box_face(scene, bpy.context.evaluated_depsgraph_get(), eq["backrest"], 1, -1, back_grps)
    if bd is not None:
        shift_vec = eq["backrest"].matrix_world.to_3x3().col[1].normalized() * (-1.0) * (bd - 0.0012)
        for n in ("LegExt backrest", "LegExt back spine"):
            scene.objects[n].location += shift_vec
        bpy.context.view_layer.update()

    # Re-align knee pivot, stanchion, hub & cam to calibrated knee axis
    cal_ky = 0.5 * (knees["L"].y + knees["R"].y)
    cal_kz = 0.5 * (knees["L"].z + knees["R"].z)
    eq["lever_pivot"].location = Vector((0.0, cal_ky, cal_kz))
    for n in ("LegExt pivot hub", "LegExt cam wheel"):
        scene.objects[n].location.y = cal_ky
        scene.objects[n].location.z = cal_kz
    scene.objects["LegExt pivot stanchion"].location.y = cal_ky

    # Calibrate shin roller radial offset so gap stays strictly in +0.8..+1.5 mm across full range
    for _ in range(3):
        gaps = []
        for f_ang, ph in ((START_FLEX, 0.0), (PEAK_FLEX, 1.0)):
            pose_leg_ext(rig, rest, dims, grips, eq, hip_y, hip_z, handle_y, handle_z, handle_half_x, handle_tilt_deg, f_ang, 1, ph)
            bpy.context.view_layer.update()
            sg, _ = measure_roller_gaps(scene, bpy.context.evaluated_depsgraph_get(), eq["roller_pad"])
            gaps.append(sg)
        min_gap = min(gaps)
        dz = 0.0012 - min_gap
        eq["roller_pad"].location.z += dz
        eq["roller_bar"].location.z += dz
        rz = eq["roller_pad"].location.z
        eq["roller_link"].location.z = rz / 2.0
        eq["roller_link"].scale.z = (rz + 0.03) / eq["roller_link"].dimensions.z if eq["roller_link"].dimensions.z > 0.01 else 1.0
        bpy.context.view_layer.update()

    m_start = m_peak = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            flex = START_FLEX * (1.0 - phase) + PEAK_FLEX * phase
            _, _, m = pose_leg_ext(rig, rest, dims, grips, eq, hip_y, hip_z,
                                   handle_y, handle_z, handle_half_x, handle_tilt_deg, flex, frame, phase)
            if frame == 1:
                m_start = m
            elif frame == COACHING["posterFrame"]:
                m_peak = m
    linearize_keys()
    print(f"ev0169[{gender}] hipZ={hip_z:.4f} knee=({cal_ky:.3f},{cal_kz:.3f}) r={lever_radius:.3f} tilt={handle_tilt_deg:.0f} "
          f"rollerZ={eq['roller_pad'].location.z:.4f} START={m_start} PEAK={m_peak}", flush=True)

    static_equip = [*eq["frame"], "LegExt seat", "LegExt backrest"]
    moving_equip = [*eq["lever_objs"], *eq["stack_objs"]]
    bvh_cache = {}

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"LegExt grip.{s}"] for s in "LR"}
        hand_res, _ = check_handle_grip(sc, r, b, grips, h_objs, None, graph)
        equip_hits = check_equip_overlaps(sc, graph, static_equip, moving_equip, bvh_cache)
        shin_gap, foot_gap = measure_roller_gaps(sc, graph, sc.objects["LegExt shin roller"])
        seat_gap = inspect_box_face(sc, graph, sc.objects["LegExt seat"], 2, 1, seat_grps)
        back_gap = inspect_box_face(sc, graph, sc.objects["LegExt backrest"], 1, -1, back_grps)
        k_flex = measure_knee_flex_deg(r, "L")
        ang_ok = True
        if frame in (1, CYCLE_FRAMES + 1):
            ang_ok = 95.0 <= k_flex <= 100.0
        elif frame == COACHING["posterFrame"]:
            ang_ok = 3.0 <= k_flex <= 6.0
        bad_eq = {k: v for k, v in equip_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and not bad_eq
            and -0.002 <= shin_gap <= 0.004
            and foot_gap >= 0.005
            and seat_gap is not None and -0.002 <= seat_gap <= 0.004
            and back_gap is not None and -0.002 <= back_gap <= 0.004
            and ang_ok
        )
        return ok, {
            "handles": hand_res, "shinGap": round(shin_gap, 5), "footGap": round(foot_gap, 5),
            "seatGap": round(seat_gap, 5) if seat_gap is not None else None,
            "backGap": round(back_gap, 5) if back_gap is not None else None,
            "kneeFlexDeg": round(k_flex, 2), "badEquip": bad_eq,
        }

    cam_z = 0.72 if dims["isFemale"] else 0.78
    scale = 2.18 if dims["isFemale"] else 2.34
    cam_hero = {"position": [3.20, -3.50, cam_z + 0.85], "target": [-0.08, -0.18, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.55, -0.18, cam_z + 0.08], "target": [0.0, -0.18, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
