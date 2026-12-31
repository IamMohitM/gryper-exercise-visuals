"""Machine Hip Thrust."""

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
from machines_lower import check_equip_overlaps, create_hip_thrust_machine, solve_grip_tilt
from mannequin import two_bone

HANDLE_RADIUS = 0.0155
FOOTPLATE_Z = 0.082
BACK_PAD_RADIUS = 0.082
HIP_PAD_RADIUS = 0.056
START_TORSO_DEG = 40.0   # 35-45 deg at bottom
TOE_OUT = math.radians(8.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def measure_cyl_pad_gap(scene, graph, cyl_obj, radius, obj_names, allowed_groups=None):
    """Minimum signed radial distance from target vertices to an X-aligned cylindrical pad surface."""
    inv = cyl_obj.matrix_world.inverted()
    half_x = cyl_obj.dimensions.x / 2.0 + 0.01
    best = 99.0
    for obj_name in obj_names:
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
                if abs(p.x) > half_x:
                    continue
                d = math.hypot(p.y, p.z) - radius
                if d < best:
                    best = d
        finally:
            ev.to_mesh_clear()
    return best


def measure_feet_on_deck(scene, body, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    res = {}
    try:
        for side in "LR":
            zs = [(ev.matrix_world @ v.co).z - FOOTPLATE_Z for v in mesh.vertices
                  if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
            res[side] = {"gap": round(min(zs), 5), "within3mm": sum(abs(z) < 0.003 for z in zs)}
    finally:
        ev.to_mesh_clear()
    return res


def measure_thrust_angles(rig, side="L"):
    sp = rig.pose.bones["spine"]
    th = rig.pose.bones[f"thigh.{side}"]
    sh = rig.pose.bones[f"shin.{side}"]
    v_sp = (sp.tail - sp.head).normalized()
    v_th = (th.tail - th.head).normalized()
    v_sh = (sh.tail - sh.head).normalized()
    # Torso angle above horizontal (+Y toward head, +Z up)
    torso_deg = math.degrees(math.atan2(v_sp.z, v_sp.y))
    # Sagittal-plane interior hip angle (shoulder-hip-knee in side view; 180 = straight lockout)
    sp_yz = Vector((0.0, v_sp.y, v_sp.z)).normalized()
    th_yz = Vector((0.0, v_th.y, v_th.z)).normalized()
    hip_int_deg = math.degrees(math.acos(max(-1.0, min(1.0, sp_yz.dot(th_yz)))))
    hip_int_3d = math.degrees(math.acos(max(-1.0, min(1.0, v_sp.dot(v_th)))))
    # Interior knee angle (hip-knee-ankle; 90 = right angle)
    knee_int_deg = math.degrees(math.acos(max(-1.0, min(1.0, (-v_th).dot(v_sh)))))
    # Shin angle from vertical (-Z downward)
    shin_vert_deg = math.degrees(math.acos(max(-1.0, min(1.0, v_sh.dot(Vector((0.0, 0.0, -1.0)))))))
    return {
        "torsoDeg": round(torso_deg, 2),
        "hipIntDeg": round(hip_int_deg, 2),
        "hipInt3dDeg": round(hip_int_3d, 2),
        "kneeIntDeg": round(knee_int_deg, 2),
        "shinVertDeg": round(shin_vert_deg, 2),
    }


def pose_hip_thrust(rig, rest, dims, grips, eq, back_pad_y, back_pad_z, d_pivot, t_back,
                    spine_lean_rad, stance_x, ankle_y, ankle_z, handle_tilt_deg, lever_rad, frame, phase):
    # Torso angle above horizontal: 40° at start -> 0° (true horizontal) at top lockout
    theta = math.radians(START_TORSO_DEG * (1.0 - phase))
    pitch = -(math.pi / 2.0 - theta) - spine_lean_rad
    head_pitch = pitch + math.radians(22.0 + 14.0 * phase)

    # Pure rolling pivot of upper back on cylindrical back bolster (zero sliding)
    u_spine = Vector((0.0, -math.sin(pitch), math.cos(pitch)))
    u_front = Vector((0.0, -math.cos(pitch), -math.sin(pitch)))
    c_pad = Vector((0.0, back_pad_y, back_pad_z))
    p_spine = c_pad + u_front * (BACK_PAD_RADIUS + t_back)
    hip = p_spine - u_spine * d_pivot
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=head_pitch, protraction=0.0)

    # Planted feet flat on foot deck at shoulder width
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = Vector((sign * stance_x, ankle_y, ankle_z))
        hip_s = joints[f"hip.{side}"]
        pole = hip_s + Vector((sign * 0.06, -0.40, 0.60))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, None, frame, toe_out=TOE_OUT)

    # Hands gripping ergonomic side handles beside the back support frame
    metrics = {}
    t_rad = math.radians(handle_tilt_deg)
    bar_axis = Vector((0.0, -math.sin(t_rad), math.cos(t_rad))).normalized()
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = eq["handles"][side].matrix_world.translation.copy()
        pole = shoulder + Vector((sign * 0.45, -0.30, -0.60))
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

    lp = eq["lever_pivot"]
    lp.rotation_mode = "XYZ"
    lp.rotation_euler = (lever_rad, 0.0, 0.0)
    lp.keyframe_insert(data_path="rotation_euler", frame=frame)
    metrics.update(measure_thrust_angles(rig, "L"))
    return joints, metrics


def solve_lever_angle_for_phase(scene, rig, rest, dims, grips, eq, back_pad_y, back_pad_z, d_pivot, t_back,
                                spine_lean_rad, stance_x, ankle_y, ankle_z, handle_tilt_deg,
                                pivot_y, pivot_z, lever_len, phase, target_gap=0.0014):
    """Single-pose extraction + analytical bisection so hip roller rides cleanly on front of shorts (+1.4 mm)."""
    scene.frame_set(1)
    pose_hip_thrust(rig, rest, dims, grips, eq, back_pad_y, back_pad_z, d_pivot, t_back,
                    spine_lean_rad, stance_x, ankle_y, ankle_z, handle_tilt_deg, -0.35, 1, phase)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    half_x = eq["hip_pad"].dimensions.x / 2.0 + 0.01
    grps = {"pelvis", "thigh.L", "thigh.R", "spine"}
    pts = []
    for obj_name in ("clothing.shorts.fitted", "body.surface.continuous-candidate"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        mw = ev.matrix_world
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body") and not any(names.get(g.group) in grps and g.weight > 0.35 for g in v.groups):
                    continue
                p = mw @ v.co
                if abs(p.x) <= half_x:
                    pts.append((p.y, p.z))
        finally:
            ev.to_mesh_clear()

    lo, hi = -0.65, 0.65
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        cy = pivot_y - lever_len * math.cos(mid)
        cz = pivot_z - lever_len * math.sin(mid)
        gap = min(math.hypot(py - cy, pz - cz) for py, pz in pts) - HIP_PAD_RADIUS
        if gap < target_gap:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def interp_table(table, phase):
    """Piecewise-linear lookup of solved lever_rad(phase) ensuring deterministic exact loop closure."""
    if phase <= table[0][0]:
        return table[0][1]
    if phase >= table[-1][0]:
        return table[-1][1]
    for i in range(len(table) - 1):
        p0, a0 = table[i]
        p1, a1 = table[i + 1]
        if p0 <= phase <= p1:
            t = (phase - p0) / max(1e-9, p1 - p0)
            return a0 * (1.0 - t) + a1 * t
    return table[-1][1]


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    spine_lean_rad = math.atan2(rest["hip"].y - rest["neck"].y, rest["neck"].z - rest["hip"].z)
    stance_x = round(max(0.145, dims["shHalf"] * 0.90), 3)
    ankle_z = round(FOOTPLATE_Z + dims["ankleZ"] + 0.0010, 4)
    z_top = ankle_z + dims["shinLen"]
    y_hip_top = -0.10
    ankle_y = round(y_hip_top - dims["thighLen"], 4)
    d_pivot = round(0.68 * dims["torsoH"], 4)
    t_back = 0.095 if not dims["isFemale"] else 0.085
    back_pad_y = round(y_hip_top + d_pivot, 4)
    back_pad_z = round(z_top - t_back - BACK_PAD_RADIUS, 4)

    pivot_y = round(back_pad_y + 0.34, 4)
    pivot_z = round(z_top + 0.08, 4)
    lever_len = round(pivot_y - (y_hip_top - 0.01), 4)

    handle_x = round(dims["shHalf"] + 0.145, 3)
    handle_y = round(back_pad_y - 0.44 * dims["armScale"], 3)
    handle_z = round(z_top - 0.14 * dims["armScale"], 3)
    footplate_y = round(ankle_y - 0.08, 3)

    # Solve ergonomic static handle tilt at mid-rep shoulder position
    mid_pitch = -(math.pi / 2.0 - math.radians(START_TORSO_DEG * 0.5)) - spine_lean_rad
    u_sp = Vector((0.0, -math.sin(mid_pitch), math.cos(mid_pitch)))
    u_fr = Vector((0.0, -math.cos(mid_pitch), -math.sin(mid_pitch)))
    mid_hip = Vector((0.0, back_pad_y, back_pad_z)) + u_fr * (BACK_PAD_RADIUS + t_back) - u_sp * d_pivot
    sh_mid = pose_torso(rig, rest, mid_hip, mid_pitch, 1)["shoulder.L"]
    handle_tilt_deg = solve_grip_tilt(
        rig, grips, sh_mid, Vector((handle_x, handle_y, handle_z)),
        sh_mid + Vector((0.45, -0.30, -0.60)), deg_range=(-75, 75),
    )

    mats = studio_materials()
    eq = create_hip_thrust_machine(
        footplate_z=FOOTPLATE_Z, footplate_y=footplate_y,
        back_pad_y=back_pad_y, back_pad_z=back_pad_z, back_pad_radius=BACK_PAD_RADIUS,
        back_pad_width=0.34 if dims["isFemale"] else 0.42,
        pivot_y=pivot_y, pivot_z=pivot_z, lever_len=lever_len, hip_pad_radius=HIP_PAD_RADIUS,
        handle_x=handle_x, handle_y=handle_y, handle_z=handle_z,
        handle_radius=HANDLE_RADIUS, handle_tilt_deg=handle_tilt_deg, mats=mats,
    )

    # Calibrate dorsal thickness t_back so upper back rolls flush on back pad (+1.2 mm gap at both bottom & top)
    back_objs = ("body.surface.continuous-candidate", "clothing.sports_bra.fitted")
    back_grps = {"spine"}
    for _ in range(3):
        gaps = []
        for ph in (0.0, 1.0):
            scene.frame_set(1)
            pose_hip_thrust(rig, rest, dims, grips, eq, back_pad_y, back_pad_z, d_pivot, t_back,
                            spine_lean_rad, stance_x, ankle_y, ankle_z, handle_tilt_deg, -0.35, 1, ph)
            bpy.context.view_layer.update()
            gaps.append(measure_cyl_pad_gap(scene, bpy.context.evaluated_depsgraph_get(),
                                            eq["back_pad"], BACK_PAD_RADIUS, back_objs, back_grps))
        t_back += (0.0012 - min(gaps))

    # Solve exact hip-pad lever angles across 17 phase samples so roller rides smoothly on shorts all rep
    lever_table = [
        (ph, solve_lever_angle_for_phase(scene, rig, rest, dims, grips, eq, back_pad_y, back_pad_z,
                                         d_pivot, t_back, spine_lean_rad, stance_x, ankle_y, ankle_z,
                                         handle_tilt_deg, pivot_y, pivot_z, lever_len, ph, target_gap=0.0018))
        for ph in (i / 16.0 for i in range(17))
    ]

    m_start = m_peak = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=31, phase2_end=78)
            l_rad = interp_table(lever_table, phase)
            _, m = pose_hip_thrust(rig, rest, dims, grips, eq, back_pad_y, back_pad_z, d_pivot, t_back,
                                   spine_lean_rad, stance_x, ankle_y, ankle_z, handle_tilt_deg, l_rad, frame, phase)
            if frame == 1:
                m_start = m
            elif frame == COACHING["posterFrame"]:
                m_peak = m
    linearize_keys()
    print(f"ev0176[{gender}] t_back={t_back:.4f} tilt={handle_tilt_deg:.0f} "
          f"lever={lever_table[0][1]:.3f}->{lever_table[-1][1]:.3f} START={m_start} PEAK={m_peak}", flush=True)

    static_equip = [*eq["frame"], "Thrust back pad", "Thrust footplate"]
    moving_equip = [*eq["lever_objs"]]
    bvh_cache = {}

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Thrust grip.{s}"] for s in "LR"}
        hand_res, _ = check_handle_grip(sc, r, b, grips, h_objs, None, graph)
        equip_hits = check_equip_overlaps(sc, graph, static_equip, moving_equip, bvh_cache)
        back_gap = measure_cyl_pad_gap(sc, graph, sc.objects["Thrust back pad"], BACK_PAD_RADIUS, back_objs, back_grps)
        hip_gap = measure_cyl_pad_gap(sc, graph, sc.objects["Thrust hip pad"], HIP_PAD_RADIUS,
                                      ("clothing.shorts.fitted", "body.surface.continuous-candidate"),
                                      {"pelvis", "thigh.L", "thigh.R", "spine"})
        feet = measure_feet_on_deck(sc, b, graph)
        ang = measure_thrust_angles(r, "L")
        ang_ok = True
        if frame in (1, CYCLE_FRAMES + 1):
            ang_ok = 35.0 <= ang["torsoDeg"] <= 45.0 and ang["hipIntDeg"] <= 130.0
        elif frame == COACHING["posterFrame"]:
            ang_ok = abs(ang["torsoDeg"]) <= 3.0 and 172.0 <= ang["hipIntDeg"] <= 182.0 and 85.0 <= ang["kneeIntDeg"] <= 95.0 and ang["shinVertDeg"] <= 5.0
        bad_eq = {k: v for k, v in equip_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and not bad_eq
            and -0.002 <= back_gap <= 0.004
            and -0.002 <= hip_gap <= 0.0045
            and all(-0.002 <= f["gap"] <= 0.004 and f["within3mm"] > 0 for f in feet.values())
            and ang_ok
        )
        return ok, {
            "handles": hand_res, "backGap": round(back_gap, 5), "hipGap": round(hip_gap, 5),
            "feet": feet, "angles": ang, "badEquip": bad_eq,
        }

    cam_z = 0.46 if dims["isFemale"] else 0.50
    scale = 2.15 if dims["isFemale"] else 2.32
    # Closer to side-on, so the glutes and the straight finish are visible.
    cam_hero = {"position": [4.10, -2.35, cam_z + 0.80], "target": [-0.04, -0.06, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.55, -0.06, cam_z + 0.12], "target": [0.0, -0.06, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
