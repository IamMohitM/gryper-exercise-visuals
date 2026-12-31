"""Standing Calf Raise."""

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
    foot_sole_rest,
    foot_toe_rest,
    linearize_keys,
    load_athlete,
    place_arm_with_grip,
    place_leg,
    pose_torso,
    verify_source,
)
from equipment import studio_materials
from grip import hand_matrix, solve_both
from machines_lower import check_equip_overlaps, create_standing_calf_raise_machine, solve_grip_tilt
from mannequin import two_bone

HANDLE_RADIUS = 0.0155
STEP_TOP_Z = 0.145
START_ANKLE_DEG = -22.5   # dorsiflexion (heels dropped below step)
PEAK_ANKLE_DEG = 42.5     # plantarflexion (high on balls/toes)
SOFT_KNEE_DEG = 174.0

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def foot_rest_profile(body, rest, side):
    """Collect rest-space foot vertices, edges, and sole/toe/ball anchors for smooth rigid-foot step kinematics."""
    names = {g.index: g.name for g in body.vertex_groups}
    fidx = {v.index for v in body.data.vertices
            if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)}
    pts = [body.data.vertices[i].co.copy() for i in fidx]
    edges = [(body.data.vertices[e.vertices[0]].co.copy(), body.data.vertices[e.vertices[1]].co.copy())
             for e in body.data.edges if e.vertices[0] in fidx and e.vertices[1] in fidx]
    sole = foot_sole_rest(body, side)
    toe = foot_toe_rest(body, side)
    # Ball of foot (metatarsal heads) sits just behind the toes
    ball = Vector((sole.x, 0.45 * sole.y + 0.55 * toe.y, sole.z))
    return {"pts": pts, "edges": edges, "sole": sole, "toe": toe, "ball": ball, "ankle": rest[f"ankle.{side}"].copy()}


def solve_rigid_foot_on_step(fprof, stance_x, ball_world_y, step_rear_y, ankle_deg):
    """Pivot rigid foot about ball_rest by ankle_deg with continuous edge-clipped clearance over step top."""
    rot = Matrix.Rotation(math.radians(ankle_deg), 3, "X")
    base_shift = Vector((stance_x, ball_world_y, STEP_TOP_Z)) - rot @ fprof["ball"]
    cutoff_y = step_rear_y + 0.0055
    over_step_zs = []
    min_all_z = 99.0
    for p in fprof["pts"]:
        w = rot @ p + base_shift
        min_all_z = min(min_all_z, w.z)
        if w.y <= cutoff_y:
            over_step_zs.append(w.z)
    for p0, p1 in fprof["edges"]:
        w0 = rot @ p0 + base_shift
        w1 = rot @ p1 + base_shift
        if (w0.y - cutoff_y) * (w1.y - cutoff_y) < 0.0:
            t = (cutoff_y - w0.y) / (w1.y - w0.y)
            over_step_zs.append(w0.z + t * (w1.z - w0.z))
    min_over = min(over_step_zs) if over_step_zs else min_all_z
    z_corr = (STEP_TOP_Z + 0.0012) - min_over
    shift = base_shift + Vector((0.0, 0.0, z_corr))
    ankle_world = rot @ fprof["ankle"] + shift
    return rot, shift, ankle_world


def measure_shoulder_pad_gap(scene, graph, pad_obj):
    """Minimum signed distance from upper shoulder/trap skin & bra vertices to bottom face (-Z) of shoulder pad."""
    half_z = pad_obj.dimensions.z / 2.0
    inv = pad_obj.matrix_world.inverted()
    best = None
    for obj_name in ("body.surface.continuous-candidate", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        xform = inv @ ev.matrix_world
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body") and any(names.get(g.group) == "head" and g.weight > 0.15 for g in v.groups):
                    continue
                p = xform @ v.co
                if abs(p.x) <= pad_obj.dimensions.x / 2.0 + 0.008 and abs(p.y) <= pad_obj.dimensions.y / 2.0 + 0.008:
                    d = (-p.z) - half_z  # positive when skin is below pad bottom
                    if -0.06 < d < 0.12 and (best is None or d < best):
                        best = d
        finally:
            ev.to_mesh_clear()
    return best


def measure_step_foot_metrics(scene, body, step_obj, step_rear_y, graph):
    """Check forefoot contact on step top, toe sink <= 4 mm, heel clearance above floor."""
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    res = {}
    try:
        for side in "LR":
            pts = [ev.matrix_world @ v.co for v in mesh.vertices
                   if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
            on_step = [p.z - STEP_TOP_Z for p in pts if p.y <= step_rear_y + 0.005]
            heel_pts = [p for p in pts if p.y > step_rear_y + 0.04]
            res[side] = {
                "stepGap": round(min(on_step), 5) if on_step else 99.0,
                "minFootZ": round(min(p.z for p in pts), 5),
                "heelZ": round(min(p.z for p in heel_pts), 5) if heel_pts else 99.0,
            }
    finally:
        ev.to_mesh_clear()
    return res


def measure_foot_pitch_deg(rig, side="L"):
    ft = rig.pose.bones[f"foot.{side}"]
    rest_m = ft.bone.matrix_local.to_3x3()
    delta = ft.matrix.to_3x3().normalized() @ rest_m.inverted()
    # Rest toe points -Y; rotated toe vector y, z gives pitch around +X
    toe_v = delta @ Vector((0.0, -1.0, 0.0))
    return math.degrees(math.atan2(-toe_v.z, -toe_v.y))


def pose_calf_raise(rig, rest, dims, grips, fprofs, eq, stance_x, ball_world_y, step_rear_y,
                    hip_y, base_hip_z, base_carriage_z, handle_tilt_deg, ankle_deg, frame, phase):
    # Solve rigid foot placement on step first to get exact ankle world coordinates
    foot_sols = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        foot_sols[side] = solve_rigid_foot_on_step(fprofs[side], sign * stance_x, ball_world_y, step_rear_y, ankle_deg)

    # Compute pure vertical hip_z maintaining soft ~174° knees on every frame
    thigh_len = dims["thighLen"]
    shin_len = dims["shinLen"]
    chord = math.sqrt(thigh_len ** 2 + shin_len ** 2 - 2.0 * thigh_len * shin_len * math.cos(math.radians(SOFT_KNEE_DEG)))
    ank_l = foot_sols["L"][2]
    dx = dims["hipHalf"] - ank_l.x
    dy = hip_y - ank_l.y
    hip_z = ank_l.z + math.sqrt(max(0.10, chord ** 2 - dx * dx - dy * dy))

    # Upright torso moving vertically as one unit
    pitch = math.radians(2.0)
    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=0.0, protraction=0.0)

    # Move sliding shoulder-pad carriage strictly with body vertical travel
    dz = hip_z - base_hip_z
    carr = eq["carriage"]
    carr.location.z = base_carriage_z + dz
    carr.keyframe_insert(data_path="location", index=2, frame=frame)

    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + max(0.0, dz) * 1.45
    stack.keyframe_insert(data_path="location", frame=frame)
    bpy.context.view_layer.update()

    # Legs with soft knees pointing straight forward (-Y)
    knee_degs = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        rot, shift, ankle = foot_sols[side]
        hip_s = joints[f"hip.{side}"]
        pole = hip_s + Vector((sign * 0.03, -0.55, -0.35))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = rot @ ft_bone.head_local + shift
        ft_mat = rot @ ft_bone.matrix_local.to_3x3()
        knee = place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)
        v1 = (hip_s - knee).normalized()
        v2 = (ankle - knee).normalized()
        knee_degs[side] = round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1)

    # Hands holding ergonomic front handles attached directly to the moving carriage
    metrics = {"kneeL": knee_degs["L"], "hipZ": round(hip_z, 4)}
    t_rad = math.radians(handle_tilt_deg)
    bar_axis = Vector((0.0, -math.sin(t_rad), math.cos(t_rad))).normalized()
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = eq["carriage"].matrix_world @ eq["handles"][side].location
        pole = shoulder + Vector((sign * 0.22, 0.30, -0.85))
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

    return joints, hip_z, metrics


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    fprofs = {s: foot_rest_profile(body, rest, s) for s in "LR"}

    stance_x = round(max(0.115, dims["hipHalf"] * 1.15), 3)
    ball_world_y = -0.14
    step_rear_y = ball_world_y + 0.026
    step_depth = 0.24
    step_y = round(step_rear_y - step_depth / 2.0, 4)

    # Midpoint ankle Y across full ROM keeps legs nearly vertical throughout the rep
    _, _, ank_bot = solve_rigid_foot_on_step(fprofs["L"], stance_x, ball_world_y, step_rear_y, START_ANKLE_DEG)
    _, _, ank_top = solve_rigid_foot_on_step(fprofs["L"], stance_x, ball_world_y, step_rear_y, PEAK_ANKLE_DEG)
    hip_y = round(0.5 * (ank_bot.y + ank_top.y), 4)

    # Compute base hip_z at start (bottom) pose to position shoulder pads & handles proportionally
    chord = math.sqrt(dims["thighLen"] ** 2 + dims["shinLen"] ** 2
                      - 2.0 * dims["thighLen"] * dims["shinLen"] * math.cos(math.radians(SOFT_KNEE_DEG)))
    base_hip_z = ank_bot.z + math.sqrt(chord ** 2 - (dims["hipHalf"] - ank_bot.x) ** 2 - (hip_y - ank_bot.y) ** 2)
    joints_est = pose_torso(rig, rest, Vector((0.0, hip_y, base_hip_z)), math.radians(2.0), 1)
    sh_l = joints_est["shoulder.L"]
    sh_pad_x = round(dims["shHalf"] * 0.94, 3)
    sh_pad_y = round(sh_l.y + 0.01, 3)
    sh_pad_z = round(sh_l.z + (0.088 if not dims["isFemale"] else 0.083), 4)
    handle_half_x = round(dims["shHalf"] + 0.055, 3)
    handle_y = round(sh_l.y - 0.30 * dims["armScale"], 3)
    handle_z = round(sh_l.z - 0.22 * dims["armScale"], 3)
    handle_tilt_deg = solve_grip_tilt(
        rig, grips, sh_l, Vector((handle_half_x, handle_y, handle_z)),
        sh_l + Vector((0.22, 0.30, -0.85)),
    )

    mats = studio_materials()
    eq = create_standing_calf_raise_machine(
        step_top_z=STEP_TOP_Z, step_y=step_y, step_depth=step_depth,
        sh_pad_x=sh_pad_x, sh_pad_y=sh_pad_y, sh_pad_z=sh_pad_z,
        handle_half_x=handle_half_x, handle_y=handle_y, handle_z=handle_z,
        handle_radius=HANDLE_RADIUS, handle_tilt_deg=handle_tilt_deg, mats=mats,
    )

    # Calibrate shoulder pad contact height against top of shoulders (+1.2 mm target gap)
    base_carriage_z = sh_pad_z
    for _ in range(3):
        scene.frame_set(1)
        pose_calf_raise(rig, rest, dims, grips, fprofs, eq, stance_x, ball_world_y, step_rear_y,
                        hip_y, base_hip_z, base_carriage_z, handle_tilt_deg, START_ANKLE_DEG, 1, 0.0)
        bpy.context.view_layer.update()
        g = bpy.context.evaluated_depsgraph_get()
        gaps = [measure_shoulder_pad_gap(scene, g, eq["pads"][s]) for s in "LR"]
        valid = [v for v in gaps if v is not None]
        if valid:
            base_carriage_z += (0.0012 - min(valid))

    m_start = m_peak = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=33, phase2_end=78)
            ang = START_ANKLE_DEG * (1.0 - phase) + PEAK_ANKLE_DEG * phase
            _, _, m = pose_calf_raise(rig, rest, dims, grips, fprofs, eq, stance_x, ball_world_y, step_rear_y,
                                      hip_y, base_hip_z, base_carriage_z, handle_tilt_deg, ang, frame, phase)
            if frame == 1:
                m_start = m
            elif frame == COACHING["posterFrame"]:
                m_peak = m
    linearize_keys()
    print(f"ev0196[{gender}] hipY={hip_y:.4f} baseCarrZ={base_carriage_z:.4f} tilt={handle_tilt_deg:.0f} "
          f"START={m_start} PEAK={m_peak}", flush=True)

    static_equip = [*eq["frame"], "Calf step block"]
    moving_equip = [*eq["moving_objs"], *eq["stack_objs"]]
    bvh_cache = {}

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Calf grip.{s}"] for s in "LR"}
        hand_res, _ = check_handle_grip(sc, r, b, grips, h_objs, None, graph)
        equip_hits = check_equip_overlaps(sc, graph, static_equip, moving_equip, bvh_cache)
        pad_gaps = {s: measure_shoulder_pad_gap(sc, graph, sc.objects[f"Calf shoulder pad.{s}"]) for s in "LR"}
        step_m = measure_step_foot_metrics(sc, b, sc.objects["Calf step block"], step_rear_y, graph)
        f_pitch = measure_foot_pitch_deg(r, "L")
        ang_ok = True
        if frame in (1, CYCLE_FRAMES + 1):
            ang_ok = -25.0 <= f_pitch <= -20.0
        elif frame == COACHING["posterFrame"]:
            ang_ok = 40.0 <= f_pitch <= 45.0
        bad_eq = {k: v for k, v in equip_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and not bad_eq
            and all(g is not None and -0.002 <= g <= 0.004 for g in pad_gaps.values())
            and all(-0.004 <= m["stepGap"] <= 0.004 and m["minFootZ"] >= 0.015 for m in step_m.values())
            and ang_ok
        )
        return ok, {
            "handles": hand_res,
            "padGaps": {k: round(v, 5) if v is not None else None for k, v in pad_gaps.items()},
            "step": step_m, "footPitchDeg": round(f_pitch, 2), "badEquip": bad_eq,
        }

    cam_z = 0.96 if dims["isFemale"] else 1.05
    scale = 2.45 if dims["isFemale"] else 2.65
    # From behind and to the side: the calves and the heel drop are the point of this lift.
    cam_hero = {"position": [4.05, 2.55, cam_z + 0.42], "target": [-0.10, -0.04, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.65, -0.04, cam_z + 0.06], "target": [0.0, -0.04, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
