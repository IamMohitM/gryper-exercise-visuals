"""Seated Cable Row."""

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
from cable_machines import create_seated_row_machine, place_cable_segment

HANDLE_RADIUS = 0.015
HANDLE_HALF_X = 0.096
SEAT_TOP_Z = 0.44
TOE_OUT = math.radians(6.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def measure_seated_pelvis_min_z(scene, graph):
    min_z = 99.0
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        names = {g.index: g.name for g in obj.vertex_groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                if obj_name.startswith("body"):
                    if not any(names.get(g.group) in {"pelvis", "thigh.L", "thigh.R"} and g.weight > 0.35 for g in v.groups):
                        continue
                p = ev.matrix_world @ v.co
                if abs(p.x) < 0.19 and -0.45 <= p.y <= 0.28:
                    min_z = min(min_z, p.z)
        finally:
            ev.to_mesh_clear()
    return min_z


def align_footplates(scene, graph):
    """Slide the tilted plate along the floor until it meets the evaluated shoe."""
    b = scene.objects["body.surface.continuous-candidate"]
    ev = b.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        for side in "LR":
            plate = scene.objects[f"Row footplate.{side}"]
            normal = plate.rotation_euler.to_matrix() @ Vector((0, 1, 0))
            index = b.vertex_groups[f"foot.{side}"].index
            gap = min(normal.dot(ev.matrix_world @ v.co - plate.location) for v in mesh.vertices
                      if any(g.group == index and g.weight > 0.35 for g in v.groups))
            plate.location.y += (gap - 0.015) / normal.y
            scene.objects[f"Row footplate strut.{side}"].location.y = plate.location.y - 0.01
    finally:
        ev.to_mesh_clear()


def pose_seated_row(rig, rest, dims, grips, eq, hip_y, hip_z, footplate_y, handle_y, handle_z, pitch, frame, phase):
    protract = 0.042 * (1.0 - phase) - 0.048 * phase
    hip = Vector((0.0, hip_y, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.35, protraction=protract)

    # Legs extended forward with soft athletic knee bend (~26 deg), soles resting cleanly on angled footplates
    ankle_x_abs = 0.145
    ankle_y = footplate_y + 0.085
    ankle_z = 0.255 if not dims["isFemale"] else 0.275
    foot_pitch = Matrix.Rotation(math.radians(-68.0), 3, "X")
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip_s = joints[f"hip.{side}"]
        ankle = Vector((sign * ankle_x_abs, ankle_y, ankle_z))
        pole = hip_s + Vector((sign * 0.06, -0.35, 0.72))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ankle + foot_pitch @ (ft_bone.head_local - rest[f"ankle.{side}"])
        ft_mat = foot_pitch @ ft_bone.matrix_local.to_3x3()
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, frame, toe_out=TOE_OUT)

    # Compute natural V-handle swivel around X minimizing wrist deviation against the forearm
    sh_l = joints["shoulder.L"]
    upper_l = rig.data.bones["upper_arm.L"].length
    lower_l = rig.data.bones["forearm.L"].length
    px = 0.44 * (1.0 - phase) + 0.36 * phase
    py = 0.25 * (1.0 - phase) + 0.85 * phase
    pz = -0.68 * (1.0 - phase) - 0.50 * phase
    pole_l = sh_l + Vector((px, py, pz))
    grip_l_c = Vector((HANDLE_HALF_X, handle_y, handle_z))

    def _eval_v_pitch(p_rad):
        rot = Matrix.Rotation(p_rad, 3, "X")
        ba = (rot @ Vector((0.0, 0.0, 1.0))).normalized()
        palm_t = Vector((-1.0, 0.0, 0.0))
        h_r = None
        fore_d = Vector((0.0, -1.0, 0.0))
        for _ in range(4):
            cands = [hand_matrix(grips["L"], ba * s, palm_t) for s in (1.0, -1.0)]
            h_r = max(cands, key=lambda m: m.col[1].dot(Vector((0.0, -1.0, 0.0))))
            w = grip_l_c - h_r @ grips["L"]["centre"]
            if (w - sh_l).length >= (upper_l + lower_l) * 0.995:
                return 999.0
            e = two_bone(sh_l, w, upper_l, lower_l, pole_l)
            fore_d = (w - e).normalized()
            palm_t = ba.cross(fore_d).normalized()
            if palm_t.x > 0:
                palm_t = -palm_t
        return math.degrees(h_r.col[1].angle(fore_d))

    best_p, best_dev = 0.0, 999.0
    for deg in range(-40, 49, 4):
        rad = math.radians(deg)
        dev = _eval_v_pitch(rad)
        if dev < best_dev:
            best_dev, best_p = dev, rad
    for step_deg in (-2.0, -1.0, 1.0, 2.0):
        rad = best_p + math.radians(step_deg)
        dev = _eval_v_pitch(rad)
        if dev < best_dev:
            best_dev, best_p = dev, rad
    v_pitch = max(math.radians(-42.0), min(math.radians(48.0), best_p))
    vh_rot = Matrix.Rotation(v_pitch, 3, "X")

    vh = eq["v_handle"]
    vh.location = Vector((0.0, handle_y, handle_z))
    vh.rotation_mode = "QUATERNION"
    vh.rotation_quaternion = vh_rot.to_quaternion()
    vh.keyframe_insert(data_path="location", frame=frame)
    vh.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    ring_world = Vector((0.0, handle_y, handle_z)) + vh_rot @ Vector((0.0, -0.105, 0.0))
    place_cable_segment(eq["cable"], eq["pulley_pos"], ring_world, frame)

    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + 0.28 * phase
    stack.keyframe_insert(data_path="location", frame=frame)

    bar_axis = (vh_rot @ Vector((0.0, 0.0, 1.0))).normalized()
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * HANDLE_HALF_X, handle_y, handle_z))
        pole = shoulder + Vector((sign * px, py, pz))

        palm = Vector((-sign, 0.0, 0.0))
        for _ in range(5):
            cands = [hand_matrix(grips[side], bar_axis * s, palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].dot(Vector((0.0, -1.0, 0.0))))
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            palm = bar_axis.cross(fore_dir).normalized()
            if palm.x * sign > 0:
                palm = -palm

        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        metrics[side] = {
            "elbowDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return joints, metrics


def solve_start_handle_y(rig, rest, dims, grips, eq, hip_y, hip_z, footplate_y, handle_z, start_pitch, target_elbow_deg=150.0):
    joints = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), start_pitch, 1, protraction=0.042)
    sh = joints["shoulder.L"]
    arm_reach = rig.data.bones["upper_arm.L"].length + rig.data.bones["forearm.L"].length
    # The grip is beyond the wrist, so include the hand in the reach bracket.
    far_y = sh.y - arm_reach - 0.14
    near_y = sh.y - arm_reach * 0.35
    lo, hi = far_y, near_y
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        try:
            _, m = pose_seated_row(rig, rest, dims, grips, eq, hip_y, hip_z, footplate_y, mid, handle_z, start_pitch, 1, phase=0.0)
            if m["L"]["elbowDeg"] < target_elbow_deg and m["L"]["wristDevDeg"] <= 24.5:
                hi = mid
            else:
                lo = mid
        except ValueError:
            lo = mid
    return hi


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    hip_y = 0.04 if not dims["isFemale"] else -0.02
    footplate_y = round(hip_y - dims["legLen"] * 0.94, 3)
    pulley_y = footplate_y - 0.14
    pulley_z = 0.74 if not dims["isFemale"] else 0.70

    mats = studio_materials()
    eq = create_seated_row_machine(
        seat_top_z=SEAT_TOP_Z, footplate_y=footplate_y, pulley_y=pulley_y, pulley_z=pulley_z,
        handle_radius=HANDLE_RADIUS, handle_half_x=HANDLE_HALF_X, mats=mats,
    )
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})

    start_pitch = math.radians(8.0)
    end_pitch = math.radians(-3.0)
    hip_z = 0.55 if not dims["isFemale"] else 0.53
    for _ in range(3):
        scene.frame_set(1)
        joints_b = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), start_pitch, 1, head_pitch=start_pitch * 0.35, protraction=0.042)
        ankle_x_abs = 0.145
        ankle_y = footplate_y + 0.085
        ankle_z = 0.255 if not dims["isFemale"] else 0.275
        foot_pitch = Matrix.Rotation(math.radians(-68.0), 3, "X")
        for side, sign in (("L", 1.0), ("R", -1.0)):
            hip_s = joints_b[f"hip.{side}"]
            ankle = Vector((sign * ankle_x_abs, ankle_y, ankle_z))
            pole = hip_s + Vector((sign * 0.06, -0.35, 0.72))
            ft_bone = rig.data.bones[f"foot.{side}"]
            ft_origin = ankle + foot_pitch @ (ft_bone.head_local - rest[f"ankle.{side}"])
            ft_mat = foot_pitch @ ft_bone.matrix_local.to_3x3()
            place_leg(rig, side, hip_s, ankle, pole, ft_origin, ft_mat, 1, toe_out=TOE_OUT)
        bpy.context.view_layer.update()
        min_z = measure_seated_pelvis_min_z(scene, bpy.context.evaluated_depsgraph_get())
        hip_z += (SEAT_TOP_Z + 0.001 - min_z)

    align_footplates(scene, bpy.context.evaluated_depsgraph_get())

    # Calibrate handle height to lower sternum / upper abdomen
    scene.frame_set(1)
    joints_end = pose_torso(rig, rest, Vector((0.0, hip_y, hip_z)), end_pitch, 1, protraction=-0.048)
    handle_z = round(joints_end["hip"].z + (0.49 if not dims["isFemale"] else 0.44) * dims["torsoH"], 3)
    # Sync pulley wheel height to handle_z for a level cable line
    scene.objects["Row low pulley"].location.z = handle_z
    scene.objects["Row low pulley hub"].location.z = handle_z
    eq["pulley_pos"] = Vector((0.0, pulley_y, handle_z))

    # Anchor the pull to the hips. A lowest-Y scan picked up the near knee
    # on the taller model and reduced handle travel to just 8 cm.
    end_y = hip_y - (0.250 if not dims["isFemale"] else 0.190)
    start_y = solve_start_handle_y(rig, rest, dims, grips, eq, hip_y, hip_z, footplate_y, handle_z, start_pitch, target_elbow_deg=152.0)

    if end_y - start_y < 0.28:
        raise ValueError("Row handle travel below 28 cm")
    m_start = m_end = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            pitch = start_pitch * (1.0 - phase) + end_pitch * phase
            hy = start_y * (1.0 - phase) + end_y * phase
            _, m = pose_seated_row(rig, rest, dims, grips, eq, hip_y, hip_z, footplate_y, hy, handle_z, pitch, frame, phase)
            if frame == 1:
                m_start = m
            elif frame == 27:
                m_end = m
    linearize_keys()
    print(f"ev0102[{gender}] hipZ={hip_z:.4f} handleY={start_y:.3f}->{end_y:.3f} handleZ={handle_z:.3f} START={m_start['L']} END={m_end['L']}", flush=True)

    check_extras = [*eq["v_extras"], eq["cable"].name, "Row footplate.L", "Row footplate.R"]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"V-handle grip.{s}"] for s in "LR"}
        extras = [sc.objects[n] for n in check_extras if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
        )
        return ok, {"handles": hand_res, "extras": equip_hits}

    cam_z = 0.78 if dims["isFemale"] else 0.84
    scale = 2.48 if dims["isFemale"] else 2.66
    cam_hero = {"position": [2.95, -4.10, cam_z + 0.62], "target": [0.0, -0.45, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, -0.45, cam_z + 0.10], "target": [0.0, -0.45, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
