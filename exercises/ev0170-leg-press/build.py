"""Leg Press."""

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
    linearize_keys,
    load_athlete,
    place_arm_with_grip,
    place_leg,
    pose_torso,
    verify_source,
)
from equipment import create_leg_press, studio_materials
from grip import hand_matrix, solve_both
from mannequin import tube, two_bone

HANDLE_RADIUS = 0.016
HANDLE_DEPTH = 0.145
HANDLE_TILT = math.radians(-35.0)
ELBOW_POLE = math.radians(-10.0)
TOE_OUT = math.radians(10.0)

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def inspect_pad_face(scene, graph, pad_obj, axis_idx, sign, band=0.30):
    half = pad_obj.dimensions[axis_idx] / 2.0
    inv = pad_obj.matrix_world.inverted()
    best = None
    within_3mm = 0
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        xform = inv @ ev.matrix_world
        try:
            for v in mesh.vertices:
                p = xform @ v.co
                other = [abs(p[i]) <= pad_obj.dimensions[i] / 2.0 + 0.02 for i in range(3) if i != axis_idx]
                if not all(other):
                    continue
                d = sign * p[axis_idx] - half
                if -band < d < band:
                    if best is None or d < best:
                        best = d
                    if abs(d) < 0.003:
                        within_3mm += 1
        finally:
            ev.to_mesh_clear()
    return best, within_3mm


def align_pad(scene, pad_obj, axis_idx, sign, target_gap=0.0008):
    graph = bpy.context.evaluated_depsgraph_get()
    depth, _ = inspect_pad_face(scene, graph, pad_obj, axis_idx, sign)
    if depth is None:
        return 0.0
    shift = depth - target_gap
    axis_world = pad_obj.matrix_world.to_3x3().col[axis_idx].normalized() * sign
    pad_obj.location += axis_world * shift
    bpy.context.view_layer.update()
    return shift


def create_side_handles(grips, mats, handle_centre):
    axis = Vector((0.0, math.sin(HANDLE_TILT), math.cos(HANDLE_TILT))).normalized()
    handles, rotations, mounts = {}, {}, []
    for side, sign in (("L", 1.0), ("R", -1.0)):
        centre = Vector((sign * handle_centre[0], handle_centre[1], handle_centre[2]))
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=HANDLE_RADIUS, depth=HANDLE_DEPTH, location=centre)
        handle = bpy.context.object
        handle.name = f"Leg Press grip axis.{side}"
        handle.rotation_mode = "QUATERNION"
        handle.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(axis)
        handle.data.materials.append(mats["rubber"])
        for poly in handle.data.polygons:
            poly.use_smooth = True
        handles[side] = handle

        rear = centre - axis * (HANDLE_DEPTH / 2.0 - 0.004)
        bend = rear + Vector((0.0, 0.036, -0.036))
        outer_x = max(0.39, handle_centre[0] + 0.04)
        outer = Vector((sign * outer_x, bend.y, bend.z - 0.02))
        base = Vector((sign * outer_x, outer.y + 0.02, 0.065))
        mount = tube(f"Handle mount.{side}", [rear, bend, outer, base], 0.015, mats["frame"])
        mount.data.use_fill_caps = True
        mounts.append(mount.name)

        palm = Vector((-sign, 0.0, 0.0))
        rot = min(
            (hand_matrix(grips[side], axis * s, palm) for s in (1.0, -1.0)),
            key=lambda m: m.col[1].y,
        )
        rotations[side] = (palm, rot)
    return handles, rotations, mounts


def pose_seated_upper(rig, rest, hip, recline, handles, hand_rots, grips, frame):
    joints = pose_torso(rig, rest, hip, recline, frame, head_pitch=recline, protraction=0.0)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"].copy()
        palm, h_rot = hand_rots[side]
        wrist = handles[side].location - h_rot @ grips[side]["centre"]
        pole = shoulder + Vector((sign * math.cos(ELBOW_POLE), 0.0, math.sin(ELBOW_POLE)))
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        elbow = two_bone(shoulder, wrist, upper, lower, pole)
        place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
    return joints


def pose_legs_on_sled(scene, rig, rest, soles, joints, base_foot_rot, frame):
    angles = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        foot_rot = base_foot_rot @ Matrix.Rotation(sign * TOE_OUT, 3, "Z")
        goal = scene.objects[f"Foot target.{side}"].matrix_world.translation.copy()
        ankle = goal + foot_rot @ (rest[f"ankle.{side}"] - soles[side])
        hip = joints[f"hip.{side}"]
        pole = hip + Vector((sign * 0.24, -0.10, 0.85))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = goal - foot_rot @ (soles[side] - ft_bone.head_local)
        ft_mat = foot_rot @ ft_bone.matrix_local.to_3x3()
        knee = place_leg(rig, side, hip, ankle, pole, ft_origin, ft_mat, frame, toe_out=0.0)

        thigh_v = (hip - knee).normalized()
        shin_v = (ankle - knee).normalized()
        knee_deg = math.degrees(math.acos(max(-1.0, min(1.0, thigh_v.dot(shin_v)))))
        toe_dir = (foot_rot @ Vector((0.0, -1.0, 0.0))).normalized()
        shin_up = (knee - ankle).normalized()
        ankle_deg = math.degrees(math.acos(max(-1.0, min(1.0, shin_up.dot(toe_dir)))))
        angles[side] = {"kneeInteriorDeg": round(knee_deg, 1), "ankleDeg": round(ankle_deg, 1)}
    return angles


def solve_carriage_for_knee(scene, rig, rest, soles, joints, base_foot_rot, carriage, target_deg, lo, hi):
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        carriage.location.z = mid
        bpy.context.view_layer.update()
        try:
            ang = pose_legs_on_sled(scene, rig, rest, soles, joints, base_foot_rot, 1)
            if ang["L"]["kneeInteriorDeg"] < target_deg:
                lo = mid
            else:
                hi = mid
        except ValueError:
            hi = mid
    return lo


def check_feet_on_platform(scene, body, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    plat = scene.objects["Foot platform"]
    xform = plat.matrix_world.inverted() @ ev.matrix_world
    names = {g.index: g.name for g in body.vertex_groups}
    res = {}
    try:
        for side in "LR":
            pts = [xform @ v.co for v in mesh.vertices
                   if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
            sole = sorted(pts, key=lambda p: -p.z)[:32]
            res[side] = {
                "closestDepth": round(max(p.z + 0.025 for p in pts), 5),
                "within3mm": sum(abs(p.z + 0.025) < 0.003 for p in pts),
                "insideFace": all(abs(p.x) <= 0.37 and abs(p.y) <= 0.225 for p in sole),
            }
    finally:
        ev.to_mesh_clear()
    return res


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender, hip_correctives=False)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = CYCLE_FRAMES


    foot_x = round(0.185 * (dims["hipHalf"] / 0.1142), 3) if dims["isFemale"] else 0.185
    mats = studio_materials()
    rail_lo = 0.24 if dims["isFemale"] else 0.30
    machine = create_leg_press(
        incline_deg=45.0,
        rail_limits=(rail_lo, 1.16),
        mats=mats,
        rack_pos=(0.0, 0.10, 0.68),
        foot_target_xy=(foot_x, -0.020),
        plate_pitch_deg=27.0,
        horn_offset=(0.12, -0.04, 0.22),
        backrest_deg=52.0,
        base_front_y=-0.92,
    )
    carriage = machine["carriage"]
    plate_pivot = machine["plate_pivot"]

    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005})
    soles = {side: foot_sole_rest(body, side) for side in "LR"}
    handle_centre = (0.370, 0.025, 0.600) if not dims["isFemale"] else (0.330, 0.075, 0.585)
    handles, hand_rots, mounts = create_side_handles(grips, mats, handle_centre)

    bpy.context.view_layer.update()
    base_foot_rot = plate_pivot.matrix_world.to_3x3() @ Matrix.Rotation(math.pi, 3, "X")
    recline = -math.radians(52.0) if not dims["isFemale"] else -math.radians(55.5)
    hip_top = machine["seat"].location + Vector((0.0, 0.015, 0.145 if not dims["isFemale"] else 0.132))

    scene.frame_set(1)
    joints_1 = pose_seated_upper(rig, rest, hip_top, recline, handles, hand_rots, grips, 1)
    travel_max = solve_carriage_for_knee(scene, rig, rest, soles, joints_1, base_foot_rot, carriage, 168.0, 0.62, 0.96)
    travel_min = solve_carriage_for_knee(scene, rig, rest, soles, joints_1, base_foot_rot, carriage, 56.5, 0.25, 0.52)

    # Align seat and backrest at extended top pose, then measure glute lift at deep flexion
    # and slide pelvis slightly along the backrest tangent so glutes + upper back stay planted flush
    carriage.location.z = travel_max
    bpy.context.view_layer.update()
    top_ang = pose_legs_on_sled(scene, rig, rest, soles, joints_1, base_foot_rot, 1)
    align_pad(scene, machine["seat"], 2, 1, target_gap=0.0008)
    align_pad(scene, machine["backrest"], 1, -1, target_gap=0.0008)

    # Measure seat gap at bottom pose and solve smooth backrest-parallel pelvis settle
    back_tan = machine["backrest"].matrix_world.to_3x3().col[2].normalized()  # up along backrest
    carriage.location.z = travel_min
    bpy.context.view_layer.update()
    hip_bot = hip_top.copy()
    for _ in range(3):
        joints_b = pose_seated_upper(rig, rest, hip_bot, recline, handles, hand_rots, grips, 1)
        pose_legs_on_sled(scene, rig, rest, soles, joints_b, base_foot_rot, 1)
        bpy.context.view_layer.update()
        g = bpy.context.evaluated_depsgraph_get()
        sd, _ = inspect_pad_face(scene, g, machine["seat"], 2, 1)
        if sd is not None and abs(sd - 0.0010) > 0.0005:
            hip_bot -= back_tan * ((sd - 0.0010) / max(0.3, back_tan.z))
    # Re-solve travel_min with settled bottom hip so deep flexion hits ~56.5° accurately
    joints_b = pose_seated_upper(rig, rest, hip_bot, recline, handles, hand_rots, grips, 1)
    travel_min = solve_carriage_for_knee(scene, rig, rest, soles, joints_b, base_foot_rot, carriage, 56.5, 0.25, 0.52)

    strut = scene.objects.get("Backrest strut")
    if strut is not None:
        b = machine["backrest"]
        back_anchor = b.matrix_world @ Vector((0.0, 0.03, 0.0))
        pts = strut.data.splines[0].points
        pts[0].co = (0.0, 0.50, 0.055, 1.0)
        pts[1].co = (back_anchor.x, back_anchor.y, back_anchor.z, 1.0)
    ped = scene.objects.get("Seat pedestal")
    if ped is not None:
        s_bot = machine["seat"].location.z - 0.036
        ped.location.z = (0.055 + s_bot) / 2.0

    bot_ang = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=48, hold1_end=54, phase2_end=78)
            carriage.location.z = travel_max - (travel_max - travel_min) * phase
            carriage.keyframe_insert(data_path="location", index=2, frame=frame)
            bpy.context.view_layer.update()
            settle_t = 1.0 - (1.0 - phase) ** 2.6
            hip_f = hip_top.lerp(hip_bot, settle_t)
            joints = pose_seated_upper(rig, rest, hip_f, recline, handles, hand_rots, grips, frame)
            ang = pose_legs_on_sled(scene, rig, rest, soles, joints, base_foot_rot, frame)
            if frame == 50:
                bot_ang = ang
    linearize_keys()
    print(f"ev0170[{gender}] travel={travel_min:.3f}->{travel_max:.3f} TOP={top_ang['L']} BOT={bot_ang['L']}", flush=True)

    check_equip_names = [*machine["frame"], *mounts, *machine["sled"]]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {s: sc.objects[f"Leg Press grip axis.{s}"] for s in "LR"}
        non_contact = [sc.objects[n] for n in check_equip_names if n != "Foot platform" and n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, non_contact, graph)
        feet = check_feet_on_platform(sc, b, graph)
        seat_d, seat_n = inspect_pad_face(sc, graph, sc.objects["Seat"], 2, 1)
        back_d, back_n = inspect_pad_face(sc, graph, sc.objects["Backrest"], 1, -1)
        ok = (
            all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(abs(f["closestDepth"]) < 0.003 and f["within3mm"] > 0 and f["insideFace"] for f in feet.values())
            and seat_n > 0 and abs(seat_d) < 0.004
            and back_n > 0 and abs(back_d) < 0.004
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
        )
        bad_eq = {k: v for k, v in equip_hits.items() if v["skinPairs"] or v["shortsPairs"] or v["braPairs"]}
        return ok, {"handles": hand_res, "feet": feet, "seat": seat_d, "backrest": back_d, "badEquip": bad_eq}

    cam_hero = {"position": [4.35, 0.85, 1.72], "target": [0.0, -0.10, 0.78], "orthoScale": 2.58}
    cam_side = {"position": [4.70, -0.10, 0.96], "target": [0.0, -0.10, 0.78], "orthoScale": 2.58}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
