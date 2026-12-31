"""Lat Pulldown."""

import math
from pathlib import Path

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector


from common import (
    ARM_CONTACT_TOLERANCE_METRES,
    asymmetric_cycle_wave,
    check_floor_feet,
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
from grip import hand_matrix
from mannequin import two_bone
from shoulders import elevation_for_angle_deg
from cable_machines import create_lat_pulldown_machine, place_cable_segment
from thumb_over import solve_thumb_over

HANDLE_RADIUS = 0.015
SEAT_TOP_Z = 0.47
TOE_OUT = math.radians(10.0)
TOP_ARM_DEG = 165.0
CHEST_GAP = 0.016  # bar to upper chest at the bottom of the pull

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
                if abs(p.x) < 0.19 and -0.15 <= p.y <= 0.19:
                    min_z = min(min_z, p.z)
        finally:
            ev.to_mesh_clear()
    return min_z


def measure_thigh_top_z(scene, graph, y_target):
    max_z = -99.0
    for obj_name in ("body.surface.continuous-candidate", "clothing.shorts.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                p = ev.matrix_world @ v.co
                if 0.04 < abs(p.x) < 0.24 and abs(p.y - y_target) < 0.06 and 0.40 < p.z < 0.85:
                    max_z = max(max_z, p.z)
        finally:
            ev.to_mesh_clear()
    return max_z


def pose_seated_and_arms(rig, rest, dims, grips, eq, hip_z, grip_half_x, bar_y, bar_z, pitch, frame, phase):
    # Full scapular upward rotation in the overhead stretch -> depression & retraction at the chest
    elev = elevation_for_angle_deg(TOP_ARM_DEG * (1.0 - phase) + 40.0 * phase)
    protract = 0.015 * (1.0 - phase) - 0.055 * phase
    hip = Vector((0.0, 0.04, hip_z))
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.45,
                        protraction=protract, elevation=elev)

    # Planted feet flat on floor, knees bent ~90 deg under thigh hold-down pads
    ankle_x_abs = round(0.155 * (dims["hipHalf"] / 0.1142), 3)
    ankle_y = -0.44 if not dims["isFemale"] else -0.39
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * ankle_x_abs
        ankle.y = ankle_y
        hip_s = joints[f"hip.{side}"]
        pole = hip_s + Vector((sign * 0.08, -0.55, 0.25))
        ft_bone = rig.data.bones[f"foot.{side}"]
        ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip_s, ankle, pole, ft_origin, None, frame, toe_out=TOE_OUT)

    # Keyframe lat bar, taut cable, and weight stack
    bar = eq["bar"]
    bar.location = Vector((0.0, bar_y, bar_z))
    bar.rotation_mode = "QUATERNION"
    bar.rotation_quaternion = Matrix.Identity(3).to_quaternion()
    bar.keyframe_insert(data_path="location", frame=frame)
    bar.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    place_cable_segment(eq["cable"], eq["pulley_pos"], Vector((0.0, bar_y, bar_z + 0.045)), frame)

    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + 0.34 * phase
    stack.keyframe_insert(data_path="location", frame=frame)

    palm0 = Vector((0.0, -1.0, 0.0))
    metrics = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        upper = rig.data.bones[f"upper_arm.{side}"].length
        lower = rig.data.bones[f"forearm.{side}"].length
        grip_centre = Vector((sign * grip_half_x, bar_y, bar_z))

        # Elbows travel down and slightly behind the ribs. The swivel is measured around the
        # shoulder-wrist line: 0 = straight down, positive = outward.
        swivel = math.radians(34.0 if dims["isFemale"] else 44.0)
        palm = palm0
        for _ in range(8):
            cands = [hand_matrix(grips[side], Vector((s, 0.0, 0.0)), palm) for s in (1.0, -1.0)]
            h_rot = max(cands, key=lambda m: m.col[1].z)
            wrist = grip_centre - h_rot @ grips[side]["centre"]
            line = (wrist - shoulder).normalized()
            down = (Vector((0.0, 0.0, -1.0)) + line * line.z).normalized()
            out = line.cross(down)
            out = out if out.x * sign > 0 else -out
            pole = shoulder + down * math.cos(swivel) + out * math.sin(swivel)
            elbow = two_bone(shoulder, wrist, upper, lower, pole)
            fore_dir = (wrist - elbow).normalized()
            # The hand hangs from the bar a little more upright than the forearm at the chest.
            hang = fore_dir.lerp(Vector((0.0, 0.0, 1.0)), 0.25 * phase).normalized()
            palm = Vector((1.0, 0.0, 0.0)).cross(hang).normalized()
            if palm.y > 0:
                palm = -palm

        rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grips[side], frame)
        v1 = (shoulder - elbow).normalized()
        v2 = (wrist - elbow).normalized()
        metrics[side] = {
            "elbowDeg": round(math.degrees(math.acos(max(-1.0, min(1.0, v1.dot(v2))))), 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1),
        }
    return joints, metrics


def measure_chest_front_y(scene, graph, z, half_x):
    """Most forward point of the chest (skin or bra) in the band the bar will touch."""
    front = 99.0
    for obj_name in ("body.surface.continuous-candidate", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(obj_name)
        if obj is None:
            continue
        spine = obj.vertex_groups["spine"].index
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            for v in mesh.vertices:
                if not any(g.group == spine and g.weight > 0.5 for g in v.groups):
                    continue
                p = ev.matrix_world @ v.co
                if abs(p.x) < half_x and abs(p.z - z) < HANDLE_RADIUS + 0.006:
                    front = min(front, p.y)
        finally:
            ev.to_mesh_clear()
    return front


def solve_top_bar_z(rig, rest, dims, grips, eq, hip_z, grip_half_x, top_y, top_pitch, target_elbow_deg=174.0):
    joints = pose_torso(rig, rest, Vector((0.0, 0.04, hip_z)), top_pitch, 1,
                        elevation=elevation_for_angle_deg(TOP_ARM_DEG))
    sh = joints["shoulder.L"]
    arm_reach = rig.data.bones["upper_arm.L"].length + rig.data.bones["forearm.L"].length
    hi = sh.z + arm_reach * 1.25
    lo = sh.z + arm_reach * 0.76
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        try:
            _, m = pose_seated_and_arms(rig, rest, dims, grips, eq, hip_z, grip_half_x, top_y, mid, top_pitch, 1, phase=0.0)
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


    grip_half_x = round(max(0.240, min(0.310, dims["shHalf"] * 1.63)), 3)
    thigh_pad_y = -0.30 if not dims["isFemale"] else -0.26
    pulley_y = -0.14
    pulley_z = 2.18 if not dims["isFemale"] else 2.06

    mats = studio_materials()
    eq = create_lat_pulldown_machine(
        seat_top_z=SEAT_TOP_Z, thigh_pad_y=thigh_pad_y, thigh_pad_z=0.69,
        pulley_y=pulley_y, pulley_z=pulley_z, bar_width=max(1.02, grip_half_x * 2.0 + 0.30),
        handle_radius=HANDLE_RADIUS, mats=mats,
    )
    grips = solve_thumb_over(rig, body, bpy.context.evaluated_depsgraph_get(), {
        "handleRadiusMetres": HANDLE_RADIUS, "contactGapMetres": 0.0005, "handleAcrossPalmDegrees": 5.0})

    top_pitch = math.radians(-4.0)
    bot_pitch = math.radians(-20.0)
    hip_z = 0.575 if not dims["isFemale"] else 0.555
    def _pose_seated_body(hz):
        joints_b = pose_torso(rig, rest, Vector((0.0, 0.04, hz)), top_pitch, 1, head_pitch=top_pitch * 0.45,
                              protraction=0.015, elevation=elevation_for_angle_deg(TOP_ARM_DEG))
        ankle_x_abs = round(0.155 * (dims["hipHalf"] / 0.1142), 3)
        ankle_y = -0.44 if not dims["isFemale"] else -0.39
        for side, sign in (("L", 1.0), ("R", -1.0)):
            ankle = rest[f"ankle.{side}"].copy()
            ankle.x = sign * ankle_x_abs
            ankle.y = ankle_y
            hip_s = joints_b[f"hip.{side}"]
            pole = hip_s + Vector((sign * 0.08, -0.55, 0.25))
            ft_bone = rig.data.bones[f"foot.{side}"]
            ft_origin = ft_bone.head_local + (ankle - rest[f"ankle.{side}"])
            place_leg(rig, side, hip_s, ankle, pole, ft_origin, None, 1, toe_out=TOE_OUT)

    for _ in range(3):
        scene.frame_set(1)
        _pose_seated_body(hip_z)
        bpy.context.view_layer.update()
        min_z = measure_seated_pelvis_min_z(scene, bpy.context.evaluated_depsgraph_get())
        hip_z += (SEAT_TOP_Z + 0.001 - min_z)

    # The shorter profile's thigh slopes down in front of the seat. Match the
    # seat to the actual glute surface instead of leaving daylight under it.
    if dims["isFemale"]:
        eq["seat"].rotation_euler.x = math.radians(12.0)
        eq["seat"].location.y = 0.040
        eq["seat"].location.z += 0.031
        # The post grows with the raised seat, so no gap shows from behind.
        post = scene.objects["Lat seat post"]
        post.scale.z = 1.0 + 0.034 / post.dimensions.z
        post.location.z += 0.017

    # Calibrate thigh roller height so it sits cleanly 1.2cm above the top of the thighs (zero overlap)
    scene.frame_set(1)
    _pose_seated_body(hip_z)
    bpy.context.view_layer.update()
    thigh_top = measure_thigh_top_z(scene, bpy.context.evaluated_depsgraph_get(), thigh_pad_y)
    roller_z = thigh_top + 0.048 + 0.012
    for r_obj in eq["rollers"]:
        r_obj.location.z = roller_z
    scene.objects["Lat thigh bar"].location.z = roller_z

    top_y = pulley_y - 0.02
    with defer_meshes():
        top_z = solve_top_bar_z(rig, rest, dims, grips, eq, hip_z, grip_half_x, top_y, top_pitch, target_elbow_deg=174.0)

    # Bottom pull target: the bar stops against the upper chest, just below the collarbones.
    scene.frame_set(1)
    joints_bot = pose_torso(rig, rest, Vector((0.0, 0.04, hip_z)), bot_pitch, 1, head_pitch=bot_pitch * 0.45,
                            protraction=-0.055)
    bot_z = joints_bot["shoulder.L"].z + (0.020 if not dims["isFemale"] else -0.012)
    bpy.context.view_layer.update()
    chest_y = measure_chest_front_y(scene, bpy.context.evaluated_depsgraph_get(), bot_z, grip_half_x)
    bot_y = chest_y - HANDLE_RADIUS - CHEST_GAP
    print(f"ev0099[{gender}] bottom bar from shoulder: y={bot_y - joints_bot['shoulder.L'].y:.3f} "
          f"z={bot_z - joints_bot['shoulder.L'].z:.3f} grip={grip_half_x} top={top_z:.3f}", flush=True)

    m_top = m_bot = None
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            pitch = top_pitch * (1.0 - phase) + bot_pitch * phase
            bar_y = top_y * (1.0 - phase) + bot_y * phase
            bar_z = top_z * (1.0 - phase) + bot_z * phase
            _, m = pose_seated_and_arms(rig, rest, dims, grips, eq, hip_z, grip_half_x, bar_y, bar_z, pitch, frame, phase)
            if frame == 1:
                m_top = m
            elif frame == 27:
                m_bot = m
    linearize_keys()
    print(f"ev0099[{gender}] hipZ={hip_z:.4f} barZ={top_z:.3f}->{bot_z:.3f} rollerZ={roller_z:.3f} TOP={m_top['L']} BOT={m_bot['L']}", flush=True)

    check_extras = [eq["bar_swivel"].name, eq["cable"].name, *[r.name for r in eq["rollers"]]]

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        b = sc.objects["body.surface.continuous-candidate"]
        h_objs = {"L": sc.objects["Lat bar shaft"], "R": sc.objects["Lat bar shaft"]}
        extras = [sc.objects[n] for n in check_extras if n in sc.objects]
        hand_res, equip_hits = check_handle_grip(sc, r, b, grips, h_objs, extras, graph)
        feet = check_floor_feet(sc, b, graph)
        # Judge the saved range: straight arms overhead, then the bar at the upper chest.
        bar = sc.objects["Lat bar"].matrix_world.translation
        elbows = {}
        for side in "LR":
            up, low = (r.pose.bones[f"{part}.{side}"] for part in ("upper_arm", "forearm"))
            elbows[side] = round(math.degrees((-up.vector).angle(low.vector)), 1)
        gap = None
        if 24 <= frame <= 30:
            gap = measure_chest_front_y(sc, graph, bar.z, grip_half_x) - HANDLE_RADIUS - bar.y
        range_ok = (min(elbows.values()) >= 168.0 if frame in (1, 79, 80, 81) else True) and (
            gap is None or 0.004 <= gap <= 0.024)
        ok = (
            range_ok and all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(v["skinPairs"] == 0 and v["shortsPairs"] == 0 and v["braPairs"] == 0 for v in equip_hits.values())
            and all(-0.004 <= f["minZ"] <= 0.008 for f in feet.values())
        )
        return ok, {"handles": hand_res, "extras": equip_hits, "feet": feet, "elbowDeg": elbows,
                    "chestGapM": None if gap is None else round(gap, 4)}

    cam_z = 1.06 if dims["isFemale"] else 1.12
    scale = 2.65 if dims["isFemale"] else 2.82
    # Far enough round that the front uprights never hide a hand.
    cam_hero = {"position": [3.73, -3.58, cam_z + 0.55], "target": [0.0, -0.22, cam_z], "orthoScale": scale}
    cam_side = {"position": [4.60, -0.22, cam_z + 0.12], "target": [0.0, -0.22, cam_z], "orthoScale": scale}

    out_dir = Path(out_dir).resolve()
    verify_source(
        scene, rig, out_dir, COACHING,
        cam_hero, cam_side, extra_frame_check=extra_check,
        quick=quick, gender=gender,
    )
