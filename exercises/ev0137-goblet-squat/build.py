"""Goblet Squat. The dumbbell is cupped under the chin and the torso stays tall."""
import math

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from arms_seat import BODY, BRA, SHORTS, elbow_angles, key_object
from arm_frames import arm_rotations
from common import (asymmetric_cycle_wave, check_floor_feet, clear_scene, defer_meshes, eval_bvh, linearize_keys, load_athlete,
                    place, place_leg, pose_torso, standing_hip_z, sync_arm_proximal, verify_source)
from equipment import create_dumbbell, studio_materials
from grip import finger_rotations, hand_matrix, solve_both
from leg_frames import foot_forward
from mannequin import two_bone
from shorts_clearance import add_clearance

TOE_OUT = math.radians(22.0)
HEAD_CENTRE = 0.107  # the upper weight's centre along the dumbbell, from its middle
# The hands wrap a circle that encloses the outer rim of the weight, seen from the front.
RIM_CENTRE, RIM_RADIUS = 0.035, 0.040
CUP = math.radians(24.0)  # palms tip from facing each other towards facing up
REACH_BACK = math.radians(-6.0)  # hands sit just in front of the widest point, clear of the chest
SPREAD = math.radians(10.0)
THUMB_IN = 0.30
CHEST_GAP = 0.012
KNEES_OUT = 0.17
LIFT = 0.088  # upper weight above the shoulder joints, just under the chin

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_body(rig, rest, dims, setup, frame, phase):
    """Torso and legs. The front load lets the torso stay taller than in a bodyweight squat."""
    flex0, flex1 = math.radians(14.0), math.radians(setup["kneeFlex"])
    flex = flex0 + (flex1 - flex0) * phase
    c0, c1 = math.cos(0.5 * flex0), math.cos(0.5 * flex1)
    drop = (c0 - math.cos(0.5 * flex)) / (c0 - c1)
    lean = 0.5 * phase + 0.5 * math.sin(0.5 * math.pi * phase)
    hip = Vector((0.0, rest["hip"].y + setup["hipBack"] * lean, setup["hipTop"] * (1 - drop) + setup["hipLow"] * drop))
    pitch = math.radians(1.0 + (setup["leanDeg"] - 1.0) * lean)
    joints = pose_torso(rig, rest, hip, pitch, frame, head_pitch=pitch * 0.30, protraction=0.018)
    knees = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * setup["stance"] / 2
        start = joints[f"hip.{side}"]
        pole = start + foot_forward(side, TOE_OUT) * 0.90 + Vector((sign * KNEES_OUT * phase, 0, 0.02))
        origin = rig.data.bones[f"foot.{side}"].head_local + (ankle - rest[f"ankle.{side}"])
        knee = place_leg(rig, side, start, ankle, pole, origin, None, frame, toe_out=TOE_OUT)
        up, down = (start - knee).normalized(), (ankle - knee).normalized()
        knees[side] = {"kneeDeg": round(math.degrees(up.angle(down)), 1), "hipBelowKneeM": round(knee.z - start.z, 3)}
    return joints, pitch, knees


def resting_thumb(rig, side, grip):
    """Lay the thumb beside the index finger. Wrapped round the rim, both thumbs would meet behind the handle."""
    to_local = rig.data.bones[f"hand.{side}"].matrix_local.inverted()
    names = [f"finger1-{p}.{side}" for p in (1, 2, 3)]
    chain = [to_local @ rig.data.bones[n].head_local for n in names] + [to_local @ rig.data.bones[names[-1]].tail_local]
    aim = (-0.34 * grip["axis"] + 0.92 * Vector((0, 1, 0)) + THUMB_IN * grip["palm"]).normalized()
    turn = (chain[-1] - chain[0]).rotation_difference(aim).to_matrix()
    chain = [chain[0] + turn @ (p - chain[0]) for p in chain]
    for i, name in enumerate(names):
        grip["joints"][name] = (chain[i], chain[i + 1])
        grip["ups"][name] = turn @ grip["restPads"][name]


def cup_arm(rig, side, shoulder, elbow, wrist, palm, hand, grip, frame):
    """Key one arm with a bent-back wrist. The shared grip solver keeps wrists straight, which a cupped hold is not."""
    segments = {f"upper_arm.{side}": (shoulder, elbow), f"forearm.{side}": (elbow, wrist)}
    turns, twist, _ = arm_rotations(rig, segments, side, palm)
    for name, start, end, rot in (("upper_arm", shoulder, elbow, None), ("forearm", elbow, wrist, None),
                                  ("forearm_twist", twist, wrist, None), ("hand", wrist, wrist, hand)):
        bone = f"{name}.{side}"
        place(rig, bone, start, turns[bone] if rot is None else rot, (end - start).length, frame)
        bpy.context.view_layer.update()
    sync_arm_proximal(rig, side, frame)
    digits = finger_rotations(rig, side, grip, rig.pose.bones[f"hand.{side}"].matrix.copy())
    for phalanx in "123":
        for name, (head, rot) in digits.items():
            if name[8] == phalanx:
                place(rig, name, head, rot, rig.data.bones[name].length, frame)
        bpy.context.view_layer.update()


def hold(rig, joints, pitch, grips, bell, offset, frame):
    """Dumbbell upright against the chest and both hands cupped round the rim of its upper weight."""
    torso = Matrix.Rotation(pitch, 3, "X")
    tilt = Matrix.Rotation(pitch * 0.85, 3, "X")
    chest = (joints["shoulder.L"] + joints["shoulder.R"]) / 2
    head = chest + torso @ offset
    # The dumbbell's own X axis points up.
    up = Matrix((Vector((0, 0, 1)), Vector((0, 1, 0)), Vector((-1, 0, 0)))).transposed()
    key_object(bell, frame, head - tilt @ Vector((0, 0, HEAD_CENTRE)), tilt @ up)
    out = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        # Everything is laid out for the left hand on the side of the weight, then turned towards the chest.
        turn = tilt @ Matrix.Rotation(sign * REACH_BACK, 3, "Z")
        centre = head + turn @ Vector((sign * RIM_CENTRE, 0, 0))
        palm = turn @ Vector((-sign * math.cos(CUP), 0, math.sin(CUP)))
        fingers = turn @ Vector((sign * math.sin(CUP), 0, math.cos(CUP)))
        axis = Matrix.Rotation(sign * SPREAD, 3, palm) @ (turn @ Vector((0, 1, 0)))
        rot = max((hand_matrix(grips[side], axis * s, palm) for s in (1, -1)), key=lambda m: m.col[1].dot(fingers))
        wrist = centre - rot @ grips[side]["centre"]
        pole = shoulder + torso @ Vector((sign * grips["elbowOut"], -0.50, -1.0))
        elbow = two_bone(shoulder, wrist, rig.data.bones[f"upper_arm.{side}"].length,
                         rig.data.bones[f"forearm.{side}"].length, pole)
        cup_arm(rig, side, shoulder, elbow, wrist, palm, rot, grips[side], frame)
        out[side] = {"elbow": elbow, "wristBentDeg": round(math.degrees(rot.col[1].angle(wrist - elbow)), 1)}
    return out


def torso_surfaces(scene, graph, names, skip_groups):
    """(tree, triangles to ignore) per surface. Built once per pose: this is the slow part."""
    return [eval_bvh(scene.objects[n], graph, exclude_groups=skip_groups if n == BODY else None)
            for n in names if n in scene.objects]


def dumbbell_points(scene, graph, parts):
    """World vertices and collision tree of each dumbbell part."""
    out = []
    for part in parts:
        ev = scene.objects[part].evaluated_get(graph)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        out.append(([ev.matrix_world @ v.co for v in mesh.vertices], [tuple(t.vertices) for t in mesh.loop_triangles]))
        ev.to_mesh_clear()
    return out


def smallest_gap(surfaces, solids, shift=Vector()):
    """Smallest distance from the dumbbell to the surfaces; negative when they cross."""
    best = 1.0
    for points, tris in solids:
        moved = [p + shift for p in points]
        solid = BVHTree.FromPolygons(moved, tris, all_triangles=True)
        for tree, skip in surfaces:
            if any(a not in skip for a, _ in tree.overlap(solid)):
                return -0.001
            best = min([best] + [hit[3] for hit in map(tree.find_nearest, moved) if hit[2] not in skip])
    return best


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, CYCLE_FRAMES
    mats = studio_materials()
    female = dims["isFemale"]
    grips = solve_both(rig, body, bpy.context.evaluated_depsgraph_get(),
                       {"handleRadiusMetres": RIM_RADIUS, "contactGapMetres": 0.0005})
    for side in "LR":
        resting_thumb(rig, side, grips[side])
    grips["elbowOut"] = 0.30 if female else 0.10  # clear of the chest
    bell, _, _ = create_dumbbell("L", mats=mats)
    parts = [f"Dumbbell {p}.L.{i}" for p in ("weight", "cap") for i in (0, 1)]
    arm_groups = {g.index for g in body.vertex_groups if g.name.startswith(("hand.", "finger", "forearm", "upper_arm"))}

    stance = 0.47 if not female else 0.41
    setup = {"stance": stance, "kneeFlex": 124.0, "leanDeg": 21.0, "hipBack": 0.205 * dims["legScale"],
             "hipTop": standing_hip_z(rest, stance, factor=0.991), "hipLow": dims["ankleZ"] + 0.425 * dims["legLen"]}
    # Slide the dumbbell in from the front until it almost touches the chest, standing and at the bottom.
    offset = Vector((0.0, -0.30, LIFT * dims["armScale"]))
    reach = []
    for phase in (0.0, 1.0):
        joints, pitch, _ = pose_body(rig, rest, dims, setup, 1, phase)
        hold(rig, joints, pitch, grips, bell, offset, 1)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        surfaces, solids = torso_surfaces(scene, graph, (BODY, BRA), arm_groups), dumbbell_points(scene, graph, parts)
        back = Matrix.Rotation(pitch, 3, "X") @ Vector((0, 1, 0))
        near, far = 0.20, -0.04
        for _ in range(9):
            mid = (near + far) / 2
            near, far = (near, mid) if smallest_gap(surfaces, solids, back * mid) > CHEST_GAP else (mid, far)
        reach.append(far)
    offset.y += min(reach)

    info = {}
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=47, hold1_end=53, phase2_end=77)
            joints, pitch, knees = pose_body(rig, rest, dims, setup, frame, phase)
            info[frame] = (knees["L"], hold(rig, joints, pitch, grips, bell, offset, frame)["L"],
                           math.degrees(pitch), phase)
    fit = add_clearance(rig, COACHING["posterFrame"], [(f, info[f][3]) for f in info])
    linearize_keys()
    print(f"ev0137[{gender}] shorts shortfall per round, mm: {fit}", flush=True)
    print(f"ev0137[{gender}] offset={tuple(round(v, 3) for v in offset)} top={info[1]} bottom={info[50]}", flush=True)

    def extra_check(sc, r, frame):
        graph = bpy.context.evaluated_depsgraph_get()
        skin = sc.objects[BODY]
        feet = check_floor_feet(sc, skin, graph)
        solids = dumbbell_points(sc, graph, parts)
        gap = smallest_gap(torso_surfaces(sc, graph, (BODY, SHORTS, BRA), arm_groups), solids)
        tree = BVHTree.FromPolygons(*solids[1], all_triangles=True)
        ev = skin.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        hands = {}
        for side in "LR":
            ids = {g.index for g in skin.vertex_groups if g.name.startswith(("hand.", "finger")) and g.name.endswith(side)}
            deepest, touching = 0.0, 0
            for v in mesh.vertices:
                if sum(g.weight for g in v.groups if g.group in ids) < 0.5:
                    continue
                point = ev.matrix_world @ v.co
                near, normal, _, dist = tree.find_nearest(point)
                deepest = min(deepest, (point - near).dot(normal)) if dist < 0.03 else deepest
                touching += dist < 0.004
            hands[side] = {"minimumSignedDepthMetres": round(deepest, 5), "contactVertices": touching}
        ev.to_mesh_clear()
        elbows = elbow_angles(r)
        depth = r.pose.bones["thigh.L"].head.z - r.pose.bones["shin.L"].head.z
        ok = (0.0 < gap < 0.030 and all(abs(f["minZ"]) < 0.004 and f["within3mm"] > 0 for f in feet.values())
              and all(h["contactVertices"] > 0 and h["minimumSignedDepthMetres"] > -0.005 for h in hands.values())
              and (frame != 50 or depth < -0.01))
        return ok, {"feet": feet, "chestGapM": round(gap, 4), "hands": hands, "elbowDeg": elbows,
                    "hipMinusKneeM": round(depth, 3)}

    cam_z = 0.88 if not female else 0.80
    scale = 2.22 if not female else 2.04
    target = [0.0, 0.0, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                  {"position": [2.75, -3.95, cam_z + 0.62], "target": target, "orthoScale": scale},
                  {"position": [4.6, 0.0, cam_z + 0.12], "target": target, "orthoScale": scale},
                  extra_frame_check=extra_check, quick=quick, gender=gender)
