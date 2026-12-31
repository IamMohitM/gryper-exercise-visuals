"""Cable Crunch."""
import math

import bpy
from engine.paths import coaching
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


from arms_seat import BODY, SHORTS, grip_arm, hands_ok, surface_points
from common import (asymmetric_cycle_wave, check_handle_grip, clear_scene, defer_meshes, eval_bvh, linearize_keys,
                    load_athlete, place_leg, verify_source)
from equipment import studio_materials
from grip import solve_both
from machines_upper import create_cable_station, key_stack
from rope import LINKS, create_rope, key_rope
from spine_curl import blend, pose_curl, split_spine
from cable_machines import place_cable_segment

PULLEY_Y = {"male": -0.72, "female": -0.66}
ROPE_RADIUS = 0.0135
MAT_TOP = 0.020
ARMS = {"upper_arm", "forearm", "forearm_twist"}
LEGS = {"thigh", "shin"}
# Forward pitch in degrees: pelvis, lower spine, middle spine, ribcage, head.
LEAN = (38.0, 41.0, 44.0, 47.0, 56.0)
CURLED = (36.0, 54.0, 90.0, 118.0, 134.0)
SPINE_CUTS = (0.20, 0.48)  # bend points as a share of hip-to-neck height: waist and mid-back
HIPS_BACK = 16.0  # thigh angle behind vertical, degrees
# Hands in the head's own frame (out, forward, up) from the base of the neck, metres at male size.
HANDS = ((0.115, 0.205, 0.235), (0.118, 0.165, 0.175))
ELBOWS = ((0.10, 1.0, -0.25), (0.05, 1.0, -0.10))  # which way the elbows point, in the ribcage's frame
WRIST_COCK = (18.0, 0.0)  # thumb-side wrist bend that keeps the fists in line with the rope

COACHING = coaching(__file__)
CYCLE_FRAMES = COACHING["frames"]
FPS = COACHING["tempo"]["fps"]


def pose_legs(rig, rest, dims, joints, knee, frame):
    """Knees on the mat, shins along the floor, tops of the feet down."""
    for side, sign in (("L", 1.0), ("R", -1.0)):
        k = Vector((sign * knee.x, knee.y, knee.z))
        shin = rig.data.bones[f"shin.{side}"].length
        rise = math.radians(4.0)
        ankle = k + Vector((0, math.cos(rise), math.sin(rise))) * shin
        turn = Matrix.Rotation(math.radians(90.0 + 58.0), 3, "X")
        bone = rig.data.bones[f"foot.{side}"]
        origin = ankle + turn @ (bone.head_local - rest[f"ankle.{side}"])
        place_leg(rig, side, joints[f"hip.{side}"], ankle, k + Vector((0, -0.6, -0.2)), origin,
                  turn @ bone.matrix_local.to_3x3(), frame)


def hip_from_knee(rest, dims, knee, back_deg=HIPS_BACK):
    side = rest["hip.L"] - rest["hip"]
    reach = math.sqrt(dims["thighLen"] ** 2 - (knee.x - side.x) ** 2)
    tilt = math.radians(back_deg)
    top = Vector((side.x, knee.y + reach * math.sin(tilt), knee.z + reach * math.cos(tilt)))
    return Vector((0, top.y - side.y, top.z - side.z))


def pose_arms(rig, joints, grips, pose, dims, phase, frame):
    """Hands stay beside the forehead, thumb side towards the cable; elbows point at the knees."""
    head = Matrix.Rotation(pose[4], 3, "X")
    ribs = Matrix.Rotation(pose[3], 3, "X")
    s = dims["torsoH"] / 0.5979

    def mix(pair, sign):
        x, y, z = (u * (1 - phase) + v * phase for u, v in zip(*pair))
        return Vector((sign * x, -y, z))

    centres, axes, metrics = {}, {}, {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        shoulder = joints[f"shoulder.{side}"]
        centre = joints["neck"] + head @ (mix(HANDS, sign) * s)
        pole = shoulder + ribs @ mix(ELBOWS, sign)
        cock = WRIST_COCK[0] * (1 - phase) + WRIST_COCK[1] * phase
        m = grip_arm(rig, side, grips[side], shoulder, centre, None, pole, head @ Vector((-sign, 0.0, 0.0)), frame,
                     free_handle=True, cock_deg=cock)
        centres[side], axes[side], metrics[side] = centre, m["thumbAxis"], m
    return centres, axes, metrics


def limb_tree(body, graph, parts):
    """Surface of the evaluated body limited to faces that mostly follow the named bones."""
    keep = {g.index for g in body.vertex_groups if g.name.rsplit(".", 1)[0] in parts}
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        inside = {v.index for v in mesh.vertices if sum(g.weight for g in v.groups if g.group in keep) > 0.6}
        faces = [tuple(p.vertices) for p in mesh.polygons if inside.issuperset(p.vertices)]
        return BVHTree.FromPolygons([ev.matrix_world @ v.co for v in mesh.vertices], faces)
    finally:
        ev.to_mesh_clear()


def build(out_dir, gender="male", quick=False):
    clear_scene()
    rig, rest, body, _, dims = load_athlete(gender)
    scene = bpy.context.scene
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, CYCLE_FRAMES

    female = dims["isFemale"]
    mats = studio_materials()
    graph = bpy.context.evaluated_depsgraph_get
    grips = solve_both(rig, body, graph(), {"handleRadiusMetres": ROPE_RADIUS, "contactGapMetres": 0.0005})
    joints_rest = split_spine(rig, rest, cuts=SPINE_CUTS, half=0.15)

    knee = Vector((0.125 * dims["hipHalf"] / 0.1142, 0.0, MAT_TOP + 0.06))
    lean = blend(LEAN, CURLED, 0.0)
    for _ in range(3):  # rest the knees and shins on the mat
        hip = hip_from_knee(rest, dims, knee)
        j = pose_curl(rig, rest, joints_rest, hip, lean[0], lean[1:4], lean[4], 1)
        pose_legs(rig, rest, dims, j, knee, 1)
        bpy.context.view_layer.update()
        low = min(p.z for p in surface_points(scene, graph(), names=(BODY,),
                                              groups={"shin.L", "shin.R", "foot.L", "foot.R"}))
        knee.z += MAT_TOP + 0.001 - low
    hip = hip_from_knee(rest, dims, knee)

    pulley_z = 1.86 if not female else 1.72
    eq = create_cable_station(pulley_y=PULLEY_Y[gender], pulley_z=pulley_z, mats=mats,
                              floor_mat=(0.0, 0.16, 0.56, 0.98))
    rope = create_rope(mats, radius=ROPE_RADIUS)
    rope_len = 0.430 if not female else 0.400

    log = {}
    with defer_meshes():
        for frame in range(1, CYCLE_FRAMES + 2):
            scene.frame_set(frame)
            phase = asymmetric_cycle_wave(frame, CYCLE_FRAMES, phase1_end=24, hold1_end=30, phase2_end=78)
            pose = blend(LEAN, CURLED, phase)
            j = pose_curl(rig, rest, joints_rest, hip, pose[0], pose[1:4], pose[4], frame,
                          protraction=0.030 + 0.030 * phase, elevation=0.10)
            pose_legs(rig, rest, dims, j, knee, frame)
            centres, axes, m = pose_arms(rig, j, grips, pose, dims, phase, frame)
            top = key_rope(rope, frame, centres, axes, eq["pulley"], rope_len)
            place_cable_segment(eq["cable"], eq["pulley"] + Vector((0, 0.052, 0)), top, frame)
            if frame == 1:
                start = (eq["pulley"] - top).length
            key_stack(eq, (eq["pulley"] - top).length - start, frame)
            log[frame] = m["L"]
    linearize_keys()
    print(f"ev0079[{gender}] hip={tuple(round(c, 3) for c in hip)} elbow={log[1]['elbowDeg']}->{log[27]['elbowDeg']} "
          f"maxWrist={max(v['wristDevDeg'] for v in log.values())}", flush=True)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    hip_joint = rig.pose.bones["thigh.L"].head.copy()
    rope_names = [f"Rope link.{s}.{i}" for s in "LR" for i in range(2, LINKS)] + ["Rope hook ring", "Cable cable"]

    def extra_check(sc, r, frame):
        g = bpy.context.evaluated_depsgraph_get()
        b = sc.objects[BODY]
        hands, hits = check_handle_grip(sc, r, b, grips, {s: sc.objects[f"Rope grip.{s}"] for s in "LR"},
                                        [sc.objects[n] for n in rope_names], g)
        hair = eval_bvh(sc.objects["attachment.hair.sculpted"], g)[0]
        hair_hits = sum(len(eval_bvh(sc.objects[n], g)[0].overlap(hair)) for n in rope_names)
        pts = surface_points(sc, g, names=(BODY,), groups={"shin.L", "shin.R", "foot.L", "foot.R"})
        floor = min(p.z for p in pts) - MAT_TOP
        bones = r.pose.bones
        curl = math.degrees(bones["spine"].vector.angle(bones["spine_low"].vector))
        reach = (bones["forearm.L"].head - bones["shin.L"].head).yz.length
        hip_drift = (bones["thigh.L"].head - hip_joint).length
        low = min(min((sc.objects[n].matrix_world @ Vector(c)).z for c in sc.objects[n].bound_box)
                  for n in ("Rope knob.L", "Rope knob.R", "attachment.hair.sculpted"))
        arms, legs = (limb_tree(b, g, parts) for parts in (ARMS, LEGS))
        arm_leg = len(arms.overlap(legs)) + len(arms.overlap(eval_bvh(sc.objects[SHORTS], g)[0]))
        rng = curl >= 58.0 and reach <= 0.27 if 24 <= frame <= 30 else True
        ok = (hands_ok(hands, hits) and hair_hits == 0 and -0.004 <= floor <= 0.004 and rng
              and hip_drift < 0.012 and low > MAT_TOP + 0.01 and arm_leg == 0)
        return ok, {"handles": hands, "rope": hits, "hairPairs": hair_hits, "matGapM": round(floor, 4),
                    "spineCurlDeg": round(curl, 1), "elbowToKneeM": round(reach, 3), "hipDriftM": round(hip_drift, 4),
                    "headAndRopeAboveFloorM": round(low, 3), "armLegPairs": arm_leg}

    cam_z = 0.94 if not female else 0.88
    ortho = 2.45 if not female else 2.28
    target = [0.0, -0.20, cam_z]
    verify_source(scene, rig, out_dir, COACHING,
                      {"position": [4.55, -2.35, cam_z + 0.50], "target": target, "orthoScale": ortho},
                      {"position": [4.6, -0.20, cam_z + 0.10], "target": target, "orthoScale": ortho},
                      extra_frame_check=extra_check, quick=quick, gender=gender)
