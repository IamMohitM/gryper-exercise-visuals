"""Shared posing, grip and surface checks for the exercise builders."""
from engine.paths import ROOT
from contextlib import contextmanager
import json
import math

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


from arm_frames import arm_rotations
from contact_checks import ARM_CONTACT_TOLERANCE_METRES, HANDLE_CONTACT_BAND_METRES, inspect_contacts
from grip import finger_rotations, solve_both
from leg_frames import knee_front, leg_rotations
from mannequin import create, place, two_bone

from shoulders import stored as stored_shoulders, targets as shoulder_targets


PROFILES = {
    "male": "engine/data/appearance-male.json",
    "female": "engine/data/appearance-female.json",
}


def smooth_ease(t):
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def smoothstep(x, lo, hi):
    t = max(0.0, min(1.0, (x - lo) / max(hi - lo, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def asymmetric_cycle_wave(frame, total_frames, phase1_end, hold1_end, phase2_end=None):
    """Smooth asymmetric 0 -> 1 -> 1 -> 0 -> 0 periodic curve with exact loop closure."""
    closing = total_frames + 1
    p2_end = closing if phase2_end is None else phase2_end
    if frame <= 1 or frame >= p2_end:
        return 0.0
    if frame <= phase1_end:
        return smooth_ease((frame - 1) / (phase1_end - 1))
    if frame <= hold1_end:
        return 1.0
    return 1.0 - smooth_ease((frame - hold1_end) / (p2_end - hold1_end))


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials, bpy.data.actions, bpy.data.node_groups):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def measure_rig_dims(rig, rest, gender):
    b = rig.data.bones
    sh_half = 0.5 * (rest["shoulder.L"].x - rest["shoulder.R"].x)
    hip_half = 0.5 * (rest["hip.L"].x - rest["hip.R"].x)
    thigh_len = b["thigh.L"].length
    shin_len = b["shin.L"].length
    ua_len = b["upper_arm.L"].length
    fa_len = b["forearm.L"].length
    return {
        "gender": gender,
        "isFemale": gender == "female",
        "shHalf": sh_half,
        "hipHalf": hip_half,
        "thighLen": thigh_len,
        "shinLen": shin_len,
        "legLen": thigh_len + shin_len,
        "uaLen": ua_len,
        "faLen": fa_len,
        "armLen": ua_len + fa_len,
        "torsoH": rest["neck"].z - rest["hip"].z,
        "hipZ": rest["hip"].z,
        "hipY": rest["hip"].y,
        "ankleZ": rest["ankle.L"].z,
        "ankleY": rest["ankle.L"].y,
        "legScale": (thigh_len + shin_len) / 0.9026,
        "armScale": (ua_len + fa_len) / 0.5493,
        "shScale": sh_half / 0.2006,
    }


def load_athlete(gender="male", *, hip_correctives=True):
    if gender not in PROFILES:
        raise ValueError(f"Unsupported gender: {gender}")
    profile_path = ROOT / PROFILES[gender]
    profile = json.loads(profile_path.read_text())
    profile["hipCorrectives"] = hip_correctives
    rig, rest, dark = create(profile)
    body = bpy.data.objects["body.surface.continuous-candidate"]
    dims = measure_rig_dims(rig, rest, gender)
    return rig, rest, body, dark, dims


@contextmanager


def defer_meshes():
    """Temporarily hide mesh objects during keyframing so Blender skips modifier eval on each bone place()."""
    hidden = []
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and not obj.hide_viewport:
            obj.hide_viewport = True
            hidden.append(obj)
    try:
        yield
    finally:
        for obj in hidden:
            obj.hide_viewport = False
        bpy.context.view_layer.update()


def pose_torso(rig, rest, hip, pitch, frame, head_pitch=None, protraction=0.0, elevation=0.0):
    """Pose root -> pelvis -> spine -> head -> clavicle -> shoulder01 in parent-to-child order."""
    rot_x = Matrix.Rotation(pitch, 3, "X")
    head_rot = Matrix.Rotation(pitch if head_pitch is None else head_pitch, 3, "X")
    joints = {k: hip + rot_x @ (p - rest["hip"]) for k, p in rest.items()}
    sh_segs, shoulders, sh_rots = shoulder_targets(
        stored_shoulders(rig), rest["hip"], hip, pitch, protraction, elevation=elevation
    )
    joints.update(shoulders)

    place(rig, "root", Vector((0, 0, 0)), Matrix.Identity(3), rig.data.bones["root"].length, frame)
    bpy.context.view_layer.update()
    for name, h, rot in (
        ("pelvis", joints["hip"], rot_x),
        ("spine", joints["hip"], rot_x),
        ("head", joints["neck"], head_rot),
    ):
        b = rig.data.bones[name]
        place(rig, name, h, rot @ b.matrix_local.to_3x3(), b.length, frame)
        bpy.context.view_layer.update()
    for part in ("clavicle", "shoulder01"):
        for side in ("L", "R"):
            name = f"{part}.{side}"
            h, t = sh_segs[name]
            place(rig, name, h, sh_rots[name] @ rig.data.bones[name].matrix_local.to_3x3(), (t - h).length, frame)
        bpy.context.view_layer.update()
    return joints


def linearize_keys():
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for kp in curve.keyframe_points:
                            kp.interpolation = "LINEAR"


def foot_sole_rest(body, side):
    names = {g.index: g.name for g in body.vertex_groups}
    pts = [v.co.copy() for v in body.data.vertices
           if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
    low = min(p.z for p in pts)
    base = [p for p in pts if p.z < low + 0.008]
    anchor = sum(base, Vector()) / len(base)
    anchor.z = low
    return anchor


def foot_toe_rest(body, side):
    names = {g.index: g.name for g in body.vertex_groups}
    pts = [v.co.copy() for v in body.data.vertices
           if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
    front = min(p.y for p in pts)
    tip = [p for p in pts if p.y < front + 0.025]
    anchor = sum(tip, Vector()) / len(tip)
    anchor.z = min(p.z for p in tip)
    return anchor


def sync_arm_proximal(rig, side, frame):
    if f"upper_arm.prox.{side}" in rig.pose.bones:
        from shoulder_rig import sync_proximal_upper_arm
        sync_proximal_upper_arm(rig, side, frame=frame)
        bpy.context.view_layer.update()


def place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, hand_rotation, grip_sol, frame):
    segments = {f"upper_arm.{side}": (shoulder, elbow), f"forearm.{side}": (elbow, wrist)}
    rotations, twist, report = arm_rotations(rig, segments, side, palm, hand_rotation=hand_rotation)
    for part, start, end in (
        ("upper_arm", shoulder, elbow),
        ("forearm", elbow, wrist),
        ("forearm_twist", twist, wrist),
        ("hand", wrist, wrist),
    ):
        name = f"{part}.{side}"
        place(rig, name, start, rotations[name], (end - start).length, frame)
        bpy.context.view_layer.update()
    sync_arm_proximal(rig, side, frame)
    if grip_sol is not None:
        hand_mat = rig.pose.bones[f"hand.{side}"].matrix.copy()
        digits = finger_rotations(rig, side, grip_sol, hand_mat)
        for phalanx in "123":
            for name, (head, rot) in digits.items():
                if name[8] == phalanx:
                    place(rig, name, head, rot, rig.data.bones[name].length, frame)
            bpy.context.view_layer.update()
    return report


def curl_relaxed_fingers(rig, side, curl_deg, frame):
    curl = math.radians(curl_deg)
    for digit in (2, 3, 4, 5):
        for p, mult in ((1, 0.75), (2, 1.0), (3, 0.65)):
            pb = rig.pose.bones[f"finger{digit}-{p}.{side}"]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Matrix.Rotation(curl * mult, 3, "X").to_quaternion()
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    for p, ang in ((1, 0.15), (2, 0.35), (3, 0.30)):
        pb = rig.pose.bones[f"finger1-{p}.{side}"]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Matrix.Rotation(curl * ang, 3, "X").to_quaternion()
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    bpy.context.view_layer.update()


def place_leg(rig, side, hip, ankle, pole, foot_origin, foot_rot, frame, toe_out=0.0):
    th_name, sh_name, ft_name = f"thigh.{side}", f"shin.{side}", f"foot.{side}"
    upper, lower = rig.data.bones[th_name].length, rig.data.bones[sh_name].length
    knee = two_bone(hip, ankle, upper, lower, pole)
    segments = {th_name: (hip, knee), sh_name: (knee, ankle)}
    rots = leg_rotations(rig, segments, side, knee_front(hip, ankle, pole), toe_out)
    for name, (h, t) in segments.items():
        place(rig, name, h, rots[name], (t - h).length, frame)
        bpy.context.view_layer.update()
    ft_len = rig.data.bones[ft_name].length
    place(rig, ft_name, foot_origin, rots[ft_name] if foot_rot is None else foot_rot, ft_len, frame)
    bpy.context.view_layer.update()
    return knee


def standing_hip_z(rest, stance_width, factor=0.996):
    lows = [0.0]
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hip = rest[f"hip.{side}"]
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x = sign * stance_width / 2.0
        length = (hip - rest[f"knee.{side}"]).length + (rest[f"knee.{side}"] - rest[f"ankle.{side}"]).length
        horiz = (hip.x - ankle.x) ** 2 + (hip.y - ankle.y) ** 2
        lows.append(ankle.z + math.sqrt((length * factor) ** 2 - horiz) - hip.z)
    return rest["hip"].z + min(lows)


def check_floor_feet(scene, body, graph):
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    names = {g.index: g.name for g in body.vertex_groups}
    res = {}
    try:
        for side in "LR":
            zs = [(ev.matrix_world @ v.co).z for v in mesh.vertices
                  if any(names[g.group] == f"foot.{side}" and g.weight > 0.5 for g in v.groups)]
            res[side] = {"minZ": round(min(zs), 5), "within3mm": sum(abs(z) < 0.003 for z in zs)}
    finally:
        ev.to_mesh_clear()
    return res


def eval_bvh(obj, graph, exclude_groups=None):
    ev = obj.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    mesh.calc_loop_triangles()
    verts = [ev.matrix_world @ v.co for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    excluded = set()
    if exclude_groups:
        for i, tri in enumerate(tris):
            for vi in tri:
                if any(g.group in exclude_groups and g.weight > 0.35 for g in mesh.vertices[vi].groups):
                    excluded.add(i)
                    break
    ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, tris, all_triangles=True), excluded


def check_handle_grip(scene, rig, body, grips, handle_objs, extra_equip_objs=None, graph=None):
    graph = graph or bpy.context.evaluated_depsgraph_get()
    hand_groups = {
        s: {g.index for g in body.vertex_groups if g.name.startswith(("hand.", "finger")) and g.name.endswith(f".{s}")}
        for s in "LR"
    }
    distal_groups = {
        s: {g.index for g in body.vertex_groups if g.name.startswith("finger") and g.name.endswith(f"-3.{s}")}
        for s in "LR"
    }
    ev = body.evaluated_get(graph)
    mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        hand_res = {}
        hand_verts = {
            s: [v for v in mesh.vertices if sum(g.weight for g in v.groups if g.group in hand_groups[s]) >= 0.5]
            for s in "LR"
        }
        for side, sol in grips.items():
            h_obj = handle_objs[side]
            h_tree, _ = eval_bvh(h_obj, graph)
            centre = rig.matrix_world @ rig.pose.bones[f"hand.{side}"].matrix @ sol["centre"]
            _, _, _, dist_c = h_tree.find_nearest(centre)
            deepest, distal = 0.0, 0
            d_grp = distal_groups[side]
            for v in hand_verts[side]:
                pt = ev.matrix_world @ v.co
                near, norm, _, dist = h_tree.find_nearest(pt)
                deepest = min(deepest, (pt - near).dot(norm))
                if dist < HANDLE_CONTACT_BAND_METRES:
                    distal += any(g.group in d_grp and g.weight > 0.5 for g in v.groups)
            hand_res[side] = {
                "minimumSignedDepthMetres": round(deepest, 5),
                "distalContactVertices": distal,
                "handleSurfaceDistanceMetres": round(dist_c, 5),
            }
    finally:
        ev.to_mesh_clear()

    extra_hits = {}
    if extra_equip_objs:
        skin_tree, _ = eval_bvh(body, graph)
        shorts = scene.objects.get("clothing.shorts.fitted")
        bra = scene.objects.get("clothing.sports_bra.fitted")
        shorts_tree = eval_bvh(shorts, graph)[0] if shorts else None
        bra_tree = eval_bvh(bra, graph)[0] if bra else None
        for obj in extra_equip_objs:
            t, _ = eval_bvh(obj, graph)
            extra_hits[obj.name] = {
                "skinPairs": len(t.overlap(skin_tree)),
                "shortsPairs": len(t.overlap(shorts_tree)) if shorts_tree else 0,
                "braPairs": len(t.overlap(bra_tree)) if bra_tree else 0,
            }
    return hand_res, extra_hits


from verify import verify_source
