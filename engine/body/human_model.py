"""Assemble the CC0 mesh, facial features, garments, hair and armature."""
import json
from engine.paths import ROOT

import bpy
from mathutils import Vector


from human_data import load
from mannequin import bone_segments, material
from arm_frames import store_rest


def mapped_bone(name, upper_arm_split=False):
    side = name[-2:] if name.endswith((".L", ".R")) else ""
    if name.startswith("upperarm"):
        if upper_arm_split and name.startswith("upperarm01"):
            return "upper_arm.prox"+side
        return "upper_arm"+side
    if name.startswith("lowerarm02"):
        return "forearm_twist"+side
    if name.startswith("lowerarm"):
        return "forearm"+side
    if name.startswith("upperleg"):
        return "thigh"+side
    if name.startswith("lowerleg"):
        return "shin"+side
    if name.startswith(("toe", "foot")):
        return "foot"+side
    if name.startswith("finger"):
        return name
    if name.startswith(("clavicle.", "shoulder01.")):
        return name
    if name.startswith(("wrist", "metacarpal")):
        return "hand"+side
    if name.startswith("pelvis") or name == "root":
        return "pelvis"
    if name.startswith(("spine", "breast", "shoulder", "clavicle")):
        return "spine"
    return "head"


def mesh_object(name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for face in mesh.polygons:
        face.use_smooth = True
    return obj


def source_joints(native):
    joints = {"hip": (Vector(native["upperleg01.L"][0])+Vector(native["upperleg01.R"][0]))/2,
              "neck": Vector(native["neck01"][0])}
    for side in ["L", "R"]:
        for joint, bone in [("hip", "upperleg01"), ("knee", "lowerleg01"),
                            ("ankle", "foot"), ("shoulder", "upperarm01"),
                            ("elbow", "lowerarm01"), ("wrist", "wrist")]:
            joints[f"{joint}.{side}"] = Vector(native[f"{bone}.{side}"][0])
    return joints


def make_rig(joints, native, rig_features=None):
    rig_features = rig_features or {}
    bpy.ops.object.armature_add()
    rig = bpy.context.object
    rig.name = "EV_Humanoid_v5"
    # Explicit knee and foot frames, a hinge-following
    # pelvis and an optional solved wrapped grip (opt-in per motion definition).
    rig["contract"] = "ev-humanoid-v5"
    rig["grip"] = 0.0
    bpy.ops.object.mode_set(mode="EDIT")
    rig.data.edit_bones.remove(rig.data.edit_bones[0])
    segments = bone_segments(joints)
    from shoulders import source
    shoulder_source = source(native)
    segments.update({name: tuple(Vector(v) for v in ends) for name, ends in shoulder_source.items()})
    rig['sourceShoulders'] = json.dumps(shoulder_source)
    for side in ["L", "R"]:
        segments[f"foot.{side}"] = tuple(Vector(v) for v in native[f"foot.{side}"])
        segments[f"hand.{side}"] = tuple(Vector(v) for v in native[f"wrist.{side}"])
        segments[f"forearm_twist.{side}"] = tuple(Vector(v) for v in native[f"lowerarm02.{side}"])
        if rig_features.get("upperArmTwistSplit"):
            segments[f"upper_arm.prox.{side}"] = segments[f"upper_arm.{side}"]
    segments.update({name: tuple(Vector(v) for v in endpoints)
                     for name, endpoints in native.items() if name.startswith("finger")})
    palm_normals = {}
    for side in ["L", "R"]:
        wrist = Vector(native[f"wrist.{side}"][0])
        index = Vector(native[f"finger2-1.{side}"][0])-wrist
        pinky = Vector(native[f"finger5-1.{side}"][0])-wrist
        normal = index.cross(pinky).normalized()
        # In this source A-pose the palm side faces downward, not global front.
        if normal.z > 0:
            normal.negate()
        palm_normals[side] = normal
    for name, (head, tail) in segments.items():
        bone = rig.data.edit_bones.new(name)
        bone.head, bone.tail = head, tail
        if name != "root":
            bone.parent = rig.data.edit_bones["root"]
        if name.startswith(("finger", "hand.")):
            bone.align_roll(palm_normals[name[-1]])
    for name in segments:
        if name.startswith("upper_arm.prox."):
            rig.data.edit_bones[name].parent = rig.data.edit_bones[f"shoulder01.{name[-1]}"]
        if name.startswith("finger"):
            digit, rest = name.split("-")
            phalanx, side = rest.split(".")
            parent = f"hand.{side}" if phalanx == "1" else f"{digit}-{int(phalanx)-1}.{side}"
            rig.data.edit_bones[name].parent = rig.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    store_rest(rig, native)
    rig.show_in_front = True
    bpy.ops.object.select_all(action="DESELECT")
    return rig


def make_body(vertices, faces, native_weights, rig, mat, neck, appearance, native=None):
    upper_arm_split = bool(appearance.get("rigFeatures", {}).get("upperArmTwistSplit"))
    indices = sorted({index for face in faces for index in face})
    lookup = {old: new for new, old in enumerate(indices)}
    body = mesh_object("body.surface.continuous-candidate", [vertices[i] for i in indices],
                       [tuple(lookup[i] for i in face) for face in faces], mat)
    weights = {i: {} for i in indices}
    for name, pairs in native_weights.items():
        target = mapped_bone(name, upper_arm_split=upper_arm_split)
        for index, weight in pairs:
            if index in weights:
                weights[index][target] = weights[index].get(target, 0)+weight
    groups = {name: body.vertex_groups.new(name=name) for name in rig.pose.bones.keys()}
    for old, new in lookup.items():
        total = sum(weights[old].values())
        if not total:
            raise ValueError(f"Unweighted body vertex {old}")
        for name, weight in weights[old].items():
            groups[name].add([new], weight/total, "REPLACE")
    deform = body.modifiers.new("CC0 weights on semantic rig", "ARMATURE")
    deform.object, deform.use_deform_preserve_volume = rig, True
    smooth = body.modifiers.new("Subdivision surface", "SUBSURF")
    smooth.levels = smooth.render_levels = 2
    manifest_name = appearance["bodySource"].get("manifest", "engine/data/makehuman-source-v2.json")
    body["source"] = f"{manifest_name}; core CC0 mesh and weights; original retargeting"
    shape = appearance.get("headShape", {})
    from head_features import refine_head_subtle_features
    refine_head_subtle_features(body, native, shape)
    return body


def create(appearance):
    vertices, faces, native, weights = load(ROOT, appearance)
    silver = material("body.surface", appearance["bodyMaterial"])
    shorts_mat = material("clothing.shorts", appearance["clothingMaterial"])
    dark = material("equipment.graphite", {"baseColor": [.025, .032, .038, 1],
                                           "metallic": .7, "roughness": .28})
    joints = source_joints(native)
    rig = make_rig(joints, native, rig_features=appearance.get("rigFeatures"))
    if "gripFit" in appearance:
        rig["gripAppearance"] = json.dumps(appearance["gripFit"])
    body = make_body(vertices, faces, weights, rig, silver, joints["neck"], appearance, native=native)
    if appearance.get("sculpt", {}).get("anatomyProfile"):
        from mannequin_sculpt import apply_anatomy_sculpt
        apply_anatomy_sculpt(body, rig, native, appearance["sculpt"])
    from shoulder_rig import apply_skinning
    apply_skinning(body, rig, appearance["bodyRig"], ROOT)

    clothing_cfg = appearance["clothing"]
    from clothing import make_athletic_shorts
    shorts_obj = make_athletic_shorts(body, rig, joints, clothing_cfg.get("shorts", {}), shorts_mat)
    if clothing_cfg.get("sportsBra"):
        from racerback import fitted_racerback
        bra_mat_spec = appearance.get("sportsBraMaterial", appearance["clothingMaterial"])
        bra_mat = material("clothing.sports_bra", bra_mat_spec)
        fitted_racerback(body, rig, joints, native, clothing_cfg["sportsBra"], bra_mat)
    # Smoothing the hip weights also changes the resting contour. Keep it exercise-specific.
    if appearance.get("hipCorrectives", True):
        from hip_flex_psd import apply_hip_flex_psd
        apply_hip_flex_psd(body, rig, shorts_obj)
    if appearance.get("sculpt", {}).get("anatomyProfile"):
        from mannequin_sculpt import apply_highres_anatomy_relief
        apply_highres_anatomy_relief(body, rig, appearance["sculpt"])
    if appearance.get("hair"):
        from hair_styles import build_hair
        hair_mat_spec = appearance.get("hairMaterial", appearance["clothingMaterial"])
        hair_mat = material("attachment.hair", hair_mat_spec)
        build_hair(body, rig, native, appearance["hair"], hair_mat)
    socket = bpy.data.objects.new("attachment.head", None)
    bpy.context.collection.objects.link(socket)
    socket.parent, socket.parent_type, socket.parent_bone = rig, "BONE", "head"
    socket.location = (0, .06, 0)
    return rig, joints, dark
