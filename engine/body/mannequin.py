"""Geometry, two-bone inverse kinematics and pose keyframes."""
import math

import bpy
from mathutils import Matrix, Vector


def material(name, spec):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = spec["baseColor"]
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    for field, key in [("Base Color", "baseColor"), ("Metallic", "metallic"),
                       ("Roughness", "roughness")]:
        bsdf.inputs[field].default_value = spec[key]
    return mat


def tube(name, points, radius, mat):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY")
    spline.points.add(len(points)-1)
    for point, position in zip(spline.points, points):
        point.co = (*position, 1)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def bone_segments(joints):
    result = {"root": (Vector((0, 0, 0)), Vector((0, 0, .1))),
              "spine": (joints["hip"], joints["neck"]),
              "pelvis": (joints["hip"], joints["hip"]+Vector((0, 0, .12))),
              "head": (joints["neck"], joints["neck"]+Vector((0, 0, .22)))}
    for side in ["L", "R"]:
        for bone, a, b in [("thigh", "hip", "knee"), ("shin", "knee", "ankle"),
                           ("upper_arm", "shoulder", "elbow"),
                           ("forearm", "elbow", "wrist")]:
            result[f"{bone}.{side}"] = (joints[f"{a}.{side}"], joints[f"{b}.{side}"])
        wrist = joints[f"wrist.{side}"]
        result[f"hand.{side}"] = (wrist, wrist+Vector((0, 0, -.14)))
    return result


def create(appearance):
    from human_model import create as create_human
    return create_human(appearance)


def two_bone(start, end, upper, lower, pole):
    """Analytical IK; never silently stretches bones to reach an invalid target."""
    start, end, pole = Vector(start), Vector(end), Vector(pole)
    delta = end-start
    distance = delta.length
    if distance > upper+lower+1e-6 or distance < abs(upper-lower)+1e-6:
        raise ValueError(f"Unreachable IK target: {distance:.5f}, lengths {upper:.5f}+{lower:.5f}")
    axis = delta.normalized()
    projection = (upper*upper-lower*lower+distance*distance)/(2*distance)
    height = math.sqrt(max(0, upper*upper-projection*projection))
    perpendicular = (pole-start)-axis*(pole-start).dot(axis)
    if perpendicular.length < 1e-6:
        raise ValueError("IK pole is collinear")
    return start+axis*projection+perpendicular.normalized()*height


def key(bone, frame):
    for field in ["location", "rotation_quaternion", "scale"]:
        bone.keyframe_insert(data_path=field, frame=frame)


def place(rig, name, head, rotation, length, frame):
    bone = rig.pose.bones[name]
    bone.rotation_mode = "QUATERNION"
    scale = 1 if name.startswith(("hand.", "foot.")) else length/bone.bone.length
    bone.matrix = Matrix.LocRotScale(Vector(head), rotation.to_quaternion(), Vector((1, scale, 1)))
    key(bone, frame)
    if rig.get("hipFlexPsd") and name in ("pelvis", "thigh.L", "thigh.R"):
        from hip_flex_psd import sync_hip_flex_psd_keys
        sync_hip_flex_psd_keys(rig, frame=frame)
