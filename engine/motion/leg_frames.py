"""Align the kneecap with the bend plane and rotate each foot around its ankle."""
import math

from mathutils import Quaternion, Vector

from arm_frames import frame, perpendicular

TOE_OUT_LIMIT_DEGREES = 35.0


def foot_forward(side, toe_out):
    sign = 1 if side == "L" else -1
    return Vector((sign*math.sin(toe_out), -math.cos(toe_out), 0))


def knee_front(hip, ankle, pole):
    """Unit knee bend direction, perpendicular to the hip-ankle line."""
    direction = perpendicular(Vector(pole)-Vector(hip), Vector(ankle)-Vector(hip))
    if direction.length < 1e-6:
        raise ValueError("Knee pole is collinear with the leg")
    return direction.normalized()


def leg_rotations(rig, segments, side, front, toe_out):
    """World rotations for thigh, shin and foot bones."""
    if abs(math.degrees(toe_out)) > TOE_OUT_LIMIT_DEGREES:
        raise ValueError(f"Toe-out {math.degrees(toe_out):.0f} degrees exceeds the authoring limit")
    bones, result = rig.pose.bones, {}
    rest_front = Vector((0, -1, 0))
    for name in ["thigh", "shin"]:
        rest = bones[f"{name}.{side}"].bone
        start, end = map(Vector, segments[f"{name}.{side}"])
        rest_frame = frame(rest.tail_local-rest.head_local, rest_front)
        result[f"{name}.{side}"] = frame(end-start, front)@rest_frame.transposed()@rest.matrix_local.to_3x3()
    sign = 1 if side == "L" else -1
    foot = bones[f"foot.{side}"].bone
    result[f"foot.{side}"] = Quaternion((0, 0, 1), sign*toe_out).to_matrix()@foot.matrix_local.to_3x3()
    return result


def patella_alignment(rig, side):
    """Cosine between the posed source patella direction and the knee bend (1 = aligned)."""
    thigh, shin = rig.pose.bones[f"thigh.{side}"], rig.pose.bones[f"shin.{side}"]
    rotation = thigh.matrix.to_3x3().normalized()@thigh.bone.matrix_local.to_3x3().inverted()
    axis = (thigh.tail-thigh.head).normalized()
    patella = perpendicular(rotation@Vector((0, -1, 0)), axis).normalized()
    bend = perpendicular(thigh.tail-thigh.head, shin.tail-thigh.head)
    if bend.length < 1e-4:
        return None
    return patella.dot(perpendicular(bend, axis).normalized())
