"""Align the elbow with its bend plane and distribute forearm rotation along the arm."""
import math

from mathutils import Matrix, Quaternion, Vector

TWIST_SHARE = .55
PRONATION_LIMITS_DEGREES = (0.0, 170.0)


def side_sign(side):
    return 1 if side == "L" else -1


def perpendicular(vector, axis):
    axis = axis.normalized()
    return vector-axis*vector.dot(axis)


def rest_olecranon(native, side):
    """Unit posterior elbow direction from the source rotation plane."""
    proximal = Vector(native[f"upperarm02.{side}"][0])
    elbow = Vector(native[f"lowerarm01.{side}"][0])
    distal = Vector(native[f"lowerarm01.{side}"][1])
    offset = perpendicular(elbow-proximal, distal-proximal)
    if offset.length < .005:
        raise ValueError("Source elbow is too straight to define its hinge plane")
    return offset.normalized()


def frame(direction, up):
    """Orthonormal basis: Y along the bone, Z toward `up` (made perpendicular)."""
    y = direction.normalized()
    z = perpendicular(up, y)
    if z.length < 1e-6:
        raise ValueError("Arm orientation reference is parallel to the bone")
    z.normalize()
    return Matrix((y.cross(z), y, z)).transposed()


def bend_direction(shoulder, elbow, wrist):
    """Direction the elbow is displaced from the shoulder-wrist line."""
    offset = perpendicular(elbow-shoulder, wrist-shoulder)
    if offset.length < 1e-4:
        raise ValueError("Arm is fully straight; elbow bend direction undefined")
    return offset.normalized()


def medial(axis, olecranon, side):
    """Medial (thumb-to-little-finger opposite) side of a forearm frame."""
    return (olecranon.cross(axis) if side == "L" else axis.cross(olecranon)).normalized()


def pronation_degrees(axis, olecranon, palm, side):
    """0 = fully supinated (palm opposite olecranon), 90 = neutral, 180 = prone."""
    o = perpendicular(olecranon, axis).normalized()
    p = perpendicular(palm, axis)
    if p.length < 1e-6:
        raise ValueError("Palm normal is parallel to the forearm")
    p.normalize()
    m = medial(axis, o, side)
    return math.degrees(math.atan2(p.dot(m), p.dot(-o))) % 360


def anatomical_pole(shoulder, wrist, side, posterior, internal_rotation):
    """IK pole that puts the olecranon posterior to the arm's swing plane.

    `posterior` is the body's backward/up reference for this pose; positive
    `internal_rotation` (radians) turns the olecranon laterally, as real
    humeral internal rotation does with an overhand grip.
    """
    arm = (wrist-shoulder).normalized()
    back = perpendicular(posterior, arm).normalized()
    lateral = perpendicular(Vector((side_sign(side), 0, 0)), arm)
    lateral = perpendicular(lateral, back).normalized()
    direction = back*math.cos(internal_rotation)+lateral*math.sin(internal_rotation)
    return shoulder+(wrist-shoulder)*.5+direction*.5


def store_rest(rig, native):
    for side in ["L", "R"]:
        rig[f"olecranonRest.{side}"] = list(rest_olecranon(native, side))


def arm_rotations(rig, segments, side, palm_normal, hand_axis=None, hand_rotation=None):
    """World rotations for upper arm, forearm, distal twist and hand bones."""
    bones = rig.pose.bones
    rest_o = Vector(rig[f"olecranonRest.{side}"])
    shoulder, elbow = map(Vector, segments[f"upper_arm.{side}"])
    wrist = Vector(segments[f"forearm.{side}"][1])
    bend = bend_direction(shoulder, elbow, wrist)
    result = {}
    for name, start, end in [("upper_arm", shoulder, elbow), ("forearm", elbow, wrist)]:
        rest = bones[f"{name}.{side}"].bone
        rest_frame = frame(rest.tail_local-rest.head_local, rest_o)
        posed = frame(end-start, bend)
        result[f"{name}.{side}"] = posed@rest_frame.transposed()@rest.matrix_local.to_3x3()
    forearm_rest = bones[f"forearm.{side}"].bone
    rest_axis = forearm_rest.tail_local-forearm_rest.head_local
    hand_rest = bones[f"hand.{side}"].bone
    rest_palm = hand_rest.matrix_local.to_3x3().col[2]
    axis = (wrist-elbow).normalized()
    rest_pronation = pronation_degrees(rest_axis, rest_o, rest_palm, side)
    if palm_normal is None:
        # Carry the source forearm rotation unchanged (no extra pronation).
        local = frame(rest_axis, rest_o).transposed()@rest_palm
        palm_normal = frame(axis, bend)@local
    pose_pronation = pronation_degrees(axis, bend, palm_normal, side)
    low, high = PRONATION_LIMITS_DEGREES
    if not low <= pose_pronation <= high:
        raise ValueError(f"Forearm rotation {pose_pronation:.0f} degrees is outside the "
                         f"{low:.0f}-{high:.0f} degree supination-pronation range")
    delta = (pose_pronation-rest_pronation+180) % 360-180
    # Rotate toward pronation: from the anterior (-olecranon) side toward the medial side.
    o = perpendicular(bend, axis).normalized()
    turn = 1 if axis.cross(-o).dot(medial(axis, o, side)) > 0 else -1
    twist_rest = bones[f"forearm_twist.{side}"].bone
    twist_frame = Quaternion(axis, math.radians(delta*TWIST_SHARE*turn)).to_matrix()@frame(axis, bend)
    result[f"forearm_twist.{side}"] = (twist_frame@frame(twist_rest.tail_local-twist_rest.head_local,
                                                         rest_o).transposed()@twist_rest.matrix_local.to_3x3())
    hand_y = hand_rotation.col[1] if hand_rotation is not None else (hand_axis or axis).normalized()
    deviation = math.degrees(hand_y.angle(axis))
    if deviation > 25:
        raise ValueError(f"Wrist deviation {deviation:.1f} degrees exceeds the 25 degree authoring limit")
    if hand_rotation is not None:
        result[f"hand.{side}"] = hand_rotation  # wrapped grip: handle axis and palm set by grip.py
    else:
        hand_z = perpendicular(palm_normal, hand_y).normalized()
        result[f"hand.{side}"] = Matrix((hand_y.cross(hand_z), hand_y, hand_z)).transposed()
    twist_head = elbow+axis*(twist_rest.head_local-forearm_rest.head_local).length
    report = {"restPronationDegrees": rest_pronation, "posePronationDegrees": pose_pronation,
              "wristDeviationDegrees": deviation, "bend": list(bend)}
    return result, twist_head, report


def elbow_alignment(rig, side):
    """Measure posed bones only: does the skinned olecranon follow the actual bend?

    Returns the cosine between the mapped source olecranon and the elbow's
    displacement (1 = elbow points where it bends; negative = reads as bending
    forwards), the hinge-axis agreement between upper arm and forearm (1 = no
    twist at the elbow), and the world olecranon direction.
    """
    rest_o = Vector(rig[f"olecranonRest.{side}"])
    olecranon, hinge = {}, {}
    for name in ["upper_arm", "forearm"]:
        bone = rig.pose.bones[f"{name}.{side}"]
        rotation = bone.matrix.to_3x3().normalized()@bone.bone.matrix_local.to_3x3().inverted()
        axis = (bone.tail-bone.head).normalized()
        olecranon[name] = perpendicular(rotation@rest_o, axis).normalized()
        hinge[name] = axis.cross(olecranon[name]).normalized()
    upper, fore = rig.pose.bones[f"upper_arm.{side}"], rig.pose.bones[f"forearm.{side}"]
    bend = bend_direction(upper.head, upper.tail, fore.tail)
    # Compare within each bone's perpendicular plane (the bend vector itself is
    # perpendicular to the shoulder-wrist line, not to either bone).
    def facing(name, bone):
        return olecranon[name].dot(perpendicular(bend, bone.tail-bone.head).normalized())
    return {"olecranonBendCosine": facing("upper_arm", upper),
            "forearmOlecranonBendCosine": facing("forearm", fore),
            "hingeAxisAgreement": hinge["upper_arm"].dot(hinge["forearm"]),
            "olecranon": olecranon["upper_arm"]}
