"""Small shared helpers for the upper-body builders (arms on a grip, seated body, contact gaps)."""
import math

from mathutils import Matrix, Vector


from common import ARM_CONTACT_TOLERANCE_METRES, place_arm_with_grip, place_leg
from grip import hand_matrix
from mannequin import two_bone

BODY = "body.surface.continuous-candidate"
SHORTS = "clothing.shorts.fitted"
BRA = "clothing.sports_bra.fitted"


def grip_arm(rig, side, grip, shoulder, centre, bar_axis, pole, palm_ref, frame, free_handle=False, cock_deg=0.0):
    """Solve and key one arm whose wrapped hand holds a handle at `centre` along `bar_axis`.

    The hand stays in line with the forearm; `palm_ref` picks which way the palm faces. With
    `free_handle` (a rope end) the wrist stays straight, the handle turns with the hand and
    `bar_axis` is ignored. `cock_deg` then bends the wrist towards the thumb. The result reports
    the handle axis on the thumb side.
    """
    upper = rig.data.bones[f"upper_arm.{side}"].length
    lower = rig.data.bones[f"forearm.{side}"].length
    palm = Vector(palm_ref).normalized()
    fore = None

    def bend(wrist, final):
        # Early guesses can overshoot a nearly straight arm. Only the final answer has to reach.
        line = wrist - shoulder
        if not final and line.length > (upper + lower) * 0.9998:
            wrist = shoulder + line.normalized() * (upper + lower) * 0.9998
        return two_bone(shoulder, wrist, upper, lower, pole)

    rounds = 14
    for i in range(rounds):
        final = i == rounds - 1
        if free_handle:
            y = (fore if fore is not None else centre - shoulder).normalized()
            z = (Vector(palm_ref) - y * y.dot(Vector(palm_ref))).normalized()
            h_rot = Matrix((y.cross(z), y, z)).transposed()
            if cock_deg:
                thumb = -(h_rot @ grip["axis"])
                turn = math.copysign(math.radians(cock_deg), y.cross(thumb).dot(z))
                h_rot = Matrix.Rotation(turn, 3, z) @ h_rot
            wrist = centre - h_rot @ grip["centre"]
            elbow = bend(wrist, final)
            fore, palm = (wrist - elbow).normalized(), z
            continue
        cands = [hand_matrix(grip, bar_axis * s, palm) for s in (1.0, -1.0)]
        h_rot = max(cands, key=lambda m: m.col[1].dot(fore if fore is not None else centre - shoulder))
        wrist = centre - h_rot @ grip["centre"]
        elbow = bend(wrist, final)
        fore = (wrist - elbow).normalized()
        palm = bar_axis.cross(fore).normalized()
        if palm.dot(Vector(palm_ref)) < 0:
            palm = -palm
    rep = place_arm_with_grip(rig, side, shoulder, elbow, wrist, palm, h_rot, grip, frame)
    # The solved handle axis runs from the index to the little finger, so its negative points out
    # of the thumb side of the fist.
    return {"elbow": elbow, "wrist": wrist, "hand": h_rot, "thumbAxis": -(h_rot @ grip["axis"]),
            "elbowDeg": round(math.degrees((shoulder - elbow).angle(wrist - elbow)), 1),
            "wristDevDeg": round(rep["wristDeviationDegrees"], 1)}


def elbow_angles(rig):
    """Elbow angle of the posed skeleton: 180 = straight."""
    out = {}
    for side in "LR":
        up, low = (rig.pose.bones[f"{part}.{side}"] for part in ("upper_arm", "forearm"))
        out[side] = round(math.degrees((-up.vector).angle(low.vector)), 1)
    return out


def flat_feet(rig, rest, joints, half_x, ankle_y, toe_out, frame, pole=(0.08, -0.55, 0.25)):
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ankle = rest[f"ankle.{side}"].copy()
        ankle.x, ankle.y = sign * half_x, ankle_y
        hip = joints[f"hip.{side}"]
        origin = rig.data.bones[f"foot.{side}"].head_local + (ankle - rest[f"ankle.{side}"])
        place_leg(rig, side, hip, ankle, hip + Vector((sign * pole[0], pole[1], pole[2])), origin, None, frame,
                  toe_out=toe_out)


def surface_points(scene, graph, names=(BODY, SHORTS), groups=None, weight=0.35):
    """Evaluated world vertices, limited to vertex groups on the body when `groups` is given."""
    pts = []
    for name in names:
        obj = scene.objects.get(name)
        if obj is None:
            continue
        keep = None if groups is None else {g.index for g in obj.vertex_groups if g.name in groups}
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            pts += [ev.matrix_world @ v.co for v in mesh.vertices
                    if keep is None or name != BODY or any(g.group in keep and g.weight > weight for g in v.groups)]
        finally:
            ev.to_mesh_clear()
    return pts


def key_object(obj, frame, location=None, rotation=None):
    if location is not None:
        obj.location = location
        obj.keyframe_insert(data_path="location", frame=frame)
    if rotation is not None:
        quat = rotation.to_quaternion() if isinstance(rotation, Matrix) else rotation
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = quat
        obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def hands_ok(hand_res, equip_hits):
    return (all(v["distalContactVertices"] > 0 and v["minimumSignedDepthMetres"] >= -ARM_CONTACT_TOLERANCE_METRES
                for v in hand_res.values())
            and all(not any(v.values()) for v in equip_hits.values()))
