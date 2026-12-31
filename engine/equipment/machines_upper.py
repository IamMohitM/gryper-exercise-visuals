"""Equipment for the upper-body lifts: an upright bench and a high-pulley cable station."""
import math

from mathutils import Vector


from equipment import _beveled_box, _cyl_x, _cyl_z, _empty
from cable_machines import _weight_stack


def create_upright_bench(seat_top_z, seat_y, back_angle_deg, back_origin, back_len, mats, width=0.30):
    """Seat plus a near-vertical back pad. `back_origin` is the lower front edge of the pad's face."""
    root = _empty("Upright bench")
    seat_h, pad_t = 0.070, 0.066
    _beveled_box("Press bench seat", (0.0, seat_y, seat_top_z - seat_h / 2), (width + 0.04, 0.36, seat_h),
                 mats["upholstery"], root, bevel=0.016)
    back = _empty("Press back pivot", root, back_origin)
    back.rotation_euler.x = -math.radians(90.0 - back_angle_deg)
    _beveled_box("Press bench back pad", (0.0, pad_t / 2, back_len / 2), (width, pad_t, back_len),
                 mats["upholstery"], back, bevel=0.018)
    _beveled_box("Press back beam", (0.0, pad_t + 0.022, back_len * 0.44), (0.070, 0.044, back_len * 0.80),
                 mats["frame"], back, bevel=0.006)
    beam_z = seat_top_z - seat_h - 0.028
    rear_y = back_origin[1] + 0.40
    _beveled_box("Press bench beam", (0.0, (seat_y - 0.10 + rear_y) / 2, beam_z), (0.070, rear_y - seat_y + 0.10, 0.056),
                 mats["frame"], root, bevel=0.006)
    # Strut from the rear of the beam up to the back pad.
    top = Vector(back_origin) + Vector((0, math.sin(math.radians(90 - back_angle_deg)) * back_len * 0.62 + pad_t + 0.03,
                                        math.cos(math.radians(90 - back_angle_deg)) * back_len * 0.62))
    foot = Vector((0.0, rear_y - 0.05, beam_z))
    strut = _beveled_box("Press back strut", (top + foot) / 2, (0.046, 0.046, (top - foot).length + 0.03),
                         mats["frame"], root, bevel=0.005)
    strut.rotation_mode = "QUATERNION"
    strut.rotation_quaternion = (top - foot).to_track_quat("Z", "Y")
    leg_h = beam_z - 0.05
    for label, y, half in (("front", seat_y - 0.04, 0.0), ("rear", rear_y - 0.05, 0.25)):
        _beveled_box(f"Press bench post.{label}", (0.0, y, 0.05 + leg_h / 2), (0.062, 0.062, leg_h), mats["frame"], root,
                     bevel=0.006)
        half = half or 0.16
        _beveled_box(f"Press bench base.{label}", (0.0, y, 0.030), (half * 2, 0.064, 0.052), mats["frame"], root,
                     bevel=0.007)
        for i, sx in enumerate((-half, half)):
            _beveled_box(f"Press bench cap.{label}.{i}", (sx, y, 0.027), (0.036, 0.074, 0.054), mats["rubber"], root,
                         bevel=0.006)
    return {"root": root, "back": back, "moving": ["Press bench back pad", "Press back beam", "Press back strut"]}


def create_cable_station(pulley_y, pulley_z, mats, prefix="Cable", tower_gap=0.30, floor_mat=None):
    """Single-stack high-pulley station in front of the lifter (-Y), narrow so it never hides them."""
    root = _empty(f"{prefix} station")
    tower_y = pulley_y - tower_gap
    height = pulley_z + 0.12
    half = 0.20
    for side, sx in (("L", half), ("R", -half)):
        _beveled_box(f"{prefix} tower.{side}", (sx, tower_y, 0.04 + height / 2), (0.060, 0.060, height), mats["frame"],
                     root, bevel=0.007)
        _beveled_box(f"{prefix} base.{side}", (sx + (0.10 if sx > 0 else -0.10), tower_y + 0.10, 0.032),
                     (0.060, 0.86, 0.060), mats["frame"], root, bevel=0.007)
        for label, dy in (("front", -0.32), ("rear", 0.52)):
            _beveled_box(f"{prefix} foot.{side}.{label}", (sx + (0.10 if sx > 0 else -0.10), tower_y + dy, 0.015),
                         (0.084, 0.095, 0.030), mats["rubber"], root, bevel=0.005)
    _beveled_box(f"{prefix} cross", (0.0, tower_y, 0.032), (0.66, 0.060, 0.060), mats["frame"], root, bevel=0.007)
    _beveled_box(f"{prefix} tower top", (0.0, tower_y, height + 0.04), (0.50, 0.080, 0.090), mats["frame"], root,
                 bevel=0.008)
    arm_len = tower_gap + 0.06
    _beveled_box(f"{prefix} pulley arm", (0.0, tower_y + arm_len / 2, pulley_z + 0.085), (0.060, arm_len, 0.056),
                 mats["frame"], root, bevel=0.006)
    for i, sx in enumerate((-0.022, 0.022)):
        _beveled_box(f"{prefix} pulley cheek.{i}", (sx, pulley_y, pulley_z + 0.026), (0.006, 0.050, 0.120),
                     mats["frame"], root, bevel=0.002)
    _cyl_x(f"{prefix} pulley", 0.052, 0.026, (0.0, pulley_y, pulley_z), mats["rubber"], root, verts=32, bevel=0.003)
    _cyl_x(f"{prefix} pulley hub", 0.015, 0.056, (0.0, pulley_y, pulley_z), mats["chrome"], root, verts=20, bevel=0.002)
    stack, _ = _weight_stack(prefix, 0.0, tower_y, 0.06, height - 0.10, mats, root, plates=12)
    cable = _cyl_z(f"{prefix} cable", 0.0042, 1.0, (0.0, pulley_y, pulley_z - 0.3), mats["rubber"], root, verts=16,
                   bevel=0.0)
    if floor_mat:
        x, y, w, d = floor_mat
        _beveled_box(f"{prefix} kneeling mat", (x, y, 0.010), (w, d, 0.020), mats["upholstery"], root, bevel=0.007)
    return {"root": root, "stack": stack, "cable": cable, "pulley": Vector((0.0, pulley_y, pulley_z)),
            "tower_y": tower_y}


def key_stack(eq, lift, frame):
    stack = eq["stack"]
    if "_base_z" not in stack:
        stack["_base_z"] = stack.location.z
    stack.location.z = stack["_base_z"] + lift
    stack.keyframe_insert(data_path="location", frame=frame)
