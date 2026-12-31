"""Cable stations for lat pulldowns, seated rows and lying leg curls."""
import math

import bpy
from mathutils import Matrix, Vector

from equipment import _beveled_box, _cyl_x, _cyl_z, _empty, studio_materials


def _cyl_y(name, radius, depth, pos, mat, parent=None, verts=40, bevel=0.004):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler.x = math.pi / 2.0
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    obj.parent = parent
    obj.location = pos
    obj.data.materials.append(mat)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = min(bevel, radius * 0.25, depth * 0.25)
        mod.segments = 3
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(30)
        mod.harden_normals = False
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def _weight_stack(prefix, center_x, center_y, base_z, height, mats, parent, plates=10):
    """Build a compact commercial weight stack (guide rods + base + moving top half)."""
    objs = []
    # Guide rails
    for side, sx in (("L", 0.12), ("R", -0.12)):
        rod = _cyl_z(f"{prefix} guide.{side}", 0.010, height,
                     (center_x + sx, center_y, base_z + height / 2.0), mats["chrome"], parent, verts=20, bevel=0.001)
        objs.append(rod.name)
    # Fixed bottom plates
    plate_h = 0.036
    gap = 0.004
    for i in range(plates // 2):
        pz = base_z + 0.04 + i * (plate_h + gap)
        p = _beveled_box(f"{prefix} stack_fixed.{i}", (center_x, center_y, pz),
                         (0.32, 0.14, plate_h), mats["rubber"], parent, bevel=0.005)
        objs.append(p.name)
    # Moving upper stack carrier
    carrier = _empty(f"{prefix} stack_moving", parent, (center_x, center_y, base_z + 0.04 + (plates // 2) * (plate_h + gap)))
    for i in range(plates - plates // 2):
        pz = i * (plate_h + gap)
        p = _beveled_box(f"{prefix} stack_move.{i}", (0.0, 0.0, pz),
                         (0.32, 0.14, plate_h), mats["rubber"], carrier, bevel=0.005)
        objs.append(p.name)
    return carrier, objs


def place_cable_segment(cable_obj, p0, p1, frame):
    """Keyframe a unit-height Z-cylinder (radius baked) between world points p0 and p1."""
    diff = p1 - p0
    length = max(0.01, diff.length)
    mid = (p0 + p1) * 0.5
    z_axis = diff.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(z_axis.x) < 0.9 else Vector((0.0, 1.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot = Matrix((x_axis, y_axis, z_axis)).transposed().to_quaternion()
    cable_obj.location = mid
    cable_obj.rotation_mode = "QUATERNION"
    cable_obj.rotation_quaternion = rot
    cable_obj.scale = Vector((1.0, 1.0, length))
    cable_obj.keyframe_insert(data_path="location", frame=frame)
    cable_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    cable_obj.keyframe_insert(data_path="scale", frame=frame)


def create_lat_pulldown_machine(seat_top_z=0.47, thigh_pad_y=-0.34, thigh_pad_z=0.68,
                                pulley_y=-0.12, pulley_z=2.16, bar_width=1.08,
                                handle_radius=0.015, mats=None):
    """Commercial Lat Pulldown station: weight stack tower in front (-Y), overhead boom, seat, thigh rollers, wide bar + cable."""
    mats = mats or studio_materials()
    root = _empty("Lat pulldown machine")
    frame_objs = []
    tower_y = -0.84

    # Base footprint
    for side, sx in (("L", 0.34), ("R", -0.34)):
        rail = _beveled_box(f"Lat base.{side}", (sx, -0.40, 0.032), (0.062, 1.24, 0.062), mats["frame"], root, bevel=0.007)
        frame_objs.append(rail.name)
        for lbl, fy in (("front", -0.98), ("rear", 0.18)):
            _beveled_box(f"Lat foot.{side}.{lbl}", (sx, fy, 0.015), (0.084, 0.095, 0.030), mats["rubber"], root, bevel=0.005)
    for lbl, cy in (("front", -0.84), ("mid", -0.34), ("rear", 0.06)):
        cb = _beveled_box(f"Lat cross.{lbl}", (0.0, cy, 0.032), (0.72, 0.060, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(cb.name)

    # Front weight-stack tower uprights + top crossbeam
    tower_h = pulley_z + 0.10
    for side, sx in (("L", 0.24), ("R", -0.24)):
        post = _beveled_box(f"Lat tower.{side}", (sx, tower_y, 0.04 + tower_h / 2.0),
                            (0.064, 0.064, tower_h), mats["frame"], root, bevel=0.007)
        frame_objs.append(post.name)
    top_cap = _beveled_box("Lat tower top", (0.0, tower_y, tower_h + 0.03),
                           (0.56, 0.080, 0.068), mats["frame"], root, bevel=0.007)
    frame_objs.append(top_cap.name)

    # Overhead cantilever boom from tower_y back to pulley_y
    boom_len = abs(pulley_y - tower_y) + 0.14
    boom_cy = 0.5 * (tower_y + pulley_y)
    boom = _beveled_box("Lat boom", (0.0, boom_cy, pulley_z + 0.09),
                        (0.072, boom_len, 0.072), mats["frame"], root, bevel=0.007)
    frame_objs.append(boom.name)

    # Overhead pulley wheel & bracket
    pulley = _cyl_x("Lat top pulley", 0.055, 0.026, (0.0, pulley_y, pulley_z), mats["rubber"], root, verts=32, bevel=0.003)
    pulley_hub = _cyl_x("Lat top pulley hub", 0.016, 0.044, (0.0, pulley_y, pulley_z), mats["chrome"], root, verts=20, bevel=0.002)
    frame_objs.extend((pulley.name, pulley_hub.name))

    # Weight stack inside tower
    stack_carrier, stack_objs = _weight_stack("Lat", 0.0, tower_y, 0.06, tower_h - 0.16, mats, root, plates=10)
    frame_objs.extend(stack_objs)

    # Seat pad & pedestal (seat centered at y=0.04 so knees clear front post)
    seat_h = 0.075
    seat = _beveled_box("Lat seat", (0.0, 0.02, seat_top_z - seat_h / 2.0),
                        (0.36, 0.34, seat_h), mats["upholstery"], root, bevel=0.016)
    ped_h = seat_top_z - seat_h - 0.05
    ped = _beveled_box("Lat seat post", (0.0, 0.02, 0.05 + ped_h / 2.0),
                       (0.076, 0.076, ped_h), mats["frame"], root, bevel=0.007)
    frame_objs.append(ped.name)

    # Thigh hold-down post & dual foam rollers
    roller_post_h = thigh_pad_z - 0.05
    r_post = _beveled_box("Lat thigh post", (0.0, thigh_pad_y, 0.05 + roller_post_h / 2.0),
                          (0.054, 0.054, roller_post_h), mats["frame"], root, bevel=0.006)
    r_bar = _cyl_x("Lat thigh bar", 0.016, 0.44, (0.0, thigh_pad_y, thigh_pad_z), mats["chrome"], root, verts=24, bevel=0.002)
    rollers = []
    for side, sx in (("L", 0.135), ("R", -0.135)):
        roller = _cyl_x(f"Lat thigh roller.{side}", 0.048, 0.16, (sx, thigh_pad_y, thigh_pad_z),
                        mats["upholstery"], root, verts=32, bevel=0.012)
        rollers.append(roller)
        frame_objs.append(roller.name)
    frame_objs.extend((r_post.name, r_bar.name))

    # Wide Lat Pulldown bar (animated parent empty)
    bar_root = _empty("Lat bar", root, (0.0, pulley_y, 1.80))
    bar_shaft = _cyl_x("Lat bar shaft", handle_radius, bar_width, (0.0, 0.0, 0.0),
                       mats["chrome"], bar_root, verts=44, bevel=0.002)
    bar_swivel = _cyl_z("Lat bar swivel", 0.014, 0.055, (0.0, 0.0, 0.028), mats["chrome"], bar_root, verts=20, bevel=0.002)
    for side, sx in (("L", bar_width / 2.0), ("R", -bar_width / 2.0)):
        _cyl_x(f"Lat bar cap.{side}", handle_radius + 0.004, 0.024, (sx, 0.0, 0.0), mats["rubber"], bar_root, verts=24, bevel=0.003)

    # Animated cable (unit Z cylinder)
    cable = _cyl_z("Lat cable", 0.0042, 1.0, (0.0, pulley_y, 1.9), mats["rubber"], root, verts=16, bevel=0.0)

    return {
        "root": root,
        "bar": bar_root,
        "bar_shaft": bar_shaft,
        "bar_swivel": bar_swivel,
        "cable": cable,
        "stack": stack_carrier,
        "seat": seat,
        "rollers": rollers,
        "pulley_pos": Vector((0.0, pulley_y, pulley_z)),
        "frame": frame_objs,
    }


def create_seated_row_machine(seat_top_z=0.44, footplate_y=-0.92, pulley_y=-1.04, pulley_z=0.72,
                              handle_radius=0.015, handle_half_x=0.072, mats=None):
    """Commercial Seated Cable Row station: long padded bench, angled footplates, low pulley column, neutral V-handle + cable."""
    mats = mats or studio_materials()
    root = _empty("Seated row machine")
    frame_objs = []
    tower_y = -1.24

    # Low tubular base frame
    for side, sx in (("L", 0.28), ("R", -0.28)):
        rail = _beveled_box(f"Row base.{side}", (sx, -0.50, 0.032), (0.060, 1.72, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(rail.name)
        for lbl, fy in (("front", -1.32), ("rear", 0.32)):
            _beveled_box(f"Row foot.{side}.{lbl}", (sx, fy, 0.015), (0.084, 0.095, 0.030), mats["rubber"], root, bevel=0.005)
    for lbl, cy in (("front", -1.24), ("mid", -0.50), ("rear", 0.24)):
        cb = _beveled_box(f"Row cross.{lbl}", (0.0, cy, 0.032), (0.60, 0.058, 0.058), mats["frame"], root, bevel=0.007)
        frame_objs.append(cb.name)

    # Long padded bench
    bench_h = 0.074
    bench = _beveled_box("Row bench", (0.0, -0.18, seat_top_z - bench_h / 2.0),
                         (0.32, 0.88, bench_h), mats["upholstery"], root, bevel=0.016)
    leg_h = seat_top_z - bench_h - 0.05
    for lbl, cy in (("front", -0.50), ("rear", 0.16)):
        post = _beveled_box(f"Row bench leg.{lbl}", (0.0, cy, 0.05 + leg_h / 2.0),
                            (0.064, 0.064, leg_h), mats["frame"], root, bevel=0.006)
        frame_objs.append(post.name)

    # Angled dual steel footplates (tilted slightly away from lifter so soles sit comfortably)
    for side, sx in (("L", 0.145), ("R", -0.145)):
        fp = _beveled_box(f"Row footplate.{side}", (sx, footplate_y, 0.34),
                          (0.16, 0.028, 0.32), mats["plate"], root, bevel=0.006)
        fp.rotation_euler.x = math.radians(22.0)
        strut = _beveled_box(f"Row footplate strut.{side}", (sx, footplate_y - 0.06, 0.19),
                             (0.048, 0.048, 0.28), mats["frame"], root, bevel=0.005)
        frame_objs.extend((fp.name, strut.name))

    # Front weight-stack column (compact height 1.55m so sightline stays clean)
    tower_h = 1.52
    for side, sx in (("L", 0.22), ("R", -0.22)):
        post = _beveled_box(f"Row tower.{side}", (sx, tower_y, 0.04 + tower_h / 2.0),
                            (0.060, 0.060, tower_h), mats["frame"], root, bevel=0.007)
        frame_objs.append(post.name)
    top_cap = _beveled_box("Row tower top", (0.0, tower_y, tower_h + 0.03),
                           (0.50, 0.074, 0.062), mats["frame"], root, bevel=0.007)
    pulley_post = _beveled_box("Row pulley post", (0.0, pulley_y - 0.05, pulley_z / 2.0 + 0.04),
                               (0.064, 0.064, pulley_z), mats["frame"], root, bevel=0.006)
    pulley = _cyl_x("Row low pulley", 0.052, 0.024, (0.0, pulley_y, pulley_z), mats["rubber"], root, verts=32, bevel=0.003)
    pulley_hub = _cyl_x("Row low pulley hub", 0.015, 0.040, (0.0, pulley_y, pulley_z), mats["chrome"], root, verts=20, bevel=0.002)
    frame_objs.extend((top_cap.name, pulley_post.name, pulley.name, pulley_hub.name))

    stack_carrier, stack_objs = _weight_stack("Row", 0.0, tower_y, 0.06, tower_h - 0.16, mats, root, plates=10)
    frame_objs.extend(stack_objs)

    # Neutral V-handle (two vertical grip cylinders at +/- handle_half_x connected to front eyelet)
    v_root = _empty("Row V-handle", root, (0.0, -0.55, pulley_z))
    handles = {}
    v_extras = []
    for side, sign in (("L", 1.0), ("R", -1.0)):
        h = _cyl_z(f"V-handle grip.{side}", handle_radius, 0.145, (sign * handle_half_x, 0.0, 0.0),
                   mats["chrome"], v_root, verts=36, bevel=0.002)
        handles[side] = h
        for lbl, dz in (("top", 0.072), ("bot", -0.072)):
            arm = _beveled_box(f"V-handle arm.{side}.{lbl}", (sign * handle_half_x * 0.52, -0.045, dz),
                               (handle_half_x * 1.15, 0.018, 0.018), mats["chrome"], v_root, bevel=0.003)
            arm.rotation_euler.z = sign * math.radians(38.0)
            v_extras.append(arm.name)
    bridge = _cyl_z("V-handle bridge", 0.013, 0.156, (0.0, -0.08, 0.0), mats["chrome"], v_root)
    v_extras.append(bridge.name)
    eyelet = _cyl_y("V-handle eyelet", 0.014, 0.055, (0.0, -0.095, 0.0), mats["chrome"], v_root, verts=20, bevel=0.002)
    v_extras.append(eyelet.name)

    cable = _cyl_z("Row cable", 0.0042, 1.0, (0.0, -0.78, pulley_z), mats["rubber"], root, verts=16, bevel=0.0)

    return {
        "root": root,
        "v_handle": v_root,
        "handles": handles,
        "v_extras": v_extras,
        "cable": cable,
        "stack": stack_carrier,
        "bench": bench,
        "pulley_pos": Vector((0.0, pulley_y, pulley_z)),
        "frame": frame_objs,
    }


def create_lying_leg_curl_machine(pad_top_z=0.56, pad_front_y=-0.62, pad_rear_y=0.22,
                                  knee_axis_y=0.26, knee_axis_z=0.54, lever_radius=0.38,
                                  roller_radius=0.054, handle_y=-0.70, handle_z=0.40,
                                  handle_half_x=0.23, handle_radius=0.0155, mats=None):
    """Commercial Prone Lying Leg Curl machine: prone bench pad, front grip handles, knee-aligned cam/lever + ankle roller."""
    mats = mats or studio_materials()
    root = _empty("Leg curl machine")
    frame_objs = []

    pad_len = pad_rear_y - pad_front_y
    pad_cy = 0.5 * (pad_front_y + pad_rear_y)
    pad_h = 0.082

    # Base rails
    for side, sx in (("L", 0.28), ("R", -0.28)):
        rail = _beveled_box(f"Curl base.{side}", (sx, -0.18, 0.032), (0.060, 1.38, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(rail.name)
        for lbl, fy in (("front", -0.84), ("rear", 0.48)):
            _beveled_box(f"Curl foot.{side}.{lbl}", (sx, fy, 0.015), (0.084, 0.095, 0.030), mats["rubber"], root, bevel=0.005)
    for lbl, cy in (("front", -0.74), ("mid", -0.18), ("rear", 0.34)):
        cb = _beveled_box(f"Curl cross.{lbl}", (0.0, cy, 0.032), (0.60, 0.058, 0.058), mats["frame"], root, bevel=0.007)
        frame_objs.append(cb.name)

    # Prone bench pad + support uprights
    pad = _beveled_box("Curl prone pad", (0.0, pad_cy, pad_top_z - pad_h / 2.0),
                       (0.38, pad_len, pad_h), mats["upholstery"], root, bevel=0.018)
    leg_h = pad_top_z - pad_h - 0.05
    for lbl, cy in (("front", pad_front_y + 0.10), ("rear", pad_rear_y - 0.08)):
        post = _beveled_box(f"Curl pad post.{lbl}", (0.0, cy, 0.05 + leg_h / 2.0),
                            (0.068, 0.068, leg_h), mats["frame"], root, bevel=0.006)
        frame_objs.append(post.name)

    # Raise the hip support while retaining a lower section under the ribcage.
    _beveled_box("Curl hip bolster", (0, -0.045, pad_top_z + 0.006),
                 (0.38, 0.48, 0.04), mats["upholstery"], root, bevel=0.015)

    # The two grips join a crossbar below the wrists, attached to the front post.
    _beveled_box("Curl handle stem", (0, (handle_y + pad_front_y + 0.10) / 2, handle_z - 0.085),
                 (0.04, pad_front_y + 0.13 - handle_y, 0.034), mats["frame"], root, bevel=0.004)
    handles = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        bracket = _beveled_box(f"Curl handle bracket.{side}", (sign * (handle_half_x * 0.5), handle_y, handle_z - 0.085),
                               (handle_half_x * 1.1, 0.040, 0.040), mats["frame"], root, bevel=0.005)
        h = _cyl_z(f"Curl grip.{side}", handle_radius, 0.18, (sign * handle_half_x, handle_y, handle_z),
                   mats["chrome"], root, verts=36, bevel=0.002)
        handles[side] = h
        frame_objs.append(bracket.name)

    # Pivot hub & side-mounted stanchion on RIGHT (-X) side so LEFT (+X, hero front-diag camera side) has an unobstructed view!
    stanchion_x = -0.32
    st_h = knee_axis_z - 0.05
    stanchion = _beveled_box("Curl pivot stanchion", (stanchion_x, knee_axis_y, 0.05 + st_h / 2.0),
                             (0.068, 0.068, st_h), mats["frame"], root, bevel=0.007)
    pivot_hub = _cyl_x("Curl pivot hub", 0.056, 0.065, (stanchion_x, knee_axis_y, knee_axis_z),
                       mats["chrome"], root, verts=32, bevel=0.004)
    cam_wheel = _cyl_x("Curl cam wheel", 0.11, 0.022, (stanchion_x - 0.045, knee_axis_y, knee_axis_z),
                       mats["plate"], root, verts=36, bevel=0.003)
    frame_objs.extend((stanchion.name, pivot_hub.name, cam_wheel.name))

    # Compact weight stack off to the far-right (-X) so legs and hamstrings stay 100% open to camera
    stack_x = -0.62
    stack_y = -0.22
    tower_h = 1.28
    for lbl, dy in (("front", -0.20), ("rear", 0.20)):
        tp = _beveled_box(f"Curl tower.{lbl}", (stack_x, stack_y + dy, 0.04 + tower_h / 2.0),
                          (0.056, 0.056, tower_h), mats["frame"], root, bevel=0.006)
        frame_objs.append(tp.name)
    t_cap = _beveled_box("Curl tower top", (stack_x, stack_y, tower_h + 0.03),
                         (0.072, 0.48, 0.056), mats["frame"], root, bevel=0.006)
    t_base = _beveled_box("Curl tower base", (stack_x * 0.65, stack_y, 0.032),
                          (abs(stack_x) + 0.14, 0.50, 0.058), mats["frame"], root, bevel=0.006)
    frame_objs.extend((t_cap.name, t_base.name))
    stack_carrier, stack_objs = _weight_stack("Curl", stack_x, stack_y, 0.06, tower_h - 0.14, mats, root, plates=8)
    frame_objs.extend(stack_objs)

    # Rotating lever arm & padded ankle roller pivoted at (0, knee_axis_y, knee_axis_z)
    # Local +Y extends along the lower leg toward the ankle; rotating around local -X lifts +Y upward (+Z)!
    lever_pivot = _empty("Curl lever pivot", root, (0.0, knee_axis_y, knee_axis_z))
    lever_arm = _beveled_box("Curl lever arm", (stanchion_x + 0.035, lever_radius / 2.0, 0.0),
                             (0.038, lever_radius + 0.04, 0.044), mats["frame"], lever_pivot, bevel=0.005)
    roller_bar = _cyl_x("Curl roller bar", 0.016, 0.58, (-0.06, lever_radius, roller_radius + 0.015),
                        mats["chrome"], lever_pivot, verts=24, bevel=0.002)
    roller_pad = _cyl_x("Curl ankle roller", roller_radius, 0.46, (0.0, lever_radius, roller_radius + 0.015),
                        mats["upholstery"], lever_pivot, verts=36, bevel=0.014)
    link = _beveled_box("Curl roller link", (stanchion_x + 0.035, lever_radius, 0.049),
                        (0.038, 0.04, 0.138), mats["frame"], lever_pivot, bevel=0.006)
    lever_objs = [lever_arm.name, link.name, roller_bar.name, roller_pad.name]

    return {
        "root": root,
        "pad": pad,
        "handles": handles,
        "lever_pivot": lever_pivot,
        "roller_pad": roller_pad,
        "stack": stack_carrier,
        "frame": frame_objs,
        "lever_objs": lever_objs,
    }
