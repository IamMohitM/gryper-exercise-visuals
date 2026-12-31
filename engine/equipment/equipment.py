"""Studio-grade procedural gym equipment builders."""
import math

import bpy
from mathutils import Vector

from mannequin import material, tube


def studio_materials():
    """Consistent studio PBR materials for commercial gym equipment."""
    return {
        "chrome": material("equipment.chrome", {
            "baseColor": [0.58, 0.61, 0.65, 1.0], "metallic": 0.90, "roughness": 0.22,
        }),
        "frame": material("equipment.frame", {
            "baseColor": [0.085, 0.100, 0.120, 1.0], "metallic": 0.45, "roughness": 0.42,
        }),
        "rubber": material("equipment.rubber", {
            "baseColor": [0.032, 0.036, 0.042, 1.0], "metallic": 0.08, "roughness": 0.62,
        }),
        "upholstery": material("equipment.upholstery", {
            "baseColor": [0.038, 0.044, 0.052, 1.0], "metallic": 0.0, "roughness": 0.74,
        }),
        "plate": material("equipment.footplate", {
            "baseColor": [0.135, 0.155, 0.180, 1.0], "metallic": 0.55, "roughness": 0.46,
        }),
    }


def _apply_smooth(obj):
    for poly in obj.data.polygons:
        poly.use_smooth = True


def _bevel(obj, width, segments=3):
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(30)
    mod.harden_normals = False
    _apply_smooth(obj)
    return obj


def _empty(name, parent=None, position=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = position
    obj.empty_display_size = 0.025
    return obj


def _beveled_box(name, position, dimensions, mat, parent=None, bevel=0.008):
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.name = name
    obj.scale = Vector(dimensions) / 2.0
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.parent = parent
    obj.location = position
    obj.data.materials.append(mat)
    if bevel > 0:
        _bevel(obj, min(bevel, min(dimensions) * 0.35), segments=3)
    return obj


def _cyl_x(name, radius, depth, pos, mat, parent=None, verts=48, bevel=0.004):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth)
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler.y = math.pi / 2.0
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    obj.parent = parent
    obj.location = pos
    obj.data.materials.append(mat)
    if bevel > 0:
        _bevel(obj, min(bevel, radius * 0.25, depth * 0.25), segments=3)
    else:
        _apply_smooth(obj)
    return obj


def _cyl_z(name, radius, depth, pos, mat, parent=None, verts=48, bevel=0.004):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.location = pos
    obj.data.materials.append(mat)
    if bevel > 0:
        _bevel(obj, min(bevel, radius * 0.25, depth * 0.25), segments=3)
    else:
        _apply_smooth(obj)
    return obj


def create_olympic_plate(name, radius, thickness, pos, parent, mats):
    """Beveled Olympic weight plate oriented with axle along local X."""
    outer = _cyl_x(name, radius, thickness, pos, mats["rubber"], parent, verts=64, bevel=0.007)
    hub_r = radius * 0.30
    _cyl_x(f"{name}.hub", hub_r, thickness + 0.006, pos, mats["chrome"], parent, verts=32, bevel=0.002)
    return outer


def create_dumbbell(side, handle_radius=0.0155, mats=None):
    """Pro commercial rubber-coated dumbbell (~12-15 kg scale) with clean grip clearance."""
    mats = mats or studio_materials()
    unit = _empty(f"Dumbbell.{side}")
    handle = _cyl_x(f"Dumbbell handle.{side}", handle_radius, 0.146, (0, 0, 0), mats["chrome"], unit, verts=48, bevel=0.001)
    weights = []
    for idx, sign in enumerate((-1.0, 1.0)):
        # Small machined collar next to grip
        _cyl_x(f"Dumbbell collar.{side}.{idx}", handle_radius + 0.007, 0.009, (sign * 0.072, 0, 0),
               mats["chrome"], unit, verts=32, bevel=0.0015)
        # Pro rubber-coated chamfered head (starts at |x|=0.076 m, width 62 mm, diameter 132 mm)
        head = _cyl_x(f"Dumbbell weight.{side}.{idx}", 0.066, 0.062, (sign * 0.107, 0, 0),
                      mats["rubber"], unit, verts=12, bevel=0.010)
        # Subtle chrome end-cap accent
        _cyl_x(f"Dumbbell cap.{side}.{idx}", 0.032, 0.006, (sign * 0.137, 0, 0),
               mats["chrome"], unit, verts=32, bevel=0.0015)
        weights.append(head)
    return unit, handle, weights


def create_olympic_barbell(handle_radius=0.0145, plate_radius=0.215, mats=None):
    """Commercial 20 kg Olympic barbell centered at origin with bar along local X."""
    mats = mats or studio_materials()
    unit = _empty("Barbell")
    bar = _cyl_x("Barbell shaft", handle_radius, 1.34, (0, 0, 0), mats["chrome"], unit, verts=48, bevel=0.0)
    parts = [bar]
    for idx, sign in enumerate((-1.0, 1.0)):
        # Inner sleeve flange + 50 mm sleeve
        parts.append(_cyl_x(f"Barbell collar_inner.{idx}", 0.036, 0.022, (sign * 0.675, 0, 0),
                            mats["chrome"], unit, verts=40, bevel=0.003))
        parts.append(_cyl_x(f"Barbell sleeve.{idx}", 0.025, 0.36, (sign * 0.865, 0, 0),
                            mats["chrome"], unit, verts=40, bevel=0.003))
        # Dual 20 kg bumper plates per side + outer collar
        p1 = create_olympic_plate(f"Barbell plate.{idx}.0", plate_radius, 0.048, (sign * 0.725, 0, 0), unit, mats)
        p2 = create_olympic_plate(f"Barbell plate.{idx}.1", plate_radius * 0.92, 0.038, (sign * 0.774, 0, 0), unit, mats)
        collar = _cyl_x(f"Barbell lock.{idx}", 0.034, 0.028, (sign * 0.812, 0, 0),
                        mats["frame"], unit, verts=32, bevel=0.003)
        parts.extend((p1, p2, collar))
    return unit, bar, parts


def create_flat_bench(name="Flat bench", length=1.22, width=0.30, top_z=0.45, center_y=0.0, mats=None):
    """Commercial flat weight bench along world Y with pad top surface at top_z."""
    mats = mats or studio_materials()
    pad_h = 0.064
    root = _empty(name, position=(0.0, center_y, 0.0))
    pad = _beveled_box(f"{name} pad", (0.0, 0.0, top_z - pad_h / 2.0), (width, length, pad_h),
                       mats["upholstery"], root, bevel=0.016)
    # Central steel beam under the pad
    beam_z = top_z - pad_h - 0.026
    _beveled_box(f"{name} beam", (0.0, 0.0, beam_z), (0.064, length - 0.14, 0.052),
                 mats["frame"], root, bevel=0.006)
    # Front and rear uprights + rubber-footed T-bases
    for label, y_off in (("front", -(length / 2.0 - 0.14)), ("rear", length / 2.0 - 0.14)):
        leg_h = beam_z - 0.026
        _beveled_box(f"{name} leg.{label}", (0.0, y_off, 0.026 + leg_h / 2.0),
                     (0.060, 0.060, leg_h), mats["frame"], root, bevel=0.006)
        _beveled_box(f"{name} foot.{label}", (0.0, y_off, 0.028),
                     (0.46, 0.064, 0.052), mats["frame"], root, bevel=0.007)
        for s_idx, sx in enumerate((-0.23, 0.23)):
            _beveled_box(f"{name} cap.{label}.{s_idx}", (sx, y_off, 0.026),
                         (0.036, 0.072, 0.054), mats["rubber"], root, bevel=0.006)
    return root, pad


def create_leg_press(incline_deg=45.0, rail_limits=(0.0, 0.92), mats=None,
                     rack_pos=(0.0, -0.14, 0.48), foot_target_xy=(0.165, -0.015),
                     plate_pitch_deg=0.0, horn_offset=(0.12, -0.10, 0.14),
                     backrest_deg=54.0, base_front_y=-1.19):
    """Commercial 45-degree plate-loaded inclined leg press with unobstructed foot sightline."""
    mats = mats or studio_materials()
    rack = _empty("Inclined rack", position=rack_pos)
    rack.rotation_euler.x = math.radians(incline_deg)
    start, stop = rail_limits

    carriage = _empty("Rail carriage", rack)
    travel = carriage.constraints.new("LIMIT_LOCATION")
    travel._space = "LOCAL"
    travel.use_min_x = travel.use_max_x = travel.use_min_y = travel.use_max_y = True
    travel.use_min_z = travel.use_max_z = True
    travel.min_z, travel.max_z = start + 0.09, stop - 0.09

    rail_x = 0.41
    rail_y = 0.075  # Rails run neatly behind the footplate so ankles/soles stay clearly visible!
    frame_objs, sled_objs = [], []

    # Footplate sub-frame (supports ergonomic tilt relative to the 45-degree rail normal)
    plate_pivot = _empty("Footplate pivot", carriage, (0.0, 0.0, 0.0))
    plate_pivot.rotation_euler.x = math.radians(plate_pitch_deg)
    platform = _beveled_box("Foot platform", (0.0, 0.0, 0.0), (0.76, 0.46, 0.050),
                            mats["plate"], plate_pivot, bevel=0.010)
    sled_objs.append(platform.name)

    # Low-profile sleek tubular steel base rails + front/rear crossmembers
    base_rear_y = 0.54
    base_len = base_rear_y - base_front_y
    base_cy = (base_front_y + base_rear_y) / 2.0
    for side, sign in (("L", 1.0), ("R", -1.0)):
        base = _beveled_box(f"Rack base.{side}", (sign * rail_x, base_cy, 0.038),
                            (0.068, base_len, 0.068), mats["frame"], bevel=0.008)
        frame_objs.append(base.name)
        for end_lbl, fy in (("front", base_front_y + 0.02), ("rear", base_rear_y - 0.02)):
            _beveled_box(f"Base foot.{side}.{end_lbl}", (sign * rail_x, fy, 0.016),
                         (0.088, 0.095, 0.032), mats["rubber"], bevel=0.006)

        rail = _cyl_z(f"Rail.{side}", 0.021, stop - start,
                      (sign * rail_x, rail_y, (start + stop) / 2.0), mats["chrome"], rack, verts=40, bevel=0.002)
        bearing = _cyl_z(f"Rail bearing.{side}", 0.036, 0.16,
                         (sign * rail_x, rail_y, 0.0), mats["frame"], carriage, verts=40, bevel=0.004)
        frame_objs.append(rail.name)
        sled_objs.append(bearing.name)

        for name, sz in (("low", start), ("high", stop)):
            _cyl_z(f"Stop {name}.{side}", 0.042, 0.024, (sign * rail_x, rail_y, sz),
                   mats["rubber"], rack, verts=32, bevel=0.004)

        # Foot target empties (sole coordinates on platform face z = -0.025 in plate_pivot space)
        _empty(f"Foot target.{side}", plate_pivot, (sign * foot_target_xy[0], foot_target_xy[1], -0.025))

        # Sleek angled steel support uprights positioned cleanly at rail ends
        bpy.context.view_layer.update()
        for end_lbl, rz in (("lower", start + 0.02), ("upper", stop - 0.02)):
            join = rack.matrix_world @ Vector((sign * rail_x, rail_y, rz))
            post_h = max(0.06, join.z - 0.055)
            post = _beveled_box(f"Rail {end_lbl} support.{side}", (sign * rail_x, join.y, 0.055 + post_h / 2.0),
                                (0.054, 0.054, post_h), mats["frame"], bevel=0.007)
            cap = _beveled_box(f"Rail {end_lbl} cap.{side}", (sign * rail_x, join.y, join.z),
                               (0.070, 0.072, 0.044), mats["frame"], bevel=0.006)
            frame_objs.extend((post.name, cap.name))

        hx, hy, hz = horn_offset
        horn = _cyl_x(f"Sled plate hub.{side}", 0.024, 0.24, (sign * (rail_x + hx), hy, hz),
                      mats["chrome"], carriage, verts=36, bevel=0.003)
        plate = create_olympic_plate(f"Sled plate.{side}", 0.165, 0.044,
                                     (sign * (rail_x + hx + 0.025), hy, hz), carriage, mats)
        sled_objs.extend((horn.name, plate.name))

    for lbl, cy in (("front", base_front_y + 0.05), ("mid", 0.13), ("rear", base_rear_y - 0.04)):
        cb = _beveled_box(f"Base cross.{lbl}", (0.0, cy, 0.038), (rail_x * 2.0 + 0.06, 0.062, 0.062),
                          mats["frame"], bevel=0.007)
        frame_objs.append(cb.name)

    cross = _beveled_box("Cross member", (0.0, rail_y, 0.058), (rail_x * 2.0 + 0.06, 0.064, 0.058),
                         mats["frame"], carriage, bevel=0.008)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        g = _beveled_box(f"Carriage arm.{side}", (sign * 0.34, rail_y / 2.0, 0.045),
                         (0.050, rail_y + 0.08, 0.048), mats["frame"], carriage, bevel=0.006)
        sled_objs.append(g.name)
    sled_objs.append(cross.name)

    seat = _beveled_box("Seat", (0.0, 0.13, 0.36), (0.44, 0.38, 0.075), mats["upholstery"], bevel=0.018)
    back = _beveled_box("Backrest", (0.0, 0.48, 0.60), (0.46, 0.088, 0.68), mats["upholstery"], bevel=0.020)
    back.rotation_euler.x = -math.radians(backrest_deg)

    ped = _beveled_box("Seat pedestal", (0.0, 0.13, 0.18), (0.12, 0.09, 0.25), mats["frame"], bevel=0.008)
    back_strut = tube("Backrest strut", [(0.0, 0.50, 0.055), (0.0, 0.64, 0.52)], 0.028, mats["frame"])
    back_strut.data.use_fill_caps = True
    frame_objs.extend((ped.name, back_strut.name))

    return {
        "rack": rack, "carriage": carriage, "platform": platform, "plate_pivot": plate_pivot,
        "seat": seat, "backrest": back, "frame": frame_objs, "sled": sled_objs,
    }


def create_pullup_rig(bar_z=2.36, handle_radius=0.016, width=1.18, mats=None):
    """Commercial freestanding pull-up frame with unobstructed sightline and straight bar along X."""
    mats = mats or studio_materials()
    root = _empty("Pull-up rig")
    half_x = width / 2.0
    frame_objs = []
    # Straight knurled-style chrome pull-up bar along world X at (0, 0, bar_z)
    bar = _cyl_x("Pull-up bar", handle_radius, width + 0.04, (0.0, 0.0, bar_z),
                 mats["chrome"], root, verts=48, bevel=0.002)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        post = _beveled_box(f"Pull-up post.{side}", (sign * half_x, 0.0, 0.04 + (bar_z - 0.02) / 2.0),
                            (0.064, 0.064, bar_z - 0.02), mats["frame"], root, bevel=0.007)
        cap = _beveled_box(f"Pull-up cap.{side}", (sign * half_x, 0.0, bar_z + 0.025),
                           (0.076, 0.076, 0.056), mats["frame"], root, bevel=0.007)
        base = _beveled_box(f"Pull-up foot.{side}", (sign * half_x, 0.04, 0.036),
                            (0.068, 0.96, 0.064), mats["frame"], root, bevel=0.007)
        frame_objs.extend((post.name, cap.name, base.name))
        for lbl, fy in (("front", -0.43), ("rear", 0.51)):
            _beveled_box(f"Pull-up pad.{side}.{lbl}", (sign * half_x, fy, 0.015),
                         (0.088, 0.095, 0.030), mats["rubber"], root, bevel=0.005)
        brace = tube(f"Pull-up brace.{side}", [(sign * half_x, 0.44, 0.055), (sign * half_x, 0.0, 0.72)],
                     0.022, mats["frame"])
        brace.data.use_fill_caps = True
        brace.parent = root
        frame_objs.append(brace.name)
    rear_bar = _beveled_box("Pull-up rear cross", (0.0, 0.46, 0.038),
                            (width + 0.06, 0.062, 0.062), mats["frame"], root, bevel=0.007)
    frame_objs.append(rear_bar.name)
    return {"root": root, "bar": bar, "frame": frame_objs}
