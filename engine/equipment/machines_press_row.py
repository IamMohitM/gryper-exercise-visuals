"""Chest press and chest-supported row machines."""
import math

from mathutils import Matrix, Vector

from equipment import _beveled_box, _cyl_x, _cyl_z, _empty, studio_materials
from cable_machines import _cyl_y, _weight_stack


def _foot(name, pos, mats, parent):
    return _beveled_box(name, pos, (0.084, 0.095, 0.030), mats["rubber"], parent, bevel=0.005)


def _lever_world_rot(sign, conv_rad, theta):
    return Matrix.Rotation(-sign * conv_rad, 3, "Z") @ Matrix.Rotation(theta, 3, "X")


def chest_press_handle_pose(pivot_x, pivot_y, pivot_z, conv_rad, lever_len, handle_in_x, theta, side, grip_yaw_deg=20.0):
    """Exact world centre and horizontal axis for one converging chest-press handle at lever angle `theta`."""
    sign = 1.0 if side == "L" else -1.0
    p = Vector((sign * pivot_x, pivot_y, pivot_z))
    rot = _lever_world_rot(sign, conv_rad, theta)
    gy = math.radians(grip_yaw_deg)
    centre = p + rot @ Vector((sign * handle_in_x, 0.0, lever_len))
    axis = (rot @ Vector((math.cos(gy), sign * math.sin(gy), 0.0))).normalized()
    return centre, axis, rot


def row_handle_centre(pivot_x, pivot_y, pivot_z, div_rad, lever_len, handle_in_x, theta, side):
    """Exact world centre for one diverging row handle clevis at lever angle `theta`."""
    sign = 1.0 if side == "L" else -1.0
    p = Vector((sign * pivot_x, pivot_y, pivot_z))
    rot = _lever_world_rot(sign, div_rad, theta)
    return p + rot @ Vector((sign * handle_in_x, 0.0, lever_len)), rot


def create_chest_press_machine(
    seat_top_z=0.47, seat_y=-0.02, back_deg=8.0, back_origin=(0.0, 0.14, 0.49), back_len=0.78,
    pivot_x=0.50, pivot_y=-0.29, pivot_z=0.22, conv_deg=9.0, lever_len=0.78,
    handle_in_x=-0.105, handle_radius=0.0155, grip_yaw_deg=20.0, mats=None,
):
    """Selectorized Converging Machine Chest Press: rear tower behind the backrest and two low-pivot levers beside the
    seat, so nothing crosses the chest or face from the front."""
    mats = mats or studio_materials()
    root = _empty("ChestPress machine")
    static_objs, moving_objs = [], []

    tower_y = back_origin[1] + 0.64
    tower_h, rail_x = 1.66, 0.36
    base_front_y, base_rear_y = pivot_y - 0.05, tower_y + 0.22
    base_cy, base_len = 0.5 * (base_front_y + base_rear_y), base_rear_y - base_front_y

    # Floor base rails & rubber feet (ends under front of seat so athlete's feet plant cleanly on open floor)
    for side, sx in (("L", rail_x), ("R", -rail_x)):
        static_objs.append(_beveled_box(f"ChestPress base.{side}", (sx, base_cy, 0.032),
                                        (0.060, base_len, 0.060), mats["frame"], root, bevel=0.007).name)
        for lbl, fy in (("front", base_front_y + 0.03), ("rear", base_rear_y - 0.03)):
            static_objs.append(_foot(f"ChestPress foot.{side}.{lbl}", (sx, fy, 0.015), mats, root).name)
    for lbl, cy in (("front", seat_y - 0.06), ("mid", seat_y + 0.14), ("rear", tower_y)):
        static_objs.append(_beveled_box(f"ChestPress cross.{lbl}", (0.0, cy, 0.032),
                                        (2.0 * rail_x + 0.06, 0.060, 0.060), mats["frame"], root, bevel=0.007).name)

    # Seat pad & pedestal (cleanly ahead of weight stack bay)
    seat_h = 0.072
    seat = _beveled_box("ChestPress seat", (0.0, seat_y, seat_top_z - seat_h / 2.0),
                        (0.36, 0.38, seat_h), mats["upholstery"], root, bevel=0.016)
    beam_z = seat_top_z - seat_h - 0.028
    post_y = back_origin[1] + 0.14
    seat_beam_len = (post_y - (seat_y - 0.10)) + 0.06
    static_objs.append(_beveled_box("ChestPress seat beam", (0.0, 0.5 * (seat_y - 0.10 + post_y), beam_z),
                                    (0.072, seat_beam_len, 0.058), mats["frame"], root, bevel=0.006).name)
    post_h = beam_z - 0.05
    static_objs.append(_beveled_box("ChestPress seat post", (0.0, seat_y + 0.04, 0.05 + post_h / 2.0),
                                    (0.066, 0.066, post_h + 0.02), mats["frame"], root, bevel=0.006).name)
    static_objs.append(_beveled_box("ChestPress back post", (0.0, post_y, 0.05 + post_h / 2.0),
                                    (0.066, 0.066, post_h + 0.02), mats["frame"], root, bevel=0.006).name)

    # Tall backrest pad + contoured headrest cushion & structural spine + twin side braces to tower.L/R (clear of stack!)
    pad_t = 0.068
    back_root = _empty("ChestPress back pivot", root, back_origin)
    back_root.rotation_euler.x = -math.radians(back_deg)
    backrest = _beveled_box("ChestPress backrest", (0.0, pad_t / 2.0, back_len / 2.0),
                            (0.31, pad_t, back_len), mats["upholstery"], back_root, bevel=0.018)
    head_pad = _beveled_box("ChestPress headrest", (0.0, 0.012, back_len - 0.105),
                            (0.24, 0.084, 0.20), mats["upholstery"], back_root, bevel=0.016)
    back_spine = _beveled_box("ChestPress back spine", (0.0, pad_t + 0.026, back_len * 0.48),
                              (0.072, 0.052, back_len * 0.90), mats["frame"], back_root, bevel=0.006)
    static_objs.extend((head_pad.name, back_spine.name))

    rad = math.radians(back_deg)
    for lbl, frac in (("low", 0.20), ("high", 0.68)):
        p_back = Vector(back_origin) + Vector((0.0, math.sin(rad) * back_len * frac + pad_t + 0.04,
                                               math.cos(rad) * back_len * frac))
        static_objs.append(_beveled_box(f"ChestPress back cross.{lbl}", (0.0, p_back.y, p_back.z),
                                        (0.48, 0.052, 0.052), mats["frame"], root, bevel=0.005).name)
        span = abs(tower_y - p_back.y) + 0.06
        for side, sx in (("L", 0.22), ("R", -0.22)):
            static_objs.append(_beveled_box(f"ChestPress side brace.{lbl}.{side}",
                                            (sx, 0.5 * (p_back.y + tower_y), p_back.z),
                                            (0.050, span, 0.050), mats["frame"], root, bevel=0.005).name)

    # Rear weight stack tower behind athlete (bay between tower.L and tower.R 100% open for moving plates)
    for side, sx in (("L", 0.22), ("R", -0.22)):
        static_objs.append(_beveled_box(f"ChestPress tower.{side}", (sx, tower_y, 0.04 + tower_h / 2.0),
                                        (0.062, 0.062, tower_h), mats["frame"], root, bevel=0.007).name)
    static_objs.append(_beveled_box("ChestPress tower top", (0.0, tower_y, tower_h + 0.03),
                                    (0.54, 0.088, 0.072), mats["frame"], root, bevel=0.008).name)
    stack_carrier, stack_objs = _weight_stack("ChestPress", 0.0, tower_y, 0.06, tower_h - 0.14, mats, root, plates=10)

    pulley_z = tower_h - 0.045
    static_objs.append(_cyl_x("ChestPress top pulley", 0.052, 0.026, (0.0, tower_y, pulley_z),
                              mats["rubber"], root, verts=28, bevel=0.003).name)
    stack_cable = _cyl_z("ChestPress stack cable", 0.0045, 1.0, (0.0, tower_y, 1.0),
                         mats["rubber"], root, verts=14, bevel=0.0)

    conv_rad = math.radians(conv_deg)
    gy = math.radians(grip_yaw_deg)
    pivots, handles = {}, {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        px = sign * pivot_x
        # Outrigger from the base rail and a short post carry each lever pivot.
        static_objs.append(_beveled_box(f"ChestPress outrigger.{side}", (sign * 0.5 * (rail_x + pivot_x), pivot_y, 0.032),
                                        (pivot_x - rail_x + 0.06, 0.064, 0.060), mats["frame"], root, bevel=0.007).name)
        static_objs.append(_beveled_box(f"ChestPress pivot post.{side}", (px, pivot_y, 0.5 * pivot_z),
                                        (0.064, 0.068, pivot_z), mats["frame"], root, bevel=0.006).name)
        static_objs.append(_foot(f"ChestPress foot.{side}.pivot", (px, pivot_y, 0.015), mats, root).name)
        hub = _cyl_x(f"ChestPress pivot hub.{side}", 0.044, 0.088, (px, pivot_y, pivot_z),
                     mats["chrome"], root, verts=28, bevel=0.004)
        hub.rotation_euler.z = -sign * conv_rad
        static_objs.append(hub.name)

        piv = _empty(f"ChestPress lever pivot.{side}", root, (px, pivot_y, pivot_z))
        piv.rotation_mode = "QUATERNION"
        piv.rotation_quaternion = _lever_world_rot(sign, conv_rad, 0.0).to_quaternion()

        arm = _beveled_box(f"ChestPress lever arm.{side}", (0.0, 0.0, lever_len / 2.0),
                           (0.042, 0.046, lever_len + 0.04), mats["frame"], piv, bevel=0.006)
        grip_len = 0.175
        hx_c = sign * handle_in_x
        outer_end = Vector((hx_c, 0.0, lever_len)) + Vector((sign * math.cos(gy), math.sin(gy), 0.0)) * (grip_len / 2.0)
        stub_vec = outer_end - Vector((0.0, 0.0, lever_len))
        stub = _beveled_box(f"ChestPress handle mount.{side}", Vector((0.0, 0.0, lever_len)) + stub_vec * 0.5,
                            (max(0.036, stub_vec.length + 0.02), 0.036, 0.036), mats["frame"], piv, bevel=0.005)
        stub.rotation_euler.z = math.atan2(stub_vec.y, stub_vec.x)
        grip = _cyl_x(f"ChestPress grip.{side}", handle_radius, grip_len,
                      (hx_c, 0.0, lever_len), mats["rubber"], piv, verts=36, bevel=0.002)
        grip.rotation_euler.z = sign * gy
        cap_pos = Vector((hx_c, 0.0, lever_len)) - Vector((sign * math.cos(gy), math.sin(gy), 0.0)) * (grip_len / 2.0 + 0.006)
        cap_in = _cyl_x(f"ChestPress grip cap.{side}", handle_radius + 0.004, 0.016,
                        cap_pos, mats["chrome"], piv, verts=24, bevel=0.002)
        cap_in.rotation_euler.z = sign * gy
        pivots[side], handles[side] = piv, grip
        moving_objs.extend((arm.name, stub.name, cap_in.name))

    return {
        "root": root, "seat": seat, "back_root": back_root, "backrest": backrest,
        "pivots": pivots, "handles": handles, "stack": stack_carrier, "stack_cable": stack_cable,
        "top_pulley_pos": Vector((0.0, tower_y, pulley_z)),
        "static_objs": static_objs, "moving_objs": moving_objs, "stack_objs": stack_objs,
    }


def create_row_machine(
    seat_top_z=0.46, seat_y=0.02, chest_deg=6.0, chest_origin=(0.0, -0.22, 0.72), chest_len=0.34,
    pivot_x=0.38, pivot_y=-0.42, pivot_z=0.22, div_deg=11.0, lever_len=0.72,
    handle_in_x=-0.16, handle_radius=0.0155, mats=None,
):
    """Selectorized Chest-Supported Seated Machine Row: -X weight stack, chest pad, low-pivot diverging levers."""
    mats = mats or studio_materials()
    root = _empty("RowMachine machine")
    static_objs, moving_objs = [], []

    tower_x, tower_y, tower_h = -0.84, -0.58, 1.44
    base_front_y, base_rear_y = -0.78, seat_y + 0.28
    base_cy, base_len = 0.5 * (base_front_y + base_rear_y), base_rear_y - base_front_y

    # Wide side rails outside knees/feet + crossbeams behind heels and ahead of toes (shins 100% open)
    for side, sx in (("L", pivot_x), ("R", -pivot_x)):
        static_objs.append(_beveled_box(f"RowMachine base.{side}", (sx, base_cy, 0.032),
                                        (0.060, base_len, 0.060), mats["frame"], root, bevel=0.007).name)
        for lbl, fy in (("front", base_front_y + 0.03), ("rear", base_rear_y - 0.03)):
            static_objs.append(_foot(f"RowMachine foot.{side}.{lbl}", (sx, fy, 0.015), mats, root).name)
    for lbl, cy in (("front", base_front_y + 0.04), ("mid", seat_y - 0.08), ("rear", base_rear_y - 0.04)):
        static_objs.append(_beveled_box(f"RowMachine cross.{lbl}", (0.0, cy, 0.032),
                                        (2.0 * pivot_x + 0.06, 0.060, 0.060), mats["frame"], root, bevel=0.007).name)

    # Seat pad & pedestal
    seat_h = 0.072
    seat = _beveled_box("RowMachine seat", (0.0, seat_y, seat_top_z - seat_h / 2.0),
                        (0.36, 0.36, seat_h), mats["upholstery"], root, bevel=0.016)
    seat_post_h = seat_top_z - seat_h - 0.05
    static_objs.append(_beveled_box("RowMachine seat beam", (0.0, seat_y - 0.02, seat_top_z - seat_h - 0.022),
                                    (0.14, 0.30, 0.044), mats["frame"], root, bevel=0.006).name)
    static_objs.append(_beveled_box("RowMachine seat post", (0.0, seat_y - 0.06, 0.05 + seat_post_h / 2.0),
                                    (0.066, 0.066, seat_post_h + 0.02), mats["frame"], root, bevel=0.006).name)

    # Chest pad & central spine/mast (narrow x=0, rises from front crossbeam clear of knees & shins)
    pad_t = 0.068
    chest_root = _empty("RowMachine chest pivot", root, chest_origin)
    chest_root.rotation_euler.x = math.radians(chest_deg)
    chest_pad = _beveled_box("RowMachine chest pad", (0.0, -pad_t / 2.0, chest_len / 2.0),
                             (0.24, pad_t, chest_len), mats["upholstery"], chest_root, bevel=0.018)
    chest_plate = _beveled_box("RowMachine chest plate", (0.0, -pad_t - 0.022, chest_len * 0.45),
                               (0.074, 0.044, chest_len * 0.80), mats["frame"], chest_root, bevel=0.006)
    static_objs.append(chest_plate.name)

    mast_y = base_front_y + 0.16
    mast_top = Vector(chest_origin) + Vector((0.0, -pad_t - 0.03, chest_len * 0.42))
    mast_h = mast_top.z - 0.04
    static_objs.append(_beveled_box("RowMachine chest mast", (0.0, mast_y, 0.04 + mast_h / 2.0),
                                    (0.062, 0.062, mast_h + 0.03), mats["frame"], root, bevel=0.007).name)
    arm_span = abs(mast_top.y - mast_y) + 0.06
    static_objs.append(_beveled_box("RowMachine chest arm", (0.0, 0.5 * (mast_top.y + mast_y), mast_top.z),
                                    (0.058, arm_span, 0.056), mats["frame"], root, bevel=0.006).name)
    static_objs.append(_beveled_box("RowMachine center rail", (0.0, 0.5 * (base_front_y + 0.04 + seat_y - 0.06), 0.032),
                                    (0.060, abs((seat_y - 0.06) - (base_front_y + 0.04)) + 0.06, 0.060), mats["frame"], root, bevel=0.006).name)

    # -X Weight stack tower (out of hero, side, and front sightlines)
    for side, dx in (("L", 0.22), ("R", -0.22)):
        static_objs.append(_beveled_box(f"RowMachine tower.{side}", (tower_x + dx, tower_y, 0.04 + tower_h / 2.0),
                                        (0.060, 0.060, tower_h), mats["frame"], root, bevel=0.007).name)
    static_objs.append(_beveled_box("RowMachine tower top", (tower_x, tower_y, tower_h + 0.03),
                                    (0.54, 0.086, 0.070), mats["frame"], root, bevel=0.008).name)
    for lbl, dy in (("front", -0.18), ("rear", 0.18)):
        ty = tower_y + dy
        static_objs.append(_beveled_box(f"RowMachine tower bridge.{lbl}", (0.5 * (tower_x - 0.22 - pivot_x), ty, 0.032),
                                        (abs((tower_x - 0.22) - (-pivot_x)) + 0.06, 0.058, 0.058),
                                        mats["frame"], root, bevel=0.006).name)
        static_objs.append(_foot(f"RowMachine tower foot.{lbl}", (tower_x - 0.22, ty, 0.015), mats, root).name)
    static_objs.append(_beveled_box("RowMachine tower tie", (tower_x - 0.22, tower_y, 0.032),
                                    (0.060, 0.44, 0.060), mats["frame"], root, bevel=0.006).name)
    static_objs.append(_cyl_y("RowMachine top pulley", 0.050, 0.026, (tower_x, tower_y, tower_h - 0.06),
                              mats["rubber"], root, verts=28, bevel=0.003).name)
    stack_carrier, stack_objs = _weight_stack("RowMachine", tower_x, tower_y, 0.06, tower_h - 0.16, mats, root, plates=10)
    stack_cable = _cyl_z("RowMachine stack cable", 0.0045, 1.0, (tower_x, tower_y, 1.0),
                         mats["rubber"], root, verts=14, bevel=0.0)

    # Twin low-pivot diverging lever arms + swiveling D-yoke neutral-grip handles
    div_rad = math.radians(div_deg)
    pivots, handle_pivots, handles = {}, {}, {}
    st_h = pivot_z - 0.04
    for side, sign in (("L", 1.0), ("R", -1.0)):
        px = sign * pivot_x
        static_objs.append(_beveled_box(f"RowMachine pivot post.{side}", (px, pivot_y, 0.04 + st_h / 2.0),
                                        (0.064, 0.064, st_h + 0.04), mats["frame"], root, bevel=0.007).name)
        hub = _cyl_x(f"RowMachine pivot hub.{side}", 0.044, 0.088, (px, pivot_y, pivot_z),
                     mats["chrome"], root, verts=28, bevel=0.004)
        hub.rotation_euler.z = -sign * div_rad
        static_objs.append(hub.name)

        piv = _empty(f"RowMachine lever pivot.{side}", root, (px, pivot_y, pivot_z))
        piv.rotation_mode = "QUATERNION"
        piv.rotation_quaternion = _lever_world_rot(sign, div_rad, 0.0).to_quaternion()

        arm = _beveled_box(f"RowMachine lever arm.{side}", (0.0, 0.0, lever_len / 2.0),
                           (0.042, 0.046, lever_len + 0.04), mats["frame"], piv, bevel=0.006)
        ear = _beveled_box(f"RowMachine lever ear.{side}", (0.0, -0.048, lever_len),
                           (0.040, 0.112, 0.038), mats["frame"], piv, bevel=0.005)
        in_bar = _beveled_box(f"RowMachine handle arm.{side}", (sign * handle_in_x * 0.5, -0.096, lever_len),
                              (abs(handle_in_x) + 0.04, 0.034, 0.034), mats["frame"], piv, bevel=0.005)
        pin = _cyl_y(f"RowMachine handle pin.{side}", 0.013, 0.030, (sign * handle_in_x, -0.082, lever_len),
                     mats["chrome"], piv, verts=20, bevel=0.002)

        hpiv = _empty(f"RowMachine handle pivot.{side}", piv, (sign * handle_in_x, 0.0, lever_len))
        hpiv.rotation_mode = "QUATERNION"
        grip_len = 0.165
        grip = _cyl_z(f"RowMachine grip.{side}", handle_radius, grip_len, (0.0, 0.0, 0.0),
                      mats["rubber"], hpiv, verts=36, bevel=0.002)
        # Front-looping D-yoke clears wrapped fingers (>25 mm front gap) and leaves rear (+Y) & inner sides open
        yoke_f = _beveled_box(f"RowMachine handle yoke.{side}", (0.0, -0.072, 0.0),
                              (0.024, 0.024, grip_len + 0.034), mats["frame"], hpiv, bevel=0.004)
        for lbl, sz in (("top", grip_len / 2.0 + 0.011), ("bot", -grip_len / 2.0 - 0.011)):
            cap = _beveled_box(f"RowMachine handle tab.{side}.{lbl}", (0.0, -0.037, sz),
                               (0.026, 0.092, 0.018), mats["chrome"], hpiv, bevel=0.003)
            moving_objs.append(cap.name)

        pivots[side], handle_pivots[side], handles[side] = piv, hpiv, grip
        moving_objs.extend((arm.name, ear.name, in_bar.name, pin.name, yoke_f.name))

    # Drive bridge from -X pivot post to weight stack tower
    static_objs.append(_beveled_box("RowMachine drive link", (0.5 * (-pivot_x + tower_x + 0.22), 0.5 * (pivot_y + tower_y), pivot_z),
                                    (abs(-pivot_x - (tower_x + 0.22)) + 0.06, 0.048, 0.048), mats["frame"], root, bevel=0.005).name)

    return {
        "root": root, "seat": seat, "chest_root": chest_root, "chest_pad": chest_pad,
        "pivots": pivots, "handle_pivots": handle_pivots, "handles": handles,
        "stack": stack_carrier, "stack_cable": stack_cable,
        "top_pulley_pos": Vector((tower_x, tower_y, tower_h - 0.06)),
        "static_objs": static_objs, "moving_objs": moving_objs, "stack_objs": stack_objs,
    }


def _world_aabb(obj, graph=None):
    ev = obj.evaluated_get(graph) if graph is not None else obj
    pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def _aabb_hit(a0, a1, b0, b1, pad=0.015):
    return all(a0[i] <= b1[i] + pad and a1[i] >= b0[i] - pad for i in range(3))


def box_face_gap(scene, graph, pad_obj, axis_idx, sign, groups=None, idx_cache=None):
    """Exact minimum signed distance from evaluated body/garment vertices to a box pad face (NumPy)."""
    import numpy as np
    half, inv, best = pad_obj.dimensions[axis_idx] / 2.0, pad_obj.matrix_world.inverted(), None
    for name in ("body.surface.continuous-candidate", "clothing.shorts.fitted", "clothing.sports_bra.fitted"):
        obj = scene.objects.get(name)
        if obj is None:
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            n = len(mesh.vertices)
            if not n:
                continue
            buf = np.empty(n * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", buf)
            pts = buf.reshape((n, 3))
            if groups is not None and name.startswith("body"):
                key = (name, frozenset(groups), n)
                idx = None if idx_cache is None else idx_cache.get(key)
                if idx is None:
                    keep = {g.index for g in obj.vertex_groups if g.name in groups}
                    idx = np.fromiter((v.index for v in mesh.vertices
                                       if any(g.group in keep and g.weight > 0.35 for g in v.groups)), dtype=np.int32)
                    if idx_cache is not None:
                        idx_cache[key] = idx
                pts = pts[idx]
            if not len(pts):
                continue
            xf = inv @ ev.matrix_world
            loc = pts @ np.array(xf.to_3x3(), dtype=np.float64).T + np.array(xf.translation, dtype=np.float64)
            mask = np.ones(len(loc), dtype=bool)
            for i in range(3):
                if i != axis_idx:
                    mask &= np.abs(loc[:, i]) <= pad_obj.dimensions[i] / 2.0 + 0.015
            if not np.any(mask):
                continue
            d = sign * loc[mask, axis_idx] - half
            d = d[(d > -0.20) & (d < 0.20)]
            if len(d):
                cur = float(d.min())
                best = cur if best is None or cur < best else best
        finally:
            ev.to_mesh_clear()
    return best


def check_overlaps_fast(scene, graph, static_names, moving_names, cache):
    """Exact skin/shorts/bra BVH overlap count with mathematically sound world-AABB pruning."""
    from machines_lower import _world_bvh
    body = scene.objects["body.surface.continuous-candidate"]
    shorts, bra = scene.objects.get("clothing.shorts.fitted"), scene.objects.get("clothing.sports_bra.fitted")
    b0, b1 = _world_aabb(body, graph)
    for g_obj in (shorts, bra):
        if g_obj is not None:
            g0, g1 = _world_aabb(g_obj, graph)
            b0 = Vector((min(b0.x, g0.x), min(b0.y, g0.y), min(b0.z, g0.z)))
            b1 = Vector((max(b1.x, g1.x), max(b1.y, g1.y), max(b1.z, g1.z)))
    trees = (_world_bvh(body, graph), _world_bvh(shorts, graph) if shorts else None, _world_bvh(bra, graph) if bra else None)
    hits = {}
    for is_static, names in ((True, static_names), (False, moving_names)):
        for name in names:
            obj = scene.objects.get(name)
            if obj is None:
                continue
            if not _aabb_hit(*_world_aabb(obj, graph), b0, b1):
                hits[name] = {"skinPairs": 0, "shortsPairs": 0, "braPairs": 0}
                continue
            t = cache.setdefault(name, _world_bvh(obj, graph)) if is_static else _world_bvh(obj, graph)
            hits[name] = {"skinPairs": len(t.overlap(trees[0])),
                          "shortsPairs": len(t.overlap(trees[1])) if trees[1] else 0,
                          "braPairs": len(t.overlap(trees[2])) if trees[2] else 0}
    return hits

