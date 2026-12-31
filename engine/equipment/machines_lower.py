"""Leg extension, standing calf raise and hip thrust machines."""
import math


from equipment import _beveled_box, _cyl_x, _cyl_z, _empty, create_olympic_plate, studio_materials
from cable_machines import _cyl_y, _weight_stack


def _base_foot(name, pos, mats, parent):
    return _beveled_box(name, pos, (0.084, 0.095, 0.030), mats["rubber"], parent, bevel=0.005)


def create_leg_extension_machine(seat_top_z=0.62, seat_front_y=-0.34, seat_rear_y=0.10,
                                 backrest_deg=12.0, back_cx_y=0.16, back_cx_z=0.92,
                                 knee_axis_y=-0.42, knee_axis_z=0.68, lever_radius=0.35,
                                 roller_radius=0.052, handle_y=-0.16, handle_z=0.58,
                                 handle_half_x=0.255, handle_radius=0.0155, handle_tilt_deg=58.0, mats=None):
    """Commercial Leg Extension: reclined seat, side handles, -X pivot/cam/weight stack, front shin roller."""
    mats = mats or studio_materials()
    root = _empty("LegExt machine")
    frame_objs = []

    seat_len = seat_rear_y - seat_front_y
    seat_cy = 0.5 * (seat_front_y + seat_rear_y)
    seat_h = 0.078
    base_front_y, base_rear_y = knee_axis_y - 0.14, back_cx_y + 0.34
    base_cy, base_len = 0.5 * (base_front_y + base_rear_y), base_rear_y - base_front_y

    for side, sx in (("L", 0.28), ("R", -0.28)):
        r = _beveled_box(f"LegExt base.{side}", (sx, base_cy, 0.032), (0.060, base_len, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(r.name)
        for lbl, fy in (("front", base_front_y + 0.03), ("rear", base_rear_y - 0.03)):
            frame_objs.append(_base_foot(f"LegExt foot.{side}.{lbl}", (sx, fy, 0.015), mats, root).name)
    for lbl, cy in (("front", knee_axis_y), ("mid", seat_cy), ("rear", base_rear_y - 0.06)):
        frame_objs.append(_beveled_box(f"LegExt cross.{lbl}", (0.0, cy, 0.032), (0.60, 0.058, 0.058), mats["frame"], root, bevel=0.007).name)

    seat = _beveled_box("LegExt seat", (0.0, seat_cy, seat_top_z - seat_h / 2.0), (0.40, seat_len, seat_h), mats["upholstery"], root, bevel=0.018)
    beam_z = seat_top_z - seat_h - 0.028
    frame_objs.append(_beveled_box("LegExt seat beam", (0.0, seat_cy + 0.06, beam_z), (0.14, seat_len + 0.02, 0.052), mats["frame"], root, bevel=0.006).name)
    leg_h = beam_z - 0.05
    for lbl, cy in (("front", seat_front_y + 0.10), ("rear", seat_rear_y - 0.02)):
        frame_objs.append(_beveled_box(f"LegExt seat post.{lbl}", (0.0, cy, 0.05 + leg_h / 2.0), (0.068, 0.068, leg_h), mats["frame"], root, bevel=0.006).name)

    backrest = _beveled_box("LegExt backrest", (0.0, back_cx_y, back_cx_z), (0.36, 0.078, 0.50), mats["upholstery"], root, bevel=0.018)
    rad = math.radians(backrest_deg)
    backrest.rotation_euler.x = -rad
    sp_y, sp_z = back_cx_y + 0.062 * math.cos(rad), back_cx_z - 0.062 * math.sin(rad)
    back_spine = _beveled_box("LegExt back spine", (0.0, sp_y, sp_z - 0.05), (0.070, 0.052, 0.54), mats["frame"], root, bevel=0.006)
    back_spine.rotation_euler.x = -rad
    post_y, post_h = base_rear_y - 0.06, back_cx_z - 0.06
    back_post = _beveled_box("LegExt back post", (0.0, post_y, 0.05 + post_h / 2.0), (0.066, 0.066, post_h), mats["frame"], root, bevel=0.006)
    back_tie = _beveled_box("LegExt back tie", (0.0, 0.5 * (sp_y + post_y), back_cx_z - 0.14), (0.062, abs(post_y - sp_y) + 0.08, 0.058), mats["frame"], root, bevel=0.006)
    frame_objs.extend((back_spine.name, back_post.name, back_tie.name))

    handles = {}
    tilt = math.radians(handle_tilt_deg)
    axis_y, axis_z = -math.sin(tilt), math.cos(tilt)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        bx, bot_y, bot_z = sign * handle_half_x, handle_y - axis_y * 0.088, handle_z - axis_z * 0.088
        arm = _beveled_box(f"LegExt handle arm.{side}", (sign * handle_half_x * 0.52, bot_y, beam_z), (handle_half_x * 1.04, 0.044, 0.044), mats["frame"], root, bevel=0.005)
        stem_h = max(0.04, bot_z - beam_z)
        stem = _beveled_box(f"LegExt handle stem.{side}", (bx, bot_y, beam_z + stem_h / 2.0), (0.036, 0.036, stem_h + 0.02), mats["frame"], root, bevel=0.005)
        h = _cyl_z(f"LegExt grip.{side}", handle_radius, 0.175, (bx, handle_y, handle_z), mats["rubber"], root, verts=36, bevel=0.002)
        h.rotation_euler.x = tilt
        cap = _cyl_z(f"LegExt grip cap.{side}", handle_radius + 0.004, 0.016, (bx, handle_y + axis_y * 0.092, handle_z + axis_z * 0.092), mats["chrome"], root, verts=24, bevel=0.002)
        cap.rotation_euler.x = tilt
        handles[side] = h
        frame_objs.extend((arm.name, stem.name, cap.name))

    stanchion_x, st_h = -0.32, knee_axis_z - 0.05
    stanchion = _beveled_box("LegExt pivot stanchion", (stanchion_x, knee_axis_y, 0.05 + st_h / 2.0), (0.068, 0.068, st_h), mats["frame"], root, bevel=0.007)
    hub = _cyl_x("LegExt pivot hub", 0.056, 0.072, (stanchion_x, knee_axis_y, knee_axis_z), mats["chrome"], root, verts=32, bevel=0.004)
    cam = _cyl_x("LegExt cam wheel", 0.115, 0.024, (stanchion_x - 0.046, knee_axis_y, knee_axis_z), mats["plate"], root, verts=36, bevel=0.003)
    frame_objs.extend((stanchion.name, hub.name, cam.name))

    stack_x, stack_y, tower_h = -0.68, seat_cy + 0.06, 1.34
    for lbl, dy in (("front", -0.20), ("rear", 0.20)):
        frame_objs.append(_beveled_box(f"LegExt tower.{lbl}", (stack_x, stack_y + dy, 0.04 + tower_h / 2.0), (0.058, 0.058, tower_h), mats["frame"], root, bevel=0.006).name)
    t_cap = _beveled_box("LegExt tower top", (stack_x, stack_y, tower_h + 0.03), (0.076, 0.48, 0.058), mats["frame"], root, bevel=0.006)
    t_base = _beveled_box("LegExt tower base", (0.5 * (stack_x - 0.28), stack_y, 0.032), (abs(stack_x) - 0.16, 0.50, 0.058), mats["frame"], root, bevel=0.006)
    t_bridge = _beveled_box("LegExt stack bridge", (0.5 * (stack_x + stanchion_x), 0.5 * (stack_y + knee_axis_y), 0.36), (0.050, abs(stack_y - knee_axis_y) + 0.12, 0.050), mats["frame"], root, bevel=0.005)
    t_bridge.rotation_euler.z = math.atan2(stanchion_x - stack_x, stack_y - knee_axis_y)
    frame_objs.extend((t_cap.name, t_base.name, t_bridge.name))
    stack_carrier, stack_objs = _weight_stack("LegExt", stack_x, stack_y, 0.06, tower_h - 0.14, mats, root, plates=10)

    lever_pivot = _empty("LegExt lever pivot", root, (0.0, knee_axis_y, knee_axis_z))
    arm_x, init_rz = stanchion_x + 0.036, roller_radius + 0.050
    lever_arm = _beveled_box("LegExt lever arm", (arm_x, -lever_radius / 2.0, 0.0), (0.038, lever_radius + 0.06, 0.046), mats["frame"], lever_pivot, bevel=0.005)
    link = _beveled_box("LegExt roller link", (arm_x, -lever_radius, init_rz / 2.0), (0.038, 0.042, init_rz + 0.03), mats["frame"], lever_pivot, bevel=0.005)
    roller_bar = _cyl_x("LegExt roller bar", 0.016, abs(arm_x) + 0.24, (0.5 * (arm_x + 0.24), -lever_radius, init_rz), mats["chrome"], lever_pivot, verts=24, bevel=0.002)
    roller_pad = _cyl_x("LegExt shin roller", roller_radius, 0.44, (0.0, -lever_radius, init_rz), mats["upholstery"], lever_pivot, verts=36, bevel=0.014)
    lever_objs = [lever_arm.name, link.name, roller_bar.name, roller_pad.name]

    return {
        "root": root, "seat": seat, "backrest": backrest, "handles": handles,
        "lever_pivot": lever_pivot, "roller_pad": roller_pad, "roller_bar": roller_bar,
        "roller_link": link, "stack": stack_carrier, "frame": frame_objs,
        "lever_objs": lever_objs, "stack_objs": stack_objs,
    }


def create_standing_calf_raise_machine(step_top_z=0.145, step_y=-0.12, step_depth=0.22,
                                       sh_pad_x=0.145, sh_pad_y=-0.02, sh_pad_z=1.55,
                                       handle_half_x=0.215, handle_y=-0.22, handle_z=1.44,
                                       handle_radius=0.0155, handle_tilt_deg=0.0, mats=None):
    """Commercial Standing Calf Raise: raised step block, -X linear guide & weight stack, sliding shoulder pads + handles."""
    mats = mats or studio_materials()
    root = _empty("Calf machine")
    frame_objs = []

    tower_x = -0.72
    slide_x = -0.54
    tower_y = sh_pad_y + 0.14
    tower_h = sh_pad_z + 0.48

    # Open-sided floor base tying -X tower to raised step block
    for lbl, cy in (("front", step_y - 0.12), ("rear", tower_y + 0.20)):
        rail = _beveled_box(f"Calf base.{lbl}", (0.5 * (tower_x + 0.34), cy, 0.032),
                            (0.34 - tower_x + 0.08, 0.064, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(rail.name)
        for slbl, sx in (("L", 0.34), ("R", tower_x)):
            f = _base_foot(f"Calf foot.{lbl}.{slbl}", (sx, cy, 0.015), mats, root)
            frame_objs.append(f.name)
    for lbl, sx in (("right_tie", 0.32), ("mid_tie", -0.32), ("tower_tie", tower_x)):
        cy_mid = 0.5 * ((step_y - 0.12) + (tower_y + 0.20))
        span = (tower_y + 0.20) - (step_y - 0.12) + 0.06
        tb = _beveled_box(f"Calf tie.{lbl}", (sx, cy_mid, 0.032), (0.060, span, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(tb.name)

    # Raised step block (top at step_top_z) + front/side supports (rear edge open so heels drop freely)
    block_h = 0.056
    step = _beveled_box("Calf step block", (0.0, step_y, step_top_z - block_h / 2.0),
                        (0.56, step_depth, block_h), mats["plate"], root, bevel=0.012)
    sup_h = step_top_z - block_h - 0.05
    for side, sx in (("L", 0.22), ("R", -0.22)):
        leg = _beveled_box(f"Calf step leg.{side}", (sx, step_y - 0.03, 0.05 + sup_h / 2.0),
                           (0.060, step_depth - 0.05, sup_h + 0.02), mats["frame"], root, bevel=0.006)
        frame_objs.append(leg.name)
    step_cross = _beveled_box("Calf step cross", (0.0, step_y - 0.03, 0.032), (0.68, 0.060, 0.060), mats["frame"], root, bevel=0.006)
    frame_objs.append(step_cross.name)

    # -X Weight stack tower + twin linear chrome guide rods
    for lbl, dy in (("front", -0.20), ("rear", 0.20)):
        tp = _beveled_box(f"Calf tower.{lbl}", (tower_x, tower_y + dy, 0.04 + tower_h / 2.0),
                          (0.062, 0.062, tower_h), mats["frame"], root, bevel=0.007)
        rod = _cyl_z(f"Calf slide rod.{lbl}", 0.014, tower_h - 0.10,
                     (slide_x, tower_y + dy * 0.55, 0.06 + (tower_h - 0.10) / 2.0), mats["chrome"], root, verts=24, bevel=0.002)
        frame_objs.extend((tp.name, rod.name))
    t_cap = _beveled_box("Calf tower top", (0.5 * (tower_x + slide_x), tower_y, tower_h + 0.02),
                         (abs(tower_x - slide_x) + 0.14, 0.50, 0.064), mats["frame"], root, bevel=0.007)
    s_bot = _beveled_box("Calf slide base", (0.5 * (tower_x + slide_x), tower_y, 0.045),
                         (abs(tower_x - slide_x) + 0.12, 0.34, 0.056), mats["frame"], root, bevel=0.006)
    frame_objs.extend((t_cap.name, s_bot.name))
    stack_carrier, stack_objs = _weight_stack("Calf", tower_x, tower_y, 0.06, tower_h - 0.16, mats, root, plates=10)

    # Vertically sliding shoulder-pad carriage (arms end at pad front so head/face stay 100% open)
    carriage = _empty("Calf carriage", root, (0.0, 0.0, sh_pad_z))
    moving_objs = []
    pad_h = 0.074
    beam_y, beam_z = tower_y, pad_h + 0.026
    sleeve = _beveled_box("Calf carriage sleeve", (slide_x, beam_y, beam_z - 0.06), (0.088, 0.30, 0.24), mats["frame"], carriage, bevel=0.007)
    yoke = _beveled_box("Calf yoke beam", (0.5 * (slide_x + sh_pad_x + 0.04), beam_y, beam_z), (sh_pad_x + 0.04 - slide_x + 0.04, 0.062, 0.056), mats["frame"], carriage, bevel=0.007)
    gusset = _beveled_box("Calf yoke gusset", (slide_x + 0.12, beam_y, beam_z - 0.10), (0.24, 0.046, 0.048), mats["frame"], carriage, bevel=0.005)
    gusset.rotation_euler.y = -math.radians(32.0)
    moving_objs.extend((sleeve.name, yoke.name, gusset.name))

    pads, handles = {}, {}
    tilt = math.radians(handle_tilt_deg)
    ay, az = -math.sin(tilt), math.cos(tilt)
    h_loc_z = handle_z - sh_pad_z
    top_y, top_z = handle_y + ay * 0.082, h_loc_z + az * 0.082
    arm_front_y = sh_pad_y - 0.085
    arm_len, arm_cy = beam_y - arm_front_y + 0.04, 0.5 * (beam_y + arm_front_y)
    mount_y, mount_z = arm_front_y + 0.02, pad_h * 0.65
    for side, sign in (("L", 1.0), ("R", -1.0)):
        bx = sign * handle_half_x
        arm = _beveled_box(f"Calf pad arm.{side}", (sign * sh_pad_x, arm_cy, beam_z), (0.050, arm_len, 0.044), mats["frame"], carriage, bevel=0.006)
        pad = _beveled_box(f"Calf shoulder pad.{side}", (sign * sh_pad_x, sh_pad_y, pad_h / 2.0), (0.104, 0.24, pad_h), mats["upholstery"], carriage, bevel=0.020)
        h_arm = _beveled_box(f"Calf handle bar.{side}", (sign * 0.5 * (sh_pad_x + handle_half_x), mount_y, mount_z), (abs(handle_half_x - sh_pad_x) + 0.05, 0.036, 0.036), mats["frame"], carriage, bevel=0.005)
        dy_d, dz_d = top_y - mount_y, top_z - mount_z
        drop_len = math.hypot(dy_d, dz_d) + 0.02
        drop = _beveled_box(f"Calf handle drop.{side}", (bx, 0.5 * (mount_y + top_y), 0.5 * (mount_z + top_z)), (0.034, 0.034, drop_len), mats["frame"], carriage, bevel=0.005)
        drop.rotation_euler.x = math.atan2(dy_d, -dz_d)
        h = _cyl_z(f"Calf grip.{side}", handle_radius, 0.17, (bx, handle_y, h_loc_z), mats["rubber"], carriage, verts=36, bevel=0.002)
        h.rotation_euler.x = tilt
        cap = _cyl_z(f"Calf grip cap.{side}", handle_radius + 0.004, 0.016, (bx, handle_y - ay * 0.088, h_loc_z - az * 0.088), mats["chrome"], carriage, verts=24, bevel=0.002)
        cap.rotation_euler.x = tilt
        pads[side], handles[side] = pad, h
        moving_objs.extend((arm.name, pad.name, h_arm.name, drop.name, cap.name))

    return {
        "root": root, "step": step, "carriage": carriage, "pads": pads, "handles": handles,
        "stack": stack_carrier, "frame": frame_objs, "moving_objs": moving_objs, "stack_objs": stack_objs,
    }


def create_hip_thrust_machine(footplate_z=0.082, footplate_y=-0.62, back_pad_y=0.38,
                              back_pad_z=0.39, back_pad_radius=0.082, back_pad_width=0.42, pivot_y=0.66,
                              pivot_z=0.40, lever_len=0.72, hip_pad_radius=0.056,
                              handle_x=0.34, handle_y=0.14, handle_z=0.40,
                              handle_radius=0.0155, handle_tilt_deg=0.0, mats=None):
    """Commercial Machine Hip Thrust / Glute Drive: foot deck, padded upper-back roll, -X lever + Olympic plates, hip roller."""
    mats = mats or studio_materials()
    root = _empty("Thrust machine")
    frame_objs = []

    base_front_y = footplate_y - 0.24
    base_rear_y = pivot_y + 0.14
    base_cy = 0.5 * (base_front_y + base_rear_y)
    base_len = base_rear_y - base_front_y

    # Base rails (L at +0.34, R at -0.34, plus -X outrigger for lever pivot at -0.46)
    for side, sx in (("L", 0.34), ("R", -0.34)):
        r = _beveled_box(f"Thrust base.{side}", (sx, base_cy, 0.032), (0.062, base_len, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(r.name)
        for lbl, fy in (("front", base_front_y + 0.03), ("rear", base_rear_y - 0.03)):
            f = _base_foot(f"Thrust foot.{side}.{lbl}", (sx, fy, 0.015), mats, root)
            frame_objs.append(f.name)
    for lbl, cy in (("front", footplate_y), ("mid", back_pad_y), ("rear", pivot_y)):
        cb = _beveled_box(f"Thrust cross.{lbl}", (0.0, cy, 0.032), (0.74, 0.060, 0.060), mats["frame"], root, bevel=0.007)
        frame_objs.append(cb.name)

    # Wide steel footplate deck (top at footplate_z)
    fp_h = 0.036
    footplate = _beveled_box("Thrust footplate", (0.0, footplate_y, footplate_z - fp_h / 2.0),
                             (0.74, 0.44, fp_h), mats["plate"], root, bevel=0.008)
    for side, sx in (("L", 0.34), ("R", -0.34)):
        sup = _beveled_box(f"Thrust fp support.{side}", (sx, footplate_y, 0.052),
                           (0.062, 0.40, 0.036), mats["frame"], root, bevel=0.005)
        frame_objs.append(sup.name)

    # Padded cylindrical upper-back bolster & tucked twin rear uprights (keeps sides open for arms)
    back_pad = _cyl_x("Thrust back pad", back_pad_radius, back_pad_width, (0.0, back_pad_y, back_pad_z),
                      mats["upholstery"], root, verts=40, bevel=0.018)
    bp_y = back_pad_y + back_pad_radius + 0.020
    bp_h = back_pad_z - 0.04
    for side, sx in (("L", 0.14), ("R", -0.14)):
        post = _beveled_box(f"Thrust back post.{side}", (sx, bp_y, 0.04 + bp_h / 2.0),
                            (0.056, 0.056, bp_h + 0.02), mats["frame"], root, bevel=0.007)
        cradle = _beveled_box(f"Thrust back cradle.{side}", (sx, back_pad_y + back_pad_radius * 0.65, back_pad_z - 0.02),
                              (0.054, back_pad_radius + 0.04, 0.054), mats["frame"], root, bevel=0.005)
        brace = _beveled_box(f"Thrust back brace.{side}", (sx, 0.5 * (bp_y + pivot_y), 0.18),
                             (0.044, abs(pivot_y - bp_y) + 0.06, 0.044), mats["frame"], root, bevel=0.005)
        brace.rotation_euler.x = -math.radians(38.0)
        frame_objs.extend((post.name, cradle.name, brace.name))
    back_bar = _beveled_box("Thrust back crossbar", (0.0, bp_y, 0.032), (0.72, 0.056, 0.058), mats["frame"], root, bevel=0.006)
    frame_objs.append(back_bar.name)

    # Side stabilization handles (ergonomically tilted grips rising cleanly from side posts)
    handles = {}
    tilt = math.radians(handle_tilt_deg)
    ay, az = -math.sin(tilt), math.cos(tilt)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        bx = sign * handle_x
        bot_y = handle_y - ay * 0.082
        bot_z = handle_z - az * 0.082
        h_post_h = max(0.05, bot_z - 0.04)
        h_post = _beveled_box(f"Thrust handle post.{side}", (bx, bot_y, 0.04 + h_post_h / 2.0),
                              (0.044, 0.044, h_post_h + 0.02), mats["frame"], root, bevel=0.005)
        h_tie = _beveled_box(f"Thrust handle tie.{side}", (sign * 0.5 * (0.34 + handle_x), bot_y, 0.032),
                             (abs(handle_x - 0.34) + 0.08, 0.056, 0.058), mats["frame"], root, bevel=0.005)
        h = _cyl_z(f"Thrust grip.{side}", handle_radius, 0.165, (bx, handle_y, handle_z),
                   mats["rubber"], root, verts=36, bevel=0.002)
        h.rotation_euler.x = tilt
        cap = _cyl_z(f"Thrust grip cap.{side}", handle_radius + 0.004, 0.016,
                     (bx, handle_y + ay * 0.086, handle_z + az * 0.086), mats["chrome"], root, verts=24, bevel=0.002)
        cap.rotation_euler.x = tilt
        handles[side] = h
        frame_objs.extend((h_post.name, h_tie.name, cap.name))

    # -X Outrigger & Rear Pivot Upright for Hip Lever Arm (far outside right arm/handle)
    arm_x = -0.46
    out_rail = _beveled_box("Thrust pivot outrigger", (0.5 * (-0.34 + arm_x) - 0.02, pivot_y, 0.032),
                            (abs(arm_x) - 0.28, 0.14, 0.060), mats["frame"], root, bevel=0.006)
    out_foot = _base_foot("Thrust pivot foot", (arm_x, pivot_y, 0.015), mats, root)
    pv_h = pivot_z - 0.04
    pv_post = _beveled_box("Thrust pivot post", (arm_x, pivot_y, 0.04 + pv_h / 2.0),
                           (0.068, 0.068, pv_h + 0.04), mats["frame"], root, bevel=0.007)
    pv_hub = _cyl_x("Thrust pivot hub", 0.056, 0.090, (arm_x, pivot_y, pivot_z),
                    mats["chrome"], root, verts=32, bevel=0.004)
    frame_objs.extend((out_rail.name, out_foot.name, pv_post.name, pv_hub.name))

    # Animated Hip Thrust Lever Arm + Olympic Plates (-X) + Padded Hip Roller
    lever_pivot = _empty("Thrust lever pivot", root, (0.0, pivot_y, pivot_z))
    lever_arm = _beveled_box("Thrust lever arm", (arm_x + 0.04, -lever_len / 2.0, 0.0),
                             (0.046, lever_len + 0.06, 0.058), mats["frame"], lever_pivot, bevel=0.006)
    horn_y = -lever_len * 0.48
    horn = _cyl_x("Thrust weight horn", 0.024, 0.24, (arm_x - 0.08, horn_y, -0.02),
                  mats["chrome"], lever_pivot, verts=32, bevel=0.003)
    p0 = create_olympic_plate("Thrust weight plate.0", 0.185, 0.044, (arm_x - 0.06, horn_y, -0.02), lever_pivot, mats)
    p1 = create_olympic_plate("Thrust weight plate.1", 0.165, 0.036, (arm_x - 0.106, horn_y, -0.02), lever_pivot, mats)
    bar_len = abs(arm_x + 0.04) + 0.25
    hip_bar = _cyl_x("Thrust hip bar", 0.018, bar_len, (0.5 * ((arm_x + 0.04) + 0.25), -lever_len, 0.0),
                     mats["chrome"], lever_pivot, verts=28, bevel=0.002)
    hip_pad = _cyl_x("Thrust hip pad", hip_pad_radius, 0.48, (0.0, -lever_len, 0.0),
                     mats["upholstery"], lever_pivot, verts=40, bevel=0.015)
    lever_objs = [lever_arm.name, horn.name, p0.name, p1.name, hip_bar.name, hip_pad.name]

    return {
        "root": root, "footplate": footplate, "back_pad": back_pad, "handles": handles,
        "lever_pivot": lever_pivot, "hip_pad": hip_pad, "hip_bar": hip_bar,
        "frame": frame_objs, "lever_objs": lever_objs,
    }


def solve_grip_tilt(rig, grips, shoulder, grip_centre, pole, deg_range=(-55, 55)):
    """Find static handle tilt around world X (degrees) that minimizes neutral-grip wrist deviation."""
    from grip import hand_matrix
    from mannequin import two_bone
    from mathutils import Vector

    upper, lower = rig.data.bones["upper_arm.L"].length, rig.data.bones["forearm.L"].length
    best_deg, best_dev = 0.0, 999.0
    for deg in range(deg_range[0], deg_range[1] + 1, 2):
        rad = math.radians(deg)
        ba = Vector((0.0, -math.sin(rad), math.cos(rad))).normalized()
        palm, fore, ok, h_rot = Vector((-1.0, 0.0, 0.0)), (grip_centre - shoulder).normalized(), True, None
        for _ in range(4):
            h_rot = max((hand_matrix(grips["L"], ba * s, palm) for s in (1.0, -1.0)), key=lambda m: m.col[1].dot(fore))
            wrist = grip_centre - h_rot @ grips["L"]["centre"]
            if (wrist - shoulder).length >= (upper + lower) * 0.992:
                ok = False
                break
            fore = (wrist - two_bone(shoulder, wrist, upper, lower, pole)).normalized()
            palm = ba.cross(fore).normalized()
            if palm.x > 0:
                palm = -palm
        if ok and h_rot is not None:
            dev = math.degrees(h_rot.col[1].angle(fore))
            if dev < best_dev:
                best_dev, best_deg = dev, float(deg)
    return best_deg


def _world_bvh(obj, graph):
    from common import eval_bvh
    from mathutils.bvhtree import BVHTree

    m = obj.matrix_world
    if all(abs(m[i][j] - (1.0 if i == j else 0.0)) < 1e-6 for i in range(4) for j in range(4)):
        return BVHTree.FromObject(obj, graph)
    return eval_bvh(obj, graph)[0]


def check_equip_overlaps(scene, graph, static_names, moving_names, cache):
    """Exact skin/shorts/bra overlap count against every static (cached) and moving equipment mesh."""
    body = scene.objects["body.surface.continuous-candidate"]
    skin_tree = _world_bvh(body, graph)
    shorts = scene.objects.get("clothing.shorts.fitted")
    bra = scene.objects.get("clothing.sports_bra.fitted")
    shorts_tree = _world_bvh(shorts, graph) if shorts else None
    bra_tree = _world_bvh(bra, graph) if bra else None

    hits = {}
    for name in static_names:
        if name not in cache and name in scene.objects:
            cache[name] = _world_bvh(scene.objects[name], graph)
        t = cache.get(name)
        if t is not None:
            hits[name] = {
                "skinPairs": len(t.overlap(skin_tree)),
                "shortsPairs": len(t.overlap(shorts_tree)) if shorts_tree else 0,
                "braPairs": len(t.overlap(bra_tree)) if bra_tree else 0,
            }
    for name in moving_names:
        obj = scene.objects.get(name)
        if obj is not None:
            t = _world_bvh(obj, graph)
            hits[name] = {
                "skinPairs": len(t.overlap(skin_tree)),
                "shortsPairs": len(t.overlap(shorts_tree)) if shorts_tree else 0,
                "braPairs": len(t.overlap(bra_tree)) if bra_tree else 0,
            }
    return hits
