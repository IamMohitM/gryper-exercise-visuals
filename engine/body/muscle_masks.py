"""Reusable anatomical muscle-group masks for the reference body and shorts.

Group-level smooth feathered fields computed in rest space relative to the actual
reference skeleton. Edge feathering is visual presentation style, not measured EMG or
clinical anatomical segmentation. Covers all 28 muscle keys in catalogue-manifest.json.
"""
import bpy
from mathutils import Vector

from arm_frames import perpendicular

ALL_MUSCLE_KEYS = (
    "abs", "adductors", "biceps", "calves", "chest", "deltoids", "forearm",
    "frontDeltoid", "gluteal", "hamstring", "hipFlexors", "lowerAbs",
    "lowerBack", "lowerChest", "lowerTrapezius", "obliques", "quadriceps", "rearDeltoid",
    "rhomboids", "rotatorCuff", "serratus", "tibialis", "trapezius",
    "triceps", "upperAbs", "upperBack", "upperChest", "upperTrapezius",
)


def smooth(value):
    t = max(0.0, min(1.0, value))
    return t * t * (3.0 - 2.0 * t)


def ellipse(a, b, edge=0.34):
    return smooth((1.0 - a * a - b * b) / edge)


def _lower_trap_field(ax, dz_sh, back):
    progress = (-dz_sh - 0.035) / 0.245
    centre = 0.095 - 0.082 * progress
    width = 0.055 - 0.037 * progress
    return (back * smooth(progress / 0.22) * smooth((1.0 - progress) / 0.3)
            * smooth((width - abs(ax - centre)) / 0.018))


def _bone_proj(co, head, tail):
    axis = tail - head
    t = (co - head).dot(axis) / axis.length_squared
    centre = head + axis * t
    return t, centre, axis.normalized()


def _body_fields(co, normal, rig, weights):
    hip = rig.data.bones["spine"].head_local
    neck = rig.data.bones["spine"].tail_local
    sh_l = rig.data.bones["upper_arm.L"].head_local
    sh_r = rig.data.bones["upper_arm.R"].head_local
    # Normalize torso dimensions to reference male reference (torso=0.590 m, half-shoulder=0.197 m)
    # so all 27 masks stay byte-consistent on reference while scaling accurately onto the female mannequin.
    tz = max(0.35, neck.z - hip.z) / 0.5896
    tx = max(0.12, 0.5 * (sh_l.x - sh_r.x)) / 0.1972

    x, y, z = co
    ax = abs(x) / tx
    sx = x / tx
    h = (z - hip.z) / tz
    front = smooth((-normal.y - 0.10) / 0.42)
    back = smooth((normal.y - 0.10) / 0.42)
    lateral = smooth((abs(normal.x) - 0.15) / 0.45)

    out = {key: 0.0 for key in ALL_MUSCLE_KEYS}

    # --- Torso anterior ---
    out["abs"] = ellipse(sx / 0.078, (h - 0.255) / 0.165) * front
    out["upperAbs"] = ellipse(sx / 0.078, (h - 0.335) / 0.095) * front
    out["lowerAbs"] = ellipse(sx / 0.072, (h - 0.155) / 0.095) * front
    out["obliques"] = ellipse((ax - 0.125) / 0.062, (h - 0.215) / 0.130) * smooth((0.65 - normal.y) / 0.55) * smooth((ax - 0.068) / 0.038)
    out["serratus"] = ellipse((ax - 0.155) / 0.048, (h - 0.345) / 0.085) * lateral
    out["chest"] = ellipse((ax - 0.095) / 0.098, (h - 0.435) / 0.095) * front * smooth((ax - 0.008) / 0.025)
    out["upperChest"] = ellipse((ax - 0.088) / 0.092, (h - 0.480) / 0.055) * front * smooth((ax - 0.008) / 0.022)
    out["lowerChest"] = ellipse((ax - 0.096) / 0.095, (h - 0.390) / 0.055) * front * smooth((ax - 0.008) / 0.022)

    # --- Torso posterior ---
    out["gluteal"] = ellipse((ax - 0.105) / 0.088, (h + 0.055) / 0.135) * back
    out["lowerBack"] = ellipse((ax - 0.058) / 0.058, (h - 0.205) / 0.118) * back
    out["upperBack"] = (
        ellipse((ax - 0.145) / 0.090, (h - 0.340) / 0.145)
        * smooth((normal.y + 0.15) / 0.50)
        * smooth((ax - 0.045) / 0.045)
        * smooth((0.50 - h) / 0.08)
    )

    shoulder_z = 0.5 * (sh_l.z + sh_r.z)
    dz_sh = (z - shoulder_z) / tz
    centre_dz = -0.082 + 0.29 * ax
    trap_w = 0.068 - 0.18 * ax
    mid_trap = smooth((0.212 - ax) / 0.054) * smooth((trap_w - abs(dz_sh - centre_dz)) / 0.042) * back
    out["trapezius"] = mid_trap
    # Draft paired lower fibres taper towards the thoracic midline.
    out["lowerTrapezius"] = _lower_trap_field(ax, dz_sh, back)
    out["rhomboids"] = ellipse((ax - 0.058) / 0.055, (dz_sh + 0.065) / 0.075) * back
    out["upperTrapezius"] = (
        ellipse((ax - 0.085) / 0.092, (dz_sh - 0.062) / 0.078)
        * smooth((normal.y + normal.z * 0.7 + 0.10) / 0.55)
        * smooth((dz_sh + 0.015) / 0.045)
    )

    # --- Arms & shoulders ---
    for side in ("L", "R"):
        ua = rig.data.bones[f"upper_arm.{side}"]
        t_ua, c_ua, ax_ua = _bone_proj(co, ua.head_local, ua.tail_local)
        ua_w = weights.get(f"upper_arm.{side}", 0.0) + weights.get(f"upper_arm.prox.{side}", 0.0)
        rest_o = Vector(rig.get(f"olecranonRest.{side}", (0.0, 1.0, 0.0)))
        olec = perpendicular(rest_o, ax_ua).normalized()
        offset_ua = co - c_ua
        radial_ua = perpendicular(offset_ua, ax_ua)
        rad_len = radial_ua.length
        rad_dir = radial_ua / rad_len if rad_len > 1e-6 else Vector((0, 0, 0))

        # Deltoid cap (total, front, rear, rotator cuff)
        cap = smooth((0.145 * tz - (co - ua.head_local).length) / (0.048 * tz))
        along_d = smooth((t_ua + 0.18) / 0.14) * smooth((0.35 - t_ua) / 0.15)
        outside_d = smooth((abs(x) - abs(ua.head_local.x) + 0.022 * tx) / (0.060 * tx))
        delt_base = cap * along_d * outside_d * smooth((ua_w - 0.10) / 0.24)
        out["deltoids"] = max(out["deltoids"], delt_base)
        out["frontDeltoid"] = max(out["frontDeltoid"], delt_base * smooth((-normal.y + 0.10) / 0.45))
        out["rearDeltoid"] = max(out["rearDeltoid"], delt_base * smooth((normal.y - 0.05) / 0.50))
        out["rotatorCuff"] = max(
            out["rotatorCuff"],
            ellipse((abs(x) - (abs(ua.head_local.x) - 0.055 * tx)) / (0.065 * tx), (dz_sh + 0.045) / 0.065) * back,
        )

        # Biceps (anterior / -olecranon face of upper arm) & Triceps (posterior / +olecranon face)
        ant_face = smooth((rad_dir.dot(-olec) - 0.05) / 0.48) * smooth((normal.dot(-olec) + 0.10) / 0.55)
        post_face = smooth((rad_dir.dot(olec) - 0.05) / 0.48) * smooth((normal.dot(olec) + 0.10) / 0.55)
        ua_gate = smooth((ua_w - 0.40) / 0.30)
        out["biceps"] = max(out["biceps"], smooth((t_ua - 0.16) / 0.16) * smooth((0.88 - t_ua) / 0.16) * ant_face * ua_gate)
        out["triceps"] = max(out["triceps"], smooth((t_ua - 0.14) / 0.16) * smooth((0.88 - t_ua) / 0.16) * post_face * ua_gate)

        # Forearm
        fa = rig.data.bones[f"forearm.{side}"]
        t_fa, _, _ = _bone_proj(co, fa.head_local, fa.tail_local)
        fa_w = weights.get(f"forearm.{side}", 0.0) + weights.get(f"forearm_twist.{side}", 0.0)
        out["forearm"] = max(
            out["forearm"],
            smooth((t_fa - 0.06) / 0.14) * smooth((0.88 - t_fa) / 0.16) * smooth((fa_w - 0.45) / 0.28),
        )

    # --- Legs ---
    for side, sign in (("L", 1.0), ("R", -1.0)):
        th = rig.data.bones[f"thigh.{side}"]
        t_th, c_th, _ = _bone_proj(co, th.head_local, th.tail_local)
        th_w = weights.get(f"thigh.{side}", 0.0)
        th_gate = smooth((th_w - 0.35) / 0.25)

        out["quadriceps"] = max(
            out["quadriceps"],
            ellipse((x - c_th.x) / (0.095 * tz), (t_th - 0.48) / 0.36)
            * smooth((c_th.y - y + 0.005) / 0.038)
            * front
            * th_gate,
        )
        out["hamstring"] = max(
            out["hamstring"],
            ellipse((x - c_th.x) / (0.082 * tz), (t_th - 0.52) / 0.35)
            * smooth((y - c_th.y - 0.005) / 0.035)
            * back
            * th_gate,
        )
        medial_dir = -sign * normal.x
        out["adductors"] = max(
            out["adductors"],
            ellipse((t_th - 0.36) / 0.28, (y - c_th.y) / (0.068 * tz))
            * smooth((medial_dir - 0.12) / 0.45)
            * smooth((abs(c_th.x) - abs(x) + 0.015) / 0.045)
            * th_gate,
        )
        out["hipFlexors"] = max(
            out["hipFlexors"],
            ellipse((x - th.head_local.x) / (0.068 * tx), (z - (th.head_local.z - 0.02 * tz)) / (0.088 * tz)) * front,
        )

        sh = rig.data.bones[f"shin.{side}"]
        t_sh, c_sh, _ = _bone_proj(co, sh.head_local, sh.tail_local)
        sh_w = weights.get(f"shin.{side}", 0.0)
        sh_gate = smooth((sh_w - 0.40) / 0.25)
        out["calves"] = max(
            out["calves"],
            ellipse((x - c_sh.x) / (0.065 * tz), (t_sh - 0.34) / 0.28)
            * smooth((y - c_sh.y - 0.004) / 0.030)
            * back
            * sh_gate,
        )
        out["tibialis"] = max(
            out["tibialis"],
            ellipse((x - c_sh.x) / (0.055 * tz), (t_sh - 0.42) / 0.32)
            * smooth((c_sh.y - y + 0.004) / 0.028)
            * front
            * sh_gate,
        )

    return out


def _shorts_glute_field(co, normal, rig):
    hip = rig.data.bones["spine"].head_local
    neck = rig.data.bones["spine"].tail_local
    sh_l = rig.data.bones["upper_arm.L"].head_local
    sh_r = rig.data.bones["upper_arm.R"].head_local
    tz = max(0.35, neck.z - hip.z) / 0.5896
    tx = max(0.12, 0.5 * (sh_l.x - sh_r.x)) / 0.1972
    ax = abs(co.x) / tx
    h = (co.z - hip.z) / tz
    back = smooth((normal.y - 0.08) / 0.42)
    return ellipse((ax - 0.105) / 0.092, (h + 0.055) / 0.135) * back


def _set_float_attr(mesh, name, values):
    existing = mesh.attributes.get(name)
    if existing is not None:
        mesh.attributes.remove(existing)
    attr = mesh.attributes.new(name, "FLOAT", "POINT")
    attr.data.foreach_set("value", values)


def _wire_aov(mat, aov_name, channels):
    tree = mat.node_tree
    for node in list(tree.nodes):
        if node.type == "OUTPUT_AOV" and node.aov_name == aov_name:
            tree.nodes.remove(node)
    combine = tree.nodes.new("ShaderNodeCombineColor")
    for idx, ch in enumerate(channels):
        if isinstance(ch, str):
            attr = tree.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = ch
            tree.links.new(attr.outputs["Fac"], combine.inputs[idx])
        else:
            combine.inputs[idx].default_value = float(ch)
    out = tree.nodes.new("ShaderNodeOutputAOV")
    out.aov_name = aov_name
    tree.links.new(combine.outputs["Color"], out.inputs["Color"])


def attach_muscle_aovs(scene, rig, primary_keys, supporting_keys, glute_shorts_overlay=True):
    """Write primary/supporting masks onto the mannequin body, shorts & optional sports bra AOVs."""
    unknown = (set(primary_keys) | set(supporting_keys)) - set(ALL_MUSCLE_KEYS)
    if unknown:
        raise ValueError(f"Unknown muscle keys: {sorted(unknown)}")

    body = scene.objects["body.surface.continuous-candidate"]
    shorts = scene.objects.get("clothing.shorts.fitted")
    bra = scene.objects.get("clothing.sports_bra.fitted")
    names = {g.index: g.name for g in body.vertex_groups}

    pri_vals = [0.0] * len(body.data.vertices)
    sup_vals = [0.0] * len(body.data.vertices)
    for v in body.data.vertices:
        weights = {names[g.group]: g.weight for g in v.groups}
        fields = _body_fields(v.co, v.normal, rig, weights)
        p = max((fields[k] for k in primary_keys), default=0.0)
        s = max((fields[k] for k in supporting_keys), default=0.0)
        pri_vals[v.index] = p
        sup_vals[v.index] = s * (1.0 - p)

    _set_float_attr(body.data, "EV.mask.primary", pri_vals)
    _set_float_attr(body.data, "EV.mask.supporting", sup_vals)
    _wire_aov(body.data.materials[0], "EVRegions", ["EV.mask.primary", "EV.mask.supporting", 1.0])

    if shorts is not None:
        glute_pri = glute_shorts_overlay and "gluteal" in primary_keys
        glute_sup = glute_shorts_overlay and "gluteal" in supporting_keys and not glute_pri
        sp = [0.0] * len(shorts.data.vertices)
        ss = [0.0] * len(shorts.data.vertices)
        if glute_pri or glute_sup:
            for v in shorts.data.vertices:
                val = _shorts_glute_field(v.co, v.normal, rig)
                if glute_pri:
                    sp[v.index] = val
                else:
                    ss[v.index] = val
        _set_float_attr(shorts.data, "EV.shorts.primary", sp)
        _set_float_attr(shorts.data, "EV.shorts.supporting", ss)
        _wire_aov(shorts.data.materials[0], "EVShorts", ["EV.shorts.primary", "EV.shorts.supporting", 1.0])

    if bra is not None:
        bra_keys = {"chest", "upperChest", "lowerChest", "upperBack", "rhomboids", "trapezius", "lowerTrapezius"}
        bra_pri = [k for k in primary_keys if k in bra_keys]
        bra_sup = [k for k in supporting_keys if k in bra_keys]
        bp = [0.0] * len(bra.data.vertices)
        bs = [0.0] * len(bra.data.vertices)
        if bra_pri or bra_sup:
            b_names = {g.index: g.name for g in bra.vertex_groups}
            for v in bra.data.vertices:
                w = {b_names[g.group]: g.weight for g in v.groups}
                fields = _body_fields(v.co, v.normal, rig, w)
                p = max((fields[k] for k in bra_pri), default=0.0)
                s = max((fields[k] for k in bra_sup), default=0.0)
                bp[v.index] = p
                bs[v.index] = s * (1.0 - p)
        _set_float_attr(bra.data, "EV.bra.primary", bp)
        _set_float_attr(bra.data, "EV.bra.supporting", bs)
        _wire_aov(bra.data.materials[0], "EVShorts", ["EV.bra.primary", "EV.bra.supporting", 1.0])

    existing_aovs = {a.name for a in bpy.context.view_layer.aovs}
    for name in ("EVRegions", "EVShorts"):
        if name not in existing_aovs:
            aov = bpy.context.view_layer.aovs.add()
            aov.name = name
            aov.type = "COLOR"
