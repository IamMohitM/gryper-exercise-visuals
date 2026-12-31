"""Post-Subsurf high-resolution UV anatomical relief maps for anterior torso and posterolateral back/lats.

Runs after Armature, Corrective Smooth, and Subsurf so fine sculptural landmarks (abs, pec shelf,
serratus slips, latissimus dorsi wings, teres major, trapezius diamond, and spinal erectors) stay
crisp across standing and overhead poses without increasing base cage density.
"""
import numpy as np


def _smoothstep(edge0, edge1, x):
    d = edge1 - edge0
    t = np.clip((x - edge0) / np.where(np.abs(d) < 1e-9, 1e-9, d), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, center, sigma):
    return np.exp(-0.5 * ((x - center) / max(sigma, 1e-6)) ** 2)


def _torso_relief_heightfield(is_female, size=256):
    """Generate a smooth high-res anterior-torso relief heightfield in [-1, 1] mapped to (u, v)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float64)
    v = np.linspace(0.0, 1.0, size, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    xn = np.abs((uu - 0.5) * 2.30)
    hn = 0.10 + vv * 0.85
    border = (
        _smoothstep(0.02, 0.10, uu) * _smoothstep(0.98, 0.90, uu)
        * _smoothstep(0.02, 0.10, vv) * _smoothstep(0.98, 0.90, vv)
    )
    h = np.zeros_like(uu)

    if is_female:
        ab_win = _smoothstep(0.22, 0.29, hn) * _smoothstep(0.59, 0.51, hn) * _smoothstep(0.62, 0.42, xn)
        sem_x = 0.28 + 0.05 * (hn - 0.36)
        alba = _gauss(xn, 0.0, 0.028) * ab_win
        semilun = _gauss(xn, sem_x, 0.036) * ab_win
        col_x = _gauss(xn, 0.145, 0.072) * (1.0 - 0.90 * _gauss(xn, 0.0, 0.032))
        tone_blocks = (
            0.78 * _gauss(hn, 0.315, 0.044)
            + 1.00 * _gauss(hn, 0.420, 0.042)
            + 0.82 * _gauss(hn, 0.515, 0.036)
        )
        inscr = 0.55 * _gauss(hn, 0.370, 0.017) + 0.50 * _gauss(hn, 0.470, 0.016)
        oblique = _gauss(xn, 0.42, 0.085) * _smoothstep(0.24, 0.34, hn) * _smoothstep(0.56, 0.46, hn)
        h += (0.52 * tone_blocks - 0.38 * inscr) * col_x * ab_win - 0.62 * alba - 0.48 * semilun + 0.26 * oblique
    else:
        ab_win = _smoothstep(0.16, 0.22, hn) * _smoothstep(0.61, 0.54, hn) * _smoothstep(0.82, 0.58, xn)
        sem_x = 0.360 + 0.055 * (hn - 0.38)
        alba = _gauss(xn, 0.0, 0.026) * ab_win
        semilun = _gauss(xn, sem_x, 0.036) * ab_win
        col_x = _gauss(xn, 0.185, 0.098) * (1.0 - 0.94 * _gauss(xn, 0.0, 0.032))
        arch = 0.014 * _gauss(xn, 0.0, 0.14)
        blocks = (
            0.76 * _gauss(hn, 0.245, 0.038)
            + 1.05 * _gauss(hn, 0.368, 0.034)
            + 1.02 * _gauss(hn, 0.482, 0.032)
            + 0.58 * _gauss(hn, 0.564, 0.024)
        )
        inscr = (
            0.88 * _gauss(hn, 0.308 + arch, 0.014)
            + 0.92 * _gauss(hn, 0.426 + 0.8 * arch, 0.014)
            + 0.68 * _gauss(hn, 0.530, 0.014)
        )
        h += (0.64 * blocks - 0.66 * inscr) * col_x * ab_win - 0.78 * alba - 0.66 * semilun

        pec_y = 0.602 + 0.055 * (xn - 0.42) ** 2
        pec_shelf = _gauss(hn, pec_y, 0.018) * _smoothstep(0.06, 0.16, xn) * _smoothstep(0.84, 0.66, xn)
        pec_slab = (
            _smoothstep(pec_y + 0.010, pec_y + 0.052, hn)
            * _smoothstep(0.84, 0.72, hn)
            * _smoothstep(0.05, 0.15, xn)
            * _smoothstep(0.82, 0.64, xn)
        )
        sternal = _gauss(xn, 0.0, 0.042) * _smoothstep(0.60, 0.66, hn) * _smoothstep(0.86, 0.78, hn)
        h += 0.34 * pec_slab - 0.56 * pec_shelf - 0.46 * sternal

        oblique = _gauss(xn, 0.53, 0.10) * _smoothstep(0.20, 0.30, hn) * _smoothstep(0.56, 0.44, hn)
        iliac = _gauss(hn, 0.265 - 0.22 * (0.46 - xn), 0.019) * _smoothstep(0.20, 0.30, xn) * _smoothstep(0.64, 0.48, xn)
        serratus = (
            sum(_gauss(hn, r + 0.09 * (xn - 0.60), 0.014) for r in (0.46, 0.515, 0.57, 0.62))
            * _gauss(xn, 0.64, 0.13)
        )
        # Subtle anterolateral rib-wall step right behind the serratus so the outer lat wing pops in front view
        sub_lat_step = _gauss(xn, 0.78, 0.075) * _smoothstep(0.36, 0.46, hn) * _smoothstep(0.68, 0.58, hn)
        h += 0.32 * oblique - 0.44 * iliac + 0.40 * serratus - 0.26 * sub_lat_step

    return np.clip(h * border, -1.0, 1.0)


def _back_relief_heightfield(is_female, size=256):
    """Generate a smooth high-res posterolateral & back relief heightfield (lats, teres, traps, erectors)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float64)
    v = np.linspace(0.0, 1.0, size, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    xn = np.abs((uu - 0.5) * 2.50)
    hn = 0.08 + vv * 0.88
    border = (
        _smoothstep(0.02, 0.08, uu) * _smoothstep(0.98, 0.92, uu)
        * _smoothstep(0.02, 0.09, vv) * _smoothstep(0.98, 0.91, vv)
    )
    m = 0.60 if is_female else 1.0
    h = np.zeros_like(uu)

    # Central spinal furrow + lumbar erector spinae columns
    spine_env = _smoothstep(0.08, 0.18, hn) * _smoothstep(0.92, 0.82, hn)
    h -= m * 0.72 * _gauss(xn, 0.0, 0.036) * spine_env
    erectors = _gauss(xn, 0.16, 0.072) * _smoothstep(0.10, 0.22, hn) * _smoothstep(0.60, 0.44, hn)
    erector_out = _gauss(xn, 0.28, 0.045) * _smoothstep(0.14, 0.24, hn) * _smoothstep(0.54, 0.40, hn)
    h += m * (0.48 * erectors - 0.26 * erector_out)

    # Upper, middle & lower trapezius diamond with clean lower-trap border groove
    trap_mid = _gauss(xn, 0.20, 0.13) * _gauss(hn, 0.79, 0.085) * (1.0 - 0.80 * _gauss(xn, 0.0, 0.038))
    trap_low_x = 0.06 + 0.26 * _smoothstep(0.46, 0.74, hn)
    trap_low = _gauss(xn, trap_low_x * 0.62, 0.085) * _smoothstep(0.44, 0.54, hn) * _smoothstep(0.78, 0.68, hn)
    trap_edge = _gauss(xn, trap_low_x + 0.10, 0.045) * _smoothstep(0.46, 0.56, hn) * _smoothstep(0.76, 0.66, hn)
    h += m * (0.46 * trap_mid + 0.36 * trap_low - 0.34 * trap_edge)

    # Sweeping latissimus dorsi wings & outer border
    lat_axis = 0.42 + 0.56 * _smoothstep(0.24, 0.76, hn)
    lat_belly = (
        _gauss(xn, lat_axis, 0.17)
        * _smoothstep(0.24, 0.38, hn)
        * _smoothstep(0.76, 0.62, hn)
        * _smoothstep(0.18, 0.32, xn)
    )
    lat_outer_wing = (
        _gauss(xn, lat_axis + 0.09, 0.11)
        * _smoothstep(0.32, 0.46, hn)
        * _smoothstep(0.80, 0.68, hn)
    )
    lat_lower_edge = _gauss(hn, 0.25 + 0.14 * xn, 0.028) * _smoothstep(0.24, 0.38, xn) * _smoothstep(0.76, 0.58, xn)
    h += m * (0.64 * lat_belly + 0.44 * lat_outer_wing - 0.26 * lat_lower_edge)

    # Teres major, infraspinatus & lat-teres diagonal separation
    teres_x = 0.68 + 0.22 * _smoothstep(0.66, 0.82, hn)
    teres = _gauss(xn, teres_x, 0.105) * _gauss(hn, 0.735, 0.052)
    infra = _gauss(xn, 0.48, 0.12) * _gauss(hn, 0.755, 0.055)
    lat_teres_groove = _gauss(hn, 0.665 + 0.05 * (xn - 0.66), 0.022) * _gauss(xn, 0.66, 0.18)
    scap_groove = _gauss(hn, 0.805, 0.022) * _smoothstep(0.36, 0.50, xn) * _smoothstep(0.92, 0.74, xn)
    h += m * (0.58 * teres + 0.36 * infra - 0.46 * lat_teres_groove - 0.30 * scap_groove)

    return np.clip(h * border, -1.0, 1.0)


def _install_uv_displace(body, name, uv_name, vg_name, tag, heightfield, u_v, v_v, mask, strength):
    import bpy

    mesh = body.data
    uv_layer = mesh.uv_layers.get(uv_name) or mesh.uv_layers.new(name=uv_name)
    loop_vi = np.fromiter((l.vertex_index for l in mesh.loops), dtype=np.int32, count=len(mesh.loops))
    uv_flat = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_flat[0::2] = u_v[loop_vi]
    uv_flat[1::2] = v_v[loop_vi]
    uv_layer.data.foreach_set("uv", uv_flat)

    vg = body.vertex_groups.get(vg_name) or body.vertex_groups.new(name=vg_name)
    if vg is not None:
        all_vi = list(range(len(mesh.vertices)))
        vg.remove(all_vi)
    for vi in np.flatnonzero(mask > 1e-3):
        vg.add([int(vi)], float(mask[vi]), "REPLACE")

    size = heightfield.shape[0]
    val = np.clip(0.5 + 0.5 * heightfield, 0.0, 1.0).astype(np.float32)
    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., :3] = val[..., None]

    if bpy.data.images.get(tag) is not None:
        bpy.data.images.remove(bpy.data.images[tag])
    img = bpy.data.images.new(tag, width=size, height=size, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()

    tex = bpy.data.textures.get(tag) or bpy.data.textures.new(tag, type="IMAGE")
    tex.image, tex.extension = img, "EXTEND"
    for m in list(body.modifiers):
        if m.name == name:
            body.modifiers.remove(m)
    mod = body.modifiers.new(name, "DISPLACE")
    mod.texture, mod.texture_coords, mod.uv_layer = tex, "UV", uv_name
    mod.direction, mod.space, mod.mid_level = "NORMAL", "LOCAL", 0.5
    mod.strength = float(strength)
    mod.vertex_group = vg_name
    return mod.strength


def apply_highres_anatomy_relief(body, rig, sculpt_cfg):
    """Add post-Subsurf UV Displace modifiers for crisp front torso (abs/pecs) and posterolateral back/lats."""
    profile = sculpt_cfg.get("anatomyProfile")
    if not profile:
        return {"applied": False}
    is_female = profile == "athletic-female-v1"
    strength_scale = float(sculpt_cfg.get("reliefStrength", 1.0))

    mesh = body.data
    pts = np.array([v.co for v in mesh.vertices], np.float64)
    norms = np.array([v.normal for v in mesh.vertices], np.float64)
    hip = np.array(rig.data.bones["spine"].head_local, np.float64)
    neck = np.array(rig.data.bones["spine"].tail_local, np.float64)
    sh_l = np.array(rig.data.bones["upper_arm.L"].head_local, np.float64)
    sh_r = np.array(rig.data.bones["upper_arm.R"].head_local, np.float64)
    torso_h = max(0.35, neck[2] - hip[2])
    sh_w = max(0.12, 0.5 * (sh_l[0] - sh_r[0]))
    hn = (pts[:, 2] - hip[2]) / torso_h
    ax_n = np.abs(pts[:, 0]) / sh_w

    gnames = {g.index: g.name for g in body.vertex_groups}
    arm_w = np.array([
        sum(g.weight for g in v.groups if gnames[g.group].startswith("upper_arm."))
        for v in mesh.vertices
    ], dtype=np.float64)
    not_arm = _smoothstep(0.24, 0.04, arm_w)

    # 1. Anterior torso relief (abs, pec shelf, serratus)
    u_ant = np.clip(0.5 + pts[:, 0] / (2.30 * sh_w), 0.005, 0.995)
    v_ant = np.clip((hn - 0.10) / 0.85, 0.005, 0.995)
    mask_ant = (
        _smoothstep(-0.05, 0.42, -norms[:, 1])
        * _smoothstep(0.12, 0.20, hn) * _smoothstep(0.92, 0.84, hn)
        * _smoothstep(1.12, 0.84, ax_n) * not_arm
    )
    str_ant = _install_uv_displace(
        body, "Anatomy Relief", "AnatomyReliefUV", "AnatomyReliefMask",
        f"AnatomyRelief_{profile}", _torso_relief_heightfield(is_female, size=256),
        u_ant, v_ant, mask_ant, (0.0068 if is_female else 0.0105) * strength_scale,
    )

    # 2. Posterolateral & back relief (latissimus dorsi wings, teres major, trapezius, erectors)
    u_back = np.clip(0.5 + pts[:, 0] / (2.50 * sh_w), 0.005, 0.995)
    v_back = np.clip((hn - 0.08) / 0.88, 0.005, 0.995)
    mask_back = (
        _smoothstep(-0.28, 0.25, norms[:, 1])
        * _smoothstep(0.08, 0.18, hn) * _smoothstep(0.94, 0.84, hn)
        * _smoothstep(1.24, 0.94, ax_n) * not_arm
    )
    str_back = _install_uv_displace(
        body, "Anatomy Relief Back", "AnatomyReliefBackUV", "AnatomyReliefBackMask",
        f"AnatomyReliefBack_{profile}", _back_relief_heightfield(is_female, size=256),
        u_back, v_back, mask_back, (0.0056 if is_female else 0.0096) * strength_scale,
    )
    return {
        "applied": True,
        "profile": profile,
        "strengthMetres": round(str_ant, 5),
        "backStrengthMetres": round(str_back, 5),
    }
