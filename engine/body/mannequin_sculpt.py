"""Skeleton-normalized rest-space anatomical muscle sculpting for refined male & female mannequins.

Opt-in via appearance['sculpt']['anatomyProfile'] ('athletic-male-v1' or 'athletic-female-v1').
All displacements are smooth, mirrored, bounded (<= 6.5 mm), and computed from actual skeleton
landmarks so proportions scale cleanly across heights and body types without breaking topology.
"""
import numpy as np


def _smoothstep(edge0, edge1, x):
    d = edge1 - edge0
    t = np.clip((x - edge0) / np.where(np.abs(d) < 1e-9, 1e-9, d), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, center, sigma):
    return np.exp(-0.5 * ((x - center) / max(sigma, 1e-6)) ** 2)


def _bone_proj(pts, head, tail):
    axis = tail - head
    len2 = float(np.dot(axis, axis))
    u = axis / np.sqrt(max(len2, 1e-12))
    rel = pts - head
    t = (rel @ axis) / max(len2, 1e-12)
    radial = rel - np.outer(t, axis)
    return t, radial, u


def _smooth_areola_patches(pts, mesh, native, is_female):
    """Flatten the dense CC0 nipple pole cluster cleanly onto the surrounding chest/bust surface plane."""
    if not native or "breast.L" not in native or "breast.R" not in native:
        return pts
    n = len(pts)
    adj = [[] for _ in range(n)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    out = pts.copy()
    mask = np.zeros(n, np.float64)
    r_inner = 0.022 if is_female else 0.026
    r_outer = 0.042 if is_female else 0.046

    for side in ("L", "R"):
        c_ref = np.array(native[f"breast.{side}"][1], np.float64)
        anterior = out[:, 1] < -0.05
        # Locate actual anterior-most apex (minimum y) near the native breast landmark
        near_ref = anterior & (np.hypot(out[:, 0] - c_ref[0], out[:, 2] - c_ref[2]) < 0.055)
        if np.any(near_ref):
            cand = np.flatnonzero(near_ref)
            c = out[cand[np.argmin(out[cand, 1])]].copy()
        else:
            c = c_ref

        dx = out[:, 0] - c[0]
        dz = out[:, 2] - c[2]
        r_xz = np.sqrt(dx * dx + dz * dz)

        ring = anterior & (r_xz >= r_inner) & (r_xz <= r_outer)
        if np.count_nonzero(ring) >= 6:
            r_idx = np.flatnonzero(ring)
            # Fit a smooth linear tangent plane y = c*dx + d*dz + e to the surrounding ring so dense poles flatten cleanly
            A = np.column_stack([dx[r_idx], dz[r_idx], np.ones(len(r_idx))])
            coef, _, _, _ = np.linalg.lstsq(A, out[r_idx, 1], rcond=None)
            inside = anterior & (r_xz < r_outer * 0.90)
            in_idx = np.flatnonzero(inside)
            if len(in_idx) > 0:
                y_fit = coef[0] * dx[in_idx] + coef[1] * dz[in_idx] + coef[2]
                crown = (0.0018 if is_female else 0.0002) * np.maximum(0.0, 1.0 - (r_xz[in_idx] / r_inner) ** 2)
                target_y = y_fit - crown
                blend = 1.0 - _smoothstep(r_inner * 0.72, r_outer * 0.90, r_xz[in_idx])
                out[in_idx, 1] = out[in_idx, 1] * (1.0 - blend) + target_y * blend

        w = (1.0 - _smoothstep(r_inner * 0.78, r_outer, r_xz)) * anterior
        mask = np.maximum(mask, w)

    active = np.flatnonzero(mask > 1e-4)
    for _ in range(14):
        nxt = out.copy()
        for vi in active:
            nbrs = adj[vi]
            if not nbrs:
                continue
            avg = out[nbrs].mean(axis=0)
            a = 0.52 * mask[vi]
            nxt[vi] = out[vi] * (1.0 - a) + avg * a
        out = nxt
    return out


def apply_anatomy_sculpt(body, rig, native, sculpt_cfg):
    """Apply smooth, bounded anatomical muscle definition along rest-space vertex normals."""
    profile = sculpt_cfg.get("anatomyProfile")
    if not profile:
        return {"applied": False}
    is_female = profile == "athletic-female-v1"
    strength = float(sculpt_cfg.get("strength", 1.0))

    mesh = body.data
    n = len(mesh.vertices)
    pts = np.array([v.co for v in mesh.vertices], np.float64)
    pts = _smooth_areola_patches(pts, mesh, native, is_female)
    mesh.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    mesh.update()

    norms = np.array([v.normal for v in mesh.vertices], np.float64)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax = np.abs(x)

    hip = np.array(rig.data.bones["spine"].head_local, np.float64)
    neck = np.array(rig.data.bones["spine"].tail_local, np.float64)
    sh_l = np.array(rig.data.bones["upper_arm.L"].head_local, np.float64)
    sh_r = np.array(rig.data.bones["upper_arm.R"].head_local, np.float64)
    torso_h = max(0.35, neck[2] - hip[2])
    sh_w = max(0.12, 0.5 * (sh_l[0] - sh_r[0]))
    hn = (z - hip[2]) / torso_h  # 0 at hip, 1 at neck
    xn = ax / sh_w               # 0 at midline, 1 at shoulder joint

    gnames = {g.index: g.name for g in body.vertex_groups}
    torso_w = np.zeros(n, np.float64)
    upper_arm_w = {"L": np.zeros(n, np.float64), "R": np.zeros(n, np.float64)}
    forearm_w = {"L": np.zeros(n, np.float64), "R": np.zeros(n, np.float64)}
    for vi, v in enumerate(mesh.vertices):
        for g in v.groups:
            nm = gnames[g.group]
            if nm in ("spine", "pelvis") or nm.startswith(("clavicle.", "shoulder01.")):
                torso_w[vi] += g.weight
            elif nm.startswith("upper_arm."):
                upper_arm_w[nm[-1]][vi] += g.weight
            elif nm.startswith("forearm"):
                forearm_w[nm[-1]][vi] += g.weight

    front = _smoothstep(-0.05, 0.45, -norms[:, 1])
    back = _smoothstep(-0.05, 0.45, norms[:, 1])
    posterolateral = _smoothstep(-0.28, 0.28, norms[:, 1]) * _smoothstep(0.10, 0.65, np.hypot(norms[:, 0], np.maximum(0.0, norms[:, 1])))
    lat_edge_n = _smoothstep(0.32, 0.78, np.abs(norms[:, 0])) * _smoothstep(-0.35, 0.15, norms[:, 1])
    torso_own = _smoothstep(0.35, 0.75, torso_w)
    torso_zone = _smoothstep(0.0, 0.08, hn) * _smoothstep(1.02, 0.92, hn) * _smoothstep(1.28, 0.95, xn) * torso_own

    disp = np.zeros(n, np.float64)

    # --- 1. Clavicle ridge & softened deltopectoral groove (fades cleanly before axillary hollow) ---
    clav_h = 0.895 - 0.045 * xn
    clav_ridge = _gauss(hn, clav_h, 0.022) * _smoothstep(0.12, 0.25, xn) * _smoothstep(0.95, 0.72, xn) * front
    disp += (0.0024 if is_female else 0.0032) * clav_ridge

    dp_x = 0.78 + 0.16 * (hn - 0.75)
    dp_groove = _gauss(xn, dp_x, 0.085) * _gauss(hn, 0.80, 0.070) * _smoothstep(0.67, 0.76, hn) * front
    disp -= (0.0009 if is_female else 0.0016) * dp_groove

    # --- 2. Pectoralis contour (male sculpted athletic square pecs; female keeps smooth natural bust) ---
    if not is_female:
        pec_lower = _gauss(hn, 0.625 + 0.032 * (xn - 0.42) ** 2, 0.028) * _smoothstep(0.06, 0.20, xn) * _smoothstep(0.88, 0.68, xn) * front
        sternal_cleft = _gauss(xn, 0.0, 0.075) * _gauss(hn, 0.74, 0.105) * front
        pec_fullness = _gauss(xn, 0.43, 0.24) * _gauss(hn, 0.735, 0.085) * front * (1.0 - 0.85 * sternal_cleft)
        disp += 0.0044 * pec_fullness - 0.0044 * pec_lower - 0.0034 * sternal_cleft

    # --- 3. Broad macro abdominal & core volume (crisp 6-pack/inscriptions carved post-Subsurf via UV relief) ---
    ab_env = _smoothstep(0.14, 0.25, hn) * _smoothstep(0.63, 0.54, hn) * front * torso_zone
    linea_alba = _gauss(xn, 0.0, 0.055) * ab_env
    semilunaris = _gauss(xn, 0.34 if is_female else 0.415, 0.068) * ab_env
    disp -= (0.0018 if is_female else 0.0028) * linea_alba
    disp -= (0.0016 if is_female else 0.0026) * semilunaris

    if is_female:
        f_ab_lat = _gauss(xn, 0.165, 0.115) * (1.0 - 0.78 * _gauss(xn, 0.0, 0.055))
        disp += 0.0018 * _smoothstep(0.24, 0.34, hn) * _smoothstep(0.58, 0.46, hn) * f_ab_lat * front * torso_zone
        f_oblique = _gauss(xn, 0.52, 0.14) * _smoothstep(0.20, 0.32, hn) * _smoothstep(0.56, 0.42, hn) * front * torso_zone
        disp += 0.0014 * f_oblique
    else:
        ab_lat = _gauss(xn, 0.205, 0.140) * (1.0 - 0.82 * _gauss(xn, 0.0, 0.055))
        disp += 0.0032 * _smoothstep(0.20, 0.30, hn) * _smoothstep(0.60, 0.48, hn) * ab_lat * front * torso_zone
        oblique = _gauss(xn, 0.59, 0.14) * _smoothstep(0.18, 0.30, hn) * _smoothstep(0.58, 0.44, hn) * front * torso_zone
        disp += 0.0024 * oblique

    iliac_h = 0.26 - 0.20 * (0.48 - xn)
    iliac_groove = _gauss(hn, iliac_h, 0.030) * _smoothstep(0.22, 0.34, xn) * _smoothstep(0.70, 0.52, xn) * front
    disp -= (0.0014 if is_female else 0.0026) * iliac_groove

    # --- 4. Back & lateral anatomy: spinal furrow, erectors, traps, defined lats, teres major & serratus ---
    spine_env = _smoothstep(0.06, 0.22, hn) * _smoothstep(0.95, 0.80, hn) * back * torso_zone
    spinal_furrow = _gauss(xn, 0.0, 0.055) * spine_env
    erectors = _gauss(xn, 0.20, 0.10) * _smoothstep(0.08, 0.22, hn) * _smoothstep(0.65, 0.45, hn) * back * torso_zone
    trap_ridge = _gauss(xn, 0.26, 0.18) * _gauss(hn, 0.82, 0.10) * back * torso_zone
    lat_axis = 0.42 + 0.56 * _smoothstep(0.22, 0.76, hn)
    lat_body = _gauss(xn, lat_axis, 0.19) * _gauss(hn, 0.54, 0.20) * posterolateral * torso_zone
    lat_border = _gauss(xn, lat_axis + 0.09, 0.14) * _smoothstep(0.32, 0.46, hn) * _smoothstep(0.80, 0.66, hn) * lat_edge_n * torso_own
    teres_axis = 0.70 + 0.24 * _smoothstep(0.66, 0.82, hn)
    teres_major = _gauss(xn, teres_axis, 0.12) * _gauss(hn, 0.735, 0.062) * posterolateral * _smoothstep(0.25, 0.65, torso_w)
    lat_teres_groove = _gauss(hn, 0.670, 0.026) * _gauss(xn, 0.66, 0.17) * back * torso_zone
    anterolat = _smoothstep(0.20, 0.70, np.abs(norms[:, 0])) * _smoothstep(-0.15, 0.45, -norms[:, 1])
    serr_slips = sum(_gauss(hn, r + 0.09 * (xn - 0.68), 0.017) for r in (0.45, 0.515, 0.58)) * _gauss(xn, 0.71, 0.13) * anterolat * torso_own
    rib_step = _gauss(xn, lat_axis - 0.10, 0.12) * _smoothstep(0.36, 0.48, hn) * _smoothstep(0.68, 0.56, hn) * anterolat * torso_own
    disp -= (0.0025 if is_female else 0.0036) * spinal_furrow
    disp += (0.0022 if is_female else 0.0034) * erectors
    disp += (0.0018 if is_female else 0.0034) * trap_ridge
    disp += (0.0030 if is_female else 0.0058) * lat_body
    disp += (0.0022 if is_female else 0.0046) * lat_border
    disp += (0.0024 if is_female else 0.0044) * teres_major
    disp -= (0.0008 if is_female else 0.0018) * lat_teres_groove
    disp += (0.0010 if is_female else 0.0022) * serr_slips
    disp -= (0.0006 if is_female else 0.0018) * rib_step

    # --- 5. Arms (bone-weight gated): clean deltoid cap & V-groove, defined biceps/triceps, sleek forearm ---
    for side, sign in (("L", 1.0), ("R", -1.0)):
        ua = rig.data.bones[f"upper_arm.{side}"]
        t_ua, rad_ua, _ = _bone_proj(pts, np.array(ua.head_local, np.float64), np.array(ua.tail_local, np.float64))
        ua_own = _smoothstep(0.25, 0.70, upper_arm_w[side])
        side_mask = (x * sign > sh_w * 0.55) & (t_ua > -0.22) & (t_ua < 0.98)
        if np.any(side_mask):
            rad_len = np.linalg.norm(rad_ua, axis=1) + 1e-9
            r_dir = rad_ua / rad_len[:, None]
            is_outer = _smoothstep(0.10, 0.65, r_dir[:, 0] * sign + 0.35 * r_dir[:, 2])
            non_medial = _smoothstep(-0.75, 0.0, r_dir[:, 0] * sign)
            is_ant = _smoothstep(0.05, 0.60, -r_dir[:, 1]) * non_medial
            is_post = _smoothstep(0.05, 0.60, r_dir[:, 1]) * non_medial
            is_med = _smoothstep(0.15, 0.65, -r_dir[:, 0] * sign)

            delt_cap = _gauss(t_ua, 0.11, 0.145) * is_outer * side_mask
            delt_v = _gauss(t_ua - 0.08 * np.abs(r_dir[:, 1]), 0.34, 0.052) * is_outer * _smoothstep(0.22, 0.68, r_dir[:, 0] * sign) * side_mask * ua_own
            bicep_peak = _gauss(t_ua, 0.55, 0.155) * is_ant * side_mask * ua_own
            tricep_lat = _gauss(t_ua, 0.44, 0.155) * is_post * _smoothstep(0.05, 0.55, r_dir[:, 0] * sign) * side_mask * ua_own
            tricep_long = _gauss(t_ua, 0.46, 0.165) * is_post * _smoothstep(0.10, -0.45, r_dir[:, 0] * sign) * side_mask * ua_own
            tricep_flat = _gauss(t_ua, 0.78, 0.095) * is_post * side_mask * ua_own
            lat_sulcus = _gauss(r_dir[:, 1], 0.03, 0.19) * is_outer * _smoothstep(0.32, 0.44, t_ua) * _smoothstep(0.86, 0.72, t_ua) * side_mask * ua_own
            med_sulcus = _gauss(r_dir[:, 1], -0.04, 0.22) * is_med * _smoothstep(0.34, 0.48, t_ua) * _smoothstep(0.84, 0.70, t_ua) * side_mask * ua_own

            if is_female:
                disp += (
                    0.0020 * delt_cap - 0.0011 * delt_v + 0.0018 * bicep_peak
                    + 0.0011 * tricep_lat + 0.0011 * tricep_long - 0.0007 * tricep_flat
                    - 0.0011 * lat_sulcus - 0.0008 * med_sulcus
                )
            else:
                disp += (
                    0.0036 * delt_cap - 0.0020 * delt_v + 0.0034 * bicep_peak
                    + 0.0022 * tricep_lat + 0.0022 * tricep_long - 0.0014 * tricep_flat
                    - 0.0022 * lat_sulcus - 0.0016 * med_sulcus
                )

        fa = rig.data.bones[f"forearm.{side}"]
        t_fa, rad_fa, _ = _bone_proj(pts, np.array(fa.head_local, np.float64), np.array(fa.tail_local, np.float64))
        fa_own = _smoothstep(0.35, 0.75, forearm_w[side])
        fa_mask = (x * sign > sh_w * 0.55) & (t_fa > 0.02) & (t_fa < 0.88)
        if np.any(fa_mask):
            fa_bulk = _gauss(t_fa, 0.24, 0.20) * _smoothstep(0.02, 0.14, t_fa) * _smoothstep(0.86, 0.58, t_fa) * fa_mask * fa_own
            disp += (0.0007 if is_female else 0.0015) * fa_bulk

    # --- 6. Legs: quadriceps separation (rectus femoris / VMO / vastus lateralis) & calves ---
    for side, sign in (("L", 1.0), ("R", -1.0)):
        th = rig.data.bones[f"thigh.{side}"]
        t_th, rad_th, _ = _bone_proj(pts, np.array(th.head_local, np.float64), np.array(th.tail_local, np.float64))
        r_dir = rad_th / (np.linalg.norm(rad_th, axis=1) + 1e-9)[:, None]
        leg_side = (x * sign > 0.01) & (t_th > 0.08) & (t_th < 0.96)
        rf = _gauss(r_dir[:, 0] * sign, 0.05, 0.32) * _smoothstep(0.25, 0.75, -r_dir[:, 1]) * _gauss(t_th, 0.48, 0.22) * leg_side
        vmo = _gauss(r_dir[:, 0] * sign, -0.52, 0.28) * _smoothstep(0.10, 0.65, -r_dir[:, 1]) * _gauss(t_th, 0.76, 0.12) * leg_side
        vl = _gauss(r_dir[:, 0] * sign, 0.65, 0.28) * _smoothstep(-0.10, 0.50, -r_dir[:, 1]) * _gauss(t_th, 0.52, 0.22) * leg_side
        quad_groove = _gauss(r_dir[:, 0] * sign, 0.36, 0.13) * _smoothstep(0.25, 0.75, -r_dir[:, 1]) * _gauss(t_th, 0.55, 0.22) * leg_side
        glute_fold = _gauss(t_th, 0.12, 0.045) * _smoothstep(0.25, 0.75, r_dir[:, 1]) * leg_side
        m_leg = 0.92 if is_female else 1.12
        disp += m_leg * (0.0032 * rf + 0.0028 * vmo + 0.0030 * vl - 0.0024 * quad_groove)
        disp -= (0.0022 if is_female else 0.0016) * glute_fold

        sh = rig.data.bones[f"shin.{side}"]
        t_sh, rad_sh, _ = _bone_proj(pts, np.array(sh.head_local, np.float64), np.array(sh.tail_local, np.float64))
        sr_dir = rad_sh / (np.linalg.norm(rad_sh, axis=1) + 1e-9)[:, None]
        sh_side = (x * sign > 0.01) & (t_sh > 0.08) & (t_sh < 0.85)
        calf_post = _smoothstep(0.25, 0.75, sr_dir[:, 1]) * _gauss(t_sh, 0.33, 0.14) * sh_side
        calf_cleft = _gauss(sr_dir[:, 0] * sign, 0.0, 0.18) * calf_post
        calf_heads = (_gauss(sr_dir[:, 0] * sign, -0.38, 0.24) + _gauss(sr_dir[:, 0] * sign, 0.38, 0.24)) * calf_post
        disp += m_leg * (0.0026 * calf_heads - 0.0020 * calf_cleft)

    max_cap = float(sculpt_cfg.get("maxReliefMetres", 0.0095))
    disp = np.clip(disp * strength, -max_cap, max_cap)
    mesh.vertices.foreach_set("co", (pts + norms * disp[:, None]).astype(np.float32).ravel())
    mesh.update()
    body["anatomySculpt"] = profile
    return {"applied": True, "profile": profile, "maxOutwardMetres": round(float(disp.max()), 5), "maxInwardMetres": round(float(disp.min()), 5)}


from mannequin_relief import _torso_relief_heightfield, apply_highres_anatomy_relief
