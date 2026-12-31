"""Elevation-driven anatomical overhead deltoid cap & anterior-axilla pose-space corrective shape keys.

Builds exact mirrored rest-space shape keys (`overhead_deltoid.L`, `overhead_deltoid.R`) purely from
the character's skeleton and clean LBS weights via damped inverse-LBS of a canonical overhead pose.
Completely exercise-agnostic: driven strictly by humeral elevation angle (> 95 deg -> 170 deg),
so standing, curl, row, and 90 deg raise poses stay 100% untouched (value = 0.0).
"""
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from body_rig import arm_coordinates, smoothstep
import shoulders


def _canonical_overhead_transforms(rig, side, sign, twist_share, oh_blend):
    """Analytically compute 4x4 delta matrices (posed @ rest_inv) for canonical 170 deg overhead."""
    native_sh = shoulders.stored(rig)
    rest_hip = Vector(rig.data.bones["spine"].head_local)
    segs_sh, joints_sh, rots_sh = shoulders.targets(
        native_sh, rest_hip, rest_hip, 0.0, 0.0, elevation={side: 1.0, ("R" if side == "L" else "L"): 1.0}
    )

    deltas = {}
    sh_head = joints_sh[f"shoulder.{side}"]
    for bname in (f"clavicle.{side}", f"shoulder01.{side}"):
        b = rig.data.bones[bname]
        a, c = segs_sh[bname]
        rot = rots_sh[bname] @ b.matrix_local.to_3x3()
        scale = (c - a).length / max(b.length, 1e-6)
        pm = Matrix.LocRotScale(a, rot.to_quaternion(), Vector((1.0, scale, 1.0)))
        deltas[bname] = pm @ b.matrix_local.inverted()

    # Canonical 170 deg overhead humerus matching natural 30 deg outward-back olecranon (biceps forward-medial)
    b_ua = rig.data.bones[f"upper_arm.{side}"]
    rest_m = b_ua.matrix_local.to_3x3()
    rest_y = (b_ua.tail_local - b_ua.head_local).normalized()
    target_y = Vector((sign * 0.065, -0.161, 0.985)).normalized()
    rest_o = Vector(rig[f"olecranonRest.{side}"])
    want_o = Vector((sign * 0.50, 0.866, 0.0))
    from arm_frames import frame as arm_frame
    ua_m = arm_frame(target_y, want_o) @ arm_frame(rest_y, rest_o).transposed() @ rest_m

    ua_pm = Matrix.LocRotScale(sh_head, ua_m.to_quaternion(), Vector((1.0, 1.0, 1.0)))
    deltas[f"upper_arm.{side}"] = ua_pm @ b_ua.matrix_local.inverted()

    # Match sync_proximal_upper_arm's decoupled swing + pure bone-Y axial twist
    prox_name = f"upper_arm.prox.{side}"
    if prox_name in rig.data.bones:
        sh_delta = deltas[f"shoulder01.{side}"].to_3x3()
        sh_rest_m = sh_delta @ rest_m
        sh_y = sh_rest_m.col[1].normalized()
        swing_q = sh_y.rotation_difference(target_y)
        full_swing_m = swing_q.to_matrix() @ sh_rest_m
        twist_local_q = (full_swing_m.transposed() @ ua_m).to_quaternion()
        swing_frac = 1.0 - oh_blend
        part_swing_m = Quaternion().slerp(swing_q, swing_frac).to_matrix() @ sh_rest_m
        prox_q = (part_swing_m @ Quaternion().slerp(twist_local_q, twist_share).to_matrix()).to_quaternion()
        b_px = rig.data.bones[prox_name]
        px_pm = Matrix.LocRotScale(sh_head, prox_q, Vector((1.0, 1.0, 1.0)))
        deltas[prox_name] = px_pm @ b_px.matrix_local.inverted()

    fa_name = f"forearm.{side}"
    if fa_name in rig.data.bones:
        b_fa = rig.data.bones[fa_name]
        fa_pm = deltas[f"upper_arm.{side}"] @ b_fa.matrix_local
        deltas[fa_name] = fa_pm @ b_fa.matrix_local.inverted()

    ua_tail = sh_head + target_y * b_ua.length
    return deltas, np.array(sh_head, np.float64), np.array(ua_tail, np.float64)


def _smooth_and_invert_psd(delta_posed, M_lbs, adj, max_rest, eye3, passes=5):
    """Smooth posed corrective delta, damped-invert to rest space, and smooth rest delta."""
    n = len(delta_posed)
    dp = delta_posed.copy()
    for _ in range(passes):
        nxt = dp.copy()
        for vi in np.flatnonzero(np.linalg.norm(dp, axis=1) > 1e-6):
            nbrs = adj[vi]
            if nbrs:
                nxt[vi] = 0.55 * dp[vi] + 0.45 * dp[nbrs].mean(axis=0)
        dp = nxt

    delta_rest = np.zeros((n, 3), dtype=np.float64)
    for vi in np.flatnonzero(np.linalg.norm(dp, axis=1) > 1e-6):
        M = M_lbs[vi]
        dr = np.linalg.solve(M.T @ M + 0.08 * eye3, M.T @ dp[vi])
        nrm = float(np.linalg.norm(dr))
        if nrm > max_rest:
            dr *= max_rest / nrm
        delta_rest[vi] = dr

    for _ in range(max(1, passes - 1)):
        nxt = delta_rest.copy()
        for vi in np.flatnonzero(np.linalg.norm(delta_rest, axis=1) > 1e-6):
            nbrs = adj[vi]
            if nbrs:
                nxt[vi] = 0.60 * delta_rest[vi] + 0.40 * delta_rest[nbrs].mean(axis=0)
        delta_rest = nxt
    return delta_rest


def build_overhead_corrective_keys(body, rig, rest, names, weights, settings):
    """Create rest-space `overhead_deltoid.{L,R}` and `overhead_lat.{L,R}` corrective shape keys."""
    cfg = settings.get("overheadCorrective", {})
    if not cfg.get("enabled", True):
        return {"enabled": False}

    split_cfg = settings.get("twistSplit", {})
    twist_share = float(split_cfg.get("proximalTwistShare", 0.42))
    oh_blend = float(split_cfg.get("overheadGeodesicBlend", 0.0))
    delt_amp = float(cfg.get("deltoidRestoreMetres", 0.008))
    ant_delt_amp = float(cfg.get("anteriorDeltoidRestoreMetres", 0.004))
    taper_amp = float(cfg.get("midArmTaperMetres", 0.0))
    axilla_fill = float(cfg.get("axillaFillMetres", 0.002))
    lat_amp = float(cfg.get("latRestoreMetres", 0.0))
    max_rest = float(cfg.get("maxRestDisplacementMetres", 0.018))
    ramp = cfg.get("elevationRampDegrees", [95.0, 170.0])
    lat_ramp = cfg.get("latElevationRampDegrees", [105.0, 165.0])

    n = len(rest)
    adj = [[] for _ in range(n)]
    for e in body.data.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    if body.data.shape_keys:
        for nm in ("overhead_deltoid.L", "overhead_deltoid.R", "overhead_lat.L", "overhead_lat.R"):
            kb = body.data.shape_keys.key_blocks.get(nm)
            if kb is not None:
                body.shape_key_remove(kb)
    else:
        body.shape_key_add(name="Basis", from_mix=False)

    hip_z = float(rig.data.bones["spine"].head_local[2])
    neck_z = float(rig.data.bones["spine"].tail_local[2])
    torso_h = max(0.35, neck_z - hip_z)
    sh_w = max(0.12, 0.5 * (float(rig.data.bones["upper_arm.L"].head_local[0]) - float(rig.data.bones["upper_arm.R"].head_local[0])))
    rest_hn = (rest[:, 2] - hip_z) / torso_h
    rest_norms = np.array([v.normal for v in body.data.vertices], dtype=np.float64)

    stats = {"enabled": True, "elevationRampDegrees": ramp, "latElevationRampDegrees": lat_ramp}
    eye3 = np.eye(3, dtype=np.float64)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        deltas, sh_p, ua_t = _canonical_overhead_transforms(rig, side, sign, twist_share, oh_blend)
        coords = arm_coordinates(rig, rest, side)

        M_lbs = np.zeros((n, 3, 3), dtype=np.float64)
        posed = np.zeros((n, 3), dtype=np.float64)
        for col, nm in enumerate(names):
            wc = weights[:, col]
            nz = wc > 1e-6
            if not np.any(nz):
                continue
            if nm in deltas:
                d4 = np.array(deltas[nm], dtype=np.float64)
                R, tr = d4[:3, :3], d4[:3, 3]
                M_lbs[nz] += wc[nz, None, None] * R[None, :, :]
                posed[nz] += wc[nz, None] * (rest[nz] @ R.T + tr[None, :])
            else:
                M_lbs[nz] += wc[nz, None, None] * eye3[None, :, :]
                posed[nz] += wc[nz, None] * rest[nz]

        delta_posed = np.zeros((n, 3), dtype=np.float64)
        ua_ax = ua_t - sh_p
        ua_u = ua_ax / max(float(np.linalg.norm(ua_ax)), 1e-6)
        rel = posed - sh_p
        s = rel @ ua_u
        rad_v = rel - np.outer(s, ua_u)
        rad_d = np.linalg.norm(rad_v, axis=1) + 1e-9
        rad_dir = rad_v / rad_d[:, None]
        same_side = smoothstep(posed[:, 0] * sign, [0.06, 0.12])
        near_arm = smoothstep(0.16 - rad_d, [0.0, 0.05])
        out_comp = rad_dir[:, 0] * sign

        # 1. Subtle anterior-superior acromion-deltoid transition cushion (never pushes neck-medial or outer mid-arm)
        rest_ant = smoothstep(-coords["outward"][:, 1], [0.15, 0.70]) * smoothstep(coords["outward"][:, 0] * sign, [-0.10, 0.45])
        rest_delt_t = smoothstep(coords["t"], [-0.14, 0.02]) * smoothstep(0.20 - coords["t"], [0.0, 0.12])
        ant_env = rest_ant * rest_delt_t * np.exp(-0.5 * ((s - 0.004) / 0.038) ** 2) * same_side * near_arm
        push_ant = np.array([sign * 0.38, -0.90, 0.22], dtype=np.float64)
        push_ant /= np.linalg.norm(push_ant)
        delta_posed += ((delt_amp + ant_delt_amp) * ant_env)[:, None] * push_ant[None, :]

        # 2. Anterior-Axilla Crease Fill (smooths LBS vertical trench between anterior pec fold and inner upper arm)
        if axilla_fill > 0.0:
            dx_c = (posed[:, 0] - (sh_p[0] - sign * 0.022)) / 0.048
            dz_c = (posed[:, 2] - (sh_p[2] - 0.008)) / 0.068
            dy_c = smoothstep(-0.002 - posed[:, 1], [0.0, 0.052])
            crease_mask = np.exp(-0.5 * (dx_c ** 2 + dz_c ** 2)) * dy_c * same_side
            fill_dir = np.array([sign * 0.24, -0.95, 0.20], dtype=np.float64)
            fill_dir /= np.linalg.norm(fill_dir)
            delta_posed += (axilla_fill * crease_mask)[:, None] * fill_dir[None, :]

        # Ease the raised outer pec into the upper arm. The narrow forward ridge
        # sits below the shoulder, with its base sweeping medially over the ribs.
        release = float(cfg.get("pectoralReleaseMetres", 0.0))
        if release:
            scale = sh_w / 0.20
            x = rel[:, 0] * sign / scale
            z = rel[:, 2] / scale
            front = smoothstep(-rel[:, 1] / scale, [0.005, 0.056])
            # Round the anterior deltoid, then taper the upper edge of the pec
            # toward the inner arm instead of carrying it straight up the arm.
            axis = -0.021 + 0.72 * (z + 0.042)
            gap = np.exp(-0.5 * (((x - axis) / 0.024)**2 + ((z + 0.035) / 0.061)**2))
            delta_posed[:, 1] += release * front * same_side * gap
            cap = np.exp(-0.5 * (((x + 0.035) / 0.035)**2 + ((z - 0.012) / 0.060)**2))
            delta_posed[:, 1] -= 0.92 * release * front * same_side * cap

            hollow = np.exp(-0.5 * (((x - 0.038) / 0.030)**2 + ((z + 0.055) / 0.060)**2))
            delta_posed[:, 0] -= sign * release * 1.10 * hollow * smoothstep(-rel[:,1], [-0.07, 0.036])
            delta_posed[:, 1] += release * 0.62 * hollow * front

        # 3. Optional posterior-triceps streamline
        if taper_amp > 0.0:
            mid_bulge = np.exp(-0.5 * ((s - 0.105) / 0.050) ** 2) * smoothstep(rad_dir[:, 1], [0.15, 0.70]) * same_side * near_arm
            delta_posed -= (taper_amp * mid_bulge)[:, None] * rad_dir

        delta_rest = _smooth_and_invert_psd(delta_posed, M_lbs, adj, max_rest, eye3, 1 if release else 5)
        sk = body.shape_key_add(name=f"overhead_deltoid.{side}", from_mix=False)
        sk.value = 0.0
        sk.data.foreach_set("co", (rest + delta_rest).astype(np.float32).ravel())
        if release:
            # The final crease is produced by the rig's corrective smoothing.
            # Fair only this patch after deformation and before subdivision.
            ridge = np.exp(-0.5 * (((x - .021) / .036)**2 + ((z + .046) / .064)**2
                                    + ((rel[:, 1] / scale + .080) / .052)**2))
            _finish_fold(body, sk, ridge, side)
            # Use the canonical posed surface to locate the hollow alongside
            # the insertion, with a separate convex deltoid and clavicle.
            q = (rel + np.einsum("nij,nj->ni", M_lbs, delta_rest)) / scale
            _sculpt_fold(body, sk, side, sign, q, release * .75)
        stats[side] = {
            "activeVertices": int((np.linalg.norm(delta_rest, axis=1) > 1e-5).sum()),
            "maxRestMetres": round(float(np.linalg.norm(delta_rest, axis=1).max()), 5),
        }

        # 4. Overhead Latissimus Dorsi, Teres Major & Sub-Lat Rib Separation (separate elevation-driven key)
        if lat_amp > 0.0:
            delta_lat = np.zeros((n, 3), dtype=np.float64)
            rx_side = (rest[:, 0] * sign) / sh_w
            post_lat_n = smoothstep(rest_norms[:, 1], [-0.30, 0.20]) * smoothstep(rest_norms[:, 0] * sign, [0.18, 0.68])
            lat_axis = 0.54 + 0.44 * smoothstep(rest_hn, [0.28, 0.76])
            lat_sweep = (
                np.exp(-0.5 * ((rx_side - lat_axis) / 0.20) ** 2)
                * smoothstep(rest_hn, [0.30, 0.46]) * smoothstep(0.84 - rest_hn, [0.0, 0.10])
                * post_lat_n * smoothstep(rest[:, 0] * sign, [0.07, 0.12])
            )
            not_front_pit = smoothstep(rest[:, 1] - (sh_p[1] - 0.020), [0.0, 0.040])
            push_l = np.array([sign * 0.84, 0.44, 0.32], dtype=np.float64)
            push_l /= np.linalg.norm(push_l)
            delta_lat += (lat_amp * lat_sweep * not_front_pit)[:, None] * push_l[None, :]
            # Subtle anterolateral rib/serratus plane recess just anterior to outer lat wing for crisp front-view separation
            rib_n = smoothstep(rest_norms[:, 0] * sign, [0.22, 0.72]) * smoothstep(-rest_norms[:, 1], [0.05, 0.58])
            rib_hollow = (
                np.exp(-0.5 * ((rx_side - (lat_axis - 0.10)) / 0.14) ** 2)
                * smoothstep(rest_hn, [0.36, 0.48]) * smoothstep(0.68 - rest_hn, [0.0, 0.10])
                * rib_n * smoothstep(rest[:, 0] * sign, [0.08, 0.13])
            )
            in_dir = np.array([-sign * 0.78, 0.58, 0.22], dtype=np.float64)
            in_dir /= np.linalg.norm(in_dir)
            delta_lat += (0.26 * lat_amp * rib_hollow)[:, None] * in_dir[None, :]
            delta_lat_rest = _smooth_and_invert_psd(delta_lat, M_lbs, adj, min(max_rest, 0.012), eye3)
            sk_lat = body.shape_key_add(name=f"overhead_lat.{side}", from_mix=False)
            sk_lat.value = 0.0
            sk_lat.data.foreach_set("co", (rest + delta_lat_rest).astype(np.float32).ravel())
            stats[f"lat_{side}"] = {
                "activeVertices": int((np.linalg.norm(delta_lat_rest, axis=1) > 1e-5).sum()),
                "maxRestMetres": round(float(np.linalg.norm(delta_lat_rest, axis=1).max()), 5),
            }

    rig["overheadPsdRamp"] = [float(ramp[0]), float(ramp[1])]
    rig["overheadLatPsdRamp"] = [float(lat_ramp[0]), float(lat_ramp[1])]
    return stats


def _finish_fold(body, key, ridge, side):
    group = body.vertex_groups.new(name=f"pec.transition.{side}")
    for i in np.flatnonzero(ridge > .002):
        group.add([int(i)], float(ridge[i]), "REPLACE")
    smooth = body.modifiers.new(f"Pectoral transition {side}", "CORRECTIVE_SMOOTH")
    smooth.vertex_group = group.name
    smooth.use_only_smooth = True
    smooth.smooth_type = "LENGTH_WEIGHTED"
    smooth.iterations = 18
    body.modifiers.move(len(body.modifiers)-1, 2)
    _drive(smooth, "factor", key, .5)


def _sculpt_fold(body, key, side, sign, q, depth):
    x, y, z = q.T
    x = x * sign

    def lobe(cx, cy, cz, sx, sy, sz):
        return np.exp(-.5 * (((x-cx)/sx)**2 + ((y-cy)/sy)**2 + ((z-cz)/sz)**2))

    recess = lobe(.044, -.047, -.068, .049, .061, .056)
    sulcus = lobe(-.01+.70*(z+.03), -.077, -.034, .026, .045, .053)
    cap = lobe(-.038, -.044, .005, .034, .026, .052)
    collar = lobe(-.078, -.036, -.057, .037, .050, .036)
    field = .60*cap + .65*collar - 1.55*recess - .62*sulcus
    for label, direction in (("Hollow", -1), ("Shoulder", 1)):
        group = body.vertex_groups.new(name=f"{label}.{side}")
        for i in np.flatnonzero(field*direction > .002):
            group.add([int(i)], min(1., float(direction*field[i]/2)), "REPLACE")
        mod = body.modifiers.new(f"{label} contour {side}", "DISPLACE")
        mod.vertex_group = group.name
        mod.mid_level = 0.
        mod.direction = "NORMAL"
        index = next(i for i,m in enumerate(body.modifiers) if m.type == "SUBSURF")
        body.modifiers.move(len(body.modifiers)-1, index)
        _drive(mod, "strength", key, direction * depth * 2)


def _drive(modifier, prop_name, key, amplitude):
    driver = modifier.driver_add(prop_name).driver
    for prop in ("value", "mute"):
        var = driver.variables.new()
        var.name = prop
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        target.id_type = "KEY"
        target.id = key.id_data
        target.data_path = key.path_from_id(prop)
    driver.expression = f"{amplitude} * value * (1 - mute)"


def _fold_share(rig, side, elevation_weight):
    """Ease out the contour when the elbow rotates far forward of the reference.

    A high forward reach can present the opposite side of the arm to the
    chest. Compressing that surface as if it were the inner fold pinches it.
    """
    if elevation_weight <= .25:
        return 1.
    def delta(name):
        bone = rig.pose.bones[name]
        return (bone.matrix @ bone.bone.matrix_local.inverted()).to_3x3().normalized()

    elbow = delta("spine").inverted() @ delta(f"upper_arm.{side}") @ Vector(rig[f"olecranonRest.{side}"])
    forward = -elbow.normalized().y
    return 1. - .55 * smoothstep(forward, [.50, .92]) * smoothstep(elevation_weight, [.25, .70])


def _set_psd_key(rig, key_name, val, frame=None):
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.shape_keys:
            continue
        if not any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers):
            continue
        kb = obj.data.shape_keys.key_blocks.get(key_name)
        if kb is None:
            continue
        side = key_name[-1]
        if key_name.startswith("overhead_deltoid.") and obj.vertex_groups.get(f"Hollow.{side}"):
            kb.value = val * _fold_share(rig, side, val)
        else:
            kb.value = val
        if frame is not None:
            kb.keyframe_insert(data_path="value", frame=frame)


def sync_overhead_psd_keys(rig, side, elev_deg, frame=None):
    """Set (and optionally keyframe) `overhead_deltoid.{side}` and `overhead_lat.{side}` from humeral elevation."""
    for prop, prefix, default_ramp in (
        ("overheadPsdRamp", "overhead_deltoid", (95.0, 170.0)),
        ("overheadLatPsdRamp", "overhead_lat", (105.0, 165.0)),
    ):
        ramp = rig.get(prop)
        lo, hi = (float(ramp[0]), float(ramp[1])) if ramp else default_ramp
        t = max(0.0, min(1.0, (elev_deg - lo) / max(hi - lo, 1e-3)))
        val = t * t * (3.0 - 2.0 * t)
        _set_psd_key(rig, f"{prefix}.{side}", val, frame=frame)
