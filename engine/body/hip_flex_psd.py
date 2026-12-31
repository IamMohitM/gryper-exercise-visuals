"""Anatomical hip-socket weight smoothing & angle-driven Hip-Flexion PSD for Athletic mannequins.

Excludes global ORCO Corrective Smooth inside the hip band, smooths hip weights, bakes Blender
DQS + LENGTH_WEIGHTED Corrective Smooth on the closed body mesh into mirrored LBS `hip_flex.{L,R}`
shape keys via exact SVD inverse, transfers posed displacement onto shorts with 4.2 mm clearance,
and drives keys from pelvis-to-thigh flexion (`35..126 deg`).
"""
import math

HIP_FLEX_RAMP_DEGREES = (35.0, 126.0)
HIP_FLEX_POWER = 1.15
HIP_BONES = ("pelvis", "spine", "thigh.L", "thigh.R")
NON_DEFORM_PREFIXES = ("dqs_", "cs_", "muscle.", "AnatomyRelief", "Hollow.", "Shoulder.", "pec.")
CS_ITERATIONS, CS_SCALE, SVD_MAX_R_SCALE, SVD_LAMBDA2, GLUTE_TUCK_SCALE = 65, 1.0, 0.165, 0.003, 0.012


def _smoothstep_scalar(x, lo, hi):
    t = max(0.0, min(1.0, (x - lo) / max(hi - lo, 1e-9)))
    return t * t * (3.0 - 2.0 * t)


def hip_flex_weight(flex_deg, ramp=HIP_FLEX_RAMP_DEGREES, power=HIP_FLEX_POWER):
    """Smooth, monotonic PSD driver in [0, 1] from sagittal pelvis-to-thigh flexion angle (deg)."""
    s = _smoothstep_scalar(float(flex_deg), float(ramp[0]), float(ramp[1]))
    return s ** float(power) if s > 0.0 else 0.0


def _ss(np, x, lo, hi):
    t = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _norm_vec(np, v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _weight_table(np, obj):
    names = [g.name for g in obj.vertex_groups]
    w = np.zeros((len(obj.data.vertices), len(names)), dtype=np.float64)
    for v in obj.data.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    return names, w


def _build_adj(mesh):
    adj = [[] for _ in range(len(mesh.vertices))]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    return adj


def _smooth_masked(np, arr, adj, mask, passes, blend):
    out, active = arr.copy(), np.flatnonzero(mask > 1e-4)
    for _ in range(passes):
        nxt = out.copy()
        for vi in active:
            if adj[vi]:
                nxt[vi] = out[vi] + (blend * mask[vi]) * (out[adj[vi]].mean(axis=0) - out[vi])
        out = nxt
    return out


def _transfer_kdtree(np, shorts, kd, src_arr, k=4):
    out = np.zeros((len(shorts.data.vertices), src_arr.shape[1]), dtype=np.float64)
    for sv in shorts.data.vertices:
        wsum, acc = 0.0, np.zeros(src_arr.shape[1], dtype=np.float64)
        for _, idx, dist in kd.find_n(sv.co, k):
            wi = 1.0 / max(dist, 1e-4)
            wsum += wi
            acc += wi * src_arr[idx]
        out[sv.index] = acc / max(wsum, 1e-9)
    return out


def _vertex_normals(np, pts, polys):
    vnorm = np.zeros_like(pts)
    for vs in polys:
        nrm = np.cross(pts[vs[1]] - pts[vs[0]], pts[vs[2]] - pts[vs[0]])
        for vi in vs:
            vnorm[vi] += nrm
    return vnorm / np.maximum(np.linalg.norm(vnorm, axis=1, keepdims=True), 1e-12)


def _eval_lbs(np, rest, bone_cols, weights, deltas, eye3):
    n = len(rest)
    M_lbs, p_lbs = np.zeros((n, 3, 3), dtype=np.float64), np.zeros((n, 3), dtype=np.float64)
    for col, nm in bone_cols:
        wc = weights[:, col]
        nz = wc > 1e-6
        if not np.any(nz):
            continue
        if nm in deltas:
            R, tr = deltas[nm][:3, :3], deltas[nm][:3, 3]
            M_lbs[nz] += wc[nz, None, None] * R[None, :, :]
            p_lbs[nz] += wc[nz, None] * (rest[nz] @ R.T + tr[None, :])
        else:
            M_lbs[nz] += wc[nz, None, None] * eye3[None, :, :]
            p_lbs[nz] += wc[nz, None] * rest[nz]
    return M_lbs, p_lbs


def _svd_invert_lbs(np, M_lbs, dp, max_r, lam2=SVD_LAMBDA2):
    delta_rest = np.zeros((len(dp), 3), dtype=np.float64)
    for vi in np.flatnonzero(np.linalg.norm(dp, axis=1) > 1e-6):
        U, S, Vt = np.linalg.svd(M_lbs[vi])
        dr = (Vt.T * (S / (S * S + lam2))[None, :]) @ (U.T @ dp[vi])
        nrm = float(np.linalg.norm(dr))
        delta_rest[vi] = dr * (max_r / nrm) if nrm > max_r else dr
    return delta_rest


def _set_cs_hip_exclusion(np, body, rig, shorts=None):
    """Exclude global ORCO Corrective Smooth strictly inside the hip band."""
    rest = np.array([v.co for v in body.data.vertices], dtype=np.float64)
    hip_z = 0.5 * (float(rig.data.bones["thigh.L"].head_local[2]) + float(rig.data.bones["thigh.R"].head_local[2]))
    thigh_len = float(rig.data.bones["thigh.L"].length)
    scale = thigh_len / 0.442
    in_hip = _ss(np, rest[:, 2], hip_z - 0.44 * thigh_len, hip_z - 0.24 * thigh_len) * _ss(np, hip_z + 0.24 * scale - rest[:, 2], 0.0, 0.08 * scale)
    cs_w = np.clip(1.0 - in_hip, 0.0, 1.0)
    vg = body.vertex_groups.get("cs_keep") or body.vertex_groups.new(name="cs_keep")
    for vi in range(len(rest)):
        val = float(cs_w[vi])
        vg.add([vi], val, "REPLACE") if val > 1e-4 else vg.remove([vi])
    for m in body.modifiers:
        if m.type == "CORRECTIVE_SMOOTH" and m.vertex_group in ("", "cs_keep"):
            m.vertex_group, m.invert_vertex_group = "cs_keep", False
    if shorts is not None:
        for m in list(shorts.modifiers):
            if m.type == "CORRECTIVE_SMOOTH":
                shorts.modifiers.remove(m)


def _smooth_hip_weights(np, body, rig, shorts=None, kd=None, passes=28, factor=0.65):
    """Laplacian-smooth pelvis/spine/thigh weights strictly inside the hip socket band."""
    rest = np.array([v.co for v in body.data.vertices], dtype=np.float64)
    names, w = _weight_table(np, body)
    adj = _build_adj(body.data)
    hip_z = 0.5 * (float(rig.data.bones["thigh.L"].head_local[2]) + float(rig.data.bones["thigh.R"].head_local[2]))
    thigh_len = float(rig.data.bones["thigh.L"].length)
    scale = thigh_len / 0.442
    hip_cols = [i for i, nm in enumerate(names) if nm in HIP_BONES]
    other_cols = [i for i, nm in enumerate(names) if nm not in HIP_BONES and not nm.startswith(NON_DEFORM_PREFIXES)]

    mask = _ss(np, rest[:, 2], hip_z - 0.48 * thigh_len, hip_z - 0.16 * thigh_len) * _ss(np, hip_z + 0.22 * scale - rest[:, 2], 0.0, 0.08 * scale)
    if other_cols:
        mask *= np.clip(1.0 - w[:, other_cols].sum(axis=1) * 10.0, 0.0, 1.0)

    active = np.flatnonzero(mask > 1e-4)
    sub = _smooth_masked(np, w[:, hip_cols], adj, mask, passes=passes, blend=factor)
    orig_sum, new_sum = w[:, hip_cols].sum(axis=1), sub.sum(axis=1)
    safe = (orig_sum > 1e-6) & (new_sum > 1e-6)
    sub[safe] *= (orig_sum[safe] / new_sum[safe])[:, None]

    for ci_l, ci in enumerate(hip_cols):
        vg = body.vertex_groups[names[ci]]
        for vi in active:
            val = float(sub[vi, ci_l])
            vg.add([int(vi)], val, "REPLACE") if val > 1e-6 else vg.remove([int(vi)])

    if shorts is not None and kd is not None:
        s_groups = {g.name: g for g in shorts.vertex_groups}
        for nm in HIP_BONES:
            s_groups.setdefault(nm, shorts.vertex_groups.new(name=nm))
        s_sub = _transfer_kdtree(np, shorts, kd, sub, k=4)
        sums = s_sub.sum(axis=1)
        for vi in np.flatnonzero(sums > 1e-6):
            row = s_sub[vi] / sums[vi]
            for ci_l, ci in enumerate(hip_cols):
                vg, val = s_groups[names[ci]], float(row[ci_l])
                vg.add([int(vi)], val, "REPLACE") if val > 1e-6 else vg.remove([int(vi)])
    return int(len(active))


def _eval_canonical_body_dqscs(bpy, np, Matrix, Quaternion, body, rig, rest, side, sign, scale, flex_deg=128.0, abd_deg=4.5):
    """Evaluate exact Blender DQS + LENGTH_WEIGHTED Corrective Smooth and LBS on the closed body."""
    saved = {pb.name: pb.matrix_basis.copy() for pb in rig.pose.bones}
    saved_mute = [(c, c.mute) for pb in rig.pose.bones for c in pb.constraints]
    saved_action = rig.animation_data.action if rig.animation_data else None
    if rig.animation_data:
        rig.animation_data.action = None
    for c, _ in saved_mute:
        c.mute = True
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    head = rig.data.bones[f"thigh.{side}"].head_local.copy()
    q = (Quaternion((1.0, 0.0, 0.0), -math.radians(flex_deg)) @ Quaternion((0.0, 1.0, 0.0), -sign * math.radians(abd_deg))).normalized()
    pb_th = rig.pose.bones[f"thigh.{side}"]
    pb_th.matrix = (Matrix.Translation(head) @ q.to_matrix().to_4x4() @ Matrix.Translation(-head)) @ pb_th.bone.matrix_local
    bpy.context.view_layer.update()

    exact_deltas = {}
    for pb in rig.pose.bones:
        d = pb.matrix @ pb.bone.matrix_local.inverted()
        if max(abs(d[r][c] - (1.0 if r == c else 0.0)) for r in range(4) for c in range(4)) > 1e-7:
            exact_deltas[pb.name] = np.array(d, dtype=np.float64)

    tmp_mesh = body.data.copy()
    tmp_obj = bpy.data.objects.new("_tmp_hip_dqscs", tmp_mesh)
    tmp_obj.matrix_world = body.matrix_world.copy()
    bpy.context.scene.collection.objects.link(tmp_obj)
    if tmp_obj.data.shape_keys:
        for kb in list(tmp_obj.data.shape_keys.key_blocks)[::-1]:
            tmp_obj.shape_key_remove(kb)
    for vg in body.vertex_groups:
        tmp_obj.vertex_groups.new(name=vg.name)
    for v in body.data.vertices:
        for g in v.groups:
            tmp_obj.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")

    vg_cs = tmp_obj.vertex_groups.new(name="_hip_cs")
    hip_z = float(head[2])
    for vi in range(len(rest)):
        dz = (rest[vi, 2] - hip_z) / scale
        w = _smoothstep_scalar(rest[vi, 0] * sign, 0.004, 0.038) * _smoothstep_scalar(dz + 0.28, 0.0, 0.08) * _smoothstep_scalar(0.24 - dz, 0.0, 0.08)
        if w > 1e-4:
            vg_cs.add([vi], w, "REPLACE")

    arm = tmp_obj.modifiers.new("Arm", "ARMATURE")
    arm.object, arm.use_deform_preserve_volume = rig, True
    cs = tmp_obj.modifiers.new("CS", "CORRECTIVE_SMOOTH")
    cs.smooth_type, cs.factor, cs.iterations, cs.scale, cs.vertex_group = "LENGTH_WEIGHTED", 1.0, CS_ITERATIONS, CS_SCALE, "_hip_cs"

    def _eval_verts():
        bpy.context.view_layer.update()
        ev = tmp_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        em = ev.to_mesh()
        pts = np.array([v.co for v in em.vertices], dtype=np.float64)
        ev.to_mesh_clear()
        return pts

    p_tgt = _eval_verts()
    cs.show_viewport, arm.use_deform_preserve_volume = False, False
    p_lbs = _eval_verts()

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)
    for c, mval in saved_mute:
        c.mute = mval
    if rig.animation_data:
        rig.animation_data.action = saved_action
    for nm, mb in saved.items():
        rig.pose.bones[nm].matrix_basis = mb
    bpy.context.view_layer.update()
    return p_tgt, p_lbs, exact_deltas


def _apply_shorts_psd_key(np, Vector, KDTree, shorts, kd, s_rest, s_bone_cols, s_weights, s_adj,
                          deltas, eye3, p_body_actual, n_body_actual, dp_actual, side, sign, scale):
    """Transfer posed DQS+CS body displacement onto shorts and invert natively via LBS SVD."""
    s_dp = _transfer_kdtree(np, shorts, kd, dp_actual, k=8)
    s_M, s_plbs = _eval_lbs(np, s_rest, s_bone_cols, s_weights, deltas, eye3)
    s_side = _ss(np, s_rest[:, 0] * sign, 0.004, 0.038)
    s_delta = _svd_invert_lbs(np, s_M, s_dp * s_side[:, None], max_r=SVD_MAX_R_SCALE * scale, lam2=SVD_LAMBDA2)
    s_delta = _smooth_masked(np, s_delta, s_adj, np.where(np.linalg.norm(s_delta, axis=1) > 1e-6, 1.0, 0.0), 2, 0.25)

    kd_posed = KDTree(len(p_body_actual))
    for i in range(len(p_body_actual)):
        kd_posed.insert(Vector(p_body_actual[i]), i)
    kd_posed.balance()

    s_posed = s_plbs + np.einsum("nij,nj->ni", s_M, s_delta)
    min_clear, extra_dp = 0.0042 * scale, np.zeros_like(s_rest)
    for vi in np.flatnonzero(s_side > 0.05):
        _, b_idx, _ = kd_posed.find(Vector(s_posed[vi]))
        bn = n_body_actual[b_idx]
        signed_d = float(np.dot(s_posed[vi] - p_body_actual[b_idx], bn))
        if signed_d < min_clear:
            extra_dp[vi] = (min_clear - signed_d) * s_side[vi] * bn
    if np.linalg.norm(extra_dp, axis=1).max() > 1e-6:
        extra_dr = _svd_invert_lbs(np, s_M, extra_dp, max_r=0.045 * scale, lam2=0.008)
        s_delta += _smooth_masked(np, extra_dr, s_adj, np.where(np.linalg.norm(extra_dr, axis=1) > 1e-6, 1.0, 0.0), 2, 0.30)

    s_sk = shorts.shape_key_add(name=f"hip_flex.{side}", from_mix=False)
    s_sk.value, s_sk.slider_min, s_sk.slider_max = 0.0, 0.0, 1.25
    for sv in shorts.data.vertices:
        s_sk.data[sv.index].co = sv.co + Vector(s_delta[sv.index])


def apply_hip_flex_psd(body, rig, shorts=None):
    """Apply hip-band CS exclusion, weight smoothing, and `hip_flex.{L,R}` PSD keys on body & shorts."""
    if body is None or rig is None or "thigh.L" not in rig.data.bones or "pelvis" not in rig.data.bones:
        return {"enabled": False}

    import bpy
    import numpy as np
    from mathutils import Matrix, Quaternion, Vector
    from mathutils.kdtree import KDTree

    rest = np.array([v.co for v in body.data.vertices], dtype=np.float64)
    n, kd = len(rest), None
    if shorts is not None:
        kd = KDTree(n)
        for i in range(n):
            kd.insert(Vector(rest[i]), i)
        kd.balance()

    _set_cs_hip_exclusion(np, body, rig, shorts=shorts)
    smoothed_count = _smooth_hip_weights(np, body, rig, shorts=shorts, kd=kd)
    names, weights = _weight_table(np, body)
    adj, polys = _build_adj(body.data), [list(p.vertices) for p in body.data.polygons]
    bone_cols = [(i, nm) for i, nm in enumerate(names) if nm in rig.data.bones]

    if shorts is not None:
        s_rest = np.array([v.co for v in shorts.data.vertices], dtype=np.float64)
        s_names, s_weights = _weight_table(np, shorts)
        s_adj = _build_adj(shorts.data)
        s_bone_cols = [(i, nm) for i, nm in enumerate(s_names) if nm in rig.data.bones]

    for obj in (body, shorts):
        if obj is None:
            continue
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        for nm in ("hip_flex.L", "hip_flex.R"):
            if (kb := obj.data.shape_keys.key_blocks.get(nm)) is not None:
                obj.shape_key_remove(kb)

    eye3, scale, max_disp = np.eye(3, dtype=np.float64), float(rig.data.bones["thigh.L"].length) / 0.442, 0.0
    for side, sign in (("L", 1.0), ("R", -1.0)):
        p_tgt, p_lbs_bl, deltas = _eval_canonical_body_dqscs(bpy, np, Matrix, Quaternion, body, rig, rest, side, sign, scale)
        hip_p = np.array(rig.data.bones[f"thigh.{side}"].head_local, dtype=np.float64)
        knee_r = np.array(rig.data.bones[f"thigh.{side}"].tail_local, dtype=np.float64)
        d_th = deltas[f"thigh.{side}"]
        u_fem = _norm_vec(np, (d_th[:3, :3] @ knee_r + d_th[:3, 3]) - hip_p)
        n_up = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), u_fem)
        n_up = _norm_vec(np, -n_up if n_up[2] < 0 else n_up)

        M_lbs, p_lbs = _eval_lbs(np, rest, bone_cols, weights, deltas, eye3)
        side_w = _ss(np, rest[:, 0] * sign, 0.004, 0.038)
        z_rel, y_rel = (rest[:, 2] - hip_p[2]) / scale, (rest[:, 1] - hip_p[1]) / scale

        if GLUTE_TUCK_SCALE > 0.0:
            h_up = ((p_tgt - hip_p[None, :]) / scale) @ n_up
            m_lg = side_w * _ss(np, y_rel, -0.01, 0.05) * _ss(np, -0.02 - z_rel, 0.0, 0.06) * _ss(np, z_rel + 0.16, 0.0, 0.05) * _ss(np, -0.02 - h_up, 0.0, 0.06)
            p_tgt += (GLUTE_TUCK_SCALE * scale * m_lg)[:, None] * _norm_vec(np, 0.85 * n_up + 0.35 * u_fem)[None, :]

        hip_env = side_w * _ss(np, 0.28 - z_rel, 0.0, 0.06) * _ss(np, z_rel + 0.36, 0.0, 0.08)
        delta_rest = _svd_invert_lbs(np, M_lbs, (p_tgt - p_lbs_bl) * hip_env[:, None], max_r=SVD_MAX_R_SCALE * scale, lam2=SVD_LAMBDA2)
        delta_rest = _smooth_masked(np, delta_rest, adj, np.where(np.linalg.norm(delta_rest, axis=1) > 1e-6, 1.0, 0.0), 2, 0.25)
        max_disp = max(max_disp, float(np.linalg.norm(delta_rest, axis=1).max()))

        sk = body.shape_key_add(name=f"hip_flex.{side}", from_mix=False)
        sk.value, sk.slider_min, sk.slider_max = 0.0, 0.0, 1.25
        for vi in range(n):
            sk.data[vi].co = Vector(rest[vi] + delta_rest[vi])

        if shorts is not None and kd is not None:
            p_body_actual = p_lbs + np.einsum("nij,nj->ni", M_lbs, delta_rest)
            _apply_shorts_psd_key(
                np, Vector, KDTree, shorts, kd, s_rest, s_bone_cols, s_weights, s_adj,
                deltas, eye3, p_body_actual, _vertex_normals(np, p_body_actual, polys),
                p_body_actual - p_lbs, side, sign, scale,
            )

    rig["hipFlexPsd"] = True
    body["hipFlexPsdSmoothedVertices"] = smoothed_count
    return {"enabled": True, "smoothedVertices": smoothed_count, "maxRestDisplacementMetres": round(max_disp, 5)}


def _hip_flexion_deg(rig, side):
    pb_pe, pb_th = rig.pose.bones["pelvis"], rig.pose.bones[f"thigh.{side}"]
    d_pe = pb_pe.matrix.to_3x3().normalized() @ rig.data.bones["pelvis"].matrix_local.to_3x3().transposed()
    d_th = pb_th.matrix.to_3x3().normalized() @ rig.data.bones[f"thigh.{side}"].matrix_local.to_3x3().transposed()
    rest_dir = (rig.data.bones[f"thigh.{side}"].tail_local - rig.data.bones[f"thigh.{side}"].head_local).normalized()
    posed_in_pe = (d_pe.transposed() @ d_th) @ rest_dir
    return max(0.0, math.degrees(math.atan2(-posed_in_pe.y, -posed_in_pe.z)))


def sync_hip_flex_psd_keys(rig, frame=None):
    """Set (and optionally keyframe) `hip_flex.{L,R}` shape keys on all meshes bound to `rig`."""
    import bpy

    if "pelvis" not in rig.pose.bones or "thigh.L" not in rig.pose.bones:
        return
    bpy.context.view_layer.update()
    vals = {side: hip_flex_weight(_hip_flexion_deg(rig, side)) for side in ("L", "R")}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.shape_keys:
            continue
        if not any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers):
            continue
        for side, val in vals.items():
            kb = obj.data.shape_keys.key_blocks.get(f"hip_flex.{side}")
            if kb is not None:
                kb.value = val
                if frame is not None:
                    kb.keyframe_insert("value", frame=frame)
