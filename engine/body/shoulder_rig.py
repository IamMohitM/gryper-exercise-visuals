"""Split upper-arm twist and smooth the skin weights near the armpit."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from body_rig import arm_coordinates, contour_amount, digest, mirror_error, smoothstep, trapezoid, weight_table
PROTECTED_PREFIXES = ("head", "hand.", "finger", "foot.", "thigh.", "shin.", "pelvis", "forearm")

METHOD = "athletic-shoulder-rig"


def load_athlete_settings(root, reference):
    if not isinstance(reference, str) or not reference.startswith("engine/data/") or ".." in reference:
        raise ValueError("bodyRig must be a engine/data/ path")
    data = json.loads((Path(root) / reference).read_text())
    if data.get("method") != METHOD:
        raise ValueError(f"Unsupported athletic bodyRig method: {data.get('method')}")
    return data


def _arm_elevation_deg(rig, pb_dist):
    """Humeral elevation angle in degrees (0=straight down along torso, 180=straight overhead)."""
    if "spine" in rig.pose.bones:
        pb_sp = rig.pose.bones["spine"]
        torso_up = (pb_sp.tail - pb_sp.head).normalized()
    else:
        torso_up = Vector((0.0, 0.0, 1.0))
    arm_dir = (pb_dist.tail - pb_dist.head).normalized()
    cos_a = max(-1.0, min(1.0, arm_dir.dot(-torso_up)))
    return math.degrees(math.acos(cos_a))


def sync_proximal_upper_arm(rig, side, frame=None, twist_share=None):
    """Pose upper_arm.prox.{side} with decoupled shoulder-relative swing & pure axial twist."""
    prox_name, dist_name, sh_name = f"upper_arm.prox.{side}", f"upper_arm.{side}", f"shoulder01.{side}"
    if prox_name not in rig.pose.bones or dist_name not in rig.pose.bones or sh_name not in rig.pose.bones:
        return
    if twist_share is None:
        twist_share = float(rig.get("proximalTwistShare", 0.28))

    pb_prox, pb_dist, pb_sh = rig.pose.bones[prox_name], rig.pose.bones[dist_name], rig.pose.bones[sh_name]
    sh_delta = pb_sh.matrix.to_3x3().normalized() @ pb_sh.bone.matrix_local.to_3x3().inverted()
    rest_m = pb_dist.bone.matrix_local.to_3x3()
    dist_m = pb_dist.matrix.to_3x3().normalized()
    sh_rest_m = sh_delta @ rest_m
    swing_q = sh_rest_m.col[1].normalized().rotation_difference(dist_m.col[1].normalized())
    full_swing_m = swing_q.to_matrix() @ sh_rest_m
    twist_local_q = (full_swing_m.transposed() @ dist_m).to_quaternion()

    elev_deg = _arm_elevation_deg(rig, pb_dist)
    oh_blend = float(rig.get("overheadGeodesicBlend", 0.28))
    oh_t = max(0.0, min(1.0, (elev_deg - 75.0) / 90.0))
    swing_frac = 1.0 - oh_blend * oh_t * oh_t * (3.0 - 2.0 * oh_t)

    part_swing_m = Quaternion().slerp(swing_q, swing_frac).to_matrix() @ sh_rest_m
    prox_m = part_swing_m @ Quaternion().slerp(twist_local_q, twist_share).to_matrix()
    prox_q = prox_m.to_quaternion()

    from mannequin import place
    length = (pb_dist.tail - pb_dist.head).length
    if frame is not None:
        place(rig, prox_name, pb_dist.head, prox_m, length, frame)
    else:
        from mathutils import Matrix
        pb_prox.rotation_mode = "QUATERNION"
        scale = length / max(pb_prox.bone.length, 1e-6)
        pb_prox.matrix = Matrix.LocRotScale(pb_dist.head.copy(), prox_q, Vector((1, scale, 1)))

    from shoulder_rig_psd import sync_overhead_psd_keys
    sync_overhead_psd_keys(rig, side, elev_deg, frame=frame)


def sync_all_proximal_upper_arms(rig, frame=None):
    """Sync both upper_arm.prox.L and upper_arm.prox.R if present on the rig."""
    if "upper_arm.prox.L" not in rig.pose.bones and "upper_arm.prox.R" not in rig.pose.bones:
        return
    bpy.context.view_layer.update()
    for side in ("L", "R"):
        sync_proximal_upper_arm(rig, side, frame=frame)


def _smooth_shoulder_weights(mesh, rig, rest, names, out_w, cfg):
    """Laplacian-smooth weights strictly within the shoulder/axilla transition zone."""
    passes = int(cfg.get("passes", 6))
    factor = float(cfg.get("factor", 0.55))
    radius = float(cfg.get("radiusMetres", 0.18))
    if passes <= 0 or factor <= 0.0:
        return out_w, 0

    n = len(rest)
    adj = [[] for _ in range(n)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    mask = np.zeros(n, np.float64)
    for side in ("L", "R"):
        sh = np.array(rig.data.bones[f"upper_arm.{side}"].head_local, np.float64)
        d = np.linalg.norm(rest - sh, axis=1)
        mask = np.maximum(mask, smoothstep(radius - d, (0.0, 0.10)))

    prot_cols = [
        i for i, nm in enumerate(names)
        if nm.startswith(("head", "forearm", "hand", "finger", "thigh", "shin", "foot", "pelvis"))
    ]
    if prot_cols:
        prot = out_w[:, prot_cols].sum(axis=1)
        mask *= np.clip(1.0 - prot * 10.0, 0.0, 1.0)

    active = np.flatnonzero(mask > 1e-4)
    smoothed = out_w.copy()
    for _ in range(passes):
        nxt = smoothed.copy()
        for vi in active:
            nbrs = adj[vi]
            if not nbrs:
                continue
            avg = smoothed[nbrs].mean(axis=0)
            a = factor * mask[vi]
            nxt[vi] = smoothed[vi] * (1.0 - a) + avg * a
        smoothed = nxt
    return smoothed, int(len(active))


def _configure_skinning_modifiers(body, settings):
    """Configure LBS + Corrective Smooth (placed BEFORE Subsurf!) for clean overhead deformation."""
    arm_mod = next((m for m in body.modifiers if m.type == "ARMATURE"), None)
    skin_mode = settings.get("skinningMode", "lbs-corrective-smooth")
    if arm_mod is not None:
        arm_mod.use_deform_preserve_volume = skin_mode == "dqs"

    cs_cfg = settings.get("correctiveSmooth", {})
    for m in list(body.modifiers):
        if m.type == "CORRECTIVE_SMOOTH":
            body.modifiers.remove(m)
    if cs_cfg.get("enabled", True):
        cs = body.modifiers.new("Corrective smooth", "CORRECTIVE_SMOOTH")
        cs.factor = float(cs_cfg.get("factor", 0.55))
        cs.iterations = int(cs_cfg.get("iterations", 12))
        cs.smooth_type = cs_cfg.get("smoothType", "LENGTH_WEIGHTED")
        cs.rest_source = cs_cfg.get("restSource", "ORCO")
        # Critical: place immediately after ARMATURE (index 1) and BEFORE SUBSURF!
        target_idx = 1 if arm_mod is not None else 0
        body.modifiers.move(len(body.modifiers) - 1, target_idx)


def apply_skinning(body, rig, reference, root):
    """Apply Athletic skinning, proximal/distal twist blend, pec/axilla cleanup, and shoulder weight smoothing."""
    settings = load_athlete_settings(root, reference)
    mesh = body.data
    rest = np.array([v.co for v in mesh.vertices], np.float64)
    names, weights = weight_table(body)

    protected = weights[:, [i for i, n in enumerate(names) if n.startswith(PROTECTED_PREFIXES)]].sum(axis=1)
    keep = 1.0 - smoothstep(protected, (0.0, settings.get("protectedWeightLimit", 0.1)))

    idx_spine = names.index("spine")
    out_w = weights.copy()
    contour = settings.get("restContour")
    displacement = np.zeros_like(rest)
    amounts = np.zeros(len(rest))

    split_cfg = settings.get("twistSplit", {})
    twist_share = float(split_cfg.get("proximalTwistShare", 0.60))
    t_blend = split_cfg.get("proximalToDistalAxialRamp", [0.00, 0.34])
    t_inner = split_cfg.get("innerAxialRamp", [0.00, 0.24])
    pec_cfg = settings.get("pecShoulderFalloff", {})
    deltoid_release = settings.get("weightRelease")

    sides = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        coords = arm_coordinates(rig, rest, side)
        idx_dist = names.index(f"upper_arm.{side}")
        idx_prox = names.index(f"upper_arm.prox.{side}") if f"upper_arm.prox.{side}" in names else None
        idx_sh = names.index(f"shoulder01.{side}")
        idx_cl = names.index(f"clavicle.{side}")

        arm_total = out_w[:, idx_dist] + (out_w[:, idx_prox] if idx_prox is not None else 0.0)
        gate = smoothstep(arm_total, settings.get("armWeightRamp", [0.45, 0.85])) * keep

        rec = {}
        if contour:
            amt = contour_amount(coords, gate, contour)
            displacement += amt[:, None] * coords["outward"]
            amounts += amt
            rec["displacedVertices"] = int((amt > 1e-7).sum())
            rec["maximumRestDisplacementMetres"] = float(amt.max())

        if deltoid_release:
            rel_frac = (
                deltoid_release["spineStrength"]
                * smoothstep(coords["t"], deltoid_release["axialRamp"])
                * trapezoid(coords["angle"], deltoid_release["angularWindowDegrees"])
                * gate
            )
            take_sp = out_w[:, idx_spine] * rel_frac
            out_w[:, idx_spine] -= take_sp
            out_w[:, idx_prox if idx_prox is not None else idx_dist] += take_sp

        if pec_cfg.get("enabled", True):
            sh_head = np.array(rig.data.bones[f"upper_arm.{side}"].head_local, np.float64)
            medial_dist = sign * (sh_head[0] - rest[:, 0])
            in_front = rest[:, 1] < sh_head[1] - 0.015
            chest_zone = (
                smoothstep(medial_dist, pec_cfg.get("medialRampMetres", [0.025, 0.090]))
                * keep * (rest[:, 2] < sh_head[2] + 0.06) * (rest[:, 2] > sh_head[2] - 0.24)
            )
            reduce_frac = chest_zone * np.where(
                in_front, pec_cfg.get("anteriorStrength", 0.45), pec_cfg.get("posteriorStrength", 0.35)
            )
            rm_p = out_w[:, idx_prox] * reduce_frac if idx_prox is not None else np.zeros(len(rest))
            if idx_prox is not None:
                out_w[:, idx_prox] -= rm_p
            rm_d = out_w[:, idx_dist] * reduce_frac
            out_w[:, idx_dist] -= rm_d
            reassigned = rm_p + rm_d
            out_w[:, idx_sh] += reassigned * 0.48
            out_w[:, idx_cl] += reassigned * 0.34
            out_w[:, idx_spine] += reassigned * 0.18
            rec["pecCleanedVertices"] = int((reassigned > 1e-4).sum())

        shaft_cfg = settings.get("armShaftSpineRelease", {"enabled": True, "strength": 0.90, "axialRamp": [0.00, 0.22]})
        if shaft_cfg.get("enabled", True):
            arm_now = out_w[:, idx_dist] + (out_w[:, idx_prox] if idx_prox is not None else 0.0)
            shaft_mask = smoothstep(arm_now, [0.25, 0.65]) * smoothstep(coords["t"], shaft_cfg.get("axialRamp", [0.00, 0.22])) * keep
            take_shaft = out_w[:, idx_spine] * shaft_mask * float(shaft_cfg.get("strength", 0.90))
            out_w[:, idx_spine] -= take_shaft
            out_w[:, idx_prox if idx_prox is not None else idx_dist] += take_shaft * 0.72
            out_w[:, idx_sh] += take_shaft * 0.28
            rec["shaftSpineReleased"] = int((take_shaft > 1e-4).sum())

        bridge_cfg = settings.get("axillaBridge", {"enabled": True, "strength": 0.78})
        if bridge_cfg.get("enabled", True):
            sh_head = np.array(rig.data.bones[f"upper_arm.{side}"].head_local, np.float64)
            medial_d = sign * (sh_head[0] - rest[:, 0])
            z_low = float(bridge_cfg.get("zLowMetres", 0.11))
            ax_win = (
                smoothstep(medial_d, [-0.03, 0.015]) * smoothstep(0.115 - medial_d, [0.0, 0.045])
                * smoothstep(rest[:, 2] - (sh_head[2] - z_low), [0.0, 0.04])
                * smoothstep((sh_head[2] + 0.08) - rest[:, 2], [0.0, 0.04]) * keep
            )
            dy_sh = rest[:, 1] - sh_head[1]
            w_ant = smoothstep(-dy_sh, [0.005, 0.050])
            w_post = smoothstep(dy_sh, [0.005, 0.050])
            w_mid = np.clip(1.0 - w_ant - w_post, 0.0, 1.0)
            s_def = float(bridge_cfg.get("strength", 0.60))
            str_map = (
                w_ant * float(bridge_cfg.get("anteriorStrength", s_def))
                + w_mid * float(bridge_cfg.get("centralStrength", s_def * 0.75))
                + w_post * float(bridge_cfg.get("posteriorStrength", s_def * 0.85))
            )
            r_def = float(bridge_cfg.get("armTakeRatio", 0.25))
            rat_map = (
                w_ant * float(bridge_cfg.get("anteriorArmTakeRatio", r_def))
                + w_mid * float(bridge_cfg.get("centralArmTakeRatio", r_def * 0.75))
                + w_post * float(bridge_cfg.get("posteriorArmTakeRatio", r_def * 0.88))
            )
            arm_now = out_w[:, idx_dist] + (out_w[:, idx_prox] if idx_prox is not None else 0.0)
            xfer = np.minimum(out_w[:, idx_spine], arm_now) * ax_win * str_map
            take_sp = np.minimum(out_w[:, idx_spine], xfer)
            take_arm = np.minimum(arm_now, xfer * rat_map)
            out_w[:, idx_spine] -= take_sp
            if idx_prox is not None:
                arm_safe = np.maximum(arm_now, 1e-8)
                out_w[:, idx_prox] -= take_arm * (out_w[:, idx_prox] / arm_safe)
                out_w[:, idx_dist] -= take_arm * (out_w[:, idx_dist] / arm_safe)
            else:
                out_w[:, idx_dist] -= take_arm
            gained = take_sp + take_arm
            cl_share = 0.52 * w_ant + 0.32 * w_mid + 0.12 * w_post
            out_w[:, idx_cl] += gained * cl_share
            out_w[:, idx_sh] += gained * (1.0 - cl_share)
            rec["axillaBridgedVertices"] = int((gained > 1e-4).sum())

        if idx_prox is not None:
            out_dot = coords["outward"][:, 0] * sign + 0.35 * coords["outward"][:, 2]
            is_outer = smoothstep(out_dot, [-0.15, 0.45])
            arm_sum = out_w[:, idx_prox] + out_w[:, idx_dist]
            t_lo = t_inner[0] * (1.0 - is_outer) + t_blend[0] * is_outer
            t_hi = t_inner[1] * (1.0 - is_outer) + t_blend[1] * is_outer
            u = np.clip((coords["t"] - t_lo) / np.maximum(t_hi - t_lo, 1e-4), 0.0, 1.0)
            dist_frac = u * u * (3.0 - 2.0 * u)
            has_arm = arm_sum > 1e-6
            out_w[has_arm, idx_prox] = arm_sum[has_arm] * (1.0 - dist_frac[has_arm])
            out_w[has_arm, idx_dist] = arm_sum[has_arm] * dist_frac[has_arm]
            # Anchor superior deltoid origin / acromion cap smoothly to shoulder01 (prevents detached medial neck-egg)
            sup_delt = (
                smoothstep(0.20 - coords["t"], [0.0, 0.18]) * smoothstep(coords["t"], [-0.22, -0.08])
                * smoothstep(coords["outward"][:, 2] + 0.55 * coords["outward"][:, 0] * sign, [0.05, 0.65])
                * keep
            )
            anchor_s = float(split_cfg.get("acromionAnchorStrength", 0.38))
            take_p = out_w[:, idx_prox] * sup_delt * anchor_s
            out_w[:, idx_prox] -= take_p
            out_w[:, idx_sh] += take_p * 0.80
            out_w[:, idx_cl] += take_p * 0.20
            # Couple upper trapezius slope to clavicle + shoulder01 so shoulder line rises smoothly overhead
            sh_h = np.array(rig.data.bones[f"upper_arm.{side}"].head_local, np.float64)
            med_d = sign * (sh_h[0] - rest[:, 0])
            trap_win = (
                smoothstep(med_d, [0.02, 0.06]) * smoothstep(0.15 - med_d, [0.0, 0.04])
                * smoothstep(rest[:, 2] - (sh_h[2] + 0.012), [0.0, 0.032])
                * smoothstep((sh_h[2] + 0.095) - rest[:, 2], [0.0, 0.025]) * keep
            )
            trap_take = out_w[:, idx_spine] * trap_win * float(split_cfg.get("trapeziusLiftShare", 0.34))
            out_w[:, idx_spine] -= trap_take
            out_w[:, idx_cl] += trap_take * 0.65
            out_w[:, idx_sh] += trap_take * 0.35
            rec["proximalWeightedVertices"] = int((out_w[:, idx_prox] > 1e-4).sum())

        sides[side] = rec

    smooth_cfg = settings.get("shoulderWeightSmooth", {"passes": 6, "factor": 0.50, "radiusMetres": 0.15})
    out_w, smoothed_verts = _smooth_shoulder_weights(mesh, rig, rest, names, out_w, smooth_cfg)

    totals = out_w.sum(axis=1)
    if np.any(totals < 1e-8):
        raise ValueError("Athletic body/rig produced unweighted vertices")
    out_w /= totals[:, None]

    disp_len = np.linalg.norm(displacement, axis=1)
    if contour and disp_len.max() > contour["maximumRestDisplacementMetres"] + 1e-9:
        raise ValueError("Athletic rest contour exceeds its displacement bound")

    before = {"restSha256": digest(rest), "weightsSha256": digest(weights)}
    if contour:
        mesh.vertices.foreach_set("co", (rest + displacement).astype(np.float32).ravel())

    changed_mask = np.max(np.abs(out_w - weights), axis=1) > 1e-6
    changed_indices = np.flatnonzero(changed_mask)
    touched_cols = [
        i for i in range(len(names))
        if np.max(np.abs(out_w[:, i] - weights[:, i])) > 1e-6
    ]
    for col in touched_cols:
        grp = body.vertex_groups[names[col]]
        for vi in changed_indices:
            w = float(out_w[vi, col])
            if w > 1e-6:
                grp.add([int(vi)], w, "REPLACE")
            else:
                grp.remove([int(vi)])

    mesh.update()
    _configure_skinning_modifiers(body, settings)

    # Clear any constraints on upper_arm.prox - driven explicitly by sync_proximal_upper_arm()
    for side in ("L", "R"):
        pb = rig.pose.bones.get(f"upper_arm.prox.{side}")
        if pb is not None:
            for c in list(pb.constraints):
                pb.constraints.remove(c)
    rig["proximalTwistShare"] = twist_share
    rig["overheadGeodesicBlend"] = float(split_cfg.get("overheadGeodesicBlend", 0.35))

    from shoulder_rig_psd import build_overhead_corrective_keys
    psd_report = build_overhead_corrective_keys(body, rig, rest + displacement, names, out_w, settings)

    # Mask groups for post-skinning modifiers are not bone influences.
    group_names, table = weight_table(body)
    after = table[:, [group_names.index(name) for name in names]]
    drift = float(np.abs(after.sum(axis=1) - 1.0).max())
    if drift > 1e-5:
        raise ValueError(f"Athletic body/rig weight drift {drift:.2e}")

    stored_co = np.array([v.co for v in mesh.vertices], np.float64)
    report = {
        "schemaVersion": 2,
        "id": settings["id"],
        "reference": reference,
        "method": METHOD,
        "skinningMode": settings.get("skinningMode", "lbs-corrective-smooth"),
        "correctiveSmooth": settings.get("correctiveSmooth", {"enabled": True, "factor": 0.52, "iterations": 12}),
        "overheadCorrective": psd_report,
        "shoulderSmoothedVertices": smoothed_verts,
        "sides": sides,
        "vertices": len(rest),
        "displacedVertices": int((disp_len > 1e-7).sum()),
        "maximumRestDisplacementMetres": float(disp_len.max()),
        "reweightedVertices": int(len(changed_indices)),
        "weightSumMaximumDrift": drift,
        "proximalTwistShare": twist_share,
        "mirror": dict(zip(("contourDiff", "contourUnmatched"), mirror_error(rest, amounts))),
        "before": before,
        "after": {"restSha256": digest(stored_co), "weightsSha256": digest(after)},
    }
    body["bodyRig"] = settings["id"]
    body["bodyRigReport"] = json.dumps(report)
    rig["bodyRig"] = settings["id"]
    return report
