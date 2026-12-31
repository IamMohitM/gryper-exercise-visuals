"""Bottom-pose correction for the bilateral high-bar squat only."""

import bpy
import numpy as np
from mathutils import Vector
from hip_flex_psd import _build_adj, _eval_lbs, _smooth_masked, _ss, _svd_invert_lbs, _weight_table


def fit_squat(rig, poster, weights, lean_weights):
    scene = bpy.context.scene
    scene.frame_set(poster)
    hip = np.array(rig.pose.bones["pelvis"].head)
    scale = rig.data.bones["thigh.L"].length / 0.442
    transforms = {b.name: np.array(b.matrix @ b.bone.matrix_local.inverted()) for b in rig.pose.bones}
    for name in ("body.surface.continuous-candidate", "clothing.shorts.fitted"):
        obj = scene.objects[name]
        keys = obj.data.shape_keys.key_blocks
        rest = np.array([v.co for v in obj.data.vertices])
        mixed = rest.copy()
        for side in "LR":
            key = keys[f"hip_flex.{side}"]
            mixed += key.value * (np.array([v.co for v in key.data]) - rest)
        names, w = _weight_table(np, obj)
        cols = [(i, n) for i, n in enumerate(names) if n in transforms]
        M, posed = _eval_lbs(np, mixed, cols, w, transforms, np.eye(3))
        xyz = (posed - hip) / scale
        x, y, z = xyz.T
        lateral = np.abs(x)
        h = (rest[:, 2] - rig.data.bones["pelvis"].head_local.z) / scale
        band = _ss(np, h, -0.167, -0.095) * _ss(np, -h, -0.13, -0.065) * _ss(np, -np.abs(rest[:, 0]), -0.28, -0.22)
        # Unfold the compressed rows of the lateral hip over the femoral head.
        mask = band * _ss(np, lateral, 0.06, 0.14) * _ss(np, -y, -0.06, 0.035)
        adj = _build_adj(obj.data)
        target = _smooth_masked(np, xyz, adj, mask, 18, 0.55)
        # Retain a convex outer thigh and round the lower glute into the hamstring.
        bump = np.exp(-(((y + 0.05) / 0.088) ** 2) - ((z - 0.028) / 0.102) ** 2)
        target[:, 0] += np.sign(x) * band * _ss(np, lateral, 0.08, 0.145) * 0.023 * bump
        flank = np.exp(-(((y + 0.006) / 0.095) ** 2) - ((z - 0.017) / 0.103) ** 2)
        target[:, 0] += np.sign(x) * band * _ss(np, lateral, 0.04, 0.123) * 0.032 * flank
        back = np.exp(-(((y - 0.025) / 0.105) ** 2) - ((lateral - 0.096) / 0.095) ** 2)
        target[:, 2] -= (0.036 if scale < 0.95 else 0.027) * back * band * _ss(np, -z, -0.045, 0.04)
        target[:, 1] += 0.017 * band * _ss(np, y, -0.085, 0.03) * np.exp(-(((z - 0.008) / 0.105) ** 2))
        target = _smooth_masked(np, target, adj, band * _ss(np, lateral, 0.04, 0.115), 4, 0.5)
        # Spread folded rows over the outside of the joint.
        ry = (rest[:, 1] - rig.data.bones["pelvis"].head_local.y) / scale
        u = _ss(np, h, -0.16, 0.115)
        side = band * _ss(np, lateral, 0.09, 0.145) * _ss(np, -ry, -0.04, 0.02)
        side *= _ss(np, ry, -0.13, -0.062)
        bridge = np.stack(
            [
                np.sign(x) * (0.239 - 0.080 * u - 3.2 * (ry + 0.04) ** 2),
                -0.144 + 0.068 * u + 0.58 * (ry + 0.04),
                0.023 + 0.065 * u - 0.62 * (ry + 0.04),
            ],
            axis=1,
        )
        target += side[:, None] * (bridge - target)
        target = _smooth_masked(np, target, adj, band * _ss(np, lateral, 0.08, 0.14), 5, 0.5)
        if name.startswith("clothing"):
            target[:, 0] += np.sign(x) * band * _ss(np, lateral, 0.07, 0.14) * 0.008
            target[:, 2] += band * _ss(np, z, 0.02, 0.08) * _ss(np, -y, 0.045, 0.12) * 0.008
        # Carry hamstring volume past the hem so the underside forms one arc.
        rear = _ss(np, -h, -0.035, 0.045) * _ss(np, h, -0.36, -0.22)
        rear *= _ss(np, -z, -0.025, 0.052) * _ss(np, lateral, 0.015, 0.085)
        target[:, 2] -= rear * (0.029 if scale < 0.95 else 0.038) * np.exp(-(((y + 0.101) / 0.125) ** 2))
        dr = _svd_invert_lbs(np, M, (target - xyz) * scale, max_r=0.115 * scale)
        if name.startswith("body") and scale > 0.95:
            # The retracted, loaded upper traps fill out on both sides of the neck.
            tx, ty, tz = (rest - np.array(rig.data.bones["spine"].tail_local)).T
            shelf = np.exp(
                -(((np.abs(tx) - 0.073) / 0.052) ** 2) - ((ty - 0.036) / 0.046) ** 2 - ((tz + 0.006) / 0.056) ** 2
            )
            shelf *= _ss(np, np.abs(tx), 0.024, 0.066) * _ss(np, ty, -0.012, 0.02)
            rack = obj.shape_key_add(name="SquatTraps", from_mix=False)
            for i in np.flatnonzero(shelf > 0.0001):
                rack.data[i].co += Vector((0, 0.0225, 0.0315)) * float(shelf[i])
            for frame, lean in lean_weights:
                rack.value = 0.752 + 0.248 * lean
                rack.keyframe_insert("value", frame=frame)
        key = obj.shape_key_add(name="SquatSeat", from_mix=False)
        for i in np.flatnonzero(np.linalg.norm(dr, axis=1) > 0):
            key.data[i].co = Vector(rest[i] + dr[i])
        for f, value in weights:
            key.value = value
            key.keyframe_insert("value", frame=f)
    scene.frame_set(poster)
