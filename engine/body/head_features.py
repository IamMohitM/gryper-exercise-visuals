"""Fit the facial features to the skull and eye landmarks."""
import numpy as np


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _laplacian_blend(verts_co, adj, weights, iterations=8, lam=0.48):
    """Selective weighted Laplacian smoothing keeping unmasked vertices fixed."""
    pts = verts_co.copy()
    active = np.flatnonzero(weights > 1e-4)
    for _ in range(iterations):
        nxt = pts.copy()
        for vi in active:
            nbrs = adj[vi]
            if nbrs:
                a = lam * weights[vi]
                nxt[vi] = pts[vi] * (1.0 - a) + pts[nbrs].mean(axis=0) * a
        pts = nxt
    return pts


def _seal_recessed_pouch(pts, center, rx, rz, front_y_limit, depth_tol=0.0012, recess_offset=0.0004):
    """Pull recessed interior eye-socket or mouth-pouch vertices forward onto the outer eyelid/lip plane."""
    r_xz = np.hypot((pts[:, 0] - center[0]) / rx, (pts[:, 2] - center[2]) / rz)
    anterior = pts[:, 1] < front_y_limit
    rim = anterior & (r_xz >= 0.85) & (r_xz <= 1.28)
    if np.count_nonzero(rim) < 6:
        return pts
    rim_idx = np.flatnonzero(rim)
    rim_front = rim_idx[pts[rim_idx, 1] <= np.percentile(pts[rim_idx, 1], 65)]
    if len(rim_front) < 4:
        rim_front = rim_idx

    A = np.column_stack([pts[rim_front, 0], pts[rim_front, 2], np.ones(len(rim_front))])
    coef, _, _, _ = np.linalg.lstsq(A, pts[rim_front, 1], rcond=None)
    in_idx = np.flatnonzero(anterior & (r_xz < 1.02))
    if len(in_idx) == 0:
        return pts

    plane_y = coef[0] * pts[in_idx, 0] + coef[1] * pts[in_idx, 2] + coef[2]
    deep = (pts[in_idx, 1] - (plane_y + recess_offset)) > depth_tol
    if np.any(deep):
        out = pts.copy()
        sel = in_idx[deep]
        blend = 1.0 - _smoothstep(0.68, 1.02, r_xz[sel])
        out[sel, 1] = pts[sel, 1] * (1.0 - blend) + (plane_y[deep] + recess_offset) * blend
        return out
    return pts


def refine_head_subtle_features(body, native, shape_cfg):
    """Seal recessed eye/mouth cavities into serene sculpted planes while preserving brow, nose, cheeks & jaw."""
    mesh = body.data
    n = len(mesh.vertices)
    pts = np.array([v.co for v in mesh.vertices], np.float64)
    adj = [[] for _ in range(n)]
    for e in mesh.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    neck_z = float(native["neck01"][0][2])
    eye_l = np.array(native["eye.L"][1], np.float64)
    eye_r = np.array(native["eye.R"][1], np.float64)
    jaw_tail = np.array(native["jaw"][1], np.float64)
    head_base = np.array(native["head"][0], np.float64)
    head_top = np.array(native["head"][1], np.float64)
    head_h = max(0.14, head_top[2] - neck_z)

    eye_mid_z = 0.5 * (eye_l[2] + eye_r[2])
    eye_mid_y = 0.5 * (eye_l[1] + eye_r[1])
    mouth_c = np.array([0.0, eye_mid_y - 0.008, jaw_tail[2] + 0.34 * (eye_mid_z - jaw_tail[2])])
    nostril_c = np.array([0.0, eye_mid_y - 0.016, jaw_tail[2] + 0.54 * (eye_mid_z - jaw_tail[2])])
    front_y_limit = head_base[1] - 0.01

    pts = _seal_recessed_pouch(pts, eye_l, 0.022, 0.013, front_y_limit, 0.0008, 0.0002)
    pts = _seal_recessed_pouch(pts, eye_r, 0.022, 0.013, front_y_limit, 0.0008, 0.0002)
    pts = _seal_recessed_pouch(pts, mouth_c, 0.036, 0.015, front_y_limit, 0.0003, 0.0001)

    w_eye = np.zeros(n, np.float64)
    for eye_c in (eye_l, eye_r):
        d_eye = np.sqrt(((pts[:, 0] - eye_c[0]) / 0.023) ** 2 + ((pts[:, 1] - eye_c[1]) / 0.030) ** 2 + ((pts[:, 2] - eye_c[2]) / 0.016) ** 2)
        w_eye = np.maximum(w_eye, 1.0 - _smoothstep(0.55, 1.28, d_eye))
    d_mouth = np.sqrt((pts[:, 0] / 0.034) ** 2 + ((pts[:, 1] - mouth_c[1]) / 0.030) ** 2 + ((pts[:, 2] - mouth_c[2]) / 0.015) ** 2)
    d_nostril = np.sqrt((pts[:, 0] / 0.020) ** 2 + ((pts[:, 1] - nostril_c[1]) / 0.022) ** 2 + ((pts[:, 2] - nostril_c[2]) / 0.012) ** 2)
    w_mouth = 1.0 - _smoothstep(0.55, 1.25, d_mouth)
    w_nostril = 1.0 - _smoothstep(0.45, 1.15, d_nostril)

    in_head = _smoothstep(neck_z + 0.01, neck_z + 0.04, pts[:, 2])
    front_mask = in_head * _smoothstep(head_base[1] + 0.01, head_base[1] - 0.05, pts[:, 1])
    cavity_w = np.clip(np.maximum.reduce([w_eye, w_mouth * 0.92, w_nostril * 0.65]), 0.0, 1.0) * in_head
    pts_s1 = _laplacian_blend(
        pts, adj, cavity_w,
        iterations=int(shape_cfg.get("cavitySmoothIterations", 12)),
        lam=float(shape_cfg.get("cavitySmoothFactor", 0.52)),
    )
    pts_s2 = _laplacian_blend(
        pts_s1, adj, front_mask * float(shape_cfg.get("faceSoftness", 0.28)),
        iterations=int(shape_cfg.get("faceSmoothIterations", 3)),
        lam=0.42,
    )
    ear_mask = in_head * _smoothstep(0.068, 0.082, np.abs(pts[:, 0])) * (pts[:, 2] < neck_z + 0.75 * head_h)
    pts_final = _laplacian_blend(pts_s2, adj, ear_mask * 0.50, iterations=4, lam=0.45)

    # Subtle neutral-confident lip corner lift (removes faint frown shadow) + optional crisp brow/jaw definition
    lip_corner_w = (
        np.exp(-0.5 * ((np.abs(pts_final[:, 0]) - 0.022) / 0.008) ** 2)
        * np.exp(-0.5 * ((pts_final[:, 2] - mouth_c[2]) / 0.007) ** 2)
        * front_mask
    )
    pts_final[:, 2] += 0.0012 * lip_corner_w
    if shape_cfg.get("crispMasculinePlanes", False):
        brow_z = eye_mid_z + 0.017
        brow_w = np.exp(-0.5 * ((pts_final[:, 2] - brow_z) / 0.009) ** 2) * _smoothstep(0.062, 0.015, np.abs(pts_final[:, 0])) * front_mask
        jaw_w = np.exp(-0.5 * ((pts_final[:, 2] - (jaw_tail[2] + 0.024)) / 0.016) ** 2) * np.exp(-0.5 * ((np.abs(pts_final[:, 0]) - 0.056) / 0.018) ** 2) * in_head
        pts_final[:, 1] -= 0.0016 * brow_w
        pts_final[:, 0] += np.sign(pts_final[:, 0]) * 0.0016 * jaw_w

    mesh.vertices.foreach_set("co", pts_final.astype(np.float32).ravel())
    mesh.update()
    for face in mesh.polygons:
        face.use_smooth = True
    body["headSource"] = "CC0 skull/jaw/face with sealed sculpted orbital & facial planes"
