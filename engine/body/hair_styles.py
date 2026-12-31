"""Modular sculpted athletic hairstyles fitted to the native CC0 skull and bound to the semantic head bone.

Supports swappable styles for commercial customization:
- 'male-smart-swept': Seamless side-parted swept athletic hairstyle with tapered fade & sculpted crown flow.
- 'female-athletic-bob': Seamless C2-continuous sleek modern jaw/chin-length bob framing the face cleanly.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _smoothstep(edge0, edge1, x):
    d = edge1 - edge0
    if abs(d) < 1e-9:
        return 1.0 if x >= edge0 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / d))
    return t * t * (3.0 - 2.0 * t)


def _bind_head_mesh(obj, rig, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    vg = obj.vertex_groups.new(name="head")
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    arm = obj.modifiers.new("Head hair rig", "ARMATURE")
    arm.object = rig
    arm.use_deform_preserve_volume = True
    sub = obj.modifiers.new("Hair smoothness", "SUBSURF")
    sub.levels = sub.render_levels = 2
    return obj


def _skull_bvh(body):
    bm_s = bmesh.new()
    bm_s.from_mesh(body.data)
    bvh = BVHTree.FromBMesh(bm_s)
    bm_s.free()
    return bvh


def _male_hairline_z(x, dy, eye_z, h_span):
    """Natural masculine hairline with subtle temple recession, crisp sideburn, ear arch & tapered nape."""
    theta = math.atan2(abs(x), -dy)
    t_side = _smoothstep(0.55, 1.32, theta)
    t_back = _smoothstep(1.58, 2.75, theta)
    z_front = eye_z + 0.365 * h_span + 0.009 * math.exp(-((theta - 0.68) / 0.22) ** 2)
    z_base = z_front * (1.0 - t_side) + (eye_z + 0.13 * h_span) * t_side
    z_base = z_base * (1.0 - t_back) + (eye_z - 0.33 * h_span) * t_back
    sideburn = -0.012 * math.exp(-((theta - 1.20) / 0.16) ** 2)
    ear_arch = 0.010 * math.exp(-((theta - 1.62) / 0.24) ** 2)
    return z_base + sideburn + ear_arch


def _build_male_smart_swept(body, native):
    """Seamless smart modern male cut: tight tapered athletic fade + balanced natural side-swept top."""
    neck_z = float(native["neck01"][0][2])
    eye_z = 0.5 * (float(native["eye.L"][1][2]) + float(native["eye.R"][1][2]))
    head_c = np.array(native["head"][0], np.float64)
    head_top_z = max(v.co.z for v in body.data.vertices)
    h_span = head_top_z - eye_z
    skull_bvh = _skull_bvh(body)

    bm = bmesh.new()
    bm.from_mesh(body.data)
    below = [v for v in bm.verts if v.co.z < neck_z - 0.01]
    if below:
        bmesh.ops.delete(bm, geom=below, context="VERTS")
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
    bm.normal_update()

    keep = set()
    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        if z < neck_z + 0.015 or (abs(x) > 0.080 and z < eye_z + 0.18 * h_span):
            continue
        if z - _male_hairline_z(x, y - head_c[1], eye_z, h_span) >= -0.002:
            keep.add(v)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(v in keep for v in f.verts)], context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
    bm.normal_update()

    boundary = {v for v in bm.verts if any(e.is_boundary for e in v.link_edges)}
    for v in boundary:
        v.co.z = _male_hairline_z(v.co.x, v.co.y - head_c[1], eye_z, h_span)
        loc, _, _, _ = skull_bvh.find_nearest(v.co)
        if loc is not None:
            v.co = loc
    for _ in range(16):
        upd = {}
        for v in boundary:
            bn = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(bn) == 2:
                co = v.co * 0.40 + (bn[0].co + bn[1].co) * 0.30
                loc, _, _, _ = skull_bvh.find_nearest(co)
                upd[v] = loc if loc is not None else co
        for v, co in upd.items():
            v.co = co

    dist_rings = {v: 0 for v in boundary}
    frontier = list(boundary)
    for ring in range(1, 32):
        nxt = []
        for v in frontier:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in dist_rings:
                    dist_rings[o] = ring
                    nxt.append(o)
        frontier = nxt

    # Relax rings 1..5 smoothly along the skull to eliminate any hairline wrinkling
    near = [v for v, r in dist_rings.items() if 1 <= r <= 5]
    for _ in range(8):
        upd = {}
        for v in near:
            nbrs = [e.other_vert(v) for e in v.link_edges]
            if nbrs:
                co = v.co * 0.48 + sum((o.co for o in nbrs), Vector()) / len(nbrs) * 0.52
                loc, _, _, _ = skull_bvh.find_nearest(co)
                upd[v] = loc if loc is not None else co
        for v, co in upd.items():
            v.co = co

    bm.normal_update()
    # Tailored modern athletic cut: sleek tapered fade + clean sculpted side-parted swept top (zero puffiness)
    for v in bm.verts:
        ring = dist_rings.get(v, 32)
        edge_ramp = _smoothstep(0.0, 14.0, float(ring))
        x, y, z = v.co.x, v.co.y, v.co.z
        dy = y - head_c[1]

        top_t = _smoothstep(eye_z + 0.42 * h_span, eye_z + 0.80 * h_span, z)
        fade_side = 0.0016 + 0.0020 * _smoothstep(eye_z - 0.12 * h_span, eye_z + 0.48 * h_span, z)

        x_part = 0.040 + 0.006 * _smoothstep(-0.08, 0.04, dy)
        part_front_mask = _smoothstep(0.045, -0.075, dy)
        part_valley = math.exp(-(((x - x_part) / 0.011) ** 2)) * part_front_mask * top_t

        main_side = _smoothstep(x_part + 0.008, x_part - 0.036, x)
        short_side = 1.0 - main_side
        front_quiff = math.exp(-(((dy + 0.056) / 0.064) ** 2)) * math.exp(-(((x + 0.006) / 0.068) ** 2)) * top_t
        crown_mass = (0.0082 * main_side + 0.0048 * short_side) * top_t + 0.0046 * front_quiff

        sweep_coord = (x * 0.45 + dy * 0.89) * 115.0 + 0.45 * math.sin(x * 28.0)
        flow_ridges = 0.0011 * math.sin(sweep_coord) * top_t * edge_ramp

        offset = 0.0008 + (fade_side + crown_mass - 0.0034 * part_valley + flow_ridges) * edge_ramp
        lift_vec = Vector((
            -0.0018 * front_quiff * edge_ramp,
            0.0016 * front_quiff * edge_ramp,
            0.0042 * front_quiff * edge_ramp,
        ))
        v.co += v.normal * offset + lift_vec

    interior = [v for v in bm.verts if dist_rings.get(v, 32) > 1]
    for _ in range(5):
        bmesh.ops.smooth_vert(bm, verts=interior, factor=0.38, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new("attachment.hair.sculpted")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("attachment.hair.sculpted", mesh)
    bpy.context.collection.objects.link(obj)
    solid = obj.modifiers.new("Hair shell", "SOLIDIFY")
    solid.thickness = 0.0020
    solid.offset = -1.0
    return obj


def _build_female_bob(body, native, cfg):
    """Single C2-continuous sleek modern chin/jaw-length bob framing the forehead & cheeks cleanly."""
    neck_z = float(native["neck01"][0][2])
    eye_z = 0.5 * (float(native["eye.L"][1][2]) + float(native["eye.R"][1][2]))
    jaw_z = float(native["jaw"][1][2])
    head_top_z = max(v.co.z for v in body.data.vertices)
    h_span = head_top_z - eye_z
    skull_bvh = _skull_bvh(body)

    skull_pts = np.array([v.co for v in body.data.vertices if v.co.z > eye_z - 0.015], np.float64)
    cy = float(0.5 * (skull_pts[:, 1].min() + skull_pts[:, 1].max()))

    n_u = 64
    n_v = 28
    hem_front = max(neck_z + 0.030, jaw_z + float(cfg.get("bobChinOffsetMetres", 0.008)))
    hem_nape = max(neck_z + 0.050, jaw_z + 0.026)

    def skull_r_at(phi, z_probe):
        dxy = Vector((math.sin(phi), -math.cos(phi), 0.0))
        hit, _, _, _ = skull_bvh.ray_cast(Vector((0.0, cy, z_probe)) + dxy * 0.24, -dxy, 0.28)
        return math.hypot(hit.x, hit.y - cy) if hit is not None else 0.084

    n_ring = 72
    phis_360 = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    r_hi = np.array([skull_r_at(float(p), eye_z + 0.28 * h_span) for p in phis_360], np.float64)
    r_lo = np.array([skull_r_at(float(p), eye_z + 0.02 * h_span) for p in phis_360], np.float64)
    r_eq = np.maximum(r_hi, r_lo)
    for _ in range(7):
        r_eq = 0.25 * np.roll(r_eq, -1) + 0.50 * r_eq + 0.25 * np.roll(r_eq, 1)

    def eq_radius(phi):
        a = (phi % (2.0 * math.pi)) / (2.0 * math.pi) * n_ring
        i0 = int(math.floor(a)) % n_ring
        i1 = (i0 + 1) % n_ring
        f = a - math.floor(a)
        return float(r_eq[i0] * (1.0 - f) + r_eq[i1] * f)

    dome_top_z = head_top_z + 0.016
    equator_z = eye_z + 0.24 * h_span
    dome_h = dome_top_z - equator_z
    part_phi = -0.16

    bm = bmesh.new()
    grid = []
    v_vals = np.linspace(0.08, 1.0, n_v)
    v_eq = 0.44
    for iv, v in enumerate(v_vals):
        v = float(v)
        open_half = 0.008 + 0.89 * _smoothstep(0.22, 0.56, v) + 0.14 * _smoothstep(0.56, 1.0, v)
        phi_center = part_phi * _smoothstep(0.55, 0.18, v)
        phi_start = phi_center + open_half
        phi_end = phi_center + 2.0 * math.pi - open_half
        row = []
        for iu in range(n_u):
            u = iu / (n_u - 1)
            phi = phi_start + u * (phi_end - phi_start)
            ang_front = ((phi + math.pi) % (2.0 * math.pi)) - math.pi
            abs_front = abs(ang_front)
            back_t = _smoothstep(1.35, math.pi, abs_front)

            r_base = eq_radius(phi) + 0.0155
            hem_z = hem_front * (1.0 - back_t) + hem_nape * back_t

            if v <= v_eq:
                alpha = (v / v_eq) * (0.5 * math.pi)
                r = r_base * math.sin(alpha)
                part_dip = 0.0040 * math.exp(-(((ang_front - part_phi) / 0.22) ** 2)) * (math.sin(alpha) ** 0.7) * math.cos(alpha)
                z = equator_z + dome_h * math.cos(alpha) - part_dip
            else:
                w = (v - v_eq) / (1.0 - v_eq)
                swell = 0.0045 * math.sin(math.pi * (w ** 0.85)) - 0.0120 * (w ** 2.10)
                swell -= 0.0048 * back_t * (w ** 1.5)
                r = r_base + swell
                dz_total = hem_z - equator_z
                z = equator_z + dz_total * (1.30 * w - 0.30 * w * w) * 0.55 + dz_total * w * 0.45

            flute = 0.0012 * math.cos(14.0 * phi) * math.sin(math.pi * max(0.0, (v - 0.12) / 0.88))
            edge_t = math.exp(-((min(u, 1.0 - u) / 0.09) ** 2)) * _smoothstep(0.28, 0.90, v)
            r_eff = max(0.006, r + flute - 0.0045 * edge_t)
            fwd_shift = -0.007 * edge_t * _smoothstep(0.45, 1.0, v)
            pt = Vector((r_eff * math.sin(phi), cy - r_eff * math.cos(phi) + fwd_shift, z))

            if z > eye_z + 0.14 * h_span:
                loc, nrm, _, _ = skull_bvh.find_nearest(pt)
                if loc is not None and nrm is not None and nrm.length > 1e-4:
                    nv = nrm.normalized()
                    if (pt - loc).dot(nv) < 0.0055:
                        pt = loc + nv * 0.0055
            row.append(bm.verts.new(pt))
        grid.append(row)

    # Close crown & upper part seam seamlessly above the forehead hairline (v < 0.24) so zero crack shows!
    cap_center_z = sum(v.co.z for v in grid[0]) / len(grid[0]) + 0.0020
    apex = bm.verts.new(Vector((0.0, cy, cap_center_z)))
    for iu in range(n_u - 1):
        bm.faces.new((apex, grid[0][iu], grid[0][iu + 1]))
    bm.faces.new((apex, grid[0][n_u - 1], grid[0][0]))
    for iv in range(n_v - 1):
        for iu in range(n_u - 1):
            bm.faces.new((grid[iv][iu], grid[iv + 1][iu], grid[iv + 1][iu + 1], grid[iv][iu + 1]))
        if float(v_vals[iv + 1]) <= 0.24:
            bm.faces.new((grid[iv][n_u - 1], grid[iv + 1][n_u - 1], grid[iv + 1][0], grid[iv][0]))

    eq_verts = [v for iv in range(2, 17) for v in grid[iv]]
    for _ in range(5):
        bmesh.ops.smooth_vert(bm, verts=eq_verts, factor=0.40, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new("attachment.hair.sculpted")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("attachment.hair.sculpted", mesh)
    bpy.context.collection.objects.link(obj)
    solid = obj.modifiers.new("Hair shell", "SOLIDIFY")
    solid.thickness = 0.0052
    solid.offset = -1.0
    solid.use_even_offset = True
    return obj


def build_hair(body, rig, native, hair_cfg, hair_mat):
    """Build modular sculpted hair for the requested style and bind it to the semantic head bone."""
    style = hair_cfg.get("style", "male-smart-swept")
    if style == "female-athletic-bob":
        hair_obj = _build_female_bob(body, native, hair_cfg)
    else:
        hair_obj = _build_male_smart_swept(body, native)
    _bind_head_mesh(hair_obj, rig, hair_mat)
    hair_obj["hairStyle"] = style
    return hair_obj
