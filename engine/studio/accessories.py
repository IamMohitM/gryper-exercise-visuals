from math import cos, pi, sin

import bmesh
import bpy
from mathutils.bvhtree import BVHTree


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def add_male_boxed_beard(body, rig, mat):
    """Build a crisp barbered short boxed beard + connected mustache fitted to exact Athletic male landmarks."""
    if "attachment.beard.boxed" in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects["attachment.beard.boxed"], do_unlink=True)

    head_bone = rig.data.bones["head"]
    neck_z = head_bone.head_local.z

    # chin_bottom ~ neck_z + 0.018 (1.588)
    # lower_lip   ~ neck_z + 0.066 (1.635)
    # upper_lip   ~ neck_z + 0.078 (1.648)
    # nose_base   ~ neck_z + 0.094 (1.664)
    # ear_front_y = -0.0621 (strictly exclude y > -0.065)
    chin_z = neck_z + 0.018
    mouth_z = neck_z + 0.071
    nose_z = neck_z + 0.093
    ear_front_y = -0.065

    bm_ref = bmesh.new()
    bm_ref.from_mesh(body.data)
    skull_bvh = BVHTree.FromBMesh(bm_ref)
    bm_ref.free()

    bm = bmesh.new()
    bm.from_mesh(body.data)
    drop = [
        v for v in bm.verts
        if v.co.z < neck_z - 0.005 or v.co.z > neck_z + 0.145 or v.co.y > ear_front_y + 0.010
    ]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
    bm.normal_update()

    def beard_mask(co):
        x, y, z = co.x, co.y, co.z
        ax = abs(x)
        # Strict ear & rear-jaw exclusion
        if y > ear_front_y:
            return False
        # Clean barbered neckline under chin & jaw angle
        neck_cut_z = (chin_z - 0.009) + 0.34 * max(0.0, y + 0.145)
        if z < neck_cut_z:
            return False

        # Sideburn band connecting up into the fade hair right in front of the ear
        if y >= -0.088 and ax >= 0.056 and z <= neck_z + 0.132:
            return True

        # Clean lip opening (keeps mouth clearly sculpted inside the beard+mustache frame)
        if ax < 0.023 and (mouth_z - 0.009) < z < (mouth_z + 0.005) and y < -0.125:
            return False

        # Connected mustache above upper lip sloping smoothly into mouth corners
        if ax <= 0.036 and y < -0.115:
            stache_top = nose_z - 0.003 - 0.014 * ((ax / 0.036) ** 1.6)
            stache_bot = mouth_z + 0.004 - 0.016 * ((ax / 0.036) ** 2.0)
            if stache_bot <= z <= stache_top:
                return True

        # Smooth barbered cheekline from sideburn (-0.085, z=mouth+0.022) to mustache corner (-0.135, z=mouth-0.004)
        cheek_t = _ease((y + 0.138) / 0.058)
        cheek_top = (mouth_z - 0.005) + 0.028 * cheek_t
        if z <= cheek_top:
            # Subtle hollow trim right beside the nose/upper cheek
            if ax < 0.038 and z > mouth_z - 0.006 and not (ax >= 0.023 and z < mouth_z + 0.006):
                return False
            return True
        return False

    keep = {v for v in bm.verts if beard_mask(v.co)}
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not all(v in keep for v in f.verts)], context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if not bm.verts:
        bm.free()
        return None

    # Keep only the main connected beard+mustache component
    visited, comps = set(), []
    for v in bm.verts:
        if v in visited:
            continue
        comp, stack = [], [v]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o not in visited:
                    stack.append(o)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    if len(comps) > 1:
        bmesh.ops.delete(bm, geom=[v for c in comps[1:] for v in c], context="VERTS")

    boundary = {v for v in bm.verts if any(e.is_boundary for e in v.link_edges)}
    for _ in range(10):
        upd = {}
        for v in boundary:
            nbrs = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nbrs) == 2:
                co = v.co * 0.42 + (nbrs[0].co + nbrs[1].co) * 0.29
                loc, _, _, _ = skull_bvh.find_nearest(co)
                upd[v] = loc if loc is not None else co
        for v, co in upd.items():
            v.co = co

    dist_rings = {v: 0 for v in boundary}
    frontier = list(boundary)
    for r in range(1, 12):
        nxt = []
        for v in frontier:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in dist_rings:
                    dist_rings[o] = r
                    nxt.append(o)
        frontier = nxt

    bm.normal_update()
    for v in bm.verts:
        ring = dist_rings.get(v, 12)
        taper = _ease(ring / 3.5)
        chin_boost = 0.0018 * _ease((mouth_z - 0.015 - v.co.z) / 0.045)
        offset = 0.0007 + (0.0022 + chin_boost) * taper
        v.co += v.normal * offset

    interior = [v for v in bm.verts if dist_rings.get(v, 12) > 0]
    for _ in range(3):
        bmesh.ops.smooth_vert(bm, verts=interior, factor=0.32, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new("attachment.beard.boxed")
    bm.to_mesh(mesh)
    bm.free()

    beard = bpy.data.objects.new("attachment.beard.boxed", mesh)
    bpy.context.collection.objects.link(beard)
    beard.data.materials.append(mat)
    for poly in beard.data.polygons:
        poly.use_smooth = True

    vg = beard.vertex_groups.new(name="head")
    vg.add(list(range(len(beard.data.vertices))), 1.0, "REPLACE")
    arm = beard.modifiers.new("Beard rig", "ARMATURE")
    arm.object = rig
    arm.use_deform_preserve_volume = True
    solid = beard.modifiers.new("Beard thickness", "SOLIDIFY")
    solid.thickness = 0.0014
    solid.offset = -1.0
    sub = beard.modifiers.new("Beard smoothness", "SUBSURF")
    sub.levels = sub.render_levels = 2
    return beard


def add_minimalist_sneakers(body, rig, upper_mat, sole_mat):
    """Build sleek low-top athletic sneakers computed directly from each foot's true 3D envelope (zero poke-through)."""
    for name in ("clothing.sneaker.L", "clothing.sneaker.R"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    names = {g.index: g.name for g in body.vertex_groups}
    created = []
    for side in ("L", "R"):
        bone_name = f"foot.{side}"
        shin_name = f"shin.{side}"
        foot_pts = [
            v.co.copy() for v in body.data.vertices
            if any(names[g.group] == bone_name and g.weight > 0.25 for g in v.groups)
        ]
        if not foot_pts:
            continue

        ankle_pos = rig.data.bones[bone_name].head_local
        y_min = min(p.y for p in foot_pts)  # toe tip
        y_max = max(p.y for p in foot_pts)  # heel back
        z_min = min(p.z for p in foot_pts)

        y_heel = y_max + 0.012
        y_toe = y_min - 0.014
        n_len = 24
        # Explicit cross-section profile around circumference with a clean horizontal midsole seam!
        # Points go around the perimeter so sole faces (lower band) and upper faces (above midsole)
        # share a razor-clean horizontal edge loop!
        n_u = 32  # 0..31 around circumference

        # Precompute smoothed foot envelope at each longitudinal slice j
        slices = []
        for j in range(n_len):
            v_t = j / (n_len - 1)  # 0 = heel back, 1 = toe tip
            y = y_heel + (y_toe - y_heel) * v_t
            band = [p for p in foot_pts if abs(p.y - y) <= 0.032]
            if not band:
                band = sorted(foot_pts, key=lambda p: abs(p.y - y))[:12]

            lx_min = min(p.x for p in band)
            lx_max = max(p.x for p in band)
            # Only measure upper-foot height below ankle collar level
            cap_z = ankle_pos.z + 0.008
            lz_max = max(min(p.z, cap_z) for p in band)
            cx = 0.5 * (lx_min + lx_max)
            hw = 0.5 * (lx_max - lx_min)

            # Generous athletic sneaker shell clearance around foot envelope
            end_taper = _ease(v_t / 0.14) * _ease((1.0 - v_t) / 0.18)
            pad_w = 0.0105 * (0.45 + 0.55 * end_taper)
            hw_out = max(0.022, (hw + pad_w) * (0.48 + 0.52 * end_taper))

            # Clean athletic shoe top silhouette guaranteed ABOVE actual foot dorsum & toes
            if v_t < 0.42:
                # Ankle collar & tongue smoothly enclosing instep
                z_top = max(lz_max + 0.011, z_min + 0.068)
                z_top = min(z_top, ankle_pos.z + 0.006)
            else:
                # Smoothly sloping athletic vamp & rounded toe box clearing every toe by >= 12 mm
                toe_drop = _ease((v_t - 0.42) / 0.58)
                z_top = max(lz_max + 0.013, z_min + 0.044 * (1.0 - 0.35 * toe_drop))

            slices.append([y, cx, hw_out, z_top, v_t])

        # Smooth cx, hw_out, z_top longitudinally for a sleek industrial-designed sneaker profile
        for _ in range(4):
            for col_i in (1, 2, 3):
                vals = [s[col_i] for s in slices]
                for j in range(1, n_len - 1):
                    sm = 0.25 * vals[j - 1] + 0.50 * vals[j] + 0.25 * vals[j + 1]
                    # Never shrink z_top or hw_out below measured foot clearance
                    slices[j][col_i] = max(vals[j], sm) if col_i in (2, 3) else sm

        sole_h = 0.0175
        bm = bmesh.new()
        rings = []
        # Cross-section profile angles:
        # indices 0..10  : flat bottom sole (-x to +x along bottom)
        # index 11       : right midsole top rim (+hw, sole_h)
        # indices 12..22 : smooth domed upper (+x -> top -> -x)
        # index 23       : left midsole top rim (-hw, sole_h)
        prof_n = 24
        for j, (y, cx, hw, z_top, v_t) in enumerate(slices):
            # Subtle toe spring only at very front
            z0 = z_min + 0.0035 * (_ease((v_t - 0.80) / 0.20) ** 1.5)
            z_mid = z0 + sole_h
            z_hi = max(z_mid + 0.016, z_top)

            row = []
            # 0..8: bottom flat sole from -hw*0.92 to +hw*0.92
            for k in range(9):
                t = k / 8.0
                px = cx + (-0.92 + 1.84 * t) * hw
                pz = z0 + 0.0012 * (1.0 - 4.0 * (t - 0.5) ** 2)
                row.append(bm.verts.new((px, y, pz)))
            # 9: right sole lower bevel
            row.append(bm.verts.new((cx + hw * 1.00, y, z0 + 0.004)))
            # 10: right midsole top rim (exact sole/upper material seam!)
            row.append(bm.verts.new((cx + hw * 1.01, y, z_mid)))
            # 11..21: smooth domed athletic upper over instep/toes (11 points from +hw to -hw)
            for k in range(1, 12):
                ang = pi * (k / 12.0)  # 0 (right) -> pi (left)
                px = cx + hw * 0.96 * cos(ang)
                pz = z_mid + (z_hi - z_mid) * (sin(ang) ** 0.72)
                row.append(bm.verts.new((px, y, pz)))
            # 22: left midsole top rim (exact sole/upper material seam!)
            row.append(bm.verts.new((cx - hw * 1.01, y, z_mid)))
            # 23: left sole lower bevel
            row.append(bm.verts.new((cx - hw * 1.00, y, z0 + 0.004)))
            rings.append(row)

        sole_faces = []
        upper_faces = []
        # Indices on each ring that belong to the white midsole band: edges (23->0..10)
        sole_edge_starts = set(range(0, 10)) | {22, 23}
        for j in range(n_len - 1):
            for i in range(prof_n):
                ni = (i + 1) % prof_n
                f = bm.faces.new((rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]))
                if i in sole_edge_starts:
                    sole_faces.append(f)
                else:
                    upper_faces.append(f)

        # Watertight heel & toe end-caps split cleanly across the horizontal midsole seam (10 -> c_mid -> 22)
        for end_ring, y_cap, flip in (
            (rings[0], y_heel + 0.008, True),
            (rings[-1], y_toe - 0.008, False),
        ):
            mid_z = 0.5 * (end_ring[10].co.z + end_ring[22].co.z)
            cx_cap = 0.5 * (end_ring[10].co.x + end_ring[22].co.x)
            bot_z = min(v.co.z for v in end_ring)
            top_z = max(v.co.z for v in end_ring)
            c_sole = bm.verts.new((cx_cap, y_cap, 0.5 * (bot_z + mid_z)))
            c_mid = bm.verts.new((cx_cap, y_cap, mid_z))
            c_up = bm.verts.new((cx_cap, y_cap, 0.5 * (mid_z + top_z)))

            def _add_tri(a, b, c, is_sole):
                verts = (b, a, c) if flip else (a, b, c)
                f = bm.faces.new(verts)
                (sole_faces if is_sole else upper_faces).append(f)

            for i in range(prof_n):
                ni = (i + 1) % prof_n
                is_sole = i in sole_edge_starts
                _add_tri(end_ring[i], end_ring[ni], c_sole if is_sole else c_up, is_sole)

            # Bridge the horizontal midsole seam cleanly so the cap is 100% manifold & watertight
            _add_tri(end_ring[10], c_mid, c_sole, True)
            _add_tri(c_mid, end_ring[22], c_sole, True)
            _add_tri(end_ring[22], c_mid, c_up, False)
            _add_tri(c_mid, end_ring[10], c_up, False)

        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        for f in upper_faces:
            f.material_index = 0
        for f in sole_faces:
            f.material_index = 1

        mesh = bpy.data.meshes.new(f"clothing.sneaker.{side}")
        bm.to_mesh(mesh)
        bm.free()

        obj = bpy.data.objects.new(f"clothing.sneaker.{side}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(upper_mat)  # slot 0
        obj.data.materials.append(sole_mat)   # slot 1
        for poly in obj.data.polygons:
            poly.use_smooth = True

        vg_foot = obj.vertex_groups.new(name=bone_name)
        vg_shin = obj.vertex_groups.new(name=shin_name)
        for v in obj.data.vertices:
            shin_w = 0.18 * _ease((v.co.z - (ankle_pos.z - 0.015)) / 0.025) * _ease((ankle_pos.y + 0.05 - v.co.y) / 0.07)
            vg_foot.add([v.index], 1.0 - shin_w, "REPLACE")
            if shin_w > 1e-4:
                vg_shin.add([v.index], shin_w, "REPLACE")

        arm = obj.modifiers.new("Sneaker rig", "ARMATURE")
        arm.object = rig
        arm.use_deform_preserve_volume = True
        sub = obj.modifiers.new("Sneaker smooth", "SUBSURF")
        sub.levels = sub.render_levels = 2
        created.append(obj)

    return created
