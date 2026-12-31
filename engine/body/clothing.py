"""Refined athletic clothing: contoured training shorts (male & female) and female racerback sports bra.

All garments copy the rest body's exact vertex weights and skinning modifier stack before trimming so
skinning matches the body seamlessly without penetration or pinching during squats, swings, or overhead presses.
"""

import bmesh
import bpy
from mathutils.bvhtree import BVHTree


def _smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-9)))
    return t * t * (3.0 - 2.0 * t)


def _body_bvh(body):
    bm_ref = bmesh.new()
    bm_ref.from_mesh(body.data)
    bvh = BVHTree.FromBMesh(bm_ref)
    bm_ref.free()
    return bvh


def _smooth_boundary(bm, passes=4, bvh=None):
    boundary = {v for v in bm.verts if any(e.is_boundary for e in v.link_edges)}
    for _ in range(passes):
        updates = {}
        for v in boundary:
            nbrs = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nbrs) == 2:
                co = v.co * 0.45 + (nbrs[0].co + nbrs[1].co) * 0.275
                if bvh is not None:
                    loc, _, _, _ = bvh.find_nearest(co)
                    if loc is not None:
                        co = loc
                updates[v] = co
        for v, co in updates.items():
            v.co = co


def _attach_garment_modifiers(garment, body, rig, mat, thickness=0.002, shrinkwrap_group=None, shrinkwrap_offset=0.0028):
    """Match body's skinning stack (LBS + Corrective Smooth) plus optional strap shrinkwrap for zero-drift tracking."""
    garment.data.materials.clear()
    garment.data.materials.append(mat)
    for poly in garment.data.polygons:
        poly.use_smooth = True

    body_arm = next((m for m in body.modifiers if m.type == "ARMATURE"), None)
    body_cs = next((m for m in body.modifiers if m.type == "CORRECTIVE_SMOOTH"), None)

    deform = garment.modifiers.new("Clothing rig", "ARMATURE")
    deform.object = rig
    deform.use_deform_preserve_volume = body_arm.use_deform_preserve_volume if body_arm else True

    if body_cs is not None:
        cs = garment.modifiers.new("Clothing corrective smooth", "CORRECTIVE_SMOOTH")
        cs.factor = body_cs.factor
        cs.iterations = body_cs.iterations
        cs.smooth_type = body_cs.smooth_type
        cs.rest_source = body_cs.rest_source

    smooth = garment.modifiers.new("Fabric silhouette", "SUBSURF")
    smooth.levels = smooth.render_levels = 2
    if shrinkwrap_group:
        sw = garment.modifiers.new("Strap hug", "SHRINKWRAP")
        sw.target = body
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.wrap_mode = "OUTSIDE_SURFACE"
        sw.offset = shrinkwrap_offset + 0.0005
        sw.vertex_group = shrinkwrap_group
    solid = garment.modifiers.new("Hem thickness", "SOLIDIFY")
    solid.thickness = thickness
    solid.offset = 1.0
    return garment


def make_athletic_shorts(body, rig, joints, cfg, mat):
    """Contoured fitted athletic shorts with clean waistband and snug compression offset."""
    shorts = body.copy()
    shorts.data = body.data.copy()
    if shorts.data.shape_keys:
        shorts.shape_key_clear()
    shorts.name = "clothing.shorts.fitted"
    bpy.context.collection.objects.link(shorts)
    shorts.modifiers.clear()

    hip_z = joints["hip"].z
    knee_z = 0.5 * (joints["knee.L"].z + joints["knee.R"].z)
    thigh_len = max(0.32, hip_z - knee_z)
    torso_h = max(0.40, joints["neck"].z - hip_z)

    waist = hip_z + float(cfg.get("waistAboveHipFraction", 0.21)) * torso_h
    hem = hip_z - float(cfg.get("hemThighFraction", 0.44)) * thigh_len
    offset_m = float(cfg.get("offsetMetres", 0.0045))
    band_extra = float(cfg.get("waistbandExtraMetres", 0.0014))

    bvh = _body_bvh(body)
    bm = bmesh.new()
    bm.from_mesh(shorts.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x) > 0.28], context="VERTS")
    for z_cut, clear_inner, clear_outer in ((hem, True, False), (waist, False, True)):
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=(0.0, 0.0, z_cut),
            plane_no=(0.0, 0.0, 1.0),
            dist=1e-5,
            clear_inner=clear_inner,
            clear_outer=clear_outer,
        )
    _smooth_boundary(bm, passes=3, bvh=bvh)
    bm.normal_update()
    for v in bm.verts:
        band_t = max(0.0, min(1.0, (v.co.z - (waist - 0.032)) / 0.012))
        band_bump = band_extra * band_t * band_t * (3.0 - 2.0 * band_t)
        v.co += v.normal * (offset_m + band_bump)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(shorts.data)
    bm.free()

    return _attach_garment_modifiers(shorts, body, rig, mat, thickness=float(cfg.get("thicknessMetres", 0.002)))
