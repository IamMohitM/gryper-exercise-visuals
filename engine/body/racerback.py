"""Continuous quad panels for the Athletic racerback, fitted to the rest torso."""
from math import cos, sin, pi

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc


def _ease(t):
    t = max(0., min(1., t))
    return t*t*(3-2*t)


def _panel(tree, sign, front, width, cy, hem, bust, scoop, shoulder):
    """Four quarters meet at centre front, centre back, side seams and shoulder crests."""
    direction = -1 if front else 1
    pit = bust - 0.024
    neck = scoop if front else shoulder + 0.004
    pivot = shoulder + 0.003
    strap_in, strap_out = width * .42, width * .70
    columns = 18
    rows = []
    for j in range(49):
        row = []
        for i in range(columns + 1):
            u = i / columns
            if j <= 34:
                if j <= 8:
                    z = hem + (pit-hem)*j/8
                    a = pi/2
                else:
                    t = (j-8)/26
                    z = pit + (pivot-pit)*t**1.25
                    end = .86 if front else .58
                    a = end + (pi/2-end)*(1-t**.68)**2
                # Integrate a rounded U into the front opening. Back stays
                # joined on centre until the straps split above the blades.
                low = 0.
                if z > neck:
                    v = (z-neck)/(pivot-neck)
                    low = .57 * (v*(2-v))**.5
                angle = low + u*(a-low)
                origin = Vector((0, cy, z))
                ray = Vector((sign*sin(angle), direction*cos(angle), 0))
            else:
                t = (j-34)/14
                a = t*pi/2
                x = sign*(strap_in+(strap_out-strap_in)*u + width*(.052+.004*u))
                prev = rows[34][i]
                x = prev.x + (x-prev.x)*_ease(t*1.25)
                origin = Vector((x, cy, pivot))
                ray = Vector((0, direction*cos(a), sin(a)))
            hit, _, _, _ = tree.ray_cast(origin, ray, .30)
            if hit is None:
                raise ValueError(f"Racerback panel misses torso at {i}, {j}")
            if front and 8 < j <= 34:
                # As the torso narrows, straighten the strap on the front plane.
                mix = _ease((z-pit)/.085)
                inner = strap_in*low/.57
                outer = strap_out + .028*(1-_ease((z-pit)/.136))
                x = inner+(outer-inner)*u
                x = hit.x*(1-mix) + sign*x*mix
                hit = tree.ray_cast(Vector((x, cy, z)), Vector((0,-1,0)), .30)[0]
            row.append(hit)
        rows.append(row)
    return rows


def _panels(body, joints, native, cfg):
    tree = BVHTree.FromPolygons([v.co for v in body.data.vertices],
                                [p.vertices[:] for p in body.data.polygons])
    sh = joints["shoulder.L"]
    bust = .5 * sum(float(native[f"breast.{s}"][1][2]) for s in ("L","R"))
    hem = bust - cfg["underbandBelowBustMetres"]
    scoop = bust + cfg["frontScoopAboveBustMetres"]
    bm = bmesh.new()
    for sign in (-1, 1):
        for front in (True, False):
            rows = _panel(tree, sign, front, sh.x, sh.y, hem, bust, scoop, sh.z)
            prior = None
            for row in rows:
                new = [bm.verts.new(co) for co in row]
                if prior:
                    for i in range(len(row)-1):
                        bm.faces.new((prior[i], prior[i+1], new[i+1], new[i]))
                prior = new
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.00001)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    if sum(v.normal.y for v in bm.verts if v.co.y < sh.y-.06) > 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.normal_update()
    mesh = bpy.data.meshes.new("Racerback panels")
    bm.to_mesh(mesh)
    bm.free()
    return mesh, tree


def fitted_racerback(body, rig, joints, native, cfg, mat):
    from clothing import _attach_garment_modifiers
    mesh, tree = _panels(body, joints, native, cfg)
    garment = bpy.data.objects.new("clothing.sports_bra.fitted", mesh)
    bpy.context.collection.objects.link(garment)
    groups = [garment.vertex_groups.new(name=g.name) for g in body.vertex_groups]
    # Sample the original skin weights at the seam as well as in the panels.
    for v in mesh.vertices:
        loc, normal, face, _ = tree.find_nearest(v.co)
        verts = [body.data.vertices[i] for i in body.data.polygons[face].vertices]
        weights = {}
        for ref, part in zip(verts, poly_3d_calc([q.co for q in verts], loc)):
            for g in ref.groups:
                weights[g.group] = weights.get(g.group, 0.) + part*g.weight
        for k,w in weights.items():
            if w > 1e-7:
                groups[k].add([v.index], w, 'REPLACE')
        v.co += normal * cfg["offsetMetres"]
    mesh.update()
    fit = garment.vertex_groups.new(name="strap_hug")
    fit.add(list(range(len(mesh.vertices))), 1., "REPLACE")
    _attach_garment_modifiers(garment, body, rig, mat, cfg["thicknessMetres"], fit.name, cfg["offsetMetres"])
    relax = garment.modifiers.new("Fabric tension", "SMOOTH")
    relax.factor = .58
    relax.iterations = 5
    garment.modifiers.move(len(garment.modifiers)-1, 2)
    return garment
