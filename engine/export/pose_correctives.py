"""Bake Blender's pose-dependent modifiers into animated corrective shape keys for the 3D GLBs.

glTF only carries linear skinning plus shape keys. The Athletic renders also rely on modifiers that
react to the pose: body Corrective Smooth, Pectoral transition and contour displacements, the
garments' corrective smooth and the sports-bra "Strap hug" shrinkwrap. In the live viewer those
were lost, so straps lifted (female deadlift setup) and deep poses lost their smoothing.

For each sampled frame this evaluates the mesh twice on the GLB's own topology (modifiers that
change topology, such as Subdivision, are switched off): once with every pose-dependent deformer
and once with skinning alone. The difference is mapped back to rest space through each vertex's
blended skinning matrix (glTF applies morph targets before skinning). The per-frame corrections are compressed (SVD) into a few shared shape keys
with weights keyed on every frame, so the GLB stays small and matches Blender to within a
fraction of a millimetre (measured over every frame by `validate`). The strap now hugs
the same unsubdivided body the viewer shows. Only the in-memory scene changes.
"""
import bpy
import numpy as np

from garment_reference import build_mapping, reference_coords

KEEP = {"CORRECTIVE_SMOOTH", "SHRINKWRAP", "DISPLACE", "SMOOTH", "LAPLACIANSMOOTH", "HOOK",
        "CAST", "WARP", "MESH_DEFORM", "SURFACE_DEFORM", "LATTICE", "SIMPLE_DEFORM"}
# Garment deformers baked into the 3D models. The bra keeps its corrective smooth too: without it

GARMENT_KEEP = {"clothing.sports_bra": {"SHRINKWRAP", "CORRECTIVE_SMOOTH", "SMOOTH"}, "clothing.shorts": {"SHRINKWRAP"}}
STRAP_CLEARANCE = 0.002  # metres added to the strap shrinkwrap offset for the 3D bake
NAMES = ("body.surface.continuous-candidate", "clothing.sports_bra.fitted", "clothing.shorts.fitted")
PREFIX = "pose_fix."
# Per object: (vertices never corrected by more than this stay exactly zero so the keys stay
# sparse, worst allowed compression error), metres. Garments sit 3 mm off the skin in the viewer.
LIMITS = {"body": (0.0004, 0.0005), "clothing": (0.001, 0.001)}


def _split(obj):
    """(armature modifier, pose-dependent deformers after it, modifiers switched off for the bake).
    Garments keep the strap shrinkwrap; the bra also keeps its corrective smooth (GARMENT_KEEP)."""
    arm, tail, cut, topology = None, [], [], False
    keep = KEEP if obj.name.startswith("body") else GARMENT_KEEP.get(obj.name.rsplit(".", 1)[0], {"SHRINKWRAP"})
    for m in obj.modifiers:
        if arm is None:
            if m.type == "ARMATURE":
                arm = m
            continue
        topology = topology or m.type not in KEEP
        (tail if not topology and m.type in keep else cut).append(m)
    return arm, tail, cut


def _coords(obj, dg):
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    out = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", out)
    ev.to_mesh_clear()
    return out.reshape(-1, 3)


def _weights(obj, arm_obj, top=4):
    """Top-4 normalised deform weights per vertex (what the glTF exporter writes), as a dense
    (vertices x bones) matrix in the armature's bone order."""
    bones = [b.name for b in arm_obj.data.bones if b.use_deform]
    col = {name: i for i, name in enumerate(bones)}
    gmap = {g.index: col[g.name] for g in obj.vertex_groups if g.name in col}
    W = np.zeros((len(obj.data.vertices), len(bones)))
    for v in obj.data.vertices:
        ws = sorted(((g.weight, gmap[g.group]) for g in v.groups if g.group in gmap and g.weight > 0), reverse=True)[:top]
        total = sum(w for w, _ in ws)
        for w, i in ws:
            W[v.index, i] = w / total
    return W, bones


def limit_weights(obj, arm_obj, top=4):
    """Keep each vertex's 4 strongest deform weights, normalised (exactly what glTF stores), so
    Blender's skinning matches the viewer's. Returns how many vertices lost influences."""
    bones = {b.name for b in arm_obj.data.bones if b.use_deform}
    groups = {g.index: g for g in obj.vertex_groups if g.name in bones}
    changed = 0
    for v in obj.data.vertices:
        ws = sorted(((g.weight, g.group) for g in v.groups if g.group in groups and g.weight > 0), reverse=True)
        if len(ws) <= top and abs(sum(w for w, _ in ws) - 1.0) < 1e-4:
            continue
        keep, drop = ws[:top], ws[top:]
        total = sum(w for w, _ in keep) or 1.0
        for _, gi in drop:
            groups[gi].remove([v.index])
        for w, gi in keep:
            groups[gi].add([v.index], w / total, "REPLACE")
        changed += bool(drop)
    return changed


def _skin_linear(obj, arm_obj, W, bones):
    """Per-vertex 3x3 blended skinning matrix in the mesh's object space at the current frame."""
    to_obj = obj.matrix_world.inverted() @ arm_obj.matrix_world
    from_obj = arm_obj.matrix_world.inverted() @ obj.matrix_world
    R = np.empty((len(bones), 9))
    for i, name in enumerate(bones):
        pb = arm_obj.pose.bones[name]
        m = (to_obj @ pb.matrix @ pb.bone.matrix_local.inverted() @ from_obj).to_3x3()
        R[i] = [m[r][c] for r in range(3) for c in range(3)]
    S = (W @ R).reshape(-1, 3, 3)
    unweighted = W.sum(axis=1) < 1e-6
    S[unweighted] = np.eye(3)
    return S


class _State:
    """Switch deformers/topology modifiers on or off for every baked object at once."""

    def __init__(self, objs):
        self.parts = {o.name: _split(o) for o in objs}
        self.saved = {(o.name, m.name): m.show_viewport for o in objs for m in o.modifiers}
        self.objs = objs

    def set(self, deformers, smooth_body=False):
        """smooth_body: give the body its full render stack (Subdivision, relief) so garment
        shrinkwraps hug the same smooth surface as in the renders, not the faceted cage."""
        for o in self.objs:
            _, tail, cut = self.parts[o.name]
            for m in tail:
                m.show_viewport = deformers
            for m in cut:
                m.show_viewport = smooth_body and o.name.startswith("body") and self.saved[(o.name, m.name)]

    def restore(self):
        for o in self.objs:
            for m in o.modifiers:
                m.show_viewport = self.saved[(o.name, m.name)]


_REFERENCE = {}  # object name -> per-frame full Blender deformation captured before baking


def _basis(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.shape_keys.key_blocks[0].data.foreach_get("co", co)
    return co.reshape(-1, 3)


def _low_rank(deltas, min_vertex, tol, max_rank):
    """Compress per-frame rest-space corrections (frames x vertices x 3) into a few shared shapes
    and per-frame weights: the smallest rank whose worst per-vertex error stays within `tol`."""
    F, V, _ = deltas.shape
    keep = np.linalg.norm(deltas, axis=2).max(axis=0) >= min_vertex
    deltas = deltas * keep[None, :, None]
    A = deltas.reshape(F, -1)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    rank = max_rank
    for r in range(1, max_rank + 1):
        err = np.linalg.norm(((U[:, :r] * S[:r]) @ Vt[:r] - A).reshape(F, V, 3), axis=2).max()
        if err <= tol:
            rank = r
            break
    weights = U[:, :rank] * S[:rank]
    scale = np.abs(weights).max(axis=0)
    scale[scale == 0] = 1.0
    shapes = Vt[:rank] * scale[:, None]
    err = np.linalg.norm(((weights / scale) @ shapes - A).reshape(F, V, 3), axis=2).max()
    return shapes.reshape(rank, V, 3), weights / scale, int(keep.sum()), float(err)


def bake_pose_correctives(scene, max_rank=10, refs=None):
    """Evaluate every frame, then store the corrections as a few low-rank shape keys whose
    weights are keyed on every frame (and on the closing pose, which equals the first).
    refs: untouched garment copies (garment_reference.keep_references); their full render stack,
    mapped onto the GLB mesh, is the target for those garments."""
    objs = [scene.objects[n] for n in NAMES if scene.objects.get(n) is not None]
    objs = [o for o in objs if _split(o)[0] is not None and _split(o)[1]]
    if not objs:
        return {}
    _REFERENCE.clear()
    state = _State(objs)
    # 3D clearance: the viewer shows the unsubdivided body cage, which sits up to ~2 mm outside
    # the smooth surface the strap hugs in the renders.
    refs = refs or {}
    hugs = [m for o in [*objs, *refs.values()] for m in o.modifiers if m.type == "SHRINKWRAP" and not o.name.startswith("body")]
    offsets = [(m, m.offset) for m in hugs]
    for m in hugs:
        m.offset += STRAP_CLEARANCE
    prefs = bpy.context.preferences.edit
    old_interp = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = "LINEAR"
    frames = list(range(scene.frame_start, scene.frame_end + 1))
    dg = bpy.context.evaluated_depsgraph_get()
    skin = {o.name: _weights(o, _split(o)[0].object) for o in objs}
    deltas = {o.name: [] for o in objs}
    peak = {o.name: 0.0 for o in objs}
    report = {"frames": len(frames), "objects": {}}
    maps = {name: build_mapping(scene.objects[name], ref, scene) for name, ref in refs.items() if scene.objects.get(name) in objs}
    if maps:
        report["renderStackTarget"] = {k: v["restGapMm"] for k, v in maps.items()}
    try:
        # 1) Blender's own deformation with the original (up to 7) bone weights per vertex.
        for f in frames:
            scene.frame_set(f)
            full = {}
            if any(o.name not in maps and o.name.startswith("body") for o in objs):
                state.set(True)
                dg.update()
                full = {o.name: _coords(o, dg) for o in objs if o.name.startswith("body") and o.name not in maps}
            state.set(True, smooth_body=True)
            dg.update()
            full.update({o.name: reference_coords(refs[o.name], dg, maps[o.name]) if o.name in maps else _coords(o, dg)
                         for o in objs if o.name not in full})
            for o in objs:
                _REFERENCE.setdefault(o.name, {})[f] = full[o.name]
        # 2) What glTF will skin: 4 normalised weights per vertex. The difference (strap crumpling
        #    over the shoulders, where 5-7 bones meet) goes into the corrective keys as well.
        report["weightsLimited"] = {o.name: limit_weights(o, _split(o)[0].object) for o in objs}
        for f in frames:
            scene.frame_set(f)
            state.set(False)
            dg.update()
            for o in objs:
                delta = _REFERENCE[o.name][f] - _coords(o, dg)
                S = _skin_linear(o, _split(o)[0].object, *skin[o.name])
                deltas[o.name].append(np.linalg.solve(S, delta[..., None])[..., 0])
                peak[o.name] = max(peak[o.name], float(np.linalg.norm(delta, axis=1).max()))
        state.restore()
        for o in objs:
            min_vertex, tol = LIMITS[o.name.split(".")[0]]
            D = np.array(deltas[o.name])
            # The part of the correction shared by every frame goes into the mesh itself (and into
            # every existing key, so their deltas are unchanged); only the pose-varying rest needs keys.
            mean = D.mean(axis=0)
            if o.data.shape_keys is None:
                o.shape_key_add(name="Basis", from_mix=False)
            for kb in o.data.shape_keys.key_blocks:
                co = np.empty(len(o.data.vertices) * 3)
                kb.data.foreach_get("co", co)
                kb.data.foreach_set("co", (co.reshape(-1, 3) + mean).ravel())
            basis = _basis(o)
            o.data.vertices.foreach_set("co", basis.ravel())
            shapes, weights, moved, err = _low_rank(D - mean, min_vertex, tol, max_rank)
            for k, shape in enumerate(shapes):
                kb = o.shape_key_add(name=f"{PREFIX}{k}", from_mix=False)
                kb.slider_min, kb.slider_max = -10.0, 10.0
                kb.data.foreach_set("co", (basis + shape).ravel())
                for f, w in zip(frames + [frames[-1] + 1], list(weights[:, k]) + [weights[0, k]]):
                    kb.value = float(w)
                    kb.keyframe_insert("value", frame=f)
            report["objects"][o.name] = {"keys": len(shapes), "verticesVarying": moved,
                                         "staticMaxMm": round(float(np.linalg.norm(mean, axis=1).max()) * 1000, 2),
                                         "peakBeforeMm": round(peak[o.name] * 1000, 2),
                                         "compressionErrorMm": round(err * 1000, 2),
                                         "deformers": [m.name for m in _split(o)[1]]}
    finally:
        prefs.keyframe_new_interpolation_type = old_interp
        state.restore()
        for m, off in offsets:
            m.offset = off
    return report


def validate(scene):
    """Worst distance (mm) per baked object, over every frame of the loop, between Blender's full
    deformation captured before baking and the GLB-style evaluation (skinning + shape keys only)."""
    objs = [scene.objects[n] for n in _REFERENCE]
    if not objs:
        return {}
    state = _State(objs)
    dg = bpy.context.evaluated_depsgraph_get()
    worst = {o.name: 0.0 for o in objs}
    try:
        state.set(False)
        for f in sorted(_REFERENCE[objs[0].name]):
            scene.frame_set(f)
            dg.update()
            for o in objs:
                err = np.linalg.norm(_coords(o, dg) - _REFERENCE[o.name][f], axis=1).max()
                worst[o.name] = max(worst[o.name], float(err))
    finally:
        state.restore()
    return {k: round(v * 1000, 2) for k, v in worst.items()}
