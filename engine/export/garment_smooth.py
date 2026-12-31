"""Bake static garment modifiers at rest while keeping armature weights and muscle colors."""
import bpy
from mathutils.kdtree import KDTree

GARMENTS = ("clothing.sports_bra.fitted", "clothing.shorts.fitted")
BAKE = ("Fabric tension", "Fabric silhouette", "Hem thickness")
LEVELS = {"clothing.sports_bra.fitted": 1, "clothing.shorts.fitted": 2}


def _colours(mesh):
    attr = mesh.color_attributes.get("EV.muscle")
    if attr is None:
        return None
    flat = [0.0] * (len(mesh.vertices) * 4)
    attr.data.foreach_get("color", flat)
    return [tuple(flat[i:i + 4]) for i in range(0, len(flat), 4)]


def _deferred(obj):
    """Hem thickness stays live on garments with a strap shrinkwrap: the renders hug the body
    first and thicken after, so `pose_correctives` bakes the hug on the single-layer fabric and
    `apply_deferred` adds the thickness afterwards (baking it first flattened the two layers)."""
    return ("Hem thickness",) if any(m.type == "SHRINKWRAP" for m in obj.modifiers) else ()


def _apply_bake(obj, levels, names=None):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    baked = []
    names = names or [n for n in BAKE if n not in _deferred(obj)]
    for name in names:
        mod = obj.modifiers.get(name)
        if mod is None:
            continue
        if mod.type == "SUBSURF":
            mod.levels = levels
        bpy.ops.object.modifier_move_to_index(modifier=name, index=0)
        bpy.ops.object.modifier_apply(modifier=name)
        baked.append(name)
    return baked


def _bake_with_shape_keys(obj, levels, names=None):
    """Blender cannot apply modifiers to a mesh with shape keys, so bake each key's shape on a
    temporary copy, then rebuild the keys (same names, ranges, groups) and re-attach their action."""
    key = obj.data.shape_keys
    ad = key.animation_data
    action = ad.action if ad else None
    blocks = [(kb.name, [v.co.copy() for v in kb.data], kb.relative_key.name, kb.slider_min,
               kb.slider_max, kb.value, kb.vertex_group, kb.mute) for kb in key.key_blocks]
    shapes = {}
    for name, coords, *_ in blocks[1:]:
        temp = obj.copy()
        temp.data = obj.data.copy()
        bpy.context.scene.collection.objects.link(temp)
        temp.shape_key_clear()
        for v, co in zip(temp.data.vertices, coords):
            v.co = co
        _apply_bake(temp, levels, names)
        shapes[name] = [v.co.copy() for v in temp.data.vertices]
        mesh = temp.data
        bpy.data.objects.remove(temp)
        bpy.data.meshes.remove(mesh)
    for v, co in zip(obj.data.vertices, blocks[0][1]):
        v.co = co
    obj.shape_key_clear()
    baked = _apply_bake(obj, levels, names)
    obj.shape_key_add(name=blocks[0][0], from_mix=False)
    for name, _, rel, smin, smax, value, group, mute in blocks[1:]:
        kb = obj.shape_key_add(name=name, from_mix=False)
        for p, co in zip(kb.data, shapes[name]):
            p.co = co
        kb.slider_min, kb.slider_max, kb.value, kb.vertex_group, kb.mute = smin, smax, value, group, mute
    new_key = obj.data.shape_keys
    for name, _, rel, *_ in blocks[1:]:
        new_key.key_blocks[name].relative_key = new_key.key_blocks[rel]
    if action is not None:
        nad = new_key.animation_data_create()
        nad.action = action
        if hasattr(nad, "action_suitable_slots") and nad.action_slot is None and nad.action_suitable_slots:
            nad.action_slot = nad.action_suitable_slots[0]
    return baked + [f"shapeKeys:{len(blocks) - 1}"]


def smooth_garment(obj):
    mesh = obj.data
    base_co = [v.co.copy() for v in mesh.vertices]
    base_col = _colours(mesh)
    # Each shape key is a full copy of the mesh in the GLB, so keyed garments get one level (size).
    levels = 1 if mesh.shape_keys else LEVELS.get(obj.name, 1)
    baked = _bake_with_shape_keys(obj, levels) if mesh.shape_keys else _apply_bake(obj, levels)
    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True
    if "sharp_face" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["sharp_face"])
    if base_col is not None:
        tree = KDTree(len(base_co))
        for i, co in enumerate(base_co):
            tree.insert(co, i)
        tree.balance()
        attr = mesh.color_attributes.get("EV.muscle") or mesh.color_attributes.new("EV.muscle", "FLOAT_COLOR", "POINT")
        flat = []
        for v in mesh.vertices:
            near = tree.find_n(v.co, 3)
            wsum = sum(1.0 / (d + 1e-5) for _, _, d in near)
            col = [sum(base_col[i][c] / (d + 1e-5) for _, i, d in near) / wsum for c in range(4)]
            flat += col
        attr.data.foreach_set("color", flat)
        mesh.color_attributes.active_color = attr
    return {"bakedModifiers": baked, "vertices": len(mesh.vertices)}


def smooth_garments(scene):
    return {name: smooth_garment(scene.objects[name]) for name in GARMENTS if scene.objects.get(name)}


def _thicken_keyed(obj, names):
    """Hem thickness on a keyed garment, computed once on the base shape. Each shape key's outer
    layer then follows its inner layer by the base offset. (Solidifying every key separately took
    normals from the corrective keys' non-physical shapes and made the outer fabric crumple.)"""
    key = obj.data.shape_keys
    ad = key.animation_data
    action = ad.action if ad else None
    blocks = [(kb.name, [v.co.copy() for v in kb.data], kb.relative_key.name, kb.slider_min, kb.slider_max,
               kb.value, kb.vertex_group, kb.mute) for kb in key.key_blocks]
    n = len(obj.data.vertices)
    for v, co in zip(obj.data.vertices, blocks[0][1]):
        v.co = co
    obj.shape_key_clear()
    baked = _apply_bake(obj, 1, names)
    verts = obj.data.vertices
    if len(verts) != 2 * n:
        raise ValueError(f"{obj.name}: solidify produced {len(verts)} vertices, expected {2 * n}")
    offset = [verts[n + i].co - verts[i].co for i in range(n)]
    obj.shape_key_add(name=blocks[0][0], from_mix=False)
    for name, coords, rel, smin, smax, value, group, mute in blocks[1:]:
        kb = obj.shape_key_add(name=name, from_mix=False)
        for i, co in enumerate(coords):
            kb.data[i].co = co
            kb.data[n + i].co = co + offset[i]
        kb.slider_min, kb.slider_max, kb.value, kb.vertex_group, kb.mute = smin, smax, value, group, mute
    new_key = obj.data.shape_keys
    for name, _, rel, *_ in blocks[1:]:
        new_key.key_blocks[name].relative_key = new_key.key_blocks[rel]
    if action is not None:
        nad = new_key.animation_data_create()
        nad.action = action
        if hasattr(nad, "action_suitable_slots") and nad.action_slot is None and nad.action_suitable_slots:
            nad.action_slot = nad.action_suitable_slots[0]
    return baked + [f"shapeKeys:{len(blocks) - 1}", "shellFollowsInner"]


def apply_deferred(scene):
    """Add the hem thickness deferred by `_deferred` (after the strap hug has been baked)."""
    done = {}
    for name in GARMENTS:
        obj = scene.objects.get(name)
        names = _deferred(obj) if obj else ()
        if not names:
            continue
        baked = _thicken_keyed(obj, names) if obj.data.shape_keys else _apply_bake(obj, 1, names)
        done[name] = {"bakedModifiers": baked, "vertices": len(obj.data.vertices)}
    return done
