"""Keep the shorts outside the skin in one lift's deepest pose (wide knees push the inner thigh through the cloth).

Adds one shape key to the shorts in this scene. The shared body files stay as they are.
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from common import eval_bvh
from hip_flex_psd import _build_adj, _eval_lbs, _smooth_masked, _svd_invert_lbs, _weight_table

BODY, SHORTS = "body.surface.continuous-candidate", "clothing.shorts.fitted"
CLEARANCE = 0.0045  # metres between skin and cloth
DEEPEST = 0.020  # further inside than this is the other side of a fold, not a poke-through


def shortfall(obj, graph, tree):
    """Evaluated cloth points that sit too close to or under the skin: [(point, outward, missing metres)]."""
    ev = obj.evaluated_get(graph)
    mesh = ev.to_mesh()
    out = []
    for vertex in mesh.vertices:
        point = ev.matrix_world @ vertex.co
        near, normal, _, _ = tree.find_nearest(point)
        depth = (point - near).dot(normal)
        if -DEEPEST < depth < CLEARANCE:
            out.append((point, normal.copy(), CLEARANCE - depth))
    ev.to_mesh_clear()
    return out


def add_clearance(rig, poster, values, rounds=3):
    """Fit the key at `poster`, then key it with `values` [(frame, weight)]. Returns the worst shortfall per round."""
    scene = bpy.context.scene
    scene.frame_set(poster)
    shorts = scene.objects[SHORTS]
    shell = [m for m in shorts.modifiers if m.type == "SOLIDIFY"]
    for mod in shell:
        mod.show_viewport = False
    bpy.context.view_layer.update()
    tree, _ = eval_bvh(scene.objects[BODY], bpy.context.evaluated_depsgraph_get())
    rest = np.array([v.co for v in shorts.data.vertices])
    keys = shorts.data.shape_keys.key_blocks
    mixed = rest + sum(k.value * (np.array([v.co for v in k.data]) - rest) for k in list(keys)[1:])
    turns = {b.name: np.array(b.matrix @ b.bone.matrix_local.inverted()) for b in rig.pose.bones}
    names, weights = _weight_table(np, shorts)
    cols = [(i, n) for i, n in enumerate(names) if n in turns]
    skin, posed = _eval_lbs(np, mixed, cols, weights, turns, np.eye(3))
    lookup = KDTree(len(posed))
    for i, point in enumerate(posed):
        lookup.insert(point, i)
    lookup.balance()
    links = _build_adj(shorts.data)
    key = shorts.shape_key_add(name="ShortsClearance", from_mix=False)
    key.value, moved, log = 1.0, np.zeros_like(rest), []
    for _ in range(rounds):
        bpy.context.view_layer.update()
        rows = shortfall(shorts, bpy.context.evaluated_depsgraph_get(), tree)
        log.append(round(max((r[2] for r in rows), default=0.0) * 1000, 1))
        push = np.zeros_like(rest)
        for point, normal, missing in rows:
            for _, index, _ in lookup.find_n(point, 3):
                if missing > np.linalg.norm(push[index]):
                    push[index] = np.array(normal) * missing
        # Smooth the total, so neighboring points move together and the cloth never crumples in the crease.
        moved = _smooth_masked(np, moved + push, links, np.ones(len(rest)), 3, 0.5)
        for i, delta in enumerate(_svd_invert_lbs(np, skin, moved, max_r=0.05)):
            key.data[i].co = Vector(rest[i] + delta)
    for mod in shell:
        mod.show_viewport = True
    for frame, value in values:
        key.value = value
        key.keyframe_insert("value", frame=frame)
    scene.frame_set(poster)
    return log
