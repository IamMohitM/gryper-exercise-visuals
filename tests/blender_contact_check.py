"""The contact check must ignore tiny folded triangles and still catch an arm pushed into the chest.

    blender -b --factory-startup --python-exit-code 1 -P tests/blender_contact_check.py

Needs sources/ev0128/male (python3 visuals.py build ev0128 --athlete male).
"""
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.paths import source
import contact_checks


def folded(size, inverted):
    """A 4 cm sheet facing +Z with one extra triangle of `size` metres just above it."""
    points = [Vector(p) for p in ((-.02, -.02, 0), (.02, -.02, 0), (.02, .02, 0), (-.02, .02, 0),
                                  (0, 0, .001), (size, 0, .001), (0, size, .001))]
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5) if inverted else (4, 5, 6)]
    tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
    return contact_checks.is_folded_sliver(tree, points, faces, 2)


assert folded(.001, inverted=True), "a tiny fold facing the wrong way should be ignored"
assert not folded(.001, inverted=False), "a tiny triangle facing outwards is normal skin"
assert not folded(.02, inverted=True), "a large wrong-facing triangle is a real problem"

path, _ = source("ev0128", "male")
bpy.ops.wm.open_mainfile(filepath=str(path))
scene = bpy.context.scene
scene.frame_set(1)
rig = next(o for o in scene.objects if o.type == "ARMATURE")
assert not contact_checks.inspect_arms(scene, rig)["blockingArmDefect"], "the saved lift should pass"

regions = contact_checks.arm_regions


def pushed(*args):
    """The same pose with the left forearm and hand moved inside the chest."""
    points, faces, weights, seam = regions(*args)
    points = [p.copy() for p in points]
    arm = [i for i in range(len(points)) if weights["hand.L"][i] + weights["forearm.L"][i] > .5]
    chest = rig.pose.bones["spine"].tail * .75 + rig.pose.bones["spine"].head * .25
    shift = chest - sum((points[i] for i in arm), Vector()) / len(arm)
    for i in arm:
        points[i] += shift
    return points, faces, weights, seam


contact_checks.arm_regions = pushed
assert contact_checks.inspect_arms(scene, rig)["blockingArmDefect"], "an arm inside the chest must fail"
print("Contact check: ok")
