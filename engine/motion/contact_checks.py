"""Advisory hand, arm and leg surface checks on evaluated, opaque Blender geometry."""
import math

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def region_geometry(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.calc_loop_triangles()
    group_names = {group.index: group.name for group in obj.vertex_groups}
    vertices = [obj.matrix_world@vertex.co for vertex in mesh.vertices]
    regions = {"hands": [], "thighs": [], "lowerBody": []}
    for vertex in mesh.vertices:
        hand = thigh = lower = 0.0
        for group in vertex.groups:
            name = group_names[group.group]
            if name.startswith(("hand.", "finger")):
                hand += group.weight
            if name.startswith("thigh."):
                thigh += group.weight
            if name.startswith(("thigh.", "shin.", "foot.", "pelvis")):
                lower += group.weight
        regions["hands"].append(hand)
        regions["thighs"].append(thigh)
        regions["lowerBody"].append(lower)
    faces = {name: [tuple(triangle.vertices) for triangle in mesh.loop_triangles
                    if sum(weights[index] for index in triangle.vertices)/3 > .55]
             for name, weights in regions.items()}
    faces["all"] = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
    evaluated.to_mesh_clear()
    return vertices, faces, regions


def inspect_hand_thigh(scene, rig):
    """Surface intersections are blocking diagnostics, never form approval."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body = bpy.data.objects["body.surface.continuous-candidate"]
    positions, faces, weights = region_geometry(body, depsgraph)
    hand_faces, thigh_faces = faces["hands"], faces["thighs"]
    if not hand_faces or not thigh_faces:
        raise ValueError("Required surface regions are missing; cannot check contacts")
    hand_tree = BVHTree.FromPolygons(positions, hand_faces, all_triangles=True)
    thigh_tree = BVHTree.FromPolygons(positions, thigh_faces, all_triangles=True)
    skin_pairs = hand_tree.overlap(thigh_tree)
    lower_tree = BVHTree.FromPolygons(positions, faces["lowerBody"], all_triangles=True)
    lower_pairs = hand_tree.overlap(lower_tree)
    cloth = bpy.data.objects.get("clothing.shorts.fitted")
    cloth_pairs = []
    if cloth:
        cloth_positions, cloth_faces, _ = region_geometry(cloth, depsgraph)
        if cloth_faces["all"]:
            cloth_tree = BVHTree.FromPolygons(cloth_positions, cloth_faces["all"], all_triangles=True)
            cloth_pairs = hand_tree.overlap(cloth_tree)
    nearest = []
    for index, weight in enumerate(weights["hands"]):
        if weight < .9:
            continue
        location, normal, triangle, distance = thigh_tree.find_nearest(positions[index])
        if location is not None:
            signed = (positions[index]-location).dot(normal)
            nearest.append((signed, distance))
    head_fronts = {}
    for name in ["head", "spine"]:
        bone = rig.pose.bones[name]
        transform = bone.matrix@bone.bone.matrix_local.inverted()
        head_fronts[name] = (transform.to_3x3()@Vector((0, -1, 0))).normalized()
    signed_minimum = min(value[0] for value in nearest)
    surface_defect = bool(lower_pairs or cloth_pairs)
    penetration_defect = signed_minimum < -.001
    return {"frame": scene.frame_current, "advisoryOnly": True,
            "algorithm": "evaluated-hand-lower-body-surfaces-v1",
            "handSkinThighIntersectionPairs": len(skin_pairs),
            "handShortsThighIntersectionPairs": len(cloth_pairs),
            "handLowerBodyIntersectionPairs": len(lower_pairs),
            "minimumNearestSignedThighMetres": signed_minimum,
            "minimumHandThighDistanceMetres": min(value[1] for value in nearest),
            "headTorsoFacingDifferenceDegrees": math.degrees(head_fronts["head"].angle(head_fronts["spine"])),
            "blockingSurfaceIntersection": surface_defect,
            "blockingSignedPenetration": penetration_defect,
            "blockingContactDefect": surface_defect or penetration_defect,
            "limitations": "Weighted surface patches and triangle intersections; no biomechanical approval or complete collision certification"}


ARM_SEAM_RADIUS_METRES = .11
# Skin-on-skin/cloth compression allowance. Deeper penetration is a pass-through defect.
ARM_CONTACT_TOLERANCE_METRES = .005


def arm_regions(obj, depsgraph, shoulders):
    """Per-side arm parts and body targets; excludes only the shoulder seam."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    mesh.calc_loop_triangles()
    names = {group.index: group.name for group in obj.vertex_groups}
    vertices = [obj.matrix_world@vertex.co for vertex in mesh.vertices]
    parts = {"upperArm": ("upper_arm.",), "forearm": ("forearm.", "forearm_twist."),
             "hand": ("hand.", "finger")}
    keys = [f"{part}.{side}" for part in parts for side in "LR"]+["trunk", "lowerBody"]
    weights = {key: [0.0]*len(vertices) for key in keys}
    for vertex in mesh.vertices:
        for group in vertex.groups:
            name = names[group.group]
            for part, prefixes in parts.items():
                if name.startswith(prefixes) and name[-2:] in {".L", ".R"}:
                    weights[f"{part}.{name[-1]}"][vertex.index] += group.weight
            if name in {"spine", "head"} or name.startswith(("clavicle.", "shoulder01.")):
                weights["trunk"][vertex.index] += group.weight
            if name.startswith(("thigh.", "shin.", "foot.", "pelvis")):
                weights["lowerBody"][vertex.index] += group.weight
    near_seam = [min((point-shoulder).length for shoulder in shoulders) < ARM_SEAM_RADIUS_METRES
                 for point in vertices]
    faces = {}
    for key, values in weights.items():
        faces[key] = [tuple(t.vertices) for t in mesh.loop_triangles
                      if sum(values[i] for i in t.vertices)/3 > .55
                      and not any(near_seam[i] for i in t.vertices)]
    evaluated.to_mesh_clear()
    return vertices, faces, weights, near_seam


def disjoint_pairs(tree_a, faces_a, tree_b, faces_b):
    """Triangle intersections that do not merely share a mesh vertex."""
    return [(a, b) for a, b in tree_a.overlap(tree_b) if not set(faces_a[a]) & set(faces_b[b])]


def is_folded_sliver(tree, positions, faces, index, largest=2e-6, radius=.012):
    """True for a tiny triangle (under 2 mm2) that faces against the skin around it.

    A few such folds sit at the male nipple. As the nearest face they make an arm well in front of
    the chest read as centimetres inside it. Used for the depth sign only, never for intersections.
    """
    def cross(face):
        a, b, c = (positions[i] for i in face)
        return (b-a).cross(c-a)

    own = cross(faces[index])
    if own.length/2 > largest:
        return False
    centre = sum((positions[i] for i in faces[index]), Vector())/3
    around = sum((cross(faces[hit[2]]) for hit in tree.find_nearest_range(centre, radius)), Vector())
    return own.dot(around) < 0


def inspect_arms(scene, rig):
    """Upper arms, forearms and hands vs trunk, pelvis/legs, shorts and the other arm."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body = bpy.data.objects["body.surface.continuous-candidate"]
    shoulders = [rig.matrix_world@rig.pose.bones[f"upper_arm.{s}"].head for s in "LR"]
    positions, faces, weights, seam = arm_regions(body, depsgraph, shoulders)
    trees = {key: BVHTree.FromPolygons(positions, value, all_triangles=True)
             for key, value in faces.items() if value}
    # Signed depth uses the joined trunk+lower-body surface: either patch alone is open
    # (e.g. the hinged groin fold faces downward) and can flip the sign.
    torso_faces, folds = faces["trunk"]+faces["lowerBody"], {}
    torso = BVHTree.FromPolygons(positions, torso_faces, all_triangles=True)
    for key in ["upperArm.L", "forearm.L", "hand.L", "trunk", "lowerBody"]:
        if key not in trees:
            raise ValueError(f"Arm contact region {key} is missing; cannot check arms")
    cloth = bpy.data.objects.get("clothing.shorts.fitted")
    cloth_tree = None
    if cloth:
        cloth_positions, cloth_faces, _ = region_geometry(cloth, depsgraph)
        cloth_tree = BVHTree.FromPolygons(cloth_positions, cloth_faces["all"], all_triangles=True)
    # A folded triangle can point inward at the chest. Before trusting a
    # negative distance, exclude points provably outside both patches. No
    # triangle can extend beyond the extrema of its vertices. Keep all BVH
    # intersection checks, including hands against the shorts and legs.
    front_y = min(positions[i].y for face in faces["trunk"] for i in face)
    top_z = max(positions[i].z for face in faces["lowerBody"] for i in face)
    pairs, penetration = {}, {}
    for side in "LR":
        other = "R" if side == "L" else "L"
        for part in ["upperArm", "forearm", "hand"]:
            key = f"{part}.{side}"
            for target in ["trunk", "lowerBody"]:
                if part == "hand" and target == "lowerBody":
                    continue  # retained in the dedicated hand/lower-body check above
                pairs[f"{key}~{target}"] = len(disjoint_pairs(trees[key], faces[key],
                                                              trees[target], faces[target]))
            if cloth_tree and part != "hand":
                pairs[f"{key}~shorts"] = len(trees[key].overlap(cloth_tree))
            if side == "L":
                for other_part in ["upperArm", "forearm", "hand"]:
                    pairs[f"{key}~{other_part}.{other}"] = len(disjoint_pairs(
                        trees[key], faces[key], trees[f"{other_part}.{other}"],
                        faces[f"{other_part}.{other}"]))
            deepest = 0.0
            for index, weight in enumerate(weights[key]):
                if weight < .9 or seam[index]:
                    continue
                if positions[index].y < front_y and positions[index].z > top_z:
                    continue
                location, normal, face, distance = torso.find_nearest(positions[index])
                if location is None or distance < 1e-9:
                    continue
                # Only trust the sign where the offset is along the face normal; nearest
                # points on an open boundary (neck, shoulder seam) give oblique offsets.
                offset = positions[index]-location
                depth = offset.dot(normal)
                if abs(offset.normalized().dot(normal)) > .9 and depth < deepest:
                    if face not in folds:
                        folds[face] = is_folded_sliver(torso, positions, torso_faces, face)
                    if not folds[face]:
                        deepest = depth
            penetration[key] = deepest
    for object_name, label in [('Kettlebell body', 'kettlebell'), ('Kettlebell handle', 'handle')]:
        bell = bpy.data.objects.get(object_name)
        if bell is None:
            continue
        # The bell body must clear the legs, trunk, arms and shorts; hands hold only the handle.
        mesh = bell.evaluated_get(depsgraph).to_mesh()
        bell_tree = BVHTree.FromPolygons([bell.matrix_world@v.co for v in mesh.vertices],
                                         [tuple(f.vertices) for f in mesh.polygons])
        bell.evaluated_get(depsgraph).to_mesh_clear()
        for key in ["trunk", "lowerBody", "upperArm.L", "upperArm.R", "forearm.L", "forearm.R"]:
            pairs[f"{label}~{key}"] = len(bell_tree.overlap(trees[key]))
        if cloth_tree:
            pairs[f"{label}~shorts"] = len(bell_tree.overlap(cloth_tree))
    soft, intersecting = {}, {}
    for name, count in pairs.items():
        part, target = name.split("~")
        if not count:
            continue
        if (target in {"trunk", "lowerBody", "shorts"} and part in penetration
                and penetration[part] >= -ARM_CONTACT_TOLERANCE_METRES):
            soft[name] = count
        else:
            intersecting[name] = count
    deep = {name: value for name, value in penetration.items() if value < -ARM_CONTACT_TOLERANCE_METRES}
    return {"frame": scene.frame_current, "advisoryOnly": True,
            "algorithm": "evaluated-full-arm-surfaces-v1",
            "shoulderSeamExclusionRadiusMetres": ARM_SEAM_RADIUS_METRES,
            "contactToleranceMetres": ARM_CONTACT_TOLERANCE_METRES,
            "armIntersectionPairs": pairs, "minimumSignedArmDepthMetres": penetration,
            "softContactPairs": soft, "blockingIntersectionPairs": intersecting,
            "blockingArmIntersection": bool(intersecting),
            "blockingArmPenetration": bool(deep),
            "blockingArmDefect": bool(intersecting or deep),
            "limitations": ("Weighted surface patches; a 0.11 m shoulder seam is excluded as anatomical "
                            "attachment. Arm-on-body overlap within 5 mm skin depth is reported as soft "
                            "contact, not blocked. Discrete frames only; no biomechanical approval")}


HANDLE_CONTACT_BAND_METRES = .003


def inspect_handle(scene, rig):
    """Evaluated hand/finger skin against the kettlebell handle: wrap contact and penetration."""
    handle = bpy.data.objects.get("Kettlebell handle")
    if handle is None:
        return None
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = handle.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    tree = BVHTree.FromPolygons([handle.matrix_world@v.co for v in mesh.vertices],
                                [tuple(p.vertices) for p in mesh.polygons])
    evaluated.to_mesh_clear()
    body = bpy.data.objects["body.surface.continuous-candidate"]
    body_eval = body.evaluated_get(depsgraph)
    skin = body_eval.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    names = {group.index: group.name for group in body.vertex_groups}
    report = {}
    for side in "LR":
        deepest, contact, fingertip = 0.0, 0, 0
        for vertex in skin.vertices:
            weight = sum(g.weight for g in vertex.groups
                         if names[g.group].startswith(("hand.", "finger")) and names[g.group].endswith(side))
            if weight < .5:
                continue
            point = body.matrix_world@vertex.co
            location, normal, _, distance = tree.find_nearest(point)
            if location is None or distance > .05:
                continue
            signed = (point-location).dot(normal)
            deepest = min(deepest, signed)
            if abs(signed) < HANDLE_CONTACT_BAND_METRES:
                contact += 1
                if any(names[g.group].endswith(f"-3.{side}") and g.weight > .5 for g in vertex.groups):
                    fingertip += 1
        report[side] = {"minimumSignedDepthMetres": deepest, "contactVertices": contact,
                        "distalPhalanxContactVertices": fingertip}
    body_eval.to_mesh_clear()
    deep = any(r["minimumSignedDepthMetres"] < -ARM_CONTACT_TOLERANCE_METRES for r in report.values())
    unwrapped = any(r["distalPhalanxContactVertices"] == 0 for r in report.values())
    return {"algorithm": "evaluated-hand-handle-v1", "contactBandMetres": HANDLE_CONTACT_BAND_METRES,
            "penetrationToleranceMetres": ARM_CONTACT_TOLERANCE_METRES, "hands": report,
            "blockingHandlePenetration": deep, "advisoryNoDistalWrap": unwrapped,
            "limitations": "Nearest-surface depth of weighted hand skin on discrete frames; "
                           "geometric wrap only, not grip-force or anatomical validation"}


def inspect_contacts(scene, rig):
    """Existing hand/lower-body checks plus full-arm and handle checks; any defect blocks."""
    result = inspect_hand_thigh(scene, rig)
    arms = inspect_arms(scene, rig)
    result["arms"] = arms
    handle = inspect_handle(scene, rig)
    if handle is not None:
        result["handle"] = handle
    result["blockingHandContactDefect"] = result["blockingContactDefect"]
    result["blockingContactDefect"] = (result["blockingContactDefect"] or arms["blockingArmDefect"]
                                       or bool(handle and handle["blockingHandlePenetration"]))
    return result
