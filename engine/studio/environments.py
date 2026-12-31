import math

import bpy
from mathutils import Vector

ENV_COLLECTION = "EV_Environment"


def _clear_env_collection(scene):
    col = bpy.data.collections.get(ENV_COLLECTION)
    if col is not None:
        for obj in list(col.objects):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)
        bpy.data.collections.remove(col)
    col = bpy.data.collections.new(ENV_COLLECTION)
    scene.collection.children.link(col)
    return col


def _link(col, obj):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def _make_box(col, name, size, location, mat, bevel=0.0, wall_normal=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0.0:
        bv = obj.modifiers.new("Bevel", "BEVEL")
        bv.width = bevel
        bv.segments = 2
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if wall_normal is not None:
        obj["env_wall_normal"] = list(wall_normal)
    return _link(col, obj)


def _aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------------------
# Procedural architectural materials (Blender 5.2 compatible)
# ---------------------------------------------------------------------------


def _mat_emissive(name, color=(1.0, 0.93, 0.82, 1.0), strength=6.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Camera & wall culling
# ---------------------------------------------------------------------------


def _disable_legacy_studio(scene):
    """Hide old invisible shadow-catcher floor, legacy lights, and pale-studio AlphaOver compositor."""
    for name in ("StudioFloor", "Plane"):
        obj = scene.objects.get(name)
        if obj is not None:
            obj.hide_render = True
            obj.hide_viewport = True
    for obj in list(scene.objects):
        if obj.type == "LIGHT" and obj.name in ("Key", "Fill", "Rim"):
            obj.hide_render = True
            obj.hide_viewport = True

    scene.render.film_transparent = False
    tree = scene.compositing_node_group
    if tree is not None:
        render = next((n for n in tree.nodes if n.type == "R_LAYERS"), None)
        out = next((n for n in tree.nodes if n.type == "GROUP_OUTPUT"), None)
        if render is not None and out is not None:
            for link in list(tree.links):
                if link.to_node == out:
                    tree.links.remove(link)
            tree.links.new(render.outputs["Image"], out.inputs["Image"])


def set_telephoto_camera(scene, cam_spec, lens_mm=80.0, fstop=2.8, zoom_mult=1.0):
    """Convert an ortho camera spec into an equivalent 80 mm telephoto perspective camera with gentle DoF."""
    cam = scene.camera
    if cam is None:
        bpy.ops.object.camera_add()
        cam = bpy.context.object
        scene.camera = cam

    target = Vector(cam_spec["target"])
    raw_pos = Vector(cam_spec["position"])
    direction = (raw_pos - target).normalized()
    ortho_scale = float(cam_spec["orthoScale"]) * zoom_mult

    # Sensor is 36 mm square; exact framing equivalence at target plane:
    dist = max(4.2, ortho_scale * (lens_mm / 36.0))
    pos = target + direction * dist

    cam.location = pos
    cam.data.type = "PERSP"
    cam.data.lens = lens_mm
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.1
    cam.data.clip_end = 100.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = dist
    cam.data.dof.aperture_fstop = fstop
    _aim(cam, target)

    # Cull any room wall standing between camera and origin so 360° angles stay unobstructed
    cam_xy = Vector((pos.x, pos.y, 0.0))
    if cam_xy.length > 1e-4:
        cam_dir_xy = cam_xy.normalized()
        col = bpy.data.collections.get(ENV_COLLECTION)
        if col is not None:
            for obj in col.objects:
                if "env_wall_normal" in obj:
                    wn = Vector(obj["env_wall_normal"])
                    cull = wn.dot(cam_dir_xy) < -0.25
                    obj.hide_render = cull
                    obj.hide_viewport = cull
    return cam


REAR_TURN_DEG = 30.0  # shows the back and still shows how far the arms travel


def compute_angle_cameras(checks):
    """Front diagonal (the saved camera), front, side, rear and rear diagonal cameras."""
    hero = dict(checks["camera"])
    target = Vector(hero["target"])
    pos0 = Vector(hero["position"])
    delta = pos0 - target
    side = dict(checks["sideCamera"]) if checks.get("sideCamera") else {
        "position": [4.6, target.y, target.z + 0.10],
        "target": list(target),
        "orthoScale": hero["orthoScale"],
    }
    reach, turn = math.hypot(delta.x, delta.y), math.radians(REAR_TURN_DEG)
    return {
        "diag": hero,
        "rear-diag": {**hero, "position": [target.x + reach * math.sin(turn), target.y + reach * math.cos(turn), pos0.z]},
        "front": {**hero, "position": [target.x, target.y - math.hypot(delta.x, delta.y), pos0.z]},
        "rear": {**hero, "position": [target.x, target.y + math.hypot(delta.x, delta.y), pos0.z]},
        "side": side,
    }
