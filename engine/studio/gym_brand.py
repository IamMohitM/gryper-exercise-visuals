import math
from pathlib import Path

import bpy

from engine.brand import CONFIG
from equipment_brand import _linear
ASSETS = Path(__file__).resolve().parent / "assets"
# Viewer (three.js, Y up) [x, y, z, yaw, width] -> Blender location (x, -z, y), facing the room.
SIGNS = ((0.5, 2.68, -5.48, 0.0, 2.6), (2.8, 2.45, 5.48, math.pi, 2.4),
         (4.98, 2.3, 0.2, -math.pi / 2, 2.4), (-5.58, 2.98, 0.0, math.pi / 2, 2.2))
GLOW = CONFIG.get("glowLinear", _linear(CONFIG["colors"]["dark"]["accent"]))
CULL_RADIUS = 1.7


def _logo_material(theme, opacity=1.0, glow=False):
    name = f"gym.logo.{theme}.{'glow' if glow else 'flat'}.{opacity:.2f}"
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(CONFIG["logos"][theme]), check_existing=True)
    tex.interpolation = "Cubic"
    mix = nt.nodes.new("ShaderNodeMixShader")
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    alpha = nt.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    alpha.inputs[1].default_value = opacity
    nt.links.new(tex.outputs["Alpha"], alpha.inputs[0])
    if glow:
        surf = nt.nodes.new("ShaderNodeEmission")
        surf.inputs["Strength"].default_value = 3.2
    else:
        surf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        surf.inputs["Roughness"].default_value = 0.6
    nt.links.new(tex.outputs["Color"], surf.inputs[0])
    nt.links.new(alpha.outputs[0], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(surf.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED" if opacity < 1.0 else "DITHERED"
    return mat


def _plane(col, name, size_xy, loc, rot, mat):
    mesh = bpy.data.meshes.new(name)
    w, h = size_xy[0] / 2, size_xy[1] / 2
    mesh.from_pydata([(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new()
    for loop, co in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = co
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location, obj.rotation_euler = loc, rot
    obj.visible_shadow = False
    col.objects.link(obj)
    return obj


def _glow_light(col, name, loc, yaw, width):
    """Soft iris light washing the wall behind a dark-gym sign (the viewer's additive halo)."""
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.size, data.size_y = "RECTANGLE", width * 1.1, width * 0.3
    data.energy, data.color = 60.0, GLOW[:3]
    data.use_shadow = False
    obj = bpy.data.objects.new(name, data)
    nx, ny = math.sin(yaw), -math.cos(yaw)
    obj.location = (loc[0] + nx * 0.35, loc[1] + ny * 0.35, loc[2])
    obj.rotation_euler = (math.pi / 2, 0.0, yaw + math.pi)  # area light shines toward the wall
    col.objects.link(obj)
    return obj


def add_branding(col, theme):
    for i, (x, y, z, yaw, w) in enumerate(SIGNS if CONFIG["show"]["walls"] else ()):
        loc = (x, -z, y)
        _plane(col, f"Brand_Sign_{i}", (w, w / 4), loc, (math.pi / 2, 0.0, yaw),
               _logo_material(theme, glow=theme == "dark"))
        if theme == "dark":
            _glow_light(col, f"Brand_SignGlow_{i}", loc, yaw, w)
    if not CONFIG["show"]["floor"]:
        return
    floor = _plane(col, "Brand_FloorWordmark", (1.5, 0.375), (0.55, -0.98, 0.004), (0.0, 0.0, 0.6),
                   _logo_material(theme, opacity=0.32 if theme == "dark" else 0.22))
    floor.visible_shadow = False
    return len(SIGNS) + 1


def add_equipment(col):
    """Import the viewer's extra equipment; returns the top-level item empties."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ASSETS / "gym-equipment.glb"))
    new = [o for o in bpy.data.objects if o not in before]
    for obj in new:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
    return [o for o in new if o.name.startswith("Equip_")]


def _blocks_view(item, cam, forward, half_fov, subject_dist):
    """True if any part of the item sits in front of the athlete inside the camera's view cone."""
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for o in [item, *item.children_recursive] if o.type == "MESH"
           for c in o.bound_box]
    for p in pts:
        d = p - cam
        along = d.dot(forward)
        if 0.05 < along < subject_dist - 0.6:
            side = (d - forward * along).length
            if side < along * math.tan(half_fov) + 0.15:
                return True
    return False


def cull_near_camera(items, camera, radius=CULL_RADIUS, target=None):
    """Hide equipment the camera stands close to (the viewer's rule) and, for renders, any item
    between the camera and the athlete inside the field of view."""
    from mathutils import Vector
    bpy.context.view_layer.update()  # the camera was just moved
    cam = camera.matrix_world.translation
    forward = (camera.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()
    half_fov = max(camera.data.angle_x, camera.data.angle_y) / 2
    subject_dist = (Vector(target) - cam).length if target is not None else 4.0
    hidden = 0
    for item in items:
        loc = item.matrix_world.translation
        hide = (math.hypot(loc.x - cam.x, loc.y - cam.y) <= radius
                or _blocks_view(item, cam, forward, half_fov, subject_dist))
        for obj in [item, *item.children_recursive]:
            obj.hide_render = hide
        hidden += hide
    return hidden
