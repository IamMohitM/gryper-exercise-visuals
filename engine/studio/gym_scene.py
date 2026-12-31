import math

import bpy
from mathutils import Vector

from environments import (_aim, _clear_env_collection, _disable_legacy_studio, _link,
                          _make_box, _mat_emissive)
from gym_brand import add_branding, add_equipment
from gym_props import dress_gym

ROOM = {"north": 5.5, "south": -5.5, "west": -5.6, "east": 5.0, "height": 3.45}


def _mat_speckled_rubber(name="gym.rubber_floor", base=(0.030, 0.031, 0.034, 1.0), fleck_col=(0.20, 0.20, 0.21, 1.0)):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.78
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    tex = nt.nodes.new("ShaderNodeTexCoord")
    fleck = nt.nodes.new("ShaderNodeTexNoise")
    fleck.inputs["Scale"].default_value = 420.0
    fleck.inputs["Detail"].default_value = 2.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.58
    ramp.color_ramp.elements[0].color = base
    ramp.color_ramp.elements[1].position = 0.66
    ramp.color_ramp.elements[1].color = fleck_col
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(tex.outputs["Object"], fleck.inputs["Vector"])
    nt.links.new(fleck.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(fleck.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _mat_matte(name, color, rough=0.85):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    return mat


def _mat_backlit_room(name="gym.glass_room"):
    """Warm lit room seen through glass: vertical gradient emission, brighter frosted band."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.20, 0.17, 0.13, 1.0)
    els[1].position, els[1].color = 1.0, (0.42, 0.37, 0.30, 1.0)
    for pos, col in ((0.37, (0.27, 0.23, 0.18, 1.0)), (0.38, (0.70, 0.70, 0.70, 1.0)),
                     (0.52, (0.66, 0.66, 0.67, 1.0)), (0.53, (0.30, 0.26, 0.21, 1.0))):
        e = els.new(pos)
        e.color = col
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _hex_ceiling(col, z, radius=0.58, bar_w=0.038, bar_h=0.03, strength=7.0):
    """Honeycomb LED grid as one mesh; does not cast shadows."""
    verts, faces = [], []
    sq3 = math.sqrt(3.0)
    centres = []
    for ci in range(-12, 12):
        for ri in range(-10, 10):
            cx = 1.5 * radius * ci - 0.6
            cy = sq3 * radius * (ri + 0.5 * (ci % 2))
            ex, ey = (cx + 0.6) / 5.6, cy / 4.9
            wobble = 0.12 * math.sin(ci * 1.7 + ri * 2.3)
            if ex * ex + ey * ey <= 1.0 + wobble:
                centres.append((cx, cy))
    for cx, cy in centres:
        corners = [(cx + radius * math.cos(math.radians(60 * k)), cy + radius * math.sin(math.radians(60 * k)))
                   for k in range(6)]
        for k in range(6):
            p0, p1 = Vector((*corners[k], 0.0)), Vector((*corners[(k + 1) % 6], 0.0))
            d = (p1 - p0).normalized()
            nrm = Vector((-d.y, d.x, 0.0)) * (bar_w * 0.5)
            base = len(verts)
            for zz in (z, z + bar_h):
                for p in (p0 - nrm, p0 + nrm, p1 + nrm, p1 - nrm):
                    verts.append((p.x, p.y, zz))
            faces += [(base, base + 1, base + 2, base + 3), (base + 4, base + 7, base + 6, base + 5),
                      (base, base + 4, base + 5, base + 1), (base + 1, base + 5, base + 6, base + 2),
                      (base + 2, base + 6, base + 7, base + 3), (base + 3, base + 7, base + 4, base)]
    mesh = bpy.data.meshes.new("HexGym_LEDGrid")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(_mat_emissive("gym.hex_led", (0.92, 0.96, 1.0, 1.0), strength))
    obj = bpy.data.objects.new("HexGym_LEDGrid", mesh)
    col.objects.link(obj)
    obj.visible_shadow = False
    return obj, len(centres)


def _glass_partition(col, name, axis, coord, normal, span, mats):
    """Recessed back-lit room behind black-framed glass on one wall."""
    a, b = span
    width, mid = b - a, (a + b) * 0.5
    z0, z1 = 0.05, 2.55
    depth = 0.02
    if axis == "Y":
        loc = (mid, coord + normal[1] * depth, (z0 + z1) * 0.5)
        size = (width, 0.01, z1 - z0)
    else:
        loc = (coord + normal[0] * depth, mid, (z0 + z1) * 0.5)
        size = (0.01, width, z1 - z0)
    _make_box(col, f"{name}_Room", size, loc, mats["room"], wall_normal=normal)
    n_panes = max(2, round(width / 1.05))
    for i in range(n_panes + 1):
        t = a + width * i / n_panes
        fl = (t, coord + normal[1] * 0.04, 1.30) if axis == "Y" else (coord + normal[0] * 0.04, t, 1.30)
        fs = (0.05, 0.05, 2.55) if axis == "Y" else (0.05, 0.05, 2.55)
        _make_box(col, f"{name}_Mullion_{i}", fs, fl, mats["frame"], wall_normal=normal)
    for zz in (z0, z1):
        hl = (mid, coord + normal[1] * 0.04, zz) if axis == "Y" else (coord + normal[0] * 0.04, mid, zz)
        hs = (width + 0.05, 0.05, 0.06) if axis == "Y" else (0.05, width + 0.05, 0.06)
        _make_box(col, f"{name}_Rail_{zz:.2f}", hs, hl, mats["frame"], wall_normal=normal)


def _add_light(col, name, ltype, loc, target, energy, color, size=0.5, spot_deg=None, blend=0.4,
               size_y=None, shape=None):
    bpy.ops.object.light_add(type=ltype, location=loc)
    lt = _link(col, bpy.context.object)
    lt.name = name
    lt.data.energy = energy
    lt.data.color = color
    if ltype == "AREA":
        lt.data.shape = shape or "DISK"
        lt.data.size = size
        if size_y is not None:
            lt.data.size_y = size_y
    else:
        lt.data.shadow_soft_size = size
    if ltype == "SPOT":
        lt.data.spot_size = math.radians(spot_deg)
        lt.data.spot_blend = blend
    _aim(lt, target)
    return lt


PALETTES = {
    "dark": {"wall": (0.022, 0.023, 0.025, 1.0), "ceiling": (0.022, 0.023, 0.025, 1.0),
             "floor": ((0.030, 0.031, 0.034, 1.0), (0.20, 0.20, 0.21, 1.0)), "hex": 7.0,
             "spot": 2100.0, "rim": 520.0, "glow": 520.0, "face": 55.0, "world": ((0.02, 0.022, 0.026, 1.0), 0.05),
             "look": "AgX - Punchy", "exposure": 0.15},
    "light": {"wall": (0.62, 0.60, 0.57, 1.0), "ceiling": (0.50, 0.50, 0.49, 1.0),
              "floor": ((0.36, 0.36, 0.37, 1.0), (0.10, 0.10, 0.11, 1.0)), "hex": 3.5,
              "spot": 1500.0, "rim": 380.0, "glow": 1150.0, "face": 120.0, "world": ((0.75, 0.76, 0.78, 1.0), 0.35),
              "look": "AgX - Base Contrast", "exposure": -0.05},
}


def build_hex_gym(scene, spot_target=(0.0, 0.0, 0.9), haze=True, palette="dark"):
    _disable_legacy_studio(scene)
    col = _clear_env_collection(scene)
    r = ROOM
    pal = PALETTES[palette]
    mats = {
        "wall": _mat_matte(f"gym.wall.{palette}", pal["wall"], 0.80),
        "frame": _mat_matte("gym.frame", (0.006, 0.006, 0.007, 1.0), 0.45),
        "room": _mat_backlit_room(),
    }
    floor = _mat_speckled_rubber(f"gym.rubber_floor.{palette}", *pal["floor"])
    _make_box(col, "HexGym_Floor", (24.0, 24.0, 0.04), (0.0, 0.0, -0.02), floor)
    _make_box(col, "HexGym_Ceiling", (24.0, 24.0, 0.05), (0.0, 0.0, r["height"] + 0.025),
              _mat_matte(f"gym.ceiling.{palette}", pal["ceiling"], 0.85))
    h = r["height"]
    walls = (("North", "Y", r["north"], (0.0, -1.0, 0.0)), ("South", "Y", r["south"], (0.0, 1.0, 0.0)),
             ("West", "X", r["west"], (1.0, 0.0, 0.0)), ("East", "X", r["east"], (-1.0, 0.0, 0.0)))
    for wname, axis, coord, normal in walls:
        if axis == "Y":
            loc, size = (0.0, coord - normal[1] * 0.08, h * 0.5), (24.0, 0.16, h)
        else:
            loc, size = (coord - normal[0] * 0.08, 0.0, h * 0.5), (0.16, 24.0, h)
        _make_box(col, f"HexGym_Wall_{wname}", size, loc, mats["wall"], wall_normal=normal)
    _glass_partition(col, "HexGym_GlassN1", "Y", r["north"], (0, -1, 0), (-6.6, -3.9), mats)
    _glass_partition(col, "HexGym_GlassN2", "Y", r["north"], (0, -1, 0), (-3.4, -0.9), mats)
    _glass_partition(col, "HexGym_GlassS1", "Y", r["south"], (0, 1, 0), (-6.6, -3.9), mats)
    _glass_partition(col, "HexGym_GlassS2", "Y", r["south"], (0, 1, 0), (-3.4, -0.9), mats)
    _glass_partition(col, "HexGym_GlassW", "X", r["west"], (1, 0, 0), (-2.4, 2.4), mats)
    grid, cells = _hex_ceiling(col, h - 0.30, strength=pal["hex"])
    dress_gym(col, r)
    equipment = add_equipment(col)
    add_branding(col, "dark" if palette == "dark" else "light")

    # The spotlight: soft-edged overhead cone pooling on the mannequin and floor.
    tgt = Vector(spot_target)
    _add_light(col, "HexGym_Spot", "SPOT", (0.45, -0.65, h - 0.08), tgt, pal["spot"], (1.0, 0.95, 0.88),
               size=0.22, spot_deg=36.0, blend=0.75)
    _add_light(col, "HexGym_SpotRim", "SPOT", (-1.6, 2.2, h - 0.15), tgt + Vector((0, 0, 0.35)), pal["rim"],
               (0.86, 0.92, 1.0), size=0.25, spot_deg=38.0, blend=0.5)
    # Low ambient from the LED grid so equipment silhouettes read without stealing focus.
    _add_light(col, "HexGym_GridGlow", "AREA", (-1.0, 0.0, h - 0.45), (-1.0, 0.0, 0.0), pal["glow"],
               (0.90, 0.95, 1.0), size=9.0, size_y=8.5, shape="RECTANGLE")
    _add_light(col, "HexGym_FaceFill", "AREA", (2.6, -3.0, 1.6), tgt + Vector((0, 0, 0.4)), pal["face"],
               (0.88, 0.93, 1.0), size=2.0)

    world = scene.world or bpy.data.worlds.new("HexGymWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value, bg.inputs[1].default_value = pal["world"]
    if haze:
        vol = _make_box(col, "HexGym_Haze", (12.0, 12.0, h - 0.05), (-0.3, 0.0, h * 0.5), mats["wall"])
        vol.data.materials.clear()
        vm = bpy.data.materials.get("gym.haze") or bpy.data.materials.new("gym.haze")
        vm.use_nodes = True
        vm.node_tree.nodes.clear()
        pv = vm.node_tree.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 0.012
        o = vm.node_tree.nodes.new("ShaderNodeOutputMaterial")
        vm.node_tree.links.new(pv.outputs["Volume"], o.inputs["Volume"])
        vol.data.materials.append(vm)
        for lt in col.objects:
            if lt.type == "LIGHT" and lt.data.type != "SPOT":
                lt.data.volume_factor = 0.0
        scene.eevee.volumetric_end = 16.0
        scene.eevee.volumetric_tile_size = "4"
        scene.eevee.volumetric_samples = 64
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = pal["look"]
    scene.view_settings.exposure = pal["exposure"]
    return {"collection": col, "hexCells": cells, "equipment": equipment}


def apply_gym_environment(scene, preset, size=720, samples=48, spot_target=(0.0, 0.0, 0.9), haze=True):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.use_motion_blur = False
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.eevee.taa_render_samples = samples
    scene.eevee.use_raytracing = False
    scene.eevee.use_shadows = True
    scene.eevee.shadow_resolution_scale = 2.0
    scene.eevee.shadow_ray_count = 3
    scene.eevee.shadow_step_count = 12
    if preset == "hex_gym":
        return build_hex_gym(scene, spot_target, haze=haze)
    if preset == "light_gym":
        return build_hex_gym(scene, spot_target, haze=False, palette="light")
    raise ValueError(preset)
