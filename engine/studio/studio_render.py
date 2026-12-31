"""Set up the camera, base lighting and muscle masks in editable sources."""
from pathlib import Path

import bpy
from mathutils import Vector

from mannequin import material


def aim_object(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def set_camera(scene, camera_spec):
    cam = scene.camera
    if cam is None:
        bpy.ops.object.camera_add(location=camera_spec["position"])
        cam = bpy.context.object
        scene.camera = cam
    cam.location = Vector(camera_spec["position"])
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = camera_spec["orthoScale"]
    cam.data.lens = 55
    aim_object(cam, camera_spec["target"])
    return cam


def _apply_body_ao(scene):
    """Add subtle sculptural ambient occlusion to the silver mannequin body in EEVEE."""
    body = scene.objects.get("body.surface.continuous-candidate")
    if body is None or not body.data.materials:
        return
    tree = body.data.materials[0].node_tree
    if any(n.label == "EV_STUDIO_AO" for n in tree.nodes):
        return
    bsdf = tree.nodes.get("Principled BSDF")
    if bsdf is None or bsdf.inputs["Base Color"].is_linked:
        return
    base = tuple(bsdf.inputs["Base Color"].default_value)
    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.label = "EV_STUDIO_AO"
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.35
    mix = tree.nodes.new("ShaderNodeMix")
    mix.label = "EV_STUDIO_AO_MIX"
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.45
    mix.inputs["A"].default_value = base
    tree.links.new(ao.outputs["AO"], mix.inputs["B"])
    tree.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])


def _configure_eevee_floor(floor):
    """Smooth AO + soft directional shadow-catcher floor."""
    floor.is_shadow_catcher = False
    mat = bpy.data.materials.get("eevee.studio_floor") or bpy.data.materials.new("eevee.studio_floor")
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    # Soft contact ambient occlusion right beneath feet and gym frames
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.70
    ao_inv = nt.nodes.new("ShaderNodeMath")
    ao_inv.operation = "SUBTRACT"
    ao_inv.inputs[0].default_value = 1.0
    ao_map = nt.nodes.new("ShaderNodeMapRange")
    ao_map.clamp = True
    ao_map.inputs["From Min"].default_value = 0.03
    ao_map.inputs["From Max"].default_value = 0.58
    ao_map.inputs["To Min"].default_value = 0.0
    ao_map.inputs["To Max"].default_value = 0.36

    # Soft directional cast shadow strictly where studio key light is occluded
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    dir_map = nt.nodes.new("ShaderNodeMapRange")
    dir_map.clamp = True
    dir_map.inputs["From Min"].default_value = 0.55
    dir_map.inputs["From Max"].default_value = 1.05
    dir_map.inputs["To Min"].default_value = 0.16
    dir_map.inputs["To Max"].default_value = 0.0

    # Combine AO contact shadow + directional cast shadow, faded radially for seamless cyclorama
    comb = nt.nodes.new("ShaderNodeMath")
    comb.operation = "MAXIMUM"

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    rad_fade = nt.nodes.new("ShaderNodeMapRange")
    rad_fade.interpolation_type = "SMOOTHSTEP"
    rad_fade.clamp = True
    rad_fade.inputs["From Min"].default_value = 1.4
    rad_fade.inputs["From Max"].default_value = 2.8
    rad_fade.inputs["To Min"].default_value = 1.0
    rad_fade.inputs["To Max"].default_value = 0.0

    fac_mul = nt.nodes.new("ShaderNodeMath")
    fac_mul.operation = "MULTIPLY"

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    shadow = nt.nodes.new("ShaderNodeBsdfDiffuse")
    shadow.inputs["Color"].default_value = (0.04, 0.05, 0.06, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(ao.outputs["AO"], ao_inv.inputs[1])
    nt.links.new(ao_inv.outputs["Value"], ao_map.inputs["Value"])
    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
    nt.links.new(s2rgb.outputs["Color"], bw.inputs["Color"])
    nt.links.new(bw.outputs["Val"], dir_map.inputs["Value"])
    nt.links.new(ao_map.outputs["Result"], comb.inputs[0])
    nt.links.new(dir_map.outputs["Result"], comb.inputs[1])
    nt.links.new(geom.outputs["Position"], vlen.inputs[0])
    nt.links.new(vlen.outputs["Value"], rad_fade.inputs["Value"])
    nt.links.new(comb.outputs["Value"], fac_mul.inputs[0])
    nt.links.new(rad_fade.outputs["Result"], fac_mul.inputs[1])
    nt.links.new(fac_mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(shadow.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    floor.data.materials.clear()
    floor.data.materials.append(mat)


def configure_engine(scene, engine="EEVEE", samples=48, threads=16):
    scene.render.use_motion_blur = False
    scene.render.dither_intensity = 0.0
    if engine == "EEVEE":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        scene.eevee.use_raytracing = False
        scene.eevee.use_shadows = True
        scene.eevee.shadow_resolution_scale = 2.0
        scene.eevee.shadow_ray_count = 3
        scene.eevee.shadow_step_count = 12
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.03
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 0
        scene.cycles.volume_bounces = 0
        scene.render.use_persistent_data = True


def configure_studio(scene, size=720, camera=None, engine="EEVEE", samples=48, threads=16):
    """Configure bright pale-studio lighting, contact-shadow floor, and compositor."""
    configure_engine(scene, engine=engine, samples=samples, threads=threads)
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "AgX"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        if engine == "EEVEE":
            bg.inputs[0].default_value = (0.85, 0.88, 0.90, 1.0)
            bg.inputs[1].default_value = 0.50
        else:
            bg.inputs[0].default_value = (0.73, 0.77, 0.80, 1.0)
            bg.inputs[1].default_value = 0.08

    floor = scene.objects.get("StudioFloor") or next(
        (o for o in scene.objects if o.type == "MESH" and (o.is_shadow_catcher or o.name == "Plane")),
        None,
    )
    if floor is None:
        bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 0.0, 0.0))
        floor = bpy.context.object
        floor.name = "StudioFloor"
    if engine == "EEVEE":
        _configure_eevee_floor(floor)
        _apply_body_ao(scene)
    else:
        floor_mat = material("studio.floor", {
            "baseColor": [0.76, 0.82, 0.86, 1.0], "metallic": 0.0, "roughness": 0.85,
        })
        floor.data.materials.clear()
        floor.data.materials.append(floor_mat)
        floor.is_shadow_catcher = True

    tree = scene.compositing_node_group
    if tree is None:
        tree = bpy.data.node_groups.new("Pale studio background", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = tree
        render = tree.nodes.new("CompositorNodeRLayers")
        over = tree.nodes.new("CompositorNodeAlphaOver")
        over.inputs["Background"].default_value = (2.0, 2.1, 2.2, 1.0)
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(render.outputs["Image"], over.inputs["Foreground"])
        tree.links.new(over.outputs["Image"], output.inputs["Image"])

    existing_lights = {o.name: o for o in scene.objects if o.type == "LIGHT"}
    light_specs = (
        ("Key", (-3.0, -4.0, 5.0), 620.0 if engine == "EEVEE" else 500.0, 3.0),
        ("Fill", (3.0, -2.0, 3.0), 230.0 if engine == "EEVEE" else 90.0, 3.0),
        ("Rim", (1.0, 3.0, 4.0), 400.0, 3.0),
    )
    for name, location, energy, scale in light_specs:
        light = existing_lights.get(name)
        if light is None:
            bpy.ops.object.light_add(type="AREA", location=location)
            light = bpy.context.object
            light.name = name
        light.location = Vector(location)
        light.data.type = "AREA"
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = scale
        if engine == "EEVEE":
            light.data.shadow_soft_size = 1.8
            if hasattr(light.data, "shadow_filter_radius"):
                light.data.shadow_filter_radius = 2.5
        aim_object(light, (0.0, 0.0, 1.0))

    if camera is not None:
        set_camera(scene, camera)
    return scene


def wire_aov_outputs(scene, out_dir):
    """Connect EVRegions and EVShorts AOVs to Raw 8-bit RGB PNG file outputs."""
    tree = scene.compositing_node_group
    render = next(node for node in tree.nodes if node.type == "R_LAYERS")
    for node in list(tree.nodes):
        if node.type == "OUTPUT_FILE" and node.label.startswith("EV_AOV_"):
            tree.nodes.remove(node)

    outputs = []
    for aov_name, prefix in (("EVRegions", "regions"), ("EVShorts", "shorts")):
        if aov_name not in render.outputs:
            continue
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.label = f"EV_AOV_{prefix}"
        node.directory = str(Path(out_dir).resolve())
        node.file_name = f"{prefix}-####"
        node.format.media_type = "IMAGE"
        node.format.file_format = "PNG"
        node.format.color_mode = "RGB"
        node.format.color_depth = "8"
        node.save_as_render = True
        node.format.color_management = "OVERRIDE"
        node.format.view_settings.view_transform = "Raw"
        node.format.view_settings.look = "None"
        node.format.view_settings.exposure = 0.0
        node.format.view_settings.gamma = 1.0
        node.file_output_items.clear()
        node.file_output_items.new("RGBA", "")
        tree.links.new(render.outputs[aov_name], node.inputs[0])
        outputs.append(prefix)
    return outputs


def clear_aov_outputs(scene):
    tree = scene.compositing_node_group
    if tree is None:
        return
    for node in list(tree.nodes):
        if node.type == "OUTPUT_FILE" and node.label.startswith("EV_AOV_"):
            tree.nodes.remove(node)
