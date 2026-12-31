import bpy


PALETTES = {
    "fair_light": {
        # Warm healthy fair/light stylized 3D skin calibrated for Blender 5.2 AgX
        "male_skin": (0.60, 0.34, 0.225, 1.0),
        "male_skin_ao": (0.35, 0.16, 0.10, 1.0),
        "female_skin": (0.66, 0.39, 0.275, 1.0),
        "female_skin_ao": (0.40, 0.19, 0.13, 1.0),
        "male_hair": (0.030, 0.018, 0.012, 1.0),
        "male_beard": (0.028, 0.017, 0.011, 1.0),
        "female_hair": (0.014, 0.013, 0.016, 1.0),
        "top": (0.022, 0.024, 0.028, 1.0),
        "shorts": (0.044, 0.062, 0.098, 1.0),
        "sneaker_upper": (0.020, 0.022, 0.026, 1.0),
        "sneaker_sole": (0.74, 0.74, 0.72, 1.0),
    },
}


def _set_bsdf(mat, color, roughness=0.55, metallic=0.0, specular=0.35,
              subsurface=0.0, sss_scale=0.012, sss_radius=(1.0, 0.42, 0.28), coat=0.0):
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        return
    if not bsdf.inputs["Base Color"].is_linked:
        bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = sss_radius
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat


def _style_skin_material(body, base_color, ao_shadow_color):
    """Apply the studio skin, hair, activewear and shoe materials."""
    if not body.data.materials:
        return
    mat = body.data.materials[0]
    mat.diffuse_color = base_color
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        return

    for node in list(nt.nodes):
        if node.label in ("EV_STUDIO_AO", "EV_STUDIO_AO_MIX", "EV_SKIN_AO", "EV_SKIN_AO_MIX", "EV_SKIN_AO_RAMP"):
            nt.nodes.remove(node)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.label = "EV_SKIN_AO"
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.28

    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.label = "EV_SKIN_AO_RAMP"
    ramp.clamp = True
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs["From Min"].default_value = 0.22
    ramp.inputs["From Max"].default_value = 0.96
    ramp.inputs["To Min"].default_value = 0.0
    ramp.inputs["To Max"].default_value = 1.0

    mix = nt.nodes.new("ShaderNodeMix")
    mix.label = "EV_SKIN_AO_MIX"
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    mix.inputs["A"].default_value = ao_shadow_color
    mix.inputs["B"].default_value = base_color

    nt.links.new(ao.outputs["AO"], ramp.inputs["Value"])
    nt.links.new(ramp.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.49
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.30
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.24
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.015
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.22)


def _new_material(name, color, roughness=0.55, metallic=0.0, specular=0.35, coat=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    _set_bsdf(mat, color, roughness=roughness, metallic=metallic, specular=specular, coat=coat)
    return mat


from accessories import add_male_boxed_beard, add_minimalist_sneakers


def style_character(scene, gender="male", skin_preset="fair_light",
                           add_beard=True, add_sneakers=True):
    """Style a loaded scene without replacing its muscle outputs."""
    pal = PALETTES[skin_preset]
    rig = bpy.data.objects["EV_Humanoid_v5"]
    body = bpy.data.objects["body.surface.continuous-candidate"]

    # 1. Stylized fair/light warm-peach skin (EVRegions AOV stays intact)
    if gender == "male":
        _style_skin_material(body, pal["male_skin"], pal["male_skin_ao"])
    else:
        _style_skin_material(body, pal["female_skin"], pal["female_skin_ao"])

    # 2. Matte-satin stylized hair (zero plastic sheen!)
    hair_mat = bpy.data.materials.get("attachment.hair")
    if hair_mat is not None:
        if gender == "male":
            _set_bsdf(hair_mat, pal["male_hair"], roughness=0.64, metallic=0.0, specular=0.22, coat=0.0)
        else:
            _set_bsdf(hair_mat, pal["female_hair"], roughness=0.56, metallic=0.0, specular=0.26, coat=0.0)

    # 3. Activewear: slate-navy shorts + matte charcoal-black sports bra
    shorts_mat = bpy.data.materials.get("clothing.shorts")
    if shorts_mat is not None:
        _set_bsdf(shorts_mat, pal["shorts"], roughness=0.82, metallic=0.0, specular=0.24)

    bra_mat = bpy.data.materials.get("clothing.sports_bra")
    if bra_mat is not None:
        _set_bsdf(bra_mat, pal["top"], roughness=0.84, metallic=0.0, specular=0.20)

    # 4. Male modular additions: barbered short boxed beard
    if gender == "male":
        if add_beard:
            beard_mat = _new_material("attachment.beard", pal["male_beard"], roughness=0.72, metallic=0.0, specular=0.18)
            add_male_boxed_beard(body, rig, beard_mat)

    # 5. Foot-envelope minimalist black-and-white athletic sneakers
    if add_sneakers:
        upper_mat = _new_material("clothing.sneaker.upper", pal["sneaker_upper"], roughness=0.74, metallic=0.0, specular=0.26)
        sole_mat = _new_material("clothing.sneaker.sole", pal["sneaker_sole"], roughness=0.46, metallic=0.0, specular=0.35)
        add_minimalist_sneakers(body, rig, upper_mat, sole_mat)
