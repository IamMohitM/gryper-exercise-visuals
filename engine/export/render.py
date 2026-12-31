"""Render a frame or a complete 24 fps cycle using the saved camera."""
import bpy
from character_style import style_character
from environments import compute_angle_cameras, set_telephoto_camera
from equipment_brand import brand_equipment
from gym_brand import cull_near_camera
from gym_scene import apply_gym_environment
from shorts_rise import raise_shorts
from studio_render import clear_aov_outputs, wire_aov_outputs


def render(job, checks, output):
    scene = bpy.context.scene
    if job["athlete"] == "male":
        raise_shorts(scene)
    style_character(scene, gender=job["athlete"])
    clear_aov_outputs(scene)
    brand_equipment(scene)
    target = tuple(checks["camera"]["target"])
    preset = {"dark": "hex_gym", "light": "light_gym"}[job["theme"]]
    env = apply_gym_environment(scene, preset, size=720, samples=32, spot_target=target, haze=True)
    camera = compute_angle_cameras(checks)[job["view"]]
    set_telephoto_camera(scene, camera, lens_mm=50.0, fstop=4.0)
    cull_near_camera(env["equipment"], scene.camera, target=target)
    if job["muscles"] or job["still"]:
        wire_aov_outputs(scene, output)
    scene.render.use_persistent_data = True
    scene.render.filepath = str(output / "f####")
    if job["still"]:
        scene.frame_start = scene.frame_end = job["frame"]
    else:
        scene.frame_start, scene.frame_end = 1, checks["exportFrames"]
    bpy.ops.render.render(animation=True)
