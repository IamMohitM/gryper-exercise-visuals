"""Load one folder of brand settings. Rasterize missing wall art before starting Blender."""
from pathlib import Path
import re

from engine.paths import ENGINE, ROOT, LIBRARY, read

CONFIG = {}
KEYS = ("ink", "accent", "accentSoft")
DEFAULT = ROOT / "brands/neutral"


def transform_cli():
    local = ROOT / "player/node_modules/.bin/gltf-transform"
    return str(local)


def validate(folder):
    data = read(folder / "brand.json")
    if data["schemaVersion"] != 1 or not data["name"]:
        raise ValueError("Expected a named schemaVersion 1 brand")
    for key in ("walls", "floor", "equipment"):
        if type(data["show"][key]) is not bool:
            raise ValueError(f"Invalid visibility for {key}")
    colors = [data["colors"][theme][key] for theme in ("dark", "light", "equipment") for key in KEYS]
    colors.extend(data["garments"][k] for k in ("shorts", "top", "plates") if data["garments"][k] is not None)
    if not all(re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors):
        raise ValueError("Expected #RRGGBB colors")
    if data["mark"]:
        width, height = data["mark"]["viewBox"]
        for s in data["mark"]["shapes"]:
            if not (s["color"] in KEYS and 0 <= s["x"] < s["x"] + s["w"] <= width
                    and 0 <= s["y"] < s["y"] + s["h"] <= height and s["r"] >= 0):
                raise ValueError("Invalid mark shape")
    if data["show"]["equipment"] and not data["wordmark"]:
        raise ValueError("Equipment requires a wordmark")
    if data["font"] and not (folder / data["font"]).is_file():
        raise ValueError("Missing brand font")
    if data["wallLogo"]:
        for theme in ("dark", "light"):
            if not (folder / data["wallLogo"][theme]).is_file():
                raise ValueError("Missing wall artwork")
    return data


def configure(folder):
    CONFIG.clear()
    CONFIG.update(validate(folder))
    CONFIG["font"] = (folder / CONFIG["font"] if CONFIG["font"] else
                      ENGINE / "studio/assets/fonts/SpaceGrotesk_700Bold.ttf")
    CONFIG["logos"] = {t: folder / (CONFIG["wallLogo"][t] if CONFIG["wallLogo"] else f".cache/logo-{t}.png")
                       for t in ("dark", "light")}


def draw_logo(theme):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGBA", (2048, 512))
    draw = ImageDraw.Draw(image)
    mark = CONFIG["mark"]
    text = CONFIG["wordmark"] or ""
    colors = CONFIG["colors"][theme]
    width, height = mark["viewBox"] if mark else (0, 1)
    scale = min(300 / height, 480 / width) if mark else 0
    left = width * scale + (70 if mark and text else 0)
    size = 230
    while size:
        font = ImageFont.truetype(str(CONFIG["font"]), size)
        advance = [font.getlength(c) + size * 0.2 for c in text]
        total = left + sum(advance) - (size * 0.2 if text else 0)
        if total < 2000:
            break
        size -= 1
    x = (2048 - total) / 2
    for shape in mark["shapes"] if mark else []:
        a = x + shape["x"] * scale
        b = 256 + (shape["y"] - height / 2) * scale
        draw.rounded_rectangle((a, b, a + shape["w"] * scale, b + shape["h"] * scale),
                               shape["r"] * scale, fill=colors[shape["color"]])
    x += left
    for c, step in zip(text, advance):
        draw.text((x, 262), c, fill=colors["ink"], font=font, anchor="lm")
        x += step
    path = CONFIG["logos"][theme]
    path.parent.mkdir(exist_ok=True)
    image.save(path)


def prepare(value, out, render):
    folder = ROOT / "brands" / value if Path(value).name == value else Path(value).expanduser()
    folder = folder.resolve()
    configure(folder)
    neutral = folder == DEFAULT.resolve()
    output = out.resolve() if out else LIBRARY if neutral else ROOT / "out" / folder.name
    if not neutral and (output.is_relative_to(LIBRARY) or LIBRARY.is_relative_to(output)):
        raise ValueError("Choose an output outside the neutral library")
    if render and not CONFIG["wallLogo"] and (CONFIG["show"]["walls"] or CONFIG["show"]["floor"]):
        for theme in ("dark", "light"):
            draw_logo(theme)
    return folder, output
