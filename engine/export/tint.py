from PIL import Image, ImageChops, ImageOps
FRAME_SIZE = (720, 720)
PRIMARY_PALETTE = {"colour": "#db5549", "dark": "#902c28", "light": "#ffc5ab"}
SUPPORTING_PALETTE = {"colour": "#17877d", "dark": "#094f4c", "light": "#a6eadc"}


def load_rgb(path, expected_size=FRAME_SIZE):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != expected_size:
            raise ValueError(f"Expected RGB {expected_size} at {path}, got {image.mode} {image.size}")
        return image.copy()


def confined_delta(after, before, matte):
    outside = matte.point([255] + [0] * 255)
    delta = ImageChops.difference(after, before)
    return not ImageChops.multiply(delta, outside.convert("RGB")).getbbox()


def role_palette(config, role):
    defaults = PRIMARY_PALETTE if role == "primary" else SUPPORTING_PALETTE
    detail = config.get(role, {})
    return {key: detail.get(key, defaults[key]) for key in ("colour", "dark", "light")}


def tint_frame(beauty, regions, shorts, config):
    primary, supporting, skin = regions.split()
    for field in (primary, supporting):
        if ImageChops.multiply(field, skin.point([255] + [0] * 255)).getbbox():
            raise ValueError("Muscle matte leaked outside visible skin")
        if ImageChops.subtract(field, skin).getextrema()[1] > 2:
            raise ValueError("Muscle matte exceeded visible skin coverage")

    luminance = ImageOps.grayscale(beauty)
    pri_pal = role_palette(config, "primary")
    sup_pal = role_palette(config, "supporting")

    sup_rgb = ImageOps.colorize(luminance, sup_pal["dark"], sup_pal["light"])
    pri_rgb = ImageOps.colorize(luminance, pri_pal["dark"], pri_pal["light"])
    out = Image.composite(sup_rgb, beauty, supporting)
    out = Image.composite(pri_rgb, out, primary)

    combined = ImageChops.lighter(primary, supporting)
    if not confined_delta(out, beauty, combined):
        raise ValueError("Skin tint modified pixels outside muscle mattes")

    shorts_pri_px = shorts_sup_px = 0
    if shorts is not None:
        s_pri, s_sup, s_vis = shorts.split()
        for field in (s_pri, s_sup):
            if ImageChops.multiply(field, s_vis.point([255] + [0] * 255)).getbbox():
                raise ValueError("Shorts overlay leaked outside visible shorts")
        if s_sup.getbbox():
            printed_sup = ImageOps.colorize(luminance, sup_pal["colour"], sup_pal["light"])
            out = Image.composite(printed_sup, out, s_sup)
            shorts_sup_px = sum(s_sup.histogram()[8:])
        if s_pri.getbbox():
            printed_pri = ImageOps.colorize(luminance, pri_pal["colour"], pri_pal["light"])
            out = Image.composite(printed_pri, out, s_pri)
            shorts_pri_px = sum(s_pri.histogram()[8:])

    stats = {
        "primarySkinPx": sum(primary.histogram()[8:]),
        "supportingSkinPx": sum(supporting.histogram()[8:]),
        "primaryShortsPx": shorts_pri_px,
        "supportingShortsPx": shorts_sup_px,
    }
    return out, stats
