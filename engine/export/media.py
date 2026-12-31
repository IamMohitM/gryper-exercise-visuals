"""Encode clean and highlighted loops from a single set of frames."""
from pathlib import Path
import subprocess

from engine.paths import CREDIT, exercises, read
from tint import load_rgb, tint_frame


def encode(pattern, out):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-i", str(pattern),
                    "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-colorspace", "bt709", "-metadata", f"copyright={CREDIT}", str(out)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(out), "-f", "null", "-"],
                   check=True)


def highlight(frames, frame, data):
    """One frame with the working muscles tinted, and how many pixels of the main muscle can be seen."""
    tail = f"{frame:04d}.png"
    shorts = frames / ("shorts-" + tail)
    image, stats = tint_frame(load_rgb(frames / ("f" + tail)), load_rgb(frames / ("regions-" + tail)),
                              load_rgb(shorts) if shorts.exists() else None, data)
    return image, stats["primarySkinPx"] + stats["primaryShortsPx"]


def finish(job, output):
    frames = Path(job["output"])
    name = "-".join(job[k] for k in ("id", "athlete", "theme")) + job["suffix"]
    data = read(exercises()[job["id"]])
    posters, loops = output / "posters", output / "loops"
    posters.mkdir(parents=True, exist_ok=True)
    if job["clean"]:
        load_rgb(frames / f"f{job['frame']:04d}.png").save(posters / f"{name}.webp", quality=88, method=6)
    if job["still"]:
        if job["muscles"]:
            highlight(frames, job["frame"], data)[0].save(posters / f"{name}-muscles.webp", quality=88, method=6)
        return
    loops.mkdir(parents=True, exist_ok=True)
    total = data["frames"]
    if len(list(frames.glob("f????.png"))) != total:
        raise ValueError("Unexpected number of rendered frames")
    if job["clean"]:
        encode(frames / "f%04d.png", loops / f"{name}.mp4")
    if job["muscles"]:
        maximum = 0
        for frame in range(1, total + 1):
            image, visible = highlight(frames, frame, data)
            maximum = max(maximum, visible)
            image.save(frames / f"t{frame:04d}.png")
        if maximum < 25:
            raise ValueError(f"Primary highlight barely visible in {name}")
        encode(frames / "t%04d.png", loops / f"{name}-muscles.mp4")
        print(f"{name}: up to {maximum} pixels of the main muscle visible")
