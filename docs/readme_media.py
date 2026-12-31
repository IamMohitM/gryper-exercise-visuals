"""Rebuild the README pictures and lift table from library/ (needs ffmpeg and the rendered loops).

    python3 docs/readme_media.py
"""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.paths import LIBRARY, exercises, read  # noqa: E402

MEDIA = ROOT / "docs/media"
README = ROOT / "README.md"
HERO = (("goblet-squat", "female", "dark"), ("barbell-row", "male", "dark"), ("dumbbell-shoulder-press", "female", "dark"),
        ("lat-pulldown", "male", "light"), ("machine-hip-thrust", "female", "light"), ("barbell-deadlift", "male", "light"))
MUSCLES = (("machine-chest-press", "female", "light"), ("barbell-squat", "male", "dark"),
           ("lat-pulldown", "male", "light"))
COLUMNS = 4


def slugs():
    return {path.parent.name[7:]: (key, read(path)) for key, path in exercises().items()}


def mosaic(name, picks, columns, size, suffix="", fps=16):
    """One looping picture made of several loops, in a grid."""
    known = slugs()
    args, scale = [], []
    for i, (slug, athlete, theme) in enumerate(picks):
        args += ["-i", str(LIBRARY / f"loops/{known[slug][0]}-{athlete}-{theme}{suffix}.mp4")]
        scale.append(f"[{i}:v]crop=600:600:60:80,scale={size}:{size}:flags=lanczos[v{i}]")
    layout = "|".join(f"{i % columns * (size + 8)}_{i // columns * (size + 8)}" for i in range(len(picks)))
    graph = ";".join(scale) + ";" + "".join(f"[v{i}]" for i in range(len(picks)))
    graph += f"xstack=inputs={len(picks)}:layout={layout}:fill=white,fps={fps}[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", graph, "-map", "[out]", "-loop", "0",
                    "-c:v", "libwebp_anim", "-quality", "76", "-compression_level", "6", str(MEDIA / name)], check=True)


def brands():
    """The same picture with the default brand and with the example brand."""
    name = "posters/ev0019-female-light.webp"
    branded = ROOT / "out/example" / name
    if not branded.exists():
        print("Skipped brands.webp. Run: visuals.py render barbell-squat --brand example --still")
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(LIBRARY / name), "-i", str(branded), "-filter_complex",
                    "[0]crop=700:440:10:180[a];[1]crop=700:440:10:180,pad=708:440:8:0:white[b];[a][b]hstack",
                    "-quality", "88", str(MEDIA / "brands.webp")], check=True)


def table():
    """Every lift as a small picture with its name, linked to its folder."""
    cells = []
    for slug, (key, data) in sorted(slugs().items(), key=lambda row: row[1][1]["name"]):
        athlete = "female" if len(cells) % 2 else "male"
        note = " (draft)" if data["status"] == "draft" else ""
        cells.append(f'<td align="center" width="25%"><a href="exercises/{key}-{slug}">'
                     f'<img src="library/posters/{key}-{athlete}-dark.webp" width="170" alt="{data["name"]}"></a>'
                     f'<br>{data["name"]}{note}</td>')
    rows = ["<tr>" + "".join(cells[i:i + COLUMNS]) + "</tr>" for i in range(0, len(cells), COLUMNS)]
    return "<table>\n" + "\n".join(rows) + "\n</table>"


def main():
    MEDIA.mkdir(exist_ok=True)
    mosaic("lifts.webp", HERO, 3, 280)
    mosaic("muscles.webp", MUSCLES, 3, 280, "-muscles")
    brands()
    text = README.read_text()
    text = re.sub(r"(<!-- lifts -->\n).*?(<!-- /lifts -->)", lambda m: m[1] + table() + "\n" + m[2], text, flags=re.S)
    README.write_text(text)
    for path in sorted(MEDIA.glob("*.webp")):
        print(path.relative_to(ROOT), path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
