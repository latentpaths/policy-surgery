"""Typeset the film using the Latent Paths website's local build and paper."""

import json
from functools import cache
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from PIL import Image, ImageDraw, ImageFont

SITE = Path("../website")
W, H = 1600, 1000
INK = "#302e26"
OLIVE = "#313a2e"
DUST = "#655f4f"
HAIR = "#bdb9a8"
PAPER = "#f2eddf"


@cache
def font(size, style="r"):
    fpath = Path("output") / (style + ".ttf")
    if not fpath.exists():
        for path in (SITE / ".next/static/media").glob("*.woff2"):
            f = TTFont(path)
            if (
                "Cormorant" not in f["name"].getDebugName(1)
                or 65 not in f.getBestCmap()
                or ("Italic" in f["name"].getDebugName(2)) != (style == "i")
            ):
                continue
            inst = instantiateVariableFont(f, {"wght": 600 if style == "b" else 500})
            inst.flavor = None
            inst.save(fpath)
            break
    return ImageFont.truetype(str(fpath), size)


@cache
def paper():
    bg = Image.new("RGB", (W, H), PAPER)
    tile = Image.open(SITE / "public/textures/paper.png").convert("RGBA").resize((128, 128))
    for x in range(0, W, 128):
        for y in range(0, H, 128):
            bg.paste(tile, (x, y), tile)
    return bg


def label(d, x, y, s, size=34, style="r", color=INK, anchor="lm"):
    d.text((x, y), s, font=font(size, style), fill=color, anchor=anchor)


def page(section, title, subtitle, footer):
    im = paper().copy()
    d = ImageDraw.Draw(im)
    label(d, 86, 64, "Latent Paths", 36, "b", OLIVE)
    label(d, 1514, 64, section, 32, "i", OLIVE, "rm")
    d.line((86, 103, 1514, 103), HAIR, 2)
    d.polygon([(89, 103), (110, 103), (110, 138), (100, 131), (89, 138)], OLIVE)
    label(d, 84, 194, title, 76, "r")
    label(d, 88, 280, subtitle, 37)
    d.line((86, 903, 1514, 903), HAIR, 2)
    label(d, 88, 945, footer, 29, "r", DUST)
    label(d, 1514, 945, "Policy Surgery", 31, "i", OLIVE, "rm")
    return im, d


if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)
    raw = json.loads(Path("flash/records/factorial.json").read_text())
    im, d = page(
        "N0.5 Flash   ·   Crosswind",
        "Which part of the edit helped?",
        "Every dot is one flight. Dark dots mark new landings. Hollow dots mark landings the edit lost.",
        "1,024 paired starts per edit   ·   Same outcomes omitted   ·   Secondary experiment",
    )
    for j, (name, title) in enumerate(
        [("inputs", "Inputs only"), ("outputs", "Outputs only"), ("both", "Both edits")]
    ):
        y = 406 + 165 * j
        label(d, 88, y + 29, title, 43, "b")
        pairs = list(zip(raw["base"]["damaged"]["bits"], raw[name]["damaged"]["bits"]))
        win, loss = pairs.count(("0", "1")), pairs.count(("1", "0"))
        for i in range(win + loss):
            x = 415 + 20 * (i // 4)
            v = y + i % 4 * 20
            d.ellipse((x - 7, v - 7, x + 7, v + 7), OLIVE if i < win else None, OLIVE, 2)
        label(d, 1510, y + 10, f"{win} gained", 36, "b", INK, "rm")
        label(d, 1510, y + 57, f"{loss} lost", 34, "i", DUST, "rm")
        if j < 2:
            d.line((88, y + 110, 1510, y + 110), HAIR)
    im.save("flash/crosswind.png")
