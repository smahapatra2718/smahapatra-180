"""Collect Project 4B figures and generate their web-sized derivatives.

Originals are copied unchanged from the Part B submission's out/ folder into
assets/proj04/out/b1..b4/ (the .txt summaries into assets/proj04/data/). Every
figure gets a derivative in assets/proj04/web/, named after its path with "/"
replaced by "--", e.g.
  out/b4/tahoe_auto.jpg -> web/out--b4--tahoe_auto.jpg
The page markup is static; this script only touches assets.
"""

import io
import os
from pathlib import Path

from PIL import Image

BASE = Path.home() / "cs180" / "proj_4_b_submission" / "code" / "out"
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "proj04"
WEB = ASSETS / "web"

LONG_EDGE = 1200
RESULT_LONG_EDGE = 1600

SCENES = ["tahoe", "gateway", "vlsb"]


def web_name(rel):
    return rel.rsplit(".", 1)[0].replace("/", "--") + ".jpg"


def write_bytes(path, data):
    """Write only when the content changed, and atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def copy(src, rel):
    # Keep the copy already here if the submission folder has been cleaned out.
    if not src.exists() and (ASSETS / rel).exists():
        return
    write_bytes(ASSETS / rel, src.read_bytes())


def derive(rel, edge=LONG_EDGE):
    with Image.open(ASSETS / rel) as im:
        out = im.convert("RGB")
        out.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=88, optimize=True, progressive=True)
        write_bytes(WEB / web_name(rel), buf.getvalue())


def take(part, name, edge=LONG_EDGE):
    rel = f"out/{part}/{name}"
    copy(BASE / part / name, rel)
    derive(rel, edge)


def main():
    for m in SCENES:
        pair = f"{m}_1_{m}_2"
        for i in (1, 2):
            for kind in ("harris", "top500", "anms"):
                take("b1", f"{m}_{i}_{kind}.jpg")
        take("b2", f"{m}_1_descriptors.jpg", RESULT_LONG_EDGE)
        take("b3", f"{pair}_matches.jpg", RESULT_LONG_EDGE)
        take("b3", f"{pair}_matched_patches.jpg", RESULT_LONG_EDGE)
        for kind in ("ransac", "inliers"):
            take("b4", f"{pair}_{kind}.jpg", RESULT_LONG_EDGE)
        for kind in ("manual", "auto", "manual_noblend", "auto_noblend", "manual_feathered", "auto_feathered", "manual_vs_auto"):
            take("b4", f"{m}_{kind}.jpg", RESULT_LONG_EDGE)
        copy(BASE / "b4" / f"{pair}_H.txt", f"data/b4_{pair}_H.txt")


if __name__ == "__main__":
    main()
