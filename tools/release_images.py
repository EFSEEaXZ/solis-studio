"""Release images rendered by Solis itself: the README banner and the 2x2 showcase gallery.

Renders with the release binary (cargo build --release first), writes raw PNGs to
target/release_images/ and compressed JPEGs to docs/images/.
Usage: py -3 tools/release_images.py [--fast]
"""

import pathlib
import subprocess
import sys

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = ROOT / "target" / "release" / ("solis.exe" if sys.platform == "win32" else "solis")
TMP = ROOT / "target" / "release_images"
DOCS = ROOT / "docs" / "images"
HDRI = ROOT / "assets" / "hdri" / "brown_photostudio_02_2k.hdr"
FAST = "--fast" in sys.argv

# Gallery tiles: (file, extra args, spp). Each tile renders at TILE_W x TILE_H.
TILE_W, TILE_H = 960, 600
TILES = [
    ("hero", ["--scene", "hero", "--hdri", str(HDRI), "--tonemap", "agx"], 2048),
    ("fracture", ["--scene", "fracture", "--sim-time", "0.68"], 1024),
    ("fluid", ["--scene", "fluid", "--sim-time", "0.21"], 2048),
    ("hair", ["--scene", "hair"], 1024),
]


def render(name, args, spp, w, h):
    out = TMP / f"{name}.png"
    spp = max(16, spp // 16) if FAST else spp
    cmd = [str(EXE), "--headless", "--width", str(w), "--height", str(h), "--samples", str(spp), *args, "-o", str(out)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return Image.open(out).convert("RGB")


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    banner = render("banner", ["--scene", "banner", "--tonemap", "agx"], 2048, 1920, 800)
    banner.save(DOCS / "banner.jpg", quality=92)
    tiles = [render(n, a, s, TILE_W, TILE_H) for n, a, s in TILES]
    gap = 8
    sheet = Image.new("RGB", (2 * TILE_W + gap, 2 * TILE_H + gap), (10, 10, 12))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * (TILE_W + gap), (i // 2) * (TILE_H + gap)))
    sheet.save(DOCS / "gallery.jpg", quality=90)
    print("wrote docs/images/banner.jpg and docs/images/gallery.jpg")


if __name__ == "__main__":
    main()
