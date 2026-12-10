"""Renders the v1.2 2x2 showcase (`docs/images/gamedev_v12.jpg`) using `target/release/solis.exe`."""

import pathlib
import subprocess
import sys

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = ROOT / "target" / "release" / ("solis.exe" if sys.platform == "win32" else "solis")
TMP = ROOT / "target" / "v12_showcase"
DOCS = ROOT / "docs" / "images"
HDRI = ROOT / "assets" / "hdri" / "brown_photostudio_02_2k.hdr"


def run(args):
    cmd = [str(EXE), *args]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    # 1. QEM Retopo + GPU Normal/AO Bake (480x600 x 2 = 960x600 side-by-side)
    t1 = TMP / "tile1_retopo.png"
    run([
        "game-asset", "--scene", "sculpt", "--target-tris", "2500",
        "--resolution", "1024", "--width", "480", "--height", "600", "--samples", "192",
        "-o", str(TMP / "bust_game.glb"), "--side-by-side", str(t1),
    ])

    # 2. Smart PBR Materials: WornSteel vs MossyStone (480x600 x 2 = 960x600)
    t2 = TMP / "tile2_smart.png"
    run([
        "texture-asset", "--scene", "sculpt", "--preset", "worn_steel",
        "--compare-preset", "mossy_stone", "--target-tris", "3000",
        "--resolution", "1024", "--width", "480", "--height", "600", "--samples", "192",
        "-o", str(TMP / "bust_smart.glb"), "--side-by-side", str(t2),
    ])

    # 3. Auto-Rig + 2-Bone IK AttackSlash with Sword Socket (left 480x600) +
    #    Facial Blendshapes Talk/Smile closeup (right 480x600)
    prefab_sheet = TMP / "prefab_2x2.png"
    run([
        "prefab-asset", "--scene", "rig", "--preset", "worn_steel",
        "--width", "480", "--height", "600", "--samples", "192",
        "-o", str(TMP / "prefab.glb"), "--contact-sheet", str(prefab_sheet),
    ])
    head_sheet = TMP / "head_2x2.png"
    run([
        "morph-retarget", "--hdri", str(HDRI), "--env-strength", "0.65",
        "--width", "480", "--height", "600", "--samples", "192",
        "-o", str(TMP / "char_morph.glb"), "--head-sheet", str(head_sheet),
    ])
    prefab_img = Image.open(prefab_sheet).convert("RGB")
    # Bottom-right cell of prefab_2x2 is AttackSlash with sword in socket
    ik_panel = prefab_img.crop((480, 600, 960, 1200))
    head_img = Image.open(head_sheet).convert("RGB")
    # Top-right cell of head_2x2 is Smile, bottom-left is Talk
    face_panel = head_img.crop((480, 0, 960, 600))
    t3_img = Image.new("RGB", (960, 600), (10, 10, 12))
    t3_img.paste(ik_panel, (0, 0))
    t3_img.paste(face_panel, (480, 0))

    # 4. Eroded Alpine Terrain + Biome Scatter + Ruins (crop overview 960x600)
    world_pair = TMP / "world_pair.png"
    run([
        "world-asset", "--preset", "alpine", "--blockout", "ruins", "--seed", "42",
        "--terrain-res", "192", "--tex-res", "512", "--droplets", "75000", "--thermal", "32",
        "--width", "960", "--height", "600", "--samples", "96",
        "-o", str(TMP / "world.glb"), "--preview", str(world_pair),
    ])
    t4_img = Image.open(world_pair).convert("RGB").crop((0, 0, 960, 600))

    tiles = [
        Image.open(t1).convert("RGB"),
        Image.open(t2).convert("RGB"),
        t3_img,
        t4_img,
    ]
    gap = 8
    sheet = Image.new("RGB", (2 * 960 + gap, 2 * 600 + gap), (10, 10, 12))
    for i, img in enumerate(tiles):
        sheet.paste(img, ((i % 2) * (960 + gap), (i // 2) * (600 + gap)))
    out_jpg = DOCS / "gamedev_v12.jpg"
    sheet.save(out_jpg, quality=88, optimize=True)
    print(f"wrote {out_jpg} ({out_jpg.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
