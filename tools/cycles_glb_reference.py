"""Blender Cycles oracle for a PBR .glb scene.

Imports the same .glb that solis renders, keeps the file's camera, sets a black
world and the reference integrator settings, renders with Cycles, then renders an
object-ID map with Workbench (flat colours, no AA) for per-object audits.

Usage:
  blender -b --factory-startup -P tools/cycles_glb_reference.py -- scene.glb out.png SAMPLES WIDTH HEIGHT MAX_BOUNCES [ids.png]

ids.png encodes object i (0-based, order in ids.json) as red byte 10 * (i + 1).
"""

import json
import os
import struct
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cycles_reference import configure  # noqa: E402


def glb_yfov(path):
    with open(path, "rb") as fh:
        magic, _version, _length = struct.unpack("<III", fh.read(12))
        if magic != 0x46546C67:
            raise ValueError("not a .glb file")
        chunk_len, _chunk_type = struct.unpack("<II", fh.read(8))
        doc = json.loads(fh.read(chunk_len))
    return doc["cameras"][0]["perspective"]["yfov"]


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def render_ids(scene, path):
    meshes = sorted((o for o in scene.objects if o.type == "MESH"), key=lambda o: o.name)
    for i, ob in enumerate(meshes):
        ob.color = (srgb_to_linear(10 * (i + 1) / 255.0), 0.0, 0.0, 1.0)
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "OBJECT"
    scene.display.render_aa = "OFF"
    scene.world.color = (0.0, 0.0, 0.0)
    scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump([o.name for o in meshes], fh, indent=1)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    glb, out_path, samples = argv[0], argv[1], int(argv[2])
    width, height, bounces = int(argv[3]), int(argv[4]), int(argv[5])
    ids_path = argv[6] if len(argv) > 6 else None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(glb))
    scene = bpy.context.scene
    cams = [o for o in scene.objects if o.type == "CAMERA"]
    scene.camera = cams[0]
    cams[0].data.sensor_fit = "VERTICAL"
    cams[0].data.angle_y = glb_yfov(glb)
    cams[0].data.clip_start = 0.001
    cams[0].data.clip_end = 10000.0
    world = bpy.data.worlds.new("black")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    scene.world = world
    device = configure({"width": width, "height": height, "max_bounces": bounces}, scene, samples, out_path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    seconds = time.perf_counter() - t0
    report = {
        "blender": bpy.app.version_string,
        "device": device,
        "samples": samples,
        "width": width,
        "height": height,
        "max_bounces": bounces,
        "render_seconds": seconds,
        "materials": sorted(m.name for m in bpy.data.materials),
        "output": os.path.abspath(out_path),
    }
    with open(os.path.splitext(out_path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("CYCLES_REPORT", json.dumps(report), flush=True)
    if ids_path:
        render_ids(scene, ids_path)


if __name__ == "__main__":
    main()
