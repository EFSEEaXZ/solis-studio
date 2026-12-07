"""Blender Cycles oracle for a .glb scene lit by an equirectangular HDRI.

Same as tools/cycles_glb_reference.py, but the world is
Texture Coordinate (Generated) -> Mapping (POINT, rotation Z) -> Environment Texture
(Linear, Equirectangular) -> Background (strength).

Usage:
  blender -b --factory-startup -P tools/cycles_hdri_reference.py -- scene.glb out.png SAMPLES WIDTH HEIGHT MAX_BOUNCES HDRI STRENGTH ROTATION_DEG
"""

import json
import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cycles_glb_reference import glb_yfov  # noqa: E402
from cycles_reference import configure  # noqa: E402


def hdri_world(path, strength, rotation_deg):
    world = bpy.data.worlds.new("hdri")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.vector_type = "POINT"
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rotation_deg))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.abspath(path))
    env.interpolation = "Linear"
    env.projection = "EQUIRECTANGULAR"
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    return world


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    glb, out_path, samples = argv[0], argv[1], int(argv[2])
    width, height, bounces = int(argv[3]), int(argv[4]), int(argv[5])
    hdri, strength, rotation = argv[6], float(argv[7]), float(argv[8])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(glb))
    scene = bpy.context.scene
    cams = [o for o in scene.objects if o.type == "CAMERA"]
    scene.camera = cams[0]
    cams[0].data.sensor_fit = "VERTICAL"
    cams[0].data.angle_y = glb_yfov(glb)
    cams[0].data.clip_start = 0.001
    cams[0].data.clip_end = 10000.0
    scene.world = hdri_world(hdri, strength, rotation)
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
        "hdri": os.path.abspath(hdri),
        "env_strength": strength,
        "env_rotation_deg": rotation,
        "render_seconds": seconds,
        "output": os.path.abspath(out_path),
    }
    with open(os.path.splitext(out_path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("CYCLES_REPORT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
