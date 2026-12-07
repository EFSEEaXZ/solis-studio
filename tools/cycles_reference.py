"""Blender Cycles oracle for Solis Studio.

Rebuilds a solis scene JSON (exported with `solis dump-scene`) in Blender with
matching geometry, camera, materials and integrator settings, renders it with
Cycles and writes a PNG plus a JSON timing report next to it.

Usage:
  blender -b --factory-startup -P tools/cycles_reference.py -- scene.json out.png SAMPLES

Matching rules (see SKILL rust-wgpu-pathtracer):
  - solis is Y-up, Blender is Z-up: (x, y, z) -> (x, -z, y), a proper rotation.
  - Emission is one-sided in solis: strength * (1 - Backfacing).
  - View transform Standard, no dither, box pixel filter width 1, no clamping,
    no filter glossy, no light threshold, no denoise, no adaptive sampling.
"""

import json
import math
import os
import sys
import time

import bpy
from mathutils import Matrix, Vector


def conv(p):
    return (p[0], -p[2], p[1])


def setp(obj, name, value):
    try:
        setattr(obj, name, value)
    except (AttributeError, TypeError, ValueError) as exc:
        print(f"WARN cannot set {type(obj).__name__}.{name}={value!r}: {exc}")


def make_material(m):
    mat = bpy.data.materials.new(m["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    albedo = (*m["albedo"], 1.0)
    kind = m["kind"]
    if kind == "mirror":
        bsdf = nt.nodes.new("ShaderNodeBsdfGlossy")
        setp(bsdf, "distribution", "GGX")
        bsdf.inputs["Roughness"].default_value = 0.0
    elif kind == "glass":
        bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
        setp(bsdf, "distribution", "GGX")
        bsdf.inputs["Roughness"].default_value = 0.0
        bsdf.inputs["IOR"].default_value = m["ior"]
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        bsdf.inputs["Roughness"].default_value = 0.0
    bsdf.inputs["Color"].default_value = albedo
    shader = bsdf
    peak = max(m["emission"])
    if peak > 0.0:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*[c / peak for c in m["emission"]], 1.0)
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        front = nt.nodes.new("ShaderNodeMath")
        front.operation = "SUBTRACT"
        front.inputs[0].default_value = 1.0
        nt.links.new(geo.outputs["Backfacing"], front.inputs[1])
        strength = nt.nodes.new("ShaderNodeMath")
        strength.operation = "MULTIPLY"
        strength.inputs[1].default_value = peak
        nt.links.new(front.outputs[0], strength.inputs[0])
        nt.links.new(strength.outputs[0], em.inputs["Strength"])
        if max(m["albedo"]) > 0.0:
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(bsdf.outputs[0], add.inputs[0])
            nt.links.new(em.outputs[0], add.inputs[1])
            shader = add
        else:
            shader = em
        setp(mat.cycles, "emission_sampling", "FRONT")
    nt.links.new(shader.outputs[0], out.inputs["Surface"])
    return mat


def build_meshes(data, mats, scene):
    for mesh in data["meshes"]:
        me = bpy.data.meshes.new(mesh["name"])
        idx = mesh["indices"]
        faces = [tuple(idx[i:i + 3]) for i in range(0, len(idx), 3)]
        me.from_pydata([conv(p) for p in mesh["positions"]], [], faces)
        me.update()
        me.materials.append(mats[mesh["material"]])
        if mesh.get("normals"):
            me.shade_smooth()
            me.normals_split_custom_set_from_vertices([conv(n) for n in mesh["normals"]])
        else:
            me.shade_flat()
        ob = bpy.data.objects.new(mesh["name"], me)
        scene.collection.objects.link(ob)


def build_camera(data, scene):
    c = data["camera"]
    pos = Vector(conv(c["position"]))
    f = (Vector(conv(c["target"])) - pos).normalized()
    r = f.cross(Vector(conv(c["up"]))).normalized()
    u = r.cross(f)
    cam = bpy.data.cameras.new("solis_camera")
    cam.sensor_fit = "VERTICAL"
    cam.angle_y = math.radians(c["vfov_deg"])
    cam.clip_start = 0.001
    cam.clip_end = 10000.0
    ob = bpy.data.objects.new("solis_camera", cam)
    ob.matrix_world = Matrix((
        (r.x, u.x, -f.x, pos.x),
        (r.y, u.y, -f.y, pos.y),
        (r.z, u.z, -f.z, pos.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    scene.collection.objects.link(ob)
    scene.camera = ob


def build_world(data, scene):
    world = bpy.data.worlds.new("solis_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    env = data["environment"]
    bg.inputs["Color"].default_value = (*env, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world


def pick_gpu(cy):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("CUDA", "OPTIX"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == backend]
        if devs:
            for d in prefs.devices:
                d.use = d.type == backend
            cy.device = "GPU"
            return f"{backend}: {', '.join(d.name for d in devs)}"
    cy.device = "CPU"
    return "CPU"


def configure(data, scene, samples, out_path):
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    device = pick_gpu(cy)
    bounces = data["max_bounces"]
    for name, value in (
        ("samples", samples), ("use_adaptive_sampling", False), ("use_denoising", False),
        ("max_bounces", bounces), ("diffuse_bounces", bounces), ("glossy_bounces", bounces),
        ("transmission_bounces", bounces), ("transparent_max_bounces", bounces),
        ("volume_bounces", 0), ("sample_clamp_direct", 0.0), ("sample_clamp_indirect", 0.0),
        ("blur_glossy", 0.0), ("caustics_reflective", True), ("caustics_refractive", True),
        ("light_sampling_threshold", 0.0), ("seed", 0), ("pixel_filter_type", "BOX"),
        ("filter_width", 1.0), ("use_guiding", False),
    ):
        setp(cy, name, value)
    r = scene.render
    r.resolution_x = data["width"]
    r.resolution_y = data["height"]
    r.resolution_percentage = 100
    r.film_transparent = False
    setp(r, "dither_intensity", 0.0)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    r.filepath = os.path.abspath(out_path)
    vs = scene.view_settings
    setp(vs, "view_transform", "Standard")
    setp(vs, "look", "None")
    vs.exposure = 0.0
    vs.gamma = 1.0
    setp(scene.display_settings, "display_device", "sRGB")
    return device


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    scene_path, out_path, samples = argv[0], argv[1], int(argv[2])
    with open(scene_path, encoding="utf-8") as fh:
        data = json.load(fh)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    mats = [make_material(m) for m in data["materials"]]
    build_meshes(data, mats, scene)
    build_camera(data, scene)
    build_world(data, scene)
    device = configure(data, scene, samples, out_path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    seconds = time.perf_counter() - t0
    report = {
        "blender": bpy.app.version_string,
        "device": device,
        "samples": samples,
        "width": data["width"],
        "height": data["height"],
        "render_seconds": seconds,
        "output": os.path.abspath(out_path),
    }
    with open(os.path.splitext(out_path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("CYCLES_REPORT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
