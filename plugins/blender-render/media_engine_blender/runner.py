# What Blender runs for one render job, inside Blender, with no window.
#
# The adapter writes this file once a job, with the job's settings above it as
# `JOB`, a JSON object read with json.loads: nothing the job was given is ever
# code here or a word on a command line. It prints one line a step, each
# "MEDIA-RENDER " and a JSON object, for the adapter to read.

import json
import math
import os
import sys
import time

import addon_utils
import bpy

OUT = "MEDIA-RENDER "


def say(**told):
    print(OUT + json.dumps(told), flush=True)


def stop(code, message, frame=None):
    say(error={"code": code, "message": message, "frame": frame})
    sys.exit(3)


def engine_named(scene, wanted):
    if wanted == "cycles":
        addon_utils.enable("cycles", default_set=True, persistent=False)
        tried = ("CYCLES",)
    else:
        tried = ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
    for name in tried:
        try:
            scene.render.engine = name
            return name
        except TypeError:
            continue
    stop("settings", f"this Blender has no {wanted} engine")


def device(scene, wanted):
    """Cycles on a GPU when one is there and wanted; the CPU otherwise. Says which."""
    if wanted == "cpu":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        found = [d for d in prefs.devices if d.type == kind]
        if found:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return f"GPU ({kind}: {', '.join(d.name for d in found)})"
    if wanted == "gpu":
        stop("settings", "no GPU that Cycles can use was found")
    scene.cycles.device = "CPU"
    return "CPU"


def linear(c):
    """A screen (sRGB) colour value as light."""
    c = min(max(float(c), 0.0), 1.0)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def imported(path):
    kind = os.path.splitext(path)[1].lower()
    try:
        if kind in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=path)
        else:
            bpy.ops.wm.usd_import(filepath=path)
    except RuntimeError as error:
        stop("scene", f"Blender could not read {os.path.basename(path)}: {error}")


def own_range(scene, path):
    """The frames the scene's animation covers.

    A USD stage says its own range, which the importer sets on the scene (a still stage's one frame, often 0),
    and its animation may live in caches rather than in actions. A glTF's range is its actions', or frame 1
    alone when nothing moves.
    """
    if os.path.splitext(path)[1].lower() not in (".glb", ".gltf"):
        return int(scene.frame_start), int(scene.frame_end)
    spans = [a.frame_range for a in bpy.data.actions]
    if not spans:
        return 1, 1
    return int(min(s[0] for s in spans)), int(max(s[1] for s in spans))


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = JOB["fps"], 1
    imported(JOB["scene"])
    cameras = [o for o in scene.objects if o.type == "CAMERA"]
    if not cameras:
        stop("scene", "the scene has no camera to render from")
    scene.camera = scene.camera or cameras[0]
    notes = []
    if not any(o.type == "LIGHT" for o in scene.objects):
        notes.append("the scene has no lights, so only what glows or the world's colour is seen")

    said = engine_named(scene, JOB["engine"])
    if said == "CYCLES":
        notes.append("Cycles on the " + device(scene, JOB["device"]))
        if JOB["samples"]:
            scene.cycles.samples = JOB["samples"]
    elif JOB["samples"]:
        scene.eevee.taa_render_samples = JOB["samples"]

    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = JOB["width"], JOB["height"], 100
    render.use_file_extension = True
    shot = render.image_settings
    if JOB["format"] == "exr":
        shot.file_format, shot.color_depth, shot.exr_codec = "OPEN_EXR", "32", "ZIP"
    else:
        shot.file_format, shot.color_mode, shot.color_depth = "PNG", "RGB", "8"

    # The world: an HDRI that lights the scene, when one is set, and a colour behind everything, when the scene
    # says one (a scene exported from Vim3D does). With both, the camera sees the colour and everything else the
    # HDRI: its light and its reflections. The scene's colours are the screen's (sRGB), so with a colour behind,
    # the picture is shown as the screen would, in Blender's Standard view, and a brand colour comes out as itself.
    behind = [linear(c) for c in tuple(scene["background"])[:3]] + [1.0] if "background" in scene.keys() else None
    if JOB.get("world") or behind:
        world = bpy.data.worlds.new("world")
        world.use_nodes = True
        tree = world.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("ShaderNodeOutputWorld")
        shown = None
        if JOB.get("world"):
            try:
                picture = bpy.data.images.load(JOB["world"])
            except RuntimeError as error:
                stop("settings", f"Blender could not read the world {os.path.basename(JOB['world'])}: {error}")
            env = tree.nodes.new("ShaderNodeTexEnvironment")
            env.image = picture
            where = tree.nodes.new("ShaderNodeTexCoord")
            turn = tree.nodes.new("ShaderNodeMapping")
            turn.inputs["Rotation"].default_value[2] = math.radians(JOB.get("world_rotation") or 0.0)
            tree.links.new(where.outputs["Generated"], turn.inputs["Vector"])
            tree.links.new(turn.outputs["Vector"], env.inputs["Vector"])
            lit = tree.nodes.new("ShaderNodeBackground")
            strength = JOB.get("world_strength")
            lit.inputs["Strength"].default_value = 1.0 if strength is None else float(strength)   # 0 is dark
            tree.links.new(env.outputs["Color"], lit.inputs["Color"])
            shown = lit
            notes.append(f"lit by {os.path.basename(JOB['world'])}")
        if behind:
            solid = tree.nodes.new("ShaderNodeBackground")
            solid.inputs["Color"].default_value = behind
            if shown is None:
                shown = solid
            else:
                seen = tree.nodes.new("ShaderNodeLightPath")
                mix = tree.nodes.new("ShaderNodeMixShader")
                tree.links.new(seen.outputs["Is Camera Ray"], mix.inputs["Fac"])
                tree.links.new(shown.outputs["Background"], mix.inputs[1])
                tree.links.new(solid.outputs["Background"], mix.inputs[2])
                shown = mix
            scene.view_settings.view_transform = "Standard"
            notes.append("colours are the screen's, as Vim3D's are: Blender's Standard view")
        tree.links.new(shown.outputs[0], out.inputs["Surface"])
        scene.world = world
    if JOB.get("motion_blur"):
        render.use_motion_blur = True
        notes.append("motion blur on")

    first, last = JOB["start"], JOB["end"]
    if first is None:
        first, last = own_range(scene, JOB["scene"])
        if last - first + 1 > JOB["limits"]["frames"]:
            stop("limit", f"the scene runs {last - first + 1} frames, more than the {JOB['limits']['frames']} "
                          "allowed: say which with --frames")
    say(range=[first, last], engine=said, notes=notes)

    # The job's channels, keyed on the scene as properties a driver can read, one value a frame from the first.
    for name, values in (JOB.get("channels") or {}).items():
        for k, value in enumerate(values):
            scene[name] = float(value)
            scene.keyframe_insert(f'["{name}"]', frame=first + k)

    written = 0
    for frame in range(first, last + 1):
        began = time.time()
        scene.frame_set(frame)
        render.filepath = os.path.join(JOB["frames"], "frame_{:06d}".format(frame))
        bpy.ops.render.render(write_still=True)
        path = render.filepath + "." + JOB["format"]
        if not os.path.isfile(path):
            stop("frames", f"Blender wrote no picture for frame {frame}", frame)
        written += os.path.getsize(path)
        say(frame=frame, path=path, seconds=round(time.time() - began, 3))
        if written > JOB["limits"]["bytes"]:
            stop("limit", f"the frames passed {JOB['limits']['bytes']} bytes at frame {frame}", frame)


try:
    main()
except SystemExit:
    raise
except Exception as error:  # anything Blender raised: told in the same shape as everything else
    stop("renderer", f"{type(error).__name__}: {error}")
