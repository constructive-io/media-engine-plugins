"""A scene for the tests, written by hand as a glTF binary: a cube that turns, a lamp and a camera."""

import json
import math
import struct
from pathlib import Path

_FACES = ((0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0))


def glb(target: Path, frames: int = 3, fps: int = 30) -> Path:
    """Write the scene to `target`: the cube turns over `frames` frames, keyed at 0, 1/fps, ... seconds."""
    positions, normals = [], []
    for normal in _FACES:
        axis = next(k for k in range(3) if normal[k])
        u, v = [k for k in range(3) if k != axis]
        for a, b in ((-2, -2), (2, -2), (2, 2), (-2, -2), (2, 2), (-2, 2)):
            point = [0.0, 0.0, 0.0]
            point[axis], point[u], point[v] = 2.0 * normal[axis], float(a), float(b)
            positions += point
            normals += [float(n) for n in normal]
    times = [k / fps for k in range(frames)]
    turns = [value for k in range(frames) for value in
             (0.0, math.sin(math.radians(15 * k) / 2), 0.0, math.cos(math.radians(15 * k) / 2))]
    parts = [struct.pack(f"<{len(values)}f", *values) for values in (positions, normals, times, turns)]
    views, offset = [], 0
    for k, part in enumerate(parts):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(part), **({"target": 34962} if k < 2 else {})})
        offset += len(part)
    document = {
        "asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"name": "cube", "nodes": [0, 1, 3], "extras": {"background": [0.05, 0.05, 0.08, 1.0]}}],
        "nodes": [{"name": "cube", "mesh": 0},
                  {"name": "lamp", "translation": [6.0, 10.0, -8.0], "children": [2]},
                  {"name": "lamp-light", "extensions": {"KHR_lights_punctual": {"light": 0}}},
                  {"name": "Cam0", "camera": 0, "translation": [0.0, 4.0, -12.0],
                   "rotation": [0.0, 0.9870874576374967, 0.16018224300696726, 0.0]}],
        "cameras": [{"type": "perspective", "name": "Cam0",
                     "perspective": {"yfov": math.radians(45), "aspectRatio": 16 / 9, "znear": 0.1, "zfar": 500.0}}],
        "meshes": [{"name": "cube", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "material": 0}]}],
        "materials": [{"name": "red", "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [0.79, 0.07, 0.03, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.22}}],
        "extensions": {"KHR_lights_punctual": {"lights": [
            {"name": "lamp", "type": "point", "color": [1.0, 1.0, 1.0], "intensity": 80000.0}]}},
        "extensionsUsed": ["KHR_lights_punctual"],
        "animations": [{"name": "turn", "samplers": [{"input": 2, "output": 3, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 36, "type": "VEC3", "min": [-2.0] * 3, "max": [2.0] * 3},
            {"bufferView": 1, "componentType": 5126, "count": 36, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": frames, "type": "SCALAR",
             "min": [struct.unpack("<f", struct.pack("<f", times[0]))[0]],
             "max": [struct.unpack("<f", struct.pack("<f", times[-1]))[0]]},
            {"bufferView": 3, "componentType": 5126, "count": frames, "type": "VEC4"}],
        "bufferViews": views, "buffers": [{"byteLength": offset}],
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(parts)
    target.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary))
                       + struct.pack("<II", len(text), 0x4E4F534A) + text
                       + struct.pack("<II", len(binary), 0x004E4942) + binary)
    return target
