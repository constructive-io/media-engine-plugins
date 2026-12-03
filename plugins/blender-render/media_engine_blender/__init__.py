"""Final frames of a scene, for Constructive Media, rendered by Blender with no window.

Fills the engine's `render` slot under the name `blender`. A render job's
scene (glTF, `.glb` or `.gltf`, or USD, `.usda`, `.usd`, `.usdc` or `.usdz`)
is read into an empty Blender, rendered with Cycles or EEVEE at the size,
samples and frames the job says, and written as numbered PNG or EXR frames.
The engine checks them, encodes a video when asked, and writes the result.

    media draw shot.glb out/final --renderer blender --engine cycles --samples 64 --frames 1-240
    media draw stage.vim3d out/final --renderer blender --frames 0-89

The second is a Vim3D scene: the engine has Vim3D export it to glTF first,
and Blender renders that. Vim3D stays the quick preview, Blender makes the
final frames.

Blender is run as `blender -b --factory-startup ... --python <script>`, with
no window and none of a person's own preferences. The script is written once
a job, from `runner.py` beside this file, with the job's settings above it as
JSON: nothing a job is given becomes code, and nothing goes through a shell.

Blender is a program of its own, installed separately (blender.org, or
`brew install --cask blender`). It is found as `blender` on the PATH, in
`/Applications/Blender.app` on a Mac, or where the setting says. The
setting is this renderer's object in the engine's render setting:

    CONSTRUCTIVE_MEDIA_EXTRA_RENDER='{"blender": {"binary": "/opt/blender/blender", "engine": "eevee",
                                      "device": "gpu", "limits": {"seconds": 7200, "frames": 2000}}}'

- `binary`: where Blender is;
- `engine`: `cycles` (the default) or `eevee`, for a job that names none;
- `device`: Cycles on `gpu`, on `cpu`, or `auto` (the default: a GPU when
  Cycles finds one);
- `limits`: `seconds` for the job, `frames` in it, `pixels` in a frame and
  `bytes` written, as `render.Limits` (an hour, 10000, 8K and 20 GB);
- `world`: an HDRI (`.hdr` or `.exr`, as Poly Haven's, CC0) that lights the
  scene and is seen in its reflections, with `world_strength` (1) and
  `world_rotation` (degrees about the vertical). A scene with a background
  colour of its own keeps it behind everything: the camera sees the colour,
  the rest the HDRI;
- `motion_blur`: blur what moves fast, as a camera would (off).

Blender is GPL; scripts that use its Python API are counted part of it, so
this plugin is GPL-3.0 too, and is a plugin, not part of the engine.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from constructive_media import render
from constructive_media.adapters import Adapter, lazy
from constructive_media.render import Limits, Rendered, RenderError, RenderJob
from constructive_media.settings import Settings

__version__ = "0.1.0"
LICENSE = "GPL-3.0-only"
SLOT = "render"
DEFAULTS: dict[str, Any] = {"binary": None, "engine": "cycles", "device": "auto", "limits": None,
                            "world": None, "world_strength": 1.0, "world_rotation": 0.0, "motion_blur": False}
ENGINES = ("cycles", "eevee")
DEVICES = ("auto", "gpu", "cpu")
RUNNER = Path(__file__).with_name("runner.py")
#: How each line Blender prints for the adapter begins.
SAID = "MEDIA-RENDER "
#: Where Blender is on a Mac when it is not on the PATH.
MAC = Path("/Applications/Blender.app/Contents/MacOS/Blender")


class Blender:
    """Renders a glTF or USD scene into numbered frames with Blender, run with no window."""

    name = "blender"
    model = "blender"
    kinds = (".glb", ".gltf", ".usda", ".usd", ".usdc", ".usdz")
    formats = ("png", "exr")

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or Settings.from_env()
        self.options = render.options(self._settings, self.name, DEFAULTS)
        if self.options["engine"] not in ENGINES:
            raise RenderError("settings", f"blender's engine is {' or '.join(ENGINES)}, not {self.options['engine']!r}")
        if self.options["device"] not in DEVICES:
            raise RenderError("settings", f"blender's device is {', '.join(DEVICES)}, not {self.options['device']!r}")
        self.limits: Limits = Limits.given(self.options["limits"])
        world = self.options["world"]
        if world is not None:
            held = Path(world).expanduser()
            if not held.is_file():
                raise RenderError("settings", f"blender's world {held} is not there: an HDRI, .hdr or .exr")
            self.options["world"] = str(held.resolve())
        for name in ("world_strength", "world_rotation"):
            value = self.options[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (name == "world_strength" and value < 0):
                raise RenderError("settings", f"blender's {name} is a number{' 0 or more' if name == 'world_strength' else ''}, not {value!r}")
        if not isinstance(self.options["motion_blur"], bool):
            raise RenderError("settings", f"blender's motion_blur is true or false, not {self.options['motion_blur']!r}")
        # The default first, as the render contract has it.
        self.engines = (self.options["engine"], *[e for e in ENGINES if e != self.options["engine"]])

    def binary(self) -> Path:
        named = self.options["binary"]
        on_path = shutil.which("blender")
        found = Path(named).expanduser() if named else Path(on_path) if on_path else MAC if MAC.is_file() else None
        # Whole, so it is still found once Blender is run from the job's own folder.
        found = found.resolve() if found is not None and found.is_file() else found
        if found is None or not found.is_file():
            raise RenderError("renderer", (f"{found}: no Blender there" if found else "no Blender found")
                              + ": install it from blender.org (or `brew install --cask blender`) and put it on "
                              "the PATH, or say where it is with CONSTRUCTIVE_MEDIA_EXTRA_RENDER="
                              "'{\"blender\": {\"binary\": \"/path/to/blender\"}}'")
        return found

    def script(self, job: RenderJob, *, engine: str, frames: tuple[int, int] | None) -> str:
        """The script Blender runs for `job`: `runner.py`, with the job above it as JSON."""
        told = {
            "scene": str(job.scene.resolve()), "frames": str(job.frames_dir.resolve()), "engine": engine,
            "device": self.options["device"], "width": job.settings.width, "height": job.settings.height,
            "samples": job.settings.samples, "format": job.settings.format, "fps": job.settings.fps,
            "start": frames[0] if frames else None, "end": frames[1] if frames else None,
            "limits": asdict(self.limits), "world": self.options["world"],
            "world_strength": self.options["world_strength"], "world_rotation": self.options["world_rotation"],
            "motion_blur": self.options["motion_blur"],
            "channels": {k: [float(v) for v in values] for k, values in job.channels.items()} if job.channels else None,
        }
        return (f"import json\nJOB = json.loads({json.dumps(json.dumps(told))})\n\n"
                + RUNNER.read_text(encoding="utf-8"))

    def render(self, job: RenderJob, *, engine: str, frames: tuple[int, int] | None,
               progress: Callable[[str], None] | None = None) -> tuple[list[Rendered], list[str]]:
        program = self.binary()
        job.frames_dir.mkdir(parents=True, exist_ok=True)
        made: list[Rendered] = []
        notes: list[str] = []
        error: dict[str, Any] | None = None
        with tempfile.TemporaryDirectory(prefix="blender-") as work:
            script = Path(work) / "job.py"
            script.write_text(self.script(job, engine=engine, frames=frames), encoding="utf-8")
            command = [str(program), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "4",
                       "--python", str(script)]
            try:
                ran = subprocess.run(command, cwd=work, capture_output=True, text=True,
                                     timeout=self.limits.seconds, env={**os.environ, "PYTHONNOUSERSITE": "1"})
            except subprocess.TimeoutExpired as stopped:
                ran = None
                output = stopped.stdout.decode() if isinstance(stopped.stdout, bytes) else (stopped.stdout or "")
            else:
                output = ran.stdout
            for line in output.splitlines():
                if not line.startswith(SAID):
                    continue
                said = json.loads(line[len(SAID):])
                if "frame" in said:
                    made.append(Rendered(said["frame"], Path(said["path"]), said["seconds"]))
                    if progress:
                        progress(f"frame {said['frame']} in {said['seconds']:.1f} s")
                elif "range" in said:
                    notes += said.get("notes", [])
                elif "error" in said:
                    error = said["error"]
        if ran is None:
            raise RenderError("timeout", f"Blender took longer than {self.limits.seconds:.0f} s and was stopped "
                                         f"after {len(made)} frames", made[-1].frame + 1 if made else None)
        if error:
            raise RenderError(error["code"], error["message"], error.get("frame"))
        if ran.returncode != 0:
            said = [line for line in (ran.stderr or ran.stdout or "").splitlines() if line.strip()]
            raise RenderError("renderer", f"Blender stopped (exit {ran.returncode})" + (f": {said[-1]}" if said else ""))
        return made, notes


def adapters() -> list[Adapter]:
    """What this package adds to the engine."""
    return [Adapter(
        slot=SLOT, name=Blender.name, factory=lazy("media_engine_blender:Blender"), license=LICENSE,
        summary="Final frames of a glTF or USD scene, with Cycles or EEVEE, by Blender run with no window",
    )]
