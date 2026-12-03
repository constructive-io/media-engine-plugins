"""The Blender adapter.

A stand-in for Blender, run as Blender is, checks the script it is handed
(that it compiles, and that the job is JSON in it and nowhere else) and
answers as the script would, so most tests run anywhere. The real tests
render a cube, a camera and a light, three frames, with real Blender, and
skip with a message when there is none.
"""

import json
import os
import shutil
import stat
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import media_engine_blender as plugin
from constructive_media import render
from constructive_media.render import RenderJob, RenderSettings, gltf
from constructive_media.settings import Settings

STAND_IN = r'''#!{python}
import json, pathlib, struct, sys, zlib
script = pathlib.Path(sys.argv[sys.argv.index("--python") + 1]).read_text()
compile(script, "job.py", "exec")
first = script.splitlines()[1]
assert first.startswith("JOB = json.loads("), first
job = json.loads(eval(first[len("JOB = json.loads("):-1]))
pathlib.Path({seen!r}).write_text(json.dumps({{"argv": sys.argv[1:], "job": job}}))
def png(path, w, h, grey):
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    rows = b"".join(b"\0" + bytes([grey]) * (3 * w) for _ in range(h))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
first, last = job["start"] if job["start"] is not None else 1, job["end"] if job["end"] is not None else 3
print("MEDIA-RENDER " + json.dumps({{"range": [first, last], "engine": "CYCLES", "notes": ["stand-in"]}}))
for n in range(first, last + 1):
    if n == {fail_at}:
        print("MEDIA-RENDER " + json.dumps({{"error": {{"code": "renderer", "message": "fell", "frame": n}}}}))
        sys.exit(3)
    path = pathlib.Path(job["frames"]) / "frame_{{:06d}}.{{}}".format(n, job["format"])
    png(path, job["width"], job["height"], n * 50 % 256)
    print("MEDIA-RENDER " + json.dumps({{"frame": n, "path": str(path), "seconds": 0.01}}))
'''


def real_blender():
    found = os.environ.get("BLENDER") or shutil.which("blender") or (str(plugin.MAC) if plugin.MAC.is_file() else None)
    return found if found and Path(found).is_file() else None


def settings_for(**blender):
    return Settings.from_env({"CONSTRUCTIVE_MEDIA_EXTRA_RENDER": json.dumps({"blender": blender})} if blender else {})


class Stand(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.scene = self.root / "cube's \"scene\"; rm -rf ~.glb"   # a name no shell should ever see
        gltf.glb(gltf.example(3), self.scene, fps=30, aspect=16 / 9)

    def blender(self, *, fail_at=-1, **options):
        program = self.root / "blender"
        program.write_text(STAND_IN.format(python=sys.executable, seen=str(self.root / "seen.json"), fail_at=fail_at))
        program.chmod(program.stat().st_mode | stat.S_IEXEC)
        return plugin.Blender(settings=settings_for(binary=str(program), **options))

    def job(self, **settings):
        return RenderJob(scene=self.scene, folder=self.root / "out",
                         settings=RenderSettings(**{"width": 64, "height": 36, **settings}))

    def test_a_job_is_json_in_the_script_and_blender_runs_with_no_window(self):
        told = render.run(self.job(start=1, end=3, samples=8, video=True), renderer=self.blender(device="cpu"))
        self.assertEqual(told["status"], "done", told["errors"])
        self.assertEqual([f["frame"] for f in told["frames"]], [1, 2, 3])
        self.assertTrue(Path(told["video"]).is_file())
        seen = json.loads((self.root / "seen.json").read_text())
        self.assertEqual(seen["argv"][:4], ["-b", "--factory-startup", "-noaudio", "--python-exit-code"])
        self.assertEqual(seen["job"]["scene"], str(self.scene.resolve()))
        self.assertEqual((seen["job"]["engine"], seen["job"]["device"], seen["job"]["samples"]), ("cycles", "cpu", 8))
        self.assertNotIn(str(self.scene), " ".join(seen["argv"]))
        self.assertIn("stand-in", told["notes"])

    def test_the_default_engine_and_the_limits_are_settings(self):
        adapter = self.blender(engine="eevee", limits={"frames": 2})
        self.assertEqual(adapter.engines, ("eevee", "cycles"))
        told = render.run(self.job(start=1, end=3), renderer=adapter)
        self.assertEqual(told["errors"][0]["code"], "limit")
        told = render.run(self.job(start=1, end=1, format="exr"), renderer=self.blender())
        self.assertEqual(told["status"], "done", told["errors"])
        for wrong in ({"engine": "workbench"}, {"device": "tpu"}, {"limits": {"seconds": -1}}, {"speed": 2}):
            with self.subTest(wrong=wrong), self.assertRaises(render.RenderError):
                plugin.Blender(settings=settings_for(**wrong))

    def test_an_hdri_world_and_motion_blur_are_settings(self):
        hdri = self.root / "studio.hdr"
        hdri.write_bytes(b"#?RADIANCE\n")
        told = render.run(self.job(start=1, end=1), renderer=self.blender(world=str(hdri), world_strength=1.5,
                                                                          world_rotation=120, motion_blur=True))
        self.assertEqual(told["status"], "done", told["errors"])
        seen = json.loads((self.root / "seen.json").read_text())["job"]
        self.assertEqual((seen["world"], seen["world_strength"], seen["world_rotation"], seen["motion_blur"]),
                         (str(hdri.resolve()), 1.5, 120, True))
        for wrong in ({"world": str(self.root / "none.hdr")}, {"world_strength": -1}, {"world_rotation": "west"},
                      {"motion_blur": "yes"}):
            with self.subTest(wrong=wrong), self.assertRaises(render.RenderError):
                plugin.Blender(settings=settings_for(**wrong))

    def test_an_error_inside_blender_comes_back_in_the_contracts_shape(self):
        told = render.run(self.job(start=1, end=3), renderer=self.blender(fail_at=2))
        self.assertEqual(told["errors"], [{"code": "renderer", "message": "fell", "frame": 2}])
        told = render.run(self.job(start=1, end=1), renderer=plugin.Blender(settings=settings_for(
            binary=str(self.root / "nowhere"))))
        self.assertEqual(told["errors"][0]["code"], "renderer")
        self.assertIn("no Blender there", told["errors"][0]["message"])

    def test_a_relative_binary_is_found_from_the_jobs_folder(self):
        import os

        program = self.blender().binary()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(program.parent)
        found = plugin.Blender(settings=settings_for(binary=program.name)).binary()
        self.assertEqual(found, program.resolve())
        told = render.run(self.job(start=1, end=1), renderer=plugin.Blender(settings=settings_for(binary=program.name)))
        self.assertEqual(told["status"], "done", told["errors"])

    def test_the_engine_finds_it(self):
        self.assertEqual({(a.slot, a.name) for a in plugin.adapters()}, {("render", "blender")})
        self.assertEqual(plugin.Blender(settings=settings_for()).kinds[:2], (".glb", ".gltf"))


@unittest.skipUnless(real_blender(), "Blender is not installed here: install it (blender.org, or `brew install "
                                     "--cask blender`) and put it on the PATH, or set BLENDER, to run these")
class Real(unittest.TestCase):
    """A cube, a camera and a light, three frames, with real Blender."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.scene = self.root / "cube.glb"
        gltf.glb(gltf.example(3), self.scene, fps=30, aspect=16 / 9)

    def rendered(self, engine):
        adapter = plugin.Blender(settings=settings_for(binary=real_blender(), device="cpu"))
        return render.run(RenderJob(scene=self.scene, folder=self.root / engine,
                                    settings=RenderSettings(engine=engine, width=160, height=90, samples=4)),
                          renderer=adapter)

    def test_lit_by_an_hdri_behind_a_colour_of_its_own(self):
        """A world from a made-up HDRI: the scene's background stays as it was, and the cube is lit."""
        hdri = self.root / "sky.hdr"
        width, height = 8, 4
        hdri.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n" + bytes(
            v for _ in range(width * height) for v in (200, 200, 200, 129)))
        adapter = plugin.Blender(settings=settings_for(binary=real_blender(), device="cpu", world=str(hdri)))
        told = render.run(RenderJob(scene=self.scene, folder=self.root / "hdri",
                                    settings=RenderSettings(width=160, height=90, samples=4, start=0, end=0)),
                          renderer=adapter)
        self.assertEqual(told["status"], "done", told["errors"])
        self.assertTrue(any("lit by sky.hdr" in n for n in told["notes"]))

    def check(self, told):
        self.assertEqual(told["status"], "done", told["errors"])
        frames = [Path(f["path"]) for f in told["frames"]]
        # The scene's own range: the animation runs over frames 0, 1 and 2.
        self.assertEqual([f["frame"] for f in told["frames"]], [0, 1, 2])
        self.assertEqual(sorted(p.name for p in frames[0].parent.iterdir()), [p.name for p in frames])
        self.assertTrue(all(_size(p) == (160, 90) for p in frames))
        self.assertNotEqual(frames[0].read_bytes(), frames[1].read_bytes())
        self.assertNotEqual(frames[1].read_bytes(), frames[2].read_bytes())

    def test_three_frames_with_cycles(self):
        self.check(self.rendered("cycles"))

    def test_three_frames_with_eevee(self):
        self.check(self.rendered("eevee"))


def _size(path):
    head = Path(path).read_bytes()[:24]
    return struct.unpack(">II", head[16:24])


if __name__ == "__main__":
    unittest.main()
