# media-engine-blender

Final frames of a scene, for
[Constructive Media](https://github.com/constructive-io/media-engine), rendered
by [Blender](https://www.blender.org) with no window.

It fills the engine's `render` slot under the name `blender`, beside the
engine's own `vim3d`. They do different jobs:

- **Vim3D** (built in) is for quick previews and for scenes made by
  procedural edits: hundreds of frames a second, in OpenGL, from a scene of
  text commands.
- **Blender** (this plugin) is for final frames: Cycles or EEVEE, real light
  and shadow, from glTF or USD, at about a second a frame on a GPU.

The same Vim3D scene goes to either. For Blender the engine has Vim3D export it
to glTF first, frame for frame, and Blender renders that.

```sh
pip install ./plugins/blender-render
brew install --cask blender           # or from blender.org; found on the PATH or in /Applications

media draw shot.glb out/final --renderer blender --engine cycles --samples 64 --frames 1-240 --video
media draw stage.vim3d out/final --renderer blender --frames 0-89 --video
media draw shot.usda out/one --renderer blender --engine eevee --frames 12 --format exr
```

```
out/final: 90 frames (0 to 89) by blender (cycles) in 99.4 s
  exported from vim3d to out/final/bridge/stage.glb first
  out/final/video.mp4
  Cycles on the GPU (METAL: Apple M4 Max (GPU - 40 cores))
```

Each job leaves `frames/frame_000000.png` … (named by the frame's own number,
so a range splits across machines), `video.mp4` when asked, `job.json`, and
`result.json`: frames with their seconds, timings, notes and errors, each
error `{code, message, frame}`. The engine's
[Rendering](https://github.com/constructive-io/media-engine/blob/main/docs/ADAPTERS.md#rendering)
docs have the whole contract.

## How Blender is run

`blender -b --factory-startup -noaudio --python-exit-code 4 --python job.py`:
no window, no display, none of a person's own preferences or add-ons. `job.py`
is written once a job from [`runner.py`](./media_engine_blender/runner.py),
with the job's settings above it as JSON: nothing a job is given becomes code,
and nothing goes through a shell. The script reads the scene into an empty
Blender, takes its camera (a scene with none is refused), sets the engine,
samples, size and format, and renders each frame, saying each one as it goes.

With no frames asked for, the scene's own range is rendered: what a glTF's
animation covers (frame 1 when nothing moves), or the range a USD stage says
(a still stage's one frame). A glTF's time *t* is frame
*t* × fps. A scene whose glTF says a `background` colour (one exported from
Vim3D does) gets it as the world's colour, given as light so it shows as that colour, and the
picture in Blender's Standard view, so a brand colour comes out as itself.

The first Cycles render on a GPU compiles its kernels, which takes a few
minutes once.

## Settings

This renderer's object in the engine's render setting:

```sh
export CONSTRUCTIVE_MEDIA_EXTRA_RENDER='{"blender": {"binary": "/opt/blender/blender",
  "engine": "eevee", "device": "gpu", "limits": {"seconds": 7200, "frames": 2000, "pixels": 8294400}}}'
```

| Key | Default | What it does |
| --- | --- | --- |
| `binary` | `blender` on the PATH, then `/Applications/Blender.app` | where Blender is |
| `engine` | `cycles` | for a job that names none: `cycles` or `eevee` |
| `device` | `auto` | Cycles on `gpu`, on `cpu`, or a GPU when there is one |
| `limits` | an hour, 10000 frames, 7680x4320, 20 GB | `seconds` for the job, `frames` in it, `pixels` in a frame, `bytes` written |
| `world` | none | an HDRI (`.hdr` or `.exr`) that lights the scene and shows in its reflections, as [Poly Haven](https://polyhaven.com/hdris)'s, CC0 |
| `world_strength` | 1 | how bright the HDRI's light is |
| `world_rotation` | 0 | degrees the HDRI is turned about the vertical: where its lights and windows fall on the scene |
| `motion_blur` | false | blur what moves fast, as a camera would; it costs much more time where much moves |

## Lighting with an HDRI

An HDRI is a photograph of all the light around a place: a studio, a sky, a
room. As the world it lights the scene and shows in every reflection, which
makes simple geometry look real. A scene with a background colour of its own
(a scene from Vim3D says one) keeps that colour behind everything: the camera
sees the colour, and everything else sees the HDRI.

```sh
curl -LO https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/brown_photostudio_02_2k.hdr
export CONSTRUCTIVE_MEDIA_EXTRA_RENDER='{"blender": {"world": "brown_photostudio_02_2k.hdr",
  "world_strength": 1.4, "world_rotation": 120}, "vim3d": {"lux": 80}}'
```

Turn the HDRI with `world_rotation` and look at one frame at each turn: where
the studio's lights fall decides how the faces read. With an HDRI, turn the
bridge's own lights down (`{"vim3d": {"lux": 80}}`), so the HDRI does the
lighting.

## Tests

The tests run a stand-in for Blender that checks the script it is handed,
and, where Blender is installed (on the PATH, in `/Applications`, or as
`BLENDER`), render a cube, a camera and a light for three frames with Cycles
and with EEVEE. Without Blender those two skip and say why.

## License

GPL-3.0. Blender is GPL, and scripts that use its Python API are counted part
of it, so this plugin is GPL too, and lives here rather than in the engine.
