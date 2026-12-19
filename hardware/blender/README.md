# Assembly video sources

See the [hardware guide](../README.md#assembly-video-and-stills) for setup
and rendering commands. Edit the Python sources to make lasting changes.
Rebuilding a scene overwrites edits to the generated `.blend` file.

## Find a chapter

In chapter 01, [opener.py](animation/opener.py) controls the stylus tap
and the camera zoom. The build prepares chapter 02 first because its
opening frame appears on the [phone display](bake/display.py).

Chapter 24 is a three-second end card. It reuses the [crab and wordmark](artwork.py)
from the phone display. Run `make video ARGS=24` to render the card
at 540p without building the assembly model.

| Chapters | Assembly steps | Part motion | Camera shots |
| --- | --- | --- | --- |
| 02–09 | Frame, feet, idlers, motors and pulleys | [motion/frame.py](animation/motion/frame.py) | [shots/frame.py](animation/shots/frame.py) |
| 10–18 | Rails, gantry, belts and stylus | [motion/gantry.py](animation/motion/gantry.py) | [shots/gantry.py](animation/shots/gantry.py) |
| 19–23 | Phone bed, controller, wiring and webcam | [motion/finishing.py](animation/motion/finishing.py) | [shots/finishing.py](animation/shots/finishing.py) |

## Edit and preview chapter 10

- Edit `y_rails()` in [motion/gantry.py](animation/motion/gantry.py) to change
  how the Y rails move onto the frame.
- Set the camera angles in the two `view()` calls that use `depart` and
  `arrive` in [shots/gantry.py](animation/shots/gantry.py).
- Adjust `RAIL_TRANSFER` in [timing.py](animation/timing.py) to change when
  the rails and camera start and stop moving together.

From the repository root, list the chapters and build the scene.

```sh
make hw-blender ARGS=--list
make hw-blender ARGS=10
```

Open `hardware/output/blender/scenes/chapter-10.blend` in Blender and play
the timeline. The build reuses the scene if its inputs and the saved file
are unchanged.

For a quick preview, run `make video ARGS="10 --quality low"`. Open
`hardware/output/blender/540p/low/chapter-10.mp4` to check the motion.

## Shared settings

| What to change | Source |
| --- | --- |
| Chapter titles, durations and cuts | [chapters.py](chapters.py) |
| Overview angle, framing and camera movement | [Camera calculations](animation/camera.py) and [shot definitions](animation/shots/__init__.py) |
| Lighting, exposure and inspection views | [Studio](scene/studio.py) |
| Camera and work surface keyframes | [Chapter animation](bake/chapter.py) |
| Part IDs and movement | [Part list](parts.py) and [motion controls](animation/motion/tracks.py) |
| Materials and surface finishes | [Material definitions](scene/materials.py) and [CAD part assignments](scene/solids.py) |
| Belts, tubing and wiring | [Shared paths](paths.py), [installed harness](scene/harness.py) and [animation](bake/routing.py) |
| Phone dimensions and geometry | [Dimensions](animation/handset.py) and [phone model](scene/phone.py) |
| Soundtrack | [Chords, melodies and cues](music/arrangement.py), [performance](music/score.py), [instruments](music/synthesis.py) and [stereo mix](music/mix.py) |

Chapters 01 and 24 use local seconds. For chapters 02–23, `Chapter.times()` maps each
chapter's frames to a shared assembly timeline.

Specify positions and distances in millimetres and camera angles in degrees.
Pass the number of turns to `Motion.spin()` (`0.25` for 90°). The motion
track stores the angle in radians.

## Edit the music

*Four Corners* opens with F♯, A, E and D. Each `Phrase` in
[the arrangement](music/arrangement.py) has four bars, one chord per bar.
The melody and its optional answer both count beats from the start of the
phrase. Each note pairs a beat offset with a MIDI pitch. For example,
`(8.5, 69)` plays A4 half a beat into bar three.

[The performance](music/score.py) assigns two instruments to each style
and shapes each note to leave room for the next. The tempo adjusts to fit
whole phrases between cues. For example, `cue(23)` starts at the cut to
chapter 23 and `cue(23, 54.9496)` lands when the webcam seats.

The video build writes the full 48 kHz stereo score to
`hardware/output/blender/music.flac`. After a music-only change, run
`make video ARGS=--join` for 540p or `make video-hd ARGS=--join` for 1080p.
Both commands use all 24 high-quality clips and leave them unchanged.
To join low-quality clips, use `ARGS="--join --quality low"` instead.

## How the build works

[pipeline.py](pipeline.py) runs in the project's Python environment and
starts [worker.py](worker.py) inside Blender to build and render scenes.

For chapters 01 and 24, [artwork.py](artwork.py) converts SVG artwork to
PNG textures before Blender packs them into the scene. It uses
`rsvg-convert` when available on `PATH`. Otherwise, it uses `resvg-py`,
included in the `cad` dependency group. Changing the artwork or switching
SVG renderers affects only the cached scenes for chapters 01 and 24.

Chapters 01–23 share the same CAD model.

1. [cad.py](cad.py) exports the parts and their installed positions to
   `cad.npz`. [scene/build.py](scene/build.py) creates a shared `parts.blend`
   and records each part's bounds in `bounds.npy`.
2. [timeline.py](animation/timeline.py) computes part motion. The camera
   follows one continuous track across chapters 02–23 so adjacent shots
   line up at each cut. The pipeline writes each chapter's data to `poses.npz`.
3. [bake/chapter.py](bake/chapter.py) applies the motion and camera tracks
   to the parts and saves an editable Blender scene.

[scene/render.py](scene/render.py) renders stills or video frames on
request. [video.py](video.py) encodes the frames, adds music and joins
the chapters.
