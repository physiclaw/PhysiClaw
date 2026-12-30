# PhysiClaw hardware

Use the sourcing guide to order parts and the assembly manual to put the rig
together. You can read both online or download the finished files without
installing CAD tools.

| Resource | What it contains |
| --- | --- |
| Assembly manual · [English](https://docs.physiclaw.ai/en/hardware/manual/) · [中文](https://docs.physiclaw.ai/zh/hardware/manual/) | Illustrated assembly steps |
| Sourcing guide · [English](https://docs.physiclaw.ai/en/hardware/sourcing-guide/) · [中文](https://docs.physiclaw.ai/zh/hardware/sourcing-guide/) | Purchasing list, suppliers and ordering notes |
| [GitHub releases](https://github.com/physiclaw/PhysiClaw/releases) | Hardware release tags start with `physiclaw-hardware-v`. Each bundle includes offline guides, the assembled frame STEP model, custom parts and frame drawings. |

## Generate files locally

Install [uv](https://docs.astral.sh/uv/) on macOS, Windows or Linux. The
`make` commands also require GNU Make. PDF generation uses Chrome or
Chromium by default. Run the commands from the repository root.

To generate the assembly manuals and sourcing guides, run `make manual`.
It builds the assembly models and illustrations first, then the manuals
(HTML and PDF), then the sourcing guides (HTML), in English and Chinese.
Run `make hw-drawing` separately for the frame cut-and-drill drawings.
Subsequent builds reuse valid cached CAD outputs. Without Make, run the
three stages of `make manual` in order and stop if one fails.

```sh
uv run --locked --group cad python -m hardware build
uv run --locked python -m hardware manual --pdf
uv run --locked python -m hardware sourcing
```

The default output directory is `hardware/output/`. Use these targets for
individual builds.

| Task | Command |
| --- | --- |
| Build assembly STEP models and SVG illustrations | `make hw-build` |
| Build the assembly manuals from existing illustrations | `make hw-manual-pdf` |
| Build the sourcing guides | `make hw-sourcing` |
| Build the frame cut-and-drill drawings (HTML and PDF) | `make hw-drawing` |
| Package custom parts for 3D printing | `make hw-print` |
| Build one assembly step and its cumulative parts list | `make hw-step ARGS=belt_20_clamp` |
| Include a cumulative parts list for each step | `make hw-build ARGS=--bom` |
| Limit the CAD build to one worker to reduce memory use | `make hw-build ARGS="--jobs 1"` |

Run `make hw-help` for all hardware targets or
`uv run --locked python -m hardware --help` for the Python CLI.

### PCW-MC board holder

PCW-MC-01 and PCW-MC-R5 use the same [mounting rail](parts/custom/mc_pcb_holder.py).
Export it separately from the `make hw-print` package.

```sh
uv run --locked --group cad python -m hardware.parts.custom.mc_pcb_holder
```

The file `hardware/output/step/mc_pcb_holder_x2.step` contains one rail.
Print two copies per board.

### Assembly video and stills

Install Blender 5.x. The build checks `PATH` first, then the standard
installation directories on macOS, Windows and Linux. To use a specific
installation, set `BLENDER` to the full path of the executable
(`blender.exe` on Windows).

For video, install FFmpeg with the `libx264` encoder and make sure
`ffmpeg` and `ffprobe` are on `PATH`.

Test the setup with `make video ARGS=24` or the equivalent command
below. Chapter 24 renders the three-second end card without building the
CAD model. The first video build also generates the full soundtrack.

```sh
uv run --locked --group cad python -m hardware blender --video 24
```

`make video` runs `make hw-video` at 540p. `make video-hd` selects 1080p.
Both default to high quality at 24 fps.

| Task | 540p | 1080p |
| --- | --- | --- |
| Render the full video | `make video` | `make video-hd` |
| Render chapter 10 | `make video ARGS=10` | `make video-hd ARGS=10` |
| Preview chapter 10 at low quality | `make video ARGS="10 --quality low"` | `make video-hd ARGS="10 --quality low"` |
| Join existing clips | `make video ARGS=--join` | `make video-hd ARGS=--join` |
| Render stills from chapter 23 | `make hw-blender ARGS=--pictures` | `make hw-blender ARGS="--pictures --resolution 1080p"` |

At either resolution, `--quality high` uses up to 64 samples per pixel and
adds motion blur to animation. `--quality low` uses 6 samples without motion
blur. The end card uses 64 samples in both modes.

The build saves clips and `PhysiClaw-assembly.mp4` in
`hardware/output/blender/<resolution>/<quality>/` and stills in its
`pictures/` subdirectory.

**To resume, rerun the same command without `--force`.** Keep
`hardware/output/blender/` and its `.cache/` folder intact. The build reuses
completed chapters and frames when the scenes and render settings match.

- `--force` rebuilds the selected scenes and renders every frame again.
- `--join` uses all 24 clips at the selected resolution and quality. Render
  any changed chapters first.
- `VERBOSE=1` shows Blender logs. `NO_COLOR=1` disables terminal colors.

Run `make hw-blender ARGS=--list` to see chapter numbers, titles and durations.
Use `make hw-blender` to build all editable scenes in `scenes/`, or
`make hw-blender ARGS=23` for the assembled machine. See the
[Blender source guide](blender/README.md) to edit a chapter.

The command-line renderer uses Apple Metal or NVIDIA OptiX when available
and falls back to the CPU. It reports the selected device without changing
Blender's saved preferences. Generated `.blend` files default to the CPU.

## Where to make changes

| What to change | Start here |
| --- | --- |
| A part's shape | [Standard parts](parts/standard/) or [custom parts](parts/custom/) |
| A dimension used by both CAD and documents | The specification beside the model. For example, [the MGN9H rail specification](parts/standard/mgn9h_spec.py) supplies mounting-hole positions for CAD and fastener counts for the guides. |
| An assembly step or one of its illustrations | [Procedures](assembly/procedures/) define the assembly. [Annotations](assembly/annotation/) add figure highlights and callouts. The procedure filename identifies the step in exports, cache entries and figure references. |
| The purchasing list, manual, sourcing guide or frame drawings | The [document source guide](documents/README.md) lists the files for each. |
| Assembly video | [Chapter files](blender/README.md#find-a-chapter), [studio lighting](blender/scene/studio.py) and [music](blender/music/) |
| Batch STEP exports | [Part exporter](parts/export.py) |
| Release packaging or verification | [Archive contents and validation](release_bundle.py) and [the release workflow](release.py) |

After changing the build pipeline, run the source checks and tests from the
repository root.

```sh
make hw-check
uv run --locked --group cad pytest tests/hardware tests/test_architecture.py
```

## Prepare and publish a hardware release

Follow the [hardware release instructions](AGENTS.md). For a release you
intend to publish, commit and push the intended changes on `main` before
preparing the bundle. Install Chrome or Chromium for the release PDFs.
Replace `X.Y` with the hardware version.

```sh
make hw-prepare HW_VERSION=X.Y
make hw-verify HW_VERSION=X.Y
```

Both commands run locally. Inspect the bundle in
`hardware/output/release/physiclaw-hardware-vX.Y/`. If the sources change,
inspect the old bundle and move it aside before preparing a new one.

Publish the verified bundle with `make hw-publish HW_VERSION=X.Y`. This
requires an authenticated GitHub CLI (`gh`) and a clean `main` checkout
matching `origin/main`. After publishing, the command triggers the docs
deployment, waits for the release marker on the new build and the production
docs site, then checks the release assets on `docs.physiclaw.ai` and
`physiclaw.ai`. By default, it checks for the marker every 15 seconds for up
to 15 minutes. Keep the terminal open until verification finishes.

### If the site check fails after publication

The GitHub release remains published. See the logs and audit reports in
`hardware/output/site-asset-report/`. If the release marker timed out, check
the build status in Cloudflare. If the expected build is live, retry the
asset check. If the deployment failed, redeploy the docs for the same version.

| Task | Command |
| --- | --- |
| Redeploy docs and check both sites | `make docs-deploy HW_VERSION=X.Y` |
| Check the published assets without redeploying | `make check-site-assets HW_VERSION=X.Y` |

Omit `HW_VERSION` from either command to use the newest published hardware
release. For timeout and polling options, run
`uv run --locked python scripts/docs_deploy.py --help`.
