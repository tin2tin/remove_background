# Remove Background for Blender 5.x (Video Sequence Editor)

A Blender 5.x port of [tin2tin/remove_background](https://github.com/tin2tin/remove_background): remove the background from a Movie or Image strip in the Video Sequencer using AI segmentation, without pip-installing anything into Blender.

![Blender](https://img.shields.io/badge/Blender-5.0%2B-orange) ![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue)

## Features

- **Strip ▸ Remove Background** on a selected Movie or Image strip.
- **One-click environment installer**: click a button in the Preferences panel to create a virtual environment and install all required Python packages automatically. Before you start, it shows the estimated download/installed size and where the packages and AI models will be stored. Falls back to downloading [`uv`](https://github.com/astral-sh/uv) (a self-contained binary that bundles its own CPython) if the built-in ``venv`` module is unusable.
- AI subject/background segmentation with [`rembg`](https://github.com/danielgatis/rembg) in a separate Python environment (no administrator rights, no changes to Blender's bundled Python).
- Soft-mask tightening + foreground colour decontamination, so there is no pale halo on a uniform backdrop.
- Keeps the source strip (muted) and adds the transparent PNG sequence above it, copying transform, crop, blend mode, colour settings and timing.
- Preserves audio with a sound strip when the source movie has audio.
- Runs in the background: Blender stays responsive, progress is shown in the status bar with a clickable **Cancel** button (also **Strip ▸ Cancel Background Removal**).
- **Device** choice: *Auto (GPU if available)*, *GPU (NVIDIA CUDA)* or *CPU*.
- Separate **Install NVIDIA CUDA Build** button in Preferences — installs `onnxruntime-gpu` instead of the CPU build.

## Requirements

- Blender **5.0+** (developed and tested with 5.3.1). The original add-on used the removed `sequence_editor.sequences` API; this version uses `sequence_editor.strips`.
- Internet access for the initial package download: roughly **210 MB download / 430 MB installed** for the CPU build, or **~345 MB / ~850 MB** with the CUDA build, plus the AI model (about 170–215 MB) fetched on first use. See [Disk usage and download locations](#disk-usage-and-download-locations).

## Installation

### 1. Install the add-on

Install the add-on zip in Blender: **Edit ▸ Preferences ▸ Add-ons ▸ dropdown ▸ Install from Disk…**, then enable **Remove Background**.

### 2. Create the worker environment (one-click installer)

Open the add-on preferences (scroll down inside Preferences → Search "Remove Background") and click the orange **"Install / Update Worker Environment"** button.

- The installer detects the Python interpreter bundled with Blender.
- Creates a virtual environment at `~/.remove_background/venv` (on Windows `%USERPROFILE%\.remove_background\venv`).
- Installs `rembg`, `onnxruntime`, `pillow`, `numpy` and `av` into that venv.
- Automatically writes the resolved Python path back to the preference field.
- Shows estimated download/installed sizes and the install/model locations before you click Install (also shown in the **Environment Not Ready** dialog and the **Storage Locations** box).

If the built-in Python `venv` module is unavailable the installer downloads [`uv`](https://astral.sh/) (a standalone binary) which fetches its own CPython and runs everything — so this works even when no Python is installed on the system. That fallback adds about 50 MB download / 160 MB installed (`~/.remove_background/uv_bin` plus uv's managed Python).

For GPU acceleration, use the separate **"Install NVIDIA CUDA Build"** button in the Preferences panel to install `onnxruntime-gpu` instead of the CPU build.

### 3. Manual alternative (if you prefer)

If you'd rather manage the environment yourself (for example to pin specific versions):

```powershell
uv venv "$env:USERPROFILE\.remove_background\venv" --python 3.12
uv pip install --python "$env:USERPROFILE\.remove_background\venv\Scripts\python.exe" rembg onnxruntime pillow numpy av
```

On Linux/macOS use `~/.remove_background/venv/bin/python`; any Python 3.10+ environment with those packages works too, and the path can be changed in the add-on preferences.

### Disk usage and download locations

Sizes are approximate (measured December 2026 on Windows x64 with Python 3.12; other platforms and package versions will differ). The Preferences panel and the **Environment Not Ready** dialog show the same estimates for the build and AI model you have selected.

| Component | Download | Installed on disk | Location |
| --- | --- | --- | --- |
| Worker packages, CPU build | ~210 MB | ~430 MB | `~/.remove_background/venv` |
| Worker packages, CUDA build (`onnxruntime-gpu`) | ~345 MB | ~850 MB | `~/.remove_background/venv` |
| `uv` fallback (only if no usable Python is found) | +~50 MB | +~160 MB | `~/.remove_background/uv_bin` + uv-managed Python |
| AI model `u2net_human_seg` (default) | ~168 MB | ~168 MB | `~/.rembg` (or `~/.u2net`), downloaded on first use |
| AI model `u2net` | ~176 MB | ~176 MB | same |
| AI model `birefnet-general-lite` | ~214 MB | ~214 MB | same |

- On Windows the default install location is `%USERPROFILE%\.remove_background\venv`. The installer always targets that folder and writes the resolved Python path to the **Python Executable** field when it finishes; a custom interpreter/environment can still be set there manually.
- Package downloads pass through pip's or `uv`'s temporary download cache and are then installed into the venv folder above.
- AI models are downloaded on first use into `~/.u2net` if that folder already exists, otherwise into `~/.rembg`; set the `U2NET_HOME` environment variable to override the location.

### Using the addon

Select a Movie or Image strip in the Video Sequencer and choose **Strip ▸ Remove Background** (or F3 ▸ *Remove Background*). The transparent frames are written to `<source folder>/<name>_nobg_frames/` (or a chosen output folder), and a new `Removed_Background_<strip>` image strip is added above the source. The source strip is muted but kept as a backup.

While the job runs, the status bar shows the frame progress and a **Cancel** button. The job can also be cancelled from **Strip ▸ Cancel Background Removal**.

When you run **Remove Background** and the environment is not ready, a dialog appears offering to open the Preferences panel directly to the Install button — no need to navigate menus manually.

## Preferences

- **AI Model**
  - `u2net_human_seg` — people, fast (~0.6 s/frame on CPU, default)
  - `birefnet-general-lite` — finer hair, slow (~15–25 s/frame on CPU)
  - `u2net` — general objects, fast
- **Device**
  - *Auto (GPU if available)* — default; uses CUDA when `onnxruntime-gpu` provides `CUDAExecutionProvider`, otherwise CPU
  - *GPU (NVIDIA CUDA)* — forces GPU; errors clearly if CUDA is unavailable
  - *CPU*
- **Python Executable** — path to the external worker environment (set automatically by the installer).
- **Install / Update Worker Environment (CPU)** — creates the venv and installs packages. Runs as a background job; the status bar shows progress. Click **Cancel** in the status bar to abort.
- **Install NVIDIA CUDA Build** — same as above but installs `onnxruntime-gpu` instead of the CPU build (requires an NVIDIA CUDA driver/runtime on the machine).
- **Storage Locations** — shows the dependency venv folder, the AI model cache folder, and estimated sizes for each; both install areas show the estimated download/installed size before you start.

## GPU (NVIDIA / CUDA)

With **Device = Auto** (default), the worker checks `onnxruntime.get_available_providers()` and uses `CUDAExecutionProvider` when available, falling back to CPU at runtime if CUDA cannot start.

For GPU acceleration, click **"Install NVIDIA CUDA Build"** in the Preferences panel, OR do it manually:

```powershell
uv pip uninstall --python "$env:USERPROFILE\.remove_background\venv\Scripts\python.exe" onnxruntime
uv pip install --python "$env:USERPROFILE\.remove_background\venv\Scripts\python.exe" onnxruntime-gpu
```

If **GPU** is forced but CUDA is not available, the job stops with an error explaining what to install. If **Auto** is selected and CUDA fails to initialise, the worker logs the reason and falls back to the CPU.

## How it works

1. The add-on snapshots the selected strip and writes a job file.
2. A background Blender timer polls a worker process in the external Python environment (the worker script is copied into the output folder so it is readable on Microsoft Store Blender installs, where packaged AppData paths are not readable by external interpreters).
3. The worker decodes the used frames with PyAV, predicts a mask with `rembg` on onnxruntime (CUDA or CPU), tightens the alpha with a smoothstep remap, unmixes the old backdrop colour from semi-transparent edge pixels when the backdrop is uniform, and saves straight-alpha RGBA PNGs.
4. When the worker reports `DONE`, the add-on adds the PNG sequence as an image strip, copies the source strip's transform/crop/timing, mutes the source, restores audio if needed, and pushes an undo step.

## Differences from the original add-on

- Uses the Blender 5.x `sequence_editor.strips` API (`strips.new_image`, `strips.new_sound`).
- `rembg` runs in a separate user-managed environment instead of `pip install rembg[gpu]` into Blender's Python (no admin rights, no CUDA-only assumption).
- Adds GPU/CPU selection with CUDA auto-detection.
- Adds edge refinement and background-colour decontamination.
- Runs as a non-blocking timer job with status-bar progress and a clickable Cancel button instead of blocking the UI.
- Copies strip transform/crop/audio and mutes the original strip instead of leaving it visible below the cut-out.
- Does not support custom speed ramps/retiming or proxy-only strips exactly.
- Includes an automatic environment installer with fallback to `uv`.

## Limitations

- At most one job runs at a time.
- Very fine flyaway hairs are not individually recovered; the mask has a clean, slightly smoothed silhouette. Finer results need a heavier matting model (e.g. `birefnet-general-lite`) or manual roto.
- First use of a model downloads it into `~/.u2net` (or `~/.rembg`); subsequent runs load from cache.
- For a single still image strip, the cut-out keeps the original strip duration.

## Credits and provenance

This project is a Blender 5.x rewrite of **Remove Background** by **tintwotin** ([tin2tin/remove_background](https://github.com/tin2tin/remove_background)). The original add-on, its operator name (`vse.remove_background`) and its menu placement are credited to the original author.

At the time of writing (2026-12-28) the upstream repository contains only `README.md` and `__init__.py` and has **no license file**. This port is an independent Blender 5.x implementation of the same idea (no upstream code is copied verbatim), and the code was written using AI under the maintainer's direction and testing; see [CREDITS.md](CREDITS.md) for details. If you are the original author and would like changes or would prefer this not be published here, please open an issue.

`rembg` and the segmentation models are separate projects by their respective authors; they are not bundled with this add-on.

## License

The code in this repository is released under the **GNU General Public License v3.0 or later** (GPL-3.0-or-later). See [LICENSE](LICENSE).
