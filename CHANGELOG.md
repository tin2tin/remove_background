# Changelog

## 1.4.0
- **Size and location estimates**: the Preferences installer, the "Environment Not Ready" dialog and the Storage Locations box now show estimated download/installed sizes for the CPU and CUDA builds, the `uv` fallback and the selected AI model, plus where the worker environment and AI model cache are stored.
- Long messages in the "Environment Not Ready" dialog and error popups now wrap onto multiple lines instead of being truncated with an ellipsis.
- Fixed the missing `_uv_platform_info()` helper used by the `uv` fallback installer.

## 1.3.0
- **Automatic environment installer**: click **"Install / Update Worker Environment"** in Preferences to create a virtual environment and install all required packages (rembg, onnxruntime, pillow, numpy, av) — path is saved automatically.
- **One-click NVIDIA CUDA install**: checkbox **"Install NVIDIA CUDA build"** installs `onnxruntime-gpu` alongside the other packages for GPU acceleration.
- **uv fallback**: when Blender's bundled `venv`/`pip` are unusable, the installer downloads [`uv`](https://astral.sh/) (a standalone binary) which fetches its own CPython and creates the environment — works even without system Python.
- **Manual-only prompt**: running **Strip ▸ Remove Background** without a ready environment shows a dialog with an "Install Here" button instead of auto-installing.
- Environment verification on load (`import rembg, onnxruntime, PIL, numpy, av`).
- Cancel operator for background installation jobs (status bar).

## 1.2.0
- Status bar job feedback with a clickable **Cancel** button (custom status-bar draw).
- New **Device** preference: *Auto (GPU if available)* (default), *GPU (NVIDIA CUDA)*, *CPU*.
- Worker selects `CUDAExecutionProvider` when available; Auto falls back to CPU if CUDA cannot start; forced GPU reports a clear error when CUDA is missing.
- Added README/CREDITS/license/provenance for the Blender 5.x port.

## 1.1.0
- Blender 5.x `sequence_editor.strips` port (replaces removed `sequences` API).
- External Python worker environment (rembg, onnxruntime, Pillow, numpy, PyAV) instead of installing into Blender's Python.
- Timer-based background job runner with status-bar progress and Cancel operator.
- Smoothstep alpha tightening and uniform-backdrop colour decontamination.
- Preserves transform/crop/blend/timing and audio; mutes the source strip.
- Stages worker script in the output folder for Microsoft Store Blender installs.

## 1.0.0
- Initial Blender 5.x port of tin2tin/remove_background.
