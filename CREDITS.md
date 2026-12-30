# Credits and provenance

## Original add-on

- **Remove Background** (Blender 3.x/4.x Video Sequence Editor add-on)
- Author: **tintwotin** (GitHub: [tin2tin](https://github.com/tin2tin))
- Repository: https://github.com/tin2tin/remove_background
- Upstream files at the time of the port (2026-12-28): `README.md`, `__init__.py`
- Upstream license: **none declared** (no `LICENSE` file in the repository)

The original add-on's idea, operator name (`vse.remove_background`) and
Sequencer menu placement are credited to tintwotin. Because the upstream
repository did not include a license file, upstream code remains copyright
its author with no explicit license grant. Nothing from the upstream source
code was copied verbatim into this port; the implementation here was written
for Blender 5.x (new `sequence_editor.strips` API, external worker process,
timer-based job runner, mask refinement, GPU/CPU selection, status-bar UI).

## This repository

- Blender 5.x port and rewrite: directed and tested by **Fajar Tri Haryanto** (2026); code written using AI.
- Python worker environment packages (installed separately by the user, not bundled):
  - [`rembg`](https://github.com/danielgatis/rembg) by Daniel Gatis and contributors (MIT)
  - [ONNX Runtime](https://onnxruntime.ai/) (MIT)
  - [PyAV](https://github.com/PyAV-Org/PyAV) (BSD)
  - Pillow, NumPy (their respective licenses)
- Models downloaded by `rembg` (`u2net_human_seg`, `u2net`, `birefnet-*`, etc.) belong to their original authors and are subject to their own licenses; they are not distributed in this repository.

## Publishing / upstream etiquette

If you publish this port publicly:

1. Keep the credit to tintwotin and link to the upstream repository.
2. Keep the license and this provenance file in the repository.
3. Preferably fork `tin2tin/remove_background` on GitHub (so GitHub records the fork lineage) and open an issue or pull request upstream offering the Blender 5.x port, rather than uploading it as an unrelated original project.
4. Do not copy the upstream `__init__.py` into this repository unless the original author grants a compatible license.
