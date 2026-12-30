# Changelog

## 0.2.0

- Self-contained install: no separate Python environment and no `install_lato2.py`. LATO.2's inference code is
  vendored in `vendor/LATO.2`, runs with ComfyUI's Python, and its weights plus DINOv2 download automatically into
  `ComfyUI/models/lato2` on the first run.
- Pure PyTorch `spconv` stand-in in `runners/portable.py` (SubMConv3d kernel 1/3, matching spconv 2.3.8 weight
  layout and autocast behaviour), so no compiled or CUDA-version-specific packages are needed. Tested against real
  spconv on GPU and at full-workflow level.
- Dependencies declared in `pyproject.toml` / `requirements.txt`: `trimesh`, `huggingface_hub`.
- The fork's test suite covers the sparse conv stand-in and the automatic model check.

## 0.1.1 (2026-11-04)

- `install_lato2.py` runs the uv installed into the Python running it, or that Python's `-m uv`, before a uv on
  PATH, and never a batch-file shim. On Windows with pyenv, PATH's `uv` is pyenv-win's `uv.bat`, which passes the
  arguments through cmd: cmd read the `<` in `numpy<2.3` as an input redirection, and the environment step failed
  with "The system cannot find the file specified".

## 0.1.0 (2026-11-03)

First release.

- *LATO.2 Low-Poly Remesh*: a mesh (connected `MESH` or 3D file, a path, or a file from the input folder with an
  upload button) to a low-poly mesh of 200 to 5000 vertices; outputs a `MESH`, a 3D file and the GLB's path.
- Inner walls (TRELLIS.2's double surface, sealed interiors) are removed before remeshing.
- LATO.2's faces are rebuilt from its edge predictions into one closed surface with every face turned outward.
- *LATO.2 Setup Check*: whether the environment, code and weights are in place.
- `install_lato2.py` for Windows and Linux, with LATO.2's code and weights pinned to the tested versions; portable
  stand-ins for o_voxel, torch_scatter and flash-attn/xformers, and a CPU renderer for the conditioning view, so
  nothing is compiled.
- Example workflows, unit tests and a smoke test against a running ComfyUI.
