# ComfyUI-LATO2

> **TL;DR — why this fork exists.** This is a fork of [sakalond/ComfyUI-LATO2](https://github.com/sakalond/ComfyUI-LATO2)
> that removes the separate Python virtual environment and the manual `install_lato2.py` setup step. The original
> node built a second Python 3.12 / PyTorch 2.8 / CUDA 12.8 environment (with `spconv` and other compiled packages)
> and left it to the user to run an installer script, download models and configure paths. In this fork LATO.2's
> inference code is vendored, all compiled dependencies (`spconv`, `o_voxel`, `torch_scatter`, FlashAttention /
> xFormers, the offscreen renderer) are replaced with pure-PyTorch / NumPy stand-ins, and the weights plus DINOv2
> download automatically into `ComfyUI/models/lato2` on the first run. Install it like any other ComfyUI extension
> (Manager, `comfy node install`, or `git clone`), run a workflow, and it works in ComfyUI's own Python with no
> extra environment, no setup script and no CUDA-version-specific packages. Model output is unchanged (the
> pure-PyTorch `spconv` stand-in matches real `spconv` 2.3.8 numerically).
>
> **AI disclosure:** the investigation, code changes, tests, documentation and packaging in this fork were done by
> an AI coding agent (with human review and direction). The upstream project and its authors are not responsible
> for this fork.

Low-poly remeshing in ComfyUI with [LATO.2](https://github.com/LoHhhha/LATO.2): turn a dense generated mesh
(TRELLIS.2, Hunyuan3D, a scan) into a clean, artist-like low-poly mesh of 200 to 5000 vertices. Windows and Linux,
nothing to compile.

![TRELLIS.2 meshes of a well, a treasure chest, a barrel and a street lamp (top) and their LATO.2 low-poly remeshes (bottom)](docs/images/hero.png)

![More results: a car, a fire hydrant, a character and a market stall](docs/images/more_examples.png)

*Dense TRELLIS.2 meshes (top rows) and this node's results (bottom rows), at 1,200 vertices (the chest and the
market stall at 2,500).*

## What it does

LATO.2 ([paper](https://arxiv.org/abs/2607.10623)) generates a new mesh for a given shape: a *vertex flow* places
the number of vertices you ask for on the shape, and a *topology flow* connects them the way a 3D artist would. It
is not a decimator: the edges follow the form instead of the original triangles.

This node runs it inside ComfyUI and adds what a usable result needs:

- **One closed surface.** LATO.2 turns every triangle of its predicted edge graph into a face, which stacks
  overlapping faces, leaves holes and winds faces at random. The node rebuilds the faces from LATO.2's edge
  predictions: no holes, no edge shared by more than two faces, every face turned outward (below, red marks the
  back of a face).

  ![LATO.2's raw faces (left) and the rebuilt surface (right)](docs/images/surface_rebuild.png)

- **Inner walls removed first.** TRELLIS.2 meshes carry a second, inner copy of their surface and sealed interiors;
  LATO.2 would mesh both walls. A voxel flood fill from outside drops the faces nothing outside can reach.
- **Same place and size.** The result is moved back to the input's position and scale, so it can replace the source.
- **Native ComfyUI 3D types.** Connect a `MESH` (native TRELLIS.2, Hunyuan3D) or a 3D file (`Load 3D`), and get a
  `MESH` (for `Save 3D Model` and the other mesh nodes) and a 3D file (for `Preview 3D`).
- **Windows and Linux without compiling.** LATO.2 depends on CUDA extensions with no Windows builds; the node ships
  portable stand-ins for them (see [How it works](#how-it-works)).

![LATO.2 Low-Poly Remesh in ComfyUI, with Preview 3D and Save 3D Model](docs/images/comfyui_workflow.png)

## Install

You need an NVIDIA GPU with CUDA and 8 GB of VRAM, about 6 GB of free disk space for the weights and an
internet connection for the first run. There is no second Python environment and no setup script: LATO.2's code is
vendored in this repository, its compiled dependencies are replaced by the pure PyTorch stand-ins in
`runners/portable.py`, and the node runs with ComfyUI's own Python.

The node uses only ComfyUI's Python, PyTorch, NumPy and a few small pure-Python packages (`trimesh`,
`huggingface_hub`). It has no compiled extensions and no hardcoded paths, so it does not depend on a specific
PyTorch/CUDA build or a specific ComfyUI installation method (Desktop, portable, manual git install, Manager or
`comfy-cli` on Windows or Linux). Tested on Windows with ComfyUI Desktop (Python 3.13, PyTorch 2.12 cu130).

1. **Get the node.** In ComfyUI Manager, search for *LATO2* and install *ComfyUI-LATO2*; or with
   [comfy-cli](https://github.com/Comfy-Org/comfy-cli), `comfy node install comfyui-lato2`; or clone it into
   `custom_nodes`:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/declider/ComfyUI-LATO2
   ```

2. **Install the small dependencies** (if the Manager did not already): `trimesh` and `huggingface_hub` into
   ComfyUI's Python. ComfyUI Manager does this automatically; otherwise:

   ```bash
   python -m pip install -r custom_nodes/ComfyUI-LATO2/requirements.txt
   ```

3. **Restart ComfyUI and run a workflow.** On the first run the node downloads LATO.2's weights (3.4 GB) and
   DINOv2 (1.1 GB) into `ComfyUI/models/lato2` automatically, then runs. Later runs use the downloaded files.
   Run *LATO.2 Setup Check* (category `3d/LATO.2`) if you want to see where the code and weights are.

The paths can be overridden in `lato2_config.json` (see `lato2_config.example.json`) or with the environment
variables `LATO2_PYTHON`, `LATO2_REPO`, `LATO2_CKPT`, `LATO2_DINO_HUB_DIR` and `LATO2_TIMEOUT`.

To uninstall, delete `custom_nodes/ComfyUI-LATO2` and `models/lato2`.

## Use

### LATO.2 Low-Poly Remesh

| Input | |
|---|---|
| `vertex_count` | Vertices LATO.2 places, 200 to 5000; the result has about this many. |
| `seed` | LATO.2 samples its vertices and edges: another seed gives another, equally valid, layout. |
| `mesh` | A connected `MESH` or 3D file. Overrides the two inputs below. |
| `model_file` | A mesh in ComfyUI's input folder (`.glb .gltf .obj .ply .stl`, also in `input/3d`). **upload mesh** adds one. |
| `input_path` | A mesh path, absolute or relative to ComfyUI's input or output folder. Overrides `model_file`. |
| `filename_prefix` | Name of the GLB written to `output/lato2`. |
| `vflow_steps`, `tflow_steps`, `cfg` | Advanced: steps of the vertex and topology flows, and how strongly the vertex flow follows the input's rendered view. |
| `remove_inner_walls` | Advanced, on: drop the faces outside space cannot reach before remeshing. |
| `rebuild_surface` | Advanced, on: rebuild the faces into one closed surface. Off gives LATO.2's raw faces. |

| Output | |
|---|---|
| `mesh` | The low-poly mesh as a `MESH` (geometry only), for `Save 3D Model`, `Get Mesh Info` and the other mesh nodes. |
| `model_3d` | The GLB as a 3D file, for `Preview 3D` and `Save 3D`. |
| `glb_path` | The GLB's path relative to the output folder. |

The GLB is also saved to `output/lato2/`.

### Example workflows

In ComfyUI open *Browse Templates* and pick *Extensions > ComfyUI-LATO2*, or drag a file from
[`example_workflows/`](example_workflows) onto the canvas. The examples use
[`example_workflows/assets/hydrant.glb`](example_workflows/assets/hydrant.glb): add it with **upload mesh**.

| Workflow | |
|---|---|
| [`lato2_remesh_a_mesh.json`](example_workflows/lato2_remesh_a_mesh.json) | A mesh file to low-poly: `Preview 3D` and `Save 3D Model`. |
| [`lato2_vertex_counts.json`](example_workflows/lato2_vertex_counts.json) | The same mesh at 600, 1500 and 3000 vertices, side by side. |
| [`lato2_from_load_3d.json`](example_workflows/lato2_from_load_3d.json) | `Load 3D` into the node (its 3D file output). |
| [`lato2_after_trellis2.json`](example_workflows/lato2_after_trellis2.json) | Image to 3D with ComfyUI's native TRELLIS.2, then LATO.2 (needs the TRELLIS.2 models). |

![The vertex count example: 600, 1500 and 3000 vertices](docs/images/vertex_counts.png)

### Tips

- **Vertex count**: 1000 to 1500 gives the clean low-poly look of the images above for props, vehicles and
  characters; 2500 and more keeps small detail (coins, bolts, chains).
- **Not the layout you want?** Change the seed: LATO.2 samples, so every seed gives a different layout. Trying two or
  three seeds and keeping the cleanest is worth it for hero assets.
- **Textures** are not carried over: the result is new geometry. Texture it afterwards (for example with
  [StableGen](https://github.com/sakalond/StableGen) in Blender), or bake the original's texture onto it.
- **Thin parts** (slats, blades, cloth edges) are the hardest case: where LATO.2 places vertices on both sides of a
  thin part, its surfaces can cross and fold, which shows as creases.

## How it works

1. **Inner walls.** The input is voxelized and empty space is flood-filled from the border of the grid; faces that
   the outside cannot reach are dropped. Hairline gaps are closed first so the flood does not leak in, and an exact
   visibility pass keeps every face that can be seen (`runners/exterior_fill.py`, from StableGen's *Make Solid*).
2. **LATO.2.** The shape is normalized; LATO.2 renders a grey view of it for DINOv2, places the vertices (vertex
   flow) and predicts how likely each pair of vertices is to be joined (topology flow).
3. **Surface rebuild** (`runners/lato2_surface.py`). From LATO.2's edge likelihoods: the most likely triangles are
   taken first while every edge keeps at most two faces, faces do not fold onto or overlap their neighbours and
   can be wound consistently; the remaining holes are filled with minimum-area triangulations that avoid folds; a
   flood fill of the closed result's outside, weighed against keeping flat neighbours consistent (a minimum cut),
   turns every face outward.
4. **Back to the input's frame**, written as GLB.

**No compiling** (`runners/portable.py`, `runners/white_model_render.py`). LATO.2 imports `o_voxel`, `torch_scatter`,
flash-attn or xformers, and renders with Open3D; none of these has Windows builds for PyTorch 2.8, and Open3D's
offscreen renderer returns black images on servers without a display. The node uses the installed package when it
imports and a stand-in otherwise:

| Package | Stand-in | Checked against the original |
|---|---|---|
| `o_voxel` | The same scan-line voxel pass in NumPy, in the same float32/float64 arithmetic | Identical voxels on 5 meshes at grid 64 and 1024 (up to 19 million voxels) |
| `torch_scatter` | `scatter_mean` in PyTorch | Unit test |
| `spconv` | SubMConv3d (kernel 1 and 3) in PyTorch, matching spconv 2.3.8 including its conv1x1 weight layout and autocast behaviour | Unit test against dense conv3d and against spconv on GPU, plus a full run |
| flash-attn / xformers | Block-diagonal attention on PyTorch's `scaled_dot_product_attention` | Mean difference 7e-5 (bf16) |
| Open3D / nvdiffrast renderer | A NumPy rasterizer with the same camera, light and shadow test | 0.03 to 0.05 grey levels mean difference |

If xformers or flash-attn happens to be installed in ComfyUI's Python, the node uses it where available.

## Limitations

- **LATO.2 samples.** The same input and seed on another machine or GPU can give a slightly different layout.
- **Folds on thin parts.** About 10% of edges join faces that point opposite ways where LATO.2's surface folds or
  crosses itself (mostly thin parts). Each face still points outward, so renders and game engines show the surface
  correctly; tools that need a consistently wound or self-intersection-free mesh (3D printing, booleans) may not.
- **Narrow slots** (the gap between two boards) can be bridged when LATO.2 places no vertices inside them.
- **Geometry only**: no textures, UVs or materials.
- **One mesh at a time**: a `MESH` batch uses its first mesh.

## Troubleshooting

- **"LATO.2 is not available"**: *LATO.2 Setup Check* lists what is missing. Reinstall the extension (ComfyUI
  Manager or git clone) and its requirements, then restart ComfyUI.
- **The first run seems stuck at "Preparing mesh"**: that is the inner-wall removal (single-threaded CPU NumPy), not a
  hang. A 1M-face mesh takes 1 to 3 minutes; a TRELLIS.2 mesh straight from *Trellis2 VAE Decode Shape* can have
  several million faces and take several minutes, plus the voxel/render steps on the CPU. Decimating the mesh first
  (for example with ComfyUI's *Decimate Mesh*) makes it much faster.
- **Weight download fails**: the node needs `huggingface_hub` and an internet connection; run the node again to
  resume the download. Weights go to `ComfyUI/models/lato2` (about 4.5 GB including DINOv2).
- **CUDA out of memory**: LATO.2 peaks at about 7 GB of VRAM; unload other models first (ComfyUI's *Free model and
  node cache* button).
- **Speed**: a run takes 30 to 60 s on an RTX 3090 or 4080 for a typical (100k-face) input, much of it loading the
  weights (LATO.2 runs in a subprocess each time, so it holds no VRAM between runs). Very dense meshes spend most of
  their time in the CPU voxel/render/inner-wall steps.
- **Logs**: the runner's output appears in ComfyUI's console, prefixed `[LATO.2]`.
- **Manager warning "GPU/Accelerator not supported (available: CUDA, required: GPU :: NVIDIA CUDA)"**: this comes
  from the Comfy Registry compatibility metadata of the published package, not from the node's code; the node runs
  fine on CUDA. If you publish this fork, you can drop the `Environment :: GPU :: NVIDIA CUDA` classifier from
  `pyproject.toml` to silence it.

## Development

```bash
python -m pytest tests                                          # unit tests, no GPU needed
python tests/smoke_comfyui.py --server 127.0.0.1:8188 --mesh example_workflows/assets/hydrant.glb   # needs a running ComfyUI
```

## Credits and license

- [LATO.2](https://github.com/LoHhhha/LATO.2) by Hang Long, Tianhao Zhao, Junkai Lin, Youjia Zhang, Huipeng Guo,
  Rendong Liang, Jiale Xu, Jozef Hladký, Matthias Nießner, Yuanming Hu and Wei Yang (MIT). Its inference code is
  vendored under `vendor/LATO.2` at the tested commit; the weights are downloaded from
  [0x4c48/LATO.2](https://huggingface.co/0x4c48/LATO.2) on first use. Please cite their paper:

  ```bibtex
  @misc{long2026lato2factorized3dmesh,
        title={LATO.2: Factorized 3D Mesh Generation with Vertex and Topology Flow},
        author={Hang Long and Tianhao Zhao and Junkai Lin and Youjia Zhang and Huipeng Guo and Rendong Liang and Jiale Xu and Jozef Hladký and Matthias Nießner and Yuanming Hu and Wei Yang},
        year={2026},
        eprint={2607.10623},
        archivePrefix={arXiv},
        primaryClass={cs.GR},
        url={https://arxiv.org/abs/2607.10623},
  }
  ```

- [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0), downloaded by `torch.hub` on first use.
- The `o_voxel` stand-in follows TRELLIS.2's `o-voxel` (MIT); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- From [StableGen](https://github.com/sakalond/StableGen), where this node was first built. The meshes in the images
  and `example_workflows/assets/hydrant.glb` were generated with TRELLIS.2 in StableGen.

This node's code is licensed under the GPL-3.0 ([LICENSE](LICENSE)). The models keep their own licenses.
