# Third-party notices

ComfyUI-LATO2 vendors LATO.2's inference code in `vendor/LATO.2` (MIT, pinned to the tested commit). Its model
weights are downloaded from Hugging Face on first use; DINOv2 and PyTorch are supplied by ComfyUI or downloaded by
`torch.hub`. Each keeps its own license. Parts of this repository follow other projects' code:

## TRELLIS.2 o-voxel (MIT)

`runners/portable.py` reimplements the voxel marking of `mesh_to_flexible_dual_grid` (o-voxel's
`src/convert/flexible_dual_grid.cpp`, `intersect_qef`) in NumPy, step for step, so that it returns the same voxels.

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

## LATO.2 (MIT)

`vendor/LATO.2` is LATO.2's inference source code at commit `fbb1f5a5755e6db8700cf6922fd506830b7cdccd` (dataset,
models, modules, scripts and utils; the repository's README, LICENSE and setup script are kept or omitted as noted
there). `runners/white_model_render.py` reproduces the camera, crop, colours and light direction of LATO.2's
`WhiteModelRenderer` (`dataset/mesh_render.py`); `runners/lato2_runner.py` drives LATO.2's own inference script.

## spconv (Apache-2.0)

`runners/portable.py` contains a PyTorch stand-in for the small part of spconv 2.3.8 that LATO.2 inference uses
(`SparseConvTensor`, `SubMConv3d`, `SparseConv3d`), matching its API, weight layout and conv1x1 fast-path behaviour.
spconv is Copyright 2021 Yan Yan and licensed under the Apache License 2.0 (https://github.com/traveller59/spconv).

```
MIT License

Copyright (c) 2026 LATO.2

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

## pytorch_scatter (MIT)

`runners/portable.py`'s `scatter_mean` follows the semantics of `torch_scatter.scatter_mean`, including its index
broadcasting rule (Copyright (c) 2020 Matthias Fey, MIT License, text as above).
