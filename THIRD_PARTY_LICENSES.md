# Third-party licenses

This repository contains only Wedo's own code (Apache-2.0, see `LICENSE` and
`NOTICE`). **It contains no third-party model weights, no FLAME asset and no
code from VGGTFace or Pixel3DMM.** `scripts/setup_upstream.sh` and
`python -m ai3dskin.weights fetch` download them from their origins, print
each license first, and leave them unmodified. By running those scripts you
accept the licenses below.

> **Research use only.** The complete pipeline depends on the VGGT-1B weights
> (CC-BY-NC-4.0) and on Pixel3DMM code and weights (CC-BY-NC-4.0), so running
> it is limited to non-commercial research by those licenses. For commercial
> use, contact Wedo **and** the original model authors.

Each entry was checked at the source URL given (December 2026). "NC" marks
items whose terms restrict commercial use. Re-check before you rely on this
table: upstream terms can change.

## Models, engine code and assets (downloaded, never redistributed)

| Item | What it is used for | License | NC | Verified at |
|---|---|---|---|---|
| **VGGT-1B weights** (`model.pt`) | multi-view geometry backbone inside VGGTFace | CC-BY-NC-4.0 | **NC** | https://huggingface.co/facebook/VGGT-1B |
| VGGT code (vendored by VGGTFace in `third_party/vggt/`) | model definition loaded by VGGTFace | VGGT License v1 (custom Meta license with an Acceptable Use Policy); `layers/*` headers say Apache-2.0 (from DINOv2) | see note 1 | https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt |
| **VGGTFace** @ `ef3c7119bbf22acfed7ea9407107d09ea94668fa` | multi-view face → topology-consistent mesh (`preprocess.py`, `vggtface_infer.py`), run unmodified | MIT (© 2026 Xin Ming) | — | https://github.com/grignarder/vggtface/blob/ef3c7119bbf22acfed7ea9407107d09ea94668fa/LICENSE |
| VGGTFace template assets (`assets/flame_template.ply`, `flame_template_uvs.npy`, `boundary_indices.pkl`) | read at runtime to label mesh vertices and carry UVs | no notice in the repo; **derived from FLAME topology** | **treat as NC** (note 2) | tree at the SHA above |
| **Pixel3DMM** code @ `fcd1fa973c7715b02a8948dfc679dff53cf85924` | per-pixel UV predictor used by VGGTFace preprocessing | CC-BY-NC-4.0 | **NC** | https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/LICENSE |
| **Pixel3DMM weights** (`uv.ckpt`) | UV predictor checkpoint (Google Drive id from Pixel3DMM's `install_preprocessing_pipeline.sh`) | CC-BY-NC-4.0 (repo license; no separate weight license) | **NC** | same repo, `install_preprocessing_pipeline.sh` |
| FLAME head model | not downloaded or used directly; VGGTFace's template and Pixel3DMM's assets derive from its topology | FLAME Academic Model License: non-commercial scientific research, education or art only; registration required; no redistribution | **NC** | https://flame.is.tue.mpg.de/modellicense.html |
| facer (pyfacer) code @ `ddd35c76ff840174b8a5403ad1c1255e37b8782b`, installed with Pixel3DMM's two replacement files | face detector + parser API | MIT | — | https://github.com/FacePerceiver/facer/blob/main/LICENSE |
| facer parser checkpoint `face_parsing.farl.celebm.main_ema_181500_jit.pt` | face mask (upstream) and part channels (ours) | **no license stated**; trained on CelebAMask-HQ ("non-commercial research purposes only"); FaRL backbone pretrained on LAION-Face (no license found) | **treat as NC** | https://github.com/FacePerceiver/facer/releases/tag/models-v1, https://github.com/switchablenorms/CelebAMask-HQ |
| RetinaFace `mobilenet0.25_Final.pth` | face detector (facer) and 5-point landmarks (scale) | code MIT; weights unlicensed, trained on WIDER FACE (CC BY-NC-ND) | **treat as NC** | https://github.com/elliottzheng/face-detection, https://github.com/biubug6/Pytorch_Retinaface, http://shuoyang1213.me/WIDERFACE/ |
| timm `vit_base_patch16_224.dino` | Pixel3DMM encoder backbone, downloaded by timm at runtime | Apache-2.0 (DINO: Apache-2.0) | — | https://huggingface.co/timm/vit_base_patch16_224.dino |

Notes

1. **VGGT License / Acceptable Use Policy.** The VGGT code license allows
   commercial use but carries an Acceptable Use Policy that, among other
   things, prohibits the "unauthorized or unlicensed practice of any
   profession including … medical/health" and collecting or inferring health
   information about individuals "without rights and consents". Skin
   analysis is close to that line: use this software only on consenting
   research subjects, and never as a substitute for a licensed practitioner.
   The VGGT-1B *weights* are separately CC-BY-NC-4.0. A gated
   "VGGT-1B-Commercial" checkpoint exists under the VGGT License; this
   release neither uses nor was tested with it.
2. **FLAME-derived assets.** VGGTFace's template is a cut-out of FLAME's
   topology; whether such a derivative falls under the FLAME license is a
   legal question this project does not settle. This repository never
   copies those files; it reads them from the upstream checkout at runtime.
   FLAME 2023 Open (CC-BY-4.0) is the only FLAME variant licensed for
   commercial use; it is not what VGGTFace ships.
3. **Not used:** nvdiffrast (NVIDIA research-only license) is imported only
   by Pixel3DMM's tracking code, which this pipeline never imports.
   pytorch3d (BSD-3-Clause) is used if installed; otherwise
   `shims/pytorch3d/` (ours, Apache-2.0) provides the one function VGGTFace
   imports.
4. VGGTFace's `examples/` images have no stated license or provenance; they
   are not used or referenced here.
5. Zone definitions in `ai3dskin/texturing/zones.py` reference MediaPipe Face
   Mesh landmark index numbers (Apache-2.0,
   https://github.com/google-ai-edge/mediapipe). MediaPipe is not a
   dependency.

## Python packages (installed from PyPI)

| Package | Use | License | Verified at |
|---|---|---|---|
| numpy | everywhere | BSD-3-Clause (+ bundled 0BSD, MIT, Zlib, CC0-1.0) | https://pypi.org/project/numpy/ |
| scipy | solvers, KD-trees | BSD-3-Clause | https://pypi.org/project/scipy/ |
| opencv-python-headless | image I/O and processing | Apache-2.0 | https://pypi.org/project/opencv-python-headless/ |
| open3d (0.18) | mesh I/O, registration | MIT | https://github.com/isl-org/Open3D/blob/main/LICENSE |
| trimesh | GLB export, mesh loading | MIT | https://pypi.org/project/trimesh/ |
| matplotlib | headless renders (clay grid, posters) | Matplotlib License (PSF-based) | https://pypi.org/project/matplotlib/ |
| Pillow | image I/O | MIT-CMU | https://pypi.org/project/pillow/ |
| torch / torchvision | GPU path (and two CPU unit tests) | BSD-style (torch: Apache-2.0 AND BSD-2/3 AND MIT AND others; torchvision: BSD-3-Clause) | https://pypi.org/project/torch/, https://pypi.org/project/torchvision/ |
| pycolmap 3.10.0 (COLMAP) | bundle adjustment inside VGGTFace | BSD-3-Clause | https://pypi.org/project/pycolmap/3.10.0/, https://github.com/colmap/colmap/blob/main/LICENSE |
| largesteps 0.2.2 | mesh fitting inside VGGTFace | BSD-3-Clause | https://github.com/rgl-epfl/large-steps-pytorch/blob/master/LICENSE |
| cholespy | sparse solver for largesteps | BSD-3-Clause | https://github.com/rgl-epfl/cholespy |
| pytorch3d (optional) | `knn_points` inside VGGTFace | BSD-3-Clause | https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE |
| scikit-learn | VGGTFace nearest neighbours | BSD-3-Clause | https://pypi.org/project/scikit-learn/ |
| scikit-image | facer dependency | BSD-3-Clause | https://pypi.org/project/scikit-image/ |
| pandas | VGGTFace dependency | BSD-3-Clause | https://pypi.org/project/pandas/ |
| timm | Pixel3DMM backbone | Apache-2.0 | https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE |
| pytorch-lightning, torchmetrics, lightning-utilities | Pixel3DMM checkpoint loading | Apache-2.0 | https://pypi.org/project/pytorch-lightning/, https://pypi.org/project/torchmetrics/ |
| einops | Pixel3DMM | MIT | https://pypi.org/project/einops/ |
| omegaconf | referenced by the `uv.ckpt` pickle | BSD-3-Clause | https://pypi.org/project/omegaconf/ |
| environs | Pixel3DMM `env_paths` | MIT | https://pypi.org/project/environs/ |
| huggingface_hub | VGGT model code | Apache-2.0 | https://pypi.org/project/huggingface-hub/ |
| imageio | I/O | BSD-2-Clause | https://pypi.org/project/imageio/ |
| tqdm | progress bars (upstream) | MPL-2.0 AND MIT | https://pypi.org/project/tqdm/ |
| requests | HTTP (upstream) | Apache-2.0 | https://pypi.org/project/requests/ |
| gdown | downloads `uv.ckpt` from Google Drive | MIT | https://pypi.org/project/gdown/ |
| pytest, pytest-xdist | tests | MIT | https://pypi.org/project/pytest/ |

## Viewer (`viewer/`, installed from npm)

| Package | License | Verified at |
|---|---|---|
| three | MIT | https://github.com/mrdoob/three.js/blob/dev/LICENSE |
| @types/three | MIT | https://www.npmjs.com/package/@types/three |
| vite (dev only) | MIT | https://github.com/vitejs/vite/blob/main/LICENSE |
| typescript (dev only) | Apache-2.0 | https://github.com/microsoft/TypeScript/blob/main/LICENSE.txt |
| @types/node (dev only) | MIT | https://www.npmjs.com/package/@types/node |

The viewer bundles no third-party code beyond `three` (a peer dependency,
not bundled into `dist/`).

## Citing the upstream work

If you use this pipeline, cite VGGTFace, VGGT and Pixel3DMM as their authors
request (see `CITATION.cff` and README "Citation").
