# ai-3d-skin-analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25332465.svg)](https://doi.org/10.5281/zenodo.25332465)

AI 3D skin analysis from 2D photos: multi-view face reconstruction,
skin-layer projection (pores, wrinkles, redness, pigmentation, UV) and a
three.js viewer. Research code by Wedo Research & Discovery Center.

Read the article: [English](https://research.wedoskinclinic.com/en/skin-analysis-from-2d-photos-to-3d/) ·
[Tiếng Việt](https://research.wedoskinclinic.com/phan-tich-da-tu-anh-2d-den-3d/)
· [Wedo Research & Discovery Center](https://research.wedoskinclinic.com/en/)

<p align="center">
  <a href="docs/images/demo-3d-layers.mp4"><img src="docs/images/demo-3d-layers.webp" width="640"
       alt="Screen recording: a face reconstructed in 3D from photographs turns, then analysis layers are shown one after another on the same surface: pores, wrinkle lines, red areas, brown spots and UV spots"></a>
</p>
<p align="center"><sub>One reconstructed face, turned, then analysis layers on the same mesh: pores,
wrinkle lines, red areas, brown spots, UV spots. Screen recording of the clinic's internal app, which
runs the internal build of this pipeline; the app's own panels and scores are cropped out and are not
part of this release, whose viewer library is <a href="viewer/"><code>viewer/</code></a>. Eyes were
closed during capture, so the eye region is display-only.
<a href="docs/images/demo-3d-layers.mp4">MP4, 27 s</a> · <a href="#about-the-images">About the images</a>.</sub></p>

> **Research software. Not a medical device; not for diagnosis.**
> This release is for research purposes. The complete pipeline depends on the
> VGGT-1B weights (CC-BY-NC-4.0) and on Pixel3DMM code and weights
> (CC-BY-NC-4.0), so running it is limited to **non-commercial research** by
> those licenses. For commercial use, contact Wedo (research@wedoclinic.com)
> and the original model authors. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and
> [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## What it does

Give it a set of face images from three or more view angles, in one or
more imaging channels — white light (required) and, optionally,
cross-polarised, parallel-polarised, UV fluorescence and maps a device
computed from them — from any skin-imaging device or camera rig, described by
a small manifest ([input specification](docs/USAGE.md#input-specification)).
It produces:

- **a 3D mesh** of the face (PLY + textured GLB) with a fixed,
  template-consistent topology, reconstructed by the published
  [VGGTFace](https://github.com/grignarder/vggtface) engine, run unmodified;
- **texture layers**: every input channel projected onto that one mesh
  through per-view cameras, as 4096² UV atlases plus per-view atlases for
  view-correct display, with a coverage map that says which texels were
  actually photographed;
- **skin analysis** in face zones (forehead, glabella, periorbital,
  cheeks, nose, perioral, chin, jaw, neck): redness, brown spots, texture,
  pores, wrinkles, pigment evenness, UV spots, porphyrin and acne, each with
  provisional severity bands and an explicit "not measured" when the input
  cannot support it;
- **a quality report**: views used and dropped, texture coverage, part-IoU
  (does the mesh's mouth land where the photo's mouth is), clay renders, scale
  provenance, and the places not to trust;
- **comparison** of two scans of the same person: rigid registration on the
  least deformable anatomy and a signed distance field between them;
- a standalone **web viewer** (`viewer/`, TypeScript + three.js) that shows
  the mesh with every layer, pose presets, opacity, an A/B split and a raking
  light.

<p align="center">
  <img src="docs/images/face-3d-three-angles.webp" width="820"
       alt="A face reconstructed in 3D from 2D photographs, shown at three viewing angles: textured with the white-light photographs in the top row and as an untextured grey surface in the bottom row">
</p>
<p align="center"><sub>A face reconstructed from multi-view photographs, white-light texture (top) and
untextured "clay" (bottom), which shows shape errors that texture can hide.
<a href="#about-the-images">About the images</a>.</sub></p>

<p align="center">
  <img src="docs/images/channels-one-atlas.webp" width="820"
       alt="Six front views of the same 3D face, each textured with a different imaging channel from one shared atlas: white light, cross-polarised, parallel-polarised, UV fluorescence, an estimated melanin map and an estimated haemoglobin map">
</p>
<p align="center"><sub>One mesh, one atlas, several channels: white light, cross-polarised,
parallel-polarised, UV fluorescence, and our melanin and haemoglobin estimates
(optical-density unmixing of the cross-polarised atlas, normalised per face).</sub></p>

## Which steps use learned models

Only the reconstruction and face parsing use neural networks, all of them
third-party and run as published. Every skin-analysis layer is classical
image analysis — filters, colour transforms, thresholds and rules — written
for this project.

<p align="center">
  <img src="docs/images/pipeline.svg" width="400"
       alt="Pipeline overview in nine stages: inputs; reconstruction with VGGTFace; face detection and parsing; template labelling and scale; projection and fusion; zones; finding layers; comparison; web viewer. Only reconstruction and face detection and parsing use learned models">
</p>
<p align="center"><sub>Filled markers: the only stages that use learned models (all third-party,
run as published).</sub></p>

| step | method | learned? |
|---|---|---|
| cameras + depth per view | VGGT-1B (inside VGGTFace) | **yes** — third-party |
| per-pixel correspondence to the face template | Pixel3DMM UV network (inside VGGTFace preprocessing) | **yes** — third-party |
| fitting the template mesh to the views | VGGTFace: COLMAP bundle adjustment + mesh optimisation | no (optimisation) |
| face detection, 5-point landmarks (cropping, metric scale) | RetinaFace via facer | **yes** — third-party |
| face mask, brows/eyes/nose/lips/mouth channels | FaRL face parser via facer | **yes** — third-party |
| per-view cameras, photo projection, atlases, fill | PnP camera fit, z-buffer projection, inpainting | no |
| our melanin / haemoglobin maps | optical-density unmixing (two-chromophore model) | no |
| zones | geometric rectangles/bands built on the parser's part centroids | no |
| redness, brown (per-zone scores) | mean intensity of the device's red/brown map, or of our unmixed map | no |
| red areas | the redness field split into three severity bands by thresholds, area per band | no |
| brown spots, pigment evenness | blob detection (Laplacian of Gaussian) on the melanin map; field statistics | no |
| texture | local standard deviation (high-pass fallback) | no |
| pores | band-pass filter + multi-scale LoG blobs + shape/contrast rules | no |
| wrinkles | CLAHE + multi-scale Frangi ridge filter + hysteresis, skeleton tracing; depth from mesh geometry | no |
| UV spots | flat-field correction + blob detection on the black-and-white high-contrast chart (`bw_texture`) | no |
| porphyrin | HSV hue/saturation gate on the UV photo, inside detected pores | no |
| acne | haemoglobin candidates + elevation measured on the mesh + rule table | no |
| severity 1–5 | piecewise-linear bands on raw metrics (provisional) | no |
| facial measurements | fixed template landmarks on the mesh | no |
| scan comparison | rigid ICP on forehead + nasal bridge, signed distances | no |

The modules in `ai3dskin/analysis/` document each method step by step.

## Why

A clinic photographs the same face repeatedly, often with a multi-channel
imaging device. Each photo is a flat, angle-dependent record. Putting all of
them on one 3D surface lets findings be located, revisited and compared over
time on the same anatomy. The defensible use is **relative**: the same person,
the same device and protocol, compared with their own earlier scan — not
absolute anatomical measurement (see [LIMITATIONS](docs/LIMITATIONS.md)).

<p align="center">
  <img src="docs/images/photos-vs-atlas.svg" width="400"
       alt="Schematic: the same skin location falls on different pixels in two photographs taken at different visits, but has one (u, v) address in a shared UV atlas for every imaging channel and every visit">
</p>
<p align="center"><sub>The same skin location falls on different pixels in two photographs; on a
fixed-topology mesh it has one (u, v) address, for every channel and every visit.</sub></p>

This repository is the research version of the pipeline used at Wedo Skin
Clinic. It runs the **published** reconstruction engine exactly as its authors
ship it; everything around it — ingest, projection, zones, analysis,
evaluation, comparison, scale, outputs and the viewer — is Wedo's own code
under Apache-2.0.

## Quickstart

CPU only (tests, analysis tooling, comparison — no GPU, no weights):

```bash
docker build -f Dockerfile.cpu -t ai-3d-skin-analysis:cpu .
docker run --rm ai-3d-skin-analysis:cpu         # test suite: ~880 tests, ~20 min on 2 cores
mkdir -p runs                     # created by you, so the container can write as you
docker run --rm --user "$(id -u):$(id -g)" --entrypoint ai3dskin \
  -v "$PWD/captures:/data:ro" -v "$PWD/runs:/runs" \
  ai-3d-skin-analysis:cpu dry-run /data/session-1 --out /runs/dry   # check an input folder
```

`dry-run` lists the views and channels it found in `runs/dry/dry_run.json`.
In the CPU image `upstream_ready` is `false` by design (it has no
reconstruction engine); check `enough_views` and the channel list.

Full pipeline (NVIDIA GPU + NVIDIA Container Toolkit):

```bash
docker build -t ai-3d-skin-analysis:gpu .
# once: download the third-party weights into a volume (prints each license)
docker run --rm --gpus all -v ai3dskin-weights:/weights --entrypoint python \
  ai-3d-skin-analysis:gpu -m ai3dskin.weights fetch
# per capture
docker run --rm --gpus all -v ai3dskin-weights:/weights \
  -v "$PWD/captures:/data:ro" -v "$PWD/runs:/runs" \
  ai-3d-skin-analysis:gpu run /data/session-1 --out /runs/session-1
```

Then look at it:

```bash
cd viewer && npm install
VIEWER_SAMPLE_DIR=../runs/session-1 npm run demo
# open http://localhost:5173/?manifest=/sample/viewer_manifest.json
```

Input layout, every command and every output file: [`docs/USAGE.md`](docs/USAGE.md).
How it works, stage by stage: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

No sample capture is included yet — see [`samples/README.md`](samples/README.md).

## Repository layout

```
ai3dskin/            Python package (CLI: `ai3dskin`)
  upstream.py      pinned VGGTFace / Pixel3DMM, invoked unmodified
  ingest.py        input layouts → canonical view/channel names
  pipeline.py      the end-to-end run and its outputs
  recon/           part channels, metric scale, texture bake, mesh topology labels
  texturing/       projection, splat, fill, chromophore/material maps, zones
  analysis/        concerns, lesions, severity, measurements, registration, comparison
  eval/            part-IoU, clay renders, distance to a reference surface
viewer/            standalone three.js viewer + Vite demo
scripts/           setup_upstream.sh (fetch the engine at pinned commits)
shims/pytorch3d/   one-function stand-in for pytorch3d (used only if pytorch3d is absent)
tests/             CPU test suite, synthetic data only
docs/              ARCHITECTURE, USAGE, LIMITATIONS
```

## About the images

The photographs and the screen recording in `docs/images/` show the face of
Nguyễn Trần Phong, co-founder of Wedo Skin Clinic and an author of this project,
from his own scan, published with his consent. They were produced with the
clinic's internal build of the pipeline (see [LIMITATIONS](docs/LIMITATIONS.md));
results from this release, which runs the published upstream models, may differ.
The recording (`demo-3d-layers.*`) is cropped from the clinic's internal app, so
it shows that app's rendering, not the `viewer/` demo page. The eyes were closed
during capture, so the eye region is for display only. These photographs and
the recording are **not** covered by the Apache-2.0 license and may not be
reused, and they are left out of the source archives (GitHub downloads,
Zenodo); the two diagrams (`*.svg`) may be reused under Apache-2.0.

## License

Wedo's code: [Apache-2.0](LICENSE) — see [`NOTICE`](NOTICE).
Third-party code, models and assets keep their own licenses, several of them
non-commercial — see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
None of them is redistributed in this repository. The photographs and the
screen recording in `docs/images/` are excluded from Apache-2.0 (see
[About the images](#about-the-images)).

## Citation

If you use this software, please cite it and the upstream work it builds on.
Its DOI, [10.5281/zenodo.25332465](https://doi.org/10.5281/zenodo.25332465),
covers all versions (each release also has its own DOI on Zenodo); the full
citation is in [`CITATION.cff`](CITATION.cff). The upstream work:

```bibtex
@inproceedings{ming2026vggtface,
  title     = {VGGTFace: Topologically Consistent Facial Geometry Reconstruction in the Wild},
  author    = {Ming, Xin and Han, Yuxuan and Huang, Tianyu and Xu, Feng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40}, number = {10}, pages = {8080--8088}, year = {2026}
}
@inproceedings{wang2025vggt,
  title     = {VGGT: Visual Geometry Grounded Transformer},
  author    = {Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea
               and Rupprecht, Christian and Novotny, David},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2025}
}
@article{giebenhain2025pixel3dmm,
  title   = {Pixel3DMM: Versatile Screen-Space Priors for Single-Image 3D Face Reconstruction},
  author  = {Giebenhain, Simon and Kirschstein, Tobias and R{\"u}nz, Martin
             and Agapito, Lourdes and Nie{\ss}ner, Matthias},
  journal = {arXiv preprint arXiv:2505.00615},
  year    = {2025}
}
```

The part-IoU evaluation adapts the benchmark of 3DDFA-V3
(Wang et al., CVPR 2024, arXiv:2312.00311).

## Contributing and security

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
Never put a real person's photographs, meshes or analysis outputs in an
issue, a pull request or a test.

---

Built at [Wedo Skin Clinic](https://wedoskinclinic.com).
