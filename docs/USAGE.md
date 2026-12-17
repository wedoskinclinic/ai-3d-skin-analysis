# Usage

> Research software, not for diagnosis. Running the reconstruction uses
> non-commercial third-party models — see the notice in the
> [README](../README.md) and [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

## What needs a GPU

| part | GPU | third-party weights |
|---|---|---|
| `ai3dskin run` (reconstruction) | **yes** — NVIDIA, CUDA 12; upstream VGGTFace hard-codes `cuda` | VGGT-1B, Pixel3DMM UV, facer, RetinaFace |
| `ai3dskin run --recon-dir …` (re-texture / re-analyse an existing reconstruction) | no for texture + analysis; part channels use facer (GPU if present) | facer + RetinaFace only |
| `ai3dskin dry-run`, `compare`, `distance`, `licenses` | no | none |
| test suite (`Dockerfile.cpu`) | no | none |
| `viewer/` | no (WebGL in the browser) | none |

Upstream documents no minimum VRAM; plan for a recent data-centre or
workstation GPU. VGGTFace accepts at most 16 views per reconstruction; this
pipeline uses at most 10 (see below).

## Install

### Docker (recommended)

```bash
# GPU image: Python deps + upstream engine at pinned commits (no weights inside)
docker build -t ai-3d-skin-analysis:gpu .

# Weights live in a volume, downloaded from their origins. Each model's
# license and source are printed before it is downloaded.
docker run --rm --gpus all -v ai3dskin-weights:/weights --entrypoint python \
  ai-3d-skin-analysis:gpu -m ai3dskin.weights fetch

docker run --rm --gpus all -v ai3dskin-weights:/weights ai-3d-skin-analysis:gpu doctor
```

```bash
# CPU image: tests, dry-run, compare
docker build -f Dockerfile.cpu -t ai-3d-skin-analysis:cpu .
docker run --rm ai-3d-skin-analysis:cpu            # runs the test suite
```

### Local (Linux, Python 3.10–3.12)

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -c constraints.txt -e ".[gpu]"
scripts/setup_upstream.sh            # clones VGGTFace, Pixel3DMM, facer at pinned SHAs
                                     # into ./third_party and fetches weights
export AI3DSKIN_UPSTREAM_DIR=$PWD/third_party
export PIXEL3DMM_CODE_BASE=$PWD/third_party/pixel3dmm
ai3dskin doctor                        # "upstream engine: ready"
```

`setup_upstream.sh` verifies every checkout is at its pinned commit with a
clean tree. It installs facer the way Pixel3DMM's own installer does (two
replacement files from Pixel3DMM copied over a *copy* of the facer checkout),
because VGGTFace's preprocessing relies on them. If `pytorch3d` is not
installed it installs `shims/pytorch3d`, a stand-in for the single function
VGGTFace imports from it (`knn_points`). `AI3DSKIN_SKIP_WEIGHTS=1` skips the
weight download.

## Input specification

The input is **a set of high-quality face images in several imaging channels,
from several view angles, from any skin-imaging device or camera rig**: at
least white light, and optionally cross-polarised, parallel-polarised and UV
photographs and maps a device computed from them. Nothing in the pipeline is
tied to a particular device; a capture is described by channel names and
view order (below), most portably with a `capture.json` manifest.

### Views

- **≥ 3 views** of the same face, taken in one sitting: a front view plus
  views turned to the left and to the right. Up to **10** views are used;
  extra views are evenly subsampled and the run says so. The front view is
  found automatically (landmark symmetry), so view order does not matter.
- **Eyes open, mouth closed, neutral expression.** The upstream engine
  reconstructs closed eyes and closed mouths poorly
  ([LIMITATIONS](LIMITATIONS.md#eyes-and-mouth)).
- Face fully visible, no glasses, hair off the forehead, even lighting.
  A view in which the face parser finds no face is dropped before
  reconstruction (`quality_report.json` lists it).

### Channels

The channel schema is `ai3dskin/texturing/channelmap.py` (`CHANNELS`); the id
is only used in internal file names.

| channel | id | what it is | required? |
|---|---|---|---|
| `rgb` | 01 | white / natural-light photograph | **yes** — the only channel that builds the mesh |
| `cpl` | 02 | cross-polarised photograph (surface glare removed) | optional |
| `ppl` | 03 | parallel-polarised photograph (surface glare enhanced) | optional |
| `bw_texture` | 04 | device-computed black-and-white high-contrast chart | optional |
| `red` | 05 | device-computed red-area map (red on white) | optional |
| `pigment` | 06 | device-computed pigment map | optional |
| `brown` | 07 | device-computed brown-area map (brown on white) | optional |
| `uv` | 08 | UV-fluorescence photograph | optional |
| `red_heat` | 09 | device-computed red-area heat map | optional |

Every channel present is projected onto the mesh and becomes a viewer layer.
Device-computed maps (`bw_texture`, `red`, `pigment`, `brown`, `red_heat`)
mean whatever the device that made them means; when a device has no such
map, the analyses that can fall back to `cpl` or `ppl` do so.

### Which analysis needs which channel

| layer | reads | fallback | without it |
|---|---|---|---|
| mesh, part-IoU, clay renders | `rgb` | — | run fails |
| redness score, red areas | `red` | `cpl` (haemoglobin by optical-density unmixing) | absent |
| brown score | `brown` | `cpl` (melanin by unmixing) | absent |
| brown spots, pigment evenness | `cpl` | — | absent |
| texture | `bw_texture` | `ppl` | absent |
| wrinkles (per-zone score) | `bw_texture` | `ppl` | absent |
| wrinkle lines | `ppl` | — | absent |
| pores | `ppl` (`cpl` optional, to tell pores from brown spots) | — | absent |
| UV spots | `bw_texture` | — | absent |
| porphyrin | `uv` + the pore mask from `ppl` | — | absent |
| acne | `cpl` (+ mesh elevation) | — | absent |
| our melanin / haemoglobin layers | `cpl` | — | not produced |
| specular + normal layers | `cpl` and `ppl` | — | not produced |
| facial measurements in mm | `rgb` + metric scale | — | reported unitless |

Sources: `_LEGACY_SOURCE_MODES` in `ai3dskin/analysis/concerns.py`, the
`source_modes` of each concern in `pigment.py`, `pores.py`, `uvmetrics.py`,
`acne.py`, `redness.py`, `WRINKLE_SOURCE_SLUG` in `stage.py`, and
`derived_maps` in `ai3dskin/recon/texture.py`. An absent layer is reported as
`available: false` / `present: false` with a reason — never as zero.

### Resolution and alignment

- **All channels of one view must be taken from the same camera position
  with the same framing**, as a multi-light skin-imaging device does while
  the face rests on a chin rest. The pipeline registers each *view* once
  (from its `rgb` image) and reuses that registration for every channel of
  the view; it does **not** align channels to each other. Give the channels
  of one view the same pixel dimensions.
- Reconstruction works on a 518 × 518 face crop of each `rgb` view (upstream
  preprocessing), so ordinary camera resolutions suffice for the mesh.
- Texture atlases are 4096², and the skin analyses read the full-resolution
  photographs. Fine features need enough pixels per millimetre — pore size
  classes, for example, are bounded at 0.35 and 0.52 mm
  (`ai3dskin/analysis/pores.py`). This release establishes no minimum
  resolution; use the highest resolution the device delivers, in-focus and
  without compression artefacts. JPEG and PNG are accepted and converted to
  PNG losslessly.
- Even, constant illumination per channel across views and sessions makes
  colour-based layers comparable; the pipeline equalises exposure between
  views of one session only.

## Describing a capture

### `capture.json` manifest (any device — recommended)

Put a `capture.json` in the capture folder; `--layout auto` (default) picks it
up. Either list every file:

```json
{
  "format": "ai3dskin-capture",
  "version": 1,
  "views": [
    {"name": "front", "channels": {"rgb": "IMG_0101.jpg", "cpl": "IMG_0102.jpg", "uv": "IMG_0108.jpg"}},
    {"name": "left",  "channels": {"rgb": "IMG_0111.jpg", "cpl": "IMG_0112.jpg"}},
    {"name": "right", "channels": {"rgb": "IMG_0121.jpg", "cpl": "IMG_0122.jpg"}}
  ]
}
```

or, for a device whose files follow a naming pattern, give the pattern once:

```json
{
  "format": "ai3dskin-capture",
  "version": 1,
  "pattern": "{view}/{token}.jpg",
  "views": ["front", "left", "right"],
  "channels": {"rgb": "white", "cpl": "cross_polarized", "ppl": "parallel_polarized", "uv": "uv"}
}
```

`{view}` is replaced by each view name, `{token}` by the device's own word for
the channel (`{channel}` by our channel name). Paths are relative to the
capture folder. Unknown channel names stop the run before any model is
loaded; a view without an `rgb` file is skipped, and a missing file of
another channel is noted in `dry_run.json` / `summary.json`.

### Describing a new device

1. Map each image the device exports to one of the channels above. Leave out
   anything that is not one of them; do not map a device map to a channel of a
   different meaning (e.g. a "spots" map is not `brown`).
2. Check that all channels of one view share the camera position and pixel
   dimensions (see *Resolution and alignment*).
3. Write the pattern form of `capture.json` once and copy it into every
   capture folder (or generate it with a short script).
4. Run `ai3dskin dry-run` on one capture and check the staged channel and
   view list before spending GPU time.

### Folder per channel (`generic`)

```
session-1/
  rgb/                 required, one photo per view
    a.jpg  b.jpg  c.jpg
  cpl/                 optional, same stems as rgb/ (same camera position)
    a.jpg  b.jpg  c.jpg
  uv/
    a.jpg  …
```

A folder that contains only photos is treated as `rgb/`. Folder names are
the channel names above. A channel file is used only when it has the same
stem as an `rgb` view; other folders are ignored and reported.

### Numbered exports (`numbered`)

Exports whose file names already start with the channel id of the table above
are read as written: flat (`01_<label>.png`, `01_<label> (1).png`, … — the
` (N)` suffix is the view) or one folder per angle (`left/`, `center/`,
`right/`, each holding `NN_<label>.png`). Thumbnails named `*_thumb.*` are
ignored.

### Check before spending GPU time

```bash
ai3dskin dry-run session-1 --out runs/dry
```

Stages the input exactly as `run` would, reports views, channels, ignored
files and whether the upstream install is ready, and writes
`runs/dry/dry_run.json`: `staged_views` are the white-light images the mesh
is built from, `staged_export` every channel file the texture stage will read
(paths relative to the staged folder; for a numbered export, the capture
folder itself). The staged copies stay in `runs/dry/_work/`. Exit code 1 when
there are fewer than 3 RGB views. No model is loaded; in the CPU image
`upstream_ready` is always `false`.

## Running

```bash
ai3dskin run session-1 --out runs/session-1
```

| flag | effect |
|---|---|
| `--layout auto\|manifest\|generic\|numbered` | input layout (default: `capture.json` if present, else detect) |
| `--recon-dir DIR` | reuse an existing upstream output folder (`mv_image/`, `uv/`, `mask/`, `result.ply`) instead of reconstructing |
| `--no-texture` | stop after the mesh (also skips analysis) |
| `--no-analysis` | texture but do not analyse |
| `--no-eval` | skip part-IoU and clay renders |
| `--keep-work` | keep intermediate files in `<out>/_work` |
| `-v` | debug logging, including the upstream scripts' full output |

Exit codes: `0` mesh produced (later stages may still report errors in
`summary.json`), `1` failed before a mesh existed, `2` usage error.

Useful environment variables:

| variable | meaning |
|---|---|
| `AI3DSKIN_UPSTREAM_DIR` | where `setup_upstream.sh` put the engine (default `./third_party`) |
| `VGGTFACE_DIR` | override the VGGTFace checkout location only |
| `PIXEL3DMM_CODE_BASE` | Pixel3DMM checkout; required by Pixel3DMM itself |
| `AI3DSKIN_SCALE_DATA_DIR` | folder with device calibration templates for fixture-tier scale (see below) |
| `SKIN_ANALYSIS_WORKERS` | parallel workers for analysis (default 3) |

### Metric scale

Without anything extra, scale uses the **nominal** tier: the subject's
interpupillary distance is assumed to be 63 mm, an accuracy class of ±15 %.
A fixture-based tier (±5–7 %) exists for capture devices with a fixed chin
rest and forehead bracket: put the device's two calibration templates
(`fixture_chin_rest.png`, `fixture_forehead_bracket.png`) and a calibration JSON shaped like
`ai3dskin/texturing/data/fixture_scale.json` in a folder and set
`AI3DSKIN_SCALE_DATA_DIR`. They are not distributed here because the clinic's
own templates were cut from real captures; make your own from a capture of
the device without a person, or of a consenting volunteer you are allowed to
keep. The `scale` block in `summary.json` always names the tier, or explains
why the mesh stayed unitless.

## Outputs

```
runs/session-1/
  summary.json            every stage: ok/error, timings, pinned engine SHAs
  quality_report.json     read this first
  viewer_manifest.json    for viewer/
  mesh/result.ply         reconstruction frame, no units
  mesh/result_metric.ply  millimetres (when scale succeeded)
  tex/v1/                 atlases per channel (4096² JPEG + 1024² preview),
                          per-view atlases, coverage.png, mesh_premium.glb,
                          poster renders
  analysis/analysis.json  zones, concerns, severities, measurements
  analysis/*.png          overlay masks
  eval/*.png              clay renders
```

All paths inside the JSON files are relative to the output folder, so the
folder can be moved or served as is.

`quality_report.json` collects what decides whether to trust a run: views
used and dropped (and why), the scale tier, texture coverage per channel,
part-IoU per view for lips and eyes, and warnings. Look at the clay renders
before reading any analysis — texture hides geometry errors.

## Comparing two scans

```bash
ai3dskin compare runs/2026-01/mesh/result_metric.ply runs/2026-04/mesh/result_metric.ply \
  --out runs/compare-jan-apr --metric
```

Registers the later mesh to the earlier one rigidly on the forehead and nasal
bridge, then writes `compare.json` (registration quality, signed-distance
statistics, volume change when `--metric`), `sdf.npy` (per-vertex signed
distance on the base mesh) and `vectors.json` (downsampled displacement
field). Exit code 2 when registration fails its quality gate — the result is
then not a measurement. Compare scans of the **same person, taken with the
same device and protocol**; see [LIMITATIONS](LIMITATIONS.md#what-a-number-means).

## Distance to a reference scan

```bash
ai3dskin distance --mesh runs/session-1/mesh/result.ply --reference ref_scan.ply \
  --mm-per-unit 1.0 --out runs/session-1/gt_distance.json
```

For research evaluation against an independent surface scan of the same
session (e.g. a structured-light scanner). Reports per-region distances in mm
after global plus scaled-ICP registration. Requires the upstream assets for
region labels.

## Viewing

```bash
cd viewer && npm install
VIEWER_SAMPLE_DIR=../runs/session-1 npm run demo
# http://localhost:5173/?manifest=/sample/viewer_manifest.json
```

Or embed `SkinViewer` in your own page — see [`viewer/README.md`](../viewer/README.md).

## Licenses at a glance

```bash
ai3dskin licenses
```

prints every third-party model the pipeline downloads, with its license and
source. Full table: [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).
