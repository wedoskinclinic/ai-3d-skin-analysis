# Architecture

How a folder of face photographs becomes a textured 3D mesh, a set of
per-channel skin layers and a zone-by-zone analysis — stage by stage, with
the reason each stage is shaped the way it is.

Every claim here points at the module that implements it; numbers quoted are
the ones recorded in those modules' comments. Nothing in this document is a
clinical validation (see [LIMITATIONS](LIMITATIONS.md)).

## The pipeline at a glance

```mermaid
flowchart TD
    A["Capture folder<br/>≥3 RGB views<br/>+ optional channels<br/>(CPL, PPL, UV, device maps)"] --> B["1 · Ingest<br/>ai3dskin/ingest.py<br/>canonical names, PNG"]
    B -->|RGB views only| C["2 · Reconstruction<br/>upstream VGGTFace, unmodified<br/>preprocess.py → vggtface_infer.py"]
    C --> C1["mv_image/ · uv/ · mask/<br/>result.ply"]
    C1 --> D["3 · Part channels<br/>ai3dskin/recon/parts.py<br/>facer parser → parts/*.npz"]
    C1 --> E["4 · Template labelling<br/>ai3dskin/recon/topology.py<br/>vertex ↔ template, UVs, face frame"]
    B -->|all channels| F
    D --> F["5 · Photo projection<br/>ai3dskin/recon/texture.py<br/>splat → per-pose cameras → atlases"]
    E --> F
    C1 --> S["Metric scale (optional)<br/>ai3dskin/recon/scale.py"]
    S --> F
    F --> G["6 · Zones + concerns<br/>ai3dskin/analysis/stage.py<br/>zonefit → 9 concerns → severity"]
    D --> G
    S --> G
    C1 --> H["7 · Evaluation<br/>ai3dskin/eval/<br/>part-IoU · clay renders"]
    D --> H
    F --> O["8 · Outputs<br/>mesh · atlases · analysis.json<br/>quality_report · viewer_manifest"]
    G --> O
    H --> O
    O --> V["9 · Viewer<br/>viewer/ (three.js)"]
```

Only stages 1 and 2 are fatal. Every later stage is **fail-open**: if it
breaks, the error is written into `summary.json` and the run continues, so a
reconstruction that succeeded is never lost to a texturing, scale, analysis or
evaluation bug (`ai3dskin/pipeline.py`).

## 1. Inputs and ingest

The input is a set of face images in several imaging **channels** — white
light (`rgb`, required), cross-polarised (`cpl`), parallel-polarised (`ppl`),
UV fluorescence (`uv`) and, optionally, maps a device computed from them
(`red`, `brown`, `pigment`, `bw_texture`, `red_heat`) — from several **view**
angles, from any skin-imaging device or camera rig. The channel schema is
`ai3dskin/texturing/channelmap.py`; the full input spec is in
[USAGE](USAGE.md#input-specification).

`ai3dskin/ingest.py` is the only module that knows about input layouts. It
accepts:

- **manifest**: a `capture.json` that maps each file to a channel and a view
  (explicitly, or as a naming pattern) — the way to describe any device;
- **generic**: `capture/rgb/*.jpg|png` (one photo per view) plus optional
  `capture/<channel>/` folders whose files share the RGB file stems — the
  same camera position in another light;
- **numbered**: exports that already number files by channel id, flat
  (`NN_<label>.png`, `NN_<label> (1).png`, …) or one folder per angle
  (`left/`, `center/`, `right/`).

All are rewritten into one canonical naming scheme, `NN_<channel>[ (view)].png`,
where `NN` is the channel id and the suffix is the view. Every later stage
recovers "which channel, which view" from that name alone. Two reasons drive
the details:

- only the **RGB** views feed reconstruction. Polarised channels are texture, not
  shape: the comment on `MESH_INPUT_MODES` records that parallel-polarised
  input corrupted Pixel3DMM's UV predictions exactly at the closed eyes and
  lips;
- inputs are converted to **PNG** because upstream VGGTFace reads its
  preprocessed frames back as `{stem}.png`.

## 2. Reconstruction (upstream VGGTFace, unmodified)

`ai3dskin/upstream.py` runs the two published entry points of
[VGGTFace](https://github.com/grignarder/vggtface) at a pinned commit, from
their own directory, as subprocesses:

1. `preprocess.py` — per view, a 518×518 centre-cropped frame (`mv_image/`),
   a per-pixel **UV map** into the face template predicted by
   [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm) (`uv/`), and a
   face **mask** from the facer parser (`mask/`).
2. `vggtface_infer.py` — VGGT-1B predicts cameras and depth for every view;
   for each template vertex, the views' UV maps give 2D tracks and 3D
   estimates; COLMAP bundle adjustment refines points and cameras; a
   large-steps mesh fit pulls the template onto the adjusted points; inner
   mouth vertices are removed. Output: `result.ply`, a mesh with the
   template's fixed topology, in an arbitrary frame and without units.

This project changes none of that code. It only guards the two places where
upstream fails silently:

- views whose face mask is all zero are deleted **before** inference (an empty
  mask makes the reconstruction divide by zero and fail inside a broad
  `except`);
- success is judged by `result.ply` existing, not by the exit code, because
  `vggtface_infer.py` catches its own exceptions and exits 0; its printed tail
  is attached to the error.

## 3. Part channels

Upstream sums the facer parser's classes into one face mask and discards the
rest. `ai3dskin/recon/parts.py` re-runs facer's detector and parser on the
same 518² frames and keeps eight channels per view — both brows, both eyes,
nose, inner mouth, both lips — as `parts/{view}.npz`. Same frames, same parser
checkpoint, so the channels line up pixel for pixel with `mask/` and `uv/`.
They feed zone fitting, the wrinkle exclusions (the alar crease is a groove on
every face; only the `nose` class says where the nose ends) and part-IoU.

## 4. Template labelling: which vertex is which

Because every reconstruction has the template's topology, a vertex index
means the same anatomical point on every face. `ai3dskin/recon/topology.py`
reproduces upstream's refine-and-trim from the template assets (read at
runtime from the upstream checkout, never copied) and **proves** the
reproduction by exact face-array equality with `result.ply` before labelling
anything. From that it derives:

- per-vertex UVs (`ai3dskin/texturing/flame_uv.py`) — the shared UV space of
  every atlas;
- the eye and mouth openings as boundary loops, and k-ring part tables
  (`ai3dskin/recon/part_tables.py`);
- a **canonical face frame** (eyes above mouth, face toward +Z) for everything
  viewer-facing. `result.ply` itself is left in the reconstruction frame.

If upstream ever changes its topology, these steps raise instead of guessing.

## 5. Photo projection onto the mesh

`ai3dskin/recon/texture.py` (`bake`) turns every photo of every channel into
UV-space atlases of 4096² texels.

1. **Splat (baseline).** Each full-resolution photo pixel is pushed through
   its view's upsampled UV field into the atlas
   (`ai3dskin/texturing/splat.py`). All channels of one view share the camera
   frame, so one UV field serves all of them. Views are fused front-primary.
2. **Per-view cameras.** A pinhole camera is fitted per view from the
   UV ↔ template correspondences (RANSAC seed, focal + pose refinement,
   iterated reprojection trim — `ai3dskin/eval/partiou.py::fit_view_camera`).
   A view whose fit fails is dropped and disclosed; only a failed front view
   ends this pass.
3. **Photo-projective texturing.** For every texel, its 3D point is projected
   into each view's camera and the full-resolution photo is sampled, with
   depth-buffer occlusion and a view-angle falloff
   (`ai3dskin/texturing/photoproject.py`). The front photo becomes the front
   texture by construction. The comment in `bake` records, on one real export,
   interior SSIM 0.94 and 98.5 % pixel agreement with the front photo for this
   pass, where the splat path smeared lashes and lips.
   Where the fused atlas switches from the front photograph to a side
   photograph, the two were lit by different lamps from different
   directions, and one global gain per channel cannot match them everywhere.
   For the **rgb channel only**, the side photograph is re-lit by a smooth,
   low-frequency gain field measured on the texels both photographs saw just
   inside the front's edge and faded out away from it
   (`photoproject.harmonize_side_to_front`): at the switch line the side's
   local mean equals the front's, a short distance away the side photograph
   is itself again. It is multiplicative and smooth on the scale of
   millimetres, so pores and fine lines keep their contrast. Every other
   channel keeps the levels it was captured with, because the analysis bands
   some of them at absolute values. The recorded measurement that motivated
   it: a local step of median 5, up to 16 L* across the switch line on one
   real capture.
4. **Per-view atlases.** A fused, front-primary atlas cannot match a side
   photograph (recorded: 0.58–0.60 SSIM on the sides vs 0.977 for the view's
   own atlas), so every channel also gets one atlas per view, plus a weight
   map and the view direction; the viewer blends them by camera angle.
5. **Forehead extension.** The template stops mid-forehead. The viewer mesh
   (never `result.ply`) is extruded to the hairline found in the front mask,
   so the photographed forehead gets texels too
   (`ai3dskin/texturing/forehead.py`). The geometry there is an extrapolation;
   the texture on it is photographic.
6. **Fill.** Texels no view saw are inpainted and visibly desaturated, so
   "no data" never reads as measured skin; the coverage map ships with the
   atlases (`ai3dskin/texturing/fill.py`).
7. **Derived layers.** From the polarised pair: a specular map (PPL − CPL)
   and a detail normal map (`ai3dskin/texturing/material.py`); from the
   cross-polarised atlas, our own melanin and haemoglobin maps by
   optical-density unmixing (`ai3dskin/texturing/chroma.py`), shipped as
   `brown_ours` / `red_ours` beside the device's maps and normalised per face
   — relative by construction.
8. **Encode.** JPEG atlases with 1024² previews, a coverage PNG, a textured
   GLB in the canonical frame, and three poster renders
   (`ai3dskin/texturing/encode.py`, `glbout.py`).

The bake is versioned: `ai3dskin/texturing/version.py` hashes every source file
that affects baked pixels, and a test fails if one changes without a version
bump.

### Metric scale (optional)

A reconstruction from photos has no units. `ai3dskin/recon/scale.py` picks the
most frontal view by landmark symmetry, finds the 5-point facial landmarks,
maps them onto the mesh through the UV field, and converts mesh units to
millimetres (`ai3dskin/texturing/scale.py`):

- **fixture tier** — when calibration templates of a device's fixed chin rest
  and forehead bracket are supplied (`AI3DSKIN_SCALE_DATA_DIR`), their known
  separation gives mm per pixel; recorded accuracy class ±5–7 %;
- **nominal tier** — otherwise the subject's interpupillary distance is
  assumed to be the population mean (63 mm); recorded accuracy class ±15 %.

Either way the landmark pairs must agree (median absolute deviation ≤ 8 %) or
the mesh stays unitless. The scale block always says which tier produced it.

## 6. Zones and concerns

`ai3dskin/analysis/stage.py` runs after a successful bake.

- **Zones.** Twelve zones (`ai3dskin/texturing/zones.py`) are fitted per view
  from the face mask and part channels alone — rectangles and bands built on
  brow, eye and lip centroids (`ai3dskin/texturing/zonefit.py`). Coverage is
  measured against geometry that does not depend on the mask, so an occluded
  zone reports low coverage instead of a confident score. Side views are
  assigned "left"/"right" by what they actually show, never by file order.
- **Concerns.** Nine concerns are computed in photo space on each zone's
  primary view: redness, brown, texture, pores, wrinkles
  (`ai3dskin/analysis/concerns.py`, `pores.py`, `wrinkles.py`) and pigment
  evenness, UV spots, porphyrin, acne (`pigment.py`, `uvmetrics.py`,
  `acne.py`). Each reads its primary channel and falls back to a proxy only
  where that is meaningful; a concern whose input is missing is reported
  **absent**, never zero.
- **Zones attribute, they never cut.** Red areas, brown spots and UV spots
  are segmented once over the whole covered face of a view (for red areas:
  2 mm smoothing, absolute band edges, the minimum-area gate applied to the
  whole region), and only then attributed (`lesions.attribute_to_zones`): a
  finding's zone is the zone holding most of its area, and a finding touching
  no zone goes to the nearest one. A spot on a zone border stays one spot
  with its full area; a spot in a gap between zones is found. Per zone, the count is the
  regions attributed to it, while the area is the banded skin *inside* the
  zone whichever region it belongs to. Each zone is still scored from its one
  primary view; a view also receives its own fit of the zones other views own
  (`foreign_zone_masks`), so a region whose majority lies in another view's
  zone is left to that view, which reports it whole. Banding each zone
  rectangle separately — the earlier design — drew every zone border as a
  line through the overlay, dropped slivers of large regions and never read
  the skin between zones (`ai3dskin/analysis/redness.py`).
- **Lesions.** Blob-shaped findings share one record and one detector
  (`ai3dskin/analysis/lesions.py`) and are mapped into atlas UV space, so the
  same spot can be found again on a later scan.
- **Severity.** Raw metrics are banded to a 1–5 scale
  (`ai3dskin/analysis/severity.py`). The bands are **provisional** — labelled as
  such in the payload — until a labelled reference set exists.
- **Measurements.** Geometric landmarks on the canonical mesh (facial thirds
  and distances, `ai3dskin/analysis/measure.py`); distances are emitted in mm
  only when the scale block is metric.
- **Overlays.** Per-concern masks in photo space and, for wrinkles, brown
  spots, UV spots and red areas, in atlas space, so the viewer can paint them
  on the mesh.

Wrinkle and pigment detectors exclude parser-labelled brows, eyes, lips and
the mouth (dark hair and an open mouth are not pigment), and the eye region is
**texture-only**: periorbital findings come from 2D texture, never from 3D
height.

### Comparison of two scans

`ai3dskin/analysis/register.py` aligns a later mesh to an earlier one with a
rigid transform (no scale) estimated on the forehead and nasal bridge only —
the least deformable anatomy — so the registration cannot absorb the change
being measured. `ai3dskin/analysis/compare.py` then reports a per-vertex signed
distance field, a downsampled displacement field and, for metric pairs only,
whole-face volume change. A registration that fails its quality gate is
reported as `ok: false`, never scored. CLI: `ai3dskin compare`.

## 7. Evaluation

Shipped with every run, because texture hides geometry errors:

- **Part-IoU** (`ai3dskin/eval/partiou.py`, adapted from 3DDFA-V3's benchmark):
  per view, the mesh's lips and eyes are projected with the fitted camera and
  compared with the parser's own lip/eye masks. It turns "is the mouth where
  the photo says it is" into a number.
- **Clay renders** (`ai3dskin/eval/claygrid.py`): untextured, lit views (front,
  three-quarter, profile, mouth, eyes). One test reconstruction recorded in
  that module looked fine textured while the mouth was ~11 mm open; the clay
  showed it immediately.
- **Distance to a reference surface** (`ai3dskin/eval/gtdist.py`,
  `ai3dskin distance`): when an independent scan of the same session exists,
  per-region distances in mm after global + scaled-ICP registration.

## 8. Outputs

`ai3dskin/pipeline.py` writes one self-contained folder; every path recorded
inside it is relative to it:

| file | content |
|---|---|
| `summary.json` | every stage's result, timings, errors, pinned engine commits |
| `quality_report.json` | views used/dropped, scale tier, texture coverage, part-IoU, warnings |
| `viewer_manifest.json` | what `viewer/` loads |
| `mesh/result.ply` | VGGTFace mesh, reconstruction frame, unitless |
| `mesh/result_metric.ply` | same mesh in mm (only when scale succeeded) |
| `tex/v1/…` | atlases per channel (+ previews, per-view atlases), coverage, `mesh_premium.glb`, posters |
| `analysis/analysis.json` | zones, concerns, severities, measurements, overlay paths |
| `analysis/…png` | overlay masks |
| `eval/…png` | clay renders |

## 9. Viewer

`viewer/` is a framework-free TypeScript class (`SkinViewer`) on three.js.
It loads `viewer_manifest.json` (or a bare GLB) and shows one mesh with many
texture layers sharing its UVs:

- **photo** layers (RGB, polarised, UV) render lit; **analysis** layers render
  unlit with tone mapping off, so orbiting never changes a clinical pixel;
- per-view atlases are blended by camera direction; a layer that only has a
  front-projected atlas fades out off-axis and the viewer says so;
- pose presets, layer opacity, an A/B split between two layers, and a raking
  light for surface relief.

See `viewer/README.md` for the API and the manifest contract.

## What is not in this release

- Any change to the reconstruction engine. The clinic's internal build adds
  part guidance to VGGTFace's fit and closes the eye and mouth openings for
  eyes-closed captures; this release runs the published engine as-is, so its
  known eye- and mouth-region weaknesses are present (see
  [LIMITATIONS](LIMITATIONS.md)).
- Depth-sensor (phone TrueDepth) capture and fusion, and the clinic's
  server and clinic-software integration.
