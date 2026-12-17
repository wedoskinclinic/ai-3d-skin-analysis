# Limitations

**ai-3d-skin-analysis is research software. It is not a medical device, it has not
been cleared or approved by any regulator, and it must not be used to
diagnose, treat or make clinical decisions about anyone.** Its outputs are
measurements of photographs, with the error sources listed below.

Every figure on this page is quoted from the module named next to it, where
it is recorded together with how it was obtained. Most were measured on a
small number of internal captures during development; none is the result of
a clinical validation study, and this release contains no such study.

## What a number means

Two different questions get asked of a 3D face:

- **Precision (repeatability):** scan the same face twice with the same
  device and protocol — do the numbers agree? This is what comparing a
  person with their own earlier scan depends on.
- **Accuracy:** does a distance on the mesh equal the same distance on the
  real face, in millimetres?

The defensible use of this pipeline is **relative**: the same person, the same
capture device and protocol, compared with their own earlier scan, after
rigid registration on stable anatomy (`ai3dskin compare`). Absolute anatomy —
"this nose is 48.2 mm long" — is not supported, for these reasons:

- **Scale is assumed or calibrated, never measured from the face.** A
  reconstruction from photographs has no units. `ai3dskin/texturing/scale.py`
  provides two tiers, and the run says which one it used:
  - *fixture*: a capture device's fixed chin rest and forehead bracket give
    millimetres per pixel; recorded accuracy class **±5–7 %** (landmarks lie
    near, not on, the fixture plane). Needs calibration templates this release
    does not ship (see [USAGE](USAGE.md#metric-scale));
  - *nominal*: the subject's interpupillary distance is assumed to equal the
    population mean of 63 mm; recorded accuracy class **±15 %**, and an
    individual departs from it by however much their eyes differ from the
    mean.
  Without either, the mesh stays unitless and no millimetre is reported.
- **No accuracy study of this pipeline is included.** `ai3dskin distance`
  measures a result against an independent reference scan of the same session
  so that such a study can be made; this release reports no results from it.
- **Volume change** (`ai3dskin compare --metric`) inherits the scale error of
  both scans.

A small change between two scans is only meaningful if it is larger than the
repeatability of the capture setup. This release does not establish that
repeatability; measure it on your own setup (repeated scans of the same
subject on the same day) before interpreting changes.

## Eyes and mouth

This release runs the published reconstruction engine unmodified, so its
weaknesses around the eye and mouth openings are present:

- **Closed eyes degrade the eye region.** The engine's per-pixel UV
  prediction is weakest at the eyes; its tracks across the eyelid opening
  collapse on closed lids (`ai3dskin/texturing/eyedecal.py`). Eyes-closed
  captures produce a distorted eye region. **Never take a measurement in the
  eye region**, on any capture. The periorbital zones are flagged
  `texture_only`: findings there come from 2D texture, never from 3D height
  (`ai3dskin/texturing/zones.py`), and every `quality_report.json` repeats the
  warning.
- **Closed mouths can be reconstructed open.** One test reconstruction
  showed a closed mouth about 11 mm open while its textured renders looked
  normal (`ai3dskin/eval/partiou.py`, `ai3dskin/eval/claygrid.py`). This is why
  every run ships part-IoU for the lips and eyes and untextured clay renders:
  check them before trusting any geometry.
- **Parallel-polarised photos must not be used for reconstruction.** On one
  capture they corrupted the UV prediction at the closed lips and eyelids;
  the pipeline builds the mesh from RGB views only
  (`ai3dskin/texturing/channelmap.py`, `MESH_INPUT_MODES`). Use RGB views taken with
  eyes open and mouth closed.

The clinic's internal build changes the engine to address these regions;
that change is not part of this release (see
[ARCHITECTURE](ARCHITECTURE.md#what-is-not-in-this-release)).

## Geometry outside the template

- The face template ends mid-forehead. The viewer mesh is extended to the
  hairline by extrapolation (`ai3dskin/texturing/forehead.py`): the texture on
  that strip is photographic, the shape is not measured. `result.ply` is never
  extended.
- The `neck` zone has no landmarks; it is approximated by extending the jaw
  outline downward and flagged `approximate` (`ai3dskin/texturing/zones.py`).
- Ears, hair and the inner mouth are not reconstructed.

## Texture

- **Texels no photograph saw are filled** and visibly desaturated
  (`ai3dskin/texturing/fill.py`). The coverage map and `texture_coverage_pct` say
  how much of the mesh was photographed; analysis must not read filled
  texels.
- **A fused atlas is front-weighted.** Compared with a side photograph it
  scored 0.58–0.60 SSIM on the sides, versus 0.977 for that view's own atlas
  (`ai3dskin/recon/texture.py`); this is why per-view atlases exist and why the
  viewer blends them by angle. A channel that has no per-view atlases looks
  smeared off-axis.
- Per-view cameras are re-fitted from the engine's UV predictions
  (`ai3dskin/eval/partiou.py::fit_view_camera`). A view whose fit fails is
  dropped from projection and disclosed; if the front view fails, the
  projective pass is skipped and the coarser splat texture is used.
- **A faint band can remain where the views meet.** The rgb channel is
  re-lit toward the front photograph at the front/side switch line by a
  low-frequency gain field; it matches local means at that line, not detail
  finer than its millimetre scale, and only where both photographs saw the
  skin. Other channels are deliberately not re-lit (their levels are
  measurements), so a step at the switch can remain visible in them, as in
  the viewer's per-view blend.
- Exposure and white balance differ between views and between sessions.
  The pipeline equalises exposure between views of one session; it does not
  colour-calibrate across sessions or devices.

## Analysis

- **Severity bands are provisional.** The 1–5 bands for redness, brown and
  texture were tuned so a few small patches from real captures fall in the
  middle of the scale; pores and wrinkles bands are order-of-magnitude
  estimates (`ai3dskin/analysis/severity.py`). The payload labels them
  provisional. They are not calibrated against expert grading, and the tuning
  patches are not distributed (they are real skin).
- **Our melanin / haemoglobin maps are relative.** They are normalised per
  face to robust percentiles — "relative to this face", never absolute
  concentrations (`ai3dskin/texturing/chroma.py`).
- **Device maps are the device's.** When a capture device supplies its own
  red/brown maps, the redness and brown concerns read them; their meaning is
  the device vendor's.
- **Zone attribution of findings.** Red areas, brown spots and UV spots are
  detected over the whole face and attributed to the zone holding most of
  each finding. That majority
  is decided independently in each view, from that view's own zone fit, so a
  finding straddling two zones scored by *different* views can — rarely — be
  claimed by both (counted twice; zone areas are not affected) or by neither
  (missing from the overlay and the count, still in the zone areas)
  (`ai3dskin/analysis/lesions.py::attribute_to_zones`). A pore or a wrinkle
  line that lies in a gap between zones is not counted in any zone (pore
  density is per zone area).
- **Missing input is reported as missing.** A concern whose source channel
  was not captured is `absent` with a reason, never zero; a zone with too
  little coverage is `insufficient_data`.
- **Skin types, ages, lighting.** This release includes no evaluation across
  skin tones, ages, makeup, facial hair or capture conditions. Detectors built
  on colour (redness, pigment, brown spots) are the most likely to behave
  differently across skin tones; check before drawing conclusions about any
  group.
- No skin-age estimate is produced.

## Inputs and engine

- At least 3 RGB views; at most 10 are used (more are evenly subsampled).
- The engine catches its own exceptions and exits successfully; the pipeline
  judges success by the mesh file existing and attaches the engine's output
  to the error (`ai3dskin/upstream.py`).
- Views in which the face parser finds no face are removed before
  reconstruction, because one such view makes the whole reconstruction fail.
- The GPU path of this release has been assembled from the published
  engines at pinned commits; check `ai3dskin doctor` and the clay renders on
  your own setup.

## Data protection

Face photographs, meshes and skin analyses are personal — in many
jurisdictions biometric or health — data. Obtain informed consent that
covers 3D reconstruction and analysis, keep data local, and never put real
captures in issues, pull requests or tests. The VGGT model license's
acceptable-use policy additionally restricts uses that infer health
information without consent; see
[`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).
