# SPDX-License-Identifier: Apache-2.0
"""analysis.acne — the `acne` concern. NEW.

2D devices infer acne from redness alone. This module adds what a 2D device
structurally cannot have: a mesh, so a flat post-inflammatory mark (macule)
can be told apart from a raised active lesion (papule/pustule/nodule) by
actual geometry, never by shading. That distinction — active vs. post — is
"the number a clinician actually tracks", and it is this module's
whole reason to exist.

The 10-step method, and where each step lives below
------------------------------------------------------
 1. erythema candidates (haemoglobin, 0.5-30mm^2)  -> `_run_erythema_pass`
 2. ELEVATION from mesh geometry (sigma ~ 6mm)     -> `bump_elevation_at_points`,
                                                        `candidate_elevation`
 3. centre brightness (mean V, central 30%)        -> `centre_relative_brightness`
 4. classify per the subtype table                 -> `_classify`
 5. per-zone counts, active vs. post totals         -> `_zone_entry`, `compute_acne`
 6. severity, IGA-spirit, self-referential          -> `acne_severity_raw`, `to_acne_severity`
 7. porphyrin corroboration flag                    -> `_porphyrin_corroborated`
 8. cross-scan identity via `lesions.match_lesions`  -> `match_acne`
 9. (folded into 4/5 — the active/post split IS the geometry payoff)
10. non-metric honesty (never fake a class from redness) -> `_classify`'s
    `elevation_state` dichotomy, `SUBTYPE_UNKNOWN`

Coordinate space: a UV-atlas bake, not a raw photo — same reasoning as
`analysis.wrinkles`
-------------------------------------------------------------------------
Fusing a 2D chromophore map with 3D mesh geometry cleanly requires both to
already live in the SAME coordinate system. `analysis.wrinkles` (the only
other concern that fuses photo + mesh) already established this: its
`detect_lines` takes a true UV-space bake of the CPL layer, not a per-pose
photo (see that module's own "Coordinate space" docstring section for the
full reasoning — restated here, not re-derived, because the reasoning is
identical). This module follows the SAME convention deliberately: `atlas`
below is expected to be a UV-atlas bake, `zone_masks`/`face_mask` share that
grid, and `verts`/`faces`/`vertex_uv` are the same mesh + UV parameterisation
`analysis.wrinkles.detect_lines` already expects. A future integration
step that bakes one such atlas serves both concerns for free.

This is a DELIBERATE divergence from `analysis.pores`/`analysis.pigment`'s
own convention (raw per-pose PHOTO-space `mode_images`, with an injected
`pixel_to_uv` stand-in for the not-yet-wired true mapping) — those concerns
never touch a mesh, so photo space costs them nothing. Acne cannot avoid
this cost: elevation IS the point.

Because a photo-space caller nevertheless exists today (`analysis.concerns.
compute_new_concern_payloads` runs all four new concerns over one pose's
photo-space arrays), `compute_acne` takes the same `pixel_to_uv` injection
its siblings have PLUS an explicit `input_uv_space` declaration, and
refuses to sample the mesh at a coordinate it cannot vouch for. See that
function's docstring — the failure it prevents is silent and clinical, not
cosmetic: wrong vertices still have neighbours, so a wrong lookup returns
a perfectly `reliable`-looking elevation and the active-vs-post split a
clinician tracks becomes geometry-derived garbage instead of honest
`unknown`.

Two tensions in the method's own definition, resolved here (same posture
`analysis.severity`'s own docstring already takes for ITS textual
conflicts — flagged loudly, not silently patched over)
-------------------------------------------------------------------------
1. **Step 1 gates candidates on erythema, but the step-4 table lists two
   subtypes (comedone open/closed) with erythema "none".** A literal
   single erythema-gated pass could never find a comedone. Resolved with
   TWO candidate passes: `_run_erythema_pass` (haemoglobin-gated, feeds
   papule/pustule/nodule/macule) and `_run_comedone_pass` (V-channel
   local-darkness-gated at follicular scale, explicitly LOW-erythema,
   feeds comedone open/closed) — see `_run_comedone_pass`'s docstring for
   why one shared "locally darker than surround" detector honestly serves
   both open (starkly dark plug) and closed (mildly darker, reads "pale"
   in absolute terms) comedones.
2. **The table names macule elevation "~0" and papule/pustule "0.5-3mm"
   but never names the gap between them.** `NEAR_ZERO_ELEVATION_MM` is the
   documented, provisional flatness cutoff below which a candidate reads
   "flat" (macule); everything above it and at/below `NODULE_MIN_
   ELEVATION_MM` falls to the papule/pustule branch. Provisional like
   every other anchor in this module — no golden set
   exists yet to place the boundary more precisely.

Bias safety: centre brightness is SELF-RELATIVE, never absolute
-------------------------------------------------------------------------
`centre_relative_brightness` compares a candidate's centre V against ITS
OWN immediate surround, never against a face-independent absolute V
threshold. An absolute V cutoff would systematically read differently
across skin tones (V runs lower face-wide on deeper skin even with zero
pathology) — the same self-comparison-only posture the pipeline applies
everywhere and `analysis.pigment`'s own "bias safety" section already
enforces for melanin darkness. Never scored on absolute brightness here
either.

Elevation: the mirror image of `analysis.wrinkles.valley_depth_at_points`,
re-derived not imported
-------------------------------------------------------------------------
A papule is a point PROUD of its local surroundings; a wrinkle valley is a
point RECESSED below them — the same local-plane-fit primitive, clipped to
opposite halves of one signed quantity. `valley_depth_at_points` already
clips to keep only the negative (recessed) half before it returns, so its
output cannot be negated to recover the positive half this module needs —
the primitive is re-derived here as `bump_elevation_at_points`, matching
this codebase's own established convention for exactly this situation
(`analysis.lesions._mask_span_px` / `analysis.wrinkles._face_width_px` are
both "re-derived here rather than imported" from a sibling module's
private internals, per each of THEIR docstrings). Its signature enforces
"never from shading" structurally, the same way: vertex positions only, no
image/intensity argument exists anywhere for it to lean on.

Non-metric honesty (step 10)
-------------------------------------------------------------------------
`Lesion.elevation` is contractually "mm; None unless metric AND
geometry-derived" — this module never writes a relative-unit number into
that shared field. Internally, three `elevation_state`s exist:
  * `'metric'`     — mesh geometry present, `factor_mm_per_unit` given,
                      elevation reliably sampled -> full classification
                      table (comedone open/closed, papule/pustule/nodule
                      all reachable).
  * `'relative'`   — mesh geometry present but NOT metric (or elevation
                      reliably sampled with no mm factor at all) -> ONLY
                      flat-vs-raised is trusted ("emit only the
                      flat/raised distinction if the relative residual is
                      reliable"), via a DIMENSIONLESS aspect-ratio test
                      (`FLAT_ASPECT_FRACTION`): the candidate's own sampled
                      relative elevation against its own local sampling
                      span, both in the mesh's arbitrary native units — a
                      ratio of two same-unit quantities needs no external
                      scale. This resolves flat->macule and raised->
                      papule/pustule (via centre brightness, itself
                      unit-free); NEVER nodule (needs an mm threshold this
                      state cannot supply) and NEVER a comedone
                      open/closed split (that gap, 0mm vs 0.2-0.8mm, is far
                      finer than macule/papule's, and this module will not
                      risk a wrong guess on a marginal signal).
  * `'unavailable'` — no mesh at all, or too few reliable neighbourhood
                      samples survived (`ELEVATION_MIN_RELIABLE_SAMPLES`)
                      -> `SUBTYPE_UNKNOWN`, unconditionally, for EVERY
                      candidate regardless of source or erythema/centre
                      signal. This is the literal "never fake a class from
                      redness alone" rule, extended to comedones too (never
                      fake one from brightness alone either) — the same
                      honesty posture, applied everywhere elevation is the
                      table's own decisive column.

Porphyrin corroboration: dependency injection, no porphyrin import
-------------------------------------------------------------------------
Porphyrin is a separate concern (`analysis.uvmetrics.compute_porphyrin`),
and this module does not import it. `compute_acne`'s `porphyrin_lesions` parameter
takes an already-detected `Sequence[lesions.Lesion]` (kind='porphyrin')
directly from whichever caller ran that detection — the same
dependency-injection posture `analysis.pigment.compute_pigment`'s optional
`spot_mask` parameter already establishes for one concern consuming
another's output with no import between concern modules.

`Lesion.subtype` vocabulary: extended, not restricted
-------------------------------------------------------------------------
`analysis.lesions.ACNE_SUBTYPES` lists `comedone|papule|pustule|nodule|
macule` — this module needs the open/closed split the subtype table
requires PLUS an honest "elevation undeterminable" state, so it emits
`SUBTYPE_COMEDONE_OPEN`/`SUBTYPE_COMEDONE_CLOSED` (in place of a bare
`"comedone"`) and `SUBTYPE_UNKNOWN`. `Lesion.subtype`'s own docstring types
it `str | None` generically — `analysis.pigment`'s own precedent already
established that this field is not a closed enum (`subtype=None` for
"detected, not confidently classified" is itself a valid, meaningful value
under that contract); this module takes the identical posture with a
different literal.

Per-lesion `porphyrin_corroborated`: composition, not modification
-------------------------------------------------------------------------
The method requires "report `porphyrin_corroborated: bool` per lesion", but
the shared `lesions.Lesion` dataclass — shared by every concern, so not
extended for one of them — has no slot for it. `AcneLesion` wraps a
`Lesion` with that one extra field rather than extending the shared type;
`compute_acne`'s
`"lesions"` output key is `list[AcneLesion]`, not `list[Lesion]` directly
(a deliberate, documented departure from `analysis.pores`/`analysis.
pigment`'s literal output shape, forced by this one requirement they
don't share).

An unclassifiable population has no severity (the other half of step 10)
-------------------------------------------------------------------------
`_classify` refusing to guess a subtype is only half of the honesty; the
other half is that the SCORE must refuse too. `acne_severity_raw` weights
`SUBTYPE_UNKNOWN` at zero, which is right for a raw — but banding a raw of
0.0 yields 1.0, the mildest band, i.e. "clear skin". Left there, "we found
50 inflammatory lesions and cannot classify them" renders identically to
"you have no acne", on the one number a clinician or the person scanned
actually reads. So `to_acne_severity` returns **None** when detections exist and
every one of them is `SUBTYPE_UNKNOWN`, per zone and (summed) per face,
while the counts stay fully populated; a zone with zero detections still
scores 1.0, because that one really was measured. The rule is
"unmeasured is absent, never a default" — a score that defaults to the
mildest band tells the person scanned that unmeasured skin is perfect.

Regulatory posture
-------------------------------------------------------------------------
This is a measurement aid, not a diagnostic device. `to_acne_severity`'s
1-5 band is lesion-COUNT banding "in the IGA spirit" — inspired by how the
real clinical Investigator's Global Assessment weighs lesion types, but it
is NOT the IGA 0-4 scale, is entirely self-referential (this module's own
1-5, `bands_provisional: true`, no golden set), and must never be surfaced
as a diagnosis, a clinical grade, or a treatment recommendation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ai3dskin.analysis import lesions
from ai3dskin.analysis import register
from ai3dskin.texturing import chroma

# ── mode-id contract — local constant, matching analysis.pores's own
# convention of not reaching into analysis.concerns for constants (the
# concern modules stay independent of one another) ────────────────────
MODE_CPL = 2

CONCERN_NAME = "acne"

# ── subtype vocabulary — extends analysis.lesions.ACNE_SUBTYPES; see
# module docstring's "Lesion.subtype vocabulary" section ──────────────
SUBTYPE_COMEDONE_OPEN = "comedone_open"
SUBTYPE_COMEDONE_CLOSED = "comedone_closed"
SUBTYPE_PAPULE = "papule"
SUBTYPE_PUSTULE = "pustule"
SUBTYPE_NODULE = "nodule"
SUBTYPE_MACULE = "macule"
SUBTYPE_UNKNOWN = "unknown"   # elevation undeterminable — never guessed

ACNE_SUBTYPES = (SUBTYPE_COMEDONE_OPEN, SUBTYPE_COMEDONE_CLOSED, SUBTYPE_PAPULE,
                  SUBTYPE_PUSTULE, SUBTYPE_NODULE, SUBTYPE_MACULE, SUBTYPE_UNKNOWN)

ACTIVE_SUBTYPES = frozenset({SUBTYPE_PAPULE, SUBTYPE_PUSTULE, SUBTYPE_NODULE})
POST_SUBTYPES = frozenset({SUBTYPE_MACULE})
COMEDONE_SUBTYPES = frozenset({SUBTYPE_COMEDONE_OPEN, SUBTYPE_COMEDONE_CLOSED})

# ── tuning constants ────────────────────────────────────────────────────
# All provisional (no golden set yet): reasonable,
# documented starting points, expected to move. Same posture as every
# anchor in analysis.lesions / analysis.wrinkles / analysis.pores.

# -- step 1: erythema candidates ("0.5-30mm^2") --
ERYTHEMA_MIN_AREA_MM2 = 0.5
ERYTHEMA_MIN_DIAMETER_MM = 2.0 * math.sqrt(ERYTHEMA_MIN_AREA_MM2 / math.pi)   # ~0.80mm
# Search widened past the literal ~6.2mm diameter a 30mm^2 area implies —
# step 4's own table lists nodules ">5mm" with no stated ceiling, and
# `detect_blobs` has no max-area gate (only the min-area floor above), so
# widening the LOCATE-stage search costs nothing and keeps large nodules
# findable. See module docstring's "two tensions" section, point 1's sibling
# reasoning (not the same tension, but the same "subtype table needs a case the
# literal candidate range doesn't cover" shape).
ERYTHEMA_SEARCH_MAX_DIAMETER_MM = 12.0
ERYTHEMA_CIRCULARITY_MIN = 0.2   # loose — macules/patches are diffuse, not circular
ERYTHEMA_NONE_MAX = 0.20   # hemoglobin-map value (0..1) below which a candidate
                             # counts as "no erythema" for the comedone pass's
                             # own erythema-exclusion gate (see _run_comedone_pass)

# -- comedone candidate pass (resolves tension 1 — see module docstring) --
COMEDONE_MIN_DIAMETER_MM = 0.3    # subtype table: open comedone floor
COMEDONE_MAX_DIAMETER_MM = 2.0    # subtype table: closed comedone ceiling
COMEDONE_MIN_AREA_MM2 = math.pi * (COMEDONE_MIN_DIAMETER_MM / 2.0) ** 2 * 0.5
COMEDONE_CIRCULARITY_MIN = 0.35
COMEDONE_CLAIM_MARGIN = 1.3   # disc-exclusion inflation vs. the erythema pass's own
                                # footprint — same "over-excluding is the safe
                                # direction" reasoning analysis.pigment's own
                                # SPOT_MASK_MARGIN documents, applied here to keep
                                # the two candidate passes from double-detecting
                                # one physical lesion

# -- step 3: centre brightness, made SELF-RELATIVE (bias safety — see
# module docstring) --
CENTRE_AREA_FRACTION = 0.30                              # "central 30%"
CENTRE_RADIUS_FACTOR = math.sqrt(CENTRE_AREA_FRACTION)    # concentric-disc radius
                                                            # containing 30% of a
                                                            # circle's area (area
                                                            # scales as r^2)
SURROUND_RADIUS_FACTOR = 1.6   # the annulus sampled just outside the blob's own
                                 # approximate radius, as the "local surround"
CENTRE_BRIGHT_DELTA_MIN = 0.06     # centre notably brighter than surround -> pustule
CENTRE_DARK_DELTA_MAX = -0.06      # centre notably darker than surround -> open plug

# -- step 2: elevation from mesh geometry --
ELEVATION_SMOOTH_RADIUS_MM_DEFAULT = 6.0   # "sigma ~= 6mm"
ELEVATION_EXCLUDE_RADIUS_MM_DEFAULT = 1.5  # provisional — roughly a small papule's
                                             # own footprint half-width
ELEVATION_MIN_NEIGHBORS = 6   # matches analysis.wrinkles.DEPTH_MIN_NEIGHBORS's
                                # own reasoning: fewer local-surface samples and the
                                # PCA reference plane isn't trustworthy
RING_SAMPLE_COUNT = 8          # centroid + 8 ring points per candidate
RING_RADIUS_FACTOR = 0.6       # ring radius, as a fraction of the candidate's own
                                 # approximate blob radius
ELEVATION_MIN_RELIABLE_SAMPLES = 3   # of up to 9 (centroid + ring) samples — below
                                       # this, the per-lesion elevation aggregate is
                                       # UNDETERMINABLE, not fabricated (see
                                       # candidate_elevation)

# -- step 4: classification thresholds (mm; metric path) --
NEAR_ZERO_ELEVATION_MM = 0.15   # the macule's "~0"; see module docstring's
                                  # "two tensions" point 2 for the gap this collapses
NODULE_MIN_ELEVATION_MM = 3.0   # subtype table: nodule "> 3mm"
COMEDONE_CLOSED_MIN_ELEVATION_MM = 0.2   # subtype table: closed comedone "0.2-0.8mm"
COMEDONE_CLOSED_MAX_ELEVATION_MM = 0.8

# -- step 4: classification, relative (non-metric) path — see module
# docstring's "Non-metric honesty" section --
FLAT_ASPECT_FRACTION = 0.08   # a candidate whose relative elevation is under this
                                # fraction of its own local sampling span reads
                                # "flat" — checked against the synthetic bump/flat
                                # fixtures in test_acne.py, the same "checked
                                # against a concrete fixture" discipline
                                # analysis.lesions.ROBUST_FLOOR_K documents

# -- step 7: porphyrin corroboration --
PORPHYRIN_CORROBORATION_GATE_MM = 1.0
PORPHYRIN_CONFIDENCE_BOOST = 0.15

# -- confidence --
UNKNOWN_CONFIDENCE_PENALTY = 0.5   # multiplicative — an unclassified candidate is
                                     # still a genuine DETECTION, so confidence is
                                     # reduced, not zeroed

# -- step 5/6: zone aggregation + severity --
MIN_OK_ZONES_FOR_GLOBAL = 3   # matches analysis.severity's own threshold,
                                # re-declared locally per this module family's
                                # established convention (see analysis.pores)

# Lesion-count weights, "in the IGA spirit" — NOT the clinical IGA scale (see
# module docstring's regulatory-posture section). Nodules dominate (a single
# nodule is clinically significant on its own); inflammatory lesions outweigh
# comedonal ones; closed comedones a little more than open (more likely to
# progress); post-inflammatory macules count for something but far less than
# an active lesion of the same rough size.
LESION_WEIGHT: dict[str, float] = {
    SUBTYPE_COMEDONE_OPEN: 0.25,
    SUBTYPE_COMEDONE_CLOSED: 0.35,
    SUBTYPE_PAPULE: 1.0,
    SUBTYPE_PUSTULE: 1.2,
    SUBTYPE_NODULE: 3.0,
    SUBTYPE_MACULE: 0.4,
}

# raw (weighted lesion count, whole zone, no area normalisation — an IGA-style
# count does not normalise by skin area) -> severity 1.0..5.0. A single nodule
# (raw=3.0) lands at exactly "notable" (3.0); two, "severe" (4.0) — see module
# docstring's severity section.
SEV_MILD_RAW = 0.5
SEV_MODERATE_RAW = 1.5
SEV_NOTABLE_RAW = 3.0
SEV_SEVERE_RAW = 6.0
SEV_MAX_RAW = 12.0
ACNE_SEVERITY_BAND: list[tuple[float, float]] = [
    (SEV_MILD_RAW, 1.0), (SEV_MODERATE_RAW, 2.0), (SEV_NOTABLE_RAW, 3.0),
    (SEV_SEVERE_RAW, 4.0), (SEV_MAX_RAW, 5.0),
]
_thresholds = [t for t, _ in ACNE_SEVERITY_BAND]
assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
    "ACNE_SEVERITY_BAND thresholds must be strictly increasing"

DEFAULT_MATCH_GATE_MM = lesions.DEFAULT_MATCH_GATE_MM   # cross-scan identity: reuse verbatim


# ── small shared primitives ────────────────────────────────────────────


def _gray(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> float64 HxW luma; HxW passes through unchanged.
    Re-derived, not imported — `concerns._gray` is private to a module this
    one must not import from; this codebase's own established convention
    (three independent copies already exist: `concerns.py`, `pores.py`,
    `wrinkles.py`'s `to_gray_u8`)."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    raise ValueError(f"expected an HxW or HxWx3 RGB image, got shape {arr.shape}")


def value_channel(atlas: np.ndarray) -> np.ndarray:
    """HSV **V** (step 3), normalised to [0, 1]. `V = max(R,G,B)/255`
    is HSV's V by definition — computed directly rather than via
    `cv2.cvtColor(..., COLOR_RGB2HSV)` so the result is float64 in a clean
    [0, 1] with no 8-bit H/S/V quantization to reason about (only V is ever
    used here). HxW grayscale input passes through as itself/255 (a
    convenience for synthetic single-channel test arrays, matching `_gray`).
    """
    arr = np.asarray(atlas, dtype=np.float64)
    if arr.ndim == 2:
        return np.clip(arr / 255.0, 0.0, 1.0)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.clip(arr.max(axis=2) / 255.0, 0.0, 1.0)
    raise ValueError(f"expected an HxW or HxWx3 RGB image, got shape {arr.shape}")


def hemoglobin_map(atlas_rgb_u8: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Erythema field (step 1). The SAME `texturing.chroma.
    chromophore_maps` OD-unmixing every chromophore-reading concern in this
    package uses (never off natural RGB) — the SECOND
    ("hemoglobin") channel only, already normalised [0, 1] with "more
    signal is higher" (the same convention `analysis.concerns.
    _red_intensity_map`'s CPL fallback and `analysis.pigment.
    melanin_index_map` both already rely on)."""
    _melanin, hemoglobin = chroma.chromophore_maps(np.asarray(atlas_rgb_u8, dtype=np.uint8), covered)
    return hemoglobin.astype(np.float64)


def _disc_mean(field: np.ndarray, cx: float, cy: float, radius_px: float) -> float:
    """Mean of `field` within a disc — the same small local-rasterize-and-
    mean primitive `analysis.pores._disc_mean` uses (re-derived here, not
    imported: private to a sibling module this one must not reach into).
    Degenerates to the single nearest pixel when the disc has no area in
    frame, never raises."""
    h, w = field.shape
    r = max(radius_px, 0.5)
    x0, x1 = max(int(math.floor(cx - r)), 0), min(int(math.ceil(cx + r)) + 1, w)
    y0, y1 = max(int(math.floor(cy - r)), 0), min(int(math.ceil(cy + r)) + 1, h)
    fallback_row = min(max(int(round(cy)), 0), h - 1)
    fallback_col = min(max(int(round(cx)), 0), w - 1)
    if x1 <= x0 or y1 <= y0:
        return float(field[fallback_row, fallback_col])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    if not disc.any():
        return float(field[fallback_row, fallback_col])
    return float(field[y0:y1, x0:x1][disc].mean())


def _annulus_mean(field: np.ndarray, cx: float, cy: float, r_in: float, r_out: float) -> float:
    """Mean of `field` within an annulus [r_in, r_out] — the "local
    surround" `centre_relative_brightness` compares a blob's centre
    against (see module docstring's bias-safety section)."""
    h, w = field.shape
    r = max(r_out, 0.5)
    x0, x1 = max(int(math.floor(cx - r)), 0), min(int(math.ceil(cx + r)) + 1, w)
    y0, y1 = max(int(math.floor(cy - r)), 0), min(int(math.ceil(cy + r)) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return float(field[min(max(int(round(cy)), 0), h - 1), min(max(int(round(cx)), 0), w - 1)])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (d2 <= r_out ** 2) & (d2 > r_in ** 2)
    crop = field[y0:y1, x0:x1]
    if not ring.any():
        return float(crop.mean())
    return float(crop[ring].mean())


def centre_relative_brightness(v_channel_map: np.ndarray, cx: float, cy: float,
                                diameter_px: float) -> float:
    """Spec step 3: centre-vs-surround V, SELF-RELATIVE (module docstring's
    bias-safety section — never an absolute V threshold). Positive: centre
    brighter than its own immediate surround (pustule signal). Negative:
    centre darker (open-comedone dark-plug signal). Near zero: neither
    (pale/neutral centre — closed comedone or papule/macule territory).
    The blob is approximated as a disc of `diameter_px` at (cx, cy) — the
    same circle-from-centroid-and-diameter approximation `analysis.pigment.
    _spot_mask_from_blobs` establishes as this codebase's precedent for
    exactly this situation (`lesions.detect_blobs` reports summary geometry
    only, no pixel mask — see that module's `Blob` docstring)."""
    outer_r = max(diameter_px / 2.0, 1e-6)
    inner_r = max(outer_r * CENTRE_RADIUS_FACTOR, 0.5)
    centre = _disc_mean(v_channel_map, cx, cy, inner_r)
    surround = _annulus_mean(v_channel_map, cx, cy, outer_r, outer_r * SURROUND_RADIUS_FACTOR)
    return centre - surround


# ── UV helpers — re-derived locally, not imported from analysis.wrinkles;
# see module docstring's "Coordinate space" section for why this module
# stays fully decoupled from that sibling module ───────────────────────


def _rc_to_uv(x_px: float, y_px: float, shape: tuple[int, int]) -> tuple[float, float]:
    """Raster (x=col, y=row) -> UV, matching the exact convention
    `texturing.zones.bake_template_masks` / `analysis.lesions.assign_zone`
    already share ("UV v=0 is atlas bottom; raster row 0 is top")."""
    h, w = shape
    u = x_px / max(w - 1, 1)
    v = 1.0 - y_px / max(h - 1, 1)
    return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))


def _uv_radius(diameter_px: float, shape: tuple[int, int]) -> float:
    """A blob's pixel diameter -> an approximate UV-space radius, via the
    atlas's own mean px-per-UV-unit scale (the two axes need not agree when
    H != W; a mean is the honest single-number compromise for a quantity —
    the elevation ring's own radius — that only needs to be roughly right)."""
    h, w = shape
    px_per_uv = (w + h) / 2.0
    return max(diameter_px / 2.0, 1.0) / max(px_per_uv, 1e-6)


def _nearest_vertices_by_uv(uv_points: np.ndarray, vertex_uv: np.ndarray) -> np.ndarray:
    """The nearest mesh vertex, by UV-space distance, for each query UV
    point. Lazy scipy import, matching this codebase's own convention
    (`analysis.lesions.local_background`, `analysis.wrinkles.
    _nearest_vertices_by_uv` — re-derived here, not imported: private to a
    sibling module this one must not reach into)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(vertex_uv, dtype=np.float64))
    _d, idx = tree.query(np.asarray(uv_points, dtype=np.float64), k=1)
    return np.atleast_1d(idx)


def _ring_uv(center_uv: tuple[float, float], radius_uv: float,
             n: int = RING_SAMPLE_COUNT) -> np.ndarray:
    """Centroid + `n` points evenly spaced on a UV-space ring around it —
    the sample set `candidate_elevation` maps to mesh vertices for a small
    per-lesion elevation aggregate (not just one point), mirroring
    `analysis.wrinkles.line_depths`'s own "sample along the feature, take
    the aggregate" shape, adapted from a 1-D path to a small 2-D footprint."""
    u0, v0 = center_uv
    pts = [(u0, v0)]
    if radius_uv > 0:
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        for a in angles:
            pts.append((u0 + radius_uv * math.cos(a), v0 + radius_uv * math.sin(a)))
    return np.clip(np.asarray(pts, dtype=np.float64), 0.0, 1.0)


# ── step 2: ELEVATION from mesh geometry — never from shading ──────────


def bump_elevation_at_points(
    verts: np.ndarray, faces: np.ndarray, query_points: np.ndarray,
    exclude_points: np.ndarray, *, smooth_radius: float, exclude_radius: float,
    min_neighbors: int = ELEVATION_MIN_NEIGHBORS,
) -> np.ndarray:
    """CRITICAL primitive (step 2: elevation comes from MESH
    GEOMETRY, never shading — "this is the whole point"). This function's
    SIGNATURE enforces that structurally, the same way `analysis.wrinkles.
    valley_depth_at_points`'s does: vertex positions only, no image/
    intensity argument exists anywhere for it to accidentally lean on.

    The mirror image of that function — see module docstring's own
    "Elevation" section for why this is re-derived rather than imported.
    For each query point P (assumed already ON the true surface — e.g. a
    candidate's own nearest mesh vertex), gather neighbouring mesh vertices
    within `smooth_radius`, excluding any within `exclude_radius` of ANY
    `exclude_points` entry (so the papule's own bump — or a second nearby
    one — can never bias the locally-smoothed reference surface it is
    measured against; the exact 3-D counterpart of `analysis.lesions.
    local_background`'s 2-D mask-fill). Fit a local reference PLANE through
    the survivors (centroid + PCA normal, sign-disambiguated by the mesh's
    own outward vertex normals via `register.vertex_normals`). Elevation =
    the signed distance from P to that plane along the OUTWARD normal,
    clipped to >= 0 — a point RECESSED below its surroundings is not a
    bump (mirrors `analysis.wrinkles._ridge_response`'s own "ridges only,
    clip at zero" posture, for the opposite half of the same quantity).

    Returns one elevation per query point, same units as `verts`; `nan`
    where fewer than `min_neighbors` survive — undeterminable, never
    fabricated as 0 (this pipeline's "never fake a class from redness
    alone" rule starts here: it cannot fake a class from a fabricated
    elevation either).
    """
    from scipy.spatial import cKDTree

    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    query = np.atleast_2d(np.asarray(query_points, dtype=np.float64))
    exclude = np.atleast_2d(np.asarray(exclude_points, dtype=np.float64))

    vtree = cKDTree(verts)
    normals = register.vertex_normals(verts, faces)
    excl_tree = cKDTree(exclude) if exclude.size else None

    elevations = np.full(len(query), np.nan, dtype=np.float64)
    for i, p in enumerate(query):
        cand_idx = np.asarray(vtree.query_ball_point(p, smooth_radius), dtype=np.int64)
        if cand_idx.size == 0:
            continue
        cand = verts[cand_idx]
        if excl_tree is not None:
            excl_d, _ = excl_tree.query(cand, k=1)
            keep = excl_d > exclude_radius
            cand_idx, cand = cand_idx[keep], cand[keep]
        if len(cand) < min_neighbors:
            continue

        centroid = cand.mean(axis=0)
        _, _, vt = np.linalg.svd(cand - centroid, full_matrices=False)
        normal = vt[-1]
        _, nearest_idx = vtree.query(p)
        if normal @ normals[nearest_idx] < 0:
            normal = -normal
        # >0 recessed, <0 raised — analysis.wrinkles.valley_depth_at_points'
        # own sign convention, reused verbatim for a single shared mental
        # model across both modules (see module docstring).
        signed = float((centroid - p) @ normal)
        elevations[i] = max(0.0, -signed)   # keep only the RAISED half
    return elevations


@dataclass(frozen=True)
class CandidateElevation:
    """Per-candidate elevation aggregate — `candidate_elevation`'s return.
    `elevation_mm` is the ONLY field ever written into the shared
    `lesions.Lesion.elevation` (mm-or-None by that dataclass's own
    contract); `elevation_relative` + `ring_span` exist purely to drive
    THIS module's own relative-mode flat/raised classification (module
    docstring's "Non-metric honesty" section) and never leak into a
    lesion's public mm field."""

    elevation_mm: float | None
    elevation_relative: float | None
    ring_span: float | None   # mean mesh-native centroid-vertex -> ring-vertex
                                # distance — the local length scale the
                                # relative-mode aspect-ratio test needs
    reliable: bool


def candidate_elevation(
    center_uv: tuple[float, float], radius_uv: float,
    verts: np.ndarray, faces: np.ndarray, vertex_uv: np.ndarray, *,
    smooth_radius: float, exclude_radius: float, factor_mm_per_unit: float | None,
    min_reliable_samples: int = ELEVATION_MIN_RELIABLE_SAMPLES,
) -> CandidateElevation:
    """One candidate's elevation, sampled over its own small UV footprint
    (centroid + a ring — `_ring_uv`) rather than a single point, mirroring
    `analysis.wrinkles.line_depths`'s "sample the feature, take the
    aggregate" shape. `reliable=False` (all other fields `None`) when fewer
    than `min_reliable_samples` of the (up to `1 + RING_SAMPLE_COUNT`)
    samples produced a real (non-nan) elevation — mesh too sparse there, a
    hole in the surface, or the candidate sits off the reconstructed
    region entirely."""
    ring = _ring_uv(center_uv, radius_uv)
    idx = _nearest_vertices_by_uv(ring, vertex_uv)
    points = np.asarray(verts)[idx]

    elevations = bump_elevation_at_points(
        verts, faces, points, points,
        smooth_radius=smooth_radius, exclude_radius=exclude_radius,
    )
    valid = elevations[~np.isnan(elevations)]
    if valid.size < min_reliable_samples:
        return CandidateElevation(None, None, None, False)

    relative = float(valid.mean())
    span = None
    if len(points) > 1:
        span = float(np.linalg.norm(points[1:] - points[0:1], axis=1).mean())
    mm = relative * factor_mm_per_unit if factor_mm_per_unit else None
    return CandidateElevation(mm, relative, span, True)


# ── candidate detection (step 1 + the comedone-pass resolution) ────────


@dataclass(frozen=True)
class _Candidate:
    zone: str
    source: str          # 'erythema' | 'comedone'
    blob: lesions.Blob
    erythema: float       # hemoglobin_map value at the blob (0..1)
    units: str             # this candidate's own blob geometry units — 'mm' | 'relative'


def _diameter_px(diameter: float, units: str, px_per_mm: float | None) -> float:
    """A `Blob.diameter` (mm when metric, else already px) -> pixels,
    unconditionally — needed for every RASTER-space sampling operation
    (`centre_relative_brightness`, `_uv_radius`) regardless of scan units."""
    return diameter * px_per_mm if (units == "mm" and px_per_mm) else diameter


def _zone_at(zone_masks: dict[str, np.ndarray], row: int, col: int) -> str | None:
    for zid, m in zone_masks.items():
        if m[row, col]:
            return zid
    return None


def _blob_discs_mask(shape: tuple[int, int], blobs: list[lesions.Blob], *,
                      units: str, px_per_mm: float | None,
                      margin: float = COMEDONE_CLAIM_MARGIN) -> np.ndarray:
    """One inflated, equivalent-area circle per blob — the exclusion mask
    the comedone pass searches OUTSIDE of, so the two candidate passes
    never double-detect one physical lesion. Same area-preserving-circle
    approximation and "over-exclude, never under-exclude" margin reasoning
    as `analysis.pigment._spot_mask_from_blobs` (re-derived here, not
    imported: private to a sibling module)."""
    canvas = np.zeros(shape, dtype=np.uint8)
    for b in blobs:
        cx, cy = b.centroid
        d_px = _diameter_px(b.diameter, units, px_per_mm)
        r = max(int(round(d_px / 2.0 * margin)), 1)
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, 1, thickness=-1, lineType=cv2.LINE_8)
    return canvas.astype(bool)


def _run_erythema_pass(hemo: np.ndarray, work_mask: np.ndarray,
                        zone_masks: dict[str, np.ndarray], *, px_per_mm: float | None,
                        ) -> tuple[list[_Candidate], str]:
    """Spec step 1: erythema candidates from the haemoglobin map. Feeds
    papule/pustule/nodule/macule classification (every subtype whose table
    row has erythema "moderate" or "high" — see module docstring's
    "tension 1")."""
    blobs, units = lesions.detect_blobs(
        hemo, work_mask,
        scale_range_mm=(ERYTHEMA_MIN_DIAMETER_MM, ERYTHEMA_SEARCH_MAX_DIAMETER_MM),
        px_per_mm=px_per_mm, polarity="light",
        min_area_mm2=ERYTHEMA_MIN_AREA_MM2, circularity_min=ERYTHEMA_CIRCULARITY_MIN,
    )
    h, w = hemo.shape
    out: list[_Candidate] = []
    for b in blobs:
        cx, cy = b.centroid
        row = min(max(int(round(cy)), 0), h - 1)
        col = min(max(int(round(cx)), 0), w - 1)
        zid = _zone_at(zone_masks, row, col)
        if zid is None:
            continue
        out.append(_Candidate(zone=zid, source="erythema", blob=b,
                               erythema=b.mean_intensity, units=units))
    return out, units


def _run_comedone_pass(v_ch: np.ndarray, hemo: np.ndarray, work_mask: np.ndarray,
                        already_claimed: np.ndarray, zone_masks: dict[str, np.ndarray], *,
                        px_per_mm: float | None) -> tuple[list[_Candidate], str]:
    """Resolves module docstring's "tension 1": a SEPARATE, LOW-erythema
    candidate pass at follicular scale, gated OUT of any region an
    erythema-branch candidate already claimed. ONE shared "locally darker
    than its surround" detector (`polarity='dark'` on the V-channel)
    honestly serves BOTH open comedones (a starkly dark keratin plug — a
    strong instance of this signal) and closed ones (a milder shadow —
    still darker than its own immediate surround even though it reads
    "pale" in the ABSOLUTE terms `_classify` cares about); the open/closed
    split itself is a downstream classification decision (`_classify`),
    not a second detection modality. Comedones are structurally
    enlarged/plugged follicles — the same physical scale pores themselves
    occupy — so this reuses `lesions.detect_blobs` at that scale, exactly
    like `analysis.pores` does for its own (unrelated) purpose.

    A candidate whose OWN local erythema exceeds `ERYTHEMA_NONE_MAX` is
    dropped here even if it survived the disc-mask exclusion — comedones
    have no erythema by definition (subtype table); a locally-dark-but-
    erythematous blob is some OTHER lesion this pass has no business
    classifying.
    """
    mask = work_mask & ~already_claimed
    blobs, units = lesions.detect_blobs(
        v_ch, mask, scale_range_mm=(COMEDONE_MIN_DIAMETER_MM, COMEDONE_MAX_DIAMETER_MM),
        px_per_mm=px_per_mm, polarity="dark",
        min_area_mm2=COMEDONE_MIN_AREA_MM2, circularity_min=COMEDONE_CIRCULARITY_MIN,
    )
    h, w = v_ch.shape
    out: list[_Candidate] = []
    for b in blobs:
        cx, cy = b.centroid
        row = min(max(int(round(cy)), 0), h - 1)
        col = min(max(int(round(cx)), 0), w - 1)
        zid = _zone_at(zone_masks, row, col)
        if zid is None:
            continue
        d_px = _diameter_px(b.diameter, units, px_per_mm)
        erythema = _disc_mean(hemo, cx, cy, d_px / 2.0)
        if erythema > ERYTHEMA_NONE_MAX:
            continue
        out.append(_Candidate(zone=zid, source="comedone", blob=b, erythema=erythema, units=units))
    return out, units


# ── step 4: classification ──────────────────────────────────────────────


def _classify(*, source: str, elevation_state: str, elevation_mm: float | None,
              elevation_relative: float | None, ring_span: float | None,
              centre_delta: float) -> str:
    """Pure decision function — step 4's subtype table. Takes plain
    scalars, not a `_Candidate`/`Lesion` — trivially unit-testable against
    exact, hand-picked feature values per subtype, the same "test the
    deterministic decision chain directly" split `test_wrinkles.py`'s own
    module docstring documents as this codebase's testing convention.

    `elevation_state`: `'metric' | 'relative' | 'unavailable'` — see
    `candidate_elevation` / module docstring's "Non-metric honesty"
    section. `'unavailable'` -> `SUBTYPE_UNKNOWN` unconditionally, for
    every source — never guessed from erythema or brightness alone.
    """
    if elevation_state == "unavailable":
        return SUBTYPE_UNKNOWN

    if source == "comedone":
        if elevation_state == "metric":
            if elevation_mm <= NEAR_ZERO_ELEVATION_MM and centre_delta <= CENTRE_DARK_DELTA_MAX:
                return SUBTYPE_COMEDONE_OPEN
            if (COMEDONE_CLOSED_MIN_ELEVATION_MM <= elevation_mm <= COMEDONE_CLOSED_MAX_ELEVATION_MM
                    and centre_delta > CENTRE_DARK_DELTA_MAX):
                return SUBTYPE_COMEDONE_CLOSED
            # Elevation measured but matches neither comedone profile (e.g.
            # a candidate the low-erythema gate let through that is really
            # a small papule-in-formation) — no honest comedone label fits.
            return SUBTYPE_UNKNOWN
        # 'relative': open (~0mm) vs. closed (0.2-0.8mm) is a far finer gap
        # than macule-vs-papule's — deliberately not attempted here (module
        # docstring's "Non-metric honesty" section).
        return SUBTYPE_UNKNOWN

    # source == "erythema": papule / pustule / nodule / macule
    if elevation_state == "metric":
        if elevation_mm <= NEAR_ZERO_ELEVATION_MM:
            return SUBTYPE_MACULE
        if elevation_mm > NODULE_MIN_ELEVATION_MM:
            return SUBTYPE_NODULE
        return SUBTYPE_PUSTULE if centre_delta >= CENTRE_BRIGHT_DELTA_MIN else SUBTYPE_PAPULE

    # 'relative': flat-vs-raised only, via the dimensionless aspect-ratio
    # test (module docstring's "Non-metric honesty" section) — never nodule.
    if ring_span is None or ring_span <= 1e-9 or elevation_relative is None:
        return SUBTYPE_UNKNOWN
    if elevation_relative <= FLAT_ASPECT_FRACTION * ring_span:
        return SUBTYPE_MACULE
    return SUBTYPE_PUSTULE if centre_delta >= CENTRE_BRIGHT_DELTA_MIN else SUBTYPE_PAPULE


# ── step 7: porphyrin corroboration (dependency injection — see module
# docstring; no analysis/porphyrin.py exists yet) ───────────────────────


def _uv_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _porphyrin_corroborated(centroid_uv: tuple[float, float], zone: str,
                             porphyrin_lesions: Sequence[lesions.Lesion] | None,
                             gate_uv: float) -> bool:
    """Spec step 7: a candidate co-located with a porphyrin finding is
    "corroborated" — raises confidence, never changes the subtype
    (geometry alone still decides the class; corroboration is evidence the
    erythema is follicular in origin, not a reason to override what
    elevation already measured).

    A simple nearest-same-zone-within-gate test — NOT `lesions.
    match_lesions`'s greedy bipartite matching, which solves a different
    problem (pairing two whole SCANS' lesions 1:1 for cross-scan
    identity). Here, several porphyrin flecks legitimately sitting inside
    one acne lesion's footprint should ALL corroborate it — a
    proximity/containment test, not an exclusive pairing. Never crosses a
    zone boundary, same rule `match_lesions` itself enforces.
    """
    if not porphyrin_lesions:
        return False
    for p in porphyrin_lesions:
        if p.zone != zone:
            continue
        if _uv_dist(p.centroid_uv, centroid_uv) <= gate_uv:
            return True
    return False


def _confidence(cand: _Candidate, subtype: str, corroborated: bool) -> float:
    """Base confidence from the candidate's own detection-strength signal —
    `erythema` (already 0..1 normalised) for the erythema branch, `1 -
    centre_delta`-style darkness proxy for the comedone branch (whose
    erythema is deliberately near-zero by definition, so it carries no
    detection-strength signal of its own). `SUBTYPE_UNKNOWN` is still a
    genuine detection (reduced, not zeroed); porphyrin corroboration is an
    ADDITIVE boost applied last, per step 7 ("raises confidence
    without changing the subtype")."""
    if cand.source == "erythema":
        base = float(np.clip(cand.erythema, 0.05, 0.95))
    else:
        base = float(np.clip(0.5 - cand.blob.mean_intensity / 2.0, 0.05, 0.95))
    if subtype == SUBTYPE_UNKNOWN:
        base *= UNKNOWN_CONFIDENCE_PENALTY
    if corroborated:
        base = min(1.0, base + PORPHYRIN_CONFIDENCE_BOOST)
    return round(float(base), 3)


# ── the per-lesion record — composition, not modification of
# analysis.lesions.Lesion (see module docstring) ────────────────────────


@dataclass(frozen=True)
class AcneLesion:
    """The acne per-lesion record: the shared `lesions.Lesion` (kind=
    'acne') plus the one extra field the acne method requires that
    the shared shape has no slot for."""

    lesion: lesions.Lesion
    porphyrin_corroborated: bool


# ── step 6: severity — lesion-count banding, IGA-spirited, self-
# referential (module docstring's regulatory-posture section) ──────────


def _piecewise_severity(band: list[tuple[float, float]], raw: float) -> float:
    """Same piecewise-linear algorithm as `severity.to_severity` —
    reimplemented, not imported: that function reads `severity.BANDS`, a
    dict that only understands the OLD zone-level concerns; this module
    does not extend `severity.py` to add a key for a metric it doesn't have
    (per-zone weighted lesion count, not a zone-mean raw value)."""
    if raw <= band[0][0]:
        return band[0][1]
    if raw >= band[-1][0]:
        return band[-1][1]
    for (t0, s0), (t1, s1) in zip(band, band[1:]):
        if t0 <= raw <= t1:
            return round(s0 + (raw - t0) / (t1 - t0) * (s1 - s0), 1)
    return band[-1][1]  # pragma: no cover — unreachable given the monotonicity assert


def acne_severity_raw(subtype_counts: dict[str, int]) -> float:
    """Weighted lesion count — step 6: "lesion-count banding in the
    IGA spirit". `SUBTYPE_UNKNOWN` contributes nothing (an unclassified
    detection is not evidence of a specific severity level).

    Read together with `to_acne_severity`: contributing nothing to the RAW
    is not the same as scoring mild — a population that is entirely
    unclassified has no raw to band at all, and `to_acne_severity` returns
    None there rather than letting this function's 0.0 become "clear
    skin"."""
    return sum(LESION_WEIGHT.get(st, 0.0) * n for st, n in subtype_counts.items())


def _classified_total(subtype_counts: dict[str, int]) -> int:
    """Detections this module was able to put a subtype on — i.e.
    everything except `SUBTYPE_UNKNOWN`."""
    return sum(n for st, n in subtype_counts.items() if st != SUBTYPE_UNKNOWN)


def to_acne_severity(subtype_counts: dict[str, int]) -> float | None:
    """raw -> 1.0..5.0, or **None** when there is no honest band to assign.
    PROVISIONAL (`bands_provisional` always True on this concern's output —
    no golden set exists yet) and explicitly NOT a diagnosis
    or a treatment grade (module docstring's regulatory-posture section) —
    self-referential to this module's own 1-5 scale only.

    None specifically when detections exist but EVERY one of them is
    `SUBTYPE_UNKNOWN` (elevation undeterminable — no mesh, or too few
    reliable samples). `acne_severity_raw` scores that population 0.0,
    which bands to 1.0: the mildest possible score, i.e. "clear skin". That
    would mean "we found 50 inflammatory lesions and cannot classify them"
    rendering identically to "you have no acne" — the exact defect the rule
    "unmeasured is absent, never a default" exists to prevent (a mildest-band
    default tells the person scanned that unmeasured skin is perfect).
    `_classify` already does the honest thing by refusing to guess a subtype without geometry; this is the
    other half of that honesty, on the number a clinician actually reads.

    Zero detections is a genuinely different case and DOES score 1.0: the
    zone was measured, nothing was found. Absence of evidence we looked
    for is a measurement; evidence we could not interpret is not."""
    if not subtype_counts:
        return _piecewise_severity(ACNE_SEVERITY_BAND, 0.0)
    if _classified_total(subtype_counts) == 0:
        return None
    return _piecewise_severity(ACNE_SEVERITY_BAND, acne_severity_raw(subtype_counts))


# ── step 5: per-zone counts by subtype, active vs. post totals ─────────

FLAG_UNKNOWN_DOMINANT = "unknown_dominant"
# Attached to a zone (and unioned into the face-level `flags`) when the
# unclassified population is at least as large as the classified one — the
# banded severity then describes a minority of what was actually detected,
# so the number must not be read on its own. The all-unknown case is the
# extreme of this, and additionally carries `severity: None`.

FLAG_COORDINATE_SPACE_UNVERIFIED = "coordinate_space_unverified"
# Mesh geometry was supplied but this call's pixel->UV mapping is a
# photo-frame stand-in, so a vertex lookup would sample the wrong point on
# the mesh — see `compute_acne`'s `input_uv_space` parameter.


def _zone_entry(subtype_counts: dict[str, int]) -> dict[str, Any]:
    active = sum(n for st, n in subtype_counts.items() if st in ACTIVE_SUBTYPES)
    post = sum(n for st, n in subtype_counts.items() if st in POST_SUBTYPES)
    comedone = sum(n for st, n in subtype_counts.items() if st in COMEDONE_SUBTYPES)
    unknown = subtype_counts.get(SUBTYPE_UNKNOWN, 0)
    flags: list[str] = []
    if unknown > 0 and unknown >= _classified_total(subtype_counts):
        flags.append(FLAG_UNKNOWN_DOMINANT)
    return {
        "counts": dict(subtype_counts),
        "active_total": active,
        "post_total": post,
        "comedone_total": comedone,
        "unknown_total": unknown,
        "severity": to_acne_severity(subtype_counts),
        "flags": flags,
        "bands_provisional": True,
    }


# ── orchestration ────────────────────────────────────────────────────────


def _absent(reason: str) -> dict[str, Any]:
    return {
        "concern": CONCERN_NAME, "available": False, "source_modes": [MODE_CPL],
        "units": None, "elevation_units": None, "bands_provisional": True, "flags": [],
        "reason_absent": reason, "zones": {}, "global": None, "lesions": [],
        "uv_space": lesions.UV_SPACE_PHOTO_FRAME_APPROX,
    }


def compute_acne(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    vertex_uv: np.ndarray | None = None,
    factor_mm_per_unit: float | None = None,
    mesh_smooth_radius: float | None = None,
    mesh_exclude_radius: float | None = None,
    exclude_mask: np.ndarray | None = None,
    porphyrin_lesions: Sequence[lesions.Lesion] | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    input_uv_space: str = lesions.UV_SPACE_ATLAS,
) -> dict[str, Any]:
    """Full acne pipeline. `mode_images[MODE_CPL]` — like every array
    parameter here — is by DEFAULT a UV-ATLAS bake (module docstring's
    "Coordinate space" section), NOT a raw per-pose photo, matching
    `analysis.wrinkles.detect_lines`'s own contract exactly so one future
    atlas bake can serve both concerns.

    A caller working in PHOTO space (as `analysis.concerns.
    compute_new_concern_payloads` does today — every other new concern is
    photo-space per-pose) must say so with `input_uv_space=
    lesions.UV_SPACE_PHOTO_FRAME_APPROX`, and inject the real photo->atlas
    mapping as `pixel_to_uv` when one exists. This is not bookkeeping: the
    mesh lookup (`candidate_elevation` -> `_nearest_vertices_by_uv`) reads
    the SAME (u, v) this function derives for `centroid_uv`, so feeding it
    photo-frame fractions samples elevation at the wrong point on the mesh
    — silently, with `reliable` still True, because the wrong vertices
    still have neighbours. Elevation is the entire justification for this
    concern existing, so an unverifiable mapping forces `elevation_state`
    to `'unavailable'` (every subtype -> `SUBTYPE_UNKNOWN`, step 10's
    own posture) and raises `FLAG_COORDINATE_SPACE_UNVERIFIED`, rather than
    producing confidently-wrong papule/macule/nodule classifications with
    no error, no nan and no flag. `pixel_to_uv` returning a real atlas UV
    for a point restores the full elevation path for that candidate.

    Absence propagates: returns `available: False` with a
    populated `reason_absent` when CPL (channel `cpl`) is missing — never a zero,
    never a default. Mesh geometry (`verts`/`faces`/`vertex_uv`) is
    OPTIONAL: its absence does NOT make the concern absent (erythema/
    centre-brightness detection still runs), it only degrades every
    elevation-dependent subtype to `SUBTYPE_UNKNOWN` (step 10 —
    honestly reported via `flags` and the per-lesion result, never
    silently). `mesh_smooth_radius`/`mesh_exclude_radius` (in the mesh's
    own native units) are REQUIRED whenever mesh geometry is supplied —
    deliberately no auto-derived default, the same posture `analysis.
    wrinkles.detect_lines` already takes for the identical situation (a
    non-metric mesh's native units are arbitrary; guessing a conversion
    would be exactly the unit confusion "mm only when metric" exists to prevent).

    `porphyrin_lesions`: optional already-detected `Lesion` records
    (kind='porphyrin') for step 7's corroboration — see module
    docstring; no porphyrin module is imported. Note their
    `centroid_uv` must live in the SAME space as this call's own (the
    corroboration gate is a 1mm UV distance), which `input_uv_space` +
    `pixel_to_uv` now make checkable instead of assumed.
    """
    if input_uv_space not in lesions.UV_SPACES:
        raise ValueError(f"input_uv_space must be one of {lesions.UV_SPACES}, "
                          f"got {input_uv_space!r}")
    cpl = mode_images.get(MODE_CPL)
    if cpl is None:
        return _absent(f"CPL mode ({MODE_CPL}) not present in export")
    cpl = np.asarray(cpl, dtype=np.uint8)
    if cpl.shape[:2] != face_mask.shape:
        raise ValueError(f"CPL atlas shape {cpl.shape[:2]} != face_mask {face_mask.shape}")
    for zid, zmask in zone_masks.items():
        if zmask.shape != face_mask.shape:
            raise ValueError(f"zone '{zid}' mask shape {zmask.shape} != face_mask {face_mask.shape}")

    if verts is not None or faces is not None or vertex_uv is not None:
        if verts is None or faces is None or vertex_uv is None:
            raise ValueError("verts/faces/vertex_uv must be given together, or not at all")
        if mesh_smooth_radius is None or mesh_exclude_radius is None:
            raise ValueError(
                "mesh_smooth_radius and mesh_exclude_radius (mesh-native units) are "
                "required whenever mesh geometry is supplied — see docstring: this "
                "function refuses to guess a unit conversion for a possibly-relative mesh"
            )
    have_mesh = verts is not None

    work_mask = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    if not work_mask.any():
        return _absent("face mask empty (no pixels to analyse after exclusions)")

    hemo = hemoglobin_map(cpl, work_mask)
    v_ch = value_channel(cpl)

    erythema_candidates, e_units = _run_erythema_pass(hemo, work_mask, zone_masks, px_per_mm=px_per_mm)
    claimed = _blob_discs_mask(face_mask.shape, [c.blob for c in erythema_candidates],
                                units=e_units, px_per_mm=px_per_mm)
    comedone_candidates, _c_units = _run_comedone_pass(
        v_ch, hemo, work_mask, claimed, zone_masks, px_per_mm=px_per_mm)
    all_candidates = erythema_candidates + comedone_candidates

    photo_shape = face_mask.shape
    gate_uv = PORPHYRIN_CORROBORATION_GATE_MM * (
        px_per_mm if px_per_mm is not None else lesions.RELATIVE_UV_PER_MM)

    lesions_out: list[AcneLesion] = []
    by_zone_subtype: dict[str, dict[str, int]] = {}
    any_metric_elevation = False
    any_relative_elevation = False
    # A CALL-level property, not a per-lesion one: mesh geometry with no
    # way to reach atlas UV can never be sampled, so the flag is honest
    # even on a scan where nothing was detected (a consumer seeing "mesh
    # present, 0 lesions" would otherwise assume elevation was checked).
    # An injected mapping that returns None for one specific point
    # escalates it per candidate below.
    coordinate_space_unverified = (have_mesh and pixel_to_uv is None
                                   and input_uv_space != lesions.UV_SPACE_ATLAS)

    for cand in all_candidates:
        cx, cy = cand.blob.centroid
        # A real injected mapping yields TRUE atlas UV; otherwise the
        # pixel-fraction fallback is atlas UV only if the caller declared
        # these arrays to BE the atlas.
        uv = pixel_to_uv(cx, cy) if pixel_to_uv is not None else None
        uv_space = lesions.UV_SPACE_ATLAS
        if uv is None:
            uv = _rc_to_uv(cx, cy, photo_shape)
            uv_space = input_uv_space
        atlas_uv = uv_space == lesions.UV_SPACE_ATLAS
        diameter_px = _diameter_px(cand.blob.diameter, cand.units, px_per_mm)

        elevation_state = "unavailable"
        elevation_mm = elevation_relative = ring_span = None
        if have_mesh and not atlas_uv:
            # The mesh is real, but the point we would look it up at is
            # not — see the docstring. Refuse the sample rather than
            # classify off a wrong vertex neighbourhood.
            coordinate_space_unverified = True
        elif have_mesh:
            radius_uv = _uv_radius(diameter_px, photo_shape)
            ce = candidate_elevation(
                uv, radius_uv, verts, faces, vertex_uv,
                smooth_radius=mesh_smooth_radius, exclude_radius=mesh_exclude_radius,
                factor_mm_per_unit=factor_mm_per_unit,
            )
            if ce.reliable:
                elevation_relative, ring_span = ce.elevation_relative, ce.ring_span
                if factor_mm_per_unit and ce.elevation_mm is not None:
                    elevation_state, elevation_mm = "metric", ce.elevation_mm
                    any_metric_elevation = True
                else:
                    elevation_state = "relative"
                    any_relative_elevation = True

        centre_delta = centre_relative_brightness(v_ch, cx, cy, diameter_px)
        subtype = _classify(
            source=cand.source, elevation_state=elevation_state, elevation_mm=elevation_mm,
            elevation_relative=elevation_relative, ring_span=ring_span, centre_delta=centre_delta,
        )

        corroborated = _porphyrin_corroborated(uv, cand.zone, porphyrin_lesions, gate_uv)
        confidence = _confidence(cand, subtype, corroborated)

        by_zone_subtype.setdefault(cand.zone, {})
        by_zone_subtype[cand.zone][subtype] = by_zone_subtype[cand.zone].get(subtype, 0) + 1

        # Lesion.elevation contract: mm-or-None ONLY (module docstring's
        # "Elevation" section) — the relative-mode signal never leaks in.
        lesion_elevation = elevation_mm if elevation_state == "metric" else None

        lesion = lesions.Lesion(
            id=lesions.lesion_id("acne", cand.zone, uv), kind="acne", subtype=subtype,
            zone=cand.zone, centroid_uv=uv, area=cand.blob.area, diameter=cand.blob.diameter,
            elevation=lesion_elevation, intensity=float(np.clip(cand.erythema, 0.0, 1.0)),
            confidence=confidence, uv_space=uv_space,
        )
        lesions_out.append(AcneLesion(lesion=lesion, porphyrin_corroborated=corroborated))

    zones_out: dict[str, Any] = {}
    weights: dict[str, int] = {}
    for zid, zmask in zone_masks.items():
        area_px = int((zmask & work_mask).sum())
        if area_px == 0:
            continue
        zones_out[zid] = _zone_entry(by_zone_subtype.get(zid, {}))
        weights[zid] = area_px

    global_block: dict[str, Any] | None = None
    if zones_out:
        global_block = {
            "active_total": sum(z["active_total"] for z in zones_out.values()),
            "post_total": sum(z["post_total"] for z in zones_out.values()),
            "comedone_total": sum(z["comedone_total"] for z in zones_out.values()),
            "unknown_total": sum(z["unknown_total"] for z in zones_out.values()),
            "severity": None,
        }
        # Two gates, both of them the SAME honesty rule `to_acne_severity`
        # applies per zone, lifted to the face:
        #  * a zone whose whole detected population is unclassifiable has
        #    `severity: None` and must not be averaged in as if it were a
        #    measured 1.0 (the "never a fabricated number in the
        #    aggregate" rule `severity._concern_block` already applies by
        #    counting only ok-zones);
        #  * and if NOTHING on the whole face could be classified while
        #    detections exist, the face score itself is absent — averaging
        #    the zones that merely found nothing would report the best
        #    possible number for a face covered in lesions we could not
        #    interpret. A face with even one classified lesion still
        #    scores (and carries `unknown_dominant` when the unclassified
        #    population dominates), because refusing to score a genuinely
        #    severe finding is its own dishonesty.
        face_classified = (global_block["active_total"] + global_block["post_total"]
                           + global_block["comedone_total"])
        scored = [zid for zid in zones_out if zones_out[zid]["severity"] is not None]
        if (len(scored) >= MIN_OK_ZONES_FOR_GLOBAL
                and not (global_block["unknown_total"] > 0 and face_classified == 0)):
            total_w = sum(weights[zid] for zid in scored) or len(scored)
            global_block["severity"] = round(
                sum(weights[zid] * zones_out[zid]["severity"] for zid in scored) / total_w, 1)

    flags: list[str] = []
    if not have_mesh:
        flags.append("no_mesh_geometry")
    elif not any_metric_elevation and any_relative_elevation:
        flags.append("elevation_relative_only")
    if coordinate_space_unverified:
        flags.append(FLAG_COORDINATE_SPACE_UNVERIFIED)
    if any(FLAG_UNKNOWN_DOMINANT in z["flags"] for z in zones_out.values()):
        flags.append(FLAG_UNKNOWN_DOMINANT)

    return {
        "concern": CONCERN_NAME,
        "available": True,
        "source_modes": [MODE_CPL],
        "units": ("mm" if px_per_mm else "relative"),               # lesion area/diameter
        "elevation_units": ("mm" if any_metric_elevation else
                             ("relative" if any_relative_elevation else None)),
        "bands_provisional": True,
        "flags": flags,
        "reason_absent": None,
        "zones": zones_out,
        "global": global_block,
        "lesions": lesions_out,
        "uv_space": lesions.block_uv_space(
            pixel_to_uv is not None or input_uv_space == lesions.UV_SPACE_ATLAS,
            [al.lesion for al in lesions_out]),
    }


# ── step 8: cross-scan identity ─────────────────────────────────────────


def match_acne(baseline: Sequence[lesions.Lesion], target: Sequence[lesions.Lesion], *,
               gate_mm: float = DEFAULT_MATCH_GATE_MM,
               px_per_mm: float | None = None) -> dict[str, Any]:
    """Cross-scan identity ('12 active -> 4 active'). Thin
    wrapper around the shared `lesions.match_lesions` ("implement
    once, share" — brown spots and acne both route through it), adding the
    clinician headline this concern exists to report:
    active/post counts on each side of the match, not just the raw
    matched/new/resolved lesion lists. `baseline`/`target` should already
    be filtered to this scan's own acne lesions (kind='acne') — filtering
    by kind is the CALLER's job, mirroring `match_lesions`'s own division
    of responsibility (it has no opinion on `kind` either)."""
    result = lesions.match_lesions(baseline, target, gate_mm=gate_mm, px_per_mm=px_per_mm)

    def _count(seq: Sequence[lesions.Lesion], subtypes: frozenset[str]) -> int:
        return sum(1 for lesion in seq if lesion.subtype in subtypes)

    result["active_before"] = _count(baseline, ACTIVE_SUBTYPES)
    result["active_after"] = _count(target, ACTIVE_SUBTYPES)
    result["post_before"] = _count(baseline, POST_SUBTYPES)
    result["post_after"] = _count(target, POST_SUBTYPES)
    return result
