# SPDX-License-Identifier: Apache-2.0
"""analysis.uvmetrics — the `uv_spots` (sub-surface pigment, NEW) and
`porphyrin` (C. acnes fluorescence, NEW) concerns.
Both concerns are ABSENT (ground rule 1) without their source channel
— `compute_uv_spots`/`compute_porphyrin` return a payload with
`available: False` + a populated `reason_absent`, never a zero/default.
`porphyrin` has a SECOND required source (its concern definition: "UV (8) +
the pore mask from concern 3") and is equally absent without it — see
`compute_porphyrin`'s docstring for why a missing pore mask is a
guaranteed zero rather than a measurement.

DIFFERENT SOURCE MODES, on purpose (see MODE_BW_TEXTURE's own docstring):
`uv_spots` reads `mode_images[MODE_BW_TEXTURE]` (4) — the device's own
high-contrast black-and-white chart, dramatically crisper than the raw
capture. `porphyrin` reads `mode_images[MODE_UV]` (8) — it needs the raw
photo's HUE (a reddish-orange glow against blue-green background
fluorescence), which a black-and-white chart cannot carry. They otherwise
still share the pipeline below (porphyrin's step 1 is explicitly "as for
uv_spots") — each on its own image, held in each function's own local
`uv_img` variable, never crossed.

Shared machinery (porphyrin's step 1 is explicitly "as for uv_spots")
-----------------------------------------------------------------------
Both concerns share two pieces of machinery before they diverge:

1. `flat_field_correct` — large-sigma illumination-field estimate (this
   device's UV vignetting is severe) divided out. Reuses
   `analysis.lesions.local_background` (a MEDIAN, not mean/Gaussian, blur)
   for the illumination estimate — a median is exactly as appropriate for
   "the smooth vignetting trend, robust to the very spots this step must
   not be biased by" as it already is for `local_background`'s own
   documented "background is a slowly-varying trend" role; no new
   primitive needed.
2. `build_artefact_mask` — excludes known bad pixels BEFORE detection.
   Two different provenances, on purpose:
   * Geometric artefacts (eyebrows, lashes, hairline, facial hair, lip
     vermilion, any pixel a poisoned/dropped UV view leaves unusable) come
     in as the SAME `exclude_mask: HxW bool | None` convention every other
     concern module in this tree already uses (`concerns.py`,
     `pigment.py`, `pores.py` — see e.g. `concerns.py`: "`exclude_mask`:
     HxW bool of brow/lip pixels to drop") — built by a caller (`stage.py`,
     out of this module's scope) from face-parser regions, not
     rebuilt here.
   * Chin-rest glow is UV-specific and nothing upstream is UV-aware, so
     THIS module detects it photometrically (`detect_chin_rest_glow`) —
     the one artefact type this file owns end to end.

HSV convention (read this before touching the porphyrin H/S/V gates)
-----------------------------------------------------------------------
`cv2.cvtColor(..., COLOR_RGB2HSV)` behaves DIFFERENTLY by dtype: on a
uint8 array it packs H into a byte (0-179, half-scale) and S/V into bytes
(0-255); on a **float32** array it leaves H in real DEGREES (0-360) and S
as a true ratio in [0,1], with V in the *input's own scale* (verified
empirically while building this module — `cv2.cvtColor` has no
documented promise either way, and getting this wrong silently shifts
every hue threshold by 2x). The concern definition's H thresholds are in
degrees ("H ∈ [0°,25°] ∪ [340°,360°]"), so every HSV conversion in this
module feeds `cv2.cvtColor` a **float32** RGB array (values kept in their
native 0-255 range, never pre-normalized to [0,1]) specifically so H
comes back in degrees and V comes back directly comparable to this
codebase's usual 0-255 gray scale, with no rescale step of our own to get
wrong.

Porphyrin's flat-field correction touches ONLY the V channel, not R/G/B
independently or S/H — this is not a shortcut, it is the mathematically
exact result of a uniform multiplicative correction. If true vignetting
is `observed = true_color * L(x, y)` (a scalar field applied equally to
R, G, B — the standard lens/illumination-falloff model), then for
HSV: `V = max(R,G,B)` scales by the same `L`, so correcting V by that
field alone reproduces exactly what correcting R, G, B independently and
re-deriving HSV would; `S = (max−min)/max` and `H` (both pure ratios
between channels) are invariant to a uniform positive rescale, so leaving
them untouched is not an approximation — it is the correct answer, not a
shortcut, matching the concern definition's emphasis on which channels the
candidate gates read ("S above the zone's robust saturation floor, V
above the local background" — never a hue correction).

Why porphyrin's own per-zone gates aren't all face-wide
-----------------------------------------------------------------------
`pores.py` already established a "run rejection gates face-wide, band
per-zone" split for pores, reasoned there as "a photometric question with
no obvious zone-dependence". Porphyrin's own definition draws the
per-zone line differently and explicitly ("S above **the zone's**
robust saturation floor" vs "V above **the local** background" — two
deliberately different words for two deliberately different scopes), so
this module honours that literal split rather than reusing pores.py's:
the saturation floor is a ZONE-scoped population statistic
(`lesions.robust_floor` over each zone's own saturation pixels — zones
here are thousands of pixels, in no danger of starving a median/MAD
estimate the way a hypothetical much-finer partition could), while V's
"local background" is the usual SPATIAL `lesions.local_background` field,
evaluated per pixel. The clinically meaningful T-zone/U-zone density
DIFFERENCE is the entire point of this concern ("the clinically
meaningful partition") — a face-wide acceptance floor risks smearing
exactly the cross-zone contrast the concern exists to report, unlike
pores' own accept/reject gates, which do not feed a cross-zone
comparison the same way.

Confounder flags ("emit flags, never a silently wrong number")
-----------------------------------------------------------------------
`recently_cleansed` / `possible_cosmetic_fluorescence` / `facial_hair`
are attached PER ZONE (`zones[zid]["flags"]`) and unioned into the
top-level provenance `flags` list, so a consumer reading only the
headline still sees "something needs a second look" without necessarily
drilling into every zone.

Copy rule (porphyrin's own "Copy rule", "enforced at the serializer, not
by convention")
-----------------------------------------------------------------------
`PORPHYRIN_COPY` below carries both the clinician string (may name
*C. acnes*) and the subject-facing `customer` string (must never name an
organism) as
data, shipped verbatim in every `compute_porphyrin` result (available or
not — it is a label for the concern, not a finding). This is the
"enforced at the serializer" mechanism: `test_uvmetrics.py` asserts the
subject-facing strings never contain an organism name, so the guarantee is
machine-checked, not just documented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from ai3dskin.analysis import lesions as L
from ai3dskin.analysis.pores import pore_mask as _compute_pore_mask

# ── mode-id contract (texturing.channelmap.CHANNELS) — local constants, matching
# analysis.concerns/analysis.pores's own convention of not importing
# another module's constants ─────────────────────────────────────────────
MODE_PPL = 3
MODE_UV = 8
#: The device's own black-and-white "UV high-contrast chart" (device-
#: computed, per `texturing/channelmap.py`'s mode table — category "analysis",
#: not "photo" like MODE_UV). `compute_uv_spots`'s dark-patch/point pigment
#: detection reads THIS, not MODE_UV — measured on a real scan, MODE_UV's
#: own dynamic range is 1-217 (std 31) against this chart's full 0-255
#: (std 79): a low-contrast, noisy raw capture makes for imprecise detected
#: boundaries, and this is what a clinician (and this codebase's own user)
#: actually reads as "where the UV damage is". Correlation with MODE_UV is
#: 0.73 — related, not identical — and with plain visible-light RGB only
#: 0.54 (LOWER than MODE_UV's own 0.83 vs RGB), so switching source does not
#: blur the hidden-vs-visible distinction; if anything it sharpens it.
#:
#: `compute_porphyrin` does NOT move to this constant — it gates on HUE (a
#: reddish-orange glow against blue-green background fluorescence), and a
#: black-and-white chart has no colour channel to gate on. Porphyrin keeps
#: reading MODE_UV exactly as before.
MODE_BW_TEXTURE = 4

CONCERN_UV_SPOTS = "uv_spots"
CONCERN_PORPHYRIN = "porphyrin"

MIN_OK_ZONES_FOR_GLOBAL = 3   # matches analysis.severity's own threshold,
                               # re-declared locally (established per-module convention)
RELATIVE_DENSITY_AREA_UNIT = 1.0e4
# density_relative = count / zone_area_px * this ("count per 10,000 px^2")
# — same SHAPE `analysis.pores`'s own `RELATIVE_DENSITY_AREA_UNIT` uses;
# not the same constant/pipeline, re-declared locally per this module's
# own MODE_* convention above.


# =====================================================================
# small shared primitives (re-derived locally, not imported — every
# sibling concern module in this tree takes the same posture toward
# another module's PRIVATE helpers; see e.g. pores.py's own header)
# =====================================================================


def _gray(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> float64 HxW luma. HxW input passes through
    unchanged (as float64) — matches `analysis.concerns`/`analysis.pores`'s
    own `_gray` exactly."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    raise ValueError(f"expected an HxW or HxWx3 RGB image, got shape {arr.shape}")


def _effective_px_per_mm(mask: np.ndarray, px_per_mm: float | None) -> float:
    """Same contract/fallback as `lesions._effective_px_per_mm` — re-derived
    locally (private to that module) rather than imported, matching
    `analysis.pigment`/`analysis.pores`'s own identical re-derivation."""
    if px_per_mm is not None:
        if px_per_mm <= 0:
            raise ValueError(f"px_per_mm must be positive, got {px_per_mm!r}")
        return float(px_per_mm)
    cols = np.where(mask.any(axis=0))[0]
    span = float(cols.max() - cols.min() + 1) if cols.size else float(mask.shape[1])
    return span / L.NOMINAL_FACE_WIDTH_MM


def _piecewise_severity(band: list[tuple[float, float]], raw: float) -> float:
    """Piecewise-linear raw -> severity, clamped to [1.0, 5.0], 1 decimal.
    Same algorithm as `analysis.severity.to_severity` — this module's own
    copy over its own band tables (that registry is keyed to the 5 legacy
    concerns only, and this file must not edit it)."""
    if raw <= band[0][0]:
        return band[0][1]
    if raw >= band[-1][0]:
        return band[-1][1]
    for (t0, s0), (t1, s1) in zip(band, band[1:]):
        if t0 <= raw <= t1:
            frac = (raw - t0) / (t1 - t0)
            return round(float(s0 + frac * (s1 - s0)), 1)
    return band[-1][1]   # unreachable given strictly-increasing bands


def _default_pixel_to_uv(shape: tuple[int, int]) -> Callable[[float, float], tuple[float, float]]:
    """Photo-frame-normalized (u, v) fallback — same documented
    approximation `analysis.pigment._default_px_to_uv` /
    `analysis.pores._build_lesion` already use when no real photo -> atlas
    mapping is supplied: honest within ONE scan, not claimed accurate for
    cross-scan comparison. Re-derived, not imported (private elsewhere)."""
    h, w = shape

    def _fn(x: float, y: float) -> tuple[float, float]:
        u = x / max(w - 1, 1)
        v = 1.0 - y / max(h - 1, 1)
        return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))

    return _fn


def _connected_component_count(mask: np.ndarray) -> int:
    """How many separate blobs `mask` contains — used as an approximate
    follicle count for the `recently_cleansed` confounder check (from the
    SAME `pore_mask` this module already required, rather than a second,
    possibly-inconsistent count source)."""
    if not mask.any():
        return 0
    n_labels, _labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return n_labels - 1   # label 0 is background


@dataclass(frozen=True)
class _ZoneBlob:
    """One accepted spot (`lesions.detect_graded_spots` record, carried as a
    `lesions.Blob`) + the zone it was found in —
    same tiny intermediate shape as `analysis.pigment._RawSpot`, shared
    here across both of this module's concerns."""
    zone: str
    blob: L.Blob


# =====================================================================
# Shared UV pipeline: flat-field correction + artefact masking
# =====================================================================

UV_FLATFIELD_SIGMA_MM = 45.0
# "Large-σ blur of the face region" (step 1 of both UV concerns). Chosen as a good fraction
# (~30%) of NOMINAL_FACE_WIDTH_MM (150mm) — large enough that no genuine
# lesion this module detects (uv_spots up to 30mm, porphyrin up to 1.2mm)
# could bias the illumination estimate, small enough to still track
# genuine left-vs-right frame falloff distinctly rather than collapsing
# the whole face to one global brightness scalar. The chin-rest fixes
# camera-to-subject distance, so "mm of face" and "pixels of frame" stay
# in a roughly fixed ratio across captures on this device — the same
# assumption `lesions.py`'s own "~150mm face" nominal scale already
# leans on. Provisional: no calibrated flat-field target exists yet.

UV_FLATFIELD_FLOOR_FRACTION = 0.15
# Floor for the illumination estimate before dividing, as a fraction of
# its own robust reference level — guards a division blow-up wherever the
# (median-based) illumination estimate legitimately reads near zero
# (e.g. a corner starved of covered pixels feeding `local_background`'s
# own downsampled median) without silently 0/0-ing the correction there.


def flat_field_correct(gray: np.ndarray, mask: np.ndarray, *,
                        px_per_mm: float | None) -> np.ndarray:
    """Divide out the estimated illumination field — step 1 of both UV
    concerns ("Flat-field correct..."). `gray` is any single-channel
    field in this codebase's usual 0-255 scale (`_gray`'s own luma, or an
    HSV V channel fed on the same scale — see module docstring's HSV
    note). Pixels OUTSIDE `mask` pass through UNCHANGED (unlike
    `lesions.local_background`'s own "zero outside coverage" convention —
    that function's output is only ever used for a same-mask subtraction;
    this one's output is the WORKING IMAGE going forward, so zeroing
    outside the mask would corrupt any downstream generic use of it).

    Returns a float64 array clipped to [0, 255] (matches every other
    single-channel field in this codebase)."""
    gray = np.asarray(gray, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if gray.shape != mask.shape:
        raise ValueError(f"gray {gray.shape} and mask {mask.shape} must match")
    out = gray.copy()
    if not mask.any():
        return out

    illum = L.local_background(gray, mask, sigma_mm=UV_FLATFIELD_SIGMA_MM, px_per_mm=px_per_mm)
    ref = float(np.median(illum[mask]))
    floor = max(ref * UV_FLATFIELD_FLOOR_FRACTION, 1e-6)
    illum_safe = np.clip(illum, floor, None)

    corrected = gray * (ref / illum_safe)
    out[mask] = np.clip(corrected[mask], 0.0, 255.0)
    return out


GLOW_BRIGHTNESS_FLOOR = 235.0
# Near-saturated brightness (out of 255) — the device's plastic chin rest
# fluoresces intensely under UV, well beyond even the brightest genuine
# skin signal this module looks for (porphyrin candidates are gated by a
# LOCAL contrast test, not an absolute floor this high). Provisional — no
# real UV corpus available locally to calibrate against (see
# project_no_local_gemini_creds-style constraint: this pipeline is built
# and tested against synthetic fixtures + the one committed sample set,
# neither of which includes a UV chin-rest glow to measure).
GLOW_MIN_AREA_MM2 = 25.0
# A genuine chin-rest glow is a substantial contiguous patch (the rest
# itself), not a few stray bright pixels (a specular glint) — this floor
# separates the two so a single hot pixel never masks real face area.


def detect_chin_rest_glow(gray: np.ndarray, mask: np.ndarray, *,
                           px_per_mm: float | None) -> np.ndarray:
    """Photometric chin-rest-glow detector — the one UV artefact nothing
    upstream is aware of (see module docstring). Large, near-saturated
    contiguous regions within `mask`; small bright flecks (specular
    glints, genuine bright porphyrin dots) are NOT flagged — separated by
    `GLOW_MIN_AREA_MM2`, not by position, so this stays honest without any
    assumption about where in the frame the rest happens to sit."""
    mask = np.asarray(mask, dtype=bool)
    bright = mask & (np.asarray(gray, dtype=np.float64) >= GLOW_BRIGHTNESS_FLOOR)
    out = np.zeros(mask.shape, dtype=bool)
    if not bright.any():
        return out

    eff_px_per_mm = _effective_px_per_mm(mask, px_per_mm)
    min_area_px = GLOW_MIN_AREA_MM2 * eff_px_per_mm ** 2
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright.astype(np.uint8), connectivity=8)
    for label in range(1, n_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area_px:
            out |= labels == label
    return out


def build_artefact_mask(gray: np.ndarray | None, face_mask: np.ndarray, *,
                         px_per_mm: float | None,
                         exclude_mask: np.ndarray | None = None) -> np.ndarray:
    """The full "pixels to drop before UV detection" mask — chin-rest glow
    (detected here, on `gray`: the RAW UV photograph, never the stretched
    B/W chart — see `compute_uv_spots`) unioned with `exclude_mask`
    (caller-supplied geometric artefacts: eyebrows, lashes, hairline,
    facial hair, lip vermilion, any pixel a poisoned/dropped UV view leaves
    unusable — see module docstring). `gray` None means there is no
    photograph to detect glow on; `exclude_mask` absent is not an error —
    it simply means this call's only exclusion is the glow."""
    face_mask = np.asarray(face_mask, dtype=bool)
    glow = (detect_chin_rest_glow(gray, face_mask, px_per_mm=px_per_mm) if gray is not None
            else np.zeros(face_mask.shape, dtype=bool))
    if exclude_mask is None:
        return glow
    return glow | np.asarray(exclude_mask, dtype=bool)


# =====================================================================
# `uv_spots` — sub-surface pigment
# =====================================================================

UV_SPOT_LOCAL_BG_SIGMA_MM = 8.0
# Matches `analysis.pigment.BROWN_LOCAL_BG_SIGMA_MM`'s own value/reasoning
# deliberately, not by coincidence: uv_spots are registered against brown
# spots at the SAME physical scale for `hidden_pct` — an
# independently-diverging local-background scale between the two would
# make that registration self-inconsistent (a spot's "local background"
# footprint would mean something different on each side of the match).

UV_SPOT_MIN_AREA_MM2 = 0.5    # concern definition: "components >= 0.5mm^2"
UV_SPOT_MAX_AREA_MM2 = 44.0
# A 7.5mm disc — the cap the point band already imposed (6mm band x 1.25
# slack, see the scale-range note below); anything larger is anatomical
# shadow, which is the whole reason the patch class was retired.
UV_SPOT_SMOOTH_SIGMA_MM = 0.3
# Freckle scale, the same read `pigment.classify_brown_spots` takes and for
# the same reason: the chart is grainy at pore scale, and a detector that
# looks for 1-6mm BLOBS in it (the LoG stack this layer ran previously)
# sat above the 0.5-1.5mm dots that make up most of a real UV
# chart — on the densest of six real faces it reported 15 spots
# where the chart shows hundreds. Read at 0.3mm the dots survive and the
# grain does not.
UV_SPOT_BG_PCTL = 35.0
# Same percentile brown uses, same reasoning (`lesions.local_background`'s
# `pctl` note): on a densely spotted chart the median rides up into the
# spots and erases half of them.
UV_SPOT_CONTRAST_MIN = 60.0
# Darkness excess over the local baseline, in the corrected chart's own
# 0-255 grey levels. FIXED, unlike brown's noise-relative cut, because the
# chart is not a grainy index: the device has already stretched it to
# near-binary — unaffected skin white, UV-absorbing pigment black (a real
# dot sits 150+ levels below its surround), with isolated black speckle
# between. A MAD "noise" of that bimodal residual is 30-50 levels on every
# face and says nothing about grain; a 3.5x cut on it admitted nothing.
# After the 0.3mm read a speckle texel is a few levels deep and a 1mm dot
# keeps most of its depth, so 60 separates the two with room either side.
UV_SPOT_GRADE_RATIOS = (1.6, 2.5)
# (moderate, severe) peak cuts as multiples of the detection cut. The UV
# layer's `subtype` is hidden/visible (the registration against brown), so
# these only shape `Lesion.intensity`'s reference population.
#: RETIRED — kept as documentation of the band the LoG pass
#: searched. Detection no longer runs a scale-stacked blob detector: the
#: chart is read at UV_SPOT_SMOOTH_SIGMA_MM and segmented at a noise-
#: relative cut (`lesions.detect_graded_spots`), exactly as brown spots
#: are, so the size a spot can have is bounded by UV_SPOT_MIN_AREA_MM2 and
#: UV_SPOT_MAX_AREA_MM2 (the 7.5mm cap this band's 1.25x slack imposed)
#: rather than by a search scale. The reason the band was narrowed to 6mm
#: still holds: everything larger on a real chart was anatomical shadow.
UV_SPOT_SCALE_RANGE_MM = (1.0, 6.0)
#: RETIRED with the band above: shape is gated by the segmentation's own
#: elongation limit (`lesions.GRADED_SPOT_MAX_ELONGATION`); circularity is
#: still measured per spot and reported as `Lesion.confidence`.
UV_SPOT_CIRCULARITY_MIN = 0.15

# Severity anchors (raw = %-of-zone-area covered by discrete uv spots).
# No golden set for uv_spots specifically — anchored to
# `analysis.pores.PORE_SEV_*`'s own order of magnitude (not imported; see
# header) rather than an independently-invented number, since both are
# "% of a zone covered by small discrete blobs" raw metrics measured the
# same way (`pct_area`).
UV_SPOT_SEV_MILD = 1.5
UV_SPOT_SEV_MODERATE = 4.0
UV_SPOT_SEV_NOTABLE = 7.0
UV_SPOT_SEV_SEVERE = 12.0
UV_SPOT_SEV_MAX = 20.0
UV_SPOT_SEVERITY_BAND: list[tuple[float, float]] = [
    (UV_SPOT_SEV_MILD, 1.0), (UV_SPOT_SEV_MODERATE, 2.0), (UV_SPOT_SEV_NOTABLE, 3.0),
    (UV_SPOT_SEV_SEVERE, 4.0), (UV_SPOT_SEV_MAX, 5.0),
]
_thresholds = [t for t, _ in UV_SPOT_SEVERITY_BAND]
assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
    "UV_SPOT_SEVERITY_BAND thresholds must be strictly increasing"


def uv_hidden_pct(uv_lesions: Sequence[L.Lesion], brown_lesions: Sequence[L.Lesion], *,
                   gate_mm: float = L.DEFAULT_MATCH_GATE_MM,
                   px_per_mm: float | None = None) -> dict[str, Any]:
    """Concern definition: "register UV spots against `brown` spots; a UV spot with
    no visible counterpart is sub-surface." Both lists come from the SAME
    photo/pose (same coordinate frame already) — no cross-SCAN
    registration is needed the way `lesions.match_lesions`'s own headline
    use case (baseline scan vs target scan) assumes; that function does
    not care WHY its two lists are comparable, only that they are, so
    reusing it unchanged for this cross-CONCERN (not cross-scan) match is
    the same "one shared primitive, not two divergent reimplementations"
    posture the concern definition asks for.

    `brown` is treated as `baseline`, `uv` as `target`: a `target`-only
    ("new") lesion is a UV spot with no baseline (brown) partner within
    `gate_mm` — EXACTLY the concern's definition of hidden/sub-surface.
    `matched` = UV spots that DO have a brown counterpart = visible.

    `hidden_pct` is `None` (never 0.0) when there is nothing to compute a
    ratio from (zero UV spots AND zero brown spots) — ground rule 1's
    "never a default" applies here too: 0.0 would misleadingly read as
    "measured, confirmed nothing hidden" rather than "nothing to compare".

    `px_per_mm` is `match_lesions`' own parameter, verbatim, and therefore
    means UV-DISTANCE-UNITS per mm — NOT a raster pixel scale (see
    `analysis.lesions`'s module docstring). Both lists being photo-frame
    normalised (the default today) makes `None` the correct value, since
    `RELATIVE_UV_PER_MM` is derived from exactly that assumption; a caller
    with a real atlas mapping passes that atlas's own UV-per-mm.

    `match_lesions`' `uv_space_unverified` is deliberately NOT propagated
    into this result: that flag exists for CROSS-SCAN comparisons, and
    both lists here come from one pose's own frame, where a photo-frame
    normalisation is exactly as comparable as an atlas one.
    """
    match = L.match_lesions(list(brown_lesions), list(uv_lesions), gate_mm=gate_mm, px_per_mm=px_per_mm)
    hidden = len(match["new"])          # uv-only: no brown counterpart -> sub-surface
    visible = len(match["matched"])     # uv spot has a brown counterpart -> already visible
    total = hidden + visible
    hidden_pct = (hidden / total) if total > 0 else None
    return {
        "hidden": hidden, "visible": visible, "hidden_pct": hidden_pct,
        "headline_key": "uv_hidden_pct",   # UI copy: "X% hidden pigmentation"
    }


def _absent_uv_spots(reason: str) -> dict[str, Any]:
    return {
        "concern": CONCERN_UV_SPOTS, "available": False, "source_modes": [MODE_BW_TEXTURE],
        "units": None, "bands_provisional": True, "flags": [], "reason_absent": reason,
        "zones": {}, "global": None, "lesions": [],
        "hidden_vs_visible": {"available": False, "hidden": None, "visible": None, "hidden_pct": None,
                               "headline_key": "uv_hidden_pct"},
        "uv_space": L.UV_SPACE_PHOTO_FRAME_APPROX,
    }


def _circularity_of(component: np.ndarray) -> float:
    """4*pi*area / perimeter^2 of one connected component (1.0 = a disc),
    clipped to [0, 1]. `Lesion.confidence` for this layer has always been
    the spot's circularity; `detect_graded_spots` gates on elongation
    instead of reporting it, so it is measured here from the footprint."""
    import cv2

    m = np.asarray(component, dtype=np.uint8)
    ys, xs = np.where(m)
    if ys.size == 0:
        return 0.0
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop = np.pad(crop, 1)
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    area = float(crop.sum())
    if perimeter <= 0:
        return 0.0
    return float(np.clip(4.0 * np.pi * area / (perimeter * perimeter), 0.0, 1.0))


def compute_uv_spots(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    exclude_mask: np.ndarray | None = None,
    brown_lesions: Sequence[L.Lesion] | None = None,
    hidden_gate_mm: float = L.DEFAULT_MATCH_GATE_MM,
    uv_per_mm: float | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    device_score: float | None = None,
    emit_footprints: bool = False,
    foreign_zone_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Full `uv_spots` pipeline: flat-field correct -> artefact-mask -> local
    background -> dark-blob detection -> per-zone count/area/coverage/
    severity -> face `global` -> `lesions` (kind='uv_spot') ->
    hidden-vs-visible headline -> the standard provenance block.

    `mode_images`: one pose's `{mode_id: HxWx3 uint8 RGB}` — needs
    MODE_BW_TEXTURE (4), the device's own UV high-contrast chart, NOT
    MODE_UV (8) — see MODE_BW_TEXTURE's own docstring for why. ABSENT
    (ground rule 1) when missing, never a zero/default.
    `zone_masks`/`face_mask`: SAME photo-pixel grid as `mode_images`,
    matching every sibling concern module's own convention. `px_per_mm`:
    this pose's metric scale, or None (non-metric -> `units: 'relative'`).
    `brown_lesions`: this pose's already-detected brown-spot lesions
    (typically `analysis.pigment.classify_brown_spots(...)["lesions"]`,
    filtered/merged by the caller) for the hidden-vs-visible headline;
    omitted (not an empty list — see `_absent`-style None-vs-empty
    distinction below) when brown wasn't computed for this pose (e.g. CPL
    absent) — the headline is then `available: False`, not a fabricated
    ratio, while uv_spots' OWN per-zone/lesion findings are still reported
    (a missing cross-concern extra does not take this concern's own
    measurement down with it).

    `uv_per_mm`: UV-DISTANCE-UNITS per mm for the hidden-vs-visible match
    gate — NOT the raster `px_per_mm` above, and never derived from it.
    `uv_hidden_pct` matches on `centroid_uv`, so `lesions.match_lesions`'s
    `px_per_mm` parameter contractually means "spatial units per mm IN UV
    SPACE" (see `analysis.lesions`'s module docstring; `analysis.pigment.
    classify_brown_spots` honours the same distinction with its own
    separate `uv_per_mm`). Forwarding the raster scale here turned a 2mm
    gate into e.g. 16.0 UV units on a px_per_mm=8 scan — 1200x the entire
    [0,1] atlas — so every UV spot matched the nearest same-zone brown
    spot regardless of distance and `hidden_pct` collapsed to 0%, the
    answer that most understates the finding, on exactly the metric
    (fixture-calibrated) runs the pipeline is heading toward. None keeps
    `match_lesions`'s own documented `RELATIVE_UV_PER_MM` fallback.

    Zones attribute, they never cut: spots are segmented ONCE
    over the whole working face and each is reported by the zone holding
    most of it (a spot touching no zone: the nearest zone), exactly as
    `pigment.classify_brown_spots` does — see `lesions.attribute_to_zones`.
    The per-zone segmentation this replaced clipped a spot at every zone
    border and never looked in the gaps between the zone rectangles.
    `foreign_zone_masks`: this pose's own fit of the zones OTHER poses
    report; a spot whose zone comes out foreign is left to that pose.
    A zone's `count` / `total_area` / `by_class` are its attributed spots'
    (a spot's `area` is its whole area). See docs/ARCHITECTURE.md ("Zones attribute, they never cut").
    """
    uv_img = mode_images.get(MODE_BW_TEXTURE)
    if uv_img is None:
        return _absent_uv_spots(
            f"UV high-contrast chart (mode {MODE_BW_TEXTURE}) not present in export")

    uv_gray = _gray(uv_img)
    if uv_gray.shape != face_mask.shape:
        raise ValueError(f"UV image shape {uv_gray.shape} != face_mask {face_mask.shape}")
    for zid, zmask in zone_masks.items():
        if zmask.shape != face_mask.shape:
            raise ValueError(f"zone '{zid}' mask shape {zmask.shape} != face_mask {face_mask.shape}")

    # Glow is a property of the RAW UV photograph (channel `uv`), and only
    # detectable there. The chart this layer reads is contrast-stretched by
    # the device so that unaffected skin is WHITE: run the glow detector on
    # it and every large white patch — i.e. most of a clear cheek — is
    # "glow" and dropped. Measured: 20% of the densest of six real faces
    # excluded, all of it ordinary skin between the dots.
    # Without the raw photo there is nothing to detect glow on, and the
    # chart is used whole (less the caller's geometric exclusions).
    raw_uv = mode_images.get(MODE_UV)
    glow_source = _gray(raw_uv) if raw_uv is not None and _gray(raw_uv).shape == face_mask.shape else None
    artefacts = build_artefact_mask(glow_source, face_mask, px_per_mm=px_per_mm, exclude_mask=exclude_mask)
    work_face = face_mask & ~artefacts
    if not work_face.any():
        return _absent_uv_spots(
            "face mask empty after UV artefact exclusion (chin-rest glow / brow / "
            "hairline / poisoned view)")

    corrected = flat_field_correct(uv_gray, face_mask, px_per_mm=px_per_mm)
    is_metric = px_per_mm is not None
    units = "mm" if is_metric else "relative"

    # The chart read at freckle scale, then the dark excess over the local
    # baseline, cut at a fixed depth in the chart's own stretched units —
    # the steps `pigment.classify_brown_spots` takes, with the cut fixed
    # for the reason UV_SPOT_CONTRAST_MIN gives.
    eff_px_per_mm, _is_metric = L._effective_px_per_mm(work_face, px_per_mm)
    field = L.smooth_field(corrected, work_face, UV_SPOT_SMOOTH_SIGMA_MM * eff_px_per_mm)
    background = L.local_background(field, work_face, sigma_mm=UV_SPOT_LOCAL_BG_SIGMA_MM,
                                     px_per_mm=px_per_mm, pctl=UV_SPOT_BG_PCTL)
    residual = background - field                              # dark blobs positive
    foreground = np.clip(residual, 0.0, None)
    contrast_min = UV_SPOT_CONTRAST_MIN
    grade_thresholds = (contrast_min * UV_SPOT_GRADE_RATIOS[0],
                        contrast_min * UV_SPOT_GRADE_RATIOS[1])

    # ONE segmentation over the whole working face, then attribution — see
    # "Zones attribute, they never cut" in the docstring.
    records, _units, all_fp = L.detect_graded_spots(
        foreground, work_face, px_per_mm=px_per_mm,
        contrast_min=contrast_min, grade_thresholds=grade_thresholds,
        min_area_mm2=UV_SPOT_MIN_AREA_MM2, max_area_mm2=UV_SPOT_MAX_AREA_MM2,
        scale_mask=work_face,
    )
    spot_zone = L.attribute_to_zones(all_fp, [rec[4] for rec in records],
                                     zone_masks, foreign_zone_masks)
    # Global footprint map for the atlas overlay: label `i + 1` is
    # `lesions_out[i]` — this pose's spots, relabelled in `raw` order.
    # One bounding box per label, once — `all_fp == label` over the FULL
    # frame for every spot was 5.8% of the whole analysis stage's samples
    # (profiled on a 666-spot face). `_circularity_of` crops to
    # the component's own bbox anyway, so handing it the pre-sliced
    # equality is the identical computation.
    from scipy import ndimage as _ndi
    _slices = _ndi.find_objects(all_fp, max_label=len(records)) if records else []
    raw: list[_ZoneBlob] = []
    remap = np.zeros(len(records) + 1, dtype=np.int32)
    for (label, _grade, area, peak, centroid), zid in zip(records, spot_zone):
        if zid is None or zid not in zone_masks:
            continue                        # another pose reports it, whole
        _sl = _slices[label - 1] if 0 < label <= len(_slices) else None
        raw.append(_ZoneBlob(zone=zid, blob=L.Blob(
            area=float(area),
            diameter=2.0 * float(np.sqrt(max(float(area), 0.0) / np.pi)),
            circularity=_circularity_of(all_fp[_sl] == label) if _sl else 0.0,
            centroid=(float(centroid[0]), float(centroid[1])),
            mean_intensity=float(peak), peak_intensity=float(peak),
            boundary_gradient=0.0,
        )))
        remap[label] = len(raw)
    footprints = remap[all_fp]
    # Every accepted spot must own at least one texel — see
    # `guarantee_every_footprint` for the two ways overlap can otherwise
    # erase one entirely.
    L.guarantee_every_footprint(
        footprints, [r.blob.centroid for r in raw], len(raw))
    h, w = uv_gray.shape
    pixel_to_uv_fn = pixel_to_uv
    # FACE-WIDE p95 (not per-zone, unlike `pores.py`'s own `contrast_p95`):
    # a zone with only one detected spot would otherwise always normalise
    # that spot's own `Lesion.intensity` to a trivial 1.0 (P95 of a single
    # value is that value) — a face-wide reference population avoids that
    # degenerate case and is more informative for cross-zone reading of a
    # concern whose whole headline (`hidden_pct`) is inherently cross-zone.
    intensities = [zb.blob.mean_intensity for zb in raw]
    intensity_p95 = float(np.percentile(intensities, 95.0)) if intensities else 0.0

    lesions_out: list[L.Lesion] = []
    per_zone_blobs: dict[str, list[L.Blob]] = {zid: [] for zid in zone_masks}
    for zb in raw:
        per_zone_blobs[zb.zone].append(zb.blob)
        cx, cy = zb.blob.centroid
        uv = pixel_to_uv_fn(cx, cy) if pixel_to_uv_fn is not None else None
        uv_space = L.UV_SPACE_ATLAS
        if uv is None:
            uv = _default_pixel_to_uv((h, w))(cx, cy)
            uv_space = L.UV_SPACE_PHOTO_FRAME_APPROX
        intensity = (float(np.clip(zb.blob.mean_intensity / intensity_p95, 0.0, 1.0))
                     if intensity_p95 > 1e-9 else 0.0)
        lesions_out.append(L.Lesion(
            id=L.lesion_id("uv_spot", zb.zone, uv), kind="uv_spot", subtype=None, zone=zb.zone,
            centroid_uv=uv, area=zb.blob.area, diameter=zb.blob.diameter, elevation=None,
            intensity=intensity, confidence=float(np.clip(zb.blob.circularity, 0.0, 1.0)),
            uv_space=uv_space,
        ))

    zones_out: dict[str, Any] = {}
    weights: dict[str, int] = {}
    for zid, zmask in zone_masks.items():
        zone_area_px = int((zmask & work_face).sum())
        if zone_area_px == 0:
            continue
        blobs = per_zone_blobs[zid]
        count = len(blobs)
        total_area = float(sum(b.area for b in blobs))
        zone_area_mm2 = 0.0
        if is_metric:
            zone_area_mm2 = zone_area_px / (float(px_per_mm) ** 2)
            pct = (total_area / zone_area_mm2 * 100.0) if zone_area_mm2 > 0 else 0.0
        else:
            pct = (total_area / zone_area_px * 100.0) if zone_area_px > 0 else 0.0
        entry = {
            "count": count,
            "total_area": round(total_area, 4),
            # The DENOMINATOR of `pct_coverage`, in the block's own units.
            # Without it a reader cannot area-weight the zones into a face
            # figure, and averaging the percentages instead weights the nose
            # like the forehead.
            "zone_area": round(zone_area_mm2 if is_metric else float(zone_area_px), 4),
            "pct_coverage": round(pct, 3),
            "severity": _piecewise_severity(UV_SPOT_SEVERITY_BAND, pct),
        }
        zones_out[zid] = entry
        weights[zid] = zone_area_px

    global_sev = None
    if len(zones_out) >= MIN_OK_ZONES_FOR_GLOBAL:
        total_w = sum(weights.values()) or len(weights)
        global_sev = round(
            sum(weights[zid] * zones_out[zid]["severity"] for zid in zones_out) / total_w, 1)

    if brown_lesions is None:
        hidden_block = {"available": False, "hidden": None, "visible": None, "hidden_pct": None,
                         "headline_key": "uv_hidden_pct"}
    else:
        hv = uv_hidden_pct([les for les in lesions_out if les.kind == "uv_spot"],
                           brown_lesions, gate_mm=hidden_gate_mm,
                           px_per_mm=uv_per_mm)
        hidden_block = {"available": True, **hv}

        # Tag each spot with the side of that split it fell on. The AGGREGATE
        # was already reported; the per-spot label was computed inside the
        # same match and discarded, so "which of these is sub-surface" — the
        # entire clinical point of a UV capture — could not be shown or
        # filtered. `subtype` rather than a new field: one shared `Lesion`
        # dataclass serves every concern, and this IS that concern's
        # classification, exactly as `lentigo`/`freckle` is brown's.
        point_spots = [les for les in lesions_out if les.kind == "uv_spot"]
        match = L.match_lesions(list(brown_lesions), point_spots, gate_mm=hidden_gate_mm,
                                 px_per_mm=uv_per_mm)
        visible_ids = {t.id for _b, t, _d in match["matched"]}
        lesions_out = [les if les.kind != "uv_spot"
                       else replace(les, subtype=("visible" if les.id in visible_ids
                                                   else "hidden"))
                       for les in lesions_out]

    # ── macro patches: RETIRED ─────────────────────────────────────────
    #
    # This layer used to run `lesions.detect_dark_patches` over `corrected`
    # as a second, `subtype: "patch"` class, by analogy with brown's own
    # macro pass. Measured against the real celebm face mask on a native
    # device capture, it is a SHADOW DETECTOR, not a pigment
    # one, and the reason is structural rather than a tuning error:
    #
    #   * `detect_dark_patches` thresholds at `PATCH_DARK_PCTL` (p75) of its
    #     own darkness field, floored at `PATCH_ABS_FLOOR`. On this input the
    #     percentile wins six-fold (36.0 against 6.0), so the pass claims
    #     ~25% of the working face BY CONSTRUCTION whatever the face shows.
    #   * A pigment patch and an anatomical shadow are the SAME spatial
    #     scale (10-45 mm), so neither `flat_field_correct` nor a 25 mm
    #     `local_background` can separate them within one image.
    #
    # 40 patches survived on that face, covering 16.2% of it — against 0.28%
    # for the point pass — and 8 of the 9 largest were the chin crease, the
    # tear trough, the hairline rim, the jawline, the nasolabial fold, the
    # alar crease and the temples. Patch pixels sat at p50 11.7 mm from the
    # face boundary against the face's own 21.0 mm, i.e. biased to the
    # silhouette, where skin curves away from the light.
    #
    # Two candidate rescues were measured and both failed:
    #   * an in-image texture statistic — local SD over the patches spans
    #     40.3-65.5 for shadow and 49.5-63.2 for skin: no separation;
    #   * a cross-mode ratio (darkness in channel `bw_texture` over darkness in CPL) —
    #     shading is multiplicative and mode-independent, so this SHOULD
    #     work, but channel `bw_texture` is the device's processed high-contrast chart,
    #     not a linear image, and the model breaks: the chin crease scores
    #     7.23 and the nasolabial fold 5.84, ABOVE clear shadows like the
    #     hairline (1.08) and the jawline (1.82). Any threshold separating
    #     them is fitted to one face's eyeballed labels.
    #
    # So the class is removed rather than tuned. Nothing else in the layer
    # depended on it: `hidden_vs_visible` is a POINT-spot statistic by
    # explicit design, and `severity`/`global` are computed above, before
    # patches were ever folded in. `lesions.detect_dark_patches` itself is
    # untouched — brown still calls it, over a chromophore-unmixed melanin
    # map where shading is largely gone, and yields single-digit counts.
    #
    # TO REINSTATE: needs one scan carrying both our capture and the
    # device's own UV readout for the SAME face, so a shadow/pigment gate
    # can be fitted honestly instead of to eyeballed labels. The cross-mode
    # ratio above is the right shape for it, evaluated against a LINEAR
    # mode (CPL/PPL) rather than the channel `bw_texture` chart. Old scans keep their
    # stored `uv_patch` findings and still render — the clients' "patch"
    # subtype handling is deliberately left in place.

    # Per-zone split by that label, so the panel's rows and its face-level
    # roll-up come from the SAME place every other lesion layer reads
    # (`lesion_layer_totals` sums `by_class`). Built after tagging, because
    # before it every spot would be filed as unmatched.
    for zid, entry in zones_out.items():
        by_class: dict[str, int] = {}
        for les in lesions_out:
            if les.zone != zid:
                continue
            key = les.subtype or "unmatched"
            by_class[key] = by_class.get(key, 0) + 1
        entry["by_class"] = by_class

    result: dict[str, Any] = {
        "concern": CONCERN_UV_SPOTS, "available": True, "source_modes": [MODE_BW_TEXTURE],
        "units": units, "bands_provisional": True, "flags": [], "reason_absent": None,
        "zones": zones_out, "global": global_sev, "lesions": lesions_out,
        "hidden_vs_visible": hidden_block,
        "uv_space": L.block_uv_space(pixel_to_uv is not None, lesions_out),
        # The device's own three headline numbers (count / area / area ratio).
        # Area-WEIGHTED across zones — see `lesion_layer_totals`.
        "totals": L.lesion_layer_totals(zones_out, units),
    }
    if emit_footprints:
        # Out-of-band ONLY: an int32 the size of the photo, for the overlay
        # renderer. `concerns.py` pops it before the block is serialized to JSON.
        result["footprints"] = footprints
    if device_score is not None:
        result["device_score"] = device_score
        result["device_scale"] = "0-100-higher-better"
    return result


# =====================================================================
# `porphyrin` — C. acnes fluorescence
# =====================================================================

PORPHYRIN_HUE_LO_MAX = 25.0     # H <= this -> orange-red (low end)
PORPHYRIN_HUE_HI_MIN = 340.0    # H >= this -> orange-red (wraps past magenta)
PORPHYRIN_LOCAL_BG_SIGMA_MM = 3.0
# "V above the LOCAL background" (deliberately not "the zone's"
# — see module docstring) — an order of magnitude above the porphyrin
# blob band itself (0.15-1.2mm), the same magnitude/reasoning as
# `analysis.pores.PORE_BG_SIGMA_MM` (3.0mm) for an almost identically
# scaled "contrast against the immediate surround" question.

PORPHYRIN_DIAMETER_MIN_MM = 0.15   # follicular-scale blob filter, lower bound
PORPHYRIN_DIAMETER_MAX_MM = 1.20
PORPHYRIN_MIN_AREA_MM2 = math.pi * (PORPHYRIN_DIAMETER_MIN_MM / 2.0) ** 2 * 0.5
# Half the nominal smallest-blob disc area — same "loose enough not to
# clip genuine small detections, tight enough to drop few-pixel LoG
# noise seeds" convention as `analysis.pores.PORE_MIN_AREA_MM2`.
PORPHYRIN_CIRCULARITY_MIN = 0.45
# Provisional — no golden set. Looser than pores' 0.6 (porphyrin blobs are
# smaller, on average noisier at typical working resolution) but tighter
# than brown's melasma-inclusive 0.15 (porphyrin follicular dots are not
# expected to be diffuse-edged the way a melasma patch is).

_POREMASK_DILATE_KERNEL = np.ones((3, 3), np.uint8)   # "dilated by 1 px" — pore-mask gate


def _dilate_pore_mask_1px(mask: np.ndarray) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _POREMASK_DILATE_KERNEL, iterations=1).astype(bool)


def _size_candidate_components(field: np.ndarray, candidate_mask: np.ndarray,
                                grad_mag: np.ndarray, *, eff_px_per_mm: float, is_metric: bool,
                                min_diameter_mm: float, max_diameter_mm: float,
                                min_area_mm2: float, circularity_min: float) -> list[L.Blob]:
    """Connected-component sizing of an ALREADY-thresholded boolean
    candidate mask — deliberately NOT `lesions.detect_blobs`. That shared
    primitive locates blobs via a LoG response thresholded at
    `lesions.robust_floor` (median + k*MAD) computed over its OWN `mask`
    argument — a statistic that needs a reasonably large, mostly-
    background sampling population to separate real signal from noise
    (exactly how `pores.py`/this module's own `uv_spots` call it: a WHOLE
    zone, mostly skin, a few genuine blobs). Porphyrin's `candidate_mask`
    here is the OPPOSITE population by construction — an already tight,
    purpose-built HSV-hue + zone-saturation-floor + local-V-background +
    dilated-pore-mask boolean region, i.e. already almost entirely "real
    candidate" pixels with no background majority left to form a floor
    from. Verified empirically while building this module: feeding that
    tight mask straight into `detect_blobs` made its internal
    `robust_floor` threshold exceed every response value in the
    population, so `candidate.any()` was always False and every real,
    correctly-isolated fluorescence spot silently vanished — exactly the
    kind of silently-wrong-number this module's own confounder-flag
    philosophy exists to prevent, so it does not ship. Otsu-refinement
    (`detect_blobs`'s other job) is also unneeded here for the mirror-
    image reason: the candidate mask IS already the true footprint by
    construction of the upstream HSV/pore-mask threshold tests, not a
    LoG-response overshoot that needs correcting.

    `grad_mag` (gradient magnitude of `field`, full-frame) is computed
    ONCE by the caller and passed in rather than recomputed per component
    — this function is called per zone, potentially several times per
    scan."""
    blobs: list[L.Blob] = []
    if not candidate_mask.any():
        return blobs
    min_d_px = min_diameter_mm * eff_px_per_mm
    max_d_px = max_diameter_mm * eff_px_per_mm
    min_area_px2 = min_area_mm2 * (eff_px_per_mm ** 2)
    erode_kernel = np.ones((3, 3), np.uint8)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8)
    for label in range(1, n_labels):   # label 0 is background
        area_px = float(stats[label, cv2.CC_STAT_AREA])
        if area_px < min_area_px2:
            continue
        diameter_px = 2.0 * math.sqrt(area_px / math.pi)
        if not (min_d_px <= diameter_px <= max_d_px):
            continue

        comp = labels == label
        comp_u8 = comp.astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = max((cv2.arcLength(c, True) for c in contours), default=0.0)
        circularity = (4.0 * math.pi * area_px / (perimeter ** 2)) if perimeter > 0 else 0.0
        if circularity < circularity_min:
            continue

        eroded = cv2.erode(comp.astype(np.uint8), erode_kernel).astype(bool)
        boundary = comp & ~eroded
        if not boundary.any():
            boundary = comp

        cx, cy = centroids[label]
        field_vals = field[comp]
        if is_metric:
            area_out = area_px / (eff_px_per_mm ** 2)
            diameter_out = diameter_px / eff_px_per_mm
        else:
            area_out = area_px
            diameter_out = diameter_px
        blobs.append(L.Blob(
            area=area_out, diameter=diameter_out, circularity=circularity,
            centroid=(float(cx), float(cy)), mean_intensity=float(field_vals.mean()),
            peak_intensity=float(field_vals.max()),   # porphyrin is always 'light' polarity
            boundary_gradient=float(grad_mag[boundary].mean()),
        ))
    return blobs


# ── T-zone / U-zone split ("the clinically meaningful partition") ──

T_ZONE_IDS = frozenset({"forehead", "nose"})
U_ZONE_IDS = frozenset({"cheek_left", "cheek_right", "perioral", "jaw_left", "jaw_right"})
# Zones outside both (glabella, periorbital_left/right, chin, neck) are
# still scored individually in `zones{}` (ground rule 3) but do not
# belong to either half of this specific clinical partition.

PORPHYRIN_TZONE_WEIGHT = 2.0
PORPHYRIN_UZONE_WEIGHT = 1.0
# "Severity from T-zone density PRIMARILY" (not exclusively) —
# realised as a T-zone-upweighted mean over T ∪ U zones rather than
# excluding U-zone entirely, so a T-zone-only reading dominates without
# discarding real U-zone signal. Provisional multiplier — no golden set.

# Severity anchors (raw = `count / zone_area_px * RELATIVE_DENSITY_AREA_UNIT`,
# i.e. the SAME dimensionless-in-both-modes shape `analysis.pores` uses for
# ITS OWN severity input (`pct_area`) rather than raw density directly —
# density's NATURAL unit (per real cm^2 vs per resolution-dependent px^2)
# is not comparable across metric/relative the way a coverage ratio is
# (ground rule 4); this module resolves the identical problem the same way
# pores.py already did, using a pixel-count-normalized quantity for
# banding in BOTH modes while still reporting the mode-correct
# `density_per_cm2`/`density_relative` fields for display. No golden set
# for porphyrin; order-of-magnitude only.
#
# One real device reading, recorded as the start of a golden set:
# the device ground-truth subject shows 144 follicles / 1.6 mm² / 0.04% area
# against that device's 93/100 "mild". It does NOT retarget this band —
# unlike the pores calibration, where the device and `pores.py` both spoke
# in area ratios, the
# device reports coverage here while this band is a COUNT DENSITY, and the two
# are not convertible without the zone areas that reading was taken over. It
# does two useful things: it fixes the expected magnitude (porphyrin coverage
# is ~180x smaller than pore coverage on the same face), and `pct_area` is now
# emitted per zone so the next such reading IS directly comparable.
PORPHYRIN_SEV_MILD = 2.0
PORPHYRIN_SEV_MODERATE = 6.0
PORPHYRIN_SEV_NOTABLE = 12.0
PORPHYRIN_SEV_SEVERE = 22.0
PORPHYRIN_SEV_MAX = 35.0
PORPHYRIN_SEVERITY_BAND: list[tuple[float, float]] = [
    (PORPHYRIN_SEV_MILD, 1.0), (PORPHYRIN_SEV_MODERATE, 2.0), (PORPHYRIN_SEV_NOTABLE, 3.0),
    (PORPHYRIN_SEV_SEVERE, 4.0), (PORPHYRIN_SEV_MAX, 5.0),
]
_thresholds = [t for t, _ in PORPHYRIN_SEVERITY_BAND]
assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
    "PORPHYRIN_SEVERITY_BAND thresholds must be strictly increasing"


# ── confounder flags ─────────────────────────────────────────────────────

RECENTLY_CLEANSED_MIN_PORE_COUNT = 15
# "Implausibly low [porphyrin] count with NORMAL pore count" — the pore
# side of the plausibility check: a zone needs at least this many detected
# follicles before "zero porphyrin here" is surprising enough to flag,
# rather than just being a genuinely low-follicle-density zone (e.g.
# periorbital). Provisional — no golden set; a judgement-call floor, not a
# calibrated clinical figure, same posture as every other anchor here.


def _recently_cleansed(porphyrin_count: int, pore_count: int) -> bool:
    return pore_count >= RECENTLY_CLEANSED_MIN_PORE_COUNT and porphyrin_count == 0


COSMETIC_FLUORESCENCE_MIN_AREA_MM2 = 4.0
# "Large contiguous fluorescent areas" — roughly 3.5x the
# porphyrin blob ceiling's OWN area (1.2mm diameter -> ~1.13mm^2), so a
# genuine several-follicle-wide porphyrin CLUSTER does not itself trip
# this; only a materially larger contiguous patch does.
COSMETIC_FLUORESCENCE_MAX_PORE_OVERLAP = 0.30
# "...that do NOT sit in pores" — flagged only when LESS than this
# fraction of a large candidate area's own pixels fall inside the
# (dilated) pore mask; a genuine dense pore cluster is mostly explained by
# follicles and should not trip this.


def _cosmetic_fluorescence(hsv_candidate_zone: np.ndarray, pore_mask_dilated: np.ndarray, *,
                            px_per_mm: float | None, face_mask: np.ndarray) -> bool:
    """Connected components of the PRE-pore-constrained HSV candidate mask
    (hue+sat+val gated, step 2 — before the pore-mask gate in step 3)
    within one zone; flags if any component is both large and mostly
    OUTSIDE the (dilated) pore mask."""
    if not hsv_candidate_zone.any():
        return False
    eff_px_per_mm = _effective_px_per_mm(face_mask, px_per_mm)
    min_area_px = COSMETIC_FLUORESCENCE_MIN_AREA_MM2 * eff_px_per_mm ** 2
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        hsv_candidate_zone.astype(np.uint8), connectivity=8)
    for label in range(1, n_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area_px:
            continue
        comp = labels == label
        overlap = float((comp & pore_mask_dilated).sum()) / float(area)
        if overlap < COSMETIC_FLUORESCENCE_MAX_PORE_OVERLAP:
            return True
    return False


FACIAL_HAIR_MIN_LENGTH_MM = 3.0
FACIAL_HAIR_ELONGATION_MIN = 2.2
FACIAL_HAIR_AREA_FRACTION_MIN = 0.02
# "Dense dark linear structures" — a zone needs at least this
# fraction of its own covered area explained by elongated dark components
# before flagging; scattered ordinary stray hairs fall well under this, a
# genuinely hair-dense patch (stubble, sideburns encroaching a jaw zone)
# does not. Provisional, no golden set.


def _facial_hair(v_corrected: np.ndarray, zone_covered: np.ndarray, *,
                  px_per_mm: float | None) -> bool:
    """Zone-wide generalisation of `analysis.pores._hair_elongation`'s own
    technique (Otsu-threshold a local crop, `cv2.minAreaRect` elongation)
    — that function tests ONE candidate's own small window; this tests a
    WHOLE zone for a hair-dense PATTERN, which is what the confounder
    actually is. Re-derived, not imported (private to pores.py)."""
    ys, xs = np.nonzero(zone_covered)
    if xs.size < 9:
        return False
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop_v = v_corrected[y0:y1, x0:x1]
    crop_mask = zone_covered[y0:y1, x0:x1]

    fill = float(np.median(crop_v[crop_mask]))
    filled = np.where(crop_mask, crop_v, fill)
    lo, hi = float(filled.min()), float(filled.max())
    if hi <= lo:
        return False
    norm = ((filled - lo) / (hi - lo) * 255.0).astype(np.uint8)
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = crop_mask & (otsu == 0)   # THRESH_BINARY: src>thresh -> 255; darker side -> 0
    if not dark.any():
        return False

    eff_px_per_mm = _effective_px_per_mm(zone_covered, px_per_mm)
    min_len_px = FACIAL_HAIR_MIN_LENGTH_MM * eff_px_per_mm

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    elongated_area = 0
    for label in range(1, n_labels):
        comp = (labels == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            continue
        (_cx, _cy), (rw, rh), _angle = cv2.minAreaRect(contour)
        short_side, long_side = sorted((float(rw), float(rh)))
        if short_side < 1e-6:
            continue
        elongation = long_side / short_side
        if elongation >= FACIAL_HAIR_ELONGATION_MIN and long_side >= min_len_px:
            elongated_area += int(stats[label, cv2.CC_STAT_AREA])

    zone_area_px = int(crop_mask.sum())
    return zone_area_px > 0 and (elongated_area / zone_area_px) >= FACIAL_HAIR_AREA_FRACTION_MIN


_FLAG_ORDER = ("pore_mask_unavailable", "recently_cleansed",
               "possible_cosmetic_fluorescence", "facial_hair")
# Fixed, deterministic emission order for the top-level `flags` union
# (ground rule 7) — never a set/dict iteration order.
# `pore_mask_unavailable` keeps its slot at the head even though
# `compute_porphyrin` now emits it only on the ABSENT path (it is a
# reason, not a caveat on a number — see that function's docstring), so a
# consumer ordering flags from this one table handles both shapes.


# ── copy rule (porphyrin's own "Copy rule") ─────────────────────────────

PORPHYRIN_COPY: dict[str, dict[str, str]] = {
    "clinician": {
        "en": "Porphyrin (C. acnes bacterial marker)",
        "vi": "Porphyrin (chỉ dấu vi khuẩn C. acnes)",
    },
    "customer": {
        "en": "Acne-risk indicator",
        "vi": "Chỉ dấu nguy cơ mụn",
    },
}


def _absent_porphyrin(reason: str, flags: list[str] | None = None) -> dict[str, Any]:
    return {
        "concern": CONCERN_PORPHYRIN, "available": False, "source_modes": [MODE_UV],
        "units": None, "bands_provisional": True, "flags": list(flags or []),
        "reason_absent": reason,
        "zones": {}, "global": None, "lesions": [],
        "t_zone": None, "u_zone": None, "copy": PORPHYRIN_COPY,
        "uv_space": L.UV_SPACE_PHOTO_FRAME_APPROX,
    }


def _group_aggregate(zone_ids: frozenset[str], zones_out: dict[str, Any],
                      zone_area_px: dict[str, int], *, is_metric: bool,
                      eff_px_per_mm: float) -> dict[str, Any] | None:
    """Sum counts/areas over a T-zone or U-zone group's MEASURED members,
    then derive density/severity from the SUMMED figures — not an average
    of per-zone ratios, the same "sum first" statistical posture
    `analysis.pores`'s own zone density figures already take."""
    ids = sorted(z for z in zone_ids if z in zones_out)
    if not ids:
        return None
    count = sum(zones_out[z]["count"] for z in ids)
    area_px = sum(zone_area_px[z] for z in ids)
    entry: dict[str, Any] = {"count": count, "zones_included": ids}
    severity_raw = (count / area_px * RELATIVE_DENSITY_AREA_UNIT) if area_px > 0 else 0.0
    if is_metric:
        area_mm2 = area_px / (eff_px_per_mm ** 2)
        entry["density_per_cm2"] = count / (area_mm2 / 100.0) if area_mm2 > 0 else None
        entry["density_relative"] = None
    else:
        entry["density_per_cm2"] = None
        entry["density_relative"] = round(severity_raw, 3)
    entry["severity"] = _piecewise_severity(PORPHYRIN_SEVERITY_BAND, severity_raw)
    return entry


def compute_porphyrin(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    exclude_mask: np.ndarray | None = None,
    pore_mask_override: np.ndarray | None = None,
    melanin_map: np.ndarray | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    device_score: float | None = None,
) -> dict[str, Any]:
    """Full `porphyrin` pipeline: flat-field correct + artefact-mask (as for
    uv_spots, V channel only — see module docstring) -> HSV orange-red hue gate
    -> per-zone saturation floor -> local V background -> constrain to the
    pore mask (dilated 1px) -> follicular-scale blob filter -> per-zone
    count/density/severity -> T-zone/U-zone split -> confounder flags ->
    `lesions` (kind='porphyrin') -> the standard provenance block +
    clinician/subject-facing copy.

    `mode_images`: one pose's `{mode_id: HxWx3 uint8 RGB}` — needs MODE_UV
    (8); ABSENT (ground rule 1) when missing. `pore_mask_override`: inject
    a precomputed pore mask directly (tests, or a caller that already ran
    `analysis.pores.pore_mask` and wants to avoid recomputing it); when
    omitted, this function calls `analysis.pores.pore_mask` itself on the
    SAME `mode_images` (which — same pose, same camera frame per
    `texturing.channelmap`'s own docstring — already carries MODE_PPL when the
    export has it). `melanin_map`/`exclude_mask` pass straight through to
    that call.

    If PPL is unavailable AND no override is given, this concern is ABSENT
    (ground rule 1), with `pore_mask_unavailable` in `flags` and a
    populated `reason_absent`. The concern declares its source as "UV (8) +
    the pore mask from concern 3", and step 3's pore-mask gate is not an
    optional refinement: `candidate_zone = hsv_candidate_zone &
    pore_mask_dilated` is EMPTY by construction against an all-False mask,
    so every zone would report count 0 — a guaranteed zero, hence a
    guaranteed mildest severity, on a concern that was never measured. An
    earlier build kept `available: True` with the flag attached; the flag
    is not what renders, the number is, so that was a fabricated clean
    score wearing a warning label (and the flag never even reached the
    per-zone `flags` list a zone card reads). A missing required mode is
    the case `reason_absent` exists for.
    """
    uv_img = mode_images.get(MODE_UV)
    if uv_img is None:
        return _absent_porphyrin(f"UV mode ({MODE_UV}) not present in export")

    rgb = np.asarray(uv_img)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"porphyrin needs a 3-channel UV RGB image, got shape {rgb.shape}")
    if rgb.shape[:2] != face_mask.shape:
        raise ValueError(f"UV image shape {rgb.shape[:2]} != face_mask {face_mask.shape}")
    for zid, zmask in zone_masks.items():
        if zmask.shape != face_mask.shape:
            raise ValueError(f"zone '{zid}' mask shape {zmask.shape} != face_mask {face_mask.shape}")

    uv_gray = _gray(rgb)
    artefacts = build_artefact_mask(uv_gray, face_mask, px_per_mm=px_per_mm, exclude_mask=exclude_mask)
    work_face = face_mask & ~artefacts
    if not work_face.any():
        return _absent_porphyrin(
            "face mask empty after UV artefact exclusion (chin-rest glow / brow / "
            "hairline / poisoned view)")

    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)   # see module docstring's HSV note
    h_ch = hsv[..., 0].astype(np.float64)
    s_ch = hsv[..., 1].astype(np.float64)
    v_ch = hsv[..., 2].astype(np.float64)
    v_corrected = flat_field_correct(v_ch, face_mask, px_per_mm=px_per_mm)

    hue_mask = (h_ch <= PORPHYRIN_HUE_LO_MAX) | (h_ch >= PORPHYRIN_HUE_HI_MIN)
    v_background = L.local_background(v_corrected, work_face, sigma_mm=PORPHYRIN_LOCAL_BG_SIGMA_MM,
                                       px_per_mm=px_per_mm)
    v_candidate = v_corrected > v_background

    if pore_mask_override is not None:
        base_pore_mask = np.asarray(pore_mask_override, dtype=bool)
        pore_mask_computed = False
    else:
        if MODE_PPL not in mode_images:
            # The concern's source is "UV (8) + the pore mask from concern 3" —
            # with no PPL and no injected mask there is no pore mask to
            # gate on, so there is nothing to measure. See the docstring:
            # continuing would emit a guaranteed count of 0 in every zone.
            return _absent_porphyrin(
                f"PPL mode ({MODE_PPL}) not present in export — porphyrin requires "
                f"the pore mask",
                flags=["pore_mask_unavailable"])
        base_pore_mask = _compute_pore_mask(mode_images, face_mask, px_per_mm=px_per_mm,
                                             melanin_map=melanin_map, exclude_mask=exclude_mask)
        pore_mask_computed = True
    pore_mask_dilated = _dilate_pore_mask_1px(base_pore_mask)

    is_metric = px_per_mm is not None
    units = "mm" if is_metric else "relative"
    eff_px_per_mm = _effective_px_per_mm(face_mask, px_per_mm)

    face_flags: set[str] = set()

    # Gradient magnitude of the (corrected) V field, computed ONCE — feeds
    # `Blob.boundary_gradient` inside `_size_candidate_components`, called
    # once per zone below.
    gx = cv2.Sobel(v_corrected, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(v_corrected, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    h, w = uv_gray.shape
    intensities_all: list[float] = []
    per_zone_blobs: dict[str, list[L.Blob]] = {}
    zone_flags: dict[str, list[str]] = {}
    zone_area_px: dict[str, int] = {}

    for zid, zmask in zone_masks.items():
        zone_covered = zmask & work_face
        if not zone_covered.any():
            continue

        sat_floor = L.robust_floor(s_ch[zone_covered])
        hsv_candidate_zone = hue_mask & (s_ch > sat_floor) & v_candidate & zone_covered
        candidate_zone = hsv_candidate_zone & pore_mask_dilated

        blobs = _size_candidate_components(
            v_corrected, candidate_zone, grad_mag, eff_px_per_mm=eff_px_per_mm, is_metric=is_metric,
            min_diameter_mm=PORPHYRIN_DIAMETER_MIN_MM, max_diameter_mm=PORPHYRIN_DIAMETER_MAX_MM,
            min_area_mm2=PORPHYRIN_MIN_AREA_MM2, circularity_min=PORPHYRIN_CIRCULARITY_MIN,
        )
        per_zone_blobs[zid] = blobs
        zone_area_px[zid] = int(zone_covered.sum())
        intensities_all.extend(b.mean_intensity for b in blobs)

        this_flags: list[str] = []
        zone_pore_count = _connected_component_count(base_pore_mask & zone_covered)
        if _recently_cleansed(len(blobs), zone_pore_count):
            this_flags.append("recently_cleansed")
        if _cosmetic_fluorescence(hsv_candidate_zone, pore_mask_dilated,
                                   px_per_mm=px_per_mm, face_mask=face_mask):
            this_flags.append("possible_cosmetic_fluorescence")
        if _facial_hair(v_corrected, zone_covered, px_per_mm=px_per_mm):
            this_flags.append("facial_hair")
        zone_flags[zid] = this_flags
        face_flags.update(this_flags)

    intensity_p95 = float(np.percentile(intensities_all, 95.0)) if intensities_all else 0.0
    # face-wide, not per-zone — see `compute_uv_spots`'s identical choice
    # and its own comment for why.
    default_pixel_to_uv_fn = _default_pixel_to_uv((h, w))

    lesions_out: list[L.Lesion] = []
    zones_out: dict[str, Any] = {}
    for zid, blobs in per_zone_blobs.items():
        count = len(blobs)
        for blob in blobs:
            cx, cy = blob.centroid
            # same explicit "callable may itself be None, or may return
            # None for this specific point" handling as `compute_uv_spots`
            # — not a `pixel_to_uv_fn(cx, cy) or default` shorthand, which
            # would happen to be safe here (a non-empty tuple is always
            # truthy regardless of its own (0.0, 0.0)-shaped content) but
            # relies on that truthiness subtlety rather than saying what it
            # means.
            uv = pixel_to_uv(cx, cy) if pixel_to_uv is not None else None
            uv_space = L.UV_SPACE_ATLAS
            if uv is None:
                uv = default_pixel_to_uv_fn(cx, cy)
                uv_space = L.UV_SPACE_PHOTO_FRAME_APPROX
            intensity = (float(np.clip(blob.mean_intensity / intensity_p95, 0.0, 1.0))
                         if intensity_p95 > 1e-9 else 0.0)
            lesions_out.append(L.Lesion(
                id=L.lesion_id("porphyrin", zid, uv), kind="porphyrin", subtype=None, zone=zid,
                centroid_uv=uv, area=blob.area, diameter=blob.diameter, elevation=None,
                intensity=intensity, confidence=float(np.clip(blob.circularity, 0.0, 1.0)),
                uv_space=uv_space,
            ))

        area_px = zone_area_px[zid]
        entry: dict[str, Any] = {"count": count, "flags": zone_flags[zid]}
        severity_raw = (count / area_px * RELATIVE_DENSITY_AREA_UNIT) if area_px > 0 else 0.0
        # Coverage, alongside the count density severity is banded on.
        #
        # The capture device reports porphyrin as an AREA RATIO ("0.04%" against
        # 144 follicles on its own ground-truth subject), while this module
        # bands on count-per-unit-area. Those are different quantities, so a
        # clinician comparing our tab to the device's had nothing commensurable
        # to compare. `pct_area` is that quantity, computed from the same
        # blob areas the lesion records already carry — cheap, and it is what a
        # future golden set should band on, since a ratio is comparable across
        # metric and relative captures in a way a density is not.
        blob_area_sum = float(sum(b.area for b in blobs))
        if is_metric:
            zone_area_mm2 = area_px / (eff_px_per_mm ** 2)
            entry["density_per_cm2"] = (count / (zone_area_mm2 / 100.0)
                                         if zone_area_mm2 > 0 else None)
            entry["density_relative"] = None
            # `blob.area` is mm² on a metric capture and px² otherwise, so the
            # denominator has to match it or the ratio is off by px-per-mm².
            entry["area"] = round(blob_area_sum, 3)
            entry["pct_area"] = (round(blob_area_sum / zone_area_mm2 * 100.0, 4)
                                 if zone_area_mm2 > 0 else None)
        else:
            entry["density_per_cm2"] = None
            entry["density_relative"] = round(severity_raw, 3)
            entry["area"] = round(blob_area_sum, 3)
            entry["pct_area"] = (round(blob_area_sum / area_px * 100.0, 4)
                                 if area_px > 0 else None)
        entry["severity"] = _piecewise_severity(PORPHYRIN_SEVERITY_BAND, severity_raw)
        zones_out[zid] = entry

    t_zone = _group_aggregate(T_ZONE_IDS, zones_out, zone_area_px,
                               is_metric=is_metric, eff_px_per_mm=eff_px_per_mm)
    u_zone = _group_aggregate(U_ZONE_IDS, zones_out, zone_area_px,
                               is_metric=is_metric, eff_px_per_mm=eff_px_per_mm)

    global_sev = None
    scored = [zid for zid in zones_out if zid in T_ZONE_IDS or zid in U_ZONE_IDS]
    if len(scored) >= MIN_OK_ZONES_FOR_GLOBAL:
        acc = 0.0
        total_w = 0.0
        for zid in scored:
            group_w = PORPHYRIN_TZONE_WEIGHT if zid in T_ZONE_IDS else PORPHYRIN_UZONE_WEIGHT
            w_zone = zone_area_px[zid] * group_w
            acc += w_zone * zones_out[zid]["severity"]
            total_w += w_zone
        if total_w > 0:
            global_sev = round(acc / total_w, 1)

    flags = [f for f in _FLAG_ORDER if f in face_flags]

    result: dict[str, Any] = {
        "concern": CONCERN_PORPHYRIN, "available": True,
        "source_modes": [MODE_UV] + ([MODE_PPL] if (pore_mask_computed and MODE_PPL in mode_images)
                                      else []),
        "units": units, "bands_provisional": True, "flags": flags, "reason_absent": None,
        "zones": zones_out, "global": global_sev, "lesions": lesions_out,
        "t_zone": t_zone, "u_zone": u_zone, "copy": PORPHYRIN_COPY,
        "uv_space": L.block_uv_space(pixel_to_uv is not None, lesions_out),
    }
    if device_score is not None:
        result["device_score"] = device_score
        result["device_scale"] = "0-100-higher-better"
    return result
