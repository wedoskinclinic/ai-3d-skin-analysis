# SPDX-License-Identifier: Apache-2.0
"""analysis.pores — the "pores" concern: count, size, density (PPL, channel `ppl`).

Full 8-step method: band-pass the PPL luminance to pore scale, multi-scale
LoG blob detection, four rejection rules, a circularity+contrast accept
gate, per-pore metrics, per-zone aggregation (count / density / size / %
area / severity), and `pore_mask` for the porphyrin concern to
constrain fluorescence to follicles.

GROUND TRUTH OVERRIDE (the device ground truth is authoritative over the
generic pore definition): "pores → emit the three size classes, not
mean/P95." This module
does both — `size_classes` (small/medium/large, metric only, boundaries
reused VERBATIM from the device's own real calibration: 0.35mm / 0.52mm)
is the ground-truth-aligned primary output; `mean_diameter`/`p95_diameter`
ship alongside as cheap, generically useful supplementary stats.
Neither is fabricated to satisfy the other.

Design decisions worth flagging for the next reader
----------------------------------------------------
* **`detect_blobs` is called with `circularity_min=0.0`.** Step 4's
  "circularity > 0.6" gate and step 3's "scars/pits: area above the pore
  ceiling, low circularity" rejection are two DIFFERENT decisions that both
  need visibility into a candidate's circularity — calling `detect_blobs`
  with the real 0.6 floor would silently drop the 0.6-0.75 candidates the
  scar/pit rule specifically needs to see (an oversized blob that is *just*
  round enough to clear the general gate but still needs the extra
  scar/pit scrutiny). One permissive detection pass, both gates applied
  explicitly afterward in `_run_detection` — see that function.

* **Rejection/accept gates run face-wide, not per-zone**, even though
  the per-zone rule ("everything is per-zone") governs this module's OUTPUT.
  The contrast-floor and melanin-floor gates decide "is this candidate a
  real pore or an artefact" — a photometric question with no obvious
  zone-dependence — while the density/severity NUMBERS a clinician reads
  absolutely must be zone-scoped (nose vs. cheek). Splitting it this way
  keeps `pore_mask` simple (no `zone_masks` parameter needed at all) and
  keeps the noise floors well-populated (a single small zone can starve a
  robust-floor estimate of pixels; the whole face never does).

* **Severity raw = `pct_area × (1 + max(0, diameter_ratio − 1))`, zone-
  normalized, NOT `density × mean_diameter` literally.** The literal
  formula mixes a density (1/area) and a diameter (length) whose product
  has different units in mm-mode (pores/cm² × mm) vs relative mode
  (count/px² × px) — exactly the unit-mixing that must never be
  compared across scan types (mm only when metric). `pct_area` (total
  pore area ÷ zone area) is ALREADY count × mean-area normalized by zone
  size, dimensionless by construction in both modes, and is the same shape as the device's own
  area-ratio % column in its ground-truth readout — so it is used
  as the density term. The diameter term only engages (as a multiplicative
  boost, not an additive one) once pores are on average bigger than the
  pore-band ceiling — many small pores and few enlarged pores are
  genuinely different concerns, and this keeps them numerically distinct
  rather than conflating "lots of normal pores" with "enlarged pores" into
  one number. `ZONE_PORE_NORM` divides out the zone's own expected
  baseline density before banding — see next point.

* **`ZONE_PORE_NORM` (a per-zone divisor), not N separate band tables.**
  Step 8: "banded per zone — the nose is legitimately pore-dense and
  must not read as severe against a cheek band." Maintaining a full
  MILD/MODERATE/NOTABLE/SEVERE/MAX band table per zone (×2 for
  metric/relative) would be twelve-plus tables to keep in sync for a
  provisional, not-yet-calibrated scheme. Dividing the raw burden by a
  single per-zone "how much denser is this zone expected to be" factor
  before applying ONE shared band table is the same effect with one table
  and one small dict — easier to recalibrate wholesale once a golden set
  exists, and the ordering (nose > forehead/glabella > cheek/perioral ≈
  chin > jaw > periorbital/neck) matches ordinary sebaceous-density
  anatomy and the device ground truth's own T-zone/U-zone split.

* **`Lesion.centroid_uv` is a documented STAND-IN (photo-local fractional
  coordinates), not true atlas UV**, unless a caller supplies `pixel_to_uv`.
  `analysis.lesions`'s own docstring is explicit that a "photo -> atlas-UV
  mapping" is the CALLER's job, and nothing in this pipeline (see
  `analysis/stage.py`, which never touches atlas UV for concerns either)
  has that mapping wired in yet. Using `(x/(W-1), 1-y/(H-1))` keeps
  `lesion_id` stable within a scan (deterministic, same photo -> same
  fraction every run) and keeps zone assignment correct (resolved
  separately, by direct pixel lookup against `zone_masks`, never through
  this fraction) — but it is NOT stable across two different captures of
  the same face, so a caller must not feed these lesions into
  `match_lesions` for cross-scan identity until a real `pixel_to_uv` is
  threaded through. Flagged loudly here and in `_build_lesion` rather than
  silently shipped as if it were the real thing.

* **Hair-shaft rejection is a local, windowed elongation test** (Otsu
  threshold in a crop sized off the candidate's own radius, then
  `cv2.minAreaRect` on the connected component containing the candidate's
  own pixel), not a face-wide hair mask. A pore is isotropic by
  construction (that's what the LoG/circularity stages already select
  for); a hair shaft still attached to its follicle opening makes the SAME
  local dark region markedly elongated once you look at more than just the
  follicle's own small circular opening. Deliberately conservative (return
  "not elongated" — i.e. don't reject — whenever the local window is
  degenerate or the candidate's own pixel isn't classified as foreground by
  the local Otsu split): this function only ever supplies evidence to
  REJECT a candidate that would otherwise be accepted, never evidence to
  rescue one that already failed another gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from ai3dskin.analysis import lesions
from ai3dskin.texturing import chroma

# ── mode-id contract (texturing.channelmap.CHANNELS) — local constants, matching
# analysis.concerns's own convention of not importing another concern
# module's constants (see that module's header comment) ───────────────────
MODE_CPL = 2
MODE_PPL = 3

CONCERN_NAME = "pores"

# ── tuning constants ────────────────────────────────────────────────────
# All provisional — no golden set yet (hence this module's
# own `bands_provisional: true`). Same posture as every anchor in
# `analysis.lesions` / `analysis.severity`: documented, reasoned starting
# points, expected to move.

PORE_DIAMETER_MIN_MM = 0.10   # step 1: "band-pass... to 0.1-0.6mm"
PORE_DIAMETER_MAX_MM = 0.60

PORE_MIN_AREA_MM2 = math.pi * (PORE_DIAMETER_MIN_MM / 2.0) ** 2 * 0.5
# Half the nominal smallest-pore disc area — loose enough not to clip
# genuine small pores to noise, tight enough to drop single/few-pixel LoG
# seeds that could never plausibly be a real follicle at this scale.

PORE_CIRCULARITY_MIN = 0.60   # step 4: "circularity > 0.6"

PORE_CONTRAST_FLOOR_K = 3.0
# The "local contrast above the noise floor" accept gate (step 4), as a
# confidence level on the MEAN rather than a multiple of the per-pixel noise:
#
#     floor = median + K * MAD / sqrt(n)      n = the disc's own pixel count
#
# TWO things were wrong with the previous `lesions.robust_floor(...)`, and the
# second is the subtle one.
#
# 1. K WAS 10. That constant guards the LoG RESPONSE, where blobs are a small
#    minority of the field and a 10-MAD line is a reasonable "reject noise"
#    bar. This gate reads LOCAL CONTRAST, where pores are a large minority, so
#    the pores inflate the MAD that is meant to measure the noise between
#    them and the floor rises with the signal it exists to separate — the same
#    self-defeating statistic as a MEDIAN background on densely pigmented skin
#    (`lesions.local_background`'s `pctl` note). Measured on a native device
#    PPL capture: median 0.45, MAD 3.94, floor 39.8 — ABOVE the field's own
#    p99 of 37.2. It cut 783 surviving candidates to NINE.
#
# 2. THE SCALE WAS WRONG FOR THE STATISTIC. The gate does not test a pixel; it
#    tests `_disc_mean`, the average over the whole disc. The noise on a mean
#    of n samples is sigma/sqrt(n), not sigma, so comparing a disc mean to a
#    PER-PIXEL noise figure sets the bar sqrt(n) times too high — about 5x for
#    a 3px-radius pore. Fixing only the multiplier and not the scale still
#    starved the layer: 9 -> 153 against the device's 2580, skewed to
#    medium/large precisely because small pores average the fewest pixels.
#
# With the sqrt(n) correction, K is back to a conventional ~3-sigma test on
# the mean and means what it says. Still provisional — one capture.
#
# The gate is NOT redundant with `polarity="dark"`: a quarter of the
# candidates reaching it have a NEGATIVE disc mean (p25 = -1.86), i.e. the
# disc is brighter than its surround. Those are rim artefacts of the LoG
# search, and rejecting them is this gate's real job.

PORE_BG_SIGMA_MM = 3.0
# Local-background sigma for the "local contrast above the noise floor"
# gate (step 4) — an order of magnitude above the pore band itself
# (0.1-0.6mm) so the background genuinely represents "the skin AROUND this
# pore" without blurring a neighbouring pore into the estimate. (Brown's
# own background anchor is 8mm, but brown spots are a coarser lesion scale;
# pores need a tighter background to stay local.)

# Size classes — REUSE the capture device's own real calibration verbatim
# (the device's pore size classes, with real calibration: device
# counts/areas back out to equivalent
# diameters ~0.26/0.43/0.61mm for small/medium/large). METRIC ONLY — see
# `_zone_size_classes`.
#: Size-class vocabulary, smallest first. ORDER IS THE CONTRACT — the viewer
#: palette and the panel's row order key off it, and a class inserted in the
#: middle would repaint every mark.
PORE_SIZE_CLASSES = ("small", "medium", "large")

PORE_SMALL_MAX_MM = 0.35
PORE_MEDIUM_MAX_MM = 0.52   # diameter >= this -> "large" -> "enlarged"

# Rejection rule thresholds (step 3) — each provisional.
HAIR_WINDOW_RADIUS_FACTOR = 3.0   # local elongation-test half-window, as a
                                   # multiple of the candidate's own radius
HAIR_ELONGATION_MIN = 1.5         # long:short minAreaRect axis ratio
HAIR_SHAFT_LENGTH_FACTOR = 1.3    # ... AND the long axis must clear this
                                   # multiple of the pore's own diameter —
                                   # a merely-oval pore must not trip this
                                   # (an isotropic LoG+Otsu circle measures
                                   # elongation ~1.0 in every empirical check
                                   # run while building this module); a real
                                   # shaft visibly outgrows the follicle
                                   # opening it is attached to. Tuned low
                                   # enough that this rule is independently
                                   # load-bearing, not merely decorative
                                   # dead code shadowed by the circularity
                                   # gate below: verified empirically (a
                                   # swept r=6, 6px shaft, 3px-thick fixture
                                   # measures circularity=0.64 — ABOVE
                                   # PORE_CIRCULARITY_MIN, i.e. the general
                                   # gate alone would have KEPT it — while
                                   # elongation=1.83 clears this threshold
                                   # and correctly rejects it; see
                                   # test_pores.py's hair-shaft test for the
                                   # exact fixture). That said, for a
                                   # directly-fused shaft the two rules
                                   # usually agree (Otsu-refine folds an
                                   # attached shaft into the same connected
                                   # component, which the circularity
                                   # formula punishes hard via its perimeter
                                   # term) — this rule's main value is
                                   # covering the cases where they don't.

SCARPIT_DIAMETER_MM = PORE_DIAMETER_MAX_MM * 1.15
# A bit above the pore-band ceiling itself — a blob has to be genuinely
# oversized, not merely top-of-band, before this rule even looks at it.
SCARPIT_CIRCULARITY_MAX = 0.75
# ... AND still not "very round" (the "low circularity" half of the
# joint scar/pit criterion) — a large-but-round blob is "enlarged", a
# different, non-rejected finding.

# Zone-relative pore-density norm (step 8: "banded per zone... the nose
# is legitimately pore-dense"). How much denser THIS zone's pores are
# expected to be than the reference (cheek) zones in ordinary skin —
# divided out before banding so legitimately higher nose density does not
# register as pathology. Provisional, like every anchor in this module;
# the T-zone > U-zone ordering matches the device ground truth's own
# T-zone/U-zone split and ordinary sebaceous-density anatomy.
ZONE_PORE_NORM: dict[str, float] = {
    "nose": 1.65,
    "forehead": 1.15,
    "glabella": 1.15,
    "chin": 1.05,
    "cheek_left": 1.0,
    "cheek_right": 1.0,
    "perioral": 1.0,
    "jaw_left": 0.9,
    "jaw_right": 0.9,
    "periorbital_left": 0.75,
    "periorbital_right": 0.75,
    "neck": 0.75,
}
DEFAULT_ZONE_PORE_NORM = 1.0

RELATIVE_DENSITY_AREA_UNIT = 1.0e4
# density_relative = count / zone_area_px * this ("count per 10,000 px²")
# — same area-unit SHAPE `analysis.concerns`'s own `PORES_AREA_UNIT` uses
# for its density-like index; NOT the same constant/pipeline (this counts
# post-rejection accepted pores from a completely different detector),
# kept local per this module's own MODE_* constant convention above.

MIN_OK_ZONES_FOR_GLOBAL = 3   # matches analysis.severity's own threshold,
                                # re-declared locally (same convention)

# Severity anchors (raw = zone-normalized `pct_area` burden, see module
# docstring). Calibrated against the one real reference this module has:
# one real subject's device ground-truth aggregate pore area ratio (device
# readout: 1.48 + 5.30 + 0.41 = 7.19% of the face, device score
# 51/100, "moderate") — NOTABLE (raw≈7) is anchored there so that
# real-world reference lands mid-band, the same target severity.py's own
# red/brown/texture anchors were tuned against their real-skin fixture
# crops. No such fixture exists for pores yet, so this is the
# documented, defensible substitute, not a blind guess.
PORE_SEV_MILD = 1.5
PORE_SEV_MODERATE = 4.0
PORE_SEV_NOTABLE = 7.0
PORE_SEV_SEVERE = 12.0
PORE_SEV_MAX = 20.0
PORE_SEVERITY_BAND: list[tuple[float, float]] = [
    (PORE_SEV_MILD, 1.0), (PORE_SEV_MODERATE, 2.0), (PORE_SEV_NOTABLE, 3.0),
    (PORE_SEV_SEVERE, 4.0), (PORE_SEV_MAX, 5.0),
]
_thresholds = [t for t, _ in PORE_SEVERITY_BAND]
assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
    "PORE_SEVERITY_BAND thresholds must be strictly increasing"


# ── small shared primitives ────────────────────────────────────────────


def _gray(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> float64 HxW luma. HxW input passes through
    unchanged (as float64), matching `analysis.concerns`'s own `_gray` —
    re-derived here (private to that module) rather than imported."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    raise ValueError(f"expected an HxW or HxWx3 RGB image, got shape {arr.shape}")


def _mask_width_px(mask: np.ndarray) -> float:
    """Bounding-box width of `mask`'s True region, in px — the same
    "characteristic face width" measurement `concerns._face_width_px` /
    `lesions._mask_span_px` each already make privately. Re-derived here
    rather than imported (both are private to modules this file must not
    reach into)."""
    cols = np.where(mask.any(axis=0))[0]
    if cols.size == 0:
        return float(mask.shape[1])
    return float(cols.max() - cols.min() + 1)


def _nominal_px_per_mm(face_mask: np.ndarray) -> float:
    """The SAME nominal ~150mm-face-width fallback `lesions.detect_blobs`
    already uses internally (via its own private `_effective_px_per_mm`)
    when a scan carries no metric scale — re-derived from the PUBLIC
    `lesions.NOMINAL_FACE_WIDTH_MM` constant so this module's own severity
    normalization uses the exact same basis `detect_blobs` used to size
    its search, never a second, independently-invented nominal assumption.
    """
    return _mask_width_px(face_mask) / lesions.NOMINAL_FACE_WIDTH_MM


def _mm_to_working_units(mm_value: float, is_metric: bool, effective_px_per_mm: float) -> float:
    """`mm_value` expressed in whatever units `detect_blobs` actually
    returned (mm when metric, else px via the nominal fallback above) — the
    one place a definition-given mm CONSTANT (the pore ceiling, the scar/pit
    ceiling) is converted before being compared against a blob's own
    `.diameter`, so mm and px are never compared directly."""
    return mm_value if is_metric else mm_value * effective_px_per_mm


def _blob_radius_px(blob: lesions.Blob, is_metric: bool, px_per_mm: float | None) -> float:
    """Actual raster pixel radius of `blob`, regardless of which units its
    own `.diameter` is in — used anywhere this module needs a REAL
    pixel-space window (hair-shaft test, contrast/melanin sampling,
    `pore_mask`'s rasterization). A different operation from
    `_mm_to_working_units` (which converts a definition CONSTANT, not a blob's
    own already-computed value)."""
    if is_metric:
        return (blob.diameter * float(px_per_mm)) / 2.0
    return blob.diameter / 2.0


def _disc_mean(field: np.ndarray, cx: float, cy: float, radius_px: float) -> float:
    """Mean of `field` over a filled disc of `radius_px` centered at
    (cx, cy), clipped to bounds. Floors the radius at 1px and falls back to
    the single nearest pixel for a degenerate window, so a caller always
    gets SOME sample rather than a crash on an edge-of-frame candidate."""
    h, w = field.shape
    r = max(1.0, radius_px)
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
    row = min(max(int(round(cy)), 0), h - 1)
    col = min(max(int(round(cx)), 0), w - 1)
    if x1 <= x0 or y1 <= y0:
        return float(field[row, col])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    if not disc.any():
        return float(field[row, col])
    return float(field[y0:y1, x0:x1][disc].mean())


def _zone_at(zone_masks: dict[str, np.ndarray], row: int, col: int) -> str | None:
    """The zone id whose mask covers pixel (row, col), or None. Direct
    pixel-membership test against `zone_masks`'s own grid — NOT routed
    through `lesions.assign_zone` (that function's UV-fraction contract
    exists for callers who only HAVE a UV coordinate; here we already have
    the exact pixel, so testing it directly is simpler and avoids a
    needless fraction round-trip)."""
    for zid, zmask in zone_masks.items():
        if zmask[row, col]:
            return zid
    return None


def _size_class(diameter_mm: float) -> str:
    if diameter_mm < PORE_SMALL_MAX_MM:
        return "small"
    if diameter_mm < PORE_MEDIUM_MAX_MM:
        return "medium"
    return "large"


def _zone_size_classes(diam_area_pairs: list[tuple[float, float]]) -> dict[str, dict[str, Any]]:
    """Ground-truth-calibrated small/medium/large pore classes. METRIC ONLY
    — `diam_area_pairs` is `(diameter_mm, area_mm2)` per accepted pore; the
    caller must not invoke this in relative mode (mm class boundaries have
    no honest relative-mode equivalent — see module docstring)."""
    out: dict[str, dict[str, Any]] = {
        cls: {"count": 0, "area_mm2": 0.0} for cls in ("small", "medium", "large")
    }
    for diameter_mm, area_mm2 in diam_area_pairs:
        cls = _size_class(diameter_mm)
        out[cls]["count"] += 1
        out[cls]["area_mm2"] += area_mm2
    return out


def _piecewise_severity(band: list[tuple[float, float]], raw: float) -> float:
    """Piecewise-linear raw -> severity, clamped to [1.0, 5.0], 1 decimal.
    Same algorithm as `analysis.severity.to_severity` (that function only
    ever looks up `severity.BANDS`'s five legacy concerns, a registry this
    module must not edit) — this module's own copy, over its own band
    table."""
    if raw <= band[0][0]:
        sev = band[0][1]
    elif raw >= band[-1][0]:
        sev = band[-1][1]
    else:
        sev = band[-1][1]
        for (t0, s0), (t1, s1) in zip(band, band[1:]):
            if t0 <= raw <= t1:
                frac = (raw - t0) / (t1 - t0)
                sev = s0 + frac * (s1 - s0)
                break
    return round(float(sev), 1)


def _hair_elongation(darkness: np.ndarray, cx: float, cy: float, radius_px: float,
                      min_half_px: float = 0.0) -> tuple[float, float]:
    """(elongation, long_axis_px) of the connected dark region containing
    pixel (cx, cy), Otsu-thresholded in a local window sized off the
    candidate's own radius. `elongation` = long/short axis ratio of a
    `cv2.minAreaRect` fit — near 1 for an isotropic blob (a pore), large
    for a thin extended structure (a hair shaft still attached to its
    follicle). See module docstring's "hair-shaft rejection" note for why
    this only ever returns evidence to REJECT, never to rescue."""
    h, w = darkness.shape
    # A hair shaft's length is ABSOLUTE — a hair is millimetres long whatever
    # the size of the follicle it grew from — so the window cannot be sized
    # off the pore alone. It used to be, and that quietly stopped working the
    # moment `_measure_seed` began bounding a pore to its own neighbourhood:
    # the measured radius shrank, the window shrank with it, and the shaft
    # fell outside the very window meant to find it.
    half = max(3, int(round(HAIR_WINDOW_RADIUS_FACTOR * radius_px)), int(round(min_half_px)))
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    x1, y1 = min(w, int(cx) + half + 1), min(h, int(cy) + half + 1)
    crop = darkness[y0:y1, x0:x1]
    if crop.shape[0] < 3 or crop.shape[1] < 3 or crop.max() <= crop.min():
        return 1.0, 0.0

    norm = ((crop - crop.min()) / (crop.max() - crop.min()) * 255.0).astype(np.uint8)
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    seed_row = min(max(int(round(cy)) - y0, 0), otsu.shape[0] - 1)
    seed_col = min(max(int(round(cx)) - x0, 0), otsu.shape[1] - 1)
    _n_labels, labels = cv2.connectedComponents((otsu > 0).astype(np.uint8), connectivity=8)
    label = labels[seed_row, seed_col]
    if label == 0:
        return 1.0, 0.0

    comp = (labels == label).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 1.0, 0.0
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return 1.0, 0.0
    (_cx, _cy), (rw, rh), _angle = cv2.minAreaRect(contour)
    short_side, long_side = sorted((float(rw), float(rh)))
    if short_side < 1e-6:
        return 1.0, 0.0
    return long_side / short_side, long_side


# ── the shared detection engine ─────────────────────────────────────────


#: Peak-seeding constants for `_detect_pore_peaks`. PORE-LOCAL — none of this
#: reaches `lesions.detect_blobs`, which is shared with acne and UV spots and
#: is deliberately left byte-identical.

PORE_PEAK_SCALES = 9
# LoG scales across the band. More than `detect_blobs`' 3 because the
# characteristic scale IS the size measurement here (see below), so the grid
# spacing sets the size resolution rather than just the detection sensitivity.

PORE_PEAK_K = 5.0
# Peak acceptance: response > median + K*MAD over the face. Sets density.
# Measured on a native device PPL capture, this lands ~64 pores/cm^2 against
# the reference device's 65/cm^2 over its own measured region. Provisional —
# one capture, and the device readout to hand is a different face.

PORE_PEAK_MIN_DIAMETER_MM = 0.20
# The band's lower edge, RAISED from `PORE_DIAMETER_MIN_MM` (0.10) because
# 0.1mm is not resolvable in these captures: at ~14px/mm it needs sigma
# 0.49px, below `lesions.MIN_SIGMA_PX` (0.6), so the bottom of the old band
# was clamped and its "detections" were the clamp, not pores. The reference
# device's own smallest tier averages 0.26mm, which this admits.

# NO CONTRAST EQUALISATION BEFORE SEEDING. Tried, measured, removed.
#
# The idea was sound and worth testing: the nose is shinier than the
# forehead, so its local contrast is compressed, and a threshold calibrated
# against a face-wide MAD should under-detect exactly there. CLAHE per tile
# would make one threshold mean the same thing everywhere.
#
# It measured as a clear win — nose +68%, cheek +73% — against a baseline
# that was BROKEN. At the time, seeding still carried a raw-local-minimum
# gate that discarded 64% of legitimate peaks, and `_measure_seed` still
# merged neighbouring pores. Equalisation was compensating for those, not
# adding anything. Once both were fixed it loses everywhere:
#
#     region      raw seeding      CLAHE seeding
#     forehead    72.5/cm^2        65.0/cm^2
#     nose        33.5             31.4
#     cheek       33.1             29.4
#
# The lesson is about the measurement, not the technique: a preprocessing
# step evaluated against a broken detector measures the breakage. If this is
# revisited, re-measure against a detector known to be working first.
#
# `wrinkles.clahe_face` was also tried directly, since it is literally the
# image this pipeline already shows a clinician. Its ~1.9mm tiles are right
# for a wrinkle and wrong for a pore: a 0.2-0.6mm pore is a large fraction of
# that tile, enters its own local histogram and equalises ITSELF away. Nose
# came back at 9.3/cm^2, no better than raw.

PORE_MEASURE_REACH = 1.6
# How far out of its own seeding radius one pore may be measured, before the
# measurement is cut off. Separates touching pores; see `_measure_seed`.

PORE_PEAK_SEED_HEADROOM = 1.6
# How far above `PORE_DIAMETER_MAX_MM` the SEEDING stack reaches. See
# `_detect_pore_peaks` — seeding is not sizing.

PORE_PEAK_MIN_PROMINENCE = 1.5
# "A pore is darker than the skin around it ON EVERY SIDE."
#
# Depth of the seed below the FAINTEST part of the ring just outside it, in
# grey levels. Against the ring's low percentile rather than its mean,
# because a mean is satisfied by being darker than one bright neighbour —
# which is what the edge of a specular highlight is.
#
# This is the gate that finally closed the specular case. Neither a LoG peak
# nor a raw local minimum rejects it: on flat skin every pixel is a plateau
# minimum, and a bright bump inflates its own local background so the ring
# around it reads "dark". But the bump's corners sit at the SAME level as the
# skin beside them, so their prominence is ~0 while a real pore's is not.
# Measured on this module's specular fixture: 4 false pores before, 0 after.

PORE_PEAK_MAX_STRUCTURE_RATIO = 6.0
# "A pore is an isolated opening, not part of a larger dark structure."
#
# The seed's own connected dark region may be at most this many times the
# seed's own area. Replaces the scar/pit rejection, which tested
# `circularity < SCARPIT_CIRCULARITY_MAX` and is dead now that circularity is
# not measured (see `PORE_PEAK_MAX_ELONGATION`).
#
# Needed because peak seeding legitimately finds SEVERAL scale-space peaks
# inside one big dark blob: a scar, a pit or a shadowed furrow comes back as a
# handful of "pores" that are really one structure. Verified on this module's
# own oversized-pit fixture, which produced 5 pores before this gate.

PORE_PEAK_MAX_ELONGATION = 2.2
# Shape gate, replacing circularity — which is UNUSABLE at this scale. A
# perfect rasterised disc scores only 0.674-0.809 on 4*pi*A/P^2, never 1.0,
# and 82 real blobs on one capture scored ABOVE 1.0, which is geometrically
# impossible: the perimeter term is dominated by pixelation on a 3px blob.
# So `PORE_CIRCULARITY_MIN` (step 4) sits near the achievable ceiling and
# rejects genuine round pores.
#
# Second-moment elongation degrades gracefully instead — it is a ratio of
# variances, needs no perimeter, and is the same measure the brown-spot layer
# uses to reject creases. It is what stops furrows and hair shafts entering
# at the top of the scale range once circularity is gone.


def _detect_pore_peaks(ppl_gray: np.ndarray, face_mask: np.ndarray,
                        eff_px_per_mm: float,
                        ) -> list[tuple[float, float, float]]:
    """Pore seeds as `(cx, cy, diameter_px)`, by scale-space peak detection.

    WHY NOT `lesions.detect_blobs`. That function thresholds a scale-stacked
    LoG response and takes CONNECTED COMPONENTS as seeds, which caps it at one
    pore per connected dark region and makes the size come from an Otsu
    contour — a contour whose circularity, at 3px across, measures pixelation
    (see `PORE_PEAK_MAX_ELONGATION`). It is also shared with acne and UV
    spots, so it is left exactly as it is.

    Peaks instead, which is the classical formulation and what the pore
    literature calls multi-scale detection with optimal scale selection:

    1. one scale-normalised LoG per scale across the band;
    2. a seed is a pixel that is the local maximum of the per-pixel BEST
       response and clears `median + PORE_PEAK_K * MAD`;
    3. its size is the scale at which it responds most strongly, refined by a
       parabolic fit in log-sigma across the neighbouring scales. Without that
       interpolation the diameter can only take `PORE_PEAK_SCALES` discrete
       values, and the small/medium/large split becomes an artefact of where
       the scale grid happens to fall across the class boundaries rather than
       a property of the skin;
    4. strongest-first non-maximum suppression over each seed's own radius, so
       one pore cannot be counted twice at two scales.

    Returns pixel-space seeds; the caller owns units, gating and records.
    """
    d_lo = max(PORE_PEAK_MIN_DIAMETER_MM, PORE_DIAMETER_MIN_MM)
    sig_lo = (d_lo * eff_px_per_mm) / (2.0 * math.sqrt(2.0))
    # Seeding reaches ABOVE the reported band on purpose. An enlarged pore
    # is the clinically interesting one, and a stack topping out
    # at PORE_DIAMETER_MAX_MM cannot raise a peak at its centre at all — the
    # response peaks on its rim instead. Seeding is not sizing: the size comes
    # from `_measure_seed`, so widening here costs nothing but reach.
    sig_hi = (PORE_DIAMETER_MAX_MM * PORE_PEAK_SEED_HEADROOM * eff_px_per_mm) / (2.0 * math.sqrt(2.0))
    if not np.isfinite(sig_lo) or sig_hi <= sig_lo:
        return []
    # Below the shared floor the smallest scales collapse onto each other and
    # the "size" they report is the clamp. Refuse rather than fabricate.
    sig_lo = max(sig_lo, lesions.MIN_SIGMA_PX)
    if sig_hi <= sig_lo:
        return []
    sigmas = np.geomspace(sig_lo, sig_hi, PORE_PEAK_SCALES)

    signed = lesions._polarity_signed(ppl_gray.astype(np.float64), "dark")
    stack = np.stack([lesions._log_response(signed, float(s)) for s in sigmas])
    best = stack.max(axis=0)
    arg = stack.argmax(axis=0)

    inside = best[face_mask]
    if inside.size == 0:
        return []
    med = float(np.median(inside))
    mad = float(np.median(np.abs(inside - med)))
    floor = med + PORE_PEAK_K * mad

    # NO raw-local-minimum test here, deliberately.
    #
    # One was tried: require the LoG peak pixel to ALSO be a 3x3 local minimum
    # of the raw capture, on the reasoning that a pore centre is genuinely
    # dark. It is far too strict. Gaussian smoothing shifts a LoG response
    # peak up to a pixel off the raw intensity minimum, so demanding they
    # coincide exactly discards most real pores: measured on the nose — the
    # densest pore field on a face — it cut 42 peaks/cm^2 to 15/cm^2, a 64%
    # loss, against a reference device's 65/cm^2.
    #
    # It also earned nothing. The specular case it was added for is rejected
    # by PROMINENCE (see `PORE_PEAK_MIN_PROMINENCE`), which tests the seed
    # against the ring of skin around it rather than against one neighbour.
    peak = (best >= cv2.dilate(best, np.ones((3, 3), np.uint8))) & face_mask & (best > floor)
    ys, xs = np.where(peak)
    if ys.size == 0:
        return []

    log_sigmas = np.log(sigmas)
    step = float(log_sigmas[1] - log_sigmas[0])
    order = np.argsort(-best[ys, xs])          # strongest first
    claimed = np.zeros(ppl_gray.shape, np.uint8)
    seeds: list[tuple[float, float, float]] = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if claimed[y, x]:
            continue
        a = int(arg[y, x])
        offset = 0.0
        if 0 < a < len(sigmas) - 1:
            y0, y1, y2 = float(stack[a - 1, y, x]), float(stack[a, y, x]), float(stack[a + 1, y, x])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                offset = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
        sigma = math.exp(log_sigmas[a] + offset * step)
        diameter_px = 2.0 * math.sqrt(2.0) * sigma
        cv2.circle(claimed, (x, y), max(int(round(diameter_px / 2.0)), 1), 1, -1)
        seeds.append((float(x), float(y), diameter_px))
    return seeds


def _measure_seed(gray: np.ndarray, cx: float, cy: float, scale_diameter_px: float,
                   ) -> tuple[float, float, float] | None:
    """`(area_px2, elongation, circularity)` of the dark core at a seed, or
    None when the seed has no measurable core.

    AREA, never a perimeter. The scale that seeded a pore is a detector
    response, not a measurement of it, and capping the reported size at the
    top scale would understate exactly the enlarged pores that matter
    clinically — a 0.8mm pore would come back as 0.6mm because
    that is where the scale grid stops. So the size is the real extent of the
    dark region, found by thresholding at the seed's own half-depth.

    Area is safe to measure at this scale where circularity is not: a pixel
    count degrades gracefully, while `4*pi*A/P^2` is dominated by the
    staircase of a 3px boundary (see `PORE_PEAK_MAX_ELONGATION`). Elongation
    comes from the same component's second moments, for the same reason.

    Circularity is returned anyway, for ONE caller: the scar/pit rule. That
    rule only ever fires on blobs above `SCARPIT_DIAMETER_MM` — 14px and up at
    a typical capture scale — where a perimeter IS well resolved and the
    measure is trustworthy. The problem was never circularity as such, it was
    applying it to 3px pores. It must not be used as a general gate.

    The window is generous relative to the seeding scale so a genuinely
    enlarged pore is not clipped by it.
    """
    r = max(scale_diameter_px / 2.0, 1.0)
    half = int(math.ceil(r * 3.0)) + 2
    x0, x1 = max(int(cx) - half, 0), min(int(cx) + half + 1, gray.shape[1])
    y0, y1 = max(int(cy) - half, 0), min(int(cy) + half + 1, gray.shape[0])
    win = gray[y0:y1, x0:x1].astype(np.float64)
    if win.size < 9:
        return None
    sy, sx = int(cy) - y0, int(cx) - x0
    seed_v = win[sy, sx]
    # Half-depth between the seed and the skin around it. `percentile(80)`
    # stands in for "the skin level" — robust to a neighbouring pore sitting
    # inside the same window, which a max would not be.
    skin = float(np.percentile(win, 80.0))
    if skin - seed_v <= 0:
        return None
    level = seed_v + 0.5 * (skin - seed_v)
    mask = (win <= level).astype(np.uint8)
    # BOUND the component to this seed's own neighbourhood before measuring.
    #
    # Without it, on a dense pore field — the nose, exactly where pores matter
    # most — the half-depth threshold bridges neighbouring pores into one
    # blob. Each then measures large and irregular and is thrown out by the
    # structure and elongation gates, so the densest skin on the face reports
    # the FEWEST pores. Measured on the nose: 363 seeds cut to 114, with 91
    # lost to structure and 104 to elongation.
    #
    # The bound scales with the seeding scale, so a genuinely enlarged pore
    # (seeded at a correspondingly larger scale) still measures its full
    # extent — it is a separation rule, not a size cap.
    limit = np.zeros_like(mask)
    cv2.circle(limit, (sx, sy), max(int(round(r * PORE_MEASURE_REACH)), 2), 1, -1)
    mask &= limit
    n, lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    comp = int(lab[sy, sx])
    if comp == 0:
        return None
    area_px = float(stats[comp, cv2.CC_STAT_AREA])
    if area_px <= 0:
        return None
    contours, _h = cv2.findContours((lab == comp).astype(np.uint8),
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    circ = 1.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        if per > 0:
            circ = float(min(4.0 * math.pi * cv2.contourArea(c) / (per * per), 1.0))
    ys, xs = np.where(lab == comp)
    if ys.size < 3:
        return area_px, 1.0, circ
    vy, vx = float(np.var(ys)), float(np.var(xs))
    vxy = float(np.mean((ys - ys.mean()) * (xs - xs.mean())))
    tr, det = vx + vy, vx * vy - vxy * vxy
    disc = max(tr * tr / 4.0 - det, 0.0)
    lam1, lam2 = tr / 2.0 + math.sqrt(disc), tr / 2.0 - math.sqrt(disc)
    elong = math.sqrt(lam1 / lam2) if lam2 > 1e-9 else math.inf
    return area_px, elong, circ


def _seed_prominence(gray: np.ndarray, cx: float, cy: float, diameter_px: float) -> float:
    """How far the seed sits below the ring of skin just outside it, in grey
    levels. See `PORE_PEAK_MIN_PROMINENCE`.

    The ring's 20th percentile, not its minimum (a single dark neighbour is
    noise) and not its mean (satisfied by one bright neighbour). Returns
    -inf when the window has no ring to measure, so a caller's `>= min`
    rejects.
    """
    r = max(diameter_px / 2.0, 1.0)
    r_out = int(math.ceil(r + 2.0))
    x0, x1 = max(int(cx) - r_out, 0), min(int(cx) + r_out + 1, gray.shape[1])
    y0, y1 = max(int(cy) - r_out, 0), min(int(cy) + r_out + 1, gray.shape[0])
    win = gray[y0:y1, x0:x1]
    if win.size < 9:
        return -math.inf
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dist = np.hypot(xx - cx, yy - cy)
    ring = win[(dist >= r + 0.5) & (dist <= r + 2.5)]
    if ring.size < 4:
        return -math.inf
    return float(np.percentile(ring, 20.0) - gray[int(cy), int(cx)])


def _seed_elongation(field: np.ndarray, cx: float, cy: float, diameter_px: float) -> float:
    """Second-moment elongation of the dark core around a seed: sqrt of the
    ratio of the principal variances of the darkness, weighted by depth.

    A ratio of variances rather than a perimeter measure, because at pore
    scale a perimeter is mostly pixelation (see `PORE_PEAK_MAX_ELONGATION`).
    Returns 1.0 for a circularly symmetric core and grows with elongation;
    `inf` when the window carries no signal, so a caller's `<= max` rejects.
    """
    r = max(int(round(diameter_px)), 2)
    x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, field.shape[1])
    y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, field.shape[0])
    win = field[y0:y1, x0:x1]
    if win.size < 4:
        return math.inf
    w = np.clip(win - win.min(), 0.0, None)
    total = float(w.sum())
    if total <= 1e-9:
        return math.inf
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    mx = float((w * xx).sum() / total)
    my = float((w * yy).sum() / total)
    vxx = float((w * (xx - mx) ** 2).sum() / total)
    vyy = float((w * (yy - my) ** 2).sum() / total)
    vxy = float((w * (xx - mx) * (yy - my)).sum() / total)
    tr, det = vxx + vyy, vxx * vyy - vxy * vxy
    disc = max(tr * tr / 4.0 - det, 0.0)
    lam1 = tr / 2.0 + math.sqrt(disc)
    lam2 = tr / 2.0 - math.sqrt(disc)
    if lam2 <= 1e-9:
        return math.inf
    return math.sqrt(lam1 / lam2)


@dataclass(frozen=True)
class _PoreCandidate:
    blob: lesions.Blob
    contrast: float   # background - mean_intensity at the blob, field's own units


def _run_detection(ppl_gray: np.ndarray, face_mask: np.ndarray, *,
                    px_per_mm: float | None,
                    melanin_map: np.ndarray | None,
                    ) -> tuple[list[_PoreCandidate], str, float]:
    """The shared engine both public entry points build on: band-pass +
    multiscale LoG (`lesions.detect_blobs`, steps 1-2), all four
    rejection rules (step 3), and the circularity/contrast accept gate
    (step 4). Zone-agnostic on purpose — see module docstring — which is
    exactly what lets `pore_mask` reuse it without zone bookkeeping.

    Returns `(candidates, units, effective_px_per_mm)`; `units` mirrors
    `detect_blobs`'s own 'mm'/'relative' contract.
    """
    if melanin_map is not None and melanin_map.shape != ppl_gray.shape:
        raise ValueError(
            f"melanin_map shape {melanin_map.shape} must match the PPL image {ppl_gray.shape}")

    is_metric = px_per_mm is not None
    units = "mm" if is_metric else "relative"
    effective_px_per_mm = float(px_per_mm) if is_metric else _nominal_px_per_mm(face_mask)

    # PORE-LOCAL peak seeding — see `_detect_pore_peaks`. `lesions.detect_blobs`
    # is untouched and still serves acne and UV spots.
    seeds = _detect_pore_peaks(ppl_gray, face_mask, effective_px_per_mm)
    if not seeds:
        return [], units, effective_px_per_mm

    # Peaks carry a centre and a characteristic size, not a contour, so the
    # `Blob` records below are synthesised from those. `circularity` is set to
    # 1.0 rather than measured: at pore scale a perimeter-based circularity is
    # pixelation (see `PORE_PEAK_MAX_ELONGATION`), and a fabricated-looking
    # number is safer than a measured-looking one that is noise. Shape is
    # judged by `_seed_elongation` instead, below.
    raw_blobs = []
    for cx, cy, scale_d_px in seeds:
        measured = _measure_seed(ppl_gray, cx, cy, scale_d_px)
        if measured is None:
            continue
        area_px, elongation, circ = measured
        # Prominence against the MEASURED radius, not the seeding scale. On a
        # pore larger than the scale that found it, a scale-sized ring falls
        # INSIDE the pore and reads zero depth — which rejected every enlarged
        # pore outright until this was measured from the real extent.
        measured_d_px = 2.0 * math.sqrt(area_px / math.pi)
        if _seed_prominence(ppl_gray, cx, cy, measured_d_px) < PORE_PEAK_MIN_PROMINENCE:
            continue
        # "A pore is an isolated opening, not part of a larger dark
        # structure" — see PORE_PEAK_MAX_STRUCTURE_RATIO. A scar, a pit or a
        # shadowed furrow yields several scale-space peaks inside ONE dark
        # region; each would otherwise report as its own pore.
        seed_area = math.pi * (scale_d_px / 2.0) ** 2
        if area_px > PORE_PEAK_MAX_STRUCTURE_RATIO * seed_area:
            continue
        if elongation > PORE_PEAK_MAX_ELONGATION:
            continue
        d_px = measured_d_px                          # equivalent circular diameter
        d_units = d_px / effective_px_per_mm if is_metric else d_px
        area_units = area_px / (effective_px_per_mm ** 2) if is_metric else area_px
        raw_blobs.append(lesions.Blob(
            centroid=(cx, cy),
            area=area_units,
            diameter=d_units,
            # Measured, but consumed by ONE gate only: the scar/pit rule
            # below, which fires solely on oversized blobs where a perimeter
            # is well resolved. It is deliberately NOT a general gate — see
            # `_measure_seed` and `PORE_PEAK_MAX_ELONGATION`.
            circularity=circ,
            mean_intensity=float(ppl_gray[int(cy), int(cx)]),
            peak_intensity=float(ppl_gray[int(cy), int(cx)]),
            boundary_gradient=0.0,
        ))
    if not raw_blobs:
        return [], units, effective_px_per_mm

    background = lesions.local_background(ppl_gray, face_mask, PORE_BG_SIGMA_MM, px_per_mm)
    contrast_field = background - ppl_gray   # positive where darker than the local surround
    # Pore-local noise scale, NOT `lesions.robust_floor` — see
    # `PORE_CONTRAST_FLOOR_K`. The per-candidate floor is derived from these
    # two inside the loop, because it depends on the disc's own pixel count.
    _cv = contrast_field[face_mask]
    contrast_median = float(np.median(_cv))
    contrast_mad = float(np.median(np.abs(_cv - contrast_median)))

    melanin_floor = (lesions.robust_floor(melanin_map[face_mask])
                      if melanin_map is not None else None)

    darkness = -ppl_gray   # higher = darker, for the hair-shaft window test
    # Floor for that window, in absolute terms — see `_hair_elongation`.
    hair_window_min_px = (PORE_DIAMETER_MAX_MM * PORE_PEAK_SEED_HEADROOM
                           * effective_px_per_mm * HAIR_WINDOW_RADIUS_FACTOR / 2.0)
    scarpit_diam = _mm_to_working_units(SCARPIT_DIAMETER_MM, is_metric, effective_px_per_mm)

    accepted: list[_PoreCandidate] = []
    for blob in raw_blobs:
        cx, cy = blob.centroid
        radius_px = _blob_radius_px(blob, is_metric, px_per_mm)

        # rejection: scar/pit — oversized AND still not genuinely round
        # (step 3). Runs before the general circularity gate so a blob
        # in the 0.6-0.75 band — round enough to pass the general gate
        # outright — still gets caught here if it is also oversized.
        if blob.diameter > scarpit_diam and blob.circularity < SCARPIT_CIRCULARITY_MAX:
            continue

        # SHAPE was already judged when the seed was measured
        # (`_measure_seed` -> `PORE_PEAK_MAX_ELONGATION`), on the dark core's
        # own second moments rather than on a perimeter. Nothing to re-test
        # here; the old circularity gate lived at this point.

        # general gate (step 4b): local contrast above the noise floor.
        # The floor is per-candidate: a mean over a bigger disc is a quieter
        # measurement and earns a lower bar. See `PORE_CONTRAST_FLOOR_K`.
        contrast = _disc_mean(contrast_field, cx, cy, radius_px)
        n_px = max(math.pi * radius_px * radius_px, 1.0)
        contrast_floor = (contrast_median
                           + PORE_CONTRAST_FLOOR_K * contrast_mad / math.sqrt(n_px))
        if contrast < contrast_floor:
            continue

        # rejection: brown-spot co-location (melanin map)
        if melanin_floor is not None:
            melanin_here = _disc_mean(melanin_map, cx, cy, radius_px)
            if melanin_here > melanin_floor:
                continue

        # rejection: hair follicle with an attached shaft
        elongation, long_axis_px = _hair_elongation(
            darkness, cx, cy, radius_px, min_half_px=hair_window_min_px)
        if (elongation >= HAIR_ELONGATION_MIN
                and long_axis_px >= HAIR_SHAFT_LENGTH_FACTOR * (2.0 * radius_px)):
            continue

        # rejection: specular residue — bright, not dark. No code of its
        # own: `polarity="dark"` above means detect_blobs's LoG search only
        # ever proposed dark dips as candidates in the first place; a
        # bright highlight's response is negative on this dark-signed field
        # and never clears `robust_floor`. Verified directly in
        # test_pores.py rather than trusted blindly.

        accepted.append(_PoreCandidate(blob=blob, contrast=contrast))

    return accepted, units, effective_px_per_mm


# ── pore_mask: the clean reusable output porphyrin depends on ──────────


def pore_mask(mode_images: dict[int, np.ndarray], face_mask: np.ndarray, *,
               px_per_mm: float | None = None,
               melanin_map: np.ndarray | None = None,
               exclude_mask: np.ndarray | None = None,
               ) -> np.ndarray:
    """Boolean HxW mask of accepted pore footprints, in the SAME pixel grid
    as `mode_images[MODE_PPL]` / `face_mask`. Runs the full detection
    pipeline (band-pass + multiscale LoG + all four rejection rules +
    circularity/contrast gates) but skips zone aggregation and lesion-record
    bookkeeping entirely — callers that only need "where are the follicles"
    (porphyrin: "Constrain to the pore mask (dilated by 1 px)")
    get a clean, cheap boolean output.

    NOT pre-dilated — the porphyrin concern's own 1px dilation is ITS
    caller's job, not baked in here. Returns an all-False mask
    (never raises) when PPL is unavailable or the face mask is empty —
    matches `detect_blobs`'s own "an empty search space's correct answer is
    an empty list/mask" posture, not the "never a default" rule (which is
    about fabricating a SCORE, not a genuinely-empty geometric result).
    """
    ppl = mode_images.get(MODE_PPL)
    if ppl is None:
        return np.zeros(face_mask.shape, dtype=bool)
    ppl_gray = _gray(ppl)
    if ppl_gray.shape != face_mask.shape:
        raise ValueError(f"PPL image shape {ppl_gray.shape} != face_mask {face_mask.shape}")

    work_face = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    if not work_face.any():
        return np.zeros(face_mask.shape, dtype=bool)

    melanin = melanin_map
    if melanin is None:
        cpl = mode_images.get(MODE_CPL)
        if cpl is not None:
            melanin, _red = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), work_face)

    candidates, units, _eff = _run_detection(
        ppl_gray, work_face, px_per_mm=px_per_mm, melanin_map=melanin)
    is_metric = units == "mm"

    return _footprint_mask(candidates, face_mask.shape, is_metric, px_per_mm)


def _footprint_mask(candidates, shape, is_metric: bool,
                    px_per_mm: float | None) -> np.ndarray:
    """Accepted pore footprints as a boolean mask.

    Extracted so `compute_pore_metrics` can hand the SAME mask to porphyrin
    instead of porphyrin re-running the whole detector. Both callers must
    rasterise identically or porphyrin's follicular constraint would be
    evaluated against a slightly different set of follicles than the pore
    layer reported — a
    disagreement nothing would flag.
    """
    canvas = np.zeros(shape, dtype=np.uint8)
    for cand in candidates:
        cx, cy = cand.blob.centroid
        r = max(1, int(round(_blob_radius_px(cand.blob, is_metric, px_per_mm))))
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r, 1, thickness=-1, lineType=cv2.LINE_8)
    return canvas.astype(bool)


# ── per-zone aggregation + lesion records ───────────────────────────────


def _build_lesion(zid: str, cand: _PoreCandidate, *, contrast_p95: float,
                   photo_shape: tuple[int, int],
                   pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None,
                   is_metric: bool = False,
                   ) -> lesions.Lesion:
    cx, cy = cand.blob.centroid
    uv = pixel_to_uv(cx, cy) if pixel_to_uv is not None else None
    uv_space = lesions.UV_SPACE_ATLAS
    if uv is None:
        uv_space = lesions.UV_SPACE_PHOTO_FRAME_APPROX
        h, w = photo_shape
        # Photo-local fractional stand-in for true atlas UV — see module
        # docstring's "Lesion.centroid_uv" note. Stable within THIS scan
        # (deterministic `lesion_id`, correct zone assignment — resolved
        # separately by pixel lookup, not this fraction); NOT valid for
        # cross-scan `match_lesions` until a real `pixel_to_uv` is supplied.
        uv = (cx / max(w - 1, 1), 1.0 - cy / max(h - 1, 1))
    intensity = (float(np.clip(cand.contrast / contrast_p95, 0.0, 1.0))
                 if contrast_p95 > 1e-9 else 0.0)
    # `subtype` carries the SIZE CLASS, and only on a metric scan.
    #
    # Unlike `brown_spots` and `red_areas` — which grade a normalized [0,1]
    # index and can therefore band a relative scan honestly — a pore class is
    # a MILLIMETRE claim (`PORE_SMALL_MAX_MM` / `PORE_MEDIUM_MAX_MM`,
    # calibrated against device ground truth). A pixel diameter has no honest
    # class, so an uncalibrated scan gets `None` and the viewer renders one
    # undifferentiated layer rather than inventing three.
    #
    # This is the same rule `_zone_size_classes` already applies to the zone
    # aggregate; putting it on the record too means the marks on the face and
    # the rows in the panel cannot disagree about how many "large" pores
    # there are.
    subtype = _size_class(cand.blob.diameter) if is_metric else None
    return lesions.Lesion(
        id=lesions.lesion_id("pore", zid, uv), kind="pore", subtype=subtype, zone=zid,
        centroid_uv=uv, area=cand.blob.area, diameter=cand.blob.diameter, elevation=None,
        intensity=intensity, confidence=float(np.clip(cand.blob.circularity, 0.0, 1.0)),
        uv_space=uv_space,
    )


def _zone_stats(zid: str, cands: list[_PoreCandidate], zone_area_px: int, *,
                 is_metric: bool, px_per_mm: float | None, effective_px_per_mm: float,
                 pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None,
                 photo_shape: tuple[int, int],
                 ) -> tuple[dict[str, Any], list[lesions.Lesion]]:
    count = len(cands)
    entry: dict[str, Any] = {"count": count}

    total_area = sum(c.blob.area for c in cands)   # mm^2 if metric else px^2
    if is_metric:
        zone_area_mm2 = zone_area_px / (float(px_per_mm) ** 2)
        entry["density_per_cm2"] = count / (zone_area_mm2 / 100.0) if zone_area_mm2 > 0 else None
        entry["density_relative"] = None
        pct_area = (total_area / zone_area_mm2 * 100.0) if zone_area_mm2 > 0 else 0.0
    else:
        zone_area_mm2 = None
        entry["density_per_cm2"] = None
        entry["density_relative"] = (count / zone_area_px) * RELATIVE_DENSITY_AREA_UNIT
        pct_area = (total_area / zone_area_px * 100.0) if zone_area_px > 0 else 0.0
    entry["pct_area"] = round(pct_area, 3)

    mean_diameter = 0.0
    if count > 0:
        diam_values = np.array([c.blob.diameter for c in cands], dtype=np.float64)
        mean_diameter = float(diam_values.mean())
        entry["mean_diameter"] = mean_diameter
        entry["p95_diameter"] = float(np.percentile(diam_values, 95.0))
    else:
        entry["mean_diameter"] = None
        entry["p95_diameter"] = None

    if is_metric:
        classes = _zone_size_classes([(c.blob.diameter, c.blob.area) for c in cands])
        for cls_stats in classes.values():
            cls_stats["area_ratio_pct"] = (
                round(cls_stats["area_mm2"] / zone_area_mm2 * 100.0, 3)
                if zone_area_mm2 and zone_area_mm2 > 0 else 0.0)
            cls_stats["area_mm2"] = round(cls_stats["area_mm2"], 4)
        entry["size_classes"] = classes
        # The DENOMINATOR, not just the ratios. A face-level area share is an
        # area-weighted mean of the zone shares, and a reader given only
        # `area_ratio_pct` cannot recombine them without the zone areas —
        # exactly the contract `brown_spots`/`red_areas` emit as `zone_area`.
        entry["zone_area_mm2"] = round(zone_area_mm2, 4)
        large_count = classes["large"]["count"]
        entry["enlarged"] = {
            "count": large_count,
            "pct_of_zone_pores": round(large_count / count * 100.0, 1) if count else 0.0,
        }
    else:
        entry["size_classes"] = None
        entry["zone_area_mm2"] = None
        entry["enlarged"] = None

    diam_ratio = 0.0
    if count > 0:
        expected_max = _mm_to_working_units(PORE_DIAMETER_MAX_MM, is_metric, effective_px_per_mm)
        diam_ratio = mean_diameter / expected_max if expected_max > 0 else 0.0
    burden = pct_area * (1.0 + max(0.0, diam_ratio - 1.0))
    burden_norm = burden / ZONE_PORE_NORM.get(zid, DEFAULT_ZONE_PORE_NORM)
    entry["severity"] = _piecewise_severity(PORE_SEVERITY_BAND, burden_norm)

    contrasts = [c.contrast for c in cands]
    contrast_p95 = float(np.percentile(contrasts, 95.0)) if contrasts else 0.0
    zone_lesions = [
        _build_lesion(zid, c, contrast_p95=contrast_p95, photo_shape=photo_shape,
                      pixel_to_uv=pixel_to_uv, is_metric=is_metric)
        for c in cands
    ]
    return entry, zone_lesions


def pore_size_totals(zones: dict[str, Any], units: str | None) -> dict[str, Any] | None:
    """Face-level small / medium / large: count, area and area share — the
    three numbers the capture devices print under this heading.

    Returns None unless `units == "mm"`. Not a defensive check: a pore size
    class is a MILLIMETRE claim (`PORE_SMALL_MAX_MM` / `PORE_MEDIUM_MAX_MM`,
    calibrated against device ground truth), so on a relative scan there is
    nothing honest to roll up and the panel must show a plain count instead
    of three invented classes. `units == "mixed"` returns None for the
    established reason (`units: "mixed"`): a zone measured in mm and one measured
    against a nominal face cannot be added into a face figure.

    AREA-WEIGHTED, like `lesions.lesion_layer_totals`, not a mean of the
    per-zone percentages — averaging those over-weights a small zone against
    a large one. Written here rather than reusing that primitive because the
    pore block predates it and names its fields differently
    (`size_classes` / `zone_area_mm2` against `by_class` / `zone_area`);
    unifying the two payload shapes is an ANALYSIS_VERSION change, not a
    refactor to smuggle into this one.
    """
    if units != "mm":
        return None
    by_class: dict[str, dict[str, Any]] = {
        cls: {"count": 0, "area_mm2": 0.0} for cls in PORE_SIZE_CLASSES
    }
    measured_mm2 = 0.0
    saw_any = False
    for entry in zones.values():
        if not isinstance(entry, dict):
            continue
        classes = entry.get("size_classes")
        zone_area = entry.get("zone_area_mm2")
        if not classes or not zone_area:
            continue
        saw_any = True
        measured_mm2 += float(zone_area)
        for cls, stats in classes.items():
            if cls not in by_class:      # an engine class this build predates
                by_class[cls] = {"count": 0, "area_mm2": 0.0}
            by_class[cls]["count"] += int(stats.get("count") or 0)
            by_class[cls]["area_mm2"] += float(stats.get("area_mm2") or 0.0)
    if not saw_any:
        return None

    for stats in by_class.values():
        stats["area_mm2"] = round(stats["area_mm2"], 4)
        stats["area_ratio_pct"] = (round(stats["area_mm2"] / measured_mm2 * 100.0, 3)
                                    if measured_mm2 > 0 else 0.0)
    total_count = sum(s["count"] for s in by_class.values())
    total_area = sum(s["area_mm2"] for s in by_class.values())
    return {
        "count": total_count,
        "area": round(total_area, 4),
        "area_pct": round(total_area / measured_mm2 * 100.0, 3) if measured_mm2 > 0 else 0.0,
        "measured_area": round(measured_mm2, 4),
        # Same key the two finding layers use, so ONE panel component reads
        # all three layers' breakdowns without a per-layer special case.
        "by_subtype": {cls: stats["count"] for cls, stats in by_class.items()},
        # The per-class area figures the device prints beside each count,
        # which `by_subtype` alone cannot carry.
        "by_size_class": by_class,
    }


def _absent(reason: str) -> dict[str, Any]:
    return {
        "concern": CONCERN_NAME, "available": False, "source_modes": [MODE_PPL],
        "units": None, "bands_provisional": True, "flags": [],
        "reason_absent": reason, "zones": {}, "global": None, "lesions": [],
        "uv_space": lesions.UV_SPACE_PHOTO_FRAME_APPROX,
    }


def compute_pore_metrics(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    melanin_map: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    emit_mask: bool = False,
) -> dict[str, Any]:
    """Full pore pipeline: per-zone count / density / size / % area /
    severity + face-level `global` + `lesions` (kind='pore') + the standard
    provenance block.

    `mode_images`: one pose's `{mode_id: HxWx3 uint8 RGB}` — needs
    MODE_PPL (3); ABSENT (absence propagates) when missing, never a zero/default.
    MODE_CPL (2) is optional, used only for the brown-spot co-location
    rejection (melanin map, computed via `texturing.chroma` —
    never off natural RGB) when `melanin_map` isn't supplied directly.
    `zone_masks`/`face_mask`: SAME photo-pixel grid as `mode_images`,
    matching `analysis.concerns.compute_zone_metrics`'s own convention.
    `px_per_mm`: this pose's metric scale, or None (non-metric -> `units:
    'relative'`, `density_per_cm2` is None everywhere, `size_classes`/
    `enlarged` are None everywhere — mm only when metric). `pixel_to_uv`: optional
    real photo -> atlas-UV mapping; see module docstring for the documented
    fallback when absent.
    """
    ppl = mode_images.get(MODE_PPL)
    if ppl is None:
        return _absent(f"PPL mode ({MODE_PPL}) not present in export")

    ppl_gray = _gray(ppl)
    if ppl_gray.shape != face_mask.shape:
        raise ValueError(f"PPL image shape {ppl_gray.shape} != face_mask {face_mask.shape}")
    for zid, zmask in zone_masks.items():
        if zmask.shape != face_mask.shape:
            raise ValueError(f"zone '{zid}' mask shape {zmask.shape} != face_mask {face_mask.shape}")

    work_face = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    if not work_face.any():
        return _absent("face mask empty (no pixels to analyse after exclusions)")

    melanin = melanin_map
    used_cpl = melanin is not None
    if melanin is None:
        cpl = mode_images.get(MODE_CPL)
        if cpl is not None:
            melanin, _red = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), work_face)
            used_cpl = True

    candidates, units, effective_px_per_mm = _run_detection(
        ppl_gray, work_face, px_per_mm=px_per_mm, melanin_map=melanin)
    is_metric = units == "mm"

    h, w = ppl_gray.shape
    per_zone: dict[str, list[_PoreCandidate]] = {zid: [] for zid in zone_masks}
    for cand in candidates:
        cx, cy = cand.blob.centroid
        row = min(max(int(round(cy)), 0), h - 1)
        col = min(max(int(round(cx)), 0), w - 1)
        zid = _zone_at(zone_masks, row, col)
        if zid is not None:
            per_zone[zid].append(cand)

    zones_out: dict[str, Any] = {}
    weights: dict[str, int] = {}
    lesions_out: list[lesions.Lesion] = []
    for zid, zmask in zone_masks.items():
        zone_area_px = int((zmask & work_face).sum())
        if zone_area_px == 0:
            continue
        entry, zone_lesions = _zone_stats(
            zid, per_zone[zid], zone_area_px, is_metric=is_metric, px_per_mm=px_per_mm,
            effective_px_per_mm=effective_px_per_mm, pixel_to_uv=pixel_to_uv,
            photo_shape=(h, w),
        )
        zones_out[zid] = entry
        weights[zid] = zone_area_px
        lesions_out.extend(zone_lesions)

    global_sev = None
    if len(zones_out) >= MIN_OK_ZONES_FOR_GLOBAL:
        total_w = sum(weights.values()) or len(weights)
        global_sev = round(
            sum(weights[zid] * zones_out[zid]["severity"] for zid in zones_out) / total_w, 1)

    flags: list[str] = [] if used_cpl else ["no_melanin_rejection"]

    return {
        "concern": CONCERN_NAME,
        "available": True,
        "source_modes": [MODE_PPL] + ([MODE_CPL] if used_cpl else []),
        "units": units,
        "bands_provisional": True,
        "flags": flags,
        "reason_absent": None,
        "zones": zones_out,
        "global": global_sev,
        "lesions": lesions_out,
        "uv_space": lesions.block_uv_space(pixel_to_uv is not None, lesions_out),
        # Out-of-band and OPT-IN: a numpy array cannot survive the JSON round
        # trip this block otherwise takes, so the caller that asks for it is
        # also the caller that must remove it. `analysis/stage.py` pops it in
        # the pose worker and hands it to porphyrin, which is the whole point —
        # without it `compute_porphyrin` re-runs this entire detector to
        # rebuild a mask that was just computed here.
        **({"footprint_mask": _footprint_mask(candidates, ppl_gray.shape,
                                              is_metric, px_per_mm)}
           if emit_mask else {}),
    }
