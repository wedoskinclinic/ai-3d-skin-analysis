# SPDX-License-Identifier: Apache-2.0
"""analysis.wrinkles — vectorised, named, graded wrinkle lines (the
`wrinkles` concern). `analysis/concerns.py` emits a single
per-zone scalar (top-decile ridge response) plus a binary hysteresis
overlay mask; this module is the "target" the wrinkle concern describes: real
polylines, individually named, individually scored, length-weighted into a
concern score. It does not touch `concerns.py`/`severity.py` — everything
here is new, self-contained surface that `analysis/stage.py` wires in.

The 11-step method, and where each step lives below
----------------------------------------------------
 1. grayscale + CLAHE (face-masked)      -> `clahe_face`
 2. multiscale Frangi vesselness         -> `multiscale_ridge_response`
 3. hysteresis threshold                 -> `hysteresis_mask`
 4. skeletonise + prune spurs < 1.5mm    -> `skeletonize`, `prune_spurs`
 5. trace polylines, split at junctions,
    fit smoothed cubic                   -> `trace_polylines`, `fit_smooth_path`
 6. per-line depth from MESH GEOMETRY    -> `valley_depth_at_points`, `line_depths`
 7. per-line length/width/orientation    -> `path_length_uv`, `line_width_fwhm`,
                                             `path_orientation_deg`
 8. anatomical naming by zone+orientation -> `classify_name`
 9. per-line severity                    -> `to_line_severity`
10. length-weighted concern score        -> `concern_score`, `zone_aggregates`
11. static vs dynamic                    -> `classify_static_dynamic`

`detect_lines` is the one orchestrating entry point that runs steps 1-10
end to end over a single capture. Step 11 is deliberately a SEPARATE call
over two independently-detected line sets (see `classify_static_dynamic`'s
own docstring) — same division of responsibility `analysis.lesions.
match_lesions` already established for cross-scan identity: this module
does no registration of its own, it only compares already-registered
geometry the caller hands it.

Coordinate space: "the CPL atlas"
----------------------------------
`concerns.py`'s own docstring uses "atlas" loosely to mean a per-pose PHOTO
image (its `mode_images` are raw device captures, still in photo space).
THIS module's concern definition is explicit and consistent about "the CPL
atlas" specifically (step 1) — and for good reason: depth (step 6) MUST
come from mesh geometry, never shading, and the only way to fuse a 2D
ridge-line with a 3D mesh cleanly is for both to already live in the SAME
coordinate system. So `detect_lines` (and every function below it) expects
its 2D source to be a true UV-space bake of the CPL layer — one HxW grid
where `u = col/(W-1)`, `v = 1 - row/(H-1)` (the EXACT convention
`texturing.zones.bake_template_masks` and `analysis.lesions.assign_zone`
already use — "UV v=0 is atlas bottom; raster row 0 is top"), not a raw
per-pose photo. This is also the direction this codebase's own texturing
work is already heading (photo-projective texturing bakes photo content
into the UV atlas — see `texturing/photoproject.py`), so this module is
choosing the coordinate space the rest of the pipeline is converging on,
not inventing a new one. `zone_masks` and (when supplied) `face_mask` share
that SAME atlas grid, so `analysis.lesions.assign_zone` — built for exactly
this "UV point -> zone id" lookup — drops in with zero translation.

Ground rules this module answers to (the concern definition's ground rules)
------------------------------------------------------------------------
* **Depth from geometry, never shading** (the wrinkle concern's "CRITICAL"). Enforced
  structurally, not just by convention: `valley_depth_at_points`'s
  signature takes vertex positions only — no image/intensity argument
  exists for it to accidentally lean on.
* **mm only when metric** (ground rule 4). `length`/`width` use the SAME
  UV-distance-per-mm contract `analysis.lesions.match_lesions` already
  established for its own gate (parameter literally named `px_per_mm`
  despite living in UV space — see that module's docstring for why; kept
  identical here rather than renamed, for a single mental model across
  both modules) — `lesions.RELATIVE_UV_PER_MM` supplies the same "relative
  equivalent" escape hatch when no real scale exists. `depth_mean`/
  `depth_max` use the mesh's OWN `factor_mm_per_unit` (the exact key
  `texturing/scale.py::estimate_scale` returns) — a SEPARATE unit
  contract, because a mesh's native units and a UV atlas's nominal-mm
  approximation are unrelated quantities; never mixed.
* **Determinism** (ground rule 7). No stochastic step anywhere in this
  pipeline (Frangi/hysteresis/thinning/tracing/Catmull-Rom/nearest-
  neighbour/PCA are all deterministic given deterministic input) — no
  seed parameter exists because none is needed; `test_wrinkles.py` proves
  this by running the full pipeline twice and diffing output.
* **bands_provisional: true** (ground rule 5). This module's
  severity bands (`DEPTH_MM_*`, `RESPONSE_*`) are order-of-magnitude
  estimates with no golden set behind them yet — same posture
  `severity.py`'s own docstring already takes for its zone-level
  pores/wrinkles anchors. `WrinkleLine.bands_provisional` is always True.
* **Absence propagates, but that gate is the CALLER's job.** This module
  never decides "CPL is missing, therefore absent" — it simply is not
  called in that case (mirrors `concerns.compute_zone_metrics`'s own
  contract: a missing primary+fallback mode means the caller never invokes
  this stage at all). Zero DETECTED lines on a capture that DID run is a
  genuine "measured clean" result, not an absence — `concern_score` and
  `zone_aggregates` report the mildest score (1.0) for that case, not None.

Why this is NOT built on `concerns.py`'s existing wrinkle response
--------------------------------------------------------------------
`concerns._ridge_response` (single clipped Hessian eigenvalue, no scale
normalisation, no ratio term) is exactly right for a coarse zone-level
scalar and wrong for this module's job: it cannot tell an elongated ridge
(wrinkle) from a round dark blob (pore) at the SAME darkness, because it
never looks at the RATIO between the two curvature directions. A genuine,
vectorised, individually-named line needs that discrimination, so this
module implements real 2D Frangi vesselness (Frangi et al. 1998) —
Lindeberg-normalised multiscale Hessian eigenvalues plus the blob-
suppression ratio term — reusing `concerns.py`'s own established DARK-
RIDGE sign convention (see `_eigvals_2x2`'s docstring) for consistency,
but not its private functions (this module deliberately never imports
another module's private helpers, and the precedent for that exact
posture is `analysis.lesions`'s own repeated "re-derived here rather than
imported" notes about `concerns._face_width_px`).

No skimage in the CPU core (`pyproject.toml`'s core dependencies are
numpy/cv2/scipy, not scikit-image, and
`cv2.ximgproc` — which does ship a thinning op — needs opencv-contrib, not
the `opencv-python-headless` this repo pins), so `skeletonize` is a
from-scratch, numpy-vectorised port of the published Zhang-Suen (1984)
algorithm rather than a library call.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Callable

import cv2
import numpy as np

from ai3dskin.analysis import lesions
from ai3dskin.analysis import register
from ai3dskin.analysis.concerns import (
    WRINKLE_HYSTERESIS_HI_PERCENTILE,
    WRINKLE_HYSTERESIS_LO_PERCENTILE,
    WRINKLE_HYSTERESIS_MAX_ITERS,
)
from ai3dskin.texturing.zones import ZONES

# ── tuning constants ────────────────────────────────────────────────────
# All provisional (no golden set yet — same status as severity.py's own raw
# band anchors, and analysis.lesions's own ROBUST_FLOOR_K etc.): reasonable,
# documented starting points, expected to move.

MIN_SIGMA_PX = 0.6   # floor so an extreme scale combo never collapses the
                       # Gaussian blur to near-nothing — same rationale as
                       # analysis.lesions.MIN_SIGMA_PX
WRINKLE_REF_FACE_WIDTH_PX = 4096.0   # the concern definition's reference resolution
WRINKLE_REF_SIGMAS_PX = (1.0, 2.0, 3.0)   # "sigma in {1,2,3} px at 4096^2"

#: The widths, in MILLIMETRES, of the grooves this detector is supposed to
#: find — the physical definition the sigmas should have been derived from
#: all along.
#:
#: The `WRINKLE_REF_*` pair above scales the reference sigmas by the face's
#: measured pixel width against a constant its own comment calls a
#: "reference RESOLUTION". Measured on a real 4096 atlas (face spanning
#: 2261px, ~15.1 px/mm) that yields sigmas of (0.6, 1.1, 1.66) px — which
#: respond to features 0.08-0.22 mm wide. That is the width of PORES and
#: skin micro-texture, not wrinkles: a fine crow's foot is ~0.3 mm and a
#: nasolabial fold ~2 mm, needing sigmas of ~2.3 and ~15 px respectively.
#: The detector was therefore off by 4-10x and had never actually been
#: looking at wrinkles — the direct cause of thousands of 1-6 mm "lines" of
#: traced pore noise.
#:
#: `sigmas_for_widths_mm` converts these to px against a real px_per_mm, so
#: scale is stated physically instead of being inferred from image size.
WRINKLE_WIDTH_RANGE_MM = (0.3, 1.2)


def sigmas_for_widths_mm(px_per_mm: float,
                          widths_mm: Sequence[float] | None = None,
                          count: int = 3) -> tuple[float, ...]:
    """Frangi sigmas (px) for grooves of the given widths in MILLIMETRES.

    A Gaussian second-derivative responds most strongly to a groove roughly
    twice its sigma wide, so sigma ~= width/2. Floored at 1.0 px because a
    sub-pixel sigma cannot represent a ridge at all (see `MIN_SIGMA_PX`'s
    own note, and the measured (0.6, 0.6, 0.6) collapse this replaces).
    """
    lo, hi = (widths_mm if widths_mm is not None else WRINKLE_WIDTH_RANGE_MM)[:2]
    steps = np.linspace(float(lo), float(hi), max(2, int(count)))
    return tuple(float(max(1.0, w * float(px_per_mm) / 2.0)) for w in steps)
FRANGI_BETA = 0.5      # standard Frangi (1998) blob-suppression sensitivity
FRANGI_C_FLOOR = 1e-6  # guards the structureness term's denominator on a
                         # near-featureless (all-flat) input

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_DIVISOR = 32.0   # tile grid ~= atlas_width / this, so tile size
                              # scales with resolution the same way
                              # concerns.TEXTURE_WINDOW_DIVISOR does
CLAHE_MIN_TILES = 2

ZHANG_SUEN_MAX_ITERS = 200   # generous ceiling — real convergence is a
                               # handful of passes; the algorithm is
                               # provably monotonic (foreground count never
                               # increases), so this only guards a
                               # pathological non-terminating input

SPUR_PRUNE_MM = 1.5   # step 4: "prune spurs shorter than 1.5mm"
SPUR_PRUNE_MAX_ITERS = 20   # pruning one spur can expose a new one at the
                              # junction it used to hang off (see
                              # `prune_spurs`'s docstring) — bounded for the
                              # same reason concerns._hysteresis bounds its
                              # own flood-fill growth

#: Catmull-Rom control-point spacing in MILLIMETRES — how far apart a real
#: wrinkle is allowed to change direction.
#:
#: The px constant below is a fallback for callers with no scale. It cannot be
#: the main rule: 8 px is a control point every 0.53 mm at the 4096 detect
#: resolution, which reproduces every pixel wiggle instead of smoothing it.
#: The result was visible and ugly — traced paths came out as zigzags, and a
#: wide glow tube built on a zigzag self-intersects into a spiky tangle, which
#: is exactly how the crow's feet rendered. Smoothing at a physical scale
#: fixes the geometry and the render together.
WRINKLE_CONTROL_SPACING_MM = 2.5

CONTROL_SPACING_PX = 8.0     # ~1 Catmull-Rom control point per this many
                               # raw traced px — enough to follow real
                               # curvature, coarse enough to smooth past
                               # 1px skeletonisation stair-stepping
MIN_CONTROL_POINTS = 4
BEZIER_SAMPLES_PER_SEGMENT = 12
PATH_SAMPLE_SPACING_PX = 3.0   # final dense resample spacing — "crisp
                                 # strokes at any zoom"
MIN_PATH_SAMPLES = 8

FWHM_PROBE_HALF_LEN_PX = 6.0
FWHM_PROBE_SAMPLES = 13

ORIENTATION_HORIZONTAL_MAX_DEG = 30.0
ORIENTATION_VERTICAL_MIN_DEG = 60.0

DEPTH_MIN_NEIGHBORS = 6   # fewer local-surface samples than this and the
                            # PCA reference plane isn't trustworthy —
                            # depth is left undeterminable (nan), never
                            # fabricated from a near-empty neighbourhood

MIN_SEVERITY = 1.0
MAX_SEVERITY = 5.0

# Depth (mm) -> severity anchors. Provisional (ground rule 5 / the concern's
# own "bands_provisional: true" — no golden set exists yet, same posture
# severity.py's docstring already takes for ITS pores/wrinkles anchors).
# Order-of-magnitude only: a barely-visible fine line sits well under
# 0.05mm, an established deep fold upward of ~0.3-0.4mm; anchors space the
# 1-5 ramp across that range.
DEPTH_MM_MILD = 0.04
DEPTH_MM_MODERATE = 0.10
DEPTH_MM_NOTABLE = 0.18
DEPTH_MM_SEVERE = 0.28
DEPTH_MM_MAX = 0.45

# Normalised ridge-response (0..1 — see `normalise_response`) -> severity
# anchors, for the RELATIVE (non-metric, or mesh-unavailable) path — step
# 9's explicit "depth (metric) or normalised response (relative)"
# dichotomy.
RESPONSE_MILD = 0.15
RESPONSE_MODERATE = 0.35
RESPONSE_NOTABLE = 0.55
RESPONSE_SEVERE = 0.75
RESPONSE_MAX = 1.00

WRINKLE_LINE_DEPTH_BAND: list[tuple[float, float]] = [
    (DEPTH_MM_MILD, 1.0), (DEPTH_MM_MODERATE, 2.0), (DEPTH_MM_NOTABLE, 3.0),
    (DEPTH_MM_SEVERE, 4.0), (DEPTH_MM_MAX, 5.0),
]
WRINKLE_LINE_RESPONSE_BAND: list[tuple[float, float]] = [
    (RESPONSE_MILD, 1.0), (RESPONSE_MODERATE, 2.0), (RESPONSE_NOTABLE, 3.0),
    (RESPONSE_SEVERE, 4.0), (RESPONSE_MAX, 5.0),
]
# Public names (same list OBJECTS as the private aliases below, which the
# rest of this module keeps using): `analysis.severity` registers these in
# its `BANDS` registry so `recalibrate_band` can retarget the band this
# module ACTUALLY scores lines against. A golden-set calibration must not
# have to reach into another module's underscore-private name — and
# `severity.BANDS["wrinkles"]` is a different table entirely (the legacy
# scalar zone-mean path), so without these it could not reach this one at
# all.
_DEPTH_BAND = WRINKLE_LINE_DEPTH_BAND
_RESPONSE_BAND = WRINKLE_LINE_RESPONSE_BAND
for _band in (_DEPTH_BAND, _RESPONSE_BAND):
    _t = [x for x, _ in _band]
    assert _t == sorted(_t) and len(set(_t)) == len(_t), \
        "severity band thresholds must be strictly increasing"


# ── the shared record ───────────────────────────────────────────────────


@dataclass(frozen=True)
class WrinkleLine:
    """One traced, named, graded wrinkle — the concern's output record. Every
    numeric field is a plain Python float (never numpy scalar) so this
    dataclass round-trips through `json.dumps` with no adapter, matching
    `analysis.lesions.Lesion`'s own convention.
    """

    id: str
    name: str            # EN display name, e.g. "Glabellar lines (\"11 lines\")"
    name_vi: str           # VI display name
    slug: str                # stable machine key, e.g. "glabellar"
    zone: str                 # texturing.zones zone id (majority vote along the path)
    path_uv: tuple[tuple[float, float], ...]   # smoothed, resampled UV polyline
    length: float               # output field `length`
    length_units: str             # 'mm' | 'relative'
    width: float | None
    width_units: str | None
    orientation_deg: float          # 0 (horizontal) .. 90 (vertical), undirected
    depth_mean: float | None          # `depth_mean`; None iff mesh geometry unavailable
    depth_max: float | None             # `depth_max`
    depth_units: str | None               # 'mm' | 'relative' | None
    severity: float                         # `severity`, 1.0..5.0
    severity_source: str                      # 'depth' | 'response' — which signal drove it
    confidence: float                           # 0..1, detection-strength proxy
    dynamic: bool = False                          # step 11 — set by `classify_static_dynamic`
    bands_provisional: bool = True                   # ground rule 5 — always True (no golden set yet)
    #: Which detector pass traced it: "wrinkle" — the coarse
    #: 0.3–1.2 mm grooves every score is built from; "fine" — the 0.1–0.35 mm
    #: lines a zoomed photo shows by the hundred (crepe, early crow's feet).
    #: Fine lines are DRAWN and COUNTED, never scored: `zone_aggregates` and
    #: the concern score read the "wrinkle" tier only. Trailing and
    #: defaulted so every older analysis and constructor reads as coarse.
    tier: str = "wrinkle"


def line_id(zone: str, path_uv: Sequence[tuple[float, float]]) -> str:
    """Deterministic, stable-within-a-scan id — same rationale as
    `analysis.lesions.lesion_id` (a pure function of the line's own
    geometry, not a counter/uuid, so re-running the SAME deterministic
    pipeline over the SAME scan reproduces the SAME ids). Uses BOTH
    endpoints, not just a midpoint: two different lines that happen to
    share a midpoint but differ in extent must not collide.
    """
    u0, v0 = path_uv[0]
    u1, v1 = path_uv[-1]
    digest = hashlib.sha1(
        f"wrinkle:{zone}:{u0:.5f}:{v0:.5f}:{u1:.5f}:{v1:.5f}".encode()
    ).hexdigest()
    return f"wrinkle_{digest[:12]}"


# ── step 1: grayscale + CLAHE ───────────────────────────────────────────


def to_gray_u8(atlas: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> HxW uint8 luma; HxW input passes through
    unchanged (a convenience for synthetic single-channel test arrays) —
    same convenience `concerns._gray` offers, reimplemented here since that
    helper is private to another module and is not imported from here."""
    arr = np.asarray(atlas)
    if arr.ndim == 2:
        return np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    raise ValueError(f"expected an HxW or HxWx3 RGB atlas, got shape {arr.shape}")


def clahe_face(atlas: np.ndarray, face_mask: np.ndarray) -> np.ndarray:
    """Step 1: grayscale + CLAHE, restricted to the face ("CLAHE
    within the face mask only"). Pixels outside `face_mask` are filled with
    the mask's own median before CLAHE — same fill-then-process treatment
    `analysis.lesions.local_background` uses at its mask boundary — so a
    bright/dark background can never skew the local histogram equalisation
    near the face edge; every caller downstream only ever aggregates within
    `face_mask` again, so leftover CLAHE artefacts outside it are inert.
    Returns float64 (matching every other gray array in this pipeline).
    """
    gray = to_gray_u8(atlas)
    if not face_mask.any():
        return gray.astype(np.float64)
    fill = int(np.median(gray[face_mask]))
    filled = np.where(face_mask, gray, fill).astype(np.uint8)
    tiles = max(CLAHE_MIN_TILES, int(round(gray.shape[1] / CLAHE_TILE_DIVISOR)))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=(tiles, tiles))
    return clahe.apply(filled).astype(np.float64)


# ── step 2: multiscale Frangi vesselness ────────────────────────────────


def _face_width_px(face_mask: np.ndarray) -> float:
    """Re-derived, not imported — `concerns._face_width_px` is private to
    another module and this one does not reach into it (same posture
    `analysis.lesions._mask_span_px`'s own docstring documents for the
    identical situation)."""
    cols = np.where(face_mask.any(axis=0))[0]
    if cols.size == 0:
        return float(face_mask.shape[1])
    return float(cols.max() - cols.min() + 1)


def _scaled_sigmas(face_width_px: float) -> tuple[float, ...]:
    factor = face_width_px / WRINKLE_REF_FACE_WIDTH_PX
    return tuple(max(MIN_SIGMA_PX, s * factor) for s in WRINKLE_REF_SIGMAS_PX)


def _hessian(gray: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    ixx = cv2.Sobel(blurred, cv2.CV_64F, 2, 0, ksize=3)
    iyy = cv2.Sobel(blurred, cv2.CV_64F, 0, 2, ksize=3)
    ixy = cv2.Sobel(blurred, cv2.CV_64F, 1, 1, ksize=3)
    # Lindeberg (1998) scale-normalisation: multiply by sigma^2 so response
    # magnitude is comparable across different sigma (the same reasoning
    # `analysis.lesions._log_response` already documents for its own
    # multiscale LoG stack). Without this, a MORE blurred scale always has
    # smaller raw curvature, so "max across scales" would always pick the
    # smallest sigma regardless of which one actually matches the wrinkle's
    # width — the one place this module deliberately diverges from
    # `concerns._ridge_response`'s simpler, unnormalised, single-purpose
    # zone-level scalar (see module docstring).
    #
    # Scaled IN PLACE, and `blurred` dropped before returning. At the atlas
    # size this runs on (WRINKLE_DETECT_ATLAS_SIZE, 4096) every one of these
    # is a 134MB float64 array, so `ixx * norm` returning a fourth copy while
    # the unscaled three are still live cost ~940MB in this function alone.
    # `*=` on a float64 array by a Python float is bitwise identical to `*`.
    norm = sigma ** 2
    del blurred
    ixx *= norm
    iyy *= norm
    ixy *= norm
    return ixx, iyy, ixy


def _eigvals_2x2(ixx: np.ndarray, iyy: np.ndarray, ixy: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """(lam_minor, lam_main): algebraically smaller/larger eigenvalues of
    the 2x2 Hessian. `lam_main` (larger) is the TRANSVERSE curvature of a
    dark groove — `concerns.py`'s own established sign convention (see
    that module's docstring for the full derivation: a dark groove is
    concave-up across its width, so transverse curvature is large and
    POSITIVE) — reused here for consistency across the codebase, not
    re-derived from scratch."""
    # Written as in-place accumulation rather than one expression per line.
    # The arithmetic is unchanged and bitwise identical — `/2.0` and `*0.5`
    # agree exactly on binary floats, `x ** 2` on a float64 array is already
    # a square, and `a - b` does not depend on where the result lands. What
    # changes is the temporaries: at 4096x4096 float64 the expression form
    # allocated `trace`, `ixx*iyy`, `ixy*ixy`, `det`, `trace/2` TWICE, its
    # square, the subtraction, the clip and the sqrt — about 1.6GB of
    # intermediates for two arrays of output.
    half = ixx + iyy
    half *= 0.5                      # trace / 2

    det = ixx * iyy
    sq = ixy * ixy
    det -= sq
    del sq

    disc = half * half               # (trace / 2) ** 2
    disc -= det
    del det
    np.clip(disc, 0.0, None, out=disc)
    np.sqrt(disc, out=disc)

    lam_minor = half - disc
    half += disc                     # half is now lam_main
    return lam_minor, half


def _frangi_response(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Vesselness (Frangi et al. 1998, adapted to 2D dark ridges) at one
    scale. `concerns._ridge_response` stops at a clipped Hessian
    eigenvalue — fine for a coarse zone-level scalar, but a vectorised
    per-LINE pipeline needs genuine ridge-vs-blob selectivity: a pore and a
    wrinkle can be equally dark, but a pore is round (both transverse
    curvatures large) while a wrinkle is elongated (one curvature large,
    the other near zero). `rb` below is exactly that discriminator.
    """
    ixx, iyy, ixy = _hessian(gray, sigma)
    lam_minor, lam_main = _eigvals_2x2(ixx, iyy, ixy)
    # Dead from here, and 402MB of them at the atlas size. Without this they
    # stay live to the end of the function, on top of everything below.
    del ixx, iyy, ixy

    ridge = lam_main > 0   # dark-ridge candidates only — concerns.py's own
                             # "clip at zero" scope; a bright ridge or flat
                             # skin never contributes

    # Same arithmetic as the expression form this replaces, accumulated in
    # place. `where=ridge` writes only the ridge pixels and leaves the rest at
    # the zeros it starts from, which is what the outer `np.where` produced
    # before; off-ridge values are masked out at the end either way.
    rb = np.zeros_like(lam_minor)
    np.divide(lam_minor, lam_main, out=rb, where=ridge)

    s = lam_main * lam_main
    sq = lam_minor * lam_minor
    s += sq
    del sq, lam_minor
    np.sqrt(s, out=s)

    # `s[ridge].max()` built a copy of every ridge pixel; `where=` reads them
    # in place for the same value.
    c = (max(float(s.max(where=ridge, initial=0.0)) * 0.5, FRANGI_C_FLOOR)
         if ridge.any() else FRANGI_C_FLOOR)

    rb *= rb                                  # rb ** 2
    rb /= -(2.0 * FRANGI_BETA ** 2)
    np.exp(rb, out=rb)                        # exp(-(rb**2) / (2 beta**2))

    s *= s                                    # s ** 2
    s /= -(2.0 * c ** 2)
    np.exp(s, out=s)
    np.subtract(1.0, s, out=s)                # 1 - exp(-(s**2) / (2 c**2))

    rb *= s                                   # the vesselness product
    del s, lam_main
    rb[~ridge] = 0.0
    return rb


#: Absolute ridge strength (grey levels) a groove must reach to count as a
#: wrinkle at all. Calibrated on a real scan where the forehead is visibly
#: SMOOTH; below this the same region reports lines made of pore texture.
ABSOLUTE_RIDGE_THRESHOLD = 40.0

#: Default `min_skin_ratio` for `detect_lines` — a line lying on less than
#: this share of the face's median brightness is hair, not a groove.
MIN_LINE_SKIN_RATIO = 0.45


def absolute_ridge_response(gray: np.ndarray, face_mask: np.ndarray,
                             sigmas_px: Sequence[float]) -> np.ndarray:
    """Ridge strength in GREY LEVELS — an absolute measure, so featureless
    skin genuinely scores near zero and a region with no wrinkles can return
    no lines.

    `multiscale_ridge_response` cannot do this, by construction: its Frangi
    structureness term normalises against `s.max()` of the image itself
    (`_frangi_response`), and `hysteresis_mask` then thresholds at
    PERCENTILES of that response. Both are relative, so whatever the
    strongest feature in a region happens to be — a pore, on smooth skin —
    scores near 1.0 and a fixed fraction of every region always survives.
    That double self-normalisation is why the detector could never report a
    clean forehead as clean.

    Keeps Frangi's genuinely useful half — the elongation ratio that
    separates a line from a blob — and drops only the self-normalisation,
    returning scale-normalised transverse curvature (Lindeberg sigma^2, as
    `_hessian` already applies) weighted by that ratio.
    """
    m = np.asarray(face_mask, dtype=bool)
    g = np.asarray(gray, dtype=np.float64)
    if m.any():
        g = np.where(m, g, float(np.median(g[m])))
    best = np.zeros_like(g)
    for sigma in sigmas_px:
        ixx, iyy, ixy = _hessian(g, float(sigma))
        lam_minor, lam_main = _eigvals_2x2(ixx, iyy, ixy)
        ridge = lam_main > 0
        rb = np.where(ridge, lam_minor / np.where(ridge, lam_main, 1.0), 0.0)
        elong = np.exp(-(rb ** 2) / (2.0 * FRANGI_BETA ** 2))
        best = np.maximum(best, np.where(ridge, lam_main * elong, 0.0))
    return np.where(m, best, 0.0)


def multiscale_ridge_response(gray: np.ndarray, *, face_mask: np.ndarray | None = None,
                               sigmas_px: Sequence[float] | None = None) -> np.ndarray:
    """Step 2: max Frangi vesselness across scales. `sigmas_px` overrides
    the auto-scaled default, which scales `WRINKLE_REF_SIGMAS_PX`
    from the concern definition's 4096px reference against the mask's measured face
    width (same pattern `concerns.py`'s `PORES_NORM_IPD_PX` scaling uses).
    Tests pass small literal sigmas directly — a synthetic test canvas is
    nowhere near 4096px wide, so the auto-scaled default would floor every
    scale to the same `MIN_SIGMA_PX` and defeat the point of "multiscale".
    """
    if sigmas_px is None:
        width = _face_width_px(face_mask) if face_mask is not None else float(gray.shape[1])
        sigmas_px = _scaled_sigmas(width)
    responses = [_frangi_response(gray, float(s)) for s in sigmas_px]
    return np.maximum.reduce(responses)


# ── step 3: hysteresis ──────────────────────────────────────────────────


def hysteresis_mask(response: np.ndarray, valid: np.ndarray, *,
                     lo_pct: float = WRINKLE_HYSTERESIS_LO_PERCENTILE,
                     hi_pct: float = WRINKLE_HYSTERESIS_HI_PERCENTILE,
                     max_iters: int = WRINKLE_HYSTERESIS_MAX_ITERS) -> np.ndarray:
    """Step 3. Same flood-fill hysteresis `concerns._hysteresis` implements
    (reimplemented — that one is private to a module this one does not
    import from) at the SAME percentile thresholds ("hysteresis
    threshold at the existing WRINKLE_HYSTERESIS_* percentiles" — the
    module-level PUBLIC constants themselves, imported directly above, not
    the private function).

    `& (response > 0)` on both bands guards a degenerate case percentile
    thresholding alone does not: `multiscale_ridge_response` is clipped to
    >=0 everywhere (dark-ridge candidates only), so on a region where the
    genuine ridge signal covers a small enough fraction of `valid` — a
    truly pristine, texture-free zone, or a sparse synthetic test scene —
    BOTH percentiles can land exactly on that shared floor of 0.0. Without
    this guard `response >= 0.0` is then true EVERYWHERE (since the
    response can never go negative), and hysteresis would mark the ENTIRE
    region "detected" instead of correctly finding nothing — the opposite
    of what a flood-fill threshold is for. On real photographic texture,
    response is essentially never exactly 0.0, so this is a no-op there.
    """
    if not valid.any():
        return np.zeros_like(valid, dtype=bool)
    vals = response[valid]
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    weak = valid & (response >= lo) & (response > 0)
    strong = valid & (response >= hi) & (response > 0)
    result = strong.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max_iters):
        grown = cv2.dilate(result.astype(np.uint8), kernel).astype(bool) & weak
        newly = grown & ~result
        if not newly.any():
            break
        result |= grown
    return result


# ── step 3b: orientation-aware gap closing ──────────────────────────────


def _line_kernel(orientation_deg: float, length_px: float) -> np.ndarray:
    """An odd-sized square kernel with a single 1-px line through its centre
    at `orientation_deg`, in this module's own angle convention (0 =
    horizontal, i.e. constant row / changing column; 90 = vertical) — the
    same convention `path_orientation_deg` reports and `_orientation_bucket`
    buckets, so a caller can pass a region's expected orientation straight
    through without translating between two angle systems.
    """
    size = max(3, int(round(length_px)) | 1)      # force odd so there is a centre
    k = np.zeros((size, size), np.uint8)
    half = size // 2
    theta = math.radians(float(orientation_deg))
    dr, dc = math.sin(theta), math.cos(theta)
    r0 = int(round(half - dr * half)); c0 = int(round(half - dc * half))
    r1 = int(round(half + dr * half)); c1 = int(round(half + dc * half))
    cv2.line(k, (c0, r0), (c1, r1), 1, 1)         # cv2 takes (x=col, y=row)
    k[half, half] = 1                              # a degenerate length still closes nothing
    return k


def close_gaps_oriented(mask: np.ndarray, *, orientation_deg: float,
                         length_px: float) -> np.ndarray:
    """Bridge the small breaks that split ONE wrinkle into several, using a
    morphological closing along the region's EXPECTED direction.

    Why oriented rather than a plain disc: a disc closes every gap equally,
    which welds neighbouring noise speckles into new fake ridges just as
    readily as it repairs a real line. A line-shaped element pointed along
    the anatomy only bridges collinear breaks — so a broken forehead wrinkle
    is rejoined while off-axis pore/texture noise beside it is left alone.
    One operation that helps recall of real lines and precision against
    noise at the same time.

    Measured motivation (real scan, forehead): the hysteresis skeleton
    already contained continuous ridge structures spanning 62mm and 35mm,
    but tracing returned nothing longer than 6.5mm — the long wrinkles were
    being found and then destroyed. See `link_collinear_paths` for the other
    half of the repair.
    """
    if length_px <= 1.0:
        return np.asarray(mask, dtype=bool)
    k = _line_kernel(orientation_deg, length_px)
    closed = cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_CLOSE, k)
    return closed.astype(bool)


# ── step 4a: skeletonise (Zhang-Suen) ───────────────────────────────────


def _zhang_suen_subiter(img: np.ndarray, *, first_pass: bool) -> np.ndarray:
    p = np.pad(img, 1, mode="constant", constant_values=False).astype(np.int8)
    p2 = p[:-2, 1:-1]    # N
    p3 = p[:-2, 2:]      # NE
    p4 = p[1:-1, 2:]     # E
    p5 = p[2:, 2:]       # SE
    p6 = p[2:, 1:-1]     # S
    p7 = p[2:, :-2]      # SW
    p8 = p[1:-1, :-2]    # W
    p9 = p[:-2, :-2]     # NW

    b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
    seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
    a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int8) for i in range(8))

    cond_b = (b >= 2) & (b <= 6)
    cond_a = a == 1
    if first_pass:
        cond_c = (p2 * p4 * p6) == 0
        cond_d = (p4 * p6 * p8) == 0
    else:
        cond_c = (p2 * p4 * p8) == 0
        cond_d = (p2 * p6 * p8) == 0

    return img & cond_b & cond_a & cond_c & cond_d


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Step 4a: Zhang-Suen (1984) thinning, vectorised over shifted padded
    views rather than a per-pixel Python loop — a direct textbook port
    would be minutes on a real 4096^2 mask. See module docstring for why
    this is a from-scratch implementation (no skimage, and `cv2.ximgproc`
    needs opencv-contrib, not the `opencv-python-headless` this repo pins).
    """
    img = np.asarray(mask, dtype=bool).copy()
    for _ in range(ZHANG_SUEN_MAX_ITERS):
        removed1 = _zhang_suen_subiter(img, first_pass=True)
        img &= ~removed1
        removed2 = _zhang_suen_subiter(img, first_pass=False)
        img &= ~removed2
        if not removed1.any() and not removed2.any():
            break
    return img


# ── skeleton graph primitives (shared by pruning + tracing) ────────────

_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
)


def _skeleton_neighbors(skel: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """{pixel: [8-connected skeleton neighbours]}, built by iterating
    `np.argwhere`'s own deterministic row-major scan order (not a bare
    `set`'s iteration order, which — while technically deterministic for
    integer tuples across repeated runs — is not an obviously stable
    ordering to reason about). Every downstream consumer that needs a
    reproducible traversal order (ground rule 7: determinism) relies on
    THIS dict's insertion order, not on set internals.
    """
    coords = [tuple(int(x) for x in p) for p in np.argwhere(skel)]
    pts = set(coords)   # O(1) membership only — never iterated for order
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in coords:
        adj[(r, c)] = [(r + dr, c + dc) for dr, dc in _NEIGHBOR_OFFSETS
                        if (r + dr, c + dc) in pts]
    return adj


def _walk_from(start: tuple[int, int], first: tuple[int, int],
               adj: dict[tuple[int, int], list[tuple[int, int]]],
               degree: dict[tuple[int, int], int]) -> list[tuple[int, int]]:
    """Ordered pixel path starting at `start`, taking `first` as the first
    step, continuing through degree-2 pass-through pixels until reaching a
    non-degree-2 pixel (endpoint or junction) or, for a closed loop, back
    to `start` itself. Shared by `prune_spurs` (starts from a degree-1
    endpoint) and `trace_polylines` (starts from any anchor's edge)."""
    path = [start, first]
    prev, cur = start, first
    while degree.get(cur) == 2 and cur != start:
        nxts = [n for n in adj[cur] if n != prev]
        if not nxts:
            break
        nxt = nxts[0]
        path.append(nxt)
        prev, cur = cur, nxt
        if nxt == start:
            break
    return path


def _chain_length(path: Sequence[tuple[int, int]]) -> float:
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        total += math.hypot(r1 - r0, c1 - c0)
    return total


# ── step 4b: prune spurs ────────────────────────────────────────────────


def prune_spurs(skeleton: np.ndarray, *, min_length_px: float) -> np.ndarray:
    """Step 4b ("prune spurs shorter than 1.5mm"). Removes a branch
    that dead-ends at a free endpoint (degree 1) while its OTHER end is a
    junction (degree >= 3) and its walked length is under `min_length_px`
    — the textbook definition of a spur: a small offshoot of a LARGER
    structure. A standalone short segment (both ends are endpoints, no
    junction at all) is deliberately NOT touched here — that is a
    different topological case, filtered later by the same length floor
    when polylines are assembled (see `detect_lines`), not by this
    function. A short BRIDGE directly between two junctions is also
    untouched — out of scope for "spur" by the step's own wording.

    Iterates to a fixed point: removing one spur can turn its junction
    into a lower-degree pixel that exposes a NEW, now-shorter dead end one
    level in (e.g. a 3-way junction with two short branches trimmed
    becomes a plain pass-through, potentially exposing what used to be an
    interior segment as a fresh endpoint) — bounded by
    `SPUR_PRUNE_MAX_ITERS` for the same reason `concerns._hysteresis`
    bounds its own flood-fill growth.
    """
    skel = np.asarray(skeleton, dtype=bool).copy()
    for _ in range(SPUR_PRUNE_MAX_ITERS):
        adj = _skeleton_neighbors(skel)
        degree = {p: len(n) for p, n in adj.items()}
        endpoints = [p for p, d in degree.items() if d == 1]

        to_remove: set[tuple[int, int]] = set()
        for ep in endpoints:
            if ep in to_remove:
                continue
            nbrs = adj[ep]
            if not nbrs:
                continue
            path = _walk_from(ep, nbrs[0], adj, degree)
            far = path[-1]
            if degree.get(far, 0) >= 3 and _chain_length(path) < min_length_px:
                to_remove.update(path[:-1])   # keep the junction pixel itself
        if not to_remove:
            break
        for p in to_remove:
            skel[p] = False
    return skel


# ── step 5a: trace polylines, splitting at junctions ────────────────────


def _junction_clusters(adj: dict[tuple[int, int], list[tuple[int, int]]],
                        degree: dict[tuple[int, int], int]
                        ) -> dict[tuple[int, int], tuple[int, int]]:
    """{pixel: representative} for every degree>=3 pixel. A raster
    thinning ALWAYS leaves a real T/Y branch as a small CLUSTER of several
    mutually-8-adjacent pixels that are each individually degree>=3 (a
    well-documented Zhang-Suen artefact — verified empirically while
    building this module: a plain filled T-shape skeletonises to a 2-4
    pixel cluster at the branch, not one clean junction pixel), never a
    single pixel. Collapsing every pixel in one such cluster to ONE
    representative (the lexicographically smallest pixel in it — arbitrary
    but deterministic) is what lets `trace_polylines` treat a real 3-way
    branch as the single logical node it actually is, instead of emitting
    a handful of spurious 2px micro-lines connecting cluster-internal
    pixels to each other.
    """
    junction_pixels = [p for p, d in degree.items() if d >= 3]
    jset = set(junction_pixels)
    remap: dict[tuple[int, int], tuple[int, int]] = {}
    visited: set[tuple[int, int]] = set()
    for start in junction_pixels:
        if start in visited:
            continue
        cluster = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            cluster.append(cur)
            for n in adj[cur]:
                if n in jset and n not in visited:
                    visited.add(n)
                    stack.append(n)
        rep = min(cluster)
        for p in cluster:
            remap[p] = rep
    return remap


def trace_polylines(skeleton: np.ndarray) -> list[list[tuple[int, int]]]:
    """Step 5a: trace the (pruned) skeleton into ordered pixel polylines,
    splitting at junctions — a junction (one pixel, or a `_junction_
    clusters`-collapsed pixel CLUSTER — see that function's docstring)
    ends one traced segment and starts the next, so a Y/T-shaped skeleton
    becomes multiple lines sharing that junction as a common anchor point,
    rather than one tangled polyline (or, without the cluster collapse,
    several spurious near-zero-length lines). Each edge (a step between
    two adjacent skeleton pixels) is traced exactly once regardless of
    which end it is approached from — `consumed` guards against retracing.
    """
    adj = _skeleton_neighbors(skeleton)
    degree = {p: len(n) for p, n in adj.items()}
    remap = _junction_clusters(adj, degree)

    def node_of(p: tuple[int, int]) -> tuple[int, int]:
        return remap.get(p, p)

    consumed: set[frozenset] = set()
    lines: list[list[tuple[int, int]]] = []

    anchor_like = [p for p, d in degree.items() if d != 2]   # endpoints + every cluster member
    for m in anchor_like:
        for n in adj[m]:
            edge_key = frozenset((m, n))
            if edge_key in consumed:
                continue
            if node_of(m) == node_of(n):
                # An edge INTERNAL to one junction cluster — absorbed into
                # the hub, never its own polyline.
                consumed.add(edge_key)
                continue
            raw_path = _walk_from(m, n, adj, degree)
            for a, b in zip(raw_path, raw_path[1:]):
                consumed.add(frozenset((a, b)))
            # Canonicalise only the two ENDPOINTS to their cluster
            # representative (if any) — every branch off the same
            # physical junction then shares one consistent anchor point;
            # interior pass-through pixels are left exactly as walked.
            out_path = list(raw_path)
            out_path[0] = node_of(raw_path[0])
            out_path[-1] = node_of(raw_path[-1])
            lines.append(out_path)

    # Anything left over belongs to a pure loop (no endpoint/junction at
    # all, every pixel degree 2) — rare for wrinkle-shaped structures, but
    # traced once each rather than silently dropped.
    ring_visited: set[tuple[int, int]] = set()
    for p, d in degree.items():
        if d == 2 and p not in ring_visited and not any(
            frozenset((p, n)) in consumed for n in adj[p]
        ):
            ring = _trace_ring(p, adj, consumed)
            if len(ring) > 2:
                lines.append(ring)
                ring_visited.update(ring)
    return lines


# ── step 5a': trace THROUGH junctions ──────────────────────────────────────

#: How sharply a wrinkle may bend at a crossing and still be walked as one
#: line. 50°: a crow's foot curves, a forehead line undulates, but neither
#: folds back on itself at a pore. Above this the walk ENDS and whatever
#: continues past the crossing starts a fresh line. Measured on a real 12MP
#: PPL photo: 40° recovered 1120mm of >=4mm lines, 50° 1678mm, 60° 1925mm —
#: the 60° extra is mostly side-branches being welded on at crossings, which
#: is the failure the angle exists to prevent.
STRAIGHT_TRACE_MAX_TURN_DEG = 50.0

#: Pixels of recent path used to estimate the heading at a crossing. A single
#: jagged skeleton step must not be able to flip it.
STRAIGHT_TRACE_HEADING_SPAN = 6


def trace_polylines_straight(skeleton: np.ndarray, *,
                             max_turn_deg: float = STRAIGHT_TRACE_MAX_TURN_DEG,
                             heading_span: int = STRAIGHT_TRACE_HEADING_SPAN,
                             ) -> list[list[tuple[int, int]]]:
    """Trace the skeleton walking THROUGH junctions along the straightest
    continuation, instead of splitting at them.

    ---- why `trace_polylines` cannot find a wrinkle on real skin ----------

    `trace_polylines` ends a line at every junction. That is correct
    topology and wrong anatomy: skin is a mesh of micro-creases, so a real
    groove crossing it meets a junction every ~0.3mm and comes back as
    hundreds of stubs that `min_length_mm` then deletes. Measured on a real
    capture (a heavily wrinkled face): the skeleton held 247 structures
    >= 4mm, the longest 137mm; `trace_polylines` returned 9,313 fragments of
    median 0.3mm, of which 54 survived the floor. 89% of what the filter
    found was destroyed between finding and reporting. The denser the
    wrinkling, the more crossings, the worse it gets — the detector was
    least able to report the faces that needed it most.

    `link_collinear_paths` was written to repair this after the fact and
    never wired in; it is also O(n^2) over ~20k fragment ends, so it could
    not have been turned on cheaply. This walker is O(skeleton pixels).

    ---- what it does ------------------------------------------------------

    At a crossing, continue along the unconsumed neighbour whose direction
    best matches the heading over the last `heading_span` pixels, provided
    the turn is within `max_turn_deg`. Side branches are not absorbed: they
    are walked later as their own lines, and being short, they die at the
    length floor — which is exactly what should happen to a pore-edge
    branching off a wrinkle. Every edge is walked once (`consumed`), so the
    output covers the skeleton exactly once with no duplication.

    Deterministic (ground rule 7): walks start from endpoints (degree 1)
    first, then every remaining pixel, each in `_skeleton_neighbors`' own
    row-major order, so the same skeleton always yields the same lines in
    the same order.
    """
    adj = _skeleton_neighbors(skeleton)
    if not adj:
        return []
    degree = {p: len(n) for p, n in adj.items()}
    consumed: set[frozenset] = set()
    cos_max = math.cos(math.radians(max_turn_deg))

    def heading(path: list[tuple[int, int]]) -> np.ndarray | None:
        if len(path) < 2:
            return None
        seg = np.asarray(path[-min(heading_span, len(path)):], dtype=np.float64)
        d = seg[-1] - seg[0]
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else None

    def walk(start: tuple[int, int], first: tuple[int, int]) -> list[tuple[int, int]]:
        path = [start, first]
        consumed.add(frozenset((start, first)))
        while True:
            cur = path[-1]
            prev = path[-2]
            cands = [n for n in adj[cur]
                     if n != prev and frozenset((cur, n)) not in consumed]
            if not cands:
                break
            h = heading(path)
            if h is None or len(cands) == 1:
                nxt = cands[0]
            else:
                best: tuple[int, int] | None = None
                best_cos = -2.0
                cur_a = np.asarray(cur, dtype=np.float64)
                for n in cands:
                    d = np.asarray(n, dtype=np.float64) - cur_a
                    d /= float(np.linalg.norm(d))
                    c = float(np.dot(h, d))
                    if c > best_cos:
                        best, best_cos = n, c
                if best is None or best_cos < cos_max:
                    break           # nothing continues straight enough: end here
                nxt = best
            consumed.add(frozenset((cur, nxt)))
            path.append(nxt)
        return path

    lines: list[list[tuple[int, int]]] = []
    # Endpoints first so every open structure is walked from a real end and
    # reads tip-to-tip; the second pass mops up rings and anything a turn
    # limit cut mid-structure.
    for pass_degree_one in (True, False):
        for p in adj:
            if (degree[p] == 1) != pass_degree_one:
                continue
            for n in adj[p]:
                if frozenset((p, n)) in consumed:
                    continue
                lines.append(walk(p, n))
    return lines


# ── step 5b: link collinear fragments back into whole wrinkles ──────────


def _end_direction(path: Sequence[tuple[int, int]], *, at_start: bool,
                    span: int = 8) -> np.ndarray:
    """Unit vector pointing OUTWARD from one end of `path` (away from the
    path's own body), estimated over the last `span` pixels so a single
    jagged step cannot flip it. Zero vector if the path is degenerate."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros(2)
    if at_start:
        seg = pts[:min(span, len(pts))]
        d = seg[0] - seg[-1]
    else:
        seg = pts[max(0, len(pts) - span):]
        d = seg[-1] - seg[0]
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-9 else np.zeros(2)


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two unit vectors; 180.0 for a degenerate input so a
    zero vector can never satisfy a tolerance test by accident."""
    if not np.any(a) or not np.any(b):
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


def link_collinear_paths(paths: Sequence[Sequence[tuple[int, int]]], *,
                          max_gap_px: float, max_angle_deg: float = 30.0,
                          ) -> list[list[tuple[int, int]]]:
    """Join traced fragments that are really one wrinkle, end to end.

    `trace_polylines` splits at every junction by design — correct for
    topology, wrong for anatomy: a genuine 60mm forehead line crossed by
    noise branches every few millimetres comes back as dozens of stubs, and
    a length floor then discards all of them. Measured on a real scan: 2,016
    skeleton components became 13,576 polylines, longest 6.5mm, while the
    skeleton itself held a 62mm structure.

    Two fragment ends are joined only when all three hold, so this repairs
    continuations without ever welding a T-junction into a fake through-line:
      * their endpoints are within `max_gap_px`;
      * each end's outward direction points at the other fragment
        (`max_angle_deg`);
      * the two outward directions are mutually opposed, i.e. the fragments
        genuinely continue one another rather than meeting at an angle.

    Deterministic (ground rule 7): candidate joins are scored by gap length
    and applied in a fully ordered sweep, with each endpoint consumable
    once, iterating to a fixed point.
    """
    work: list[list[tuple[int, int]]] = [list(p) for p in paths if len(p) >= 2]
    if max_gap_px <= 0:
        return work

    for _ in range(SPUR_PRUNE_MAX_ITERS):
        ends: list[tuple[int, bool, np.ndarray, np.ndarray]] = []
        for i, p in enumerate(work):
            for at_start in (True, False):
                pos = np.asarray(p[0] if at_start else p[-1], dtype=np.float64)
                ends.append((i, at_start, pos, _end_direction(p, at_start=at_start)))

        cands: list[tuple[float, int, bool, int, bool]] = []
        for a in range(len(ends)):
            ia, sa, pa, da = ends[a]
            for b in range(a + 1, len(ends)):
                ib, sb, pb, db = ends[b]
                if ia == ib:
                    continue                    # never close a fragment into a ring
                gap = float(np.linalg.norm(pb - pa))
                if gap > max_gap_px:
                    continue
                if _angle_between(da, -db) > max_angle_deg:
                    continue                    # must be continuations, not a corner
                if gap > 1.0:                   # direction of the gap itself is
                    g = (pb - pa) / gap          # meaningless when the ends touch
                    if (_angle_between(da, g) > max_angle_deg
                            or _angle_between(db, -g) > max_angle_deg):
                        continue
                cands.append((gap, ia, sa, ib, sb))

        cands.sort(key=lambda t: (t[0], t[1], t[3], t[2], t[4]))
        used_ends: set[tuple[int, bool]] = set()
        used_paths: set[int] = set()
        merged: list[list[tuple[int, int]]] = []
        joined_any = False
        for gap, ia, sa, ib, sb in cands:
            if (ia, sa) in used_ends or (ib, sb) in used_ends:
                continue
            if ia in used_paths or ib in used_paths:
                continue
            pa = work[ia][::-1] if sa else work[ia]     # orient so A's joining end is last
            pb = work[ib] if sb else work[ib][::-1]     # and B's joining end is first
            merged.append(pa + pb)
            used_ends.update({(ia, True), (ia, False), (ib, True), (ib, False)})
            used_paths.update({ia, ib})
            joined_any = True
        if not joined_any:
            break
        merged.extend(p for i, p in enumerate(work) if i not in used_paths)
        work = merged
    return work


def _trace_ring(start: tuple[int, int],
                 adj: dict[tuple[int, int], list[tuple[int, int]]],
                 consumed: set[frozenset]) -> list[tuple[int, int]]:
    nbrs = [n for n in adj[start] if frozenset((start, n)) not in consumed]
    if not nbrs:
        return []
    path = [start]
    prev, cur = start, nbrs[0]
    while True:
        path.append(cur)
        consumed.add(frozenset((prev, cur)))
        if cur == start:
            break
        nxts = [n for n in adj[cur] if n != prev]
        if not nxts:
            break
        prev, cur = cur, nxts[0]
    return path


# ── step 5b: smoothed cubic fit (Catmull-Rom -> Bezier) + resample ──────


def _resample_arclength(points: np.ndarray, n: int) -> np.ndarray:
    """Uniform arc-length resampling of an (N,2) polyline to exactly `n`
    points (n>=1), via per-coordinate linear interpolation against
    cumulative chord length. Used both to pick a manageable Catmull-Rom
    control-point set from a raw, pixel-dense traced path, and to produce
    the final dense samples from the fitted curve."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    x = np.interp(targets, cum, pts[:, 0])
    y = np.interp(targets, cum, pts[:, 1])
    return np.stack([x, y], axis=1)


def _catmull_rom_bezier_ctrls(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform Catmull-Rom (through p1,p2, tangent from p0/p3) -> the
    equivalent cubic Bezier control points for that same segment — the
    standard closed-form conversion."""
    b0 = p1
    b1 = p1 + (p2 - p0) / 6.0
    b2 = p2 - (p3 - p1) / 6.0
    b3 = p2
    return b0, b1, b2, b3


def _eval_cubic_bezier(b0: np.ndarray, b1: np.ndarray, b2: np.ndarray, b3: np.ndarray,
                        t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    mt = 1.0 - t
    return (np.outer(mt ** 3, b0) + np.outer(3 * mt ** 2 * t, b1)
            + np.outer(3 * mt * t ** 2, b2) + np.outer(t ** 3, b3))


def fit_smooth_path(raw_points_rc: Sequence[tuple[float, float]], *,
                     control_spacing_px: float = CONTROL_SPACING_PX) -> np.ndarray:
    """Step 5b: Catmull-Rom -> cubic Bezier smoothing + dense resampling.
    `raw_points_rc` is the raw traced pixel path (row, col); returns a
    dense (M,2) array of smoothed (row, col) points. Too-short input
    (< 3 points — e.g. a near-degenerate 1-2px trace) is returned
    unchanged: there is nothing to smooth, and Catmull-Rom needs at least
    2 real segments to fit through.

    For genuinely straight or collinear input, this is exact (a well-known
    property of Catmull-Rom: an affine blend of collinear control points
    stays on that same line, so the fitted curve's shape — and therefore
    its arc length — is unchanged; only where points fall ALONG the line
    can shift with uneven control-point spacing).
    """
    raw = np.asarray(raw_points_rc, dtype=np.float64)
    if len(raw) < 3:
        return raw

    raw_length = float(np.linalg.norm(np.diff(raw, axis=0), axis=1).sum())
    n_ctrl = max(MIN_CONTROL_POINTS, int(round(raw_length / max(control_spacing_px, 1e-6))) + 1)
    n_ctrl = min(n_ctrl, len(raw))   # never invent more control points than raw samples
    ctrl = _resample_arclength(raw, n_ctrl)
    if len(ctrl) < 3:
        return raw

    # Phantom endpoints (mirror extrapolation) so the fitted curve actually
    # passes through the first/last REAL control point — the standard fix
    # for an open (non-cyclic) Catmull-Rom curve, which otherwise has no
    # p0/p3 to define its end tangents.
    phantom_start = 2 * ctrl[0] - ctrl[1]
    phantom_end = 2 * ctrl[-1] - ctrl[-2]
    padded = np.vstack([phantom_start, ctrl, phantom_end])

    segments = []
    last_i = len(ctrl) - 1
    for i in range(1, len(ctrl)):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        b0, b1, b2, b3 = _catmull_rom_bezier_ctrls(p0, p1, p2, p3)
        t = np.linspace(0.0, 1.0, BEZIER_SAMPLES_PER_SEGMENT, endpoint=(i == last_i))
        segments.append(_eval_cubic_bezier(b0, b1, b2, b3, t))
    dense = np.concatenate(segments, axis=0)

    n_out = max(MIN_PATH_SAMPLES, int(round(raw_length / PATH_SAMPLE_SPACING_PX)))
    return _resample_arclength(dense, n_out)


# ── UV conversion + zone assignment ─────────────────────────────────────


def rc_to_uv(points_rc: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Raster (row, col) -> UV, matching the EXACT convention
    `texturing.zones.bake_template_masks` and `analysis.lesions.assign_zone`
    already use ("UV v=0 is atlas bottom; raster row 0 is top") — so the
    `path_uv` this module emits drops into either one with zero translation.
    """
    h, w = shape
    pts = np.asarray(points_rc, dtype=np.float64)
    u = pts[:, 1] / max(w - 1, 1)
    v = 1.0 - pts[:, 0] / max(h - 1, 1)
    return np.stack([u, v], axis=1)


def assign_line_zone(path_uv: np.ndarray, zone_map: dict[str, np.ndarray]) -> str | None:
    """Majority-vote zone across a line's own sample points, via
    `analysis.lesions.assign_zone` — by design: "use its helpers
    rather than re-implementing"; this is exactly that module's "UV point
    -> zone id" primitive, called once per sample point instead of once
    per lesion centroid. Ties broken by first-encountered zone:
    `Counter.most_common()` sorts by count with Python's stable sort, so
    equal-count zones keep their original (first-seen-first) order.
    Returns None only if EVERY sample point falls outside every zone
    (e.g. a trace along a template seam) — the caller drops such a line
    rather than emit one with no anatomical home.
    """
    votes: Counter[str] = Counter()
    for u, v in path_uv:
        z = lesions.assign_zone((float(u), float(v)), zone_map)
        if z is not None:
            votes[z] += 1
    if not votes:
        return None
    return votes.most_common(1)[0][0]


# ── step 7: length / width / orientation ────────────────────────────────


def path_length_uv(path_uv: np.ndarray, *, px_per_mm: float | None) -> tuple[float, str]:
    """Arc length of a UV-space path. `px_per_mm` is UV-distance-units per
    millimetre — the EXACT contract `analysis.lesions.match_lesions` already
    established for its own cross-scan gate (see that module's docstring
    for why the parameter keeps this name despite living in UV space: a
    single mental model across both modules beats a locally-clearer
    rename). `None` falls back to `lesions.RELATIVE_UV_PER_MM` — the same
    "relative equivalent" escape hatch the ground rules allow when no real scale
    exists. Returns (length, 'mm' | 'relative')."""
    pts = np.asarray(path_uv, dtype=np.float64)
    uv_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
    uv_per_mm = px_per_mm if px_per_mm is not None else lesions.RELATIVE_UV_PER_MM
    return uv_len / uv_per_mm, ("mm" if px_per_mm is not None else "relative")


def path_orientation_deg(path_rc: np.ndarray) -> float:
    """Undirected tangent orientation in degrees: 0 = horizontal (constant
    row, changing column), 90 = vertical (constant column, changing row).
    Total-least-squares (PCA) over every path point, not just the two
    endpoints, so a gently curved line reports its overall axis rather than
    being thrown off by one noisy endpoint pair."""
    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    dr, dc = vt[0]   # dominant direction, (row, col) components
    # atan2(|dr|, |dc|): dc-dominant (horizontal on screen) -> 0;
    # dr-dominant (vertical on screen) -> 90 — directly the contract above,
    # no separate flip needed.
    return math.degrees(math.atan2(abs(dr), abs(dc)))


def line_width_fwhm(response: np.ndarray, path_rc: np.ndarray, *,
                     probe_half_len_px: float = FWHM_PROBE_HALF_LEN_PX,
                     probe_samples: int = FWHM_PROBE_SAMPLES) -> float | None:
    """Step 7: median full-width-at-half-max of the ridge response,
    sampled perpendicular to the line's local tangent at each interior
    point (endpoints skipped — no reliable tangent there). Returns None if
    no interior point yields a usable profile (e.g. a 2-point line has no
    interior point at all, or the response is exactly flat along the
    whole line)."""
    from scipy.ndimage import map_coordinates

    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 3:
        return None
    widths: list[float] = []
    offsets = np.linspace(-probe_half_len_px, probe_half_len_px, probe_samples)
    for i in range(1, len(pts) - 1):
        tangent = pts[i + 1] - pts[i - 1]
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-9:
            continue
        tangent = tangent / norm
        perp = np.array([-tangent[1], tangent[0]])   # rotate 90deg in (row,col)
        sample_pts = pts[i][None, :] + offsets[:, None] * perp[None, :]
        vals = map_coordinates(response, [sample_pts[:, 0], sample_pts[:, 1]],
                                order=1, mode="nearest")
        peak = float(vals.max())
        if peak <= 1e-12:
            continue
        above = vals >= (peak / 2.0)
        if not above.any():
            continue
        idx = np.where(above)[0]
        widths.append(float(offsets[idx.max()] - offsets[idx.min()]))
    if not widths:
        return None
    return float(np.median(widths))


# ── step 6: valley depth from MESH GEOMETRY ─────────────────────────────


def _nearest_vertices_by_uv(uv_points: np.ndarray, vertex_uv: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray]:
    """(indices, uv_dist): the nearest mesh vertex, by UV-space distance,
    for each query UV point. Lazy scipy import — matching this codebase's
    own convention (`analysis.lesions.local_background`, `analysis.register`
    only ever import scipy inside the function that needs it, never at
    module scope)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(vertex_uv, dtype=np.float64))
    d, idx = tree.query(np.asarray(uv_points, dtype=np.float64), k=1)
    return np.atleast_1d(idx), np.atleast_1d(d)


def valley_depth_at_points(
    verts: np.ndarray, faces: np.ndarray, query_points: np.ndarray,
    exclude_points: np.ndarray, *, smooth_radius: float, exclude_radius: float,
    min_neighbors: int = DEPTH_MIN_NEIGHBORS,
) -> np.ndarray:
    """CRITICAL primitive ("depth comes from the MESH GEOMETRY...
    never from shading"). This function's own SIGNATURE enforces that rule
    structurally: it takes vertex positions only, no image/intensity
    argument exists anywhere for it to accidentally lean on.

    For each query point P (already ON the true, detailed surface — e.g. a
    line-sample point mapped to its nearest mesh vertex), gather a
    neighbourhood of OTHER mesh vertices within `smooth_radius`, excluding
    any vertex within `exclude_radius` of ANY `exclude_points` entry — so
    the wrinkle's own valley (or, if the caller passes every detected
    line's points, a nearby SECOND wrinkle) can never bias the "locally
    smoothed surface" it is measured against. This is the exact 3D
    counterpart of `analysis.lesions.local_background`'s 2D mask-fill: the
    signal being measured must never contaminate its own baseline.

    Fit a local reference PLANE through the surviving neighbourhood
    (centroid + PCA normal — the least-variance axis), sign-disambiguated
    by the mesh's own outward vertex normals (`analysis.register.
    vertex_normals`, a consistently-wound-mesh quantity; PCA alone gives an
    axis, not a direction). Depth = the signed distance from P to that
    plane along the outward normal, clipped to >= 0 — a point PROUD of its
    local surroundings is not a valley (same "ridges only, clip at zero"
    posture `concerns._ridge_response` takes, for the same reason).

    Returns one depth per query point, in the SAME units as `verts`; `nan`
    where fewer than `min_neighbors` survive the exclusion — undeterminable,
    never fabricated as 0.
    """
    from scipy.spatial import cKDTree

    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    query = np.atleast_2d(np.asarray(query_points, dtype=np.float64))
    exclude = np.atleast_2d(np.asarray(exclude_points, dtype=np.float64))

    vtree = cKDTree(verts)
    normals = register.vertex_normals(verts, faces)
    excl_tree = cKDTree(exclude) if exclude.size else None

    depths = np.full(len(query), np.nan, dtype=np.float64)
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
        signed = float((centroid - p) @ normal)
        # A NEGATIVE signed depth means the point sits on a RIDGE of the
        # smoothed surface, not in a valley: the mesh does not carry this
        # groove at all. That is "undeterminable", not "a groove of depth
        # zero" — and the distinction decides severity. Clamping it to 0.0,
        # as this used to, made the line look MEASURED at depth 0 and forced
        # severity 1.0; on a real capture half the depth-sourced lines came
        # back exactly 0.0 that way, including a 9.4mm periorbital line at
        # confidence 0.89. A FLAME fit produces convex skin everywhere a real
        # groove is absent from it, so this was the common case, not an edge.
        # NaN lets `line_depths` fall through to the response route.
        depths[i] = signed if signed > 0.0 else np.nan
    return depths


def line_depths(
    path_uv: np.ndarray, verts: np.ndarray, faces: np.ndarray, vertex_uv: np.ndarray,
    *, smooth_radius: float, exclude_radius: float, factor_mm_per_unit: float | None,
    extra_exclude_points: np.ndarray | None = None,
) -> tuple[float | None, float | None, str | None]:
    """Per-line depth_mean/depth_max + units, via `valley_depth_at_points`.
    `extra_exclude_points` lets a caller pass every OTHER detected line's
    mesh points too, so one wrinkle's local baseline is never biased by a
    second nearby one (`detect_lines` does not do this by default — see
    its own docstring — but the primitive supports it for a caller that
    wants the stronger guarantee). Returns (None, None, None) when nothing
    was determinable at all — never a fabricated 0.
    """
    idx, _ = _nearest_vertices_by_uv(np.asarray(path_uv), vertex_uv)
    points = np.asarray(verts)[idx]
    exclude = points if extra_exclude_points is None else np.vstack(
        [points, np.atleast_2d(extra_exclude_points)])
    depths = valley_depth_at_points(
        verts, faces, points, exclude,
        smooth_radius=smooth_radius, exclude_radius=exclude_radius,
    )
    valid = depths[~np.isnan(depths)]
    if valid.size == 0:
        return None, None, None
    factor = factor_mm_per_unit if factor_mm_per_unit else 1.0
    units = "mm" if factor_mm_per_unit else "relative"
    return float(valid.mean() * factor), float(valid.max() * factor), units


# ── step 8: anatomical naming ────────────────────────────────────────────


def _orientation_bucket(deg: float) -> str:
    if deg <= ORIENTATION_HORIZONTAL_MAX_DEG:
        return "horizontal"
    if deg >= ORIENTATION_VERTICAL_MIN_DEG:
        return "vertical"
    return "diagonal"


# (zone_id, orientation_bucket) -> (slug, name_en, name_vi). `None` for the
# bucket means "any orientation" — periorbital wrinkles are conventionally
# ALL "crow's feet" regardless of which way any one traced line happens to
# fan (the concern definition calls this pattern "radial", which isn't one of the three
# horizontal/vertical/diagonal buckets this module otherwise uses; zone
# alone is the reliable signal here). `cheek_*` -> nasolabial and
# `perioral`/`chin`/`jaw_*` -> marionette are documented judgment calls
# (step 8 names these patterns by rough anatomical location, not
# by the exact zone-template polygon boundary a nasolabial fold happens to
# straddle) — see module docstring's "anatomical naming" discussion.
_NAMED_PATTERNS: dict[tuple[str, str | None], tuple[str, str, str]] = {
    ("glabella", "vertical"): ("glabellar", "Glabellar lines (\"11 lines\")", "Nếp nhăn số 11"),
    ("forehead", "horizontal"): ("forehead", "Forehead lines", "Nếp nhăn trán"),
    ("periorbital_left", None): ("crows_feet", "Crow's feet", "Đuôi mắt"),
    ("periorbital_right", None): ("crows_feet", "Crow's feet", "Đuôi mắt"),
    ("cheek_left", "diagonal"): ("nasolabial", "Nasolabial fold", "Rãnh mũi má"),
    ("cheek_right", "diagonal"): ("nasolabial", "Nasolabial fold", "Rãnh mũi má"),
    ("perioral", "vertical"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("perioral", "diagonal"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("chin", "vertical"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("chin", "diagonal"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("jaw_left", "vertical"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("jaw_left", "diagonal"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("jaw_right", "vertical"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("jaw_right", "diagonal"): ("marionette", "Marionette line", "Rãnh cằm"),
    ("neck", "horizontal"): ("neck_bands", "Neck bands", "Nếp nhăn cổ"),
}
_ZONE_DISPLAY: dict[str, tuple[str, str]] = {z.id: (z.name_en, z.name_vi) for z in ZONES}


def classify_name(zone: str, orientation_deg: float) -> tuple[str, str, str]:
    """Step 8: anatomical naming by zone + orientation (step 8's
    six named patterns), falling back to a generic "<zone> wrinkle" label
    (built from `texturing.zones`'s own display names, not a hardcoded
    parallel table) for any (zone, orientation) combination outside that
    set — every line gets a name, never an exception, but only the six
    clinically-named patterns get their special vocabulary. Returns
    (slug, name_en, name_vi)."""
    bucket = _orientation_bucket(orientation_deg)
    hit = _NAMED_PATTERNS.get((zone, bucket)) or _NAMED_PATTERNS.get((zone, None))
    if hit is not None:
        return hit
    name_en, name_vi = _ZONE_DISPLAY.get(zone, (zone, zone))
    return f"{zone}_line", f"{name_en} wrinkle", f"Nếp nhăn – {name_vi}"


# ── step 9: per-line severity ────────────────────────────────────────────


def _piecewise_severity(band: list[tuple[float, float]], raw: float) -> float:
    """Same piecewise-linear algorithm as `severity.to_severity` —
    reimplemented, not imported: that function reads `severity.BANDS`, a
    module-level dict keyed by concern name that only understands
    `concerns.py`'s OLD zone-level scalar metric. Per-line depth/response is
    a different quantity entirely, and `severity.py` deliberately gets no
    new key for it."""
    if raw <= band[0][0]:
        return band[0][1]
    if raw >= band[-1][0]:
        return band[-1][1]
    for (t0, s0), (t1, s1) in zip(band, band[1:]):
        if t0 <= raw <= t1:
            frac = (raw - t0) / (t1 - t0)
            return round(s0 + frac * (s1 - s0), 1)
    return band[-1][1]  # pragma: no cover — unreachable given the module-level monotonicity assert


def to_line_severity(value: float, *, metric: bool) -> float:
    """Step 9: per-line severity 1-5 from depth (metric) or normalised
    ridge response (relative) — step 9's explicit dichotomy.
    PROVISIONAL bands (`WrinkleLine.bands_provisional` is always True) — no
    golden set exists yet for per-line depth/response, same posture
    `severity.py`'s own docstring already takes for its zone-level
    pores/wrinkles anchors."""
    band = _DEPTH_BAND if metric else _RESPONSE_BAND
    return _piecewise_severity(band, float(value))


def normalise_response(line_response_values: np.ndarray, face_response_p99: float) -> float:
    """Line-level normalised response (0..1) for the RELATIVE severity
    path: the line's own mean ridge response along its path, rescaled
    against a face-wide robust ceiling (the 99th percentile of the SAME
    response map used for detection — a percentile rather than a bare max
    resists one hot pixel inflating the scale for every other line on the
    face, matching this codebase's general robust-normalisation
    convention, e.g. `texturing.chroma.chromophore_maps`'s P5/P95 rescale).
    """
    if face_response_p99 <= 1e-12:
        return 0.0
    return float(np.clip(float(np.mean(line_response_values)) / face_response_p99, 0.0, 1.0))


# ── step 10: concern score + per-zone aggregate ─────────────────────────


def concern_score(lines: Sequence[WrinkleLine]) -> float:
    """Step 10: length-weighted mean severity across every given line
    ("concern score = length-weighted mean of line severities").
    Zero lines is a genuine measurement (the atlas WAS scanned; ridge
    detection simply found nothing) — not an absence, which is gated
    upstream by whichever caller decides whether to run this pipeline at
    all when CPL is missing (see module docstring) — so it reports the
    mildest score, not None, matching any other "measured clean" result.
    """
    if not lines:
        return MIN_SEVERITY
    total_len = sum(l.length for l in lines)
    if total_len <= 0:
        return round(sum(l.severity for l in lines) / len(lines), 1)
    return round(sum(l.length * l.severity for l in lines) / total_len, 1)


MIXED_SEVERITY_SOURCE_FLAG = "mixed_severity_sources"
# A zone whose lines were scored against BOTH bands — see
# `zone_aggregates`.


def severity_source_counts(lines: Sequence[WrinkleLine]) -> dict[str, int]:
    """{'depth': n, 'response': m} over `lines` — how many were scored
    against `WRINKLE_LINE_DEPTH_BAND` (mm, from the mesh) versus
    `WRINKLE_LINE_RESPONSE_BAND` (normalised shading response)."""
    counts = {"depth": 0, "response": 0}
    for line in lines:
        if line.severity_source in counts:
            counts[line.severity_source] += 1
    return counts


# ── step 10b: zone BURDEN — what the wrinkles CONCERN score reads ───────
#
# `concern_score` answers "how bad are the lines that are there" (the
# concern definition's length-weighted mean severity). It cannot be the zone's concern score on
# its own: one 5mm crow's foot at severity 4.5 would make a periorbital
# zone "4.5 — severe", the same as a zone crossed by ten deep lines, and a
# face with a single faint line would radar as severely wrinkled. Burden
# folds in EXTENT — how much of the zone is lined — so the line severity
# caps the score and the lined fraction scales it up to that cap.
#
# Before this, the concern score was `concerns.compute_zone_
# metrics`' "zone mean of the top-decile ridge response": the 90th
# percentile of a Hessian eigenvalue over every pixel, which on a real
# face is the grain of pores, hair and sensor noise, not wrinkles. On six
# real scans it read 25-36 raw (band ceiling 30) for every zone of every
# face — 4.4-5.0 "severe" for faces aged 20-35 on which this very detector
# traced one to five lines. A score that is 5.0 for everyone measures
# nothing; it was retired in favour of the layer the viewer draws.

WRINKLE_FULL_EXTENT_K = 2.0
# Total line length that counts as "the zone is lined through", in units of
# the zone's characteristic dimension sqrt(area): two zone-spanning lines,
# or any equivalent total. A forehead (~5000mm^2, sqrt ~70mm) saturates at
# ~140mm of line; a periorbital zone (~1000mm^2) at ~63mm. Provisional,
# like every wrinkle anchor (`bands_provisional` stays True): the first
# golden set with clinician grades is where this number gets fitted.


def zone_burden(lines: Sequence[WrinkleLine], zone_area: float | None) -> dict[str, float | None]:
    """`{"extent", "mean_severity", "burden"}` for the lines of ONE zone.

    `extent` = min(1, total_length / (WRINKLE_FULL_EXTENT_K * sqrt(area)))
    — the lined fraction of the zone, dimensionless, so it needs `zone_area`
    in the SAME units as `line.length` (mm^2 for mm lengths, relative^2 for
    relative). `mean_severity` is `concern_score`. `burden` is their product
    mapped to [0, 1]: `extent * (mean_severity - 1) / 4`, the raw value
    `severity.BANDS["wrinkles"]` bands (0 -> 1.0, 1 -> 5.0), i.e. the
    concern score is `1 + extent * (mean_severity - 1)`.

    No lines: extent 0, burden 0 — "measured clean", never None. No usable
    area: extent/burden None, and the zone cannot be scored from lines (the
    caller leaves it unscored rather than guessing a denominator).
    """
    mean_sev = concern_score(lines)
    if zone_area is None or zone_area <= 0:
        return {"extent": None, "mean_severity": mean_sev, "burden": None}
    total_len = float(sum(max(l.length, 0.0) for l in lines))
    full = WRINKLE_FULL_EXTENT_K * math.sqrt(float(zone_area))
    extent = min(1.0, total_len / full) if full > 0 else 0.0
    burden = extent * (mean_sev - MIN_SEVERITY) / (MAX_SEVERITY - MIN_SEVERITY)
    return {"extent": round(extent, 4), "mean_severity": mean_sev,
            "burden": round(float(np.clip(burden, 0.0, 1.0)), 4)}


def zone_aggregates(lines: Sequence[WrinkleLine], zone_ids: Sequence[str],
                     zone_areas: dict[str, float] | None = None,
                     *, fine_lines: Sequence[WrinkleLine] | None = None,
                     ) -> dict[str, dict[str, Any]]:
    """Per-zone {count, total_length, score, extent, burden,
    severity_sources, flags} for every zone in `zone_ids` ("+ per-zone
    aggregate"); `zone_areas` ({zone -> area in length-units^2}) feeds
    `zone_burden` and may be omitted (extent/burden then None). Every zone in
    `zone_ids` gets an entry even with zero lines (count=0,
    score=MIN_SEVERITY) — `zone_ids` is the CALLER's own declaration of
    which zones were actually covered by this atlas; judging zone
    coverage/insufficient-data is out of this module's scope (that is
    `texturing.zonefit`'s/`severity.assemble_payload`'s job) — every zone
    offered here was, by the caller's own claim, measurable.

    `severity_sources` + the `mixed_severity_sources` flag exist because
    `detect_lines` decides `severity_source` PER LINE: on a metric scan a
    line whose mesh depth comes back entirely nan (a mesh hole, or a line
    lying off the reconstructed region) falls back to the response band
    while its neighbours keep the depth band. That per-line fallback is
    sanctioned by the concern definition (step 9's "depth (metric) or
    normalised response (relative)") and disclosed on the line itself — but `concern_score`
    length-weights both populations into ONE 1-5 number, and depth and
    normalised response are not calibrated against each other. Without
    this, a mesh defect could move a zone's wrinkle score by silently
    switching some lines onto a shading-derived band, with no signal a
    clinician reading that one number could see.
    """
    by_zone: dict[str, list[WrinkleLine]] = {z: [] for z in zone_ids}
    for line in lines:
        by_zone.setdefault(line.zone, []).append(line)
    fine_by_zone: dict[str, list[WrinkleLine]] = {z: [] for z in zone_ids}
    for line in fine_lines or []:
        fine_by_zone.setdefault(line.zone, []).append(line)
    out: dict[str, dict[str, Any]] = {}
    for zid, zlines in by_zone.items():
        sources = severity_source_counts(zlines)
        burden = zone_burden(zlines, (zone_areas or {}).get(zid))
        # The fine tier is counted beside the score, never inside it: a
        # 24-line face that gains 600 fine lines keeps its 1.x, which is the
        # whole point of a separate tier. `fine_density_per_cm2` needs
        # millimetre lengths and a real area; a relative scan reports the
        # count and length and leaves the density honestly absent.
        flines = fine_by_zone.get(zid, [])
        fine_len = float(sum(max(l.length, 0.0) for l in flines))
        area = (zone_areas or {}).get(zid)
        fine_density = (round(fine_len / float(area) * 100.0, 2)
                        if flines and area and area > 0
                        and all(l.length_units == "mm" for l in flines) else None)
        out[zid] = {
            "count": len(zlines),
            "total_length": round(sum(l.length for l in zlines), 2),
            "score": concern_score(zlines),
            # `zone_burden`: the lined fraction of the zone and the raw the
            # wrinkles CONCERN score is banded from (None without an area).
            "extent": burden["extent"],
            "burden": burden["burden"],
            "severity_sources": sources,
            "fine_count": len(flines),
            "fine_total_length": round(fine_len, 2),
            "fine_density_per_cm2": fine_density,
            "flags": ([MIXED_SEVERITY_SOURCE_FLAG]
                      if sources["depth"] and sources["response"] else []),
        }
    return out


# ── step 11: static vs dynamic ───────────────────────────────────────────


def _uv_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _midpoint(line: WrinkleLine) -> tuple[float, float]:
    return line.path_uv[len(line.path_uv) // 2]


def classify_static_dynamic(
    neutral_lines: Sequence[WrinkleLine], expression_lines: Sequence[WrinkleLine],
    *, gate_uv: float,
) -> list[WrinkleLine]:
    """Step 11: static vs dynamic ("if a second capture with
    expression exists, register and subtract; lines only present in
    expression are dynamic. With no expression pass, mark every line
    static and set dynamic_available: false — do not guess.").

    This module does no cross-capture REGISTRATION of its own — it mirrors
    `analysis.lesions.match_lesions`'s own division of responsibility
    exactly: both line sets are assumed ALREADY in one shared UV space by
    the time they reach here (that alignment is the caller's job, same as
    `match_lesions`'s own docstring states for cross-scan lesion identity).
    An `expression_lines` entry is DYNAMIC (visible only when the muscle
    contracts) when no `neutral_lines` entry of the SAME zone has a
    midpoint within `gate_uv`; otherwise STATIC (present at rest too).

    `neutral_lines` are returned untouched with `dynamic=False` — detected
    at rest, by definition not expression-only. `dynamic_available` itself
    is NOT a field on `WrinkleLine` — it is a payload-level flag the
    CALLER sets (True iff this function was actually invoked with a real
    expression capture; `detect_lines` alone never calls this, so every
    line it returns is `dynamic=False` by construction, and a caller that
    never calls `classify_static_dynamic` reports `dynamic_available:
    false` — never guessed, per the concern definition's own instruction).
    """
    out: list[WrinkleLine] = list(neutral_lines)
    for exp_line in expression_lines:
        em = _midpoint(exp_line)
        matched = any(
            n.zone == exp_line.zone and _uv_dist(_midpoint(n), em) <= gate_uv
            for n in neutral_lines
        )
        out.append(replace(exp_line, dynamic=not matched))
    return out


# ── orchestration ────────────────────────────────────────────────────────


def detect_lines(
    atlas: np.ndarray, face_mask: np.ndarray, zone_masks: dict[str, np.ndarray],
    *,
    px_per_mm: float | None = None,
    sigmas_px: Sequence[float] | None = None,
    min_length_mm: float = SPUR_PRUNE_MM,
    absolute_threshold: float | None = None,
    min_skin_ratio: float | None = None,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    vertex_uv: np.ndarray | None = None,
    factor_mm_per_unit: float | None = None,
    mesh_smooth_radius: float | None = None,
    mesh_exclude_radius: float | None = None,
) -> list[WrinkleLine]:
    """Full pipeline, steps 1-10, over ONE capture. Step 11 (static vs
    dynamic) is a separate call, `classify_static_dynamic`, over two
    independently-detected line sets — see that function's docstring.

    `atlas`/`face_mask`/`zone_masks` all share ONE UV-atlas raster grid
    (HxW) — see module docstring's "Coordinate space" section for why this
    module specifically wants a UV bake of the CPL layer, not a raw photo.
    `zone_masks` matches `texturing.zones.bake_template_masks`'s return
    shape / `analysis.lesions.assign_zone`'s `zone_map` parameter exactly.

    `px_per_mm` is `analysis.lesions.match_lesions`'s own UV-distance-per-mm
    contract (see `path_length_uv`) — governs `length`/`width` units.

    Mesh geometry (`verts`/`faces`/`vertex_uv`) is OPTIONAL and, when
    given, `mesh_smooth_radius`/`mesh_exclude_radius` are REQUIRED
    (raises `ValueError` otherwise) — deliberately no auto-derived default
    exists for them. A non-metric mesh's native units are arbitrary (the
    same limitation `analysis.register`'s own docstring documents for its
    RMS gate: "a caller registering a non-metric pair must pass a gate
    scaled to that mesh's own units; this module has no way to know a
    unitless mesh's real scale") — silently assuming "mesh units ~= mm"
    would be exactly the kind of unit confusion the ground rules
    exist to prevent, so this function refuses to guess instead.
    `factor_mm_per_unit` (matching `texturing/scale.py`'s own scale-block
    key) additionally gates whether an available mesh depth is treated as
    truly metric — driving `severity` from depth-in-mm — or left as a
    relative-units number attached for transparency only, with severity
    still coming from normalised response (step 9 ties the
    severity SOURCE to metric-ness, not to mesh availability alone).

    A traced line that cannot be assigned to any zone (`assign_line_zone`
    returns None — a trace along a template seam, or off any zone
    entirely) is dropped rather than emitted with no anatomical home.
    """
    if verts is not None or faces is not None or vertex_uv is not None:
        if verts is None or faces is None or vertex_uv is None:
            raise ValueError("verts/faces/vertex_uv must be given together, or not at all")
        if mesh_smooth_radius is None or mesh_exclude_radius is None:
            raise ValueError(
                "mesh_smooth_radius and mesh_exclude_radius are required (in the mesh's "
                "own native units) whenever mesh geometry is supplied — see docstring: "
                "this function refuses to guess a unit conversion for a possibly-relative mesh"
            )
    have_mesh = verts is not None

    h, w = face_mask.shape
    gray = clahe_face(atlas, face_mask)
    if absolute_threshold is not None:
        # Absolute route: a region with no wrinkles returns no lines. See
        # `absolute_ridge_response` for why the percentile route cannot.
        if sigmas_px is None:
            raise ValueError(
                "absolute_threshold requires explicit sigmas_px — the "
                "auto-scaled defaults are derived from image size, which is "
                "exactly the relative reasoning this route exists to avoid "
                "(see sigmas_for_widths_mm)")
        response = absolute_ridge_response(gray, face_mask, sigmas_px)
        mask = response > float(absolute_threshold)
    else:
        response = multiscale_ridge_response(gray, face_mask=face_mask, sigmas_px=sigmas_px)
        mask = hysteresis_mask(response, face_mask)
    skeleton = skeletonize(mask)

    # A wrinkle is a groove IN SKIN. Eyelashes, brow hair and the lid margin
    # are darker than any skin and give a ridge filter its strongest response
    # — on a real scan the detector drew lines straight along the lower lash
    # line. Measured against the face's OWN median brightness rather than an
    # absolute grey, because a shadowed region's real wrinkles (grey 72-98 on
    # that scan) would otherwise be discarded alongside the lit side's
    # (115-170). A backstop, not the main defence: the two populations do
    # overlap, so anatomy (keeping a region off the lid margin) is what
    # actually separates them; this only removes the unambiguous cases.
    skin_gray = None
    skin_floor = 0.0
    if min_skin_ratio is not None and face_mask.any():
        skin_gray = to_gray_u8(atlas).astype(np.float64)
        skin_floor = float(min_skin_ratio) * float(np.median(skin_gray[face_mask]))

    uv_per_mm = px_per_mm if px_per_mm is not None else lesions.RELATIVE_UV_PER_MM
    # Nominal raster-px-per-mm from this atlas's own shape against the same
    # uv_per_mm contract, used only to size the spur-prune floor (no single
    # line exists yet to self-calibrate against, unlike the per-line width
    # conversion below, which uses each line's OWN raster/UV length ratio).
    raster_px_per_mm = uv_per_mm * max(w, h)
    min_length_px = max(1.0, min_length_mm * raster_px_per_mm)
    skeleton = prune_spurs(skeleton, min_length_px=min_length_px)

    raw_paths = trace_polylines(skeleton)
    face_p99 = float(np.percentile(response[face_mask], 99)) if face_mask.any() else 0.0

    from scipy.ndimage import map_coordinates

    prelim: list[dict[str, Any]] = []
    for raw in raw_paths:
        raw_arr = np.asarray(raw, dtype=np.float64)
        raw_len_px = (float(np.linalg.norm(np.diff(raw_arr, axis=0), axis=1).sum())
                      if len(raw_arr) > 1 else 0.0)
        if raw_len_px < min_length_px:
            continue   # standalone short trace — same floor prune_spurs applies to branches
        smoothed = fit_smooth_path(
            raw, control_spacing_px=WRINKLE_CONTROL_SPACING_MM * raster_px_per_mm)
        if len(smoothed) < 2:
            continue
        path_uv = rc_to_uv(smoothed, (h, w))
        zone = assign_line_zone(path_uv, zone_masks)
        if zone is None:
            continue
        if skin_gray is not None:
            rr_i = np.clip(np.rint(smoothed[:, 0]), 0, h - 1).astype(int)
            cc_i = np.clip(np.rint(smoothed[:, 1]), 0, w - 1).astype(int)
            if float(np.median(skin_gray[rr_i, cc_i])) < skin_floor:
                continue   # eyelash / brow hair / lid margin, not a skin groove

        raster_len_px = float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum())
        uv_len = float(np.linalg.norm(np.diff(path_uv, axis=0), axis=1).sum())
        length, length_units = path_length_uv(path_uv, px_per_mm=px_per_mm)

        width_px = line_width_fwhm(response, smoothed)
        width = width_units = None
        if width_px is not None and raster_len_px > 1e-9:
            uv_per_raster_px = uv_len / raster_len_px
            width_uv = width_px * uv_per_raster_px
            width, width_units = width_uv / uv_per_mm, length_units

        orientation = path_orientation_deg(smoothed)
        resp_vals = map_coordinates(response, [smoothed[:, 0], smoothed[:, 1]],
                                     order=1, mode="nearest")
        norm_resp = normalise_response(resp_vals, face_p99)

        prelim.append({
            "zone": zone, "path_uv": path_uv, "length": length, "length_units": length_units,
            "width": width, "width_units": width_units, "orientation": orientation,
            "norm_resp": norm_resp,
        })

    lines: list[WrinkleLine] = []
    for p in prelim:
        depth_mean = depth_max = depth_units = None
        if have_mesh:
            depth_mean, depth_max, depth_units = line_depths(
                p["path_uv"], verts, faces, vertex_uv,
                smooth_radius=mesh_smooth_radius, exclude_radius=mesh_exclude_radius,
                factor_mm_per_unit=factor_mm_per_unit,
            )

        metric = bool(factor_mm_per_unit) and depth_mean is not None
        if metric:
            severity, severity_source = to_line_severity(depth_mean, metric=True), "depth"
        else:
            severity, severity_source = to_line_severity(p["norm_resp"], metric=False), "response"

        slug, name_en, name_vi = classify_name(p["zone"], p["orientation"])
        path_uv_t = tuple((float(u), float(v)) for u, v in p["path_uv"])
        lines.append(WrinkleLine(
            id=line_id(p["zone"], path_uv_t), name=name_en, name_vi=name_vi, slug=slug,
            zone=p["zone"], path_uv=path_uv_t,
            length=float(p["length"]), length_units=p["length_units"],
            width=(float(p["width"]) if p["width"] is not None else None),
            width_units=p["width_units"], orientation_deg=float(p["orientation"]),
            depth_mean=depth_mean, depth_max=depth_max, depth_units=depth_units,
            severity=float(severity), severity_source=severity_source,
            confidence=float(max(0.05, p["norm_resp"])), dynamic=False,
        ))
    return lines


def _zone_of_photo_path(path_rc: np.ndarray, zone_masks_photo: dict[str, np.ndarray],
                        ) -> str | None:
    """Majority-vote zone for a photo-space path, sampled at its own pixels.
    None when every sample lands outside every zone (off the face, or on a
    pose's unobserved side) — the caller drops such a line."""
    votes: Counter[str] = Counter()
    rr = np.clip(np.rint(path_rc[:, 0]), 0, None).astype(int)
    cc = np.clip(np.rint(path_rc[:, 1]), 0, None).astype(int)
    for zid, m in zone_masks_photo.items():
        h, w = m.shape
        ok = (rr < h) & (cc < w)
        if ok.any():
            votes[zid] += int(m[rr[ok], cc[ok]].sum())
    if not votes:
        return None
    zid, n = votes.most_common(1)[0]
    return zid if n > 0 else None


# ── photo-path physical gates ────────────────────────────────────────────
#
# A ridge filter answers "is there a dark line here", not "is it a wrinkle".
# Reviewed on every real face with source photos, the
# lines it traced that were NOT wrinkles fell into exactly three physical
# classes, and each has a measurement that separates it from a groove:
#
# * a STEP EDGE — the face/background boundary, the chin rest, a headband
#   shadow's rim. A groove is darker than BOTH its flanks; an edge is darker
#   than one. Measured on the transverse intensity profile: wrinkles +5..+20
#   grey levels below the darker flank, boundary halos -10 and worse.
# * a SINGLE HAIR — an eyelash, a brow hair, a strand across the forehead.
#   A hair is ~0.1 mm wide; the narrowest groove this detector is built for
#   is `WRINKLE_WIDTH_RANGE_MM[0]`. Measured as the dark core's width at half
#   depth on the same profile (NOT the Frangi response's FWHM, which is set
#   by the filter's own sigma and cannot tell the two apart).
# * HAIR-COVERED SKIN — a beard, the brow. Hatching of many hairs traces as
#   lines that can pass both tests above. Skin under hair is simply not
#   assessable for wrinkles, so the call is regional: the fraction of
#   hair-scale dark structures within `HAIR_REGION_WINDOW_MM`. Measured
#   p90 0.017 along the wrinkled face's crow's feet, 0.03-0.24 along lines
#   at the sparse edge of a beard, with a clear gap between.
#
# All three are measured on the RAW grey photo, not the CLAHE image the
# filter runs on — these are physical contrasts, not detector responses.

#: Transverse profile extent and sample step, mm. ±3 mm covers the widest
#: flank distance below plus the half-width of the widest groove.
GROOVE_PROFILE_HALF_MM = 3.0
GROOVE_PROFILE_STEP_MM = 0.05
#: The smoothed path can sit a little off the groove bottom; the darkest
#: sample within this transverse distance is taken as the centre.
GROOVE_CENTRE_SEARCH_MM = 0.5
#: Flank distances tried for the both-flanks test. A wide forehead furrow is
#: still "inside" at 1 mm, a fine crow's foot is already on the flank at 1 mm
#: — a groove only has to be darker than both flanks at ONE of these.
GROOVE_FLANK_DISTANCES_MM: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
#: Required depth, as a fraction of the flank level (exposure-free). 2.5% of
#: a ~120 skin level is 3 grey levels; the measured gap sits between 0 and 7.
GROOVE_MIN_DEPTH_FRAC = 0.025
#: Flank distance at which the half-depth level for the core width is taken.
GROOVE_WIDTH_FLANK_MM = 1.5

#: Black top-hat radius for hair-scale dark structures, mm. Fills (and so
#: detects) structures narrower than about twice this — hairs, not the
#: ≥ `WRINKLE_WIDTH_RANGE_MM[0]` grooves being looked for. Floored to whole
#: pixels; when it rounds below one pixel a hair cannot be resolved at all
#: and the regional gate is skipped rather than faked.
HAIR_SCALE_MM = 0.15
#: Top-hat contrast (as a fraction of the local closed level) that calls a
#: pixel hair. A black hair on skin is 0.4-0.6; a groove's shadow 0.1-0.2.
HAIR_CONTRAST_MIN = 0.25
#: Window for the regional hair fraction, mm, and the ceiling above which
#: a line is considered to run through hair-covered skin.
HAIR_REGION_WINDOW_MM = 15.0
HAIR_REGION_DENSITY_MAX = 0.03

# ── the FINE tier ─────────────────────────────────────────────────────────
#
# Every gate that made the coarse layer trustworthy excludes, by design, the
# lines a zoomed photo shows by the hundred under the eye and on the cheek:
# they are narrower than 0.3 mm, shorter than 4 mm, fainter than 40 grey
# levels, packed closer than the 1–3 mm groove flanks, and too short to
# carry four control points 2.5 mm apart. They are not noise — they are the
# early wrinkles a clinician (and every competitor overlay) shows — but they
# are a different SCALE, so they get their own parameter set for the same
# detector rather than a loosened coarse one. Ridge widths, floors and
# flanks all shrink together; the skin-brightness and hair-density gates
# stay, and the eye/brow exclusion is grown (`stage.FINE_LINE_EXCLUDE_
# PARTS_MM`) because a lash IS a 0.06 mm line.
FINE_LINE_WIDTH_RANGE_MM = (0.10, 0.35)
FINE_LINE_RIDGE_THRESHOLD = 18.0
FINE_LINE_MIN_LENGTH_MM = 1.5
FINE_LINE_MIN_CORE_WIDTH_MM = 0.06
FINE_LINE_CONTROL_SPACING_MM = 0.75
FINE_LINE_MIN_CONTROL_POINTS = 3
FINE_LINE_GROOVE_FLANKS_MM: tuple[float, ...] = (0.25, 0.4, 0.6)
FINE_LINE_GROOVE_CENTRE_SEARCH_MM = 0.15
FINE_LINE_GROOVE_WIDTH_FLANK_MM = 0.5
FINE_LINE_GROOVE_HALF_MM = 1.2


def groove_profile(gray: np.ndarray, path_rc: np.ndarray, *,
                   px_per_mm: float,
                   flank_distances_mm: Sequence[float] = GROOVE_FLANK_DISTANCES_MM,
                   centre_search_mm: float = GROOVE_CENTRE_SEARCH_MM,
                   width_flank_mm: float = GROOVE_WIDTH_FLANK_MM,
                   half_mm: float = GROOVE_PROFILE_HALF_MM,
                   ) -> tuple[float, float] | None:
    """Median transverse intensity profile of a path, reduced to two
    physical numbers: (depth_frac, core_width_mm).

    `depth_frac` is how far below the DARKER of its two flanks the groove
    bottom sits, as a fraction of that flank level — positive for a valley,
    negative for a step edge — taken at the best of `flank_distances_mm`.
    `core_width_mm` is the dark core's width at half depth, with the half
    level set from the flanks at `width_flank_mm`. Returns None for a path
    too short to have a tangent. The distances are parameters because the
    fine tier's lines sit 0.5–1 mm apart: a 1 mm "flank" lands on the
    neighbouring line and a 0.5 mm centre search jumps to it."""
    from scipy.ndimage import map_coordinates

    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 2:
        return None
    tangent = np.gradient(pts, axis=0)
    tangent /= (np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)

    step = float(GROOVE_PROFILE_STEP_MM)
    offsets_mm = np.arange(-half_mm, half_mm + 1e-9, step)
    g = np.asarray(gray, dtype=np.float64)
    # One interpolation call for every (point, offset) pair instead of one
    # per offset: bit-identical values (each sample is interpolated on its
    # own either way), ~100x fewer calls — the fine tier profiles thousands
    # of paths per pose.
    # Same association as the per-offset form, `normal * o * px_per_mm`
    # (left to right), so the coordinates — and therefore the interpolation
    # weights — round to the same bits.
    rows = pts[:, 0][:, None] + normal[:, 0][:, None] * offsets_mm[None, :] * px_per_mm
    cols = pts[:, 1][:, None] + normal[:, 1][:, None] * offsets_mm[None, :] * px_per_mm
    profile = map_coordinates(g, [rows.ravel(), cols.ravel()],
                              order=1, mode="nearest").reshape(rows.shape)
    prof = np.median(profile, axis=0)          # one profile for the whole line
    n = len(prof)
    mid = n // 2
    search = int(round(centre_search_mm / step))
    lo, hi = max(0, mid - search), min(n, mid + search + 1)
    core = lo + int(np.argmin(prof[lo:hi]))
    centre = float(prof[core])

    depth = -np.inf
    for d_mm in flank_distances_mm:
        k = int(round(d_mm / step))
        a, b = float(prof[min(core + k, n - 1)]), float(prof[max(core - k, 0)])
        darker_flank = min(a, b)
        depth = max(depth, (darker_flank - centre) / max(darker_flank, 1.0))

    k = int(round(width_flank_mm / step))
    flank = 0.5 * (float(prof[min(core + k, n - 1)]) + float(prof[max(core - k, 0)]))
    half = centre + 0.5 * (flank - centre)
    i = core
    while i > 0 and prof[i] < half:
        i -= 1
    j = core
    while j < n - 1 and prof[j] < half:
        j += 1
    return float(depth), float((j - i) * step)


def hair_region_density(gray: np.ndarray, face: np.ndarray, *,
                        px_per_mm: float) -> np.ndarray | None:
    """Fraction of FACE pixels within `HAIR_REGION_WINDOW_MM` that are
    hair-scale dark structures (black top-hat at `HAIR_SCALE_MM`, contrast
    ≥ `HAIR_CONTRAST_MIN`). Normalised by the face fraction in the window so
    the mask edge does not dilute it. None when a hair is sub-pixel at this
    scale — the gate cannot be evaluated and must not pretend to be."""
    r = int(math.floor(HAIR_SCALE_MM * float(px_per_mm)))
    if r < 1:
        return None
    face_b = np.asarray(face, dtype=bool)
    g = np.asarray(gray, dtype=np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
    contrast = (closed - g) / np.maximum(closed, 1.0)
    hair = ((contrast >= HAIR_CONTRAST_MIN) & face_b).astype(np.float32)
    k = int(round(HAIR_REGION_WINDOW_MM * float(px_per_mm))) | 1
    num = cv2.blur(hair, (k, k))
    den = cv2.blur(face_b.astype(np.float32), (k, k))
    return num / np.maximum(den, 1e-6)


# ── the fine tier's PERIORBITAL threshold ───────────────────────────────────
#
# "Does it zoom on each part?" — the detector already runs on native pixels
# with mm-stated filters and per-2 mm CLAHE, so resolution is not what a
# region lacks. What a region can lack is the right THRESHOLD, and the one
# region where the measurement says so is around the eyes. Measured on the
# six calibration faces (one-off probe scripts, not shipped): at 14 instead of 18 the under-eye creases and the crow's-feet
# fan gain lines that follow the skin's real creases — periorbital skin is
# the thinnest on the face and its fine lines are the faintest — while the
# temple stays clean and brow/lash hair stays untraced (the eye exclusion
# and the hair gate hold). Elsewhere 14 mostly adds pore chains on smooth
# cheeks and chins, and a threshold scaled from the response's own local
# level (tried first) lowers itself exactly there — it equalises density
# rather than measuring skin — so it was not shipped.
#
# The map is anatomical and fixed: `FINE_LINE_PERIORBITAL_THRESHOLD` at the
# eye's edge, rising linearly to the base over `FINE_LINE_PERIORBITAL_
# RADIUS_MM`, the base everywhere beyond. A ramp rather than a step, so a
# line crossing the radius is not cut at an invisible border. Built from
# the eye masks the stage already projects for the exclusion, on the same
# grid the detector thresholds. The coarse tier keeps its single 40: every
# score is built on it.
FINE_LINE_PERIORBITAL_THRESHOLD = 14.0
#: Distance from the eye at which the threshold is back to the base, mm —
#: the reach of the crow's-feet fan and the under-eye creases on the
#: calibration faces (15–20 mm), with margin.
FINE_LINE_PERIORBITAL_RADIUS_MM = 25.0


def periorbital_threshold_map(eye_mask: np.ndarray, *, px_per_mm: float, base: float,
                              near: float, radius_mm: float = FINE_LINE_PERIORBITAL_RADIUS_MM,
                              ) -> np.ndarray | None:
    """Per-pixel ridge threshold: `near` on the eye mask and at its edge,
    rising linearly to `base` at `radius_mm` from it, `base` beyond. None
    when the mask is empty (a bundle without eye parts keeps the single
    threshold) or when `near >= base` (nothing to lower)."""
    eye = np.asarray(eye_mask, dtype=bool)
    if not eye.any() or float(near) >= float(base) or radius_mm <= 0:
        return None
    # distance (px) from every pixel to the nearest eye pixel
    dist = cv2.distanceTransform((~eye).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64)
    frac = np.clip(dist / (float(radius_mm) * float(px_per_mm)), 0.0, 1.0)
    return float(near) + (float(base) - float(near)) * frac


def detect_lines_photo(
    photo: np.ndarray,
    face_mask: np.ndarray,
    zone_masks: dict[str, np.ndarray],
    *,
    px_per_mm: float,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None],
    exclude_mask: np.ndarray | None = None,
    min_length_mm: float = SPUR_PRUNE_MM,
    absolute_threshold: float = ABSOLUTE_RIDGE_THRESHOLD,
    min_skin_ratio: float | None = MIN_LINE_SKIN_RATIO,
    max_turn_deg: float = STRAIGHT_TRACE_MAX_TURN_DEG,
    metric: bool = True,
    groove_min_depth_frac: float | None = GROOVE_MIN_DEPTH_FRAC,
    min_core_width_mm: float | None = WRINKLE_WIDTH_RANGE_MM[0],
    hair_density_max: float | None = HAIR_REGION_DENSITY_MAX,
    widths_mm: tuple[float, float] = WRINKLE_WIDTH_RANGE_MM,
    control_spacing_mm: float = WRINKLE_CONTROL_SPACING_MM,
    min_control_points: int = MIN_CONTROL_POINTS,
    groove_flank_mm: Sequence[float] = GROOVE_FLANK_DISTANCES_MM,
    groove_centre_search_mm: float = GROOVE_CENTRE_SEARCH_MM,
    groove_width_flank_mm: float = GROOVE_WIDTH_FLANK_MM,
    groove_half_mm: float = GROOVE_PROFILE_HALF_MM,
    tier: str = "wrinkle",
    threshold_map: np.ndarray | None = None,
) -> list[WrinkleLine]:
    """Detect wrinkles on ONE source PHOTO, in photo space, and emit lines in
    atlas UV so the viewer draws them on the mesh unchanged.

    ---- why the photo and not the atlas -----------------------------------

    `detect_lines` reads the fused UV atlas: a JPEG-q92, mesh-projected,
    front-primary resample of the photos. Measured on a real capture with the
    identical filter, sigmas-in-mm and threshold, the source 12MP PPL photo
    carries roughly TWICE the ridge signal (response p90 43 vs 24). The atlas
    also stretches every profile-visible texel through a grazing front
    projection, which is why lateral cheek and jaw lines could not be found
    there at all. The 3D bake is the right place to DRAW a wrinkle and the
    wrong place to LOOK for one.

    ---- what is the same ---------------------------------------------------

    The ridge filter, the mm-stated sigmas, the absolute grey-level
    threshold, CLAHE, the skin-brightness gate, the length floor and the
    width/orientation measurements are `detect_lines`'s, unchanged — this is
    the same detector pointed at a better image, plus the tracer that stops
    destroying what it finds (`trace_polylines_straight`).

    ---- what is different --------------------------------------------------

    * Zones are voted in PHOTO space against `zone_masks` (the per-pose
      projections `stage.py` already builds for every other detector).
    * Each path point is mapped to atlas UV through `pixel_to_uv` — the same
      recon-time UV field that places lesion sprites on the mesh. A point
      that maps nowhere (off the observed surface) is dropped; a line left
      with fewer than `MIN_CONTROL_POINTS` mapped points is dropped whole.
    * `length` is measured in PHOTO pixels / `px_per_mm`, i.e. millimetres
      on the device's own calibrated image plane — not from UV distance,
      whose relation to mm varies across the atlas.
    * Severity is ALWAYS response-sourced. There is no mesh here to read a
      depth from, and per the user this FLAME-fit mesh is not sensitive
      enough to carry one anyway: on the same scan half the depth-sourced
      lines reported `depth_mean == 0.0` exactly and were forced to severity
      1.0 — a failed measurement reported as "flat skin".

    ---- what is new: three physical gates ----------------------------------

    Every traced line must then look like a groove, not merely a dark line
    (see the "photo-path physical gates" block above for the measurements):
    darker than BOTH flanks (`groove_min_depth_frac`), a dark core at least
    `min_core_width_mm` wide, and not running through hair-covered skin
    (`hair_density_max`). Each is a measurement on the raw photo with a
    stated threshold; pass None to switch one off.

    `metric` says whether `px_per_mm` was MEASURED (the device's calibrated
    photo scale) or is the nominal 150 mm face. The detector needs a scale
    either way — sigmas and floors are stated in mm — but a nominal one must
    not relabel lengths as millimetres (`path_length_uv`'s contract, and
    `stage.py`'s long note on it): lengths are reported as "relative" then.

    `exclude_mask` (brows, lashes, lips) is subtracted from `face_mask`
    before detection, mirroring what `stage.py` does for the atlas path.

    ---- the fine tier --------------------------------------------------------

    The same function traces the FINE lines too — `widths_mm`,
    `control_spacing_mm`, `min_control_points` and the `groove_*`
    distances are what change (see the `FINE_LINE_*` constants for the
    values and why each one shrinks together); `tier` is stamped on every
    line so the two passes stay tellable apart downstream.

    ---- a threshold MAP ------------------------------------------------------

    `threshold_map`, a full-frame float array of the photo's shape, replaces
    the single `absolute_threshold` pixel by pixel (`periorbital_threshold_
    map` builds the fine tier's). Left None (the coarse tier, and the fine
    tier on a bundle without eye parts), the one absolute threshold applies
    exactly as before.
    """
    face = np.asarray(face_mask, dtype=bool)
    if exclude_mask is not None:
        face = face & ~np.asarray(exclude_mask, dtype=bool)
    if not face.any():
        return []
    sigmas = sigmas_for_widths_mm(px_per_mm, widths_mm)

    # CLAHE runs on the FULL frame — its tile grid is sized from the image
    # width, so equalising a crop would shift every tile boundary and move
    # the numbers. It is also cheap. Everything after it is cropped to the
    # face's bounding box: the ridge filter, the pure-python skeletonize and
    # the tracer were paying for the ~60% of a 12 MP capture that is chin
    # rest and background (17% of the analysis stage, as profiled).
    # The margin makes the crop EXACT, not approximate: it covers the widest
    # thing any retained pixel can see — the hair-density box window
    # (HAIR_REGION_WINDOW_MM), which dwarfs the ridge footprint (4·sigma)
    # and the groove flanks (GROOVE_PROFILE_HALF_MM). `absolute_ridge_
    # response` fills outside-face with the face median and zeroes its
    # output there, so no in-face value can depend on anything beyond that
    # margin. Verified by re-running the full stage on a real capture's
    # bundle and diffing the complete analysis JSON.
    gray = clahe_face(photo, face)
    raw_gray_full = to_gray_u8(photo).astype(np.float64)

    _ys, _xs = np.nonzero(face.any(axis=1)), np.nonzero(face.any(axis=0))
    _margin = int(math.ceil(px_per_mm * (HAIR_REGION_WINDOW_MM / 2.0 + 2.0))) + 8
    _y0 = max(0, int(_ys[0][0]) - _margin); _y1 = min(face.shape[0], int(_ys[0][-1]) + 1 + _margin)
    _x0 = max(0, int(_xs[0][0]) - _margin); _x1 = min(face.shape[1], int(_xs[0][-1]) + 1 + _margin)
    face = face[_y0:_y1, _x0:_x1]
    gray = gray[_y0:_y1, _x0:_x1]
    raw_gray = raw_gray_full[_y0:_y1, _x0:_x1]
    zone_masks = {zid: np.asarray(m)[_y0:_y1, _x0:_x1] for zid, m in zone_masks.items()}
    if threshold_map is not None:
        if np.asarray(threshold_map).shape != photo.shape[:2]:
            raise ValueError("threshold_map must have the photo's shape")
        threshold_map = np.asarray(threshold_map, dtype=np.float64)[_y0:_y1, _x0:_x1]
    _pixel_to_uv_full = pixel_to_uv
    def pixel_to_uv(x: float, y: float):  # crop-frame -> full-frame
        return _pixel_to_uv_full(x + _x0, y + _y0)
    h, w = face.shape

    response = absolute_ridge_response(gray, face, sigmas)
    if threshold_map is not None:
        skeleton = skeletonize(response > threshold_map)
    else:
        skeleton = skeletonize(response > float(absolute_threshold))

    skin_floor = None
    if min_skin_ratio is not None:
        skin_floor = float(min_skin_ratio) * float(np.median(raw_gray[face]))
    hair_density = None
    if hair_density_max is not None:
        hair_density = hair_region_density(raw_gray, face, px_per_mm=px_per_mm)

    min_length_px = max(1.0, float(min_length_mm) * float(px_per_mm))
    skeleton = prune_spurs(skeleton, min_length_px=min_length_px)
    raw_paths = trace_polylines_straight(skeleton, max_turn_deg=max_turn_deg)
    face_p99 = float(np.percentile(response[face], 99))

    length_units = "mm" if metric else "relative"
    lines: list[WrinkleLine] = []
    for raw in raw_paths:
        raw_arr = np.asarray(raw, dtype=np.float64)
        if len(raw_arr) < 2:
            continue
        raw_len_px = float(np.linalg.norm(np.diff(raw_arr, axis=0), axis=1).sum())
        if raw_len_px < min_length_px:
            continue
        smoothed_whole = fit_smooth_path(
            raw, control_spacing_px=float(control_spacing_mm) * float(px_per_mm))
        if len(smoothed_whole) < 2:
            continue
        # A corner is measured HERE, in photo space where angles are true —
        # not later in atlas UV, where a side pose's cheek is stretched and a
        # gentle bend reads as a kink (see `stage.py`'s note at the UV-space
        # `drop_kinked_lines` call).
        for smoothed in split_at_corners(smoothed_whole, max_turn_deg=MAX_LINE_TURN_DEG):
            line = _photo_line(
                smoothed, photo_shape=(h, w), zone_masks=zone_masks, raw_gray=raw_gray,
                skin_floor=skin_floor, groove_min_depth_frac=groove_min_depth_frac,
                min_core_width_mm=min_core_width_mm, hair_density=hair_density,
                hair_density_max=hair_density_max, px_per_mm=px_per_mm,
                min_length_px=min_length_px, pixel_to_uv=pixel_to_uv, response=response,
                face_p99=face_p99, length_units=length_units,
                min_control_points=min_control_points,
                groove_kw={"flank_distances_mm": tuple(groove_flank_mm),
                           "centre_search_mm": groove_centre_search_mm,
                           "width_flank_mm": groove_width_flank_mm,
                           "half_mm": groove_half_mm},
                tier=tier)
            if line is not None:
                lines.append(line)
    return lines


def _photo_line(
    smoothed: np.ndarray, *, photo_shape: tuple[int, int], zone_masks: dict[str, np.ndarray],
    raw_gray: np.ndarray, skin_floor: float | None, groove_min_depth_frac: float | None,
    min_core_width_mm: float | None, hair_density: np.ndarray | None,
    hair_density_max: float | None, px_per_mm: float, min_length_px: float,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None],
    response: np.ndarray, face_p99: float, length_units: str,
    min_control_points: int = MIN_CONTROL_POINTS,
    groove_kw: dict[str, Any] | None = None,
    tier: str = "wrinkle",
) -> WrinkleLine | None:
    """One smoothed photo-space path through every gate, to a WrinkleLine
    in atlas UV — or None. The body of `detect_lines_photo`'s loop, split
    out so a path cut at a corner runs the identical gauntlet per piece."""
    from scipy.ndimage import map_coordinates

    h, w = photo_shape
    if len(smoothed) < 2:
        return None
    if float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum()) < min_length_px:
        return None
    zone = _zone_of_photo_path(smoothed, zone_masks)
    if zone is None:
        return None
    rr_i = np.clip(np.rint(smoothed[:, 0]), 0, h - 1).astype(int)
    cc_i = np.clip(np.rint(smoothed[:, 1]), 0, w - 1).astype(int)
    if skin_floor is not None and float(np.median(raw_gray[rr_i, cc_i])) < skin_floor:
        return None   # eyelash / brow hair / lid margin, not a skin groove

    if groove_min_depth_frac is not None or min_core_width_mm is not None:
        prof = groove_profile(raw_gray, smoothed, px_per_mm=px_per_mm, **(groove_kw or {}))
        if prof is None:
            return None
        depth_frac, core_width_mm = prof
        if groove_min_depth_frac is not None and depth_frac < groove_min_depth_frac:
            return None   # a step edge (mask boundary, chin rest), not a valley
        if min_core_width_mm is not None and core_width_mm < min_core_width_mm:
            return None   # a single hair, narrower than any groove looked for
    if hair_density is not None and hair_density_max is not None:
        local_hair = map_coordinates(hair_density, [smoothed[:, 0], smoothed[:, 1]],
                                     order=1, mode="nearest")
        if float(np.median(local_hair)) > hair_density_max:
            return None   # beard / brow: skin under hair is not assessable

    # Photo pixel -> atlas UV, point by point. `pixel_to_uv` takes (x, y).
    uv_pts: list[tuple[float, float]] = []
    for r, c in smoothed:
        uv = pixel_to_uv(float(c), float(r))
        if uv is not None:
            uv_pts.append((float(uv[0]), float(uv[1])))
    if len(uv_pts) < min_control_points:
        return None
    path_uv = np.asarray(uv_pts, dtype=np.float64)

    length_mm = float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum()) / float(px_per_mm)
    width_px = line_width_fwhm(response, smoothed)
    width = (float(width_px) / float(px_per_mm)) if width_px is not None else None
    orientation = path_orientation_deg(smoothed)
    resp_vals = map_coordinates(response, [smoothed[:, 0], smoothed[:, 1]],
                                 order=1, mode="nearest")
    norm_resp = normalise_response(resp_vals, face_p99)

    slug, name_en, name_vi = classify_name(zone, orientation)
    path_uv_t = tuple((float(u), float(v)) for u, v in path_uv)
    return WrinkleLine(
        id=line_id(zone, path_uv_t), name=name_en, name_vi=name_vi, slug=slug,
        zone=zone, path_uv=path_uv_t,
        length=length_mm, length_units=length_units,
        width=width, width_units=(length_units if width is not None else None),
        orientation_deg=float(orientation),
        depth_mean=None, depth_max=None, depth_units=None,
        severity=float(to_line_severity(norm_resp, metric=False)),
        severity_source="response",
        confidence=float(max(0.05, norm_resp)), dynamic=False,
        tier=tier,
    )


def uv_to_rc(path_uv: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """UV -> raster (row, col). The exact inverse of `rc_to_uv`.

    Written as its own function rather than inlined at the one call site so
    the round trip is testable: a v-flip here is invisible on a symmetric
    fixture and puts forehead lines on the chin on a real face.
    """
    h, w = shape
    uv = np.asarray(path_uv, dtype=np.float64).reshape(-1, 2)
    col = uv[:, 0] * max(w - 1, 1)
    row = (1.0 - uv[:, 1]) * max(h - 1, 1)
    return np.stack([row, col], axis=1)


# ── shallow furrows: the EARLY lines a ridge filter structurally cannot see ──
#
# A Frangi ridge filter looks for a groove: a sharp local minimum with strong
# transverse curvature. An early forehead line is not that — it is a BROAD,
# SHALLOW undulation several millimetres wide with very little amplitude, and
# curvature is precisely the property it lacks. Mapping the horizontal ridge
# response over a real forehead whose owner could plainly see two faint
# furrows returned the hairline, the brows and pore speckle — and nothing at
# the furrows, at every scale from 0.4 mm to 9 mm. Lowering the threshold only
# admitted noise and link artefacts. It is a category error, not a tuning
# problem, so this is a separate detector rather than another parameter.
#
# What it measures instead is local contrast at ONE scale — closer to how a
# clinician's eye picks the furrow out: band-pass away both the pore texture
# (below the furrow's width) and the broad lighting gradient (above it), smear
# along the direction the furrow is expected to run so an undirected speckle
# averages out while a real furrow reinforces, then keep only shapes that are
# genuinely long and flat.
#
# Clinically this is the most valuable class for a prevention conversation:
# visible to an instrument before the person notices it in a mirror.

#: Furrow widths (mm) the band-pass is tuned to pass.
SHALLOW_FURROW_WIDTH_MM = (1.5, 5.0)
#: Darkest share of the region treated as CANDIDATE furrow. On its own this
#: is a relative gate — it always selects something, even on featureless
#: skin — so it only nominates candidates; `SHALLOW_FURROW_MIN_DEPTH_GREY`
#: decides whether any of them is real.
SHALLOW_FURROW_PERCENTILE = 10.0

#: Absolute band amplitude (grey levels) a candidate must reach to count.
#:
#: This is what lets the detector answer "no furrows here". Percentile
#: selection alone reintroduces exactly the flaw that made the original
#: wrinkle detector invent lines on smooth skin — and did: raising the
#: percentile from 6 to 10 to reach a real forehead furrow immediately made
#: featureless skin report one too, which the smooth-skin test caught.
#: Measured, the two are 40x apart: featureless skin's darkest 10% has a band
#: depth of 0.06 grey, a genuine shallow furrow 2.4. Anywhere in between
#: separates them; this sits an order of magnitude above the noise and well
#: below a real furrow.
SHALLOW_FURROW_MIN_DEPTH_GREY = 0.8
#: Smoothing length ALONG the expected direction, in mm.
SHALLOW_FURROW_SMOOTH_MM = 8.0
#: A furrow must be at least this long, and this many times longer than thick.
SHALLOW_FURROW_MIN_LENGTH_MM = 12.0
SHALLOW_FURROW_MIN_ELONGATION = 3.0
#: Most faces carry a handful of forehead lines, not dozens.
SHALLOW_FURROW_MAX_COUNT = 6
#: Inward margin (mm) trimmed off the region before band-passing.
#:
#: A band-pass reads ANY hard boundary as a furrow, so the edge of the region
#: — and especially the hairline above the forehead — lights up harder than
#: real skin does. Measured: with no margin, 100% of the detected signal sat
#: in the top quarter of the forehead box against the hairline, at every band
#: scale from 1.5 mm to 16 mm, and the two "furrows" reported were that
#: boundary. Trimming the margin moves detection onto the mid-forehead where
#: the real furrows are. Same failure the ridge pass has at the face-mask
#: edge (`stage.WRINKLE_BOUNDARY_MARGIN_FRAC`), for the same reason.
SHALLOW_FURROW_EDGE_MARGIN_MM = 5.0
#: A forehead furrow commonly fades at the midline and reads as two bands.
#: Rejoin pieces separated by up to this gap so its reported length is the
#: length of the wrinkle, not of whichever half was darker.
SHALLOW_FURROW_LINK_GAP_MM = 25.0
#: Severity ceiling. These are shallow BY DEFINITION — reporting one as severe
#: would misrepresent an early line as an established fold.
SHALLOW_FURROW_MAX_SEVERITY = 3.0


def _band_centreline(rows: np.ndarray, cols: np.ndarray,
                      bins: int = 24) -> np.ndarray:
    """Centre-line through a furrow band, as an (N,2) rc path.

    PCA gives the band's own long axis, so this works whatever direction the
    furrow runs; points are then binned along that axis and averaged across
    it. Averaging across the band is what makes the result a LINE rather than
    the blob's outline — a furrow's centre is what a clinician would draw.
    """
    pts = np.stack([rows.astype(np.float64), cols.astype(np.float64)], axis=1)
    centre = pts.mean(axis=0)
    centred = pts - centre
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    t = centred @ axis
    order = np.argsort(t)
    t_sorted, pts_sorted = t[order], pts[order]
    edges = np.linspace(t_sorted[0], t_sorted[-1], max(2, bins) + 1)
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (t_sorted >= lo) & (t_sorted <= hi)
        if sel.any():
            out.append(pts_sorted[sel].mean(axis=0))
    return np.asarray(out, dtype=np.float64)


def detect_shallow_furrows(
    atlas: np.ndarray, face_mask: np.ndarray, zone_masks: dict[str, np.ndarray],
    *, px_per_mm: float, orientation_deg: float = 0.0,
    width_range_mm: tuple[float, float] = SHALLOW_FURROW_WIDTH_MM,
    percentile: float = SHALLOW_FURROW_PERCENTILE,
    smooth_mm: float = SHALLOW_FURROW_SMOOTH_MM,
    min_length_mm: float = SHALLOW_FURROW_MIN_LENGTH_MM,
    min_elongation: float = SHALLOW_FURROW_MIN_ELONGATION,
    max_count: int = SHALLOW_FURROW_MAX_COUNT,
    edge_margin_mm: float = SHALLOW_FURROW_EDGE_MARGIN_MM,
    furrow_link_gap_mm: float = SHALLOW_FURROW_LINK_GAP_MM,
    min_depth_grey: float = SHALLOW_FURROW_MIN_DEPTH_GREY,
    uv_per_mm: float | None = None,
) -> list[WrinkleLine]:
    """Broad shallow furrows as `WrinkleLine`s, so they travel every path a
    detected line already does (tubes, hover, raster, naming).

    `px_per_mm` is the ATLAS's own px-per-mm — this detector reasons in real
    widths, not image fractions. `orientation_deg` is the direction the
    furrows are expected to run in this region (0 = horizontal, this
    module's convention), used for the directional smear.
    """
    m = np.asarray(face_mask, dtype=bool)
    if not m.any() or px_per_mm <= 0:
        return []
    # Keep off the region's own edge — see SHALLOW_FURROW_EDGE_MARGIN_MM.
    margin_px = int(round(edge_margin_mm * px_per_mm))
    if margin_px >= 1:
        k = 2 * margin_px + 1
        eroded = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        if eroded.any():          # never erode a small region out of existence
            m = eroded
    # float32, deliberately: OpenCV's 64F Gaussian path is neither SIMD nor
    # threaded, and at this atlas size with s_hi ~ 68 px one blur measured
    # 34 s in float64 against 9 s in float32. Two sigmas over
    # two zones made this pass most of the analysis stage's wall time on
    # every scan. A blur of 0-255 values loses nothing to 24-bit mantissas.
    gray = to_gray_u8(atlas).astype(np.float32)
    gray = np.where(m, gray, np.float32(np.median(gray[m])))

    lo_mm, hi_mm = width_range_mm
    s_lo = max(1.0, lo_mm * px_per_mm / 2.0)
    s_hi = max(s_lo + 1.0, hi_mm * px_per_mm / 2.0)
    band = (cv2.GaussianBlur(gray, (0, 0), s_lo)
            - cv2.GaussianBlur(gray, (0, 0), s_hi)).astype(np.float64)

    # Smear ALONG the furrow. Built as a rotated 1-D kernel so any orientation
    # works, not just the horizontal case that happens to be the common one.
    length = max(3, int(round(smooth_mm * px_per_mm)) | 1)
    k = _line_kernel(orientation_deg, length).astype(np.float64)
    k /= max(k.sum(), 1.0)
    band = cv2.filter2D(band, -1, k)

    vals = band[m]
    if vals.size == 0:
        return []
    dark = m & (band < float(np.percentile(vals, percentile)))
    if not dark.any():
        return []

    n, lbl, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    min_len_px = min_length_mm * px_per_mm
    cands: list[tuple[float, np.ndarray]] = []
    for i in range(1, n):
        w = float(stats[i, cv2.CC_STAT_WIDTH])
        h = float(stats[i, cv2.CC_STAT_HEIGHT])
        long_side, short_side = max(w, h), max(min(w, h), 1.0)
        if long_side < min_len_px or long_side < min_elongation * short_side:
            continue
        rows, cols = np.where(lbl == i)
        path = _band_centreline(rows, cols)
        if len(path) < 2:
            continue
        depth = float(-np.median(band[rows, cols]))   # furrows are dark here
        if depth < min_depth_grey:
            continue        # within noise — this region has no furrow here
        cands.append((depth, path))

    # A forehead furrow is usually ONE wrinkle that reads as two bands,
    # because the frontalis is quiet at the midline and the furrow fades
    # there. Reporting the halves separately understates its length — the
    # number a clinician actually reads — so rejoin collinear pieces, the
    # same repair `link_collinear_paths` performs for traced ridges.
    if len(cands) > 1:
        by_path = {id(p): d for d, p in cands}
        joined = link_collinear_paths(
            [[(float(r), float(c)) for r, c in p] for _, p in cands],
            max_gap_px=furrow_link_gap_mm * px_per_mm, max_angle_deg=25.0)
        if len(joined) < len(cands):
            rebuilt = []
            for p in joined:
                arr = np.asarray(p, dtype=np.float64)
                rr = np.clip(np.rint(arr[:, 0]), 0, m.shape[0] - 1).astype(int)
                cc = np.clip(np.rint(arr[:, 1]), 0, m.shape[1] - 1).astype(int)
                rebuilt.append((float(-np.median(band[rr, cc])), arr))
            cands = rebuilt
        del by_path

    cands.sort(key=lambda t: (-t[0], t[1][0, 0], t[1][0, 1]))
    h_img, w_img = m.shape
    scale = uv_per_mm if uv_per_mm is not None else lesions.RELATIVE_UV_PER_MM
    out: list[WrinkleLine] = []
    peak = max((d for d, _ in cands), default=0.0)
    for depth, path in cands[:max_count]:
        path_uv = rc_to_uv(path, (h_img, w_img))
        zone = assign_line_zone(path_uv, zone_masks)
        if zone is None:
            continue
        length_v, length_units = path_length_uv(path_uv, px_per_mm=uv_per_mm)
        if length_v < min_length_mm and length_units == "mm":
            continue
        orientation = path_orientation_deg(path)
        slug, name, name_vi = classify_name(zone, orientation)
        norm = float(np.clip(depth / peak, 0.0, 1.0)) if peak > 0 else 0.0
        severity = min(to_line_severity(norm, metric=False), SHALLOW_FURROW_MAX_SEVERITY)
        # Plain Python floats, never numpy — `rc_to_uv` hands back an ndarray,
        # and a numpy scalar in here breaks `json.dumps` at the API boundary
        # and dataclass equality (hence determinism) everywhere else. Same
        # conversion `detect_lines` applies for the same reason.
        path_uv_t = tuple((float(u), float(v)) for u, v in path_uv)
        out.append(WrinkleLine(
            id=line_id(zone, path_uv_t), name=name, name_vi=name_vi, slug=slug,
            zone=zone, path_uv=path_uv_t, length=float(length_v),
            length_units=length_units, width=None, width_units=None,
            orientation_deg=float(orientation), depth_mean=None, depth_max=None,
            depth_units=None, severity=float(severity), severity_source="response",
            confidence=float(max(0.05, norm)), dynamic=False, bands_provisional=True))
    return out


# ── the nasolabial fold: anchored, not searched ─────────────────────────
#
# The fold is the one line on the face a person can check in their own
# mirror, so a mark in the wrong place discredits the whole report. A generic
# search over the cheek zone did exactly that: the zone spans the entire
# cheek, the strongest ridge in it is often somewhere mid-cheek, and the
# detector happily labelled that a nasolabial fold several centimetres from
# the real one. The fix is not a better threshold — it is refusing to look
# outside the anatomy.
#
# Three things make this fold different from every other line here, and all
# three are exploited below:
#   * its ENDPOINTS are anatomy, not discovery — it runs from the nose ala to
#     just lateral of the mouth corner;
#   * there is exactly ONE per side, never a family;
#   * it is a fold between two volumes (cheek pad against upper lip), so it is
#     a wide 1-3 mm groove, an order of magnitude broader than a crow's foot.
# Measured on a real scan at that scale, the corridor carries 2.2-2.4x the
# ridge response of the cheek immediately beside it — the signal was never the
# problem, the search space was.

#: The corridor, per side, as a polyline in ATLAS UV.
#:
#: UV is canonical here: `texturing/flame_uv.py` reproduces one fixed FLAME
#: template and refuses to emit UVs unless the topology matches byte for byte,
#: so vertex i — and therefore UV (u, v) — is the same anatomical point on
#: every scan. That is what lets an anchor be a constant instead of a landmark
#: detector this pipeline does not have (`analysis/measure.py` documents the
#: same missing-landmark gap).
#:
#: MEASURED, not eyeballed. An earlier hand-placed version was rejected by a
#: clinician as "totally off": it began above the ala on the nasal sidewall
#: and ran nearly straight down, medial to the true fold.
#:
#: These come from the fold's own physics. The fold is a STEP (bright cheek
#: pad against shadowed lip unit), not a groove, so it was located by walking
#: a base curve from the ala to the mouth corner — both objectively locatable
#: — and, at each point, searching only PERPENDICULAR for the darkest
#: fold-scale shading. The perpendicular profile shows the signature clearly
#: on both sides: a minimum at -2 to -3 mm with the cheek bulge peaking at
#: +7 to +10 mm lateral. A 1-D perpendicular search cannot wander to the nose
#: or run medially down the face, which is how every free 2-D search failed.
#:
#: Still ONE face. They transfer by construction (canonical UV), but the
#: corridor stays wide so an imperfect anchor contains the fold.
NASOLABIAL_UV_ANCHORS: dict[str, tuple[tuple[float, float], ...]] = {
    "cheek_right": ((0.4246, 0.4892), (0.4177, 0.5084), (0.4122, 0.5291),
                    (0.4033, 0.5479), (0.4140, 0.5771)),
    "cheek_left": ((0.5662, 0.4998), (0.5824, 0.5127), (0.5936, 0.5291),
                   (0.5964, 0.5506), (0.5909, 0.5769)),
}

#: Groove width the fold is measured at, in mm — far broader than a wrinkle.
NASOLABIAL_WIDTH_MM = (1.0, 3.0)
#: How far either side of the anchor line the fold is allowed to be found.
NASOLABIAL_CORRIDOR_MM = 9.0
#: Mean ridge response the winning path must reach to be reported at all.
#: Below this the face has no fold here and the honest output is nothing.
#:
#: Calibrated against the NULL, not against the peak: running the same seam
#: search over a corridor shifted ~18 mm laterally onto plain cheek scored
#: 9.8 and 10.9, while the real fold scored 16.4 and 20.9. (An earlier value
#: of 30 was set from the corridor's p99 — the wrong statistic, since a path
#: mean includes the stretches where the fold fades out at its ends, and it
#: rejected both real folds.) Sits between the two populations, nearer the
#: null so a face with no fold stays silent.
#:
#: One face's separation is ~1.8x, which is real but not a wide margin —
#: worth re-checking on an older face with an established fold.
NASOLABIAL_MIN_RESPONSE = 14.0
#: Lateral movement allowed between adjacent samples, in corridor steps. Small
#: keeps the path smooth; a fold does not zigzag.
NASOLABIAL_MAX_STEP = 2


def _resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    """`count` evenly spaced points along a polyline."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    if t[-1] <= 0:
        return np.repeat(points[:1], count, axis=0)
    want = np.linspace(0.0, t[-1], count)
    return np.stack([np.interp(want, t, points[:, k]) for k in range(2)], axis=1)


def detect_nasolabial_folds(
    atlas: np.ndarray, face_mask: np.ndarray, zone_masks: dict[str, np.ndarray],
    *, px_per_mm: float,
    anchors: dict[str, tuple[tuple[float, float], ...]] | None = None,
    width_mm: tuple[float, float] = NASOLABIAL_WIDTH_MM,
    corridor_mm: float = NASOLABIAL_CORRIDOR_MM,
    min_response: float = NASOLABIAL_MIN_RESPONSE,
    max_step: int = NASOLABIAL_MAX_STEP,
    uv_per_mm: float | None = None,
) -> list[WrinkleLine]:
    """The nasolabial fold per side, or nothing.

    Finds the single best path THROUGH the corridor rather than the strongest
    response anywhere in it: the corridor is straightened into a band, and a
    dynamic program walks it end to end taking the strongest ridge at each
    step while limited to `max_step` of lateral movement. That yields one
    continuous, anatomically anchored line by construction — no fragments to
    stitch, no wandering, and exactly one fold per side, which is what the
    anatomy actually has.
    """
    from scipy.ndimage import map_coordinates

    m = np.asarray(face_mask, dtype=bool)
    if not m.any() or px_per_mm <= 0:
        return []
    h, w = m.shape
    gray = to_gray_u8(atlas).astype(np.float64)
    gray = np.where(m, gray, float(np.median(gray[m])))
    lo, hi = width_mm
    sigmas = tuple(float(np.clip(x * px_per_mm / 2.0, 1.0, 60.0))
                   for x in np.linspace(lo, hi, 3))
    resp = absolute_ridge_response(gray, m, sigmas)

    half = max(2, int(round(corridor_mm * px_per_mm / 2.0)))
    out: list[WrinkleLine] = []
    for zone, uv_pts in sorted((anchors or NASOLABIAL_UV_ANCHORS).items()):
        centre = np.array([uv_to_rc(np.asarray(uv_pts), (h, w))], dtype=np.float64)[0]
        n_samples = max(8, int(round(
            np.linalg.norm(np.diff(centre, axis=0), axis=1).sum() / 2.0)))
        centre = _resample_polyline(centre, n_samples)

        tang = np.gradient(centre, axis=0)
        tn = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = tang / np.clip(tn, 1e-9, None)
        nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)   # perpendicular

        offsets = np.arange(-half, half + 1, dtype=np.float64)
        rows = centre[:, None, 0] + nrm[:, None, 0] * offsets[None, :]
        cols = centre[:, None, 1] + nrm[:, None, 1] * offsets[None, :]
        band = map_coordinates(resp, [rows.ravel(), cols.ravel()],
                               order=1, mode="nearest").reshape(rows.shape)
        inside = map_coordinates(m.astype(np.float64), [rows.ravel(), cols.ravel()],
                                 order=0, mode="nearest").reshape(rows.shape) > 0.5
        band = np.where(inside, band, -1e6)      # never leave the face

        # DP along the corridor: strongest ridge, bounded lateral movement.
        best = band[0].copy()
        back = np.zeros(band.shape, dtype=np.int32)
        for i in range(1, len(band)):
            prev = best
            cand = np.full_like(prev, -np.inf)
            arg = np.zeros(prev.shape, dtype=np.int32)
            for d in range(-max_step, max_step + 1):
                shifted = np.roll(prev, d)
                if d > 0:
                    shifted[:d] = -np.inf
                elif d < 0:
                    shifted[d:] = -np.inf
                better = shifted > cand
                cand = np.where(better, shifted, cand)
                arg = np.where(better, np.arange(len(prev)) - d, arg)
            best = band[i] + cand
            back[i] = arg
        j = int(np.argmax(best))
        idx = [j]
        for i in range(len(band) - 1, 0, -1):
            j = int(back[i][j]); idx.append(j)
        idx = idx[::-1]

        strength = float(np.mean([band[i, k] for i, k in enumerate(idx)]))
        if strength < min_response:
            continue                     # this face has no fold here

        path_rc = np.stack([[rows[i, k] for i, k in enumerate(idx)],
                            [cols[i, k] for i, k in enumerate(idx)]], axis=1)
        path_rc = fit_smooth_path(
            path_rc, control_spacing_px=WRINKLE_CONTROL_SPACING_MM * px_per_mm)
        path_uv = rc_to_uv(path_rc, (h, w))
        length_v, length_units = path_length_uv(path_uv, px_per_mm=uv_per_mm)
        orientation = path_orientation_deg(path_rc)
        # Named directly, not via the orientation bucket: this detector finds
        # nasolabial folds by construction, and the fold's own angle lands in
        # the "vertical" bucket on many faces, which would rename it.
        slug, name, name_vi = _NAMED_PATTERNS[(zone, "diagonal")]
        path_uv_t = tuple((float(u), float(v)) for u, v in path_uv)
        out.append(WrinkleLine(
            id=line_id(zone, path_uv_t), name=name, name_vi=name_vi, slug=slug,
            zone=zone, path_uv=path_uv_t, length=float(length_v),
            length_units=length_units, width=None, width_units=None,
            orientation_deg=float(orientation), depth_mean=None, depth_max=None,
            depth_units=None,
            severity=float(to_line_severity(min(strength / 80.0, 1.0), metric=False)),
            severity_source="response",
            confidence=float(np.clip(strength / 80.0, 0.05, 1.0)),
            dynamic=False, bands_provisional=True))
    return out


#: Sharpest bend a single wrinkle may contain, in degrees.
#:
#: A wrinkle follows a muscle or skin-tension line; it does not turn a corner.
#: A corner means two different features were linked into one line — which is
#: exactly what `link_collinear_paths` will occasionally do when two creases
#: meet end to end at the outer canthus.
#:
#: Measured on a real scan: every genuine line bent 8-35 deg at most
#: (forehead 12.5, nasolabial 8.2, under-eye 9.5, good crow's feet 21-23),
#: while the one visibly-hooked crow's foot bent 56. The gap is wide enough
#: that the threshold is not delicate.
MAX_LINE_TURN_DEG = 45.0


def line_max_turn_deg(path: Sequence[Sequence[float]], span: int = 12) -> float:
    """Largest direction change along a path, comparing the heading `span`
    samples before a point against `span` samples after it.

    Measured over a WINDOW rather than between adjacent samples: adjacent
    samples are dominated by rasterisation jitter, while a real kink persists
    over a stretch of the line.
    """
    a = np.asarray(path, dtype=np.float64)
    if len(a) < 4:
        return 0.0
    span = max(2, min(span, len(a) // 4))
    worst = 0.0
    for i in range(span, len(a) - span):
        v1 = a[i] - a[i - span]
        v2 = a[i + span] - a[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        worst = max(worst, math.degrees(math.acos(c)))
    return worst


def drop_kinked_lines(lines: Sequence[WrinkleLine],
                       max_turn_deg: float = MAX_LINE_TURN_DEG) -> list[WrinkleLine]:
    """Drop lines containing a corner — see `MAX_LINE_TURN_DEG`."""
    return [ln for ln in lines
            if line_max_turn_deg(ln.path_uv) <= max_turn_deg]


def _sharpest_corner(a: np.ndarray, span: int) -> tuple[int, float]:
    """(index, degrees) of the sharpest turn, measured exactly as
    `line_max_turn_deg` does — one definition of "corner"."""
    worst_i, worst = -1, 0.0
    for i in range(span, len(a) - span):
        v1 = a[i] - a[i - span]
        v2 = a[i + span] - a[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = math.degrees(math.acos(c))
        if deg > worst:
            worst_i, worst = i, deg
    return worst_i, worst


def split_at_corners(path: Sequence[Sequence[float]],
                     max_turn_deg: float = MAX_LINE_TURN_DEG,
                     span: int = 12) -> list[np.ndarray]:
    """Cut a path at every corner sharper than `max_turn_deg` — the same
    window measurement as `line_max_turn_deg`, so a path this returns in
    one piece is exactly one `drop_kinked_lines` would keep.

    `drop_kinked_lines` DROPS such a line: "a corner means two different
    features were linked into one line". On the photo path the right
    answer to that diagnosis is to unlink them — each side of the corner
    is a feature the filter, the groove tests and the tracer all accepted,
    and the tracer is deliberately allowed to walk through a junction
    (`STRAIGHT_TRACE_MAX_TURN_DEG`), so throwing away both halves for the
    junction's sake deletes real wrinkles. Pieces shorter than the window
    cannot be measured and are returned as they are; the caller applies
    its own length floor."""
    a = np.asarray(path, dtype=np.float64)
    if len(a) < 4:
        return [a]
    eff_span = max(2, min(span, len(a) // 4))
    i, deg = _sharpest_corner(a, eff_span)
    if i < 0 or deg <= max_turn_deg:
        return [a]
    # the corner sample belongs to neither feature
    return split_at_corners(a[:i], max_turn_deg, span) + split_at_corners(a[i + 1:], max_turn_deg, span)


def _segments_cross(a0, a1, b0, b1) -> bool:
    def side(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = side(b0, b1, a0), side(b0, b1, a1)
    d3, d4 = side(a0, a1, b0), side(a0, a1, b1)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _paths_cross(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]],
                  step: int = 3) -> bool:
    """Do two polylines intersect? Subsampled — a crossing spans many samples,
    so every third is plenty and keeps this out of the quadratic trap."""
    def thin(p: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(p, dtype=np.float64)
        if len(arr) <= 3:
            return arr                    # already short — never thin it away
        out = arr[::step]
        if not np.array_equal(out[-1], arr[-1]):
            out = np.vstack([out, arr[-1]])   # the last segment still counts
        return out

    A, B = thin(a), thin(b)
    if len(A) < 2 or len(B) < 2:
        return False
    if (A[:, 0].max() < B[:, 0].min() or B[:, 0].max() < A[:, 0].min()
            or A[:, 1].max() < B[:, 1].min() or B[:, 1].max() < A[:, 1].min()):
        return False                      # bounding boxes disjoint
    for i in range(len(A) - 1):
        for j in range(len(B) - 1):
            if _segments_cross(A[i], A[i + 1], B[j], B[j + 1]):
                return True
    return False


def drop_crossing_lines(lines: Sequence[WrinkleLine]) -> list[WrinkleLine]:
    """Within one zone, two wrinkles never cross — so when two traced lines
    do, at least one of them is not a wrinkle. Keeps the stronger.

    Live evidence: the crow's feet came back with exactly one crossing pair on
    each side, drawn as an X over the outer canthus. Crow's feet RADIATE from
    the canthus; they cannot intersect. The orientation gate cannot catch this
    because the two lines have different angles and each is individually
    plausible — it is only the PAIR that is impossible.

    Scored by confidence x length: a long confident line beats a short one, so
    the survivor is the line the evidence actually supports.
    """
    keep: list[WrinkleLine] = []
    ordered = sorted(lines, key=lambda ln: (-(ln.confidence * ln.length), ln.id))
    for cand in ordered:
        if any(k.zone == cand.zone and _paths_cross(cand.path_uv, k.path_uv)
               for k in keep):
            continue
        keep.append(cand)
    # restore the caller's original ordering for anything that survived
    order = {id(ln): i for i, ln in enumerate(lines)}
    return sorted(keep, key=lambda ln: order.get(id(ln), 0))


def rasterise_lines(lines: Sequence[WrinkleLine], size: int, *,
                    width_px: float | None = None,
                    supersample: int = 4) -> np.ndarray:
    """Detected lines -> an 8-bit COVERAGE atlas (HxW uint8), ready to bake.

    This is the artifact that makes the vector layer a *layer*: written into
    the same UV atlas grid every other texture uses, it travels the existing
    `analysis_overlays` channel, binds as an ordinary analysis-regime texture
    and inherits the viewer's opacity slider and per-pose view blending with
    no new render path — which is why it ships before a Three.js tube layer
    rather than after it.

    COVERAGE, not colour, and this is deliberate: the client owns the severity
    ramp (`viewer/src/layers.ts`'s `DEFAULT_SEVERITY_PALETTE`). Baking a colour
    here would fork it, and the radar, the zone map and this layer would
    disagree about what grade 3 looks like — a second palette is exactly the
    failure to avoid. What ships is "how much line is at this texel"; what it
    LOOKS like stays one decision, made once, in the client.

    Anti-aliased by supersampled draw + area downsample rather than by
    `cv2.LINE_AA`: OpenCV's AA rasteriser is not guaranteed bit-identical
    across builds, and ground rule 5 (determinism — `test_wrinkles.py` runs
    the pipeline twice and diffs) applies to everything this module emits.
    Integer-coordinate drawing plus INTER_AREA is reproducible arithmetic.

    `width_px` is in FINAL atlas pixels and defaults to a fraction of the
    atlas size, so one call site serves 1024 previews and 4096 masters
    without a second parameter — a fixed pixel width would vanish at preview
    resolution, which is the tier the viewer binds first.
    """
    if size < 2:
        raise ValueError("size must be >= 2")
    ss = max(1, int(supersample))
    big = size * ss
    canvas = np.zeros((big, big), dtype=np.uint8)

    # 0.2% of the atlas edge — 2px at the 1024 preview tier, 8px at the 4096
    # master, i.e. the SAME fraction of the face at both, which is what keeps
    # the layer looking identical before and after the LOD upgrade. On a
    # ~150 mm face occupying most of the atlas that is roughly a 0.5 mm
    # stroke: inside the real 0.1-1.5 mm range a wrinkle occupies, so the
    # highlight reads as the feature rather than as chrome drawn over it.
    # The floor only binds below 512, where nothing renders anyway.
    w_final = float(width_px) if width_px is not None else max(1.0, size * 0.002)
    thickness = max(1, int(round(w_final * ss)))

    for line in lines:
        if not line.path_uv:
            continue
        rc = uv_to_rc(np.asarray(line.path_uv, dtype=np.float64), (big, big))
        # (col, row) for cv2, integer-rounded — see the determinism note above.
        pts = np.rint(rc[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 2:
            continue
        cv2.polylines(canvas, [pts], isClosed=False, color=255,
                      thickness=thickness, lineType=cv2.LINE_8)

    if ss == 1:
        return canvas
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
