# SPDX-License-Identifier: Apache-2.0
"""Shared lesion primitives — the shared lesion record and cross-scan
lesion identity. Consumed by the four blob-shaped concerns (pores, brown,
UV spots, porphyrin) and by cross-scan identity (brown, acne). It owns
exactly the pieces every concern needs in common, so no two concerns can
quietly reinvent — and diverge on — the same primitive:

  * `Lesion`           — the one record shape every lesion-type concern emits.
  * `detect_blobs`     — LoG blob detection + connected-component geometry.
  * `local_background` — large-sigma median background for spot concerns.
  * `robust_floor`     — the one noise-floor formula (median + k*MAD).
  * `match_lesions`    — cross-scan nearest-neighbour identity, zone-gated.
  * `assign_zone`      — UV centroid -> zone id.

This module does NOT decide what counts as a pore vs. a brown spot vs. a
porphyrin fleck: `polarity` / `scale_range_mm` / `min_area_mm2` /
`circularity_min` are all caller-supplied per concern (their values differ
per concern — no single default here could serve all four
callers honestly). It also never constructs a `Lesion` itself: `kind`,
`subtype`, `zone` and `centroid_uv` all require concern-specific
classification or a photo -> atlas-UV mapping this module doesn't have.

Design decisions worth flagging for the next reader
----------------------------------------------------
* **`Lesion.zone` is `str`, not an `int` zone code.** Every zone id in
  the actually-working system (`texturing.zones.ZONES`, and every consumer
  of it in `concerns.py` / `severity.py`) IS the zone's string `id`
  ("forehead", "cheek_left", ...) — there is no integer zone code anywhere
  in the working pipeline to type against. Resolved in favor of what the
  rest of the codebase actually does; same posture severity.py's own
  docstring already takes toward its own documented conflicts (see that
  file's header).

* **Units are always `'mm'` or `'relative'`**, never `'px'` — matches the
  vocabulary the concern payloads already use (`units: 'relative'` in the
  provenance block), so a caller can drop `detect_blobs`'s second return
  value straight into a concern's own provenance block with no translation.

* **The nominal px-per-mm fallback (`px_per_mm is None`).** `detect_blobs`
  and `local_background` still have to pick SOME pixel scale to size a
  physical-mm search band sensibly — "must work in relative units" is a
  requirement to keep working, not a license to stop being scale-aware —
  so both fall back to a px-per-mm implied by the mask's own pixel width
  over `NOMINAL_FACE_WIDTH_MM`, the same "~150mm face" assumption
  `concerns.py`'s own module docstring already leans on for its normalized
  pore scale. The returned geometry still comes back in pixels (`units =
  'relative'`) — the nominal assumption only sizes the search; it never
  launders into an mm claim (mm only when metric).

* **A lesion says which UV space it is in.** `Lesion.uv_space` +
  `match_lesions`' `uv_space_unverified` — see `UV_SPACE_ATLAS`'s own
  comment for why a record that cannot prove it is atlas-space must say
  so rather than let a cross-scan diff read as clinical progress.

* **`match_lesions`'s `px_per_mm` is a UV-space scale, not a raster one.**
  Matching happens on `centroid_uv` (normalized UV — resolution- and
  photo-independent, per that field's own docstring, the whole reason it
  exists), so the "2mm gate" has to become a UV-space distance, not
  a pixel one. Contract used here: `px_per_mm` means UV-distance-units per
  millimetre for this scan pair (`gate_uv = gate_mm * px_per_mm`) — the
  same "spatial units per physical mm" role `px_per_mm` plays everywhere
  else in this module, just expressed in the coordinate space this
  function actually searches. Deriving that number for a real scan pair
  (from each scan's own scale block plus the shared UV template's own
  geometry) is the CALLER's job — this module only consumes it, and
  documents the contract rather than guessing at a derivation it cannot
  verify from inside this module. When `px_per_mm` is None (no metric scale
  at all), the documented escape hatch applies ("gated at 2mm (metric) or
  the relative equivalent") via `RELATIVE_UV_PER_MM`, built on the same
  ~150mm-face approximation above.

* **Blob polarity and "peak" intensity.** `detect_blobs`'s LoG response is
  computed on `-field` for `polarity='dark'` so every downstream step only
  ever looks for BRIGHT blobs in a (possibly negated) working array — see
  `_log_response`. `peak_intensity` is reported on the ORIGINAL `field`,
  polarity-aware (the minimum for a dark blob, the maximum for a light
  one): "peak" means "the most extreme point of the signal this blob was
  defined by", not a raw max that would be meaningless for a dark dip.

* **Two-stage: LoG to LOCATE, Otsu to SIZE.** `concerns.py`'s own pore
  detector (`_local_maxima`) only ever needed a per-zone COUNT, so a bare
  local-maxima test sufficed there. Lesion records need actual blob
  geometry (area, diameter, circularity, boundary gradient), and a raw
  LoG-response threshold is the wrong tool for that: a filled disc's LoG
  zero-crossing sits measurably OUTSIDE its true edge (verified
  empirically while building this — a 6px-radius synthetic disc's raw
  response-threshold footprint came back ~2x its true area; not a bug,
  a known property of Laplacian-of-Gaussian filtering). So `detect_blobs`
  uses the (scale-stacked) LoG response, thresholded at `robust_floor`
  and run through `cv2.connectedComponentsWithStats`, only to LOCATE
  candidate seeds — the "Laplacian-of-Gaussian /
  connected-component" stage. Each seed's actual
  footprint is then refined by `_refine_blob_mask` (Otsu on the original
  field in a locally-padded crop), which recovered the true disc exactly
  in the same empirical check. A `claimed`-pixels dedup guards against two
  nearby seeds refining onto the same physical spot.

* **scipy is imported lazily, inside `local_background` only** — matching
  this codebase's own convention everywhere else scipy is used
  (`register.py`, `texturing/scale.py`, `recon/*`: always a local
  `from scipy import ...`, never a module-level import), not because scipy
  is genuinely optional here — cv2 (also required) IS imported eagerly
  below, matching `concerns.py`'s own treatment of it.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

# ── tuning constants ─────────────────────────────────────────────────────
# All provisional (no golden set yet — same status as severity.py's own raw
# band anchors): reasonable, documented starting points, expected to move.

NOMINAL_FACE_WIDTH_MM = 150.0
# "~150mm face" — reused verbatim from concerns.py's own module docstring
# ("pores... at 4096x4096 over a ~150mm face"), so a nominal scale derived
# here and a nominal scale implied there never quietly disagree.

MIN_SIGMA_PX = 0.6            # floor so an extreme scale/scale combo never
                               # collapses the LoG blur to near-nothing
LOG_SCALE_COUNT = 3            # "Laplacian-of-Gaussian blob detection at 3
                               # scales" — from the pore method, reused for every
                               # blob-shaped concern that calls detect_blobs

ROBUST_FLOOR_K = 10.0          # median + k*MAD noise floor. Empirically checked (not
                                # just guessed) against a synthetic 300x300 field with
                                # mild photographic-scale noise (std=3 on a ~150 base):
                                # the LoG response of correlated (Gaussian-blurred)
                                # noise forms small blob-shaped level sets BY
                                # CONSTRUCTION — a low k is not "slightly noisy", it
                                # floods (500+ false blobs at k=3 on that fixture).
                                # k=10 was the smallest value in a swept range
                                # (3/5/6/8/10/12) that reached zero false positives on
                                # that same fixture while still recovering all 3
                                # planted blobs exactly. Still provisional — this is
                                # exactly the threshold a golden set is expected
                                # to recalibrate; the check above is
                                # "not obviously broken", not a calibration.

LOCAL_BG_DOWNSAMPLE_KERNEL_PX = 6.0
# Target median-filter radius in the DOWNSAMPLED working grid `local_
# background` filters at — see that function's docstring for why a
# large-sigma median has to be computed small-then-upsampled, not directly
# on a 4096^2 field.

DEFAULT_MATCH_GATE_MM = 2.0    # "gated at 2mm"
RELATIVE_UV_PER_MM = 1.0 / NOMINAL_FACE_WIDTH_MM
# The "relative equivalent" used when a scan has no metric
# scale at all: assume centroid_uv's [0,1] span covers one
# NOMINAL_FACE_WIDTH_MM-wide face, so 1mm ~= 1/150 of a UV unit. A
# documented approximation, not a measurement — see module docstring.

LESION_KINDS = ("pore", "brown_spot", "uv_spot", "porphyrin", "acne",
                 "red_area", "brown_patch", "uv_patch")
ACNE_SUBTYPES = ("comedone", "papule", "pustule", "nodule", "macule")

# ── which coordinate space a `centroid_uv` actually came from ───────────
UV_SPACE_ATLAS = "atlas"
UV_SPACE_PHOTO_FRAME_APPROX = "photo_frame_approx"
UV_SPACES = (UV_SPACE_ATLAS, UV_SPACE_PHOTO_FRAME_APPROX)
# `centroid_uv` is contractually a SHARED-TEMPLATE UV coordinate — that is
# the only reason cross-scan identity works at all (see `Lesion` /
# `match_lesions`). But no photo->atlas mapping is wired end to end yet
# (`analysis/stage.py` has none), so every concern that builds a Lesion
# today falls back to normalising THIS pose's own crop
# (`pigment._default_px_to_uv`, `pores._build_lesion`,
# `uvmetrics._default_pixel_to_uv`, `acne._rc_to_uv`). Each of those
# documents that the fallback is not comparable across scans — but the
# RECORD carried no marker, so a consumer holding a lesion list could not
# tell a real-UV list from a photo-frame stand-in, and `match_lesions`
# accepted both silently. A 3%-larger crop shifts every centroid past the
# 2mm gate and the whole set reports as resolved-and-new simultaneously,
# which is exactly the number the headline progress claims are
# built on. `Lesion.uv_space` is that marker, and its DEFAULT is the
# unverified value: a record has to be explicitly told a real mapping
# produced it, never the other way round.


def block_uv_space(mapping_injected: bool, lesions: Sequence["Lesion"]) -> str:
    """A concern result block's own `uv_space`: `atlas` only when the
    caller injected a real photo->atlas mapping AND every lesion emitted
    actually came back through it (an injected mapping may still return
    None for an individual point — see `uvmetrics.compute_uv_spots` — and
    one photo-frame fallback contaminates the list for matching purposes).
    Anything else is `photo_frame_approx`."""
    if not mapping_injected:
        return UV_SPACE_PHOTO_FRAME_APPROX
    if all(le.uv_space == UV_SPACE_ATLAS for le in lesions):
        return UV_SPACE_ATLAS
    return UV_SPACE_PHOTO_FRAME_APPROX


# ── the shared record ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Lesion:
    """One detected lesion — the shared lesion record. Every concern
    that emits discrete findings (pores, brown spots, UV spots, porphyrin,
    acne) constructs these; this module never does (no notion of `kind` /
    `zone` / `subtype` here — see module docstring).

    `centroid_uv` is normalized (u, v) in [0,1]x[0,1], NOT a pixel
    coordinate — pixel coordinates vary with each photo's own resolution
    and crop, so they are not comparable scan-to-scan. UV coordinates on a
    shared template are, which is the entire point: cross-scan identity
    (`match_lesions`) only works because this field is resolution- and
    photo-independent.

    `uv_space` records WHICH of those two `centroid_uv` actually is (see
    `UV_SPACE_ATLAS` above for the full story). It defaults to the
    unverified value, so a record only ever claims real atlas UV when its
    producer explicitly says so.
    """

    id: str              # stable within a scan — see `lesion_id`
    kind: str             # one of LESION_KINDS
    subtype: str | None    # acne only: one of ACNE_SUBTYPES
    zone: str              # texturing.zones zone id — see module docstring
    centroid_uv: tuple[float, float]
    area: float             # mm^2 when metric, else px^2 — never mixed
    diameter: float          # equivalent circular diameter, same units as area
    elevation: float | None   # mm; None unless metric AND geometry-derived
    intensity: float           # concern-specific, always normalised 0..1
    confidence: float           # 0..1
    uv_space: str = UV_SPACE_PHOTO_FRAME_APPROX   # one of UV_SPACES — see above


def lesion_id(kind: str, zone: str, centroid_uv: tuple[float, float]) -> str:
    """Deterministic, stable-within-a-scan lesion id (the `Lesion.id`
    contract). A pure function of the lesion's own attributes — not a
    counter or a random uuid — so re-running a deterministic detector over
    the SAME scan (determinism) reproduces the SAME ids, and an unrelated
    lesion appearing or disappearing elsewhere in the frame can never
    perturb another lesion's id by shifting, say,
    `cv2.connectedComponents`' internal label order.

    5 decimal places on the UV coordinate is ~1e-4 face-widths — far finer
    than any blob-detection precision (see NOMINAL_FACE_WIDTH_MM) — so two
    genuinely distinct lesions never collide, while the id stays identical
    across re-runs of the same deterministic pipeline. This is NOT the
    cross-scan identity (that's `match_lesions`'s job); this id only has to
    be unique and stable inside one scan's own lesion list.
    """
    u, v = centroid_uv
    digest = hashlib.sha1(f"{kind}:{zone}:{u:.5f}:{v:.5f}".encode()).hexdigest()
    return f"{kind}_{digest[:12]}"


# ── detect_blobs's lower-level return type ─────────────────────────────


@dataclass(frozen=True)
class Blob:
    """One raw detection from `detect_blobs`, in the SAME raster grid as
    its `field` / `mask` inputs — NOT yet a `Lesion` (no kind / zone /
    subtype; no centroid_uv — a caller with the photo-to-atlas UV mapping
    does that conversion and fills in the rest to build a `Lesion`).

    `area` / `diameter` are mm / mm^2 when the call was metric, else pixels
    / px^2 of `field`'s own grid — matches `detect_blobs`'s second return
    value (`units`) exactly; never mix the two. `centroid` is (x, y) pixel
    coordinates in `field` — matches cv2's own (col, row) convention for
    `connectedComponentsWithStats`, which built it.
    """

    area: float
    diameter: float
    circularity: float
    centroid: tuple[float, float]
    mean_intensity: float
    peak_intensity: float
    boundary_gradient: float


# ── small shared primitives ────────────────────────────────────────────


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def _mask_span_px(mask: np.ndarray) -> float:
    """Bounding-box width of `mask`'s True region, in pixels — the same
    "characteristic face width" measurement `concerns._face_width_px`
    makes. Re-derived here rather than imported: that helper is private to
    `concerns.py`, which this module must not reach into (concerns.py
    imports this module, not the other way round)."""
    cols = np.where(mask.any(axis=0))[0]
    if cols.size == 0:
        return float(mask.shape[1])
    return float(cols.max() - cols.min() + 1)


def _effective_px_per_mm(mask: np.ndarray, px_per_mm: float | None) -> tuple[float, bool]:
    """(effective_px_per_mm, is_metric) — see module docstring's "nominal
    px-per-mm fallback" note for the reasoning. Raises on an explicit but
    nonsensical `px_per_mm` (<=0): `None` is the deliberate "non-metric"
    sentinel, a non-positive number is just a caller bug and should fail
    loud rather than silently degrade."""
    if px_per_mm is not None:
        if px_per_mm <= 0:
            raise ValueError(f"px_per_mm must be positive, got {px_per_mm!r}")
        return float(px_per_mm), True
    return _mask_span_px(mask) / NOMINAL_FACE_WIDTH_MM, False


# ── robust_floor: the one noise-floor formula ──────────────────────────


def noise_sigma_of(residual: np.ndarray, mask: np.ndarray) -> float:
    """Robust per-pixel noise of a residual field over `mask`: 1.4826 * MAD
    about the median. The one estimator every "is this texel an outlier"
    cut should scale by — a spot concern's contrast floor means nothing
    until it is compared with how much the UNSPOTTED skin of this face
    already wobbles (`pigment.BROWN_SPOT_NOISE_K` carries the measurement
    that motivated it). Zero when the mask is empty."""
    vals = np.asarray(residual, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if vals.size == 0:
        return 0.0
    med = float(np.median(vals))
    return float(1.4826 * np.median(np.abs(vals - med)))


def robust_floor(values: np.ndarray) -> float:
    """The zone noise floor: median + ROBUST_FLOOR_K * MAD. ONE definition,
    used by every blob-shaped concern's threshold (`detect_blobs`
    internally, and directly by any concern that thresholds its own
    background-subtracted field, e.g. brown/UV) so two concerns'
    "robust floor" can never quietly drift to two different formulas.

    Median/MAD rather than mean/std specifically because the blobs
    THEMSELVES are the outliers this is meant to resist — a mean would be
    dragged toward them by exactly the signal being separated from
    background.

    Raises on empty input rather than returning e.g. 0.0 — a fabricated
    floor is a fabricated threshold. Every caller here already has a
    non-empty zone/mask check before this point (mirrors
    `compute_zone_metrics`'s own `if m.any():` pattern in concerns.py).
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("robust_floor: empty values")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median + ROBUST_FLOOR_K * mad


# ── local_background: large-sigma median, downsampled for speed ────────


def smooth_field(field: np.ndarray, mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Masked Gaussian (normalised convolution) of `field` over `mask`:
    `blur(field * mask) / blur(mask)`, zero outside `mask`.

    The way a field is read "at a scale" before a detector thresholds it —
    erythema at 2mm (`redness`), pigment spots at freckle scale (`pigment`).
    A plain blur would drag the zero outside coverage into the skin along
    every mask edge and pull excluded lips/brows into the cheek beside them;
    dividing by the blurred mask re-normalises each texel by how much of its
    kernel actually saw skin. Texels whose kernel saw (almost) no skin stay
    zero rather than blowing up. `sigma_px <= 0` passes the field through.
    """
    field = np.asarray(field, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if field.shape != mask.shape:
        raise ValueError(f"field {field.shape} and mask {mask.shape} must match")
    if sigma_px <= 0:
        return np.where(mask, field, 0.0)
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(field.astype(np.float32) * m, (0, 0), sigma_px)
    den = cv2.GaussianBlur(m, (0, 0), sigma_px)
    out = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    out[~mask] = 0.0
    return out.astype(np.float64)


def local_background(field: np.ndarray, mask: np.ndarray,
                      sigma_mm: float, px_per_mm: float | None,
                      pctl: float = 50.0) -> np.ndarray:
    """Large-sigma MEDIAN background — "used by every spot concern"
    (brown, UV: `foreground = field - background` or the reverse,
    caller's choice of sign). MEDIAN, not a Gaussian/box blur: a mean-based
    blur would be dragged toward the very spots this is meant to smooth
    past, exactly the same reasoning as `robust_floor`'s median-over-mean
    choice.

    `pctl` lowers that rank from the median to an arbitrary percentile, and
    exists because the median is only the right baseline while spots are a
    MINORITY of their own neighbourhood. On densely pigmented skin they are
    not: a heavily freckled cheek can be more than half spot by area, which
    drags the median up INTO the spot population, so each freckle is
    measured against its neighbours instead of against clean skin and
    roughly half of them fall below any threshold. Measured on a real CPL
    atlas, a dense-freckle ROI yielded 28 detections at `pctl=50` against 63
    at `pctl=35` — the same spots, visible in the image either way, that the
    median had erased. A low percentile estimates "what this skin looks like
    where it is NOT spotted", which is the quantity `foreground` is supposed
    to be measured against.

    Defaults to 50.0 so every existing caller keeps exact median behaviour.

    A literal full-resolution median filter at the sigma this needs (brown:
    "sigma ~= 8mm"; ~27px/mm at the pipeline's 4096^2 working
    resolution is a >400px-diameter kernel) is both wrong to compute
    directly with a small-kernel-only primitive (`cv2.medianBlur` only
    supports float input up to ksize=5) and far too slow to be practical
    with a naive rank filter at that radius. Standard fix, used here:
    downsample so the target kernel becomes a small, fixed size in the
    shrunk grid, median-filter THAT (scipy, exact for an arbitrary odd
    kernel), then upsample back — a background is by definition a
    slowly-varying trend, so resolution lost in the downsample/upsample
    round trip is resolution the background estimate was never supposed to
    carry anyway.

    Pixels outside `mask` are filled with the mask's own global median
    before filtering (so they don't drag down/up genuine background near
    the mask edge) and zeroed on the way out — the same "zero outside
    coverage" convention `texturing.chroma.chromophore_maps` already uses.
    This is a documented approximation, not exact background recovery at
    the mask boundary; the concerns this feeds (spot detection well inside
    the face) do not live at that boundary.
    """
    from scipy import ndimage  # lazy — see module docstring

    field = np.asarray(field, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if field.shape != mask.shape:
        raise ValueError(f"field {field.shape} and mask {mask.shape} must match")
    if not mask.any():
        return np.zeros_like(field)

    eff_px_per_mm, _ = _effective_px_per_mm(mask, px_per_mm)
    sigma_px = max(1.0, sigma_mm * eff_px_per_mm)

    h, w = field.shape
    factor = max(1, int(round(sigma_px / LOCAL_BG_DOWNSAMPLE_KERNEL_PX)))
    sh, sw = max(1, h // factor), max(1, w // factor)

    fill_value = float(np.median(field[mask]))
    filled = np.where(mask, field, fill_value)
    small = cv2.resize(filled, (sw, sh), interpolation=cv2.INTER_AREA)

    kernel = _odd(int(round(2 * LOCAL_BG_DOWNSAMPLE_KERNEL_PX + 1)))
    kernel = min(kernel, _odd(max(3, min(sh, sw) - 1)))
    if pctl == 50.0:
        small_bg = ndimage.median_filter(small, size=kernel, mode="nearest")
    else:
        small_bg = ndimage.percentile_filter(small, float(pctl), size=kernel, mode="nearest")

    background = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    background[~mask] = 0.0
    return background


# ── detect_blobs: shared LoG / connected-component blob detector ──────


def _polarity_signed(field: np.ndarray, polarity: str) -> np.ndarray:
    if polarity == "dark":
        return -field
    if polarity == "light":
        return field
    raise ValueError(f"polarity must be 'dark' or 'light', got {polarity!r}")


def _log_response(signed: np.ndarray, sigma_px: float) -> np.ndarray:
    """Scale-normalized Laplacian-of-Gaussian response: positive at a blob
    of characteristic scale ~sigma_px in `signed` (a BRIGHT blob —
    `_polarity_signed` already folded "dark" into "bright of the negated
    field", so every caller past this point only ever looks for bright
    blobs). The `sigma**2` factor is the standard scale-normalization
    (Lindeberg 1998) that makes response magnitude comparable across the
    different sigmas `detect_blobs` stacks — without it, a fixed-amplitude
    blob's raw Laplacian response falls off with sigma, and the largest
    scale in the stack would systematically lose to the smallest
    regardless of which one actually matches the blob's size.
    """
    # float32, deliberately — the same finding as the furrow band-pass
    # (texturing changelog v6): OpenCV's 64F Gaussian/Laplacian
    # path is neither SIMD nor threaded, and this function ran over the full
    # 12 MP field for every sigma of every lesion concern of every pose —
    # 9.6% of the whole analysis stage's samples (profiled). A
    # response built from 0-255 grey levels loses nothing to a 24-bit
    # mantissa; verified by re-running the full stage on a real capture's
    # bundle and diffing the complete analysis JSON.
    blurred = cv2.GaussianBlur(signed.astype(np.float32), (0, 0), sigmaX=sigma_px)
    return (-(sigma_px ** 2) * cv2.Laplacian(blurred, cv2.CV_32F)).astype(np.float64)


MIN_REFINE_PAD_PX = 3
# Minimum local-context margin (px) around a LoG seed's own bounding box
# before Otsu-refining its true boundary — see `_refine_blob_mask`.


def _refine_blob_mask(signed: np.ndarray, seed_centroid: tuple[float, float],
                       bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """Otsu-refine ONE LoG seed's true footprint against the ORIGINAL
    (polarity-signed) field, in a local crop padded well beyond the seed's
    own bounding box.

    Why this exists: the LoG response's zero-crossing for a filled disc
    sits OUTSIDE the disc's true edge — a well-known property of
    Laplacian-of-Gaussian filtering (blurring "smears" some response
    outward), not a bug. Thresholding the response directly therefore
    systematically overshoots true blob size (verified empirically during
    this module's build: a 6px-radius synthetic disc's raw LoG-threshold
    footprint came back ~2x its true area). The LoG stage is excellent at
    LOCATING blobs — it is the wrong tool for sizing them. Otsu on the
    ORIGINAL field, in a crop with enough surrounding background to be
    genuinely bimodal, recovers the object's actual edge instead (same
    empirical check: exact pixel-for-pixel match against the true disc).

    Returns a GLOBAL-shape bool mask, or None if the seed pixel itself
    isn't part of any foreground component in the refined crop — the call
    site DROPS the seed in that case rather than falling back to the raw
    LoG mask. This is deliberate, not a shrug: a seed whose own centroid
    Otsu classifies as background is not a weak-but-real detection to
    rescue, it is usually the OPPOSITE-polarity halo of a real object at
    the wrong contrast direction (`_log_response`'s zero-crossing produces
    a positive-response ring around a wrong-polarity blob, which a
    permissive floor can seed) or a noise fluke with no genuine local
    bimodality to refine. Verified empirically: falling back to the raw
    seed mask in this branch previously reported a ~7mm^2 "blob" made
    entirely of BACKGROUND pixels (mean/peak intensity == background)
    sitting on top of a real wrong-polarity disc — exactly the malformed
    geometry this whole refine step exists to eliminate. Dropping instead
    fixed it with no loss on genuine same-polarity blobs (which reliably
    do refine, by construction of `_polarity_signed`).
    """
    x0, y0, w0, h0 = bbox
    pad = max(w0, h0, MIN_REFINE_PAD_PX)
    H, W = signed.shape
    xa, ya = max(0, x0 - pad), max(0, y0 - pad)
    xb, yb = min(W, x0 + w0 + pad), min(H, y0 + h0 + pad)

    crop = signed[ya:yb, xa:xb]
    cmin, cmax = float(crop.min()), float(crop.max())
    norm = ((crop - cmin) / max(cmax - cmin, 1e-6) * 255.0).astype(np.uint8)
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    seed_row = min(max(int(round(seed_centroid[1])) - ya, 0), otsu.shape[0] - 1)
    seed_col = min(max(int(round(seed_centroid[0])) - xa, 0), otsu.shape[1] - 1)

    _, labels2 = cv2.connectedComponents((otsu > 0).astype(np.uint8), connectivity=8)
    seed_label = labels2[seed_row, seed_col]
    if seed_label == 0:
        return None

    refined = np.zeros_like(signed, dtype=bool)
    refined[ya:yb, xa:xb] = labels2 == seed_label
    return refined


def detect_blobs(field: np.ndarray, mask: np.ndarray, *,
                  scale_range_mm: tuple[float, float],
                  px_per_mm: float | None,
                  polarity: str,
                  min_area_mm2: float,
                  circularity_min: float,
                  scale_mask: np.ndarray | None = None,
                  max_diameter_mm: float | None = None,
                  emit_footprints: bool = False,
                  ) -> tuple[list[Blob], str] | tuple[list[Blob], str, np.ndarray]:
    """Shared blob detector for every lesion-type concern that finds
    discrete spots: pores, brown spots, UV spots, porphyrin (all
    route through this). `field` is a single-channel concern-specific
    map (PPL luminance, melanin index, HSV V-channel, ...) — this module
    has no opinion on how it was produced. `mask` restricts the search
    (typically zone-or-face, already narrowed to a pore mask for
    porphyrin — that narrowing is the caller's job).

    `scale_range_mm`: (min_diameter_mm, max_diameter_mm) — the physical
    blob size this call is looking for (e.g. pores 0.1-0.6mm). Always
    given in mm regardless of whether THIS scan is metric: the biological
    target size doesn't change, only how confidently it converts to pixels
    does (see `_effective_px_per_mm`).

    `polarity`: `'dark'` for a blob darker than its surround (pores, brown
    spots, UV spots), `'light'` for brighter (porphyrin fluorescence,
    specular residue).

    `min_area_mm2` / `circularity_min`: hard requirements, no defaults —
    the four callers need different values ("do not hardcode a literal
    without marking it provisional" applies to every one of them),
    so a shared default here could not honestly serve any of them.

    Returns `(blobs, units)` — `units` is `'mm'` when `px_per_mm` was
    given, else `'relative'` (mm only when metric). Returns
    `([], units)` rather than raising when `mask` covers nothing or no
    candidate survives thresholding — an empty search space's correct
    answer is an empty list, not an error (mirrors
    `compute_zone_metrics`'s `if m.any():` skip pattern, not the "never a
    default" rule, which is about fabricating a SCORE, not about a
    genuinely-empty result).
    """
    field = np.asarray(field, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if field.ndim != 2 or mask.ndim != 2:
        raise ValueError("detect_blobs expects 2-D field/mask (one channel, one pose)")
    if field.shape != mask.shape:
        raise ValueError(f"field {field.shape} and mask {mask.shape} must match")

    d_lo_mm, d_hi_mm = scale_range_mm
    if not (0 < d_lo_mm <= d_hi_mm):
        raise ValueError(f"scale_range_mm must satisfy 0 < lo <= hi, got {scale_range_mm!r}")

    # The nominal scale comes from `scale_mask` — THE FACE — not from the
    # search mask, which is often one zone.
    #
    # The non-metric fallback assumes the mask it measures spans a ~150 mm
    # face (`NOMINAL_FACE_WIDTH_MM`). Callers that search zone by zone were
    # handing it a zone, so each zone declared its OWN width to be 150 mm: on
    # a real atlas the nose came out at 2.73 px/mm against the face's 13.65, a
    # 5x scale error, making its minimum-area gate 25x too permissive and
    # inflating every millimetre it reported. Every zone measured itself
    # against a different ruler, and nothing anywhere said so — the numbers
    # are all plausible, just not comparable.
    #
    # Defaults to `mask` so callers that already search the whole face
    # (`pores`, `acne`) are unaffected.
    eff_px_per_mm, is_metric = _effective_px_per_mm(
        mask if scale_mask is None else scale_mask, px_per_mm)
    units = "mm" if is_metric else "relative"

    def _empty():
        """Every early exit goes through here. The return ARITY depends on
        `emit_footprints`, so an early `return [], units` added later would
        hand a 2-tuple to a caller unpacking three — which is exactly how
        this broke the first time."""
        if emit_footprints:
            return [], units, np.zeros(field.shape, dtype=np.int32)
        return [], units

    if not mask.any():
        return _empty()

    signed = _polarity_signed(field, polarity)

    # diameter(mm) -> sigma(px): the standard LoG-matches-a-disc-of-radius-r
    # relationship is sigma = r / sqrt(2); scale_range_mm is a DIAMETER
    # range (the pore method states pore scale as "0.1-0.6mm" against "roughly
    # 2.7-16px" at 4096px/150mm, which checks out as a diameter, not a
    # radius, comparison).
    sigma_lo = max(MIN_SIGMA_PX, (d_lo_mm * eff_px_per_mm) / (2.0 * math.sqrt(2.0)))
    sigma_hi = max(sigma_lo, (d_hi_mm * eff_px_per_mm) / (2.0 * math.sqrt(2.0)))
    sigmas = (np.geomspace(sigma_lo, sigma_hi, LOG_SCALE_COUNT) if sigma_hi > sigma_lo
              else np.array([sigma_lo]))

    response = np.full(field.shape, -np.inf, dtype=np.float64)
    for sigma in sigmas:
        response = np.maximum(response, _log_response(signed, float(sigma)))

    floor = robust_floor(response[mask])
    candidate = mask & (response > max(floor, 0.0))
    if not candidate.any():
        return _empty()

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8)

    # NOTE — KNOWN LIMIT, measured and not yet fixed.
    #
    # One seed per connected component caps this detector at one blob per
    # connected region of `candidate`. The response is a MAX over a wide sigma
    # stack, so the large scales respond broadly and neighbouring spots fuse
    # into one region long before their peaks do. On a real UV atlas: 36.7% of
    # the face above the floor, but only 59 components, the largest holding
    # 53.7% of all candidate pixels — a face with hundreds of visible spots
    # yielded 5, each a giant amoeba, with nothing in the output saying so.
    #
    # Seeding on scale-space local maxima instead lifts that to 35 on the same
    # input and is the standard formulation. It was tried and reverted: peak
    # seeding also surfaces two gaps this detector has never had to cover —
    # a dark disc's positive LoG rim becomes a valid seed for a LIGHT search,
    # and a zone of pure noise manufactures a detection because nothing here
    # gates on CONTRAST. Every gate that closes those on real, noisy data
    # (robust floor, positive-side floor, residual SNR) rejects genuine blobs
    # in the synthetic fixtures, whose backgrounds are exactly flat. Doing
    # this properly means per-sigma peaks with non-maximum suppression across
    # scale and an absolute response threshold, validated against all four
    # concerns that share this function — not a gate bolted onto the max.
    min_area_px2 = min_area_mm2 * (eff_px_per_mm ** 2)
    gx = cv2.Sobel(field, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(field, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    erode_kernel = np.ones((3, 3), np.uint8)

    claimed = np.zeros(field.shape, dtype=bool)   # dedup: a seed landing inside an
                                                    # already-accepted blob's refined
                                                    # footprint is the SAME physical spot
    blobs: list[Blob] = []
    # Each accepted blob's TRUE footprint, the Otsu-refined `blob_mask` this
    # loop already computes for area/circularity/intensity and then throws
    # away. Kept only on request: it is an int32 the size of `field`, and the
    # numeric callers have no use for it.
    #
    # Label `i + 1` is `blobs[i]`, so a caller can colour a spot by the record
    # it belongs to without re-deriving which pixels are whose. That index
    # correspondence is the whole contract — it is asserted below and pinned
    # by `test_lesions.py`, because a silently misaligned map would paint each
    # spot in its NEIGHBOUR's colour and still look entirely plausible.
    footprints = np.zeros(field.shape, dtype=np.int32) if emit_footprints else None
    for label in range(1, n_labels):   # label 0 is connectedComponents' background;
                                        # remaining order is deterministic raster-scan
        cx, cy = centroids[label]
        seed_row, seed_col = int(round(cy)), int(round(cx))
        if not (0 <= seed_row < field.shape[0] and 0 <= seed_col < field.shape[1]):
            continue
        if claimed[seed_row, seed_col]:
            continue

        bbox = (int(stats[label, cv2.CC_STAT_LEFT]), int(stats[label, cv2.CC_STAT_TOP]),
                int(stats[label, cv2.CC_STAT_WIDTH]), int(stats[label, cv2.CC_STAT_HEIGHT]))
        refined = _refine_blob_mask(signed, (cx, cy), bbox)
        if refined is None:
            # DROP, do not fall back to the raw LoG mask — see
            # `_refine_blob_mask`'s docstring for why a fallback here
            # previously reported malformed background-only "blobs".
            claimed |= (labels == label)
            continue
        blob_mask = refined
        claimed |= blob_mask

        area_px = float(blob_mask.sum())
        if area_px < min_area_px2:
            continue
        # Opt-in MAXIMUM. `scale_range_mm` bounds the LoG sigmas, not the
        # refined footprint: Otsu grows whatever region is actually there, so
        # with no ceiling a 30 mm smudge gets carved into a fence of "point
        # spots" at whatever diameter refinement lands on. Callers that hand
        # macro structures to a separate pass (UV: `detect_dark_patches`) set
        # this to keep each detector on its own side of the line; every other
        # caller is unchanged (None). Claimed, so the region is not re-seeded.
        if max_diameter_mm is not None:
            if 2.0 * math.sqrt(area_px / math.pi) > max_diameter_mm * eff_px_per_mm:
                claimed |= blob_mask
                continue


        blob_u8 = blob_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(blob_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = max((cv2.arcLength(c, True) for c in contours), default=0.0)
        circularity = (4.0 * math.pi * area_px / (perimeter ** 2)) if perimeter > 0 else 0.0
        if circularity < circularity_min:
            continue

        eroded = cv2.erode(blob_mask.astype(np.uint8), erode_kernel).astype(bool)
        boundary = blob_mask & ~eroded
        if not boundary.any():   # degenerate (whole-image) blob — fall back to itself
            boundary = blob_mask

        field_vals = field[blob_mask]
        mean_intensity = float(field_vals.mean())
        peak_intensity = float(field_vals.min() if polarity == "dark" else field_vals.max())
        boundary_gradient = float(grad_mag[boundary].mean())

        if is_metric:
            area_out = area_px / (eff_px_per_mm ** 2)
            diameter_out = 2.0 * math.sqrt(area_px / math.pi) / eff_px_per_mm
        else:
            area_out = area_px
            diameter_out = 2.0 * math.sqrt(area_px / math.pi)

        blobs.append(Blob(
            area=area_out, diameter=diameter_out, circularity=circularity,
            centroid=(float(cx), float(cy)), mean_intensity=mean_intensity,
            peak_intensity=peak_intensity, boundary_gradient=boundary_gradient,
        ))
        if footprints is not None:
            # AFTER every `continue` above, so the map can only ever contain
            # blobs that were actually accepted. Writing it beside `claimed`
            # (which is set before the area/circularity gates) would paint
            # rejected candidates onto the face.
            #
            # THE SMALLER BLOB WINS a contested texel.
            #
            # `claimed` stops a seed landing inside an accepted blob, but
            # `_refine_blob_mask` can still return a region that OVERLAPS one,
            # and a texel can only carry one label. Both obvious rules lose a
            # spot outright: last-write-wins lets a later blob eat an earlier
            # one, first-claim-wins starves a blob that falls inside an
            # existing footprint — both observed, one spot in 72 each time,
            # and a starved spot is a detected finding that is simply invisible
            # on the face.
            #
            # Smaller-wins cannot starve anything, because a smaller area can
            # never cover a larger one completely. It is also the right
            # picture: a small spot sitting inside a broad patch should be the
            # thing you can see. Ties go to the earlier blob (strict `>`), so
            # the result stays a function of detection order alone.
            areas_so_far = np.array([b.area for b in blobs], dtype=float)
            cur = footprints[blob_mask]
            write = cur == 0
            nz = cur > 0
            if nz.any():
                write |= nz & (areas_so_far[np.maximum(cur, 1) - 1] > areas_so_far[-1])
            vals = cur.copy()
            vals[write] = len(blobs)
            footprints[blob_mask] = vals

    if footprints is not None:
        assert int(footprints.max()) <= len(blobs), "footprint label exceeds blob count"
        return blobs, units, footprints
    return blobs, units


# ── match_lesions: cross-scan lesion identity ──────────────────────────


def _uv_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _area_ratio(a: float, b: float) -> float:
    """1.0 for identical areas, -> 0 as they diverge; symmetric. Guards the
    degenerate both-~zero case defensively (real callers' areas already
    passed `detect_blobs`'s own positive min-area filter, so this is a
    belt-and-braces floor, not an expected path)."""
    lo, hi = sorted((abs(a), abs(b)))
    if hi <= 0.0:
        return 1.0
    return lo / hi


def _intensity_similarity(a: float, b: float) -> float:
    """1.0 identical, 0.0 maximally apart. Valid as a bounded similarity
    because `Lesion.intensity` is contractually normalised 0..1 (dataclass
    docstring), so |a-b| is already within [0, 1]."""
    return 1.0 - abs(a - b)


def _lesion_deltas(base: Lesion, target: Lesion) -> dict[str, float]:
    """`target - base` for every field it is honest to diff. `elevation`
    is included only when BOTH sides measured it (metric AND
    geometry-derived on both scans) — never fabricate a delta from a None,
    the same absence-propagates posture this module takes everywhere
    else."""
    deltas: dict[str, float] = {
        "area": target.area - base.area,
        "diameter": target.diameter - base.diameter,
        "intensity": target.intensity - base.intensity,
        "confidence": target.confidence - base.confidence,
        "centroid_uv_distance": _uv_distance(base.centroid_uv, target.centroid_uv),
    }
    if base.elevation is not None and target.elevation is not None:
        deltas["elevation"] = target.elevation - base.elevation
    return deltas


def match_lesions(baseline: Sequence[Lesion], target: Sequence[Lesion], *,
                   gate_mm: float = DEFAULT_MATCH_GATE_MM,
                   px_per_mm: float | None = None) -> dict[str, list]:
    """Cross-scan lesion identity (shared by brown spots and acne). Assumes
    `baseline`/`target` are ALREADY registered into the same frame (the
    first step of any cross-scan comparison: "Register target -> baseline"
    via `analysis.register` — a 3-D mesh operation that happens upstream
    of this module, on the scans this module never sees; what lands here
    is each scan's own already-computed `Lesion.centroid_uv` list).

    Greedy nearest-neighbour bipartite matching, gated at `gate_mm`
    (converted to UV-space via `px_per_mm` — see module docstring for the
    exact contract), NEVER across zones (a hard filter, not a tie-break —
    two same-zone candidates are the only ones ever compared at all).
    Ties broken by area ratio, then intensity similarity, then — for a
    total order with zero ambiguity regardless of how the inputs were
    built — input list position; nothing here depends on dict/set
    iteration order, so identical input always produces identical output.

    Returns `{"matched": [(base, target, deltas), ...], "new": [...],
    "resolved": [...], "uv_space_unverified": bool}`. `new` = present in
    `target`, no baseline partner within gate; `resolved` = present in
    `baseline`, no target partner within gate. A lesion that moved beyond
    `gate_mm`, or across a zone boundary, is honestly reported as BOTH a
    `resolved` (old position) and a `new` (new position) — this module
    does not guess at long-distance movement it cannot verify.

    `uv_space_unverified` is True when ANY lesion on either side carries a
    `uv_space` other than `UV_SPACE_ATLAS` — i.e. at least one centroid is
    a photo-frame stand-in (see that constant's own note). The counts are
    still returned, because refusing outright would take down the only
    comparison a caller can make today, but new/resolved are then NOT
    trustworthy as clinical progress: a differing crop, pose or framing
    produces exactly the same signal. A consumer that surfaces
    new/resolved to a human must gate on this flag.
    """
    if px_per_mm is not None and px_per_mm <= 0:
        raise ValueError(f"px_per_mm must be positive, got {px_per_mm!r}")
    uv_space_unverified = any(le.uv_space != UV_SPACE_ATLAS
                              for le in list(baseline) + list(target))
    uv_per_mm = px_per_mm if px_per_mm is not None else RELATIVE_UV_PER_MM
    gate_uv = gate_mm * uv_per_mm

    candidates: list[tuple[float, float, float, int, int]] = []
    for bi, b in enumerate(baseline):
        for ti, t in enumerate(target):
            if b.zone != t.zone:            # ground rule: never match across zones
                continue
            dist = _uv_distance(b.centroid_uv, t.centroid_uv)
            if dist > gate_uv:
                continue
            candidates.append((
                dist,
                -_area_ratio(b.area, t.area),
                -_intensity_similarity(b.intensity, t.intensity),
                bi, ti,
            ))
    # Ascending distance, then descending area-ratio/intensity-similarity
    # (negated above), then (bi, ti) as a final deterministic tiebreak —
    # a total order with no reliance on stable-sort ambiguity.
    candidates.sort()

    matched_base: set[int] = set()
    matched_target: set[int] = set()
    matched: list[tuple[Lesion, Lesion, dict[str, float]]] = []
    for _dist, _neg_ar, _neg_isim, bi, ti in candidates:
        if bi in matched_base or ti in matched_target:
            continue
        matched_base.add(bi)
        matched_target.add(ti)
        matched.append((baseline[bi], target[ti], _lesion_deltas(baseline[bi], target[ti])))

    new = [t for ti, t in enumerate(target) if ti not in matched_target]
    resolved = [b for bi, b in enumerate(baseline) if bi not in matched_base]
    return {"matched": matched, "new": new, "resolved": resolved,
            "uv_space_unverified": uv_space_unverified}


# ── assign_zone ─────────────────────────────────────────────────────────


def assign_zone(centroid_uv: tuple[float, float],
                 zone_map: dict[str, np.ndarray]) -> str | None:
    """The zone id whose mask contains `centroid_uv`, or None if it falls
    inside none of them (a background/seam pixel).

    `zone_map`: {zone_id -> HxW bool}, ALL sharing one atlas-pixel grid —
    exactly `texturing.zones.bake_template_masks`'s return shape, and the
    same {zone_id: mask} convention `concerns.compute_zone_metrics` already
    uses for its own `zone_masks` parameter, so wiring this module's output
    into that one needs no adapter.

    `centroid_uv` is normalized (u, v) in [0,1]x[0,1]. Pixel indexing
    follows `bake_template_masks`'s own convention exactly ("UV v=0 is
    atlas bottom; raster row 0 is top"): `row = round((1-v)*(H-1))`,
    `col = round(u*(W-1))` — re-derived here rather than imported, since
    that convention lives inline in `bake_template_masks` and isn't
    exposed as its own function.

    Ties are only possible where masks overlap, which
    `bake_template_masks`'s own `_assert_disjoint` already keeps under
    `ZONE_OVERLAP_TOLERANCE` — in that sliver, `zone_map`'s (a dict, hence
    insertion-ordered) iteration order picks a winner deterministically.
    """
    if not zone_map:
        return None
    any_mask = next(iter(zone_map.values()))
    h, w = any_mask.shape
    u, v = centroid_uv
    col = min(max(int(round(u * (w - 1))), 0), w - 1)
    row = min(max(int(round((1.0 - v) * (h - 1))), 0), h - 1)
    for zone_id, mask in zone_map.items():
        if mask.shape != (h, w):
            raise ValueError("assign_zone: every zone_map mask must share one shape")
        if mask[row, col]:
            return zone_id
    return None


def lesion_layer_totals(zones: dict[str, Any], units: str | None) -> dict[str, Any] | None:
    """Face-level count / area / area-ratio over ONE lesion layer's zones.

    Shared by every layer that reports the device's three headline numbers
    (brown spots, UV spots): they differ in what they detect, never in how a
    per-zone tally becomes a face figure.

    On `units: "mixed"` the AREA figures are None. Summing a
    zone measured in mm2 with one measured against a nominal face produces a
    number in no unit at all, and the device's own readout ("578 spots,
    546.4 mm2, 13.75%") is exactly the shape a clinician would compare it
    against, so a plausible-looking wrong area is worse here than a missing
    one. The COUNT and the per-grade counts carry no unit and are always
    reported: every real scan is "mixed" (the front pose carries the fixture
    scale, the side poses do not), and withholding the whole block withheld
    the spot count from every real face measured.

    Area-WEIGHTED, not a mean of the per-zone percentages: the zones differ in
    size by an order of magnitude, so averaging their ratios would weight the
    nose like the forehead."""
    if units not in ("mm", "relative", "mixed"):
        return None
    count = 0
    area = 0.0
    measured = 0.0
    by_subtype: dict[str, int] = {}
    for stats in zones.values():
        if not isinstance(stats, dict):
            continue
        count += int(stats.get("count") or 0)
        area += float(stats.get("total_area") or 0.0)
        measured += float(stats.get("zone_area") or 0.0)
        for key, n in (stats.get("by_class") or {}).items():
            by_subtype[key] = by_subtype.get(key, 0) + int(n)
    if units == "mixed":
        return {"count": count, "area": None, "area_pct": None, "measured_area": None,
                "by_subtype": by_subtype}
    return {
        "count": count,
        "area": area,
        # None rather than 0.0 when nothing was measured: a 0% coverage claim
        # over an unmeasured face is a measurement that never happened.
        "area_pct": (100.0 * area / measured) if measured > 0 else None,
        "measured_area": measured,
        "by_subtype": by_subtype,
    }


def guarantee_every_footprint(footprints: np.ndarray, centroids: Sequence[tuple[float, float]],
                              n_labels: int, *, radius: int = 2) -> int:
    """Give every accepted spot at least one texel in `footprints`.

    Overlap resolution has to award a contested texel to exactly one spot, and
    any rule for that can leave a spot with nothing — a detection that is
    simply INVISIBLE on the face while still being counted in the panel beside
    it. Observed both ways round: last-write-wins let a later blob eat an
    earlier one, first-claim-wins starved a blob whose refined footprint
    spilled into a neighbouring zone's already-claimed pixels.

    Rather than pick a rule that merely makes it rarer, this stamps a small
    disc at the centroid of any label that ended up empty. The spot is drawn
    smaller than it measured — its own contested pixels went to a neighbour —
    but it is drawn, and its record and its mark still agree about identity.

    `centroids` is (x, y) in `footprints`' own grid, label `i + 1` -> index i.
    Returns how many labels needed rescuing, so a caller can log an unusual
    number instead of silently reshaping half a face.
    """
    import cv2

    present = set(np.unique(footprints).tolist())
    rescued = 0
    h, w = footprints.shape[:2]
    for i in range(n_labels):
        if (i + 1) in present:
            continue
        cx, cy = centroids[i]
        x, y = int(round(cx)), int(round(cy))
        if not (0 <= x < w and 0 <= y < h):
            continue
        disc = np.zeros((h, w), np.uint8)
        cv2.circle(disc, (x, y), radius, 1, -1)
        footprints[disc.astype(bool)] = i + 1
        rescued += 1
    return rescued


# ── zones attribute, they never cut ───────────────────────

def _nearest_zone_lookup(zone_masks: Sequence[np.ndarray], shape: tuple[int, int]):
    """`(x, y) -> index into zone_masks` of the zone nearest that pixel.

    Only consulted for a finding that touches no zone at all, so it is built
    lazily and on a coarse grid (~512 px on the long side): "nearest zone"
    is a question about which side of a gap a finding sits on, decided at
    millimetre scale, not at the photo's 12 MP. Later zones never overwrite
    earlier ones where masks overlap, matching the attribution tie rule."""
    from scipy import ndimage

    h, w = shape[:2]
    step = max(1, int(np.ceil(max(h, w) / 512)))
    lab = np.zeros(((h + step - 1) // step, (w + step - 1) // step), np.int32)
    for k, zm in enumerate(zone_masks):
        small = np.asarray(zm, bool)[::step, ::step]
        view = lab[:small.shape[0], :small.shape[1]]
        view[(view == 0) & small] = k + 1
    if not lab.any():
        return lambda x, y: 0
    _, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)

    def _fn(x: float, y: float) -> int:
        r = int(np.clip(round(y / step), 0, lab.shape[0] - 1))
        c = int(np.clip(round(x / step), 0, lab.shape[1] - 1))
        return int(lab[iy[r, c], ix[r, c]]) - 1

    return _fn


def attribute_to_zones(labels: np.ndarray, centroids: Sequence[tuple[float, float]],
                       zone_masks: dict[str, np.ndarray],
                       foreign_zone_masks: dict[str, np.ndarray] | None = None,
                       ) -> list[str | None]:
    """The zone each finding of a WHOLE-FACE detection belongs to.

    `labels` is an int label map whose label `i + 1` is finding `i`;
    `centroids` are (x, y) in the same grid. The finding layers used to run
    their detector once per zone, inside `zone_mask & covered`; zones are
    axis-aligned rectangles in photo space (`texturing.zonefit`), so a finding
    crossing a border came back as pieces with straight edges, a piece under
    the minimum area was dropped, and a finding in a gap between rectangles
    was never seen. Now the detector runs once over the whole covered face
    and this decides, afterwards, which zone reports each finding:

    - the zone holding most of its texels (ties: first in `zone_masks`, then
      `foreign_zone_masks`, order);
    - a finding touching no zone at all goes to the NEAREST zone, so every
      finding is reported somewhere and the zone vocabulary stays closed;
    - `foreign_zone_masks` are this pose's own fit of the zones OTHER poses
      report (each zone has exactly one primary pose). A finding whose zone
      comes out foreign is the other pose's to report — whole, from its own
      photograph — and the caller drops it here. The returned id says which:
      a key of `zone_masks` is this pose's, any other id is not.

    Returns one zone id per finding (None only when no zone exists at all).
    """
    n = len(centroids)
    if n == 0:
        return []
    foreign = {z: m for z, m in (foreign_zone_masks or {}).items() if z not in zone_masks}
    ids = list(zone_masks) + list(foreign)
    if not ids:
        return [None] * n
    masks = [np.asarray(zone_masks[z], bool) for z in zone_masks] + \
            [np.asarray(foreign[z], bool) for z in foreign]
    lab = np.asarray(labels)
    overlap = np.zeros((len(ids), n + 1), np.int64)
    for k, zm in enumerate(masks):
        overlap[k] = np.bincount(lab[zm].ravel(), minlength=n + 1)[: n + 1]
    out: list[str | None] = [None] * n
    nearest = None
    for i in range(n):
        col = overlap[:, i + 1]
        if col.max() > 0:
            out[i] = ids[int(np.argmax(col))]
            continue
        if nearest is None:
            nearest = _nearest_zone_lookup(masks, lab.shape)
        cx, cy = centroids[i]
        out[i] = ids[nearest(cx, cy)]
    return out


# ── macro patches: large dark regions, not point blobs ─────────────────

#: Patch band, mm. DISJOINT from the point-spot band on purpose: a patch is
#: what the LoG detector structurally cannot represent — an elongated,
#: low-contrast region much larger than any single blob scale — and the two
#: detectors must not compete for the same structures.
PATCH_MIN_AREA_MM2 = 6.0
PATCH_MAX_DIAMETER_MM = 45.0
#: Background sigma for the patch pass. Larger than the patches themselves so
#: they survive the subtraction; the point-spot pass uses ~8 mm, which erases
#: anything much wider than ~16 mm — precisely the structures this finds.
PATCH_BG_SIGMA_MM = 25.0
#: Speckle-suppression MEDIAN window (radius, mm). A median, never a Gaussian:
#: a Gaussian only spreads an impulse — a 1 mm freckle at depth 55 still
#: clears a 6-grey-level floor after any reasonable blur, and 250 of them
#: yielded 40 fictitious "patches". A median ERASES any structure filling
#: less than half its window, which is precisely the speckle/patch boundary:
#: a freckle occupies ~35% of a 2 mm-radius window and vanishes; a filled
#: band occupies all of it and survives untouched.
PATCH_MEDIAN_RADIUS_MM = 2.0
#: Morphological opening radius — breaks the thin bridges smoothing leaves.
#: 1.6, not the original 0.8. At `PATCH_DARK_PCTL`'s new, more permissive 75
#: (below), far more pixels clear the candidate gate, which means far more
#: thin bridges between adjacent freckles for this step to sever — 0.8 was
#: sized for the OLD 90th-percentile gate's sparser candidate field and
#: stopped being enough once sensitivity went up: real output measured
#: solidity as low as 0.41-0.51 (a lacy freckle-cluster tracery, not a
#: patch) and rendered as visibly jagged, fractal outlines rather than
#: clean boundaries. Swept 0.8/1.2/1.6/2.0/2.5mm against a real scan's
#: chart: 1.6 cuts low-solidity (<0.5) survivors from 4 to 1 while keeping
#: the smallest accepted patch close to its original size (worked area
#: minimum barely moves); 2.5 gets solidity cleanest but nearly halves the
#: patch count and starts eating genuinely small real patches — more than
#: this specific problem calls for.
PATCH_OPEN_RADIUS_MM = 1.6
#: Darkness gates: an ABSOLUTE floor (grey levels below local background) and
#: a percentile of the smoothed darkness field, whichever is higher. The
#: percentile adapts to the face; the floor stops a spotless face from
#: promoting its own noise to patches (a percentile alone always marks
#: something).
PATCH_ABS_FLOOR = 6.0
#: 75, not the original 90. Tuned against `detect_blobs`' OLD source
#: (`analysis.uvmetrics`'s raw MODE_UV photo) before `uv_spots` moved to
#: MODE_BW_TEXTURE (the device's black-and-white chart — see that module's
#: own docstring for why): the chart is a genuinely richer, more uniformly
#: textured signal, and 90 was under-triggering on it — real, clinician-
#: visible dark regions went undetected. Swept 90/75/65/55 against a real
#: scan's chart: 75 roughly triples total detected patch area over 90
#: without yet flooding into speckle-noise territory (65/55 actually
#: detect FEWER, larger patches as separate regions start merging under
#: the more permissive threshold — not the direction more sensitivity
#: should move in). Applies to brown spots too (this constant is shared),
#: which was already reading a comparably rich signal (the melanin map) and
#: benefits the same way.
PATCH_DARK_PCTL = 75.0
#: Cap, by prominence. A cap without a ranking would keep raster-order
#: patches, which is not the same thing as keeping the ones that matter.
#: 60, not the original 40 — raised alongside `PATCH_DARK_PCTL` above,
#: since 75 alone was hitting the old ceiling on a real, densely-marked face.
PATCH_MAX_COUNT = 60
#: Reject lace: a genuine patch is a filled region, not a network. Loose
#: relative to a circle (the circled clinical examples are elongated and
#: curved, and this must still admit them) but no longer as loose as 0.20 —
#: `PATCH_OPEN_RADIUS_MM`'s widening above does the primary cleanup, and
#: this is the backstop for whatever still slips through it, on THIS or a
#: less speckled face than the one the sweep above measured.
PATCH_MIN_SOLIDITY = 0.40


# ── detect_graded_spots: threshold segmentation + intensity grading ────


#: The three intensity tiers every graded spot layer reports, faintest
#: first. ORDER IS THE CONTRACT: overlay index tables, viewer palettes and
#: the panel's row order all key off it, and a tier inserted in the middle
#: would repaint every existing mark.
SPOT_GRADES = ("mild", "moderate", "severe")

#: Reject ribbons. A pigment spot is a compact patch of melanin; a crease,
#: a lash line, a stray hair and a shadowed fold are all LONG and THIN, and
#: at spot scale they clear any pure contrast threshold easily. Measured on
#: a real CPL atlas: without this gate the "severe" tier was dominated by
#: eyelid creases and brow edges tracing the exact shape of the anatomy
#: rather than any spot. Ratio of the min-area rectangle's long side to its
#: short side, which is stable on the small, ragged components a
#: segmentation produces (unlike 4*pi*A/P^2, whose perimeter term is
#: dominated by boundary noise at these sizes).
GRADED_SPOT_MAX_ELONGATION = 3.0
GRADED_SPOT_HALF_MAX = 0.5
# A spot's footprint is its component's texels at or above this fraction of
# its own peak contrast (never below `contrast_min`). The raw threshold
# footprint is not a size: it grows with the blur of the read the field had
# (0.3mm for brown/UV) and shrinks with the cut, so a 4mm disc read at 0.3mm
# and cut at a tenth of its depth measured 4.8mm, and a 6.7mm one overshot
# the area cap and vanished. Half-maximum is the width a reader sees, and
# it moves with neither. Area, centroid and the overlay footprint all come
# from this refined shape, so the drawn mark is the measured one.


def _component_elongation(component: np.ndarray) -> float:
    """Long-side / short-side of `component`'s minimum-area rectangle.
    `component` is a small uint8 crop holding one blob. Returns `inf` for a
    degenerate contour so a caller's `<= max` test rejects it."""
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return math.inf
    (_c, (w, h), _a) = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    short = min(w, h)
    if short <= 0:
        return math.inf
    return float(max(w, h) / short)


def detect_graded_spots(
    foreground: np.ndarray,
    mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    contrast_min: float,
    grade_thresholds: tuple[float, float],
    min_area_mm2: float,
    max_area_mm2: float,
    max_elongation: float = GRADED_SPOT_MAX_ELONGATION,
    scale_mask: np.ndarray | None = None,
) -> tuple[list[tuple[int, str, float, float, tuple[float, float]]], str, np.ndarray]:
    """Segment `foreground` into discrete spots and GRADE each by how much
    pigment it actually carries. Returns `(records, units, footprints)`
    where each record is `(label, grade, area, peak_contrast, centroid)`
    and `footprints` is an int32 label map whose label `i + 1` is
    `records[i]`.

    WHY THIS EXISTS BESIDE `detect_blobs`. `detect_blobs` locates seeds
    from a scale-stacked LoG response thresholded into connected
    components, which carries a documented structural limit (see its own
    "KNOWN LIMIT" note): one blob per connected candidate region, so
    neighbouring spots fuse long before their peaks do. On a real brown
    atlas that limit dominates the output — measured, the candidate mask
    held 157 components for a face carrying on the order of a thousand
    visible spots, the largest single component holding 21.7% of every
    candidate pixel and reporting as one 136mm^2 "spot". The cause is not
    the seeding alone but the scale STACK: brown ran a 1-30mm range through
    3 LoG scales, whose top sigma is ~178px at atlas resolution, and
    `response = max(over sigmas)` lets that one scale smear neighbouring
    spots into a single amoeba.

    A spot layer does not need scale selection. The quantity of clinical
    interest is "where does this skin carry more melanin than its own clean
    baseline, and how much more" — a threshold on a band-passed field,
    which is what the capture devices themselves report. So this segments
    directly: components of `foreground > contrast_min`, gated on area and
    shape, graded by peak contrast against `grade_thresholds`. No scale
    stack means no cross-scale smearing, and two adjacent spots stay two
    spots whenever clean skin separates them at all.

    GRADE, NOT MORPHOLOGY. `grade_thresholds` is `(moderate, severe)` in
    the same units as `foreground`; a spot's grade is the highest tier its
    PEAK contrast reaches. Peak rather than mean because a spot's clinical
    weight is set by its densest core — a large faint halo around a dark
    centre should not average itself down into "mild".

    Units follow the same convention as `detect_blobs`: `area` is mm^2 when
    `px_per_mm` is given, else px^2, and `units` says which.
    """
    foreground = np.asarray(foreground, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if foreground.shape != mask.shape:
        raise ValueError(f"foreground {foreground.shape} and mask {mask.shape} must match")
    t_mod, t_sev = grade_thresholds
    if not (contrast_min <= t_mod <= t_sev):
        raise ValueError(
            f"grade thresholds must be ascending from contrast_min: "
            f"{contrast_min} <= {t_mod} <= {t_sev}")

    eff_px_per_mm, is_metric = _effective_px_per_mm(
        mask if scale_mask is None else scale_mask, px_per_mm)
    units = "mm" if is_metric else "relative"
    empty_fp = np.zeros(foreground.shape, dtype=np.int32)
    if not mask.any():
        return [], units, empty_fp

    candidate = (mask & (foreground > contrast_min)).astype(np.uint8)
    if not candidate.any():
        return [], units, empty_fp

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if n_labels <= 1:
        return [], units, empty_fp

    # Peak contrast per label in one pass — a Python loop over ~25k raw
    # components at atlas resolution is the difference between a second and
    # a minute, and every component needs this before the area gate can
    # even be evaluated in grade order.
    peaks = np.zeros(n_labels, dtype=np.float64)
    np.maximum.at(peaks, labels.ravel(), foreground.ravel())

    px2_per_unit = (eff_px_per_mm ** 2) if is_metric else 1.0
    min_area_px = min_area_mm2 * (eff_px_per_mm ** 2)
    max_area_px = max_area_mm2 * (eff_px_per_mm ** 2)

    # Half-maximum refinement (GRADED_SPOT_HALF_MAX), vectorised over every
    # component at once: keep a texel only where it clears half its OWN
    # component's peak.
    half_cut = np.maximum(contrast_min, GRADED_SPOT_HALF_MAX * peaks[labels])
    refined = (labels > 0) & (foreground >= half_cut)
    refined_labels = np.where(refined, labels, 0)
    refined_area = np.bincount(refined_labels.ravel(), minlength=n_labels)
    # A generous pre-gate on the RAW area spares the per-component work for
    # the thousands of grain specks the half-max cannot grow.
    raw_area = stats[:, cv2.CC_STAT_AREA]

    records: list[tuple[int, str, float, float, tuple[float, float]]] = []
    footprints = np.zeros(foreground.shape, dtype=np.int32)
    for i in range(1, n_labels):
        area_px = int(refined_area[i])
        if raw_area[i] < min_area_px or area_px < min_area_px or area_px > max_area_px:
            continue
        top, left = int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_LEFT])
        h, w = int(stats[i, cv2.CC_STAT_HEIGHT]), int(stats[i, cv2.CC_STAT_WIDTH])
        crop = (refined_labels[top:top + h, left:left + w] == i).astype(np.uint8)
        if _component_elongation(crop) > max_elongation:
            continue
        peak = float(peaks[i])
        grade = SPOT_GRADES[2] if peak >= t_sev else (SPOT_GRADES[1] if peak >= t_mod
                                                       else SPOT_GRADES[0])
        label = len(records) + 1
        footprints[top:top + h, left:left + w][crop.astype(bool)] = label
        ys, xs = np.nonzero(crop)
        cx, cy = float(xs.mean() + left), float(ys.mean() + top)
        records.append((label, grade, area_px / px2_per_unit, peak, (cx, cy)))

    return records, units, footprints


def spots_exclusion_mask(footprints: np.ndarray, foreground: np.ndarray,
                         contrast_min: float) -> np.ndarray:
    """The texels a CONTINUOUS field must exclude because of accepted spots:
    each accepted half-maximum footprint grown back out to the detection
    cut, i.e. the whole threshold component it sits in. The half-max shape
    is a spot's size; its skirt down to the cut is still the spot's pigment
    and would inflate an evenness statistic left in.
    """
    candidate = (np.asarray(foreground, dtype=np.float64) > contrast_min).astype(np.uint8)
    accepted = np.asarray(footprints) > 0
    if not accepted.any():
        return np.zeros(candidate.shape, dtype=bool)
    n, labels = cv2.connectedComponents(candidate, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[accepted])] = True
    keep[0] = False
    return keep[labels] | accepted


def detect_banded_regions(
    foreground: np.ndarray,
    mask: np.ndarray,
    *,
    px_per_mm: float | None = None,
    band_edges: tuple[float, float, float],
    min_area_mm2: float,
    scale_mask: np.ndarray | None = None,
) -> tuple[list[tuple[int, str, float, float, tuple[float, float]]], str, np.ndarray]:
    """Partition a CONTINUOUS field into the three `SPOT_GRADES` bands by
    each texel's own value, then find connected regions WITHIN each band.
    Same return shape as `detect_graded_spots` — `(records, units,
    footprints)`, `records[i]` being `(label, grade, area, mean_value,
    centroid)` and label `i + 1` owning that record's texels.

    WHY THIS IS NOT `detect_graded_spots`. That function answers "where are
    the discrete objects, and how intense is each" — it thresholds ONCE at
    the faintest level so a lesion stays one object, then grades that object
    by its peak. Correct for a spot: a dark freckle with a soft halo is one
    freckle, not a severe core wrapped in a moderate ring wrapped in a mild
    edge.

    Erythema is not an object. There is no "a redness" to count, only a
    field that is more or less inflamed from place to place, and the
    clinically meaningful quantity is HOW MUCH AREA sits at each level.
    Thresholding it once and grading by peak gives exactly the wrong answer,
    measured: on a real red atlas the single-threshold mask merged the whole
    cheek into one component whose peak was high, so ~34% of the face came
    back as a handful of "severe regions" averaging 111mm^2 each, with the
    mild and moderate tiers holding under 3% between them.

    Banding gives the shape a reader expects and the capture devices print:
    the mild band is the broad outer halo (few, large regions), severe is
    the hot cores (many, small), moderate in between. The bands PARTITION
    the field — `[e0, e1)`, `[e1, e2)`, `[e2, inf)` — so a texel is counted
    once and the three area shares sum to the field's total coverage rather
    than nesting.

    `band_edges` is `(mild_floor, moderate_floor, severe_floor)` in
    `foreground`'s own units. Texels below `mild_floor` are unaffected skin
    and belong to no band. Units follow the usual convention: `area` is mm^2
    when `px_per_mm` is given, else px^2.
    """
    foreground = np.asarray(foreground, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if foreground.shape != mask.shape:
        raise ValueError(f"foreground {foreground.shape} and mask {mask.shape} must match")
    e0, e1, e2 = band_edges
    if not (e0 < e1 < e2):
        raise ValueError(f"band edges must be strictly ascending, got {band_edges}")

    eff_px_per_mm, is_metric = _effective_px_per_mm(
        mask if scale_mask is None else scale_mask, px_per_mm)
    units = "mm" if is_metric else "relative"
    footprints = np.zeros(foreground.shape, dtype=np.int32)
    if not mask.any():
        return [], units, footprints

    px2_per_unit = (eff_px_per_mm ** 2) if is_metric else 1.0
    min_area_px = min_area_mm2 * (eff_px_per_mm ** 2)
    records: list[tuple[int, str, float, float, tuple[float, float]]] = []

    # Faintest band first, so `records` (and therefore the label order) runs
    # mild -> moderate -> severe. A renderer drawing labels in order then
    # paints the hot cores last, on top of their own halo.
    for grade, (lo, hi) in zip(SPOT_GRADES, ((e0, e1), (e1, e2), (e2, np.inf))):
        band = (mask & (foreground >= lo) & (foreground < hi)).astype(np.uint8)
        if not band.any():
            continue
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            band, connectivity=8)
        for i in range(1, n_labels):
            area_px = int(stats[i, cv2.CC_STAT_AREA])
            if area_px < min_area_px:
                continue
            top, left = int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_LEFT])
            h, w = int(stats[i, cv2.CC_STAT_HEIGHT]), int(stats[i, cv2.CC_STAT_WIDTH])
            crop = labels[top:top + h, left:left + w] == i
            label = len(records) + 1
            footprints[top:top + h, left:left + w][crop] = label
            # MEAN, not peak: a band already fixes the value range, so the
            # peak carries almost no information inside it. The mean says
            # where in its own band the region actually sits.
            mean_v = float(foreground[top:top + h, left:left + w][crop].mean())
            cx, cy = centroids[i]
            records.append((label, grade, area_px / px2_per_unit, mean_v,
                             (float(cx), float(cy))))

    return records, units, footprints


def detect_dark_patches(
    gray: np.ndarray,
    mask: np.ndarray,
    *,
    px_per_mm: float | None,
    scale_mask: np.ndarray | None = None,
    polarity: str = "dark",
    min_area_mm2: float = PATCH_MIN_AREA_MM2,
    max_diameter_mm: float = PATCH_MAX_DIAMETER_MM,
    emit_footprints: bool = False,
) -> tuple[list[Blob], str] | tuple[list[Blob], str, np.ndarray]:
    """Large dark PATCHES in a single-channel image: the smudge above a brow,
    the streaks under an eye — structures 10-40 mm across that read clearly to
    a human and are invisible to `detect_blobs`.

    Deliberately NOT a variant of `detect_blobs`. That detector is built
    around point blobs: a LoG scale stack, per-seed Otsu refinement, a
    circularity gate — all of which are wrong for an elongated 30 mm smudge
    (its LoG support fuses with everything nearby, its refinement window is a
    point's, and its shape fails any circularity test). This pass inverts the
    approach: SMOOTH AWAY the point scale entirely, subtract a background too
    large to absorb a patch, and take the surviving dark regions themselves as
    the footprints. Connected components — the exact mechanism that breaks on
    dense speckle — are the correct segmentation here, because the smoothing
    guarantees nothing speckle-sized survives to connect.

    `gray` is the working image, in whatever units the CALLER's own field
    uses — this function forms no opinion beyond `polarity`. `polarity`
    matches `detect_blobs`' own vocabulary: `"dark"` (default) means a patch
    reads LOWER than its local background — a UV/photo capture, where more
    pigment is a darker pixel; `"light"` means a patch reads HIGHER — a
    chromophore/index map (brown's melanin channel), where more pigment is a
    larger number, not a darker one. `PATCH_ABS_FLOOR`/the median-filter cast
    below are calibrated in roughly-0-255 grey-level magnitudes; a caller
    whose native scale is not already in that neighbourhood (melanin is
    [0,1]) must pre-scale `gray` itself before calling — same "the caller
    knows its own units, this shared primitive does not guess them" rule
    `analysis.register`'s RMS-gate docstring states for a non-metric mesh.

    Returns `Blob`s: `area`/`diameter` in mm/mm² when metric, else px (same
    `units` contract as `detect_blobs`); `mean_intensity`/`peak_intensity`
    are patchiness above/below local background IN THE CALLER'S OWN SCALE
    (whatever `gray` was, including any pre-scaling the caller applied) — a
    caller that pre-scaled `gray` must divide back out to recover its native
    units, exactly as it would after `detect_blobs`. With `emit_footprints`,
    also an int32 label map, label `i+1` == blob `i`, ordered by prominence
    (so a capped list keeps the strongest).
    """
    import cv2

    gray = np.asarray(gray, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if gray.ndim != 2 or mask.shape != gray.shape:
        raise ValueError("detect_dark_patches expects matching 2-D gray/mask")
    if polarity not in ("dark", "light"):
        raise ValueError(f"polarity must be 'dark' or 'light', got {polarity!r}")

    def _empty():
        if emit_footprints:
            return [], units, np.zeros(gray.shape, dtype=np.int32)
        return [], units

    eff_px_per_mm, is_metric = _effective_px_per_mm(
        mask if scale_mask is None else scale_mask, px_per_mm)
    units = "mm" if is_metric else "relative"
    if not mask.any():
        return _empty()

    # `signed` folds polarity so everything below always looks for a
    # HIGH-relative-to-background region, exactly `detect_blobs`' own idiom
    # (`_polarity_signed` + a signed field, never a second branch downstream).
    # `local_background` is an exact median — anti-symmetric under negation
    # pixel-for-pixel (median/order-statistics commute with sign flip at
    # every step: global-median fill, the AREA-downsample, the scipy median
    # filter, the LINEAR upsample) — so for the default `polarity="dark"`
    # this reduces ALGEBRAICALLY to the exact original `background - gray`
    # formula: zero behaviour change for the caller this was already
    # verified against (UV spots).
    signed = _polarity_signed(gray, polarity)
    background = local_background(signed, mask, sigma_mm=PATCH_BG_SIGMA_MM,
                                   px_per_mm=px_per_mm)
    darkness = np.clip(signed - background, 0.0, None)
    darkness[~mask] = 0.0

    k = _odd(max(3, int(round(2.0 * PATCH_MEDIAN_RADIUS_MM * eff_px_per_mm))))
    # medianBlur floats only up to ksize 5 — uint8 admits any odd size, and
    # grey-level quantisation is far below the darkness floor anyway.
    dark_u8 = np.clip(darkness, 0.0, 255.0).astype(np.uint8)
    smoothed = cv2.medianBlur(dark_u8, k).astype(np.float64)

    vals = smoothed[mask]
    thr = max(PATCH_ABS_FLOOR, float(np.percentile(vals, PATCH_DARK_PCTL)))
    cand = mask & (smoothed > thr)
    if not cand.any():
        return _empty()

    open_r = max(1, int(round(PATCH_OPEN_RADIUS_MM * eff_px_per_mm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
    if not cand.any():
        return _empty()

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8)

    min_area_px2 = min_area_mm2 * eff_px_per_mm ** 2
    max_area_px2 = math.pi * (max_diameter_mm * eff_px_per_mm / 2.0) ** 2
    max_dim_px = max_diameter_mm * eff_px_per_mm * 1.5   # elongated allowance

    scored: list[tuple[float, int]] = []
    for label in range(1, n_labels):
        area_px = float(stats[label, cv2.CC_STAT_AREA])
        if not (min_area_px2 <= area_px <= max_area_px2):
            continue
        bw = float(stats[label, cv2.CC_STAT_WIDTH])
        bh = float(stats[label, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > max_dim_px:
            continue
        comp = labels == label
        hull_pts = cv2.convexHull(np.column_stack(np.nonzero(comp))[:, ::-1].astype(np.int32))
        hull_area = float(cv2.contourArea(hull_pts)) or 1.0
        if area_px / hull_area < PATCH_MIN_SOLIDITY:
            continue
        mean_dark = float(smoothed[comp].mean())
        # Prominence: how dark × how big. `sqrt` keeps one huge faint region
        # from outranking several clearly dark real patches.
        scored.append((mean_dark * math.sqrt(area_px), label))

    if not scored:
        return _empty()
    scored.sort(key=lambda t: -t[0])
    scored = scored[:PATCH_MAX_COUNT]

    footprints = np.zeros(gray.shape, dtype=np.int32) if emit_footprints else None
    blobs: list[Blob] = []
    for _score, label in scored:
        comp = labels == label
        area_px = float(comp.sum())
        u8 = comp.astype(np.uint8)
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = max((cv2.arcLength(c, True) for c in contours), default=0.0)
        circularity = (4.0 * math.pi * area_px / perimeter ** 2) if perimeter > 0 else 0.0
        cx, cy = centroids[label]
        dark_vals = smoothed[comp]
        if is_metric:
            area_out = area_px / eff_px_per_mm ** 2
            diameter_out = 2.0 * math.sqrt(area_px / math.pi) / eff_px_per_mm
        else:
            area_out = area_px
            diameter_out = 2.0 * math.sqrt(area_px / math.pi)
        blobs.append(Blob(
            area=area_out, diameter=diameter_out, circularity=circularity,
            centroid=(float(cx), float(cy)),
            mean_intensity=float(dark_vals.mean()),
            peak_intensity=float(dark_vals.max()),
            boundary_gradient=0.0,
        ))
        if footprints is not None:
            footprints[comp] = len(blobs)

    if footprints is not None:
        return blobs, units, footprints
    return blobs, units
