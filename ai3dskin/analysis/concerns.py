# SPDX-License-Identifier: Apache-2.0
"""Per-zone concern metrics.

Works entirely in PHOTO space, on one pose's mode images at a time — the
caller (the analysis stage, `analysis/stage.py`) invokes this once per primary pose
with that pose's zone masks. `mode_images` values are HxWx3 **uint8 RGB**
(NOT cv2's default BGR — chosen because the test images and every caller
that decodes device PNGs via PIL already hand us RGB; converting here would
be a silent extra step for every caller to get right).

Five concerns, five extractors, one shared shape: read the metric's primary
mode, fall back to a chromophore/high-pass proxy when that mode is missing,
aggregate over `zone ∧ face` (minus any excluded pixels) into one raw float
per zone. Raw numbers are NOT yet severities — `severity.py` bands them.

Sign/aggregation choices worth flagging for the next reader:

* **red/brown** intensity maps are `1 − gray/255` on the device's own
  05/07 exports: those exports paint concern-free skin near-white and
  concern-heavy skin dark-saturated (verified against a real device export), so
  darker = more signal. The CPL fallback reuses `texturing.chroma`'s OD
  unmixing directly (already normalized to the same [0, 1] "more signal is
  higher" convention).
* **pores/wrinkles** run at a NORMALIZED scale (resize so the caller's
  measured inter-eye-centroid distance becomes `PORES_NORM_IPD_PX`) before
  any sigma is applied, so a σ in pixels means the same physical pore/wrinkle
  size on every photo regardless of camera distance or crop. Without a real
  IPD measurement (`norm_scale_ipd_px=None` — every unit test today,
  since zone-fitting owns landmark extraction) the scale factor is 1.0 and
  sigmas are literal pixels; still deterministic, just not IPD-normalized.
* **wrinkles** ridge energy: the concern definition calls for "the smaller Hessian
  eigenvalue (dark ridges)". Taken literally on the raw intensity Hessian,
  the algebraically SMALLER eigenvalue of a dark groove is the near-zero
  along-the-ridge curvature — it does not discriminate a groove from flat
  skin. What *does* discriminate is the transverse curvature, which is the
  algebraically LARGER eigenvalue of the raw-intensity Hessian (a dark
  groove is concave-up across its width, so transverse curvature is a large
  POSITIVE number; a bright ridge is concave-down there instead). These are
  the same quantity up to sign: the "smaller eigenvalue of the darkness
  map's Hessian" the definition describes is `Hessian(255 − gray)`, whose
  eigenvalues are the negatives of `Hessian(gray)`'s — so its smaller
  (most negative) eigenvalue equals `−λ_max(Hessian(gray))`, and its
  absolute value is `λ_max(Hessian(gray))` when positive. We compute that
  directly (`_ridge_response`) and clip at zero so a bright ridge (negative
  λ_max) contributes nothing, matching the definition's "(dark ridges)" scope.
* **pores** blob response is `|blur(σ1) − blur(σ2)|` (magnitude, not
  signed): a pore can show as a slightly darker dip or a specular highlight
  depending on polarization mode, and the definition's own fallback source list
  (PPL or RGB) spans both regimes. Sign-agnostic response with a
  local-maxima test isolates "a blob is here" without betting on which way
  it points.

Nine-concern integration — this module also owns the full 9-concern
INTEGRATION, in a separate section at the bottom of the file:

* `CONCERNS` grows from 5 to 9; `LEGACY_CONCERNS` is the original 5,
  kept as its own name so `compute_zone_metrics` above — every number in
  it — never changes shape or value because of that growth.
* `compute_new_concern_payloads` wires the 4 NEW concerns (`pigment`,
  `uv_spots`, `porphyrin`, `acne`) to their own already-built modules
  (`analysis.pigment`/`analysis.uvmetrics`/`analysis.acne`), sharing one
  melanin extraction across pigment/brown-spot/porphyrin so the added
  concerns don't multiply chroma-unmixing cost (the integration must not
  blow up runtime).
* `compute_all_concerns` is the one-call entry point: all 9 concerns, each
  carrying the standard provenance block (`concern`, `available`,
  `source_modes`, `units`, `bands_provisional`, `flags`, `reason_absent`)
  so a caller never has to special-case which half of the vocabulary it is
  reading.
* `pores`/`wrinkles` deliberately still run through THIS file's own legacy
  scalar extractors, not the richer `analysis.pores`/`analysis.wrinkles`
  modules that already exist in this tree — swapping the scoring path
  (aligning the pipeline to the capture device's own ground truth) is
  separate work; the regression guard requires the 5 legacy
  concerns' numbers to be unchanged.
"""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from ai3dskin.texturing import chroma

# ── mode-id contract (texturing.channelmap.CHANNELS) ──────────────────────────────
MODE_RGB = 1
MODE_CPL = 2
MODE_PPL = 3
MODE_TEXTURE = 4
MODE_RED = 5
MODE_BROWN = 7
MODE_UV = 8

# The 5 concerns THIS file's own extractors compute (unchanged since the
# first version) —
# `compute_zone_metrics`'s permanent seed set. Kept as its own name (never
# folded into the public `CONCERNS` below) so growing `CONCERNS` for the
# full 9-concern vocabulary can never change what
# `compute_zone_metrics` itself returns — every downstream consumer
# (the consuming application's stored concerns, `severity.assemble_payload`)
# already depends on those numbers staying exactly as they are.
LEGACY_CONCERNS = ("red", "brown", "texture", "pores", "wrinkles")

# The 4 new concerns — each wired to its
# own module by `compute_new_concern_payloads` below, never computed here.
NEW_CONCERNS = ("pigment", "uv_spots", "porphyrin", "acne")

#: FINDING LAYERS — emitted and merged exactly like a concern, but deliberately
#: NOT part of `CONCERNS`. They carry a full provenance envelope
#: and their own lesions, and they are ignored by the radar, the chips and the
#: banding — which is right for a layer whose value is identity ("this spot is
#: 18% lighter than in March") rather than a 1-5 burden score.
#:
#: `brown_spots` specifically must NOT be folded into the legacy `brown`
#: concern: that key is already calibrated (`bands_provisional: false`) and is
#: what every historical scan reads, and the two are computed from different
#: capture modes (7 vs 2), so one envelope cannot describe both.
FINDING_LAYERS = ("brown_spots", "red_areas")
#: `red_areas` joins on the same terms and for the same reason: `red` is
#: already a calibrated radar score answering "how red is this face", and this
#: layer answers "how much of it, and how badly" by partitioning the same
#: field into severity bands. Two gauges for one clinical question would put a
#: weaker, uncalibrated claim beside a stronger one — so this one carries
#: `global: None` and stays off the radar. See `analysis/redness.py`.

# Full concern vocabulary: the 5 legacy concerns, then the 4 new ones, in
# their canonical naming order.
CONCERNS = LEGACY_CONCERNS + NEW_CONCERNS

# ── tuning constants ─────────────────────────────────────────────────────
TEXTURE_WINDOW_DIVISOR = 40.0   # local-std window ≈ face_width / this, odd
TEXTURE_MIN_WINDOW = 5

PORES_NORM_IPD_PX = 240.0       # normalized-scale inter-eye-centroid distance
PORES_SIGMA1 = 1.5
PORES_SIGMA2 = 3.5
PORES_MAXIMA_PERCENTILE = 95.0  # local maxima must exceed this zone percentile
PORES_AREA_UNIT = 1e4           # raw = maxima_count / zone_area_at_norm_scale * this

WRINKLE_SIGMAS = (2.0, 4.0)
WRINKLE_TOP_DECILE_PERCENTILE = 90.0   # "zone mean of top-decile response"
WRINKLE_HYSTERESIS_LO_PERCENTILE = 70.0   # overlay: weak edge of hysteresis band
WRINKLE_HYSTERESIS_HI_PERCENTILE = 92.0   # overlay: strong seed of hysteresis band
WRINKLE_HYSTERESIS_MAX_ITERS = 12         # bounded flood-fill growth passes


# ── small shared primitives ────────────────────────────────────────────────


def _gray(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> float64 HxW luma. HxW input passes through
    unchanged (as float64) — a convenience for synthetic single-channel
    test arrays that don't bother constructing a 3-channel image."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    raise ValueError(f"expected an HxW or HxWx3 RGB image, got shape {arr.shape}")


def _face_width_px(face_mask: np.ndarray) -> float:
    cols = np.where(face_mask.any(axis=0))[0]
    if cols.size == 0:
        return float(face_mask.shape[1])
    return float(cols.max() - cols.min() + 1)


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def _zone_pixels(zone_mask: np.ndarray, face_mask: np.ndarray,
                  exclude_mask: np.ndarray | None = None) -> np.ndarray:
    m = zone_mask & face_mask
    if exclude_mask is not None:
        m = m & ~exclude_mask
    return m


def _norm_scale_factor(norm_scale_ipd_px: float | None) -> float:
    if not norm_scale_ipd_px or norm_scale_ipd_px <= 0:
        return 1.0
    return PORES_NORM_IPD_PX / float(norm_scale_ipd_px)


def _resize_gray_and_masks(gray: np.ndarray, face_mask: np.ndarray, scale: float
                            ) -> tuple[np.ndarray, np.ndarray]:
    if scale == 1.0:
        return gray, face_mask
    h, w = gray.shape
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    gray_n = cv2.resize(gray.astype(np.float64), (nw, nh), interpolation=cv2.INTER_LINEAR)
    face_n = cv2.resize(face_mask.astype(np.uint8), (nw, nh),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    return gray_n, face_n


def _resize_mask(mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if mask.shape == (h, w):
        return mask
    return cv2.resize(mask.astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_NEAREST).astype(bool)


# ── red / brown: device-map intensity with a chromophore-OD fallback ───────


def _red_intensity_map(mode_images: dict[int, np.ndarray],
                        face_mask: np.ndarray) -> np.ndarray | None:
    img = mode_images.get(MODE_RED)
    if img is not None:
        return 1.0 - _gray(img) / 255.0
    cpl = mode_images.get(MODE_CPL)
    if cpl is None:
        return None
    _, red = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), face_mask)
    return red.astype(np.float64)


def _brown_intensity_map(mode_images: dict[int, np.ndarray],
                          face_mask: np.ndarray,
                          exclude_mask: np.ndarray | None) -> np.ndarray | None:
    img = mode_images.get(MODE_BROWN)
    if img is not None:
        return 1.0 - _gray(img) / 255.0
    cpl = mode_images.get(MODE_CPL)
    if cpl is None:
        return None
    # Brow/lash pixels are near-black in every mode and would otherwise
    # latch onto the white-reference (P99) and normalization (P5/P95)
    # percentiles chroma.chromophore_maps computes internally — exclude them
    # from `covered` here, not just from the zone aggregate below, or the
    # fallback's normalization is corrupted face-wide by a local artifact.
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    brown, _ = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), covered)
    return brown.astype(np.float64)


# ── texture: local std, high-pass fallback ─────────────────────────────────


def _local_std(gray: np.ndarray, window: int) -> np.ndarray:
    ksize = (window, window)
    mean = cv2.boxFilter(gray, ddepth=-1, ksize=ksize, normalize=True)
    sq_mean = cv2.boxFilter(gray * gray, ddepth=-1, ksize=ksize, normalize=True)
    var = np.clip(sq_mean - mean * mean, 0.0, None)
    return np.sqrt(var)


def _texture_map(mode_images: dict[int, np.ndarray], face_mask: np.ndarray) -> np.ndarray | None:
    window = _odd(max(TEXTURE_MIN_WINDOW, int(round(_face_width_px(face_mask)
                                                      / TEXTURE_WINDOW_DIVISOR))))
    img = mode_images.get(MODE_TEXTURE)
    if img is not None:
        return _local_std(_gray(img), window)
    img_ppl = mode_images.get(MODE_PPL)
    if img_ppl is None:
        return None
    gray = _gray(img_ppl)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=window / 2.0)
    return np.abs(gray - blurred)


# ── pores: sign-agnostic DoG blob density ──────────────────────────────────


def _pore_source_gray(mode_images: dict[int, np.ndarray]) -> np.ndarray | None:
    img = mode_images.get(MODE_PPL)
    if img is None:
        img = mode_images.get(MODE_RGB)
    return None if img is None else _gray(img)


def _dog_response(gray: np.ndarray, sigma1: float, sigma2: float) -> np.ndarray:
    g1 = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma1)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma2)
    return np.abs(g1 - g2)


_HOLLOW_3X3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def _local_maxima(response: np.ndarray, valid: np.ndarray, percentile: float) -> np.ndarray:
    """3x3-max-filter local-maxima test, restricted to `valid` and above the
    given percentile of `response` computed over `valid` only.

    The neighbor max is taken over a HOLLOW 3x3 kernel (excludes the center
    pixel) and compared with STRICT inequality — an inclusive kernel with
    `>=` degenerates on any near-flat run: every pixel in a constant-valued
    plateau equals its own inclusive dilation, so the whole plateau would
    pass as "maxima" once it happens to sit in the top percentile (which it
    trivially does when the entire response is near-constant, e.g. a
    genuinely pore-free patch dominated by convolution edge artifacts). The
    hollow+strict form only admits a pixel that is actually higher than
    every one of its neighbors, so a flat/near-flat region contributes zero
    maxima regardless of where the percentile cut falls.
    """
    if not valid.any():
        return np.zeros_like(valid, dtype=bool)
    thresh = float(np.percentile(response[valid], percentile))
    neighbor_max = cv2.dilate(response, _HOLLOW_3X3)
    return valid & (response > neighbor_max) & (response > thresh)


# ── wrinkles: larger Hessian eigenvalue, clipped to its dark-ridge half ────


def _ridge_response(gray: np.ndarray, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    ixx = cv2.Sobel(blurred, cv2.CV_64F, 2, 0, ksize=3)
    iyy = cv2.Sobel(blurred, cv2.CV_64F, 0, 2, ksize=3)
    ixy = cv2.Sobel(blurred, cv2.CV_64F, 1, 1, ksize=3)
    trace = ixx + iyy
    det = ixx * iyy - ixy * ixy
    disc = np.sqrt(np.clip((trace / 2.0) ** 2 - det, 0.0, None))
    lam_max = trace / 2.0 + disc   # algebraically larger eigenvalue
    return np.clip(lam_max, 0.0, None)   # dark ridges only — see module docstring


def _wrinkle_source_gray(mode_images: dict[int, np.ndarray]) -> np.ndarray | None:
    img = mode_images.get(MODE_TEXTURE)
    if img is None:
        img = mode_images.get(MODE_PPL)
    return None if img is None else _gray(img)


def _multiscale_ridge_response(gray: np.ndarray, sigmas: tuple[float, ...]) -> np.ndarray:
    stacked = np.stack([_ridge_response(gray, s) for s in sigmas], axis=0)
    return stacked.max(axis=0)


def _hysteresis(response: np.ndarray, valid: np.ndarray,
                 lo_pct: float, hi_pct: float, max_iters: int) -> np.ndarray:
    if not valid.any():
        return np.zeros_like(valid, dtype=bool)
    vals = response[valid]
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    weak = valid & (response >= lo)
    strong = valid & (response >= hi)
    result = strong.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(max_iters):
        grown = cv2.dilate(result.astype(np.uint8), kernel).astype(bool) & weak
        newly = grown & ~result
        if not newly.any():
            break
        result |= grown
    return result


# ── public API ──────────────────────────────────────────────────────────


def compute_zone_metrics(mode_images: dict[int, np.ndarray],
                          zone_masks: dict[Any, np.ndarray],
                          face_mask: np.ndarray,
                          *,
                          norm_scale_ipd_px: float | None = None,
                          exclude_mask: np.ndarray | None = None,
                          ) -> dict[str, dict[Any, float]]:
    """Raw (unbanded) concern metrics for every zone in `zone_masks`.

    `mode_images`: {mode_id -> HxWx3 uint8 RGB}, one pose's images (see
    `texturing.channelmap.CHANNELS` for the id vocabulary). `zone_masks`: {zone_id
    -> HxW bool}, same shape as the mode images. `face_mask`: HxW bool.
    `norm_scale_ipd_px`: the pose's measured inter-eye-centroid distance in
    pixels, for scale-normalizing the pores/wrinkles detectors; omit when
    unavailable (unit tests, or a zone-fit failure upstream) — the
    detectors then run at native pixel scale. `exclude_mask`: HxW bool of
    brow/lip pixels to drop from the BROWN zone aggregate (and its
    chroma-fallback normalization) before any statistic is taken — the
    known brows/lashes latch bug.

    A concern whose primary AND fallback mode are both absent from
    `mode_images` is omitted entirely for every zone (not zero — the caller
    decides how to surface "no data" via `severity.assemble_payload`'s
    coverage/status handling, this function does not guess).
    """
    # Seeded from the full (9-concern) `CONCERNS`, unchanged from before
    # the 9-concern integration (`tests/test_concerns.py::
    # test_missing_primary_and_fallback_mode_omits_the_concern` already
    # asserts every name in `CONCERNS` is a key here) — but this function
    # only EVER computes the 5 `LEGACY_CONCERNS`; the other 4 stay `{}`
    # regardless of `mode_images`, never populated by this function. A
    # caller merging this dict key-by-key (as `analysis/stage.py::_run`
    # already does) sees no difference either way; a caller reading this
    # function's return value in isolation should not mistake an
    # always-`{}` "pigment"/"uv_spots"/"porphyrin"/"acne" entry for "that
    # concern was measured and found nothing" — use
    # `compute_new_concern_payloads` / `compute_all_concerns` below for
    # those four.
    metrics: dict[str, dict[Any, float]] = {c: {} for c in CONCERNS}
    scale = _norm_scale_factor(norm_scale_ipd_px)

    red_map = _red_intensity_map(mode_images, face_mask)
    brown_map = _brown_intensity_map(mode_images, face_mask, exclude_mask)
    texture_map = _texture_map(mode_images, face_mask)

    pore_gray = _pore_source_gray(mode_images)
    pore_resp = pore_area = None
    if pore_gray is not None:
        gray_n, face_n = _resize_gray_and_masks(pore_gray, face_mask, scale)
        pore_resp = _dog_response(gray_n, PORES_SIGMA1, PORES_SIGMA2)
        pore_face_n = face_n
        pore_shape = gray_n.shape

    wrinkle_gray = _wrinkle_source_gray(mode_images)
    wrinkle_resp = None
    if wrinkle_gray is not None:
        wgray_n, wface_n = _resize_gray_and_masks(wrinkle_gray, face_mask, scale)
        wrinkle_resp = _multiscale_ridge_response(wgray_n, WRINKLE_SIGMAS)
        wrinkle_shape = wgray_n.shape

    for zid, zmask in zone_masks.items():
        if red_map is not None:
            m = _zone_pixels(zmask, face_mask)
            if m.any():
                metrics["red"][zid] = float(red_map[m].mean())

        if brown_map is not None:
            m = _zone_pixels(zmask, face_mask, exclude_mask)
            if m.any():
                metrics["brown"][zid] = float(brown_map[m].mean())

        if texture_map is not None:
            m = _zone_pixels(zmask, face_mask)
            if m.any():
                metrics["texture"][zid] = float(texture_map[m].mean())

        if pore_resp is not None:
            zmask_n = _resize_mask(zmask, pore_shape)
            m = zmask_n & pore_face_n
            area = int(m.sum())
            if area > 0:
                maxima = _local_maxima(pore_resp, m, PORES_MAXIMA_PERCENTILE)
                metrics["pores"][zid] = float(maxima.sum()) / area * PORES_AREA_UNIT

        if wrinkle_resp is not None:
            zmask_n = _resize_mask(zmask, wrinkle_shape)
            m = zmask_n & wface_n
            if m.any():
                thresh = np.percentile(wrinkle_resp[m], WRINKLE_TOP_DECILE_PERCENTILE)
                top = wrinkle_resp[m] >= thresh
                metrics["wrinkles"][zid] = float(wrinkle_resp[m][top].mean())

    return metrics


def detect_overlays(mode_images: dict[int, np.ndarray],
                     face_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per-pose detection masks for 3D overlay baking, in the SAME pixel
    grid as `mode_images` (no scale normalization — overlays are baked
    through the pose's existing photo-space registration, so they must
    stay pixel-aligned to the source photos, unlike the scale-normalized
    zone metrics above).

    Returns `{'wrinkles': HxW bool, 'pores': HxW bool}`; a concern whose
    source mode is unavailable is simply absent from the result.
    """
    out: dict[str, np.ndarray] = {}

    wrinkle_gray = _wrinkle_source_gray(mode_images)
    if wrinkle_gray is not None:
        resp = _multiscale_ridge_response(wrinkle_gray, WRINKLE_SIGMAS)
        out["wrinkles"] = _hysteresis(resp, face_mask, WRINKLE_HYSTERESIS_LO_PERCENTILE,
                                       WRINKLE_HYSTERESIS_HI_PERCENTILE,
                                       WRINKLE_HYSTERESIS_MAX_ITERS)

    pore_gray = _pore_source_gray(mode_images)
    if pore_gray is not None:
        resp = _dog_response(pore_gray, PORES_SIGMA1, PORES_SIGMA2)
        out["pores"] = _local_maxima(resp, face_mask, PORES_MAXIMA_PERCENTILE)

    return out


# ═══════════════════════════════════════════════════════════════════════
# Full 9-concern integration
# ═══════════════════════════════════════════════════════════════════════
#
# Everything above this line is the ORIGINAL 5-concern extraction machinery
# (module docstring's opening sections) — untouched. Everything below wires
# the 4 NEW concerns (`analysis.pigment` / `analysis.uvmetrics` /
# `analysis.acne` — each built and tested independently) into ONE
# per-pose call, and gives every concern, old and new alike, the standard "provenance block" so a caller never has
# to special-case which half of the 9-concern vocabulary it is reading.
#
# `pigment`/`uvmetrics`/`acne` are imported LAZILY (inside the functions
# below, not at module scope) purely to keep the dependency graph acyclic:
# `analysis.pigment` itself does `from analysis.concerns import MODE_CPL`,
# so a module-level `from analysis import pigment` here would be a real
# import cycle. Deferring the import to call time (this codebase's own
# established pattern for exactly this situation — see e.g.
# `analysis.lesions.local_background`'s lazy `scipy` import) breaks it: by
# the time these functions actually RUN, every module involved has already
# finished loading.

# (primary, fallback) channel per legacy concern — mirrors each private
# `_*_map` / `_*_source_gray` helper's own `mode_images.get(primary) or
# mode_images.get(fallback)` chain above exactly (never both at once for
# these five). A separate, explicit table rather than re-deriving it from
# those functions' internals (which would mean calling them twice: once to
# learn "which mode did you use", once for the real value) —
# `tests/test_concerns_integration.py` asserts this table agrees with the
# real fallback behaviour above, so a future edit to one side can't
# silently drift from the other.
_LEGACY_SOURCE_MODES: dict[str, tuple[int, int | None]] = {
    "red": (MODE_RED, MODE_CPL),
    "brown": (MODE_BROWN, MODE_CPL),
    "texture": (MODE_TEXTURE, MODE_PPL),
    "pores": (MODE_PPL, MODE_RGB),
    "wrinkles": (MODE_TEXTURE, MODE_PPL),
}


def _legacy_provenance(concern: str, raw_by_zone: dict[Any, float],
                        mode_images: dict[int, np.ndarray]) -> dict[str, Any]:
    """The standard provenance block
    for one of the 5 LEGACY concerns — built from `mode_images` alone,
    NEVER from whether `raw_by_zone` happens to be empty. Those are two
    different conditions: a mode being absent (absence propagates — the concern
    must read as absent) versus a mode being present but this particular
    `zone_masks`/`face_mask` pair having no covered pixels in any zone (a
    milder, genuinely different "measured, nothing to score here" case
    that a caller's own coverage/status handling already covers elsewhere,
    e.g. `severity.assemble_payload`'s `insufficient_data` zone status).
    Conflating the two would misreport a real but zone-empty capture as
    "concern absent", which is its own kind of dishonesty this function
    exists to avoid.

    `units` is always `'relative'` when available: none of these five
    extractors have ever taken an mm scale (see module's opening
    docstring) — `None` when absent, matching every other concern's
    convention of never claiming a unit for a measurement that never ran.

    `bands_provisional` is READ from `severity.BANDS_PROVISIONAL`, never
    hardcoded here: only red/brown/texture were calibrated against
    real-skin fixture crops (not distributed with this repository) —
    pores/wrinkles are order-of-magnitude
    estimates by `severity.py`'s own admission, and a blanket `False`
    across all five told the UI two uncalibrated scores were as trustworthy
    as the three tuned ones. Imported
    lazily for the same acyclicity reason the concern modules below are:
    `severity` -> `pigment` -> `concerns` is a module-level cycle if this
    import happens at load time.
    """
    from ai3dskin.analysis.severity import BANDS_PROVISIONAL

    primary, fallback = _LEGACY_SOURCE_MODES[concern]
    if primary in mode_images:
        source_modes: list[int] = [primary]
    elif fallback is not None and fallback in mode_images:
        source_modes = [fallback]
    else:
        source_modes = []
    available = bool(source_modes)
    reason = None
    if not available:
        wanted = [m for m in (primary, fallback) if m is not None]
        reason = "mode " + " or ".join(str(m) for m in wanted) + " not present in export"
    block: dict[str, Any] = {
        "concern": concern,
        "available": available,
        "source_modes": source_modes,
        "units": "relative" if available else None,
        "bands_provisional": BANDS_PROVISIONAL[concern],
        "flags": [],
        "reason_absent": reason,
    }
    if available:
        block["raw_by_zone"] = dict(raw_by_zone)
    return block


def _absent_new_concern_block(concern: str, source_modes: list[int], reason: str) -> dict[str, Any]:
    """Standard absent-shape for a NEW concern whose own module returns a
    bare `None` on mode absence (`analysis.pigment.compute_pigment` /
    `detect_brown_spots` — unlike `analysis.uvmetrics` / `analysis.acne`,
    which already build their own correctly-shaped absent dict, reused
    verbatim below). `zones`/`global` are present but trivially empty
    (`{}` / `None`) rather than omitted, matching the shape those other
    three modules already ship — consistent across all four new concerns,
    and still never a fabricated score."""
    block = {
        "concern": concern, "available": False, "source_modes": source_modes,
        "units": None, "bands_provisional": True, "flags": [], "reason_absent": reason,
        "zones": {}, "global": None,
    }
    if concern in FINDING_LAYERS:
        # Same KEYS as the available shape, so a reader's field access never
        # has to branch on availability — only the values say "not measured".
        block.update({"lesions": [], "totals": None, "uv_space": None})
    return block


def compute_new_concern_payloads(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    px_per_mm: float | None = None,
    uv_per_mm: float | None = None,
    #: The pore detector's (`analysis.pores`) already-computed footprints.
    #: Porphyrin's follicular co-location constraint needs them, and recomputing costs a full
    #: detection pass per pose.
    pore_mask: np.ndarray | None = None,
    fitzpatrick: str | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    mesh: dict[str, Any] | None = None,
    device_scores: dict[str, float] | None = None,
    emit_footprints: bool = False,
    #: This pose's own fit of the zones OTHER poses score. The finding
    #: layers (`red_areas`, `brown_spots`, `uv_spots`) read it: they detect
    #: over the whole face and attribute each finding to its majority zone,
    #: so they must know which zones are not theirs to report
    #: (`lesions.attribute_to_zones`).
    foreign_zone_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    """The 4 NEW concerns, wired to their own modules, over ONE
    pose's photo-space `mode_images` / `zone_masks` / `face_mask` — the
    SAME per-pose calling convention `compute_zone_metrics` already uses.
    A future multi-pose caller merges across poses exactly the way
    `analysis/stage.py::_run` already merges `compute_zone_metrics`'s own
    output today: each zone is scored by exactly one primary pose
    (`zonefit.primary_pose_map()`), so per concern, `merged["zones"].
    update(pose_result["zones"])` plus `merged["lesions"].extend(pose_
    result["lesions"])` (where a "lesions" key exists) is the whole merge
    — nothing here computes anything pose-spanning on its own.

    Cross-concern wiring, all optional/best-effort — a wiring input being
    unavailable degrades gracefully (per each module's own documented
    behaviour) and never takes another concern down with it:
      * `pigment` and the brown-spot pass share ONE melanin extraction
        (`pigment.melanin_index_map`) — chroma unmixing runs over the
        whole face once, not twice, a real cost saver (the integration
        must not blow up runtime).
      * `pigment`'s continuous field EXCLUDES the brown-spot footprint
        ("no double-counting") via that same brown-spot pass.
      * `uv_spots`' hidden-vs-visible headline registers against those
        same brown-spot lesions.
      * `porphyrin` reuses the SAME melanin map for its own internal
        brown-co-location pore-mask rejection — one fewer chroma pass.
      * `acne` is corroborated by `porphyrin`'s lesions and,
        when `mesh` is supplied, classified with real elevation; without
        it, `acne` still runs (CPL is its only REQUIRED mode) with every
        elevation-dependent subtype downgraded to `unknown` — exactly
        `analysis.acne.compute_acne`'s own documented, tested behaviour,
        not a limitation introduced here.

    NOT wired here (see this file's module docstring): `brown`'s
    discrete-lesion upgrade does not replace the legacy `brown` block —
    its melanin reuse above is purely a performance optimisation, never a
    change to `brown`'s own numbers; `pores`/`wrinkles` stay on the legacy
    scalar path.

    Two scales, deliberately separate, NEVER interchangeable:
      * `px_per_mm` — RASTER pixels per mm, for every detector's own
        physical-size gates.
      * `uv_per_mm` — UV-distance-units per mm, for anything matching on
        `Lesion.centroid_uv` (`uv_spots`' hidden-vs-visible registration
        against brown spots). `analysis.lesions`' module docstring defines
        that contract; forwarding the raster scale into it inflates a 2mm
        gate to 1200x the whole [0,1] atlas and silently pins `hidden_pct`
        — the most persuasive number in a consultation — at 0%. None keeps
        `match_lesions`' documented relative fallback, which is the right
        answer while centroids are photo-frame normalised.

    `mesh`, when given, is `{"verts", "faces", "vertex_uv",
    "factor_mm_per_unit", "smooth_radius", "exclude_radius"}` — threaded
    straight through to `acne.compute_acne`'s identically-named
    parameters (a plain dict here, not a new dataclass, since exactly one
    caller needs this bundle). Note this function works in PHOTO space
    while `compute_acne` defaults to an ATLAS bake, so it declares
    `input_uv_space` explicitly: with no real `pixel_to_uv` injected, acne
    reports every subtype `unknown` and flags
    `coordinate_space_unverified` instead of sampling the mesh at a
    photo-frame coordinate (see `compute_acne`'s own docstring — the wrong
    vertices still have neighbours, so that failure is silent).
    `device_scores`, when given, is `{concern:
    device_score}` for whichever of pigment/uv_spots/porphyrin the caller
    has the capture device's own 0-100-higher-better score for — passed
    through verbatim; never used to derive OUR severity.

    Returns exactly `{"pigment", "uv_spots", "porphyrin", "acne"}` — never
    `"brown"` / `"pores"` / `"wrinkles"`. Raises whatever the underlying
    modules raise (e.g. a shape mismatch): this is a library call, not a
    pipeline stage — fail-open is `analysis.stage.run_analysis`'s job, one
    layer up, the same posture `compute_zone_metrics` already takes.
    """
    from ai3dskin.analysis import acne as acne_lib
    from ai3dskin.analysis import lesions as lesions_lib
    from ai3dskin.analysis import pigment as pigment_lib
    from ai3dskin.analysis import redness as redness_lib
    from ai3dskin.analysis import uvmetrics as uv_lib

    device_scores = device_scores or {}
    mesh = mesh or {}
    out: dict[str, dict[str, Any]] = {}

    # ── pigment (CPL unmixing) + brown-spot lesions (device brown map) ──
    #
    # Two fields, deliberately: `pigment`'s evenness bands were fitted on
    # the CPL unmixing and stay on it; the spot layer reads the device's
    # own brown map first (`pigment.brown_spot_field` — the same preference
    # the scalar `brown` has always had), because on real faces the
    # unmixing keeps eye-socket and nostril shading as "melanin" where the
    # device's map shows the freckles as dots. Absence is resolved per
    # field, so a scan with channel `brown` but no CPL keeps its spots.
    melanin = pigment_lib.melanin_index_map(mode_images, face_mask, exclude_mask)
    spot_field, spot_mode = pigment_lib.brown_spot_field(mode_images, face_mask, exclude_mask)
    brown_lesions = None
    if melanin is None:
        out["pigment"] = _absent_new_concern_block(
            "pigment", [MODE_CPL], f"CPL mode ({MODE_CPL}) not present in export")
    if spot_field is None:
        # The finding layer goes absent with its own reason
        # rather than vanishing, so a client can tell "no source" from "no spots".
        out["brown_spots"] = _absent_new_concern_block(
            "brown_spots", [MODE_BROWN, MODE_CPL],
            f"neither brown map (mode {MODE_BROWN}) nor CPL (mode {MODE_CPL}) present in export")
    else:
        brown = pigment_lib.classify_brown_spots(
            spot_field, zone_masks, face_mask, px_per_mm=px_per_mm,
            exclude_mask=exclude_mask, px_to_uv=pixel_to_uv,
            # The true per-spot shapes, for the atlas overlay. Handed out of
            # band below (never into the block) exactly like `spot_mask`.
            emit_footprints=emit_footprints,
            foreign_zone_masks=foreign_zone_masks,
        )
        brown_lesions = brown["lesions"]
        # ── brown_spots: stop discarding the lesions ────────────────────
        #
        # This pass has run on EVERY scan since it was written, purely as a
        # side effect for two other concerns: `spot_mask` excludes discrete
        # spots from `pigment`'s continuous field, and the records seed
        # `uv_spots`' hidden-vs-visible comparison. Everything a clinician
        # would want from it — the individual spots, their subtypes, their areas — was computed
        # and thrown away. The compute cost was already being paid.
        #
        # `brown_spots`, NOT `brown`: the legacy scalar owns that key, and it
        # is what every historical scan and trend chart reads. Overloading it
        # would silently change the meaning of stored data.
        #
        # Deliberately NOT nested inside `concerns.brown` the way `pores` nests its
        # pore lesions. The provenance test fails here: legacy
        # `_brown_intensity_map` reads MODE_BROWN (7) while this reads
        # MODE_CPL (2), so nesting would put CPL-derived lesions under an
        # envelope declaring a source that did not produce them.
        #
        # `global` is None and there is no band, because this is a FINDING
        # layer, not a scored concern. `brown` is already one of only three
        # calibrated concerns; a second, uncalibrated brown gauge would put a
        # weaker claim beside a stronger one for the same clinical question,
        # and a tenth radar axis would cost readability for no information.
        out["brown_spots"] = {
            "concern": "brown_spots",
            "available": True,
            "source_modes": [spot_mode],
            "units": brown["units"],
            "bands_provisional": True,
            "flags": [],
            "reason_absent": None,
            "zones": brown["zone_counts"],
            "global": None,
            "lesions": brown_lesions,
            "totals": brown_spot_totals(brown["zone_counts"], brown["units"]),
            # Gates every cross-scan claim. Photo-frame centroids drift with
            # head pose, so matching across them is coincidence dressed as
            # identity — see `match_brown_spots`'s own gate.
            "uv_space": brown["uv_space"],
        }
        # `spot_mask` is a NumPy array and an internal handoff only — JSON has
        # nowhere to put a 3000x4000 boolean. It is never copied into the block
        # above; this asserts that stays true rather than trusting it.
        assert "spot_mask" not in out["brown_spots"]
        assert "footprints" not in out["brown_spots"]
        if emit_footprints:
            # Same convention `pore_metrics.footprint_mask` uses: a numpy
            # array parked on the payload dict for exactly one caller, which
            # POPs it before the block goes anywhere near JSON.
            out["brown_spot_footprints"] = {
                "labels": brown["footprints"], "lesions": brown_lesions,
            }
    if melanin is not None:
        # The spot mask excludes the discrete spots from the evenness field
        # (`pigment`). With no spot source at all it is simply empty.
        spot_mask = brown["spot_mask"] if spot_field is not None else np.zeros(face_mask.shape, bool)
        zones = pigment_lib.pigment_field_stats(
            melanin, zone_masks, face_mask, exclude_mask=exclude_mask,
            spot_mask=spot_mask, fitzpatrick=fitzpatrick,
        )["zones"]
        # ONE Fitzpatrick value normalises BOTH halves of this payload.
        # `pigment_field_stats` above banded the zones with the CALLER's
        # `fitzpatrick` (None in practice) while the face aggregate below
        # used the ESTIMATED one — so a single payload could carry two
        # different normalisations of the same quantity. Harmless while
        # `FITZPATRICK_BAND_NORMALIZATION` is the identity, and precisely
        # the kind of inconsistency that stops being harmless the moment
        # anyone fills that hook in (a fairness-sensitive constant — see
        # its own comment).
        fz = fitzpatrick or pigment_lib.estimate_fitzpatrick(
            {zid: z["mean"] for zid, z in zones.items()})
        if fz != fitzpatrick:
            for stats in zones.values():
                stats["severity"] = pigment_lib.to_pigment_severity(
                    stats["sd"], stats["p90_p10_spread"], fz)
        agg = pigment_lib.pigment_face_aggregate(zones, fitzpatrick=fz)
        block: dict[str, Any] = {
            "concern": "pigment", "available": True, "source_modes": [MODE_CPL],
            "units": "index", "bands_provisional": True, "flags": [], "reason_absent": None,
            "zones": zones, "global": agg.get("severity"),
            "face_aggregate": agg or None, "fitzpatrick_estimate": fz,
            "uv_space": (brown["uv_space"] if spot_field is not None
                         else lesions_lib.block_uv_space(pixel_to_uv is not None, [])),
        }
        if "pigment" in device_scores:
            block["device_score"] = device_scores["pigment"]
            block["device_scale"] = "0-100-higher-better"
        out["pigment"] = block

    # ── red_areas — the banded erythema finding layer ───────────────────
    #
    # OUTSIDE the melanin branch above, deliberately: this reads the RED
    # export (channel `red`) with a CPL-haemoglobin fallback, so it survives on a
    # scan carrying one of those but not the other. `analysis/redness.py`
    # carries the reasoning for why this layer BANDS a continuous field
    # where `brown_spots` detects discrete objects.
    red_map = redness_lib.red_index_map(mode_images, face_mask, exclude_mask)
    if red_map is None:
        out["red_areas"] = _absent_new_concern_block(
            "red_areas", [MODE_RED, MODE_CPL],
            f"neither red export (mode {MODE_RED}) nor CPL (mode {MODE_CPL}) present")
    else:
        red = redness_lib.classify_red_areas(
            red_map, zone_masks, face_mask, px_per_mm=px_per_mm,
            exclude_mask=exclude_mask, px_to_uv=pixel_to_uv,
            emit_footprints=emit_footprints,
            foreign_zone_masks=foreign_zone_masks,
        )
        out["red_areas"] = {
            "concern": "red_areas",
            "available": True,
            "source_modes": red["source_modes"],
            "units": red["units"],
            "bands_provisional": True,
            "flags": [],
            "reason_absent": None,
            "zones": red["zone_counts"],
            # Finding layer, not a scored concern — see FINDING_LAYERS.
            "global": None,
            "lesions": red["lesions"],
            "totals": red_area_totals(red["zone_counts"], red["units"]),
            "uv_space": red["uv_space"],
        }
        # `red_mask` is a NumPy array and an internal handoff only, exactly
        # like brown's `spot_mask`. JSON has nowhere to put it; this asserts
        # that stays true rather than trusting it.
        assert "red_mask" not in out["red_areas"]
        assert "footprints" not in out["red_areas"]
        if emit_footprints:
            out["red_area_footprints"] = {
                "labels": red["footprints"], "lesions": red["lesions"],
            }

    # ── uv_spots: registers against the brown pass above for hidden_pct ──
    out["uv_spots"] = uv_lib.compute_uv_spots(
        mode_images, zone_masks, face_mask, px_per_mm=px_per_mm,
        exclude_mask=exclude_mask, brown_lesions=brown_lesions, uv_per_mm=uv_per_mm,
        pixel_to_uv=pixel_to_uv, device_score=device_scores.get("uv_spots"),
        emit_footprints=emit_footprints, foreign_zone_masks=foreign_zone_masks,
    )
    if emit_footprints:
        # Out of band, same convention as the brown-spot map: a numpy array
        # parked beside its own lesion list for the overlay renderer, popped
        # by `stage.py` before the block goes anywhere near JSON.
        uv_fp = out["uv_spots"].pop("footprints", None)
        if uv_fp is not None:
            out["uv_spot_footprints"] = {
                "labels": uv_fp, "lesions": out["uv_spots"].get("lesions") or [],
            }
    assert "footprints" not in out["uv_spots"]

    # ── porphyrin: reuses the same melanin map for its own pore-mask pass ─
    porphyrin_result = uv_lib.compute_porphyrin(
        mode_images, zone_masks, face_mask, px_per_mm=px_per_mm,
        exclude_mask=exclude_mask, melanin_map=melanin,
        # Reuse the pore detector's mask instead of re-running the whole pore
        # detector to rebuild one. `compute_porphyrin` falls back to computing
        # it itself when this is None, so a caller that does not run it is
        # unaffected.
        pore_mask_override=pore_mask,
        pixel_to_uv=pixel_to_uv, device_score=device_scores.get("porphyrin"),
    )
    out["porphyrin"] = porphyrin_result

    # ── acne: corroborated by porphyrin lesions; mesh optional ──────────
    porphyrin_lesions = porphyrin_result["lesions"] if porphyrin_result["available"] else None
    out["acne"] = acne_lib.compute_acne(
        mode_images, zone_masks, face_mask, px_per_mm=px_per_mm,
        exclude_mask=exclude_mask, porphyrin_lesions=porphyrin_lesions,
        verts=mesh.get("verts"), faces=mesh.get("faces"), vertex_uv=mesh.get("vertex_uv"),
        factor_mm_per_unit=mesh.get("factor_mm_per_unit"),
        mesh_smooth_radius=mesh.get("smooth_radius"), mesh_exclude_radius=mesh.get("exclude_radius"),
        pixel_to_uv=pixel_to_uv,
        input_uv_space=lesions_lib.UV_SPACE_PHOTO_FRAME_APPROX,
    )

    return out


def legacy_provenance_blocks(mode_images: dict[int, np.ndarray],
                              raw_by_zone: dict[str, dict[Any, float]] | None = None,
                              ) -> dict[str, dict[str, Any]]:
    """The standard 7-field provenance envelope for each of the 5 LEGACY
    concerns, over ONE pose's `mode_images` — the public face of
    `_legacy_provenance`, for a caller (`analysis/stage.py`) that already
    computes the raw metrics itself through `compute_zone_metrics` and only
    needs the envelope to hand to `severity.assemble_payload`. Merge across
    poses with `merge_provenance_blocks`."""
    raw_by_zone = raw_by_zone or {}
    return {c: _legacy_provenance(c, raw_by_zone.get(c, {}), mode_images)
            for c in LEGACY_CONCERNS}


# ── cross-pose merge (the contract every concern module defers to us) ─────
#
# Each concern module scores ONE pose at a time and says so explicitly
# ("merging poses is the caller's job, not this function's" —
# `pigment.pigment_face_aggregate`'s own docstring; `compute_new_concern_
# payloads` above names the same split). This is that caller-side merge,
# kept here rather than in `analysis/stage.py` so it is unit-testable
# without an on-disk recon scene, and so a second caller cannot invent a
# second merge rule.
#
# Two different kinds of number, merged two different ways:
#   * PER-ZONE facts (`zones`, `lesions`) — a straight union: `zonefit.
#     primary_pose_map()` gives every zone exactly one primary pose, so the
#     per-pose dicts are disjoint by construction and nothing is averaged
#     or overwritten.
#   * POSE-SPANNING aggregates (a concern's face `global`) — recomputed
#     over the merged zones, but ONLY when more than one pose actually
#     contributed. With a single contributing pose that module already
#     aggregated over every zone there is, and its own number is kept
#     byte-for-byte rather than re-derived through a second, slightly
#     different path.

MIN_OK_ZONES_FOR_GLOBAL = 3   # same threshold every concern module applies


def _merge_provenance_envelope(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """The 7 envelope fields, merged across one concern's per-pose blocks.
    `available` is an OR (a concern measured on ANY pose was measured);
    `source_modes`/`flags` are order-preserving unions; `reason_absent` is
    kept only while nothing was available, and is then the FIRST pose's
    reason rather than a concatenation — every pose of one capture shares
    the same export, so the reasons are the same sentence repeated."""
    available = any(b.get("available") for b in blocks)
    source_modes: list[int] = []
    flags: list[str] = []
    units = None
    unit_set: set[str] = set()
    for b in blocks:
        for m in b.get("source_modes") or []:
            if m not in source_modes:
                source_modes.append(m)
        for f in b.get("flags") or []:
            if f not in flags:
                flags.append(f)
        if b.get("available") and b.get("units") is not None:
            # NOT first-one-wins. A scan whose front pose is fixture-scaled
            # and whose side poses fall back to a nominal face genuinely has
            # both, and calling the merged block "mm" would put a millimetre
            # label on lesions measured against a nominal face. So:
            # say `mixed` and let the reader refuse to aggregate.
            unit_set.add(b["units"])
    first = blocks[0]
    if len(unit_set) > 1:
        units = "mixed"
    elif unit_set:
        units = next(iter(unit_set))
    return {
        "concern": first.get("concern"),
        "available": available,
        "source_modes": sorted(source_modes),
        "units": units,
        "bands_provisional": bool(first.get("bands_provisional", True)),
        "flags": flags,
        "reason_absent": None if available else first.get("reason_absent"),
    }


def merge_provenance_blocks(per_pose: list[dict[str, dict[str, Any]]],
                             ) -> dict[str, dict[str, Any]]:
    """Merge `legacy_provenance_blocks`' per-pose output into one envelope
    per legacy concern. `raw_by_zone` is deliberately NOT merged here —
    `analysis/stage.py` already merges the raw metrics themselves and hands
    them to `severity.assemble_payload` separately; carrying a second copy
    inside the provenance envelope would be two sources for one number."""
    out: dict[str, dict[str, Any]] = {}
    for concern in LEGACY_CONCERNS:
        blocks = [p[concern] for p in per_pose if isinstance(p.get(concern), dict)]
        if blocks:
            out[concern] = _merge_provenance_envelope(blocks)
    return out


def _weighted_zone_severity(zones: dict[str, Any], zone_areas: dict[str, float],
                             *, group_weight: Callable[[str], float | None] | None = None,
                             ) -> float | None:
    """Area-weighted mean of the merged zones' own `severity` values — the
    SAME shape of aggregate `severity._concern_block` computes for the 5
    legacy concerns, and the same one each new concern module computes
    internally over its own single pose.

    `zone_areas` are the zone-fit mask areas `analysis/stage.py` already
    derives for `severity.assemble_payload` (photo-space pixels). They are
    a WEIGHT, never a divisor: each module's own internal weight is its
    zone∧face∧non-artefact pixel count, which is proportionally the same
    quantity, and a weighted MEAN is insensitive to a proportional
    difference in the weights. Absolute per-area figures (porphyrin's group
    densities) are NOT recomputed from these for exactly that reason — see
    `_merge_porphyrin_groups`.

    `None` below `MIN_OK_ZONES_FOR_GLOBAL` scored zones, matching every
    module's own gate: a "face" aggregate over two zones is not a face
    measurement.
    """
    weighted: list[tuple[float, float]] = []
    for zid, entry in zones.items():
        if not isinstance(entry, dict):
            continue
        sev = entry.get("severity")
        if not isinstance(sev, (int, float)) or isinstance(sev, bool):
            continue
        gw = 1.0 if group_weight is None else group_weight(zid)
        if gw is None:
            continue   # zone outside the partition this aggregate covers
        weighted.append((float(zone_areas.get(zid) or 0.0) * float(gw), float(sev)))
    if len(weighted) < MIN_OK_ZONES_FOR_GLOBAL:
        return None
    total_w = sum(w for w, _ in weighted)
    if total_w <= 0:
        # No usable areas (a caller with no zone_fits) — equal weighting,
        # the same fallback `severity._concern_block` takes.
        return round(sum(s for _, s in weighted) / len(weighted), 1)
    return round(sum(w * s for w, s in weighted) / total_w, 1)


def _merge_porphyrin_groups(merged: dict[str, Any], contributing: list[dict[str, Any]]) -> None:
    """porphyrin's T-zone / U-zone group blocks across poses. `count` is
    additive; `density_*` and the density-derived `severity` are NOT — they
    divide by the covered-pixel area each pose measured for itself, which
    this merge does not carry (see `_weighted_zone_severity`'s note on why
    a weight may be approximated and a divisor may not). So the counts and
    the member list are summed and the derived figures go to `None`: an
    absent density is honest, a density computed against the wrong
    denominator is not."""
    for key in ("t_zone", "u_zone"):
        parts = [b[key] for b in contributing if isinstance(b.get(key), dict)]
        if not parts:
            merged[key] = None
            continue
        if len(parts) == 1:
            merged[key] = parts[0]
            continue
        included: list[str] = []
        for p in parts:
            for zid in p.get("zones_included") or []:
                if zid not in included:
                    included.append(zid)
        merged[key] = {
            "count": sum(int(p.get("count") or 0) for p in parts),
            "zones_included": sorted(included),
            "density_per_cm2": None,
            "density_relative": None,
            "severity": None,
        }


def _merge_acne_global(merged: dict[str, Any], zones: dict[str, Any],
                        zone_areas: dict[str, float]) -> None:
    """acne's `global` is a BREAKDOWN, not a bare score (`{counts,
    active_total, post_total, comedone_total, unknown_total, severity,
    flags, bands_provisional}`) — the totals are plain sums over the merged
    zones, the severity is the same area-weighted mean as every other
    concern, and `compute_acne`'s own refusal is preserved verbatim: a face
    where detections exist but NOTHING could be classified scores nothing
    at all, because averaging zones that merely found nothing would report
    the best possible number for a face covered in lesions we could not
    interpret."""
    from ai3dskin.analysis import acne as acne_lib

    counts: dict[str, int] = {}
    for entry in zones.values():
        if not isinstance(entry, dict):
            continue
        for subtype, n in (entry.get("counts") or {}).items():
            counts[subtype] = counts.get(subtype, 0) + int(n)
    active = sum(n for st, n in counts.items() if st in acne_lib.ACTIVE_SUBTYPES)
    post = sum(n for st, n in counts.items() if st in acne_lib.POST_SUBTYPES)
    comedone = sum(n for st, n in counts.items() if st in acne_lib.COMEDONE_SUBTYPES)
    unknown = counts.get(acne_lib.SUBTYPE_UNKNOWN, 0)
    classified = active + post + comedone

    block: dict[str, Any] = {
        "counts": counts, "active_total": active, "post_total": post,
        "comedone_total": comedone, "unknown_total": unknown,
        "severity": None,
        "flags": [acne_lib.FLAG_UNKNOWN_DOMINANT] if (unknown > 0 and unknown >= classified) else [],
        "bands_provisional": True,
    }
    if not (unknown > 0 and classified == 0):
        block["severity"] = _weighted_zone_severity(zones, zone_areas)
    merged["global"] = block


#: Moved to `analysis.lesions` so `uvmetrics` can use it too — that module is
#: the shared primitive layer both this file and it already import, and a
#: second copy of "how a face total is computed" is exactly the kind of
#: duplication that makes two concerns disagree about their own arithmetic.
def brown_spot_totals(zones, units):
    from ai3dskin.analysis import lesions as _L      # local: this module imports lazily throughout
    return _L.lesion_layer_totals(zones, units)


def red_area_totals(zones, units):
    """The same three device numbers over the red bands. Deliberately the
    SAME primitive brown uses: the two layers differ in what they detect,
    never in how a per-zone tally becomes a face figure."""
    from ai3dskin.analysis import lesions as _L
    return _L.lesion_layer_totals(zones, units)


def _merge_uv_hidden_visible(merged: dict[str, Any]) -> None:
    """`hidden_vs_visible` over the merged lesions. Each pose registered its
    own spots against its own brown spots and stamped the answer on the
    spot (`subtype` hidden/visible), so the face figure is a count over
    the union — not pose 0's block, which is what the envelope merge left
    in place. Unavailable stays unavailable (no pose had brown to register
    against); `headline_key` is preserved."""
    block = merged.get("hidden_vs_visible")
    if not isinstance(block, dict) or not block.get("available"):
        return
    hidden = visible = 0
    for les in merged.get("lesions") or []:
        sub = getattr(les, "subtype", None) if not isinstance(les, dict) else les.get("subtype")
        if sub == "hidden":
            hidden += 1
        elif sub == "visible":
            visible += 1
    total = hidden + visible
    merged["hidden_vs_visible"] = {
        **block, "hidden": hidden, "visible": visible,
        "hidden_pct": (hidden / total) if total > 0 else None,
    }


def merge_new_concern_payloads(per_pose: list[dict[str, dict[str, Any]]],
                                *, zone_areas: dict[str, float] | None = None,
                                ) -> dict[str, dict[str, Any]]:
    """`compute_new_concern_payloads`' per-pose output, merged into one
    block per new concern — see this section's header for the two merge
    rules. `zone_areas` is {zone_id -> photo-space pixel area}, the same
    dict `analysis/stage.py` feeds `severity.assemble_payload`'s zone_fits;
    omitted, pose-spanning aggregates fall back to equal zone weighting.

    ALWAYS returns all four concern names plus every `FINDING_LAYERS` name. A
    block no pose produced
    (no pose had usable mode images at all, or the whole new-concern pass
    failed for every pose) is reported ABSENT with a reason — never
    silently omitted, which downstream reads as "this key does not exist in
    this schema version" rather than "this scan did not measure it"."""
    from ai3dskin.analysis import pigment as pigment_lib
    from ai3dskin.analysis import uvmetrics as uv_lib

    zone_areas = zone_areas or {}
    out: dict[str, dict[str, Any]] = {}
    for concern in NEW_CONCERNS + FINDING_LAYERS:
        blocks = [p[concern] for p in per_pose if isinstance(p.get(concern), dict)]
        if not blocks:
            out[concern] = _absent_new_concern_block(
                concern, [], "no pose produced a usable image set for this concern")
            continue
        contributing = [b for b in blocks if b.get("available")]
        if not contributing:
            # Nothing measured anywhere — keep the first pose's absent
            # shape (its `zones: {}` / `global: None` / concern-specific
            # extras) and only re-derive the envelope across poses.
            merged = dict(blocks[0])
            merged.update(_merge_provenance_envelope(blocks))
            out[concern] = merged
            continue

        merged = dict(contributing[0])
        zones: dict[str, Any] = {}
        lesions: list[Any] = []
        has_lesions = False
        for b in contributing:
            if isinstance(b.get("zones"), dict):
                zones.update(b["zones"])
            if isinstance(b.get("lesions"), list):
                has_lesions = True
                lesions.extend(b["lesions"])
        merged["zones"] = zones
        if has_lesions:
            merged["lesions"] = lesions
        merged.update(_merge_provenance_envelope(blocks))

        if concern in ("brown_spots", "red_areas", "uv_spots"):
            # Recomputed over the UNION, and after the envelope has resolved
            # units — a pose-0 total silently describing one pose of a
            # multi-pose scan is the failure this exists to prevent. Runs
            # before the single-contributor shortcut below, because the
            # envelope can still turn a lone pose's units into `mixed`.
            #
            # All three lesion layers go through the same shared primitive,
            # so listing them together is the whole change rather than a
            # second branch that could drift from this one. `uv_spots` was
            # missing from this list at first: its merged block
            # carried 688 lesions over 11 zones and a "count" of 183 — the
            # front pose's.
            from ai3dskin.analysis import lesions as _L
            merged["totals"] = _L.lesion_layer_totals(zones, merged.get("units"))
            if concern == "uv_spots":
                _merge_uv_hidden_visible(merged)

        if len(contributing) == 1:
            out[concern] = merged   # that pose WAS the whole face — see header
            continue

        if concern == "pigment":
            # Re-estimate Fitzpatrick from the merged zones and re-band with
            # it, the identical two-step `compute_new_concern_payloads` runs
            # per pose — one normalisation for the whole payload, never a
            # per-pose mix (that function's own comment says why).
            fz = pigment_lib.estimate_fitzpatrick(
                {zid: z["mean"] for zid, z in zones.items()
                 if isinstance(z, dict) and "mean" in z})
            if fz != merged.get("fitzpatrick_estimate"):
                for stats in zones.values():
                    if isinstance(stats, dict) and "sd" in stats:
                        stats["severity"] = pigment_lib.to_pigment_severity(
                            stats["sd"], stats["p90_p10_spread"], fz)
            merged["fitzpatrick_estimate"] = fz
            agg = pigment_lib.pigment_face_aggregate(zones, fitzpatrick=fz)
            merged["face_aggregate"] = agg or None
            merged["global"] = agg.get("severity")
        elif concern == "uv_spots":
            merged["global"] = _weighted_zone_severity(zones, zone_areas)
        elif concern == "porphyrin":
            def _group_w(zid: str) -> float | None:
                if zid in uv_lib.T_ZONE_IDS:
                    return uv_lib.PORPHYRIN_TZONE_WEIGHT
                if zid in uv_lib.U_ZONE_IDS:
                    return uv_lib.PORPHYRIN_UZONE_WEIGHT
                return None   # outside the T/U partition — not in this aggregate
            merged["global"] = _weighted_zone_severity(zones, zone_areas, group_weight=_group_w)
            _merge_porphyrin_groups(merged, contributing)
        elif concern == "acne":
            _merge_acne_global(merged, zones, zone_areas)

        out[concern] = merged
    return out


def compute_all_concerns(
    mode_images: dict[int, np.ndarray],
    zone_masks: dict[str, np.ndarray],
    face_mask: np.ndarray,
    *,
    norm_scale_ipd_px: float | None = None,
    exclude_mask: np.ndarray | None = None,
    px_per_mm: float | None = None,
    uv_per_mm: float | None = None,
    #: The pore detector's (`analysis.pores`) already-computed footprints.
    #: Porphyrin's follicular co-location constraint needs them, and recomputing costs a full
    #: detection pass per pose.
    pore_mask: np.ndarray | None = None,
    fitzpatrick: str | None = None,
    pixel_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
    mesh: dict[str, Any] | None = None,
    device_scores: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """The full 9-concern entry point: every concern in
    `CONCERNS`, each carrying the standard provenance envelope (`concern`,
    `available`, `source_modes`, `units`, `bands_provisional`, `flags`,
    `reason_absent`) so a caller can treat all nine uniformly instead of
    special-casing "the 5 legacy ones don't have this key".

    The 5 legacy concerns additionally carry `raw_by_zone` — VERBATIM
    `compute_zone_metrics` output for that concern, wrapped, never
    recomputed differently (the regression guard: same input, same
    numbers, before and after this function existed). The 4 new concerns
    carry their own module's full `zones` / `global` / `lesions` shape —
    see `compute_new_concern_payloads`.

    Same per-pose calling convention as `compute_zone_metrics` throughout
    (one pose's `mode_images` / `zone_masks` / `face_mask` at a time); see
    `compute_new_concern_payloads`'s own docstring for the multi-pose
    merge contract a future caller uses.
    """
    legacy_raw = compute_zone_metrics(
        mode_images, zone_masks, face_mask,
        norm_scale_ipd_px=norm_scale_ipd_px, exclude_mask=exclude_mask,
    )
    out: dict[str, dict[str, Any]] = {
        concern: _legacy_provenance(concern, legacy_raw[concern], mode_images)
        for concern in LEGACY_CONCERNS
    }
    out.update(compute_new_concern_payloads(
        mode_images, zone_masks, face_mask,
        exclude_mask=exclude_mask, px_per_mm=px_per_mm, uv_per_mm=uv_per_mm,
        fitzpatrick=fitzpatrick,
        pixel_to_uv=pixel_to_uv, mesh=mesh, device_scores=device_scores,
    ))
    return out
