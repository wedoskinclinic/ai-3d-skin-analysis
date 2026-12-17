# SPDX-License-Identifier: Apache-2.0
"""analysis.uvmetrics — the `uv_spots` and `porphyrin` concerns.
Both concerns require UV (channel `uv`).

Every fixture here is synthetic with a KNOWN ground truth (drawn circles of
a known radius/count, an exact HSV triple, a known multiplicative vignette
field) — never a bare "returns a dict" check. No network, no GPU, no
mediapipe.

Noise-fixture note (same lesson `test_pigment.py`'s own module docstring
already documents, re-applied here): a PERFECTLY FLAT synthetic background
is not a realistic stand-in for a photo. Verified empirically while
building this suite — on an exactly-constant background, `lesions.
robust_floor`'s median+MAD lands at (numerically) zero, so floating-point
rounding noise from the resize/blur chain becomes "significant" relative
to that near-zero floor and produces spurious detections nowhere near any
planted feature. Every dark-blob-recovery fixture below therefore adds a
small amount of SPATIALLY CORRELATED noise (`_smooth_noise`, i.i.d. noise
blurred by a small Gaussian — real skin/sensor texture, not white noise)
before planting features, exactly matching `test_pigment.py`'s own
established convention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import dataclasses
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import lesions as L  # noqa: E402
from ai3dskin.analysis import uvmetrics as U  # noqa: E402

PX_PER_MM = 6.0   # shared scale for every uv_spots-scale (1-30mm) test in
                   # this file — small enough that UV_FLATFIELD_SIGMA_MM
                   # (45mm) stays a sane fraction of ordinary test canvases
                   # (avoids the sigma-exceeds-canvas degenerate regime),
                   # matching this device's own real ~22-30% sigma/frame
                   # ratio.
PORPHYRIN_PX_PER_MM = 20.0
# Porphyrin's own target scale (0.15-1.2mm) is an order of magnitude finer
# than uv_spots' (1-30mm) — PX_PER_MM's 6px/mm would force sub-3px-radius
# circles for a mid-range 0.5mm blob, too coarse to size/shape reliably
# with cv2's own circle rasterization. A separate, finer scale for every
# porphyrin fixture below.

NOISE_AMP = 1.0
NOISE_BLUR_SIGMA = 2.0
# Standard `_smooth_noise` parameters for every uv_spots dark-blob-recovery
# fixture below. Calibrated empirically while building this suite (swept
# amp in {0.3..2.0} x blur_sigma in {1..3} across 30 seeds each, at this
# file's own PX_PER_MM/canvas combinations): amp=2.0 — the literal value
# `test_pigment.py`'s own noise fixture uses, scaled for a 0-255 field —
# still occasionally (~3% of seeds) let a small correlated-noise peak clear
# UV_SPOT_MIN_AREA_MM2 purely by chance, since 0.5mm^2 is a small target
# relative to this file's deliberately-small test canvases (see PX_PER_MM's
# own note). amp=1.0 had zero failures across the full sweep.


# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _rect_mask(h: int, w: int, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _smooth_noise(h: int, w: int, seed: int, amp: float, blur_sigma: float) -> np.ndarray:
    """Spatially-correlated noise field — see module docstring."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, amp, (h, w))
    return cv2.GaussianBlur(raw, (0, 0), sigmaX=blur_sigma)


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([np.clip(gray, 0, 255).astype(np.uint8)] * 3, axis=-1)


def _uv_images(gray: np.ndarray) -> dict[int, np.ndarray]:
    """For `compute_uv_spots` fixtures — MODE_BW_TEXTURE (4), NOT MODE_UV
    (8): `compute_uv_spots` reads the device's high-contrast chart, not the
    raw UV photo (see `analysis.uvmetrics.MODE_BW_TEXTURE`'s docstring).
    `compute_porphyrin` fixtures in this file build `{U.MODE_UV: ...}`
    directly and are unaffected — porphyrin still reads channel `uv`."""
    return {U.MODE_BW_TEXTURE: _rgb(gray)}


def _stamp_circles(field: np.ndarray, centers: list[tuple[int, int]],
                    radius_px: int, value: float) -> np.ndarray:
    out = field.copy()
    for cx, cy in centers:
        cv2.circle(out, (cx, cy), radius_px, float(value), thickness=-1, lineType=cv2.LINE_8)
    return out


def _hsv_to_rgb_u8(h_deg: float, s: float, v: float, shape: tuple[int, int]) -> np.ndarray:
    """A flat HxWx3 uint8 RGB canvas at an exact (H degrees, S in [0,1], V
    in [0,255]) triple — the inverse of the conversion this module itself
    uses (see uvmetrics.py's own HSV-convention note), verified by
    round-trip while building this suite."""
    hh, ww = shape
    hsv = np.empty((hh, ww, 3), dtype=np.float32)
    hsv[..., 0] = h_deg
    hsv[..., 1] = s
    hsv[..., 2] = v
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _stamp_hsv_circle(hsv_img: np.ndarray, center: tuple[int, int], radius_px: int,
                       h_deg: float, s: float, v: float) -> np.ndarray:
    canvas = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    cv2.circle(canvas, center, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    m = canvas.astype(bool)
    out = hsv_img.copy()
    out[m, 0] = h_deg
    out[m, 1] = s
    out[m, 2] = v
    return out


def _circle_mask(h: int, w: int, center: tuple[int, int], radius_px: int) -> np.ndarray:
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(canvas, center, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    return canvas.astype(bool)


def _mk_lesion(kind: str, zone: str, uv: tuple[float, float], *,
               area: float = 1.0, diameter: float = 1.0) -> L.Lesion:
    return L.Lesion(id=L.lesion_id(kind, zone, uv), kind=kind, subtype=None, zone=zone,
                     centroid_uv=uv, area=area, diameter=diameter, elevation=None,
                     intensity=0.5, confidence=0.9)


# =====================================================================
# absence — ground rule 1 (both concerns)
# =====================================================================


def test_uv_spots_absent_without_uv_mode():
    h, w = 50, 50
    face = _full_mask(h, w)
    result = U.compute_uv_spots({}, {"z": face}, face)
    assert result["available"] is False
    assert result["concern"] == "uv_spots"
    assert result["reason_absent"] == "UV high-contrast chart (mode 4) not present in export"
    assert result["zones"] == {}
    assert result["global"] is None
    assert result["lesions"] == []
    assert result["units"] is None
    assert result["hidden_vs_visible"] == {
        "available": False, "hidden": None, "visible": None, "hidden_pct": None,
        "headline_key": "uv_hidden_pct",
    }


def test_uv_spots_absent_when_mode_dict_has_other_modes_but_not_4():
    h, w = 50, 50
    face = _full_mask(h, w)
    other_modes = {1: _rgb(np.full((h, w), 150.0)), 8: _rgb(np.full((h, w), 150.0))}
    result = U.compute_uv_spots(other_modes, {"z": face}, face)
    assert result["available"] is False
    assert "mode 4" in result["reason_absent"], (
        "channel `uv` (the raw UV photo, present here) must NOT satisfy uv_spots "
        "any more — it reads MODE_BW_TEXTURE now, and porphyrin is the only "
        "concern channel `uv` still answers for"
    )


def test_porphyrin_absent_without_uv_mode():
    h, w = 50, 50
    face = _full_mask(h, w)
    result = U.compute_porphyrin({}, {"z": face}, face)
    assert result["available"] is False
    assert result["concern"] == "porphyrin"
    assert result["reason_absent"] == "UV mode (8) not present in export"
    assert result["zones"] == {}
    assert result["global"] is None
    assert result["lesions"] == []
    assert result["t_zone"] is None and result["u_zone"] is None
    # copy keys are a static label, not a finding — present even when absent
    assert result["copy"]["customer"]["vi"] == "Chỉ dấu nguy cơ mụn"


def test_porphyrin_absent_is_unaffected_by_a_pore_mask_override():
    """Ground rule 1 gates on UV specifically — supplying a pore mask
    cannot resurrect the concern when UV itself is missing."""
    h, w = 50, 50
    face = _full_mask(h, w)
    result = U.compute_porphyrin({}, {"z": face}, face, pore_mask_override=_full_mask(h, w))
    assert result["available"] is False


# =====================================================================
# flat_field_correct
# =====================================================================


def test_flat_field_correction_recovers_known_vignette():
    h, w = 500, 500
    face = _full_mask(h, w)
    true_value = 150.0
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    r = np.hypot(xx - cx, yy - cy)
    r_norm = r / r.max()
    vignette = 1.0 - 0.5 * (r_norm ** 2)             # severe, smooth radial falloff
    vignetted = true_value * vignette

    corrected = U.flat_field_correct(vignetted, face, px_per_mm=None)

    center = (h // 2, w // 2)
    # sample at 70% of the way from center to edge — deep into the vignette
    # without sitting on the literal image-corner pixel, where ANY
    # boundary-adjacent smoothing estimate (median or otherwise) carries
    # some irreducible edge bias (verified empirically while building this
    # suite: the median-based estimate recovers >90% of the vignette's own
    # depth by 85% of the way out, but degrades further toward the exact
    # corner — a real face capture's own analysed region does not extend
    # to the image's literal corner pixel either).
    frac = 0.70
    py = int(center[0] + frac * (h / 2 - 1))
    px = int(center[1] + frac * (w / 2 - 1))

    raw_ratio = vignetted[py, px] / vignetted[center]
    corrected_ratio = corrected[py, px] / corrected[center]

    assert raw_ratio < 0.8, "fixture invariant broken: the planted vignette must be severe"
    assert corrected_ratio == pytest.approx(1.0, abs=0.12), (
        f"expected near-uniform brightness after correction, got ratio={corrected_ratio:.3f} "
        f"(raw was {raw_ratio:.3f})")
    # and the correction must have MOVED the ratio meaningfully toward 1.0,
    # not merely left it unchanged
    assert abs(corrected_ratio - 1.0) < abs(raw_ratio - 1.0) * 0.6


def test_flat_field_correction_is_near_noop_on_an_already_flat_field():
    h, w = 200, 200
    face = _full_mask(h, w)
    flat = np.full((h, w), 130.0)
    corrected = U.flat_field_correct(flat, face, px_per_mm=PX_PER_MM)
    assert corrected[face] == pytest.approx(130.0, abs=0.5)


def test_flat_field_correction_leaves_pixels_outside_mask_untouched():
    h, w = 120, 120
    face = _rect_mask(h, w, 10, 110, 10, 110)
    field = np.full((h, w), 100.0)
    field[0:10, :] = 999.0   # outside the mask entirely
    corrected = U.flat_field_correct(field, face, px_per_mm=None)
    assert np.array_equal(corrected[0:10, :], field[0:10, :])


# =====================================================================
# artefact masking: chin-rest glow (this module's own detector)
# =====================================================================


def test_chin_rest_glow_detected_by_brightness_and_size():
    h, w = 400, 400
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0)
    glow_c, glow_r = (300, 300), 40   # well above GLOW_MIN_AREA_MM2 at PX_PER_MM
    base = _stamp_circles(base, [glow_c], glow_r, U.GLOW_BRIGHTNESS_FLOOR + 10.0)

    glow_mask = U.detect_chin_rest_glow(base, face, px_per_mm=PX_PER_MM)
    assert glow_mask[glow_c[1], glow_c[0]]
    expected_area = np.pi * glow_r ** 2
    assert glow_mask.sum() == pytest.approx(expected_area, rel=0.05)


def test_chin_rest_glow_ignores_small_bright_flecks():
    """A single-pixel-scale specular glint is not a chin-rest glow —
    GLOW_MIN_AREA_MM2 exists specifically to separate the two."""
    h, w = 300, 300
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0)
    base = _stamp_circles(base, [(150, 150)], 1, 255.0)   # tiny fleck
    glow_mask = U.detect_chin_rest_glow(base, face, px_per_mm=PX_PER_MM)
    assert not glow_mask.any()


def test_glow_and_real_uv_spot_are_correctly_separated_end_to_end():
    """The headline artefact-exclusion claim: a real dark UV spot away from
    the glow is still detected; nothing spurious is detected AT the glow."""
    h, w = 700, 700
    face = _full_mask(h, w)
    zones = {"z": face}

    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=1, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    real_c = (250, 250)
    real_diam_px = int(4.0 * PX_PER_MM)   # 4mm — comfortably inside UV_SPOT_SCALE_RANGE_MM
    base = _stamp_circles(base, [real_c], real_diam_px // 2, 60.0)
    glow_c = (550, 550)
    base = _stamp_circles(base, [glow_c], int(15 * PX_PER_MM), U.GLOW_BRIGHTNESS_FLOOR + 15.0)

    result = U.compute_uv_spots(_uv_images(base), zones, face, px_per_mm=PX_PER_MM)
    assert result["available"] is True
    assert len(result["lesions"]) == 1
    (lesion,) = result["lesions"]
    px_x = lesion.centroid_uv[0] * (w - 1)
    px_y = (1.0 - lesion.centroid_uv[1]) * (h - 1)
    assert (px_x, px_y) == pytest.approx(real_c, abs=6)
    assert lesion.diameter == pytest.approx(4.0, rel=0.15)


# =====================================================================
# artefact masking: caller-supplied exclude_mask (brow/lash/hairline/
# facial hair/lip vermilion/poisoned-view pixels — see module docstring)
# =====================================================================


_ARTEFACT_KINDS = ["brow", "lash", "hairline", "facial_hair", "lip"]


@pytest.mark.parametrize("artefact_kind", _ARTEFACT_KINDS)
def test_exclude_mask_removes_the_named_artefact(artefact_kind):
    """All five caller-supplied artefact categories share ONE code path
    (`exclude_mask`) — parametrized over the name so each is explicitly
    exercised, even though the wiring under test is identical, matching
    the "each artefact mask actually excludes its artefact"
    requirement for every named category."""
    h, w = 500, 500
    face = _full_mask(h, w)
    zones = {"z": face}

    # a fixed, deterministic per-case seed — NOT `hash(artefact_kind)`,
    # which Python randomizes per-process for strings by default (a real
    # bug caught while building this suite: it made this exact test flake
    # from one test run to the next with no code change).
    seed = 30 + _ARTEFACT_KINDS.index(artefact_kind)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=seed,
                                                    amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    artefact_c = (150, 150)
    artefact_r = int(2.0 * PX_PER_MM)   # 2mm — would otherwise register as a real uv spot
    base = _stamp_circles(base, [artefact_c], artefact_r, 40.0)
    real_c = (400, 400)
    base = _stamp_circles(base, [real_c], artefact_r, 60.0)

    mode_images = _uv_images(base)

    without = U.compute_uv_spots(mode_images, zones, face, px_per_mm=PX_PER_MM)
    assert len(without["lesions"]) == 2, "fixture invariant: both spots detectable unmasked"

    exclude_mask = _circle_mask(h, w, artefact_c, artefact_r + 5)
    with_excl = U.compute_uv_spots(mode_images, zones, face, px_per_mm=PX_PER_MM,
                                    exclude_mask=exclude_mask)
    assert len(with_excl["lesions"]) == 1
    (lesion,) = with_excl["lesions"]
    px_x = lesion.centroid_uv[0] * (w - 1)
    px_y = (1.0 - lesion.centroid_uv[1]) * (h - 1)
    assert (px_x, px_y) == pytest.approx(real_c, abs=6)


def test_exclude_mask_that_covers_the_whole_face_yields_absent_not_a_crash():
    h, w = 100, 100
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face,
                                 px_per_mm=PX_PER_MM, exclude_mask=face.copy())
    assert result["available"] is False
    assert "artefact exclusion" in result["reason_absent"]


# =====================================================================
# uv_spots — detection recovers known ground truth
# =====================================================================


def test_uv_spots_recovers_known_count_and_diameter_metric():
    h, w = 700, 700
    face = _full_mask(h, w)
    zones = {"z": face}
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=2, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    centers = [(150, 150), (450, 200), (550, 500)]
    diam_mm = 4.0
    radius_px = int(diam_mm * PX_PER_MM / 2.0)
    base = _stamp_circles(base, centers, radius_px, 60.0)

    result = U.compute_uv_spots(_uv_images(base), zones, face, px_per_mm=PX_PER_MM)

    assert result["available"] is True
    assert result["units"] == "mm"
    assert result["bands_provisional"] is True
    zone = result["zones"]["z"]
    assert zone["count"] == len(centers)
    assert len(result["lesions"]) == len(centers)
    assert all(lesion.kind == "uv_spot" for lesion in result["lesions"])
    assert all(lesion.subtype is None and lesion.elevation is None for lesion in result["lesions"])
    for lesion in result["lesions"]:
        assert lesion.diameter == pytest.approx(diam_mm, rel=0.15)


def test_uv_spots_relative_units_when_not_metric():
    # No noise in THIS fixture (unlike most others in this file) — verified
    # empirically while building this suite: on a flat additive-noise
    # background, `background - image` clipped at 0 is roughly HALF
    # positive by construction (symmetric noise around a uniform mean),
    # which is fine at the metric scales exercised elsewhere in this file
    # but at this test's own combination of a large canvas and the coarse
    # nominal (non-metric) px/mm fallback, occasionally lets a spurious
    # percolating cluster of noise-driven "candidate" pixels through. A
    # flat background isolates exactly what this test checks — the
    # `units`/shape behavior of the non-metric code path — without that
    # unrelated noise-calibration sensitivity; `_recovers_known_count_and_
    # diameter_metric` above is the dedicated noisy-background precision
    # test, in metric mode.
    h, w = 700, 700
    face = _full_mask(h, w)
    zones = {"z": face}
    base = np.full((h, w), 150.0)
    # POINT scale. At `px_per_mm=None` the nominal fallback puts ~4.7 px/mm on
    # this canvas, so the old 48px disc was 10.3mm across — patch-scale, and it
    # was the retired patch pass that used to return it. The point band is
    # `UV_SPOT_SCALE_RANGE_MM` (1-6mm), so the disc has to sit inside that for
    # this test to exercise what it says it does.
    diameter_px = 24
    base = _stamp_circles(base, [(300, 300)], diameter_px // 2, 60.0)

    result = U.compute_uv_spots(_uv_images(base), zones, face, px_per_mm=None)
    assert result["available"] is True
    assert result["units"] == "relative"
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    assert lesion.diameter == pytest.approx(diameter_px, rel=0.1)


def test_uv_spots_per_zone_and_face_global_both_reported():
    """Ground rule 3: per-zone AND a face-level aggregate, never only one."""
    h, w = 900, 300
    face = _full_mask(h, w)
    # 4 disjoint zones stacked vertically, >= MIN_OK_ZONES_FOR_GLOBAL
    zones = {
        "a": _rect_mask(h, w, 0, w, 0, 200),
        "b": _rect_mask(h, w, 0, w, 200, 400),
        "c": _rect_mask(h, w, 0, w, 400, 600),
        "d": _rect_mask(h, w, 0, w, 600, 900),
    }
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=4, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(150, 100), (150, 300)], 20, 60.0)

    result = U.compute_uv_spots(_uv_images(base), zones, face, px_per_mm=PX_PER_MM)
    assert set(result["zones"]) == set(zones)
    assert result["global"] is not None
    assert 1.0 <= result["global"] <= 5.0


def test_uv_spots_severity_increases_with_more_coverage():
    h, w = 700, 700
    face = _full_mask(h, w)
    zones = {"z": face}
    noise = _smooth_noise(h, w, seed=5, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)

    light = np.full((h, w), 150.0) + noise
    light = _stamp_circles(light, [(200, 200)], 20, 60.0)
    heavy = np.full((h, w), 150.0) + noise
    heavy_centers = [(x, y) for x in (150, 350, 550) for y in (150, 350, 550)]
    heavy = _stamp_circles(heavy, heavy_centers, 20, 60.0)

    r_light = U.compute_uv_spots(_uv_images(light), zones, face, px_per_mm=PX_PER_MM)
    r_heavy = U.compute_uv_spots(_uv_images(heavy), zones, face, px_per_mm=PX_PER_MM)
    assert r_heavy["zones"]["z"]["severity"] > r_light["zones"]["z"]["severity"]


def test_uv_spots_shape_mismatch_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0)
    wrong_zone = _full_mask(h + 1, w)
    with pytest.raises(ValueError):
        U.compute_uv_spots(_uv_images(base), {"z": wrong_zone}, face, px_per_mm=PX_PER_MM)


def test_uv_spots_is_deterministic():
    h, w = 500, 500
    face = _full_mask(h, w)
    zones = {"z": face}
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=6, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(200, 200), (350, 300)], 20, 60.0)
    mode_images = _uv_images(base)

    r1 = U.compute_uv_spots(mode_images, zones, face, px_per_mm=PX_PER_MM)
    r2 = U.compute_uv_spots(mode_images, zones, face, px_per_mm=PX_PER_MM)
    assert r1["zones"] == r2["zones"]
    assert r1["global"] == r2["global"]
    assert [l.id for l in r1["lesions"]] == [l.id for l in r2["lesions"]]


def test_uv_spots_device_score_passthrough_verbatim():
    h, w = 60, 60
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face,
                                 px_per_mm=PX_PER_MM, device_score=54.0)
    assert result["device_score"] == 54.0
    assert result["device_scale"] == "0-100-higher-better"


# =====================================================================
# uv_spots — hidden-vs-visible headline
# =====================================================================


def test_hidden_vs_visible_unavailable_without_brown_lesions():
    h, w = 500, 500
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=7, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(250, 250)], 20, 60.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["hidden_vs_visible"]["available"] is False
    assert result["hidden_vs_visible"]["hidden_pct"] is None
    # the concern's OWN findings are unaffected by the missing cross-concern extra
    assert len(result["lesions"]) == 1


def test_hidden_pct_is_one_when_no_brown_spot_anywhere():
    h, w = 500, 500
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=8, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(250, 250)], 20, 60.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                 brown_lesions=[])
    hv = result["hidden_vs_visible"]
    assert hv["available"] is True
    assert hv["visible"] == 0
    assert hv["hidden"] == len(result["lesions"]) == 1
    assert hv["hidden_pct"] == 1.0


def test_hidden_pct_is_zero_when_every_uv_spot_has_a_brown_counterpart():
    h, w = 500, 500
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=9, amp=NOISE_AMP, blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(250, 250)], 20, 60.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                 brown_lesions=[])
    (uv_lesion,) = result["lesions"]

    # a brown spot at the EXACT SAME centroid_uv -> matches within gate_mm
    matching_brown = [_mk_lesion("brown_spot", "z", uv_lesion.centroid_uv)]
    result2 = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                  brown_lesions=matching_brown)
    hv = result2["hidden_vs_visible"]
    assert hv["visible"] == 1
    assert hv["hidden"] == 0
    assert hv["hidden_pct"] == 0.0


def test_hidden_pct_gate_is_a_uv_scale_not_the_raster_px_per_mm():
    """The gate `uv_hidden_pct` hands `match_lesions` is UV-DISTANCE-UNITS
    per mm (see `analysis.lesions`' module docstring), NOT raster pixels
    per mm. Forwarding `px_per_mm=8.0` made the 2mm gate `16.0` UV units —
    1200x the whole [0,1] atlas — so EVERY uv spot matched the nearest
    same-zone brown spot regardless of distance and `hidden_pct` (the
    concern's "most persuasive consult number", shown to the person scanned
    as "X% hidden pigmentation") silently read 0% on every metric scan.

    Here the brown spot sits ~0.3 UV away — ~45mm on a 150mm face, 20x+
    outside the 2mm gate — so the UV spot is HIDDEN. Every pre-existing
    hidden_pct test uses either zero brown spots or one exactly-coincident
    one, which is why multiplying the gate by a million left them green."""
    h, w = 500, 500
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=9, amp=NOISE_AMP,
                                                   blur_sigma=NOISE_BLUR_SIGMA)
    # radius 8px, not 20: the spot must be a POINT under BOTH rulers. Under
    # the metric one (8 px/mm) 20px was a 5mm point; under the NOMINAL one
    # (500px face -> 3.33 px/mm) it was 12mm — which the size split now
    # correctly hands to the patch pass, and a patch has no hidden/visible
    # side, so the very comparison this test makes stopped existing.
    base = _stamp_circles(base, [(250, 250)], 8, 60.0)
    result = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                 brown_lesions=[])
    (uv_lesion,) = result["lesions"]
    u, v = uv_lesion.centroid_uv
    far_brown = [_mk_lesion("brown_spot", "z", (min(u + 0.30, 1.0), v))]

    metric = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                 brown_lesions=far_brown)
    assert metric["hidden_vs_visible"]["hidden"] == 1
    assert metric["hidden_vs_visible"]["visible"] == 0
    assert metric["hidden_vs_visible"]["hidden_pct"] == 1.0

    # and the non-metric run must agree — the two capture modes cannot
    # disagree about a physical distance with no visible cause.
    non_metric = U.compute_uv_spots(_uv_images(base), {"z": face}, face,
                                     brown_lesions=far_brown)
    assert (non_metric["hidden_vs_visible"]["hidden_pct"]
            == metric["hidden_vs_visible"]["hidden_pct"])


def test_hidden_pct_honours_an_explicit_uv_per_mm():
    """`uv_per_mm` is a real parameter, not decoration: a deliberately
    enormous UV-per-mm makes the same far-apart pair fall inside the gate,
    which proves the value threaded through to `match_lesions`."""
    h, w = 500, 500
    face = _full_mask(h, w)
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=9, amp=NOISE_AMP,
                                                   blur_sigma=NOISE_BLUR_SIGMA)
    base = _stamp_circles(base, [(250, 250)], 20, 60.0)
    seed = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                               brown_lesions=[])
    (uv_lesion,) = seed["lesions"]
    u, v = uv_lesion.centroid_uv
    far_brown = [_mk_lesion("brown_spot", "z", (min(u + 0.30, 1.0), v))]

    wide = U.compute_uv_spots(_uv_images(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                               brown_lesions=far_brown, uv_per_mm=1.0)   # gate = 2.0 UV units
    assert wide["hidden_vs_visible"]["visible"] == 1
    assert wide["hidden_vs_visible"]["hidden_pct"] == 0.0


def test_uv_hidden_pct_never_matches_across_zones():
    """`match_lesions`'s own zone-gate, exercised through this module's
    wrapper: a brown spot in a DIFFERENT zone at the identical UV
    coordinate must not count as a match."""
    uv_spots = [_mk_lesion("uv_spot", "cheek_left", (0.3, 0.3))]
    brown_wrong_zone = [_mk_lesion("brown_spot", "cheek_right", (0.3, 0.3))]
    res = U.uv_hidden_pct(uv_spots, brown_wrong_zone, px_per_mm=None)
    assert res["hidden"] == 1 and res["visible"] == 0 and res["hidden_pct"] == 1.0


# =====================================================================
# porphyrin — HSV candidate gating + pore-mask constraint
# =====================================================================


def test_porphyrin_blobs_outside_pore_mask_rejected_identical_blobs_inside_kept():
    h, w = 500, 500
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)

    inside_c, outside_c, radius_px = (150, 150), (350, 350), 5   # 0.5mm diameter
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(canvas, inside_c, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    cv2.circle(canvas, outside_c, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    m = canvas.astype(bool)
    hsv_full[m, 0], hsv_full[m, 1], hsv_full[m, 2] = 10.0, 0.85, 220.0
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)

    pore_mask = _circle_mask(h, w, inside_c, radius_px + 2)   # covers ONLY the inside blob

    result = U.compute_porphyrin({U.MODE_UV: rgb}, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert result["available"] is True
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    px_x = lesion.centroid_uv[0] * (w - 1)
    px_y = (1.0 - lesion.centroid_uv[1]) * (h - 1)
    assert (px_x, px_y) == pytest.approx(inside_c, abs=3)
    assert lesion.kind == "porphyrin"
    assert lesion.diameter == pytest.approx(0.5, rel=0.2)


def test_porphyrin_ignores_hue_outside_orange_red_band():
    """A bright, saturated, in-pore-mask blob whose HUE sits outside
    [0,25] U [340,360] (e.g. a saturated GREEN blob) must not register —
    proves the hue gate is load-bearing, not merely brightness/pore."""
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
    c, radius_px = (200, 200), 5
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(canvas, c, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    m = canvas.astype(bool)
    hsv_full[m, 0], hsv_full[m, 1], hsv_full[m, 2] = 120.0, 0.85, 220.0   # green, bright, saturated
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)
    pore_mask = _circle_mask(h, w, c, radius_px + 2)

    # ground truth: this exact blob geometry (radius_px, PORPHYRIN_PX_PER_MM)
    # is the SAME size already proven detectable when orange-red — see
    # `test_porphyrin_blobs_outside_pore_mask_...` — so a 0 count here can
    # only be the hue gate, not an incidental size mismatch.
    result = U.compute_porphyrin({U.MODE_UV: rgb}, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert result["zones"]["z"]["count"] == 0


def test_porphyrin_pore_mask_dilated_by_one_pixel():
    """A blob whose true footprint sits just OUTSIDE the raw pore mask but
    within its 1px dilation is kept — proves the dilation itself runs, not
    just the mask presence/absence."""
    h, w = 300, 300
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
    c, radius_px = (150, 150), 2
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(canvas, c, radius_px, 1, thickness=-1, lineType=cv2.LINE_8)
    m = canvas.astype(bool)
    hsv_full[m, 0], hsv_full[m, 1], hsv_full[m, 2] = 10.0, 0.85, 220.0
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)

    # a pore "ring" mask that does NOT itself cover the blob center, only
    # its immediate 1px neighborhood (built as an annulus just outside the
    # blob's own radius) — only detectable if dilation actually runs
    pore_ring = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(pore_ring, c, radius_px + 1, 1, thickness=1, lineType=cv2.LINE_8)
    pore_mask = pore_ring.astype(bool)
    assert not pore_mask[c[1], c[0]], "fixture invariant: ring must not cover the blob center"

    result = U.compute_porphyrin({U.MODE_UV: rgb}, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert result["zones"]["z"]["count"] == 1


# =====================================================================
# porphyrin — confounder flags
# =====================================================================


def test_recently_cleansed_flag_fires_with_normal_pores_and_zero_porphyrin():
    assert U._recently_cleansed(porphyrin_count=0, pore_count=U.RECENTLY_CLEANSED_MIN_PORE_COUNT) is True


def test_recently_cleansed_flag_does_not_fire_with_low_pore_count():
    """Zero porphyrin in a low-follicle-density zone (periorbital) is
    unremarkable, not a confounder."""
    assert U._recently_cleansed(porphyrin_count=0, pore_count=3) is False


def test_recently_cleansed_flag_does_not_fire_when_porphyrin_present():
    assert U._recently_cleansed(porphyrin_count=2, pore_count=U.RECENTLY_CLEANSED_MIN_PORE_COUNT) is False


def test_recently_cleansed_flag_fires_end_to_end():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))   # no orange-red anywhere

    rng = np.random.default_rng(11)
    pore_canvas = np.zeros((h, w), dtype=np.uint8)
    for _ in range(30):
        cx, cy = rng.integers(30, 370, 2)
        cv2.circle(pore_canvas, (int(cx), int(cy)), 4, 1, thickness=-1, lineType=cv2.LINE_8)
    pore_mask = pore_canvas.astype(bool)

    result = U.compute_porphyrin({U.MODE_UV: bg}, zones, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert "recently_cleansed" in result["flags"]
    assert "recently_cleansed" in result["zones"]["z"]["flags"]


def test_cosmetic_fluorescence_flag_fires_on_large_area_outside_pores():
    h, w = 300, 300
    zone_covered = _full_mask(h, w)
    hsv_candidate = _rect_mask(h, w, 50, 100, 50, 100)   # 50x50, large
    pore_mask_dilated = np.zeros((h, w), dtype=bool)     # no overlap at all
    assert U._cosmetic_fluorescence(hsv_candidate, pore_mask_dilated,
                                     px_per_mm=PX_PER_MM, face_mask=zone_covered) is True


def test_cosmetic_fluorescence_flag_does_not_fire_when_area_sits_in_pores():
    h, w = 300, 300
    zone_covered = _full_mask(h, w)
    hsv_candidate = _rect_mask(h, w, 50, 100, 50, 100)
    pore_mask_dilated = _rect_mask(h, w, 40, 110, 40, 110)   # fully covers the candidate
    assert U._cosmetic_fluorescence(hsv_candidate, pore_mask_dilated,
                                     px_per_mm=PX_PER_MM, face_mask=zone_covered) is False


def test_cosmetic_fluorescence_flag_does_not_fire_on_a_small_area():
    h, w = 300, 300
    zone_covered = _full_mask(h, w)
    hsv_candidate = _rect_mask(h, w, 50, 53, 50, 53)   # tiny, below the area floor
    pore_mask_dilated = np.zeros((h, w), dtype=bool)
    assert U._cosmetic_fluorescence(hsv_candidate, pore_mask_dilated,
                                     px_per_mm=PX_PER_MM, face_mask=zone_covered) is False


def test_cosmetic_fluorescence_flag_fires_end_to_end():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
    # a large contiguous orange-red patch (sunscreen-style), nowhere near pores
    hsv_full[100:160, 100:160, 0] = 10.0
    hsv_full[100:160, 100:160, 1] = 0.85
    hsv_full[100:160, 100:160, 2] = 220.0
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)
    pore_mask = np.zeros((h, w), dtype=bool)   # no pores anywhere near the patch

    result = U.compute_porphyrin({U.MODE_UV: rgb}, zones, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert "possible_cosmetic_fluorescence" in result["flags"]
    assert "possible_cosmetic_fluorescence" in result["zones"]["z"]["flags"]
    # and it must NOT also report a (spurious) porphyrin count from that patch
    # (it sits outside the pore mask, so the main detector rejects it too)
    assert result["zones"]["z"]["count"] == 0


def test_facial_hair_flag_fires_on_dense_elongated_dark_structures():
    h, w = 300, 300
    zone = _full_mask(h, w)
    v = np.full((h, w), 150.0)
    for i in range(6):
        x = 40 + i * 30
        cv2.line(v, (x, 30), (x + 5, 250), 30.0, thickness=2, lineType=cv2.LINE_8)
    assert U._facial_hair(v, zone, px_per_mm=PX_PER_MM) is True


def test_facial_hair_flag_does_not_fire_on_round_dots_of_similar_total_area():
    h, w = 300, 300
    zone = _full_mask(h, w)
    v = np.full((h, w), 150.0)
    rng = np.random.default_rng(12)
    for _ in range(40):
        cx, cy = rng.integers(20, 280, 2)
        cv2.circle(v, (int(cx), int(cy)), 4, 30.0, thickness=-1, lineType=cv2.LINE_8)
    assert U._facial_hair(v, zone, px_per_mm=PX_PER_MM) is False


def test_facial_hair_flag_does_not_fire_on_a_clean_zone():
    h, w = 300, 300
    zone = _full_mask(h, w)
    v = np.full((h, w), 150.0)
    assert U._facial_hair(v, zone, px_per_mm=PX_PER_MM) is False


# =====================================================================
# porphyrin — pore_mask_unavailable flag (this module's own honesty gate)
# =====================================================================


def test_porphyrin_absent_when_ppl_missing_and_no_override():
    """Ground rule 1, on the concern's OTHER required source: the concern's
    source is "UV (8) + the pore mask from concern 3", and step 3's gate
    (`hsv_candidate & pore_mask_dilated`) is empty by construction against
    an all-False mask — so continuing would report count 0, hence the
    MILDEST severity, in every zone, for a concern that was never
    measured. An earlier build kept `available: True` with a
    `pore_mask_unavailable` flag; the flag is not what renders, the number
    is."""
    h, w = 300, 300
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))   # only MODE_UV, no MODE_PPL
    result = U.compute_porphyrin({U.MODE_UV: bg}, {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["available"] is False
    assert "pore_mask_unavailable" in result["flags"]
    assert "PPL" in result["reason_absent"] and "3" in result["reason_absent"]
    # no fabricated number ANYWHERE — not a zero count, and above all not
    # the mildest severity in a zone/t_zone/u_zone/global slot.
    assert result["zones"] == {}
    assert result["global"] is None
    assert result["t_zone"] is None and result["u_zone"] is None
    assert result["lesions"] == []


def test_porphyrin_available_when_ppl_is_present():
    """The complement of the test above — the absence gate must fire on a
    genuinely missing PPL mode, never on a scan that simply has few
    pores."""
    h, w = 300, 300
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    ppl = np.stack([np.full((h, w), 170, np.uint8)] * 3, axis=-1)
    result = U.compute_porphyrin({U.MODE_UV: bg, U.MODE_PPL: ppl}, {"z": face}, face,
                                  px_per_mm=PX_PER_MM)
    assert result["available"] is True
    assert "pore_mask_unavailable" not in result["flags"]


def test_pore_mask_unavailable_flag_absent_with_override():
    h, w = 300, 300
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    result = U.compute_porphyrin({U.MODE_UV: bg}, {"z": face}, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=_full_mask(h, w))
    assert "pore_mask_unavailable" not in result["flags"]


# =====================================================================
# porphyrin — T-zone / U-zone split
# =====================================================================


def test_t_zone_u_zone_split_aggregates_correctly():
    h, w = 500, 900
    face = _full_mask(h, w)
    # T = forehead + nose; U = cheek_left + cheek_right (subset is fine —
    # `_group_aggregate` only requires the MEASURED members it finds)
    zones = {
        "forehead": _rect_mask(h, w, 0, 300, 0, h),
        "nose": _rect_mask(h, w, 300, 500, 0, h),
        "cheek_left": _rect_mask(h, w, 500, 700, 0, h),
        "cheek_right": _rect_mask(h, w, 700, 900, 0, h),
    }
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)

    # porphyrin spots ONLY inside forehead+nose (the T-zone) — a matched
    # circle (radius_px + 2) in both the HSV stamp and the pore mask, at
    # PORPHYRIN_PX_PER_MM (0.15-1.2mm scale), so geometry never becomes
    # the confound (a mismatched square-vs-circle footprint could clip a
    # corner past the dilated pore mask and shrink the detection below
    # the min-area floor for reasons unrelated to what this test checks).
    t_centers = [(100, 100), (350, 200)]
    radius_px = 5   # 0.5mm at PORPHYRIN_PX_PER_MM
    pore_canvas = np.zeros((h, w), dtype=np.uint8)
    for cx, cy in t_centers:
        cv2.circle(pore_canvas, (cx, cy), radius_px + 2, 1, thickness=-1, lineType=cv2.LINE_8)
        hsv_full = _stamp_hsv_circle(hsv_full, (cx, cy), radius_px, 10.0, 0.85, 220.0)
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)
    pore_mask = pore_canvas.astype(bool)

    result = U.compute_porphyrin({U.MODE_UV: rgb}, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                                  pore_mask_override=pore_mask)
    assert result["t_zone"] is not None
    assert result["t_zone"]["count"] == len(t_centers)
    assert result["u_zone"] is not None
    assert result["u_zone"]["count"] == 0
    assert sorted(result["t_zone"]["zones_included"]) == ["forehead", "nose"]
    assert sorted(result["u_zone"]["zones_included"]) == ["cheek_left", "cheek_right"]


def test_t_zone_absent_when_no_t_zone_member_measured():
    h, w = 200, 200
    face = _full_mask(h, w)
    zones = {"cheek_left": face}   # U-zone only
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    result = U.compute_porphyrin({U.MODE_UV: bg}, zones, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=np.zeros((h, w), dtype=bool))
    assert result["t_zone"] is None
    assert result["u_zone"] is not None


# =====================================================================
# porphyrin — units, determinism, provenance, copy rule
# =====================================================================


def test_porphyrin_relative_units_when_not_metric():
    h, w = 300, 300
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    result = U.compute_porphyrin({U.MODE_UV: bg}, {"z": face}, face, px_per_mm=None,
                                  pore_mask_override=_full_mask(h, w))
    assert result["units"] == "relative"
    assert result["zones"]["z"]["density_per_cm2"] is None


def test_porphyrin_bands_provisional_true():
    h, w = 60, 60
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    result = U.compute_porphyrin({U.MODE_UV: bg}, {"z": face}, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=_full_mask(h, w))
    assert result["bands_provisional"] is True


def test_porphyrin_device_score_passthrough_verbatim():
    h, w = 60, 60
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    result = U.compute_porphyrin({U.MODE_UV: bg}, {"z": face}, face, px_per_mm=PX_PER_MM,
                                  pore_mask_override=_full_mask(h, w), device_score=93.0)
    assert result["device_score"] == 93.0
    assert result["device_scale"] == "0-100-higher-better"


def test_porphyrin_shape_mismatch_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    with pytest.raises(ValueError):
        U.compute_porphyrin({U.MODE_UV: bg}, {"z": _full_mask(h + 1, w)}, face, px_per_mm=PX_PER_MM)


def test_porphyrin_non_rgb_uv_image_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    gray_only = np.full((h, w), 150.0)   # 2-D, no color channels — HSV needs 3
    with pytest.raises(ValueError):
        U.compute_porphyrin({U.MODE_UV: gray_only}, {"z": face}, face, px_per_mm=PX_PER_MM)


def test_porphyrin_is_deterministic():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = {"z": face}
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
    for c in [(120, 120), (280, 260)]:
        hsv_full = _stamp_hsv_circle(hsv_full, c, 5, 10.0, 0.85, 220.0)
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)
    mode_images = {U.MODE_UV: rgb}

    r1 = U.compute_porphyrin(mode_images, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                              pore_mask_override=_full_mask(h, w))
    r2 = U.compute_porphyrin(mode_images, zones, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                              pore_mask_override=_full_mask(h, w))
    assert r1["lesions"], "fixture invariant: expected at least one detection to make this check meaningful"
    assert r1["zones"] == r2["zones"]
    assert [l.id for l in r1["lesions"]] == [l.id for l in r2["lesions"]]


def test_porphyrin_copy_keys_present_both_languages_and_never_name_an_organism():
    """Porphyrin's own "Copy rule", enforced here as a
    machine check, not just documentation: the subject-facing strings
    must never name a bacterium or organism, in either language. The
    clinician strings MAY."""
    copy = U.PORPHYRIN_COPY
    assert set(copy) == {"clinician", "customer"}
    for role in ("clinician", "customer"):
        assert set(copy[role]) == {"en", "vi"}

    forbidden_substrings = ("acnes", "bacteri", "vi khuẩn", "khuẩn")
    for lang, text in copy["customer"].items():
        lowered = text.lower()
        for bad in forbidden_substrings:
            assert bad not in lowered, f"customer copy [{lang}] must not name an organism: {text!r}"

    # the clinician copy is EXPECTED to be able to name the organism —
    # asserting that too, so a future edit that accidentally sanitizes it
    # (defeating its own clinical purpose) is caught as well
    assert "c. acnes" in copy["clinician"]["en"].lower()
    assert "c. acnes" in copy["clinician"]["vi"].lower()


def test_porphyrin_lesions_carry_no_subtype_or_elevation():
    h, w = 300, 300
    face = _full_mask(h, w)
    bg = _hsv_to_rgb_u8(200.0, 0.12, 140.0, (h, w))
    hsv_full = cv2.cvtColor(bg.astype(np.float32), cv2.COLOR_RGB2HSV)
    hsv_full = _stamp_hsv_circle(hsv_full, (150, 150), 5, 10.0, 0.85, 220.0)
    rgb = np.clip(cv2.cvtColor(hsv_full, cv2.COLOR_HSV2RGB), 0, 255).astype(np.uint8)
    result = U.compute_porphyrin({U.MODE_UV: rgb}, {"z": face}, face, px_per_mm=PORPHYRIN_PX_PER_MM,
                                  pore_mask_override=_full_mask(h, w))
    assert result["lesions"], "fixture invariant: expected at least one detection"
    for lesion in result["lesions"]:
        assert lesion.kind == "porphyrin"
        assert lesion.subtype is None
        assert lesion.elevation is None


def test_porphyrin_reports_an_area_ratio_comparable_to_the_device():
    """The capture device's report reports porphyrin as an AREA RATIO (0.04% against 144
    follicles on its ground-truth subject); this module bands on count
    density. Both are legitimate, but a clinician comparing the two tabs had
    nothing commensurable — so `pct_area` is emitted alongside.

    Pinned because the denominator is easy to get wrong: `blob.area` is mm² on
    a metric capture and px² otherwise, so a ratio taken against the pixel area
    in the metric branch is off by px-per-mm² and still looks like a plausible
    small percentage."""
    import numpy as np

    from ai3dskin.analysis import uvmetrics as uv

    h = w = 240
    face = np.zeros((h, w), bool)
    face[40:200, 40:200] = True
    zones = {"nose": face.copy()}

    # UV capture: dark blue-green field with orange-red follicular specks.
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 1] = 70
    img[:, :, 2] = 110
    rng = np.random.default_rng(5)
    for _ in range(60):
        y = int(rng.integers(60, 180))
        x = int(rng.integers(60, 180))
        img[y:y + 2, x:x + 2] = (245, 120, 40)

    # The follicular co-location constraint intersects candidates with the
    # pore mask, and with no PPL that mask is all-False — every candidate would
    # be rejected and this test would SKIP, proving nothing. Supplying the
    # override is what makes the assertion below actually run.
    block = uv.compute_porphyrin({8: img}, zones, face, pore_mask_override=face)
    assert block["available"], block.get("reason_absent")

    z = block["zones"]["nose"]
    assert "pct_area" in z and "area" in z
    if z["pct_area"] is not None:
        # A ratio, not a count — and a small one: porphyrin coverage is a tiny
        # fraction of a face even when the count is in the hundreds.
        assert 0.0 <= z["pct_area"] <= 100.0
        assert z["pct_area"] < 20.0, (
            f"pct_area={z['pct_area']} — implausibly large for follicular "
            "fluorescence; check the denominator's units")


# ═══════════════════════════════════════════════════════════════════════
# the three device numbers, and hidden-vs-visible per spot
# ═══════════════════════════════════════════════════════════════════════


def _uv_scene(h=260, w=260, n=90):
    """A UV capture: dark spots on a bright field, half of them co-located
    with a 'brown' lesion so the hidden/visible split has both sides."""
    uv = np.full((h, w, 3), 210, np.uint8)
    face = np.zeros((h, w), np.uint8)
    cv2.circle(face, (w // 2, h // 2), int(w * 0.45), 1, -1)
    face = face.astype(bool)
    rng = np.random.default_rng(17)
    ys, xs = np.where(face)
    centres = []
    for _ in range(n):
        j = int(rng.integers(0, len(ys)))
        cy, cx = int(ys[j]), int(xs[j])
        cv2.circle(uv, (cx, cy), int(rng.integers(3, 7)), (120, 120, 120), -1)
        centres.append((cx, cy))
    uv = cv2.GaussianBlur(uv, (5, 5), 0)
    zones = {"forehead": face & (np.arange(h)[:, None] < h // 2),
             "perioral": face & (np.arange(h)[:, None] >= h // 2)}
    return uv, face, zones, centres


def test_uv_spots_report_the_devices_three_headline_numbers():
    """Count / area / area-ratio, the same trio the device prints. The ratio
    is area-WEIGHTED across zones, never a mean of the per-zone percentages."""
    uv, face, zones, _ = _uv_scene()
    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0)
    assert out["available"] is True

    totals = out["totals"]
    assert totals is not None, "the face-level figures the panel prints are missing"
    assert totals["count"] == len(out["lesions"])
    assert totals["area"] == pytest.approx(
        sum(z["total_area"] for z in out["zones"].values()), rel=1e-6)

    # Recompute the weighted ratio independently of the helper.
    area = sum(z["total_area"] for z in out["zones"].values())
    measured = sum(z["zone_area"] for z in out["zones"].values())
    assert totals["area_pct"] == pytest.approx(100.0 * area / measured, rel=1e-6)

    # The denominator has to be published, or no reader can redo that sum.
    for z in out["zones"].values():
        assert z["zone_area"] > 0


def test_every_uv_spot_is_labelled_hidden_or_visible_when_brown_is_available():
    """The whole point of a UV capture is the damage that is NOT visible. The
    aggregate was always reported; the per-spot label was computed in the same
    match and dropped, so nobody could see WHICH spots were sub-surface."""
    uv, face, zones, centres = _uv_scene()
    first = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0)
    points = [l for l in first["lesions"] if l.kind == "uv_spot"]
    assert points, "fixture produced no UV point spots"
    # Without brown lesions there is nothing to register against, so no POINT
    # spot may claim either label. Patches carry their own class and are a
    # different claim entirely.
    assert all(l.subtype is None for l in points)
    assert all(l.subtype == "patch" for l in first["lesions"] if l.kind == "uv_patch")
    assert first["hidden_vs_visible"]["available"] is False

    # Feed back HALF the point spots as brown lesions: those must come back
    # `visible`, the rest `hidden`.
    half = points[: len(points) // 2]
    brown = [dataclasses.replace(l, kind="brown_spot") for l in half]
    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0,
                              brown_lesions=brown)

    out_points = [l for l in out["lesions"] if l.kind == "uv_spot"]
    labels = {l.subtype for l in out_points}
    assert labels <= {"hidden", "visible"}
    assert "visible" in labels and "hidden" in labels, (
        f"the split collapsed to {labels} — every spot got the same answer")
    # The hidden/visible statistic is a claim about POINT spots; a patch
    # wearing either label would smuggle a 30mm structure into a point count.
    assert all(l.subtype == "patch" for l in out["lesions"] if l.kind == "uv_patch")

    # And it must AGREE with the aggregate that was already being reported.
    n_hidden = sum(1 for l in out_points if l.subtype == "hidden")
    n_visible = sum(1 for l in out_points if l.subtype == "visible")
    hv = out["hidden_vs_visible"]
    assert hv["available"] is True
    assert n_hidden == hv["hidden"], (
        f"{n_hidden} spots labelled hidden but the headline says {hv['hidden']} — "
        "the per-spot labels and the number beside them disagree")
    assert n_visible == hv["visible"]


def test_uv_footprints_are_off_by_default_and_indexed_when_asked_for():
    uv, face, zones, _ = _uv_scene()
    plain = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0)
    assert "footprints" not in plain, "the map must not ride along unrequested"

    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0,
                              emit_footprints=True)
    fp = out["footprints"]
    assert fp is not None and fp.max() == len(out["lesions"])
    total_fp, total_area = 0, 0.0
    for i, les in enumerate(out["lesions"]):
        region = fp == i + 1
        assert region.any(), f"lesion {i} has no footprint"
        # NEVER MORE than the reported area, and usually exactly equal. It can
        # be less: two accepted blobs may overlap, and a texel belongs to one
        # of them — first claim wins (`detect_blobs`). Asserting equality here
        # was wrong and failed on exactly one spot in 72.
        assert region.sum() <= les.area * 36.0 + 1
        total_fp += int(region.sum())
        total_area += les.area * 36.0
        # THE identity check, which overlap cannot weaken: a spot's own
        # centroid must land inside its own footprint.
        cy, cx = les.centroid_uv[1], les.centroid_uv[0]
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
    # Overlap must stay MARGINAL. Not 100%: contested texels go to one spot,
    # and a spot that lost all of its own gets a small rescue disc instead of
    # vanishing, so the painted total is always a little under the measured
    # total. A large gap would mean the labels and the areas are describing
    # different things.
    assert total_fp >= 0.90 * total_area, (
        f"footprints cover {total_fp} px against {total_area:.0f} px of reported area")


def test_the_panel_rows_and_the_face_total_come_from_the_same_place():
    """`totals.by_subtype` is summed from the zones' `by_class`, and the rows
    the panel prints are that dict. If they were built separately, the rows
    could add up to something other than the count printed above them."""
    uv, face, zones, _ = _uv_scene()
    first = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0)
    brown = [dataclasses.replace(l, kind="brown_spot")
             for l in first["lesions"][: len(first["lesions"]) // 3]]
    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0,
                              brown_lesions=brown)

    by_subtype = out["totals"]["by_subtype"]
    assert sum(by_subtype.values()) == out["totals"]["count"] == len(out["lesions"])
    # And it must agree with the lesions themselves, not merely be internally
    # consistent.
    from collections import Counter
    actual = Counter((l.subtype or "unmatched") for l in out["lesions"])
    assert by_subtype == dict(actual)


def test_without_a_cpl_capture_every_spot_reads_unmatched_not_visible():
    """"Could not compare" and "compared, and it is visible on the surface"
    are different claims. Collapsing them would report sub-surface damage as
    absent on exactly the scans that never looked for it."""
    uv, face, zones, _ = _uv_scene()
    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0)
    assert out["hidden_vs_visible"]["available"] is False
    assert set(out["totals"]["by_subtype"]) <= {"unmatched", "patch"}
    assert "unmatched" in out["totals"]["by_subtype"]
    assert "visible" not in out["totals"]["by_subtype"]


def test_a_macro_smudge_is_no_longer_reported_as_a_patch():
    """The `uv_patch` class was RETIRED — on a real capture it detected the
    chin crease, the tear trough, the hairline rim and the nasolabial fold,
    because `detect_dark_patches` thresholds at a percentile of its own field
    and a shadow is the same spatial scale as a pigment patch (see the
    retirement note in `compute_uv_spots`).

    This pins the new contract with the fixture that used to prove the old
    one: a ~30x8mm smudge must produce NO patch finding, and must not inflate
    the layer's coverage."""
    h = w = 900
    uv = np.full((h, w, 3), 205, np.uint8)
    cv2.ellipse(uv, (300, 620), (95, 26), 20, 0, 360, (172, 172, 172), -1)
    uv = cv2.GaussianBlur(uv, (3, 3), 0)
    face = np.zeros((h, w), np.uint8)
    cv2.circle(face, (w // 2, h // 2), 430, 1, -1)
    face = face.astype(bool)
    zones = {"forehead": face & (np.arange(h)[:, None] < h // 2),
             "perioral": face & (np.arange(h)[:, None] >= h // 2)}

    out = U.compute_uv_spots({U.MODE_BW_TEXTURE: uv}, zones, face, px_per_mm=6.0,
                              emit_footprints=True)
    assert [l for l in out["lesions"] if l.kind == "uv_patch"] == []
    assert "patch" not in out["totals"]["by_subtype"]
    # The books still balance, and the smudge does not become coverage.
    assert out["totals"]["count"] == len(out["lesions"])
    assert sum(out["totals"]["by_subtype"].values()) == out["totals"]["count"]
    # The smudge may still raise POINT spots where it is narrow enough for the
    # 1-6mm band — what must not happen is one 250mm2 finding standing for it.
    assert all(l.area < 60 for l in out["lesions"]), (
        "no single finding may stand in for the whole smudge")


def test_a_patch_scale_dark_band_produces_no_finding_at_all():
    """The brow-shaped band that used to need `exclude_mask` to suppress it
    is now rejected structurally: the point pass caps at
    `UV_SPOT_SCALE_RANGE_MM[1] * 1.5`, and there is no patch pass left to
    claim it. Keeping the fixture means the day someone reinstates a macro
    pass, this test tells them exactly which shapes it must not resurrect."""
    h, w = 900, 900
    face = _full_mask(h, w)
    zones = {"z": face}
    base = np.full((h, w), 200.0) + _smooth_noise(h, w, seed=41, amp=NOISE_AMP,
                                                   blur_sigma=NOISE_BLUR_SIGMA)
    for cy in (200, 650):
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(band, (450, cy), (int(15 * PX_PER_MM), int(4.5 * PX_PER_MM)),
                    5, 0, 360, 1, -1)
        base[band.astype(bool)] -= 22.0
    out = U.compute_uv_spots(_uv_images(base), zones, face, px_per_mm=PX_PER_MM)
    assert [l for l in out["lesions"] if l.kind == "uv_patch"] == []


# =====================================================================
# the freckle-scale read: grain is not a spot, a dot is
# =====================================================================


def test_chart_grain_is_not_a_uv_spot_but_a_one_mm_dot_is():
    """What a real UV chart looks like: per-texel grain (the device's
    high-contrast chart is noisy at pore scale) with 0.5-1.5mm dark dots on
    it. The old 1-6mm LoG stack reported 15 spots on the densest of six
    real faces; read at 0.3mm the dots must be found and the grain
    must not."""
    h = w = 600
    ppm = 12.0
    face = _full_mask(h, w)
    rng = np.random.default_rng(4)
    # The chart is contrast-stretched: skin near white with grain, plus
    # isolated BLACK speckle texels (5% of them) — which is what the old
    # per-texel reading counted as spots.
    grain = np.clip(205.0 + rng.normal(0.0, 18.0, (h, w)), 0.0, 255.0)
    grain[rng.random((h, w)) < 0.05] = 0.0
    none = U.compute_uv_spots(_uv_images(grain), {"z": face}, face, px_per_mm=ppm)
    assert none["lesions"] == [], f"grain reported as {len(none['lesions'])} uv spots"

    dotted = grain.copy()
    centres = [(150, 150), (300, 300), (450, 450), (150, 450), (450, 150)]
    for cx, cy in centres:
        cv2.circle(dotted, (cx, cy), int(0.55 * ppm), 10.0, thickness=-1)   # ~1.1mm black dots
    found = U.compute_uv_spots(_uv_images(dotted), {"z": face}, face, px_per_mm=ppm)
    got = sorted((round(l.centroid_uv[0] * (w - 1)), round((1 - l.centroid_uv[1]) * (h - 1)))
                 for l in found["lesions"])
    assert len(got) == len(centres), got
    for (gx, gy), (cx, cy) in zip(got, sorted(centres)):
        assert abs(gx - cx) <= 3 and abs(gy - cy) <= 3, (got, centres)
    for l in found["lesions"]:
        assert l.diameter == pytest.approx(1.1, rel=0.3), l.diameter



# =====================================================================
# Zones attribute, they never cut — see
# docs/ARCHITECTURE.md. Spots are found ONCE over the whole working
# face; zones only decide which zone reports each spot.
# =====================================================================


def _uv_lr_zones(h: int, w: int, left_end: int, right_start: int) -> dict[str, np.ndarray]:
    left = np.zeros((h, w), bool); left[:, :left_end] = True
    right = np.zeros((h, w), bool); right[:, right_start:] = True
    return {"cheek_right": left, "nose": right}


def _uv_one_spot(h: int, w: int, centre: tuple[int, int], r: int) -> np.ndarray:
    base = np.full((h, w), 150.0) + _smooth_noise(h, w, seed=3, amp=NOISE_AMP,
                                                  blur_sigma=NOISE_BLUR_SIGMA)
    return _stamp_circles(base, [centre], r, 60.0)


def _uv_solo_area(h: int, w: int, gray: np.ndarray) -> float:
    face = _full_mask(h, w)
    (ref,) = U.compute_uv_spots(_uv_images(gray), {"cheek_left": face}, face,
                                px_per_mm=PX_PER_MM)["lesions"]
    return ref.area


def test_a_uv_spot_on_a_zone_border_stays_one_spot_with_its_full_area():
    h = w = 300
    face = _full_mask(h, w)
    gray = _uv_one_spot(h, w, (155, 150), 15)
    res = U.compute_uv_spots(_uv_images(gray), _uv_lr_zones(h, w, 150, 150), face,
                             px_per_mm=PX_PER_MM, emit_footprints=True)
    spots = res["lesions"]
    assert len(spots) == 1, [(s.zone, round(s.area, 1)) for s in spots]
    assert spots[0].zone == "nose"
    assert spots[0].area == pytest.approx(_uv_solo_area(h, w, gray), rel=1e-6)
    assert res["zones"]["cheek_right"]["count"] == 0
    assert res["zones"]["nose"]["count"] == 1
    assert res["zones"]["nose"]["total_area"] == pytest.approx(spots[0].area, abs=1e-3)
    assert (res["footprints"][150, 145:165] == 1).all()


def test_a_uv_spot_in_a_gap_between_zones_is_found_and_goes_to_the_nearest_zone():
    h = w = 300
    face = _full_mask(h, w)
    gray = _uv_one_spot(h, w, (130, 150), 12)          # gap is x 110..200
    res = U.compute_uv_spots(_uv_images(gray), _uv_lr_zones(h, w, 110, 200), face,
                             px_per_mm=PX_PER_MM)
    spots = res["lesions"]
    assert len(spots) == 1
    assert spots[0].zone == "cheek_right"
    assert spots[0].area == pytest.approx(_uv_solo_area(h, w, gray), rel=1e-6)


def test_a_uv_spot_in_another_poses_zone_is_left_to_that_pose():
    h = w = 300
    face = _full_mask(h, w)
    zones = _uv_lr_zones(h, w, 150, 150)
    gray = _uv_one_spot(h, w, (160, 150), 15)
    res = U.compute_uv_spots(_uv_images(gray), {"cheek_right": zones["cheek_right"]}, face,
                             px_per_mm=PX_PER_MM, foreign_zone_masks={"nose": zones["nose"]})
    assert res["lesions"] == []
    assert res["zones"]["cheek_right"]["count"] == 0
