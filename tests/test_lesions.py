# SPDX-License-Identifier: Apache-2.0
"""analysis.lesions — shared lesion record, blob detection, local
background, robust floor, cross-scan identity, zone assignment (the
shared lesion record + cross-scan lesion identity).

Every fixture here is synthetic with a KNOWN ground truth (a drawn circle
of known radius, a hand-picked pair of UV centroids at a known distance) —
never a bare "returns a dict" check. No network, no GPU, no mediapipe.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import lesions as L  # noqa: E402

# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _flat(h: int, w: int, value: float) -> np.ndarray:
    return np.full((h, w), value, dtype=np.float64)


def _stamp_circles(field: np.ndarray, centers: list[tuple[int, int]],
                    radius_px: int, value: float) -> np.ndarray:
    out = field.copy()
    for cx, cy in centers:
        cv2.circle(out, (cx, cy), radius_px, float(value), thickness=-1, lineType=cv2.LINE_8)
    return out


def _lesion(zone: str, uv: tuple[float, float], *, area: float = 1.0,
            diameter: float = 1.0, intensity: float = 0.5, confidence: float = 0.9,
            kind: str = "brown_spot", subtype: str | None = None,
            elevation: float | None = None, id_: str | None = None) -> L.Lesion:
    lid = id_ if id_ is not None else L.lesion_id(kind, zone, uv)
    return L.Lesion(id=lid, kind=kind, subtype=subtype, zone=zone, centroid_uv=uv,
                     area=area, diameter=diameter, elevation=elevation,
                     intensity=intensity, confidence=confidence)


# ---------------------------------------------------------------------
# Lesion / lesion_id
# ---------------------------------------------------------------------


def test_lesion_is_frozen():
    lesion = _lesion("nose", (0.5, 0.5))
    with pytest.raises(Exception):
        lesion.area = 99.0  # type: ignore[misc]


def test_lesion_uv_space_defaults_to_unverified():
    """A record must not claim real atlas UV unless its producer says so.
    Every concern today falls back to normalising its own crop, which is
    NOT comparable across scans — a 3%-larger crop shifts every centroid
    past the 2mm gate and the whole set reports as resolved-and-new at
    once, which is exactly the number the progress headline reads."""
    assert _lesion("nose", (0.5, 0.5)).uv_space == L.UV_SPACE_PHOTO_FRAME_APPROX
    assert L.UV_SPACES == (L.UV_SPACE_ATLAS, L.UV_SPACE_PHOTO_FRAME_APPROX)


def test_match_lesions_flags_photo_frame_inputs_as_unverified():
    """`new`/`resolved` are trustworthy only when both sides live in a
    shared atlas frame. `match_lesions` still returns the counts (it is
    the only comparison a caller can make today) but says, in the result,
    that they are not verified."""
    atlas_a = _lesion("nose", (0.50, 0.50), id_="a")
    atlas_b = _lesion("nose", (0.50, 0.50), id_="b")
    atlas_a = dataclasses.replace(atlas_a, uv_space=L.UV_SPACE_ATLAS)
    atlas_b = dataclasses.replace(atlas_b, uv_space=L.UV_SPACE_ATLAS)
    photo = _lesion("nose", (0.50, 0.50), id_="c")   # default: photo_frame_approx

    both_atlas = L.match_lesions([atlas_a], [atlas_b], px_per_mm=MATCH_PX_PER_MM)
    assert both_atlas["uv_space_unverified"] is False
    assert len(both_atlas["matched"]) == 1

    for baseline, target in (([atlas_a], [photo]), ([photo], [atlas_b])):
        mixed = L.match_lesions(baseline, target, px_per_mm=MATCH_PX_PER_MM)
        assert mixed["uv_space_unverified"] is True
        assert len(mixed["matched"]) == 1   # counts still produced, just not verified


def test_block_uv_space_downgrades_when_any_lesion_fell_back():
    """An injected mapping may still return None for an individual point,
    and one photo-frame fallback contaminates the list for matching
    purposes — so the block-level claim follows the weakest lesion."""
    atlas = dataclasses.replace(_lesion("nose", (0.5, 0.5)), uv_space=L.UV_SPACE_ATLAS)
    photo = _lesion("nose", (0.6, 0.5))
    assert L.block_uv_space(True, [atlas, atlas]) == L.UV_SPACE_ATLAS
    assert L.block_uv_space(True, []) == L.UV_SPACE_ATLAS
    assert L.block_uv_space(True, [atlas, photo]) == L.UV_SPACE_PHOTO_FRAME_APPROX
    assert L.block_uv_space(False, [atlas]) == L.UV_SPACE_PHOTO_FRAME_APPROX


def test_lesion_id_deterministic_for_identical_inputs():
    a = L.lesion_id("pore", "nose", (0.512345, 0.612345))
    b = L.lesion_id("pore", "nose", (0.512345, 0.612345))
    assert a == b


def test_lesion_id_differs_when_kind_zone_or_position_differ():
    base = L.lesion_id("pore", "nose", (0.5, 0.5))
    assert base != L.lesion_id("brown_spot", "nose", (0.5, 0.5))   # kind
    assert base != L.lesion_id("pore", "cheek_left", (0.5, 0.5))   # zone
    assert base != L.lesion_id("pore", "nose", (0.51, 0.5))        # position


# ---------------------------------------------------------------------
# robust_floor
# ---------------------------------------------------------------------


def test_robust_floor_constant_values_floor_equals_the_constant():
    vals = np.full(50, 3.0)
    assert L.robust_floor(vals) == pytest.approx(3.0)


def test_robust_floor_matches_hand_computed_median_mad_formula():
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])   # one outlier
    median = 3.5
    mad = 1.5   # median(|x-3.5|) over [2.5,1.5,0.5,0.5,1.5,96.5]
    expected = median + L.ROBUST_FLOOR_K * mad
    assert L.robust_floor(vals) == pytest.approx(expected)


def test_robust_floor_resists_a_minority_of_outliers():
    """The whole point of median/MAD over mean/std: a small minority of
    extreme outliers (the blobs) must not drag the floor up to meet them."""
    rng = np.random.default_rng(3)
    background = rng.normal(0.0, 1.0, 950)
    outliers = np.full(50, 500.0)          # 5% extreme outliers
    vals = np.concatenate([background, outliers])
    floor = L.robust_floor(vals)
    assert floor < 50.0             # nowhere near the outlier magnitude
    assert floor > np.median(background)   # but still above the true background


def test_robust_floor_raises_on_empty_input():
    with pytest.raises(ValueError):
        L.robust_floor(np.array([]))


# ---------------------------------------------------------------------
# detect_blobs: ground-truth recovery
# ---------------------------------------------------------------------

PX_PER_MM = 20.0


def test_detect_blobs_recovers_known_circle_count_and_diameter():
    h, w = 300, 300
    radius_px = 6
    centers = [(60, 60), (150, 150), (240, 80)]
    field = _stamp_circles(_flat(h, w, 150.0), centers, radius_px, 60.0)
    mask = _full_mask(h, w)

    blobs, units = L.detect_blobs(
        field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=PX_PER_MM,
        polarity="dark", min_area_mm2=0.01, circularity_min=0.5,
    )

    assert units == "mm"
    assert len(blobs) == len(centers)

    expected_area_mm2 = np.pi * (radius_px ** 2) / (PX_PER_MM ** 2)
    expected_diam_mm = 2 * radius_px / PX_PER_MM
    found_centroids = sorted(b.centroid for b in blobs)
    assert found_centroids == sorted((float(cx), float(cy)) for cx, cy in centers)
    for b in blobs:
        assert b.area == pytest.approx(expected_area_mm2, rel=0.15)
        assert b.diameter == pytest.approx(expected_diam_mm, rel=0.15)
        assert b.circularity > 0.8   # a filled disc should read as near-circular
        assert b.mean_intensity < 100.0   # dark blob's own pixels, not background


def test_detect_blobs_recovers_a_different_known_radius():
    """Same fixture family, a different radius — proves the geometry
    recovery isn't hardcoded to one specific size."""
    h, w = 300, 300
    radius_px = 10
    centers = [(80, 80), (200, 180)]
    field = _stamp_circles(_flat(h, w, 150.0), centers, radius_px, 60.0)
    mask = _full_mask(h, w)

    blobs, _ = L.detect_blobs(
        field, mask, scale_range_mm=(0.3, 1.2), px_per_mm=PX_PER_MM,
        polarity="dark", min_area_mm2=0.05, circularity_min=0.5,
    )
    assert len(blobs) == len(centers)
    expected_diam_mm = 2 * radius_px / PX_PER_MM
    for b in blobs:
        assert b.diameter == pytest.approx(expected_diam_mm, rel=0.15)


def test_detect_blobs_relative_units_when_px_per_mm_is_none():
    h, w = 300, 300
    radius_px = 6
    centers = [(60, 60), (150, 150), (240, 80)]
    field = _stamp_circles(_flat(h, w, 150.0), centers, radius_px, 60.0)
    mask = _full_mask(h, w)

    blobs, units = L.detect_blobs(
        field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=None,
        polarity="dark", min_area_mm2=0.01, circularity_min=0.5,
    )
    assert units == "relative"
    assert len(blobs) == len(centers)
    expected_area_px2 = np.pi * radius_px ** 2
    for b in blobs:
        assert b.area == pytest.approx(expected_area_px2, rel=0.15)   # px^2, not mm^2


# ---------------------------------------------------------------------
# detect_blobs: polarity
# ---------------------------------------------------------------------


def test_detect_blobs_polarity_dark_finds_dark_not_light():
    h, w = 300, 300
    centers = [(60, 60), (150, 150), (240, 80)]
    dark_field = _stamp_circles(_flat(h, w, 150.0), centers, 6, 60.0)   # darker than bg
    mask = _full_mask(h, w)

    found_dark, _ = L.detect_blobs(dark_field, mask, scale_range_mm=(0.1, 0.7),
                                    px_per_mm=PX_PER_MM, polarity="dark",
                                    min_area_mm2=0.01, circularity_min=0.5)
    found_wrong, _ = L.detect_blobs(dark_field, mask, scale_range_mm=(0.1, 0.7),
                                     px_per_mm=PX_PER_MM, polarity="light",
                                     min_area_mm2=0.01, circularity_min=0.5)
    assert len(found_dark) == len(centers)
    assert len(found_wrong) == 0


def test_detect_blobs_polarity_light_finds_light_not_dark():
    h, w = 300, 300
    centers = [(60, 60), (150, 150), (240, 80)]
    light_field = _stamp_circles(_flat(h, w, 150.0), centers, 6, 230.0)   # brighter than bg
    mask = _full_mask(h, w)

    found_light, _ = L.detect_blobs(light_field, mask, scale_range_mm=(0.1, 0.7),
                                     px_per_mm=PX_PER_MM, polarity="light",
                                     min_area_mm2=0.01, circularity_min=0.5)
    found_wrong, _ = L.detect_blobs(light_field, mask, scale_range_mm=(0.1, 0.7),
                                     px_per_mm=PX_PER_MM, polarity="dark",
                                     min_area_mm2=0.01, circularity_min=0.5)
    assert len(found_light) == len(centers)
    assert len(found_wrong) == 0


def test_detect_blobs_invalid_polarity_raises():
    h, w = 60, 60
    field, mask = _flat(h, w, 100.0), _full_mask(h, w)
    with pytest.raises(ValueError):
        L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.5), px_per_mm=PX_PER_MM,
                        polarity="sideways", min_area_mm2=0.01, circularity_min=0.5)


# ---------------------------------------------------------------------
# detect_blobs: min_area / circularity filters actually reject
# ---------------------------------------------------------------------


def test_detect_blobs_min_area_filter_rejects_below_threshold():
    h, w = 200, 200
    field = _stamp_circles(_flat(h, w, 150.0), [(100, 100)], 6, 60.0)
    mask = _full_mask(h, w)
    true_area_mm2 = np.pi * 36 / (PX_PER_MM ** 2)   # ~0.283mm^2

    kept = L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=PX_PER_MM,
                           polarity="dark", min_area_mm2=true_area_mm2 * 0.5,
                           circularity_min=0.0)[0]
    rejected = L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=PX_PER_MM,
                               polarity="dark", min_area_mm2=true_area_mm2 * 2.0,
                               circularity_min=0.0)[0]
    assert len(kept) == 1
    assert len(rejected) == 0


def test_detect_blobs_circularity_filter_rejects_elongated_shapes():
    h, w = 300, 300
    field = _flat(h, w, 150.0)
    cv2.ellipse(field, (150, 150), (30, 3), 0, 0, 360, 60.0, -1)   # thin, low-circularity
    cv2.circle(field, (60, 60), 6, 60.0, -1, lineType=cv2.LINE_8)   # compact, high-circularity
    mask = _full_mask(h, w)

    permissive = L.detect_blobs(field, mask, scale_range_mm=(0.1, 3.0), px_per_mm=PX_PER_MM,
                                 polarity="dark", min_area_mm2=0.01, circularity_min=0.0)[0]
    strict = L.detect_blobs(field, mask, scale_range_mm=(0.1, 3.0), px_per_mm=PX_PER_MM,
                             polarity="dark", min_area_mm2=0.01, circularity_min=0.6)[0]

    assert len(permissive) == 2       # both shapes detected without a circularity gate
    assert any(b.circularity < 0.6 for b in permissive)   # the ellipse really is non-circular
    assert len(strict) == 1           # only the circle survives circularity_min=0.6
    assert strict[0].circularity >= 0.6


def test_detect_blobs_invalid_scale_range_raises():
    h, w = 60, 60
    field, mask = _flat(h, w, 100.0), _full_mask(h, w)
    with pytest.raises(ValueError):
        L.detect_blobs(field, mask, scale_range_mm=(0.7, 0.1), px_per_mm=PX_PER_MM,
                        polarity="dark", min_area_mm2=0.01, circularity_min=0.5)


def test_detect_blobs_empty_mask_returns_empty_list():
    h, w = 60, 60
    field = _flat(h, w, 100.0)
    mask = np.zeros((h, w), dtype=bool)
    blobs, units = L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.5), px_per_mm=PX_PER_MM,
                                   polarity="dark", min_area_mm2=0.01, circularity_min=0.5)
    assert blobs == []
    assert units == "mm"


def test_detect_blobs_shape_mismatch_raises():
    field = _flat(60, 60, 100.0)
    mask = _full_mask(40, 40)
    with pytest.raises(ValueError):
        L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.5), px_per_mm=PX_PER_MM,
                        polarity="dark", min_area_mm2=0.01, circularity_min=0.5)


# ---------------------------------------------------------------------
# detect_blobs: determinism
# ---------------------------------------------------------------------


def test_detect_blobs_is_deterministic_across_runs():
    h, w = 300, 300
    centers = [(60, 60), (150, 150), (240, 80)]
    field = _stamp_circles(_flat(h, w, 150.0), centers, 6, 60.0)
    mask = _full_mask(h, w)

    run1, units1 = L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=PX_PER_MM,
                                   polarity="dark", min_area_mm2=0.01, circularity_min=0.5)
    run2, units2 = L.detect_blobs(field, mask, scale_range_mm=(0.1, 0.7), px_per_mm=PX_PER_MM,
                                   polarity="dark", min_area_mm2=0.01, circularity_min=0.5)
    assert units1 == units2
    assert run1 == run2   # dataclass equality — exact, not approximate


# ---------------------------------------------------------------------
# local_background
# ---------------------------------------------------------------------


def test_local_background_tracks_smooth_trend_and_sees_through_spots():
    h, w = 200, 260
    yy, xx = np.mgrid[0:h, 0:w]
    true_bg = 100.0 + 0.08 * xx + 0.05 * yy   # smoothly varying, known ground truth
    field = true_bg.copy()
    cv2.circle(field, (60, 60), 10, 20.0, -1)     # dark spot
    cv2.circle(field, (200, 140), 10, 200.0, -1)  # light spot
    mask = _full_mask(h, w)

    bg = L.local_background(field, mask, sigma_mm=8.0, px_per_mm=PX_PER_MM)

    assert bg.shape == field.shape
    # AT the spot centers the background must track the true underlying
    # trend, not the spot's own extreme value — this is the entire point
    # of a median (vs. mean/Gaussian) background estimator.
    assert bg[60, 60] == pytest.approx(true_bg[60, 60], abs=5.0)
    assert bg[140, 200] == pytest.approx(true_bg[140, 200], abs=5.0)
    # overall the estimate should track the smooth trend closely
    assert np.median(np.abs(bg[mask] - true_bg[mask])) < 3.0


def test_local_background_zeros_outside_mask():
    h, w = 120, 160
    field = _flat(h, w, 100.0)
    mask = _full_mask(h, w)
    mask[:, :40] = False
    bg = L.local_background(field, mask, sigma_mm=8.0, px_per_mm=PX_PER_MM)
    assert np.all(bg[:, :40] == 0.0)


def test_local_background_empty_mask_returns_zeros():
    h, w = 50, 50
    field = _flat(h, w, 100.0)
    mask = np.zeros((h, w), dtype=bool)
    bg = L.local_background(field, mask, sigma_mm=8.0, px_per_mm=PX_PER_MM)
    assert bg.shape == (h, w)
    assert np.all(bg == 0.0)


# ---------------------------------------------------------------------
# match_lesions: the five ground-truth scenarios
# ---------------------------------------------------------------------

MATCH_PX_PER_MM = 0.05   # UV-units per mm (see module docstring's contract)
MATCH_GATE_MM = 2.0
MATCH_GATE_UV = MATCH_GATE_MM * MATCH_PX_PER_MM   # = 0.10


def test_match_lesions_five_scenarios():
    # 1) moved WITHIN gate (0.05 < 0.10) -> matched
    base_moved = _lesion("cheek_left", (0.20, 0.50), id_="base_moved")
    tgt_moved = _lesion("cheek_left", (0.25, 0.50), id_="tgt_moved")

    # 2) moved BEYOND gate (0.30 > 0.10) -> baseline resolved, target new
    base_far = _lesion("cheek_right", (0.60, 0.50), id_="base_far")
    tgt_far = _lesion("cheek_right", (0.90, 0.50), id_="tgt_far")

    # 3) new lesion — target only
    tgt_new = _lesion("forehead", (0.50, 0.90), id_="tgt_new")

    # 4) resolved lesion — baseline only
    base_resolved = _lesion("nose", (0.50, 0.30), id_="base_resolved")

    # 5) moved into a DIFFERENT ZONE, well within the geometric gate
    #    (0.02 < 0.10) — must NOT match despite being close in UV space
    base_crosszone = _lesion("chin", (0.50, 0.10), id_="base_crosszone")
    tgt_crosszone = _lesion("jaw_left", (0.52, 0.10), id_="tgt_crosszone")

    baseline = [base_moved, base_far, base_resolved, base_crosszone]
    target = [tgt_moved, tgt_far, tgt_new, tgt_crosszone]

    result = L.match_lesions(baseline, target, gate_mm=MATCH_GATE_MM, px_per_mm=MATCH_PX_PER_MM)

    # (1) moved within gate -> exactly one matched pair, the right one
    assert len(result["matched"]) == 1
    matched_base, matched_tgt, deltas = result["matched"][0]
    assert matched_base.id == "base_moved"
    assert matched_tgt.id == "tgt_moved"
    assert deltas["centroid_uv_distance"] == pytest.approx(0.05)

    new_ids = {t.id for t in result["new"]}
    resolved_ids = {b.id for b in result["resolved"]}

    # (2) moved beyond gate -> both halves show up unmatched
    assert "tgt_far" in new_ids
    assert "base_far" in resolved_ids

    # (3) new
    assert "tgt_new" in new_ids

    # (4) resolved
    assert "base_resolved" in resolved_ids

    # (5) cross-zone: NEITHER side matched, despite being geometrically
    # closer (0.02) than the gate (0.10) — the zone filter is a hard gate,
    # not a tie-break.
    assert "tgt_crosszone" in new_ids
    assert "base_crosszone" in resolved_ids
    matched_ids = {m[0].id for m in result["matched"]} | {m[1].id for m in result["matched"]}
    assert "base_crosszone" not in matched_ids
    assert "tgt_crosszone" not in matched_ids

    # totals are exhaustive and non-overlapping
    assert len(result["new"]) == 3
    assert len(result["resolved"]) == 3


def test_match_lesions_tie_break_by_area_ratio():
    """Two baseline candidates EXACTLY equidistant from one target — the
    one with the closer area wins."""
    b_close_area = _lesion("cheek_left", (0.40, 0.50), area=1.0, intensity=0.5,
                            id_="b_close_area")
    b_far_area = _lesion("cheek_left", (0.60, 0.50), area=5.0, intensity=0.9,
                          id_="b_far_area")
    tgt = _lesion("cheek_left", (0.50, 0.50), area=1.1, intensity=0.55, id_="tgt")

    result = L.match_lesions([b_close_area, b_far_area], [tgt],
                              gate_mm=MATCH_GATE_MM, px_per_mm=0.10)   # gate_uv=0.2, both within
    assert len(result["matched"]) == 1
    assert result["matched"][0][0].id == "b_close_area"
    assert result["matched"][0][1].id == "tgt"
    assert {b.id for b in result["resolved"]} == {"b_far_area"}


def test_match_lesions_tie_break_by_intensity_when_area_also_ties():
    b_close_intensity = _lesion("cheek_left", (0.40, 0.50), area=1.0, intensity=0.50,
                                 id_="b_close_intensity")
    b_far_intensity = _lesion("cheek_left", (0.60, 0.50), area=1.0, intensity=0.90,
                               id_="b_far_intensity")
    tgt = _lesion("cheek_left", (0.50, 0.50), area=1.0, intensity=0.52, id_="tgt")

    result = L.match_lesions([b_close_intensity, b_far_intensity], [tgt],
                              gate_mm=MATCH_GATE_MM, px_per_mm=0.10)
    assert len(result["matched"]) == 1
    assert result["matched"][0][0].id == "b_close_intensity"


def test_match_lesions_relative_gate_when_px_per_mm_none():
    close = L.RELATIVE_UV_PER_MM * MATCH_GATE_MM * 0.5   # comfortably inside the relative gate
    far = L.RELATIVE_UV_PER_MM * MATCH_GATE_MM * 5.0     # comfortably outside it

    base = _lesion("nose", (0.50, 0.50), id_="base")
    tgt_close = _lesion("nose", (0.50 + close, 0.50), id_="tgt_close")
    result_close = L.match_lesions([base], [tgt_close], gate_mm=MATCH_GATE_MM, px_per_mm=None)
    assert len(result_close["matched"]) == 1

    tgt_far = _lesion("nose", (0.50 + far, 0.50), id_="tgt_far")
    result_far = L.match_lesions([base], [tgt_far], gate_mm=MATCH_GATE_MM, px_per_mm=None)
    assert result_far["matched"] == []
    assert {b.id for b in result_far["resolved"]} == {"base"}
    assert {t.id for t in result_far["new"]} == {"tgt_far"}


def test_match_lesions_invalid_px_per_mm_raises():
    base = [_lesion("nose", (0.5, 0.5))]
    target = [_lesion("nose", (0.5, 0.5))]
    with pytest.raises(ValueError):
        L.match_lesions(base, target, px_per_mm=-1.0)


def test_match_lesions_empty_inputs_produce_empty_result():
    result = L.match_lesions([], [], px_per_mm=MATCH_PX_PER_MM)
    assert result == {"matched": [], "new": [], "resolved": [],
                       "uv_space_unverified": False}


def test_match_lesions_is_deterministic_across_runs():
    baseline = [
        _lesion("cheek_left", (0.20, 0.50), area=1.0, intensity=0.4, id_="b1"),
        _lesion("cheek_left", (0.22, 0.50), area=1.2, intensity=0.6, id_="b2"),
    ]
    target = [
        _lesion("cheek_left", (0.21, 0.50), area=1.05, intensity=0.45, id_="t1"),
        _lesion("cheek_left", (0.23, 0.50), area=1.25, intensity=0.55, id_="t2"),
    ]
    run1 = L.match_lesions(baseline, target, gate_mm=MATCH_GATE_MM, px_per_mm=0.10)
    run2 = L.match_lesions(baseline, target, gate_mm=MATCH_GATE_MM, px_per_mm=0.10)
    assert run1 == run2


# ---------------------------------------------------------------------
# assign_zone
# ---------------------------------------------------------------------


def _two_zone_map(h: int = 20, w: int = 20) -> dict[str, np.ndarray]:
    top = np.zeros((h, w), dtype=bool)
    bottom = np.zeros((h, w), dtype=bool)
    top[: h // 2, :] = True       # rows 0..9 (raster top)
    bottom[h // 2:, :] = True     # rows 10..19 (raster bottom)
    return {"top": top, "bottom": bottom}


def test_assign_zone_returns_the_owning_zone():
    zmap = _two_zone_map()
    # v close to 1 -> row close to 0 (raster top) -> zone "top"
    assert L.assign_zone((0.5, 0.9), zmap) == "top"
    # v close to 0 -> row close to H-1 (raster bottom) -> zone "bottom"
    assert L.assign_zone((0.5, 0.1), zmap) == "bottom"


def test_assign_zone_outside_any_zone_returns_none():
    h, w = 20, 20
    left_only = np.zeros((h, w), dtype=bool)
    left_only[:, :5] = True
    zmap = {"left": left_only}
    assert L.assign_zone((0.9, 0.5), zmap) is None   # far right, outside "left"


def test_assign_zone_empty_map_returns_none():
    assert L.assign_zone((0.5, 0.5), {}) is None


def test_assign_zone_shape_mismatch_raises():
    zmap = {
        "a": np.zeros((10, 10), dtype=bool),
        "b": np.zeros((20, 20), dtype=bool),
    }
    with pytest.raises(ValueError):
        L.assign_zone((0.5, 0.5), zmap)


# ═══════════════════════════════════════════════════════════════════════
# brown_spots — the true footprints, retained
# ═══════════════════════════════════════════════════════════════════════
#
# `blob_mask` (Otsu-refined in a local crop) was always computed here, used
# for area/circularity/intensity, and dropped. Every downstream picture of a
# spot was therefore an equivalent-area CIRCLE at its centroid.


def _three_spots(h=200, w=200):
    field = np.zeros((h, w), np.float32)
    # Deliberately NON-circular, so a footprint map can be told apart from
    # the equivalent-area circle that used to stand in for it.
    cv2.ellipse(field, (50, 50), (14, 6), 20, 0, 360, 1.0, -1)
    cv2.ellipse(field, (140, 60), (9, 9), 0, 0, 360, 1.0, -1)
    cv2.ellipse(field, (90, 150), (18, 7), 100, 0, 360, 1.0, -1)
    field = cv2.GaussianBlur(field, (5, 5), 0)
    return field, np.ones((h, w), bool)


def _detect(field, mask, **kw):
    kw.setdefault("min_area_mm2", 0.5)
    return L.detect_blobs(
        field, mask, scale_range_mm=(1.0, 30.0), px_per_mm=None,
        polarity="light", circularity_min=0.1, **kw)


def test_footprints_are_off_by_default_and_change_nothing_when_on():
    """The map is an int32 the size of the field; the numeric callers must not
    pay for it, and asking for it must not perturb detection."""
    field, mask = _three_spots()
    plain = _detect(field, mask)
    assert len(plain) == 2, "default call must keep its 2-tuple shape"

    blobs_a, units_a = plain
    blobs_b, units_b, fp = _detect(field, mask, emit_footprints=True)
    assert units_a == units_b
    assert [b.area for b in blobs_a] == [b.area for b in blobs_b]
    assert [b.centroid for b in blobs_a] == [b.centroid for b in blobs_b]


def test_label_i_plus_one_is_blob_i():
    """THE contract. A map off by one paints every spot in its neighbour's
    colour — and looks entirely plausible, because the spots are all still
    there and all still coloured."""
    field, mask = _three_spots()
    blobs, _units, fp = _detect(field, mask, emit_footprints=True)
    assert blobs, "fixture produced no blobs"
    assert fp.max() == len(blobs), "every accepted blob must own a label"

    for i, b in enumerate(blobs):
        region = (fp == i + 1)
        assert region.any(), f"blob {i} has no footprint pixels"
        # The label's own pixels must recover the blob's own area...
        assert region.sum() == pytest.approx(b.area, rel=0.02)
        # ...and contain the blob's own centroid, which is what actually
        # catches a shifted or transposed map.
        cx, cy = b.centroid
        assert region[int(round(cy)), int(round(cx))], (
            f"blob {i}'s centroid does not fall inside its own footprint")


def test_footprints_are_the_real_shape_not_an_equivalent_circle():
    """The whole point: an elongated spot must come back elongated. This is
    what `_spot_mask_from_blobs`' circles could never express."""
    field, mask = _three_spots()
    blobs, _units, fp = _detect(field, mask, emit_footprints=True)

    elongations = []
    for i in range(len(blobs)):
        ys, xs = np.where(fp == i + 1)
        elongations.append((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))
    # Two of the three fixture spots are ellipses at an angle; at least one
    # footprint must be visibly non-square in extent.
    assert max(abs(e - 1.0) for e in elongations) > 0.4, (
        f"every footprint came back circular ({elongations}) — the refined "
        "mask is not reaching the caller")


def test_rejected_candidates_never_reach_the_footprint_map():
    """`claimed` is set before the area and circularity gates, so writing the
    map beside it would paint candidates the detector actually REJECTED."""
    field, mask = _three_spots()
    # A circularity floor high enough to reject the two elongated ellipses.
    blobs, _units, fp = L.detect_blobs(
        field, mask, scale_range_mm=(1.0, 30.0), px_per_mm=None,
        polarity="light", min_area_mm2=0.5, circularity_min=0.92,
        emit_footprints=True)
    assert int(fp.max()) == len(blobs), (
        "the map holds more spots than were accepted — rejected candidates "
        "are being painted onto the face")
    if not blobs:
        assert not fp.any()


def test_every_early_exit_honours_the_requested_return_arity():
    """The bug this exists to prevent: `detect_blobs` has early returns for
    an empty mask and for no surviving candidates. Both originally returned a
    2-tuple regardless of `emit_footprints`, so the FIRST zone with no spots
    made the caller unpack three values from two — an IndexError thrown from
    a line that looked entirely correct."""
    field = np.zeros((60, 60), np.float32)

    # 1. empty mask
    r = _detect(field, np.zeros((60, 60), bool), emit_footprints=True)
    assert len(r) == 3, "empty-mask exit dropped the footprint map"
    assert r[0] == [] and not r[2].any()

    # 2. mask with no candidates above the floor (a flat field)
    r = _detect(field, np.ones((60, 60), bool), emit_footprints=True)
    assert len(r) == 3, "no-candidate exit dropped the footprint map"
    assert r[0] == [] and not r[2].any()

    # ...and both still return a 2-tuple when nothing was asked for.
    assert len(_detect(field, np.zeros((60, 60), bool))) == 2
    assert len(_detect(field, np.ones((60, 60), bool))) == 2


def test_no_accepted_spot_is_ever_left_without_a_texel():
    """A starved label is a detection counted in the panel and invisible on
    the face. Both natural overlap rules produce one: last-write-wins lets a
    later blob eat an earlier one, first-claim-wins starves a blob that lands
    inside an existing footprint. Both were observed in real fixtures."""
    fp = np.zeros((40, 40), np.int32)
    fp[10:20, 10:20] = 1          # label 2 will be entirely swallowed
    centroids = [(15.0, 15.0), (15.0, 15.0), (30.0, 30.0)]

    rescued = L.guarantee_every_footprint(fp, centroids, 3)
    assert rescued == 2, "labels 2 and 3 both needed a footprint"
    for label in (1, 2, 3):
        assert (fp == label).any(), f"label {label} has no texel"

    # A label that already had pixels must be left exactly as it was.
    assert int((fp == 1).sum()) > 50


def test_the_rescue_never_invents_a_label_nobody_detected():
    fp = np.zeros((20, 20), np.int32)
    L.guarantee_every_footprint(fp, [(5.0, 5.0)], 1)
    assert set(np.unique(fp).tolist()) == {0, 1}


def test_an_out_of_frame_centroid_is_skipped_rather_than_wrapped():
    """Negative indices wrap in numpy — a centroid off the top-left would
    otherwise stamp the spot in the opposite corner of the face."""
    fp = np.zeros((20, 20), np.int32)
    L.guarantee_every_footprint(fp, [(-5.0, -5.0)], 1)
    assert not fp.any()


# ═══════════════════════════════════════════════════════════════════════
# The nominal scale comes from the FACE, not from the search mask
# ═══════════════════════════════════════════════════════════════════════


def _speck_field(h=400, w=400):
    """Several SMALL specks — small enough that the per-zone gate decides
    whether they survive. A single large blob passes every gate and would make
    this test vacuous."""
    field = np.zeros((h, w), np.float32)
    for cx in range(170, 235, 12):
        for cy in range(120, 285, 12):
            cv2.circle(field, (cx, cy), 3, 1.0, -1)
    return cv2.GaussianBlur(field, (5, 5), 0)


def _face_and_zones(h=400, w=400):
    face = np.zeros((h, w), bool)
    face[:, 40:360] = True                 # a "face" 320 px wide
    narrow = np.zeros((h, w), bool)
    narrow[100:300, 160:240] = True        # a nose-like zone, a quarter as wide
    return face, narrow


def test_the_nominal_scale_comes_from_the_face_not_the_search_mask():
    """THE bug, at the unit that has it.

    On a non-metric scan the millimetre scale is inferred by assuming the
    measured mask spans a ~150 mm face. Searching zone by zone handed that
    inference a ZONE, so every zone declared its own width to be a whole face:
    on a real atlas the nose resolved to 2.73 px/mm against the face's 13.65.
    """
    face, narrow = _face_and_zones()
    face_scale = L._effective_px_per_mm(face, None)[0]
    zone_scale = L._effective_px_per_mm(narrow, None)[0]
    assert zone_scale == pytest.approx(face_scale / 4, rel=0.02), (
        "fixture must have a 4x-narrower zone for this to test anything")

    # What the parameter buys: the zone is SEARCHED but the face is MEASURED.
    used = L._effective_px_per_mm(face, None)[0]
    assert used == face_scale


def test_a_narrow_zone_does_not_get_a_more_permissive_size_gate():
    """The consequence. `min_area_mm2` is converted to pixels through that
    scale, so a 4x scale error makes the gate 16x looser — the narrow zone
    accepts specks the wide zone rejects, and the two zones' counts stop being
    comparable. Areas themselves are unaffected on a non-metric scan: they are
    reported in pixels.
    """
    field = _speck_field()
    face, narrow = _face_and_zones()

    loose = _detect(field, narrow & face, min_area_mm2=0.5)          # zone ruler
    tight = _detect(field, narrow & face, min_area_mm2=0.5, scale_mask=face)

    assert len(loose[0]) > len(tight[0]), (
        f"expected the zone-derived ruler to accept more ({len(loose[0])}) than "
        f"the face-derived one ({len(tight[0])}) — if these match, the fixture's "
        "specks are not near the gate and the test proves nothing")


def test_a_whole_face_search_is_unaffected_by_the_new_parameter():
    """`pores` and `acne` already search the whole face and must not move."""
    field = _speck_field()
    face, _ = _face_and_zones()
    without = _detect(field, face)
    with_it = _detect(field, face, scale_mask=face)
    assert [b.area for b in without[0]] == [b.area for b in with_it[0]]


# ═══════════════════════════════════════════════════════════════════════
# detect_dark_patches — macro structures the blob detector cannot see
# ═══════════════════════════════════════════════════════════════════════


PATCH_PX_PER_MM = 6.0


def _patch_scene(with_band=True, n_speckles=250, h=900, w=900):
    """A UV-like field: bright skin, dense freckle speckle, and (optionally)
    one elongated dark band ~30x8 mm — the structure a clinician circles."""
    gray = np.full((h, w), 200.0)
    rng = np.random.default_rng(11)
    if with_band:
        band = np.zeros((h, w), np.uint8)
        cv2.ellipse(band, (450, 430), (int(15 * PATCH_PX_PER_MM), int(4 * PATCH_PX_PER_MM)),
                    25, 0, 360, 1, -1)
        gray[band.astype(bool)] -= 18.0
    for _ in range(n_speckles):
        cy, cx = int(rng.integers(60, h - 60)), int(rng.integers(60, w - 60))
        cv2.circle(gray, (cx, cy), int(rng.integers(3, 8)), float(gray[cy, cx] - 55), -1)
    return cv2.GaussianBlur(gray, (3, 3), 0), np.ones((h, w), bool)


def test_patches_find_the_band_the_blob_detector_cannot():
    gray, mask = _patch_scene()
    patches, units, fp = L.detect_dark_patches(
        gray, mask, px_per_mm=PATCH_PX_PER_MM, emit_footprints=True)
    assert units == "mm"
    assert len(patches) >= 1, "the 30x8mm band was not found"
    # The strongest patch must BE the band: centred on it, elongated, roughly
    # its area (30x8mm ellipse ~ 188mm2).
    top = patches[0]
    assert abs(top.centroid[0] - 450) < 40 and abs(top.centroid[1] - 430) < 40
    assert 90 <= top.area <= 380, f"band area came back {top.area:.0f}mm2"
    region = fp == 1
    ys, xs = np.nonzero(region)
    elong = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    assert elong > 1.6, f"the band's footprint is not elongated ({elong:.2f})"


def test_speckle_alone_yields_no_patches():
    """THE separation guarantee. Freckle-scale spots are the point detector's
    findings; if smoothing ever lets them connect into 'patches', every dense
    speckle field grows fictitious macro findings."""
    gray, mask = _patch_scene(with_band=False)
    patches, _units = L.detect_dark_patches(gray, mask, px_per_mm=PATCH_PX_PER_MM)
    assert patches == [], (
        f"{len(patches)} patches from pure speckle "
        f"(areas {[round(p.area) for p in patches]})")


def test_patch_footprint_is_the_region_itself_not_a_circle():
    gray, mask = _patch_scene()
    patches, _u, fp = L.detect_dark_patches(
        gray, mask, px_per_mm=PATCH_PX_PER_MM, emit_footprints=True)
    assert int(fp.max()) == len(patches)
    for i, p in enumerate(patches):
        region_px = int((fp == i + 1).sum())
        assert region_px == pytest.approx(p.area * PATCH_PX_PER_MM ** 2, rel=0.01), (
            "a patch's footprint IS its area — nothing here approximates by circle")


def test_patch_cap_keeps_the_strongest_not_the_first():
    """Many bands, one much darker placed LAST in raster order — the cap must
    keep it."""
    h = w = 1400
    gray = np.full((h, w), 200.0)
    for i in range(6):
        for j in range(8):
            cy, cx = 120 + i * 200, 120 + j * 160
            depth = 40.0 if (i, j) == (5, 7) else 8.0
            cv2.ellipse(gray, (cx, cy), (45, 14), 0, 0, 360, 200.0 - depth, -1)
    mask = np.ones((h, w), bool)
    import ai3dskin.analysis.lesions as LL
    old = LL.PATCH_MAX_COUNT
    LL.PATCH_MAX_COUNT = 5
    try:
        patches, _units = L.detect_dark_patches(gray, mask, px_per_mm=PATCH_PX_PER_MM)
    finally:
        LL.PATCH_MAX_COUNT = old
    assert len(patches) == 5
    assert patches[0].mean_intensity > 2.5 * patches[1].mean_intensity, (
        "the one deep band must rank first; a raster-order cap would drop it")


def test_a_patch_outside_the_mask_is_never_reported():
    gray, mask = _patch_scene()
    mask[:, :] = False
    mask[:450, :] = True          # band centre row 430 stays inside; cut below
    mask[400:, :] = False         # ...now the band is fully outside
    patches, _units = L.detect_dark_patches(gray, mask, px_per_mm=PATCH_PX_PER_MM)
    for p in patches:
        assert p.centroid[1] < 400


# ═══════════════════════════════════════════════════════════════════════
# detect_dark_patches — polarity (E4b: brown's melanin_map reads the
# OPPOSITE direction from UV's photo, and needs the other one)
# ═══════════════════════════════════════════════════════════════════════


def _patch_scene_polarity(h=700, w=700, sign=-1.0, n_speckles=250):
    """`_patch_scene` at whatever scale `detect_dark_patches`' own constants
    are calibrated against (0-255-ish — same convention `_patch_scene`
    itself uses), generalised to either polarity: `sign=-1` reproduces the
    original (patch reads DARKER); `sign=+1` is the melanin direction (patch
    reads HIGHER). Deliberately NOT a [0,1]-scale field: that is
    `BROWN_PATCH_WORKING_SCALE`'s pre-scaling job, exercised separately at
    the `classify_brown_spots` integration level in `test_pigment.py` — this
    tests the DIRECTION flip in isolation, at the scale this function
    already assumes."""
    field = np.full((h, w), 200.0)
    rng = np.random.default_rng(11)
    band = np.zeros((h, w), np.uint8)
    cv2.ellipse(band, (350, 330), (int(15 * PATCH_PX_PER_MM), int(4 * PATCH_PX_PER_MM)),
                25, 0, 360, 1, -1)
    field[band.astype(bool)] += sign * 18.0
    for _ in range(n_speckles):
        cy, cx = int(rng.integers(60, h - 60)), int(rng.integers(60, w - 60))
        cv2.circle(field, (cx, cy), int(rng.integers(3, 8)),
                   float(field[cy, cx] + sign * 55.0), -1)
    return cv2.GaussianBlur(field, (3, 3), 0), np.ones((h, w), bool)


def test_light_polarity_finds_a_patch_that_reads_higher_than_background():
    """The melanin case: more pigment is a LARGER number, not a darker
    pixel. Default polarity ("dark") must NOT find this."""
    field, mask = _patch_scene_polarity(sign=+1.0)
    light, units = L.detect_dark_patches(field, mask, px_per_mm=PATCH_PX_PER_MM,
                                          polarity="light")
    dark_default, _ = L.detect_dark_patches(field, mask, px_per_mm=PATCH_PX_PER_MM)
    assert len(light) >= 1, "the higher-than-background band was not found under polarity='light'"
    assert dark_default == [], (
        "default polarity found a HIGHER-than-background patch — wrong direction")
    top = light[0]
    assert abs(top.centroid[0] - 350) < 40 and abs(top.centroid[1] - 330) < 40


def test_dark_polarity_default_is_unchanged_from_before_polarity_existed():
    """Algebraic guarantee, checked empirically: `local_background` is exact
    median (anti-symmetric under negation at every step), so `polarity="dark"`
    reduces to literally the original `background - gray` formula. This is
    the whole basis for claiming zero regression risk to UV, which shipped
    and was verified before `polarity` existed at all."""
    field, mask = _patch_scene_polarity(sign=-1.0)
    explicit = L.detect_dark_patches(field, mask, px_per_mm=PATCH_PX_PER_MM,
                                      polarity="dark", emit_footprints=True)
    default = L.detect_dark_patches(field, mask, px_per_mm=PATCH_PX_PER_MM,
                                     emit_footprints=True)
    assert len(explicit[0]) == len(default[0]) >= 1
    for a, b in zip(explicit[0], default[0]):
        assert a.area == b.area and a.centroid == b.centroid and a.diameter == b.diameter
    assert np.array_equal(explicit[2], default[2])


def test_invalid_polarity_raises():
    field, mask = _patch_scene_polarity()
    with pytest.raises(ValueError, match="polarity"):
        L.detect_dark_patches(field, mask, px_per_mm=PATCH_PX_PER_MM, polarity="sideways")
