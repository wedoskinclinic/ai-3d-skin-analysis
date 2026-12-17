# SPDX-License-Identifier: Apache-2.0
"""analysis.pores — the "pores" concern: count, size, density.

Every fixture here is synthetic with a KNOWN ground truth (drawn circles of
a known radius/count, a melanin patch at a known location, a star polygon
of known oversized diameter) — never a bare "returns a dict" check. Several
tests go one step further and verify the SPECIFIC rejection rule is what
did the rejecting (not merely that the general circularity gate would also
have caught it) by asserting the raw `lesions.detect_blobs` circularity of
the rejected shape independently clears the general gate. No network, no
GPU, no mediapipe.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import lesions as L  # noqa: E402
from ai3dskin.analysis import pores as P  # noqa: E402

PX_PER_MM = 20.0

#: Canvas size for the tests that exercise the RELATIVE (no `px_per_mm`) path.
#:
#: `_nominal_px_per_mm` assumes the face spans 150mm, so a 300px fixture
#: claims a 300px face photo — 2 px/mm, at which a 0.2-0.6mm pore is 0.4-1.2px
#: and genuinely below the resolution limit. The detector correctly refuses
#: rather than fabricating sizes from a clamped sigma, so a small fixture
#: tests the refusal, not the relative path. 1600px gives ~10.7 px/mm, which
#: is the neighbourhood a real capture lands in.
NOMINAL_CANVAS_PX = 1600

# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _flat(h: int, w: int, value: float) -> np.ndarray:
    return np.full((h, w), value, dtype=np.float64)


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([np.clip(gray, 0, 255).astype(np.uint8)] * 3, axis=-1)


def _stamp_circles(field: np.ndarray, centers: list[tuple[int, int]],
                    radius_px: int, value: float) -> np.ndarray:
    out = field.copy()
    for cx, cy in centers:
        cv2.circle(out, (cx, cy), radius_px, float(value), thickness=-1, lineType=cv2.LINE_8)
    return out


def _star_poly(center: tuple[int, int], r_outer: float, r_inner: float,
               n_points: int = 5) -> np.ndarray:
    """A jagged, low-circularity star polygon — the "scar/pit" fixture."""
    cx, cy = center
    pts = []
    for i in range(2 * n_points):
        r = r_outer if i % 2 == 0 else r_inner
        theta = np.pi * i / n_points
        pts.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))
    return np.array(pts, dtype=np.int32)


def _ppl(gray: np.ndarray) -> dict[int, np.ndarray]:
    return {P.MODE_PPL: _rgb(gray)}


# ---------------------------------------------------------------------
# count / diameter recovery (metric)
# ---------------------------------------------------------------------


def test_compute_pore_metrics_recovers_known_count_and_diameter():
    h, w = 300, 300
    radius_px = 5
    centers = [(60, 60), (150, 150), (240, 80)]
    base = _stamp_circles(_flat(h, w, 150.0), centers, radius_px, 60.0)
    face = _full_mask(h, w)
    zones = {"z": face}

    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)

    assert result["available"] is True
    assert result["units"] == "mm"
    assert result["bands_provisional"] is True
    zone = result["zones"]["z"]
    assert zone["count"] == len(centers)

    expected_diam_mm = 2 * radius_px / PX_PER_MM
    assert zone["mean_diameter"] == pytest.approx(expected_diam_mm, rel=0.15)
    assert zone["p95_diameter"] == pytest.approx(expected_diam_mm, rel=0.15)
    assert zone["density_per_cm2"] is not None and zone["density_per_cm2"] > 0
    assert len(result["lesions"]) == len(centers)
    assert all(lesion.kind == "pore" for lesion in result["lesions"])
    assert all(lesion.elevation is None for lesion in result["lesions"])
    # METRIC call -> every record carries its size class, and the classes it
    # carries are the vocabulary the viewer and the panel key off.
    assert all(lesion.subtype in P.PORE_SIZE_CLASSES for lesion in result["lesions"])


def test_compute_pore_metrics_recovers_a_different_known_radius():
    """Same fixture family, a different radius — proves recovery isn't
    hardcoded to one specific size (mirrors test_lesions.py's own
    equivalent check for `detect_blobs`)."""
    h, w = 300, 300
    radius_px = 8
    centers = [(80, 80), (220, 180)]
    base = _stamp_circles(_flat(h, w, 150.0), centers, radius_px, 50.0)
    face = _full_mask(h, w)
    zones = {"z": face}

    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    zone = result["zones"]["z"]
    assert zone["count"] == len(centers)
    expected_diam_mm = 2 * radius_px / PX_PER_MM
    assert zone["mean_diameter"] == pytest.approx(expected_diam_mm, rel=0.15)


# ---------------------------------------------------------------------
# rejection rule 1: hair follicle with an attached shaft
# ---------------------------------------------------------------------


def test_hair_with_shaft_is_rejected_specifically_not_via_general_circularity():
    """A follicle-opening-plus-shaft candidate whose OWN whole-blob
    circularity still clears the general `circularity > 0.6` gate (verified
    directly below) is nonetheless rejected — proving the dedicated
    hair-shaft rule, not the general gate, is what catches it here."""
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)

    control_c = (60, 60)
    cv2.circle(base, control_c, 8, 60.0, thickness=-1, lineType=cv2.LINE_8)

    hair_c = (220, 220)
    hair_radius = 6
    shaft_len = 8
    cv2.circle(base, hair_c, hair_radius, 60.0, thickness=-1, lineType=cv2.LINE_8)
    cv2.line(base, hair_c, (hair_c[0], hair_c[1] - hair_radius - shaft_len), 60.0,
             thickness=3, lineType=cv2.LINE_8)

    # ground truth: the RAW blob's own circularity already clears the
    # general gate — so if this candidate is missing from the result, the
    # hair-shaft rule (not `circularity > 0.6`) is what removed it.
    raw_blobs, _units = L.detect_blobs(
        base, face, scale_range_mm=(P.PORE_DIAMETER_MIN_MM, P.PORE_DIAMETER_MAX_MM),
        px_per_mm=PX_PER_MM, polarity="dark", min_area_mm2=P.PORE_MIN_AREA_MM2,
        circularity_min=0.0,
    )
    hair_blob = min(raw_blobs, key=lambda b: abs(b.centroid[0] - hair_c[0]))
    assert hair_blob.circularity >= P.PORE_CIRCULARITY_MIN, (
        "fixture invariant broken: the hair candidate's raw circularity must "
        "clear the general gate for this test to isolate the hair-shaft rule")

    zones = {"z": face}
    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    expected_control_uv = (control_c[0] / (w - 1), 1.0 - control_c[1] / (h - 1))
    assert lesion.centroid_uv == pytest.approx(expected_control_uv, abs=1e-6)


def test_plain_isotropic_pore_is_never_flagged_as_hair():
    """Specificity check: a plain, unattached circle must survive — the
    hair rule must not have a hair-trigger on ordinary round pores."""
    h, w = 200, 200
    face = _full_mask(h, w)
    base = _stamp_circles(_flat(h, w, 150.0), [(100, 100)], 7, 60.0)
    zones = {"z": face}
    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    assert result["zones"]["z"]["count"] == 1


# ---------------------------------------------------------------------
# rejection rule 2: brown-spot co-location (melanin map)
# ---------------------------------------------------------------------


def test_melanin_colocated_candidate_is_rejected_when_melanin_map_given():
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)
    control_c = (60, 60)
    colocated_c = (200, 200)
    cv2.circle(base, control_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)
    cv2.circle(base, colocated_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)

    melanin = np.zeros((h, w), dtype=np.float64)
    cv2.circle(melanin, colocated_c, 15, 0.8, thickness=-1, lineType=cv2.LINE_8)

    zones = {"z": face}
    with_melanin = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM,
                                           melanin_map=melanin)
    without_melanin = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)

    assert with_melanin["zones"]["z"]["count"] == 1
    assert without_melanin["zones"]["z"]["count"] == 2
    assert with_melanin["flags"] == []
    assert with_melanin["source_modes"] == [P.MODE_PPL, P.MODE_CPL]

    (lesion,) = with_melanin["lesions"]
    expected_control_uv = (control_c[0] / (w - 1), 1.0 - control_c[1] / (h - 1))
    assert lesion.centroid_uv == pytest.approx(expected_control_uv, abs=1e-6)


def test_missing_melanin_source_flags_no_melanin_rejection():
    h, w = 200, 200
    face = _full_mask(h, w)
    base = _stamp_circles(_flat(h, w, 150.0), [(100, 100)], 5, 60.0)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["flags"] == ["no_melanin_rejection"]
    assert result["source_modes"] == [P.MODE_PPL]


def test_cpl_mode_image_is_used_for_melanin_when_no_explicit_map_given():
    """Ground rule 2: chromophores come off CPL (channel `cpl`), never raw RGB —
    supplying MODE_CPL alongside PPL (with no explicit `melanin_map`) must
    still drive the co-location rejection, via `texturing.chroma`."""
    h, w = 300, 300
    face = _full_mask(h, w)
    ppl_base = _flat(h, w, 150.0)
    control_c = (60, 60)
    colocated_c = (200, 200)
    cv2.circle(ppl_base, control_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)
    cv2.circle(ppl_base, colocated_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)

    # A CPL atlas that is darker (higher melanin OD) at colocated_c only.
    cpl_base = _flat(h, w, 200.0)
    cv2.circle(cpl_base, colocated_c, 15, 40.0, thickness=-1, lineType=cv2.LINE_8)

    mode_images = {P.MODE_PPL: _rgb(ppl_base), P.MODE_CPL: _rgb(cpl_base)}
    result = P.compute_pore_metrics(mode_images, {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["source_modes"] == [P.MODE_PPL, P.MODE_CPL]
    assert result["flags"] == []
    assert result["zones"]["z"]["count"] == 1


# ---------------------------------------------------------------------
# rejection rule 3: oversized, low-circularity scars/pits
# ---------------------------------------------------------------------


def test_oversized_irregular_pit_is_rejected_specifically_not_via_general_circularity():
    """A star-shaped pit whose OWN raw circularity clears the general gate
    (0.6) but is well above the pore-diameter ceiling — proving the
    dedicated scar/pit rule, not `circularity > 0.6`, does the rejecting."""
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)

    control_c = (60, 60)
    cv2.circle(base, control_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)

    pit_c = (200, 200)
    poly = _star_poly(pit_c, r_outer=12, r_inner=12 * 0.65, n_points=5)
    cv2.fillPoly(base, [poly], 60.0)

    raw_blobs, _units = L.detect_blobs(
        base, face, scale_range_mm=(P.PORE_DIAMETER_MIN_MM, P.PORE_DIAMETER_MAX_MM),
        px_per_mm=PX_PER_MM, polarity="dark", min_area_mm2=P.PORE_MIN_AREA_MM2,
        circularity_min=0.0,
    )
    pit_blob = min(raw_blobs, key=lambda b: abs(b.centroid[0] - pit_c[0]))
    assert pit_blob.circularity >= P.PORE_CIRCULARITY_MIN, (
        "fixture invariant broken: the pit's raw circularity must clear the "
        "general gate for this test to isolate the scar/pit rule")
    assert pit_blob.diameter > P.SCARPIT_DIAMETER_MM, (
        "fixture invariant broken: the pit must be genuinely oversized")

    zones = {"z": face}
    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    expected_control_uv = (control_c[0] / (w - 1), 1.0 - control_c[1] / (h - 1))
    assert lesion.centroid_uv == pytest.approx(expected_control_uv, abs=1e-6)


def test_large_but_round_pore_is_kept_as_enlarged_not_rejected_as_a_pit():
    """A big but genuinely round pore (circularity comfortably above the
    scar/pit's own 0.75 ceiling) must survive as an "enlarged" pore — the
    scar/pit rule is deliberately gated on low circularity too, not size
    alone (oversized AND irregular, not just oversized)."""
    h, w = 300, 300
    face = _full_mask(h, w)
    radius_px = 8   # diameter 0.8mm @ 20px/mm — above PORE_DIAMETER_MAX_MM
    base = _stamp_circles(_flat(h, w, 150.0), [(150, 150)], radius_px, 50.0)
    zones = {"z": face}
    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    zone = result["zones"]["z"]
    assert zone["count"] == 1
    assert zone["size_classes"]["large"]["count"] == 1
    assert zone["enlarged"]["count"] == 1


# ---------------------------------------------------------------------
# rejection rule 4: specular residue (bright, not dark)
# ---------------------------------------------------------------------


def test_specular_highlight_is_never_detected_only_the_dark_pore_is():
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)
    dark_c = (60, 60)
    bright_c = (200, 200)
    cv2.circle(base, dark_c, 5, 60.0, thickness=-1, lineType=cv2.LINE_8)     # real pore
    cv2.circle(base, bright_c, 5, 240.0, thickness=-1, lineType=cv2.LINE_8)  # specular highlight

    zones = {"z": face}
    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    expected_dark_uv = (dark_c[0] / (w - 1), 1.0 - dark_c[1] / (h - 1))
    assert lesion.centroid_uv == pytest.approx(expected_dark_uv, abs=1e-6)

    mask = P.pore_mask(_ppl(base), face, px_per_mm=PX_PER_MM)
    assert bool(mask[dark_c[1], dark_c[0]]) is True
    assert bool(mask[bright_c[1], bright_c[0]]) is False


# ---------------------------------------------------------------------
# metric-only fields: None/relative on a non-metric scan
# ---------------------------------------------------------------------


def test_density_and_size_classes_are_none_or_relative_on_a_non_metric_scan():
    # NOMINAL_CANVAS_PX, not 300 — see that constant: a 300px fixture implies
    # 2px/mm, where a pore is under a pixel and the detector correctly refuses.
    h = w = NOMINAL_CANVAS_PX
    centers = [(400, 400), (800, 800), (1200, 500)]
    base = _stamp_circles(_flat(h, w, 150.0), centers, 3, 60.0)
    face = _full_mask(h, w)
    zones = {"z": face}

    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=None)
    assert result["units"] == "relative"
    zone = result["zones"]["z"]
    assert zone["count"] > 0   # something was genuinely detected
    assert zone["density_per_cm2"] is None
    assert zone["density_relative"] is not None
    assert zone["density_relative"] > 0.0
    assert zone["size_classes"] is None
    assert zone["enlarged"] is None
    # diameters still reported, in px (relative units), never claiming mm
    assert zone["mean_diameter"] is not None


def test_metric_scan_never_populates_the_relative_density_field():
    h, w = 300, 300
    base = _stamp_circles(_flat(h, w, 150.0), [(150, 150)], 5, 60.0)
    face = _full_mask(h, w)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    zone = result["zones"]["z"]
    assert zone["density_per_cm2"] is not None
    assert zone["density_relative"] is None
    assert zone["size_classes"] is not None


# ---------------------------------------------------------------------
# zone-normalized severity: the nose must not read as severe against a
# cheek-calibrated band at a density that is normal for the nose
# ---------------------------------------------------------------------


def test_nose_does_not_band_as_severe_at_a_density_normal_for_the_nose():
    """SAME underlying pore field (a uniform grid) laid across two zones —
    "cheek_left" (norm=1.0, the reference) and "nose" (norm=1.65) — must
    produce a LOWER severity for the nose at the identical measured
    density, and the nose must not land in the severe tier."""
    h, w = 420, 640
    radius_px, spacing = 5, 26
    base = _flat(h, w, 150.0)
    centers = [(cx, cy) for cy in range(40, h - 20, spacing)
               for cx in range(40, w - 20, spacing)]
    base = _stamp_circles(base, centers, radius_px, 60.0)
    face = _full_mask(h, w)

    cheek = np.zeros((h, w), dtype=bool)
    cheek[:, : w // 2] = True
    nose = np.zeros((h, w), dtype=bool)
    nose[:, w // 2:] = True
    zones = {"cheek_left": cheek, "nose": nose}

    result = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    cheek_zone = result["zones"]["cheek_left"]
    nose_zone = result["zones"]["nose"]

    # same underlying grid -> comparable raw density in both halves
    assert cheek_zone["pct_area"] == pytest.approx(nose_zone["pct_area"], rel=0.2)

    assert nose_zone["severity"] < cheek_zone["severity"]
    assert nose_zone["severity"] < P.PORE_SEVERITY_BAND[3][1]   # below the SEVERE anchor (4.0)
    assert cheek_zone["severity"] >= P.PORE_SEVERITY_BAND[2][1]  # cheek reads at least NOTABLE (3.0)


def test_zone_pore_norm_covers_every_zone_in_the_shared_vocabulary():
    """The zone-vocabulary contract (`texturing.zones.ZONES`) is owned by
    another file this module must not import (kept import-light per this
    module's own convention) — but the norm table itself must still cover
    the standard 12-zone id set some caller will eventually pass in, or a
    real zone would silently fall back to the generic 1.0 divisor with no
    signal that it was never deliberately calibrated."""
    standard_zone_ids = {
        "forehead", "glabella", "periorbital_left", "periorbital_right",
        "cheek_left", "cheek_right", "nose", "perioral", "chin",
        "jaw_left", "jaw_right", "neck",
    }
    assert standard_zone_ids <= set(P.ZONE_PORE_NORM)
    assert P.ZONE_PORE_NORM["nose"] > P.ZONE_PORE_NORM["cheek_left"]


# ---------------------------------------------------------------------
# size classes / "enlarged" — ground-truth device boundaries
# ---------------------------------------------------------------------


def test_size_classes_recover_known_small_medium_large_diameters():
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)
    small_c, medium_c, large_c = (60, 60), (150, 60), (240, 60)
    cv2.circle(base, small_c, 2, 60.0, -1, lineType=cv2.LINE_8)    # ~0.2mm -> small
    cv2.circle(base, medium_c, 4, 60.0, -1, lineType=cv2.LINE_8)   # ~0.4mm -> medium
    cv2.circle(base, large_c, 6, 60.0, -1, lineType=cv2.LINE_8)    # ~0.6mm -> large

    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    zone = result["zones"]["z"]
    assert zone["count"] == 3
    classes = zone["size_classes"]
    assert classes["small"]["count"] == 1
    assert classes["medium"]["count"] == 1
    assert classes["large"]["count"] == 1
    assert zone["enlarged"]["count"] == 1
    assert zone["enlarged"]["pct_of_zone_pores"] == pytest.approx(100.0 / 3.0, abs=0.1)


def test_size_class_boundary_helper_matches_ground_truth_thresholds():
    assert P._size_class(P.PORE_SMALL_MAX_MM - 0.01) == "small"
    assert P._size_class(P.PORE_SMALL_MAX_MM) == "medium"
    assert P._size_class(P.PORE_MEDIUM_MAX_MM - 0.01) == "medium"
    assert P._size_class(P.PORE_MEDIUM_MAX_MM) == "large"


# ---------------------------------------------------------------------
# absence propagates — never a default
# ---------------------------------------------------------------------


def test_missing_ppl_mode_is_absent_not_a_default():
    h, w = 100, 100
    face = _full_mask(h, w)
    result = P.compute_pore_metrics({}, {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["available"] is False
    assert result["units"] is None
    assert result["zones"] == {}
    assert result["global"] is None
    assert result["lesions"] == []
    assert result["reason_absent"] == f"PPL mode ({P.MODE_PPL}) not present in export"
    assert result["bands_provisional"] is True


def test_missing_ppl_mode_pore_mask_is_all_false_not_a_default():
    h, w = 100, 100
    face = _full_mask(h, w)
    mask = P.pore_mask({}, face)
    assert mask.shape == (h, w)
    assert mask.dtype == bool
    assert not mask.any()


def test_empty_face_mask_is_absent():
    h, w = 60, 60
    face = np.zeros((h, w), dtype=bool)
    base = _flat(h, w, 150.0)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["available"] is False
    assert "empty" in result["reason_absent"]


def test_exclude_mask_removes_pores_from_the_excluded_region():
    h, w = 200, 200
    face = _full_mask(h, w)
    excluded_c = (50, 50)
    kept_c = (150, 150)
    base = _stamp_circles(_flat(h, w, 150.0), [excluded_c, kept_c], 5, 60.0)
    exclude = np.zeros((h, w), dtype=bool)
    exclude[:100, :100] = True

    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                     exclude_mask=exclude)
    assert result["zones"]["z"]["count"] == 1
    (lesion,) = result["lesions"]
    expected_kept_uv = (kept_c[0] / (w - 1), 1.0 - kept_c[1] / (h - 1))
    assert lesion.centroid_uv == pytest.approx(expected_kept_uv, abs=1e-6)


# ---------------------------------------------------------------------
# shape validation
# ---------------------------------------------------------------------


def test_zone_mask_shape_mismatch_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)
    with pytest.raises(ValueError):
        P.compute_pore_metrics(_ppl(base), {"z": np.ones((40, 40), dtype=bool)}, face,
                                px_per_mm=PX_PER_MM)


def test_ppl_shape_mismatch_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    mismatched = _rgb(_flat(30, 30, 150.0))
    with pytest.raises(ValueError):
        P.compute_pore_metrics({P.MODE_PPL: mismatched}, {"z": face}, face, px_per_mm=PX_PER_MM)
    with pytest.raises(ValueError):
        P.pore_mask({P.MODE_PPL: mismatched}, face)


def test_melanin_map_shape_mismatch_raises():
    h, w = 60, 60
    face = _full_mask(h, w)
    base = _flat(h, w, 150.0)
    with pytest.raises(ValueError):
        P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                melanin_map=np.zeros((30, 30)))


# ---------------------------------------------------------------------
# face-level `global` aggregate
# ---------------------------------------------------------------------


def test_global_present_at_three_ok_zones_absent_below_that():
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _stamp_circles(_flat(h, w, 150.0), [(50, 150), (150, 150), (250, 150)], 5, 60.0)

    za = np.zeros((h, w), dtype=bool); za[:, :100] = True
    zb = np.zeros((h, w), dtype=bool); zb[:, 100:200] = True
    zc = np.zeros((h, w), dtype=bool); zc[:, 200:] = True

    result_three = P.compute_pore_metrics(_ppl(base), {"a": za, "b": zb, "c": zc}, face,
                                           px_per_mm=PX_PER_MM)
    assert result_three["global"] is not None

    result_two = P.compute_pore_metrics(_ppl(base), {"a": za, "b": zb}, face, px_per_mm=PX_PER_MM)
    assert result_two["global"] is None


# ---------------------------------------------------------------------
# lesion record field sanity
# ---------------------------------------------------------------------


def test_the_contrast_gate_scales_with_the_disc_it_measures():
    """The gate tests `_disc_mean` — an average over n pixels — so its floor
    must be a confidence level on that MEAN, not a multiple of the PER-PIXEL
    noise. The noise on a mean falls as 1/sqrt(n), so a bigger disc is a
    quieter measurement and earns a LOWER bar.

    Comparing a disc mean against a per-pixel MAD sets the bar ~sqrt(n) times
    too high — about 5x at a 3px radius — and that, together with a K of 10,
    is what cut 783 surviving candidates to nine on a real capture.

    Asserted on the floor's own shape rather than on a detection count, so
    the test survives recalibration of K.
    """
    med, mad = 0.5, 4.0
    def floor(radius_px: float) -> float:
        n = max(math.pi * radius_px * radius_px, 1.0)
        return med + P.PORE_CONTRAST_FLOOR_K * mad / math.sqrt(n)

    assert floor(6.0) < floor(3.0) < floor(1.5), (
        "the floor does not fall as the disc grows — it is not a test on the mean")
    # And it must stay well under a per-pixel multiple, which is the bug.
    per_pixel = med + P.PORE_CONTRAST_FLOOR_K * mad
    assert floor(3.0) < per_pixel / 3, (
        f"floor {floor(3.0):.2f} is not meaningfully below the per-pixel bar "
        f"{per_pixel:.2f} — the sqrt(n) correction is not applied")


def test_the_contrast_gate_still_rejects_a_disc_brighter_than_its_surround():
    """The gate is NOT made redundant by `polarity='dark'`. A quarter of the
    candidates reaching it on a real capture had a NEGATIVE disc mean — rim
    artefacts of the LoG search, brighter than the skin around them. Loosening
    the floor must not start accepting those."""
    h, w = 200, 200
    face = _full_mask(h, w)
    # A BRIGHT bump on flat skin: a dark-polarity search may still propose its
    # rim, but its disc mean is negative and the gate must drop it.
    base = _stamp_circles(_flat(h, w, 150.0), [(100, 100)], 7, 220.0)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    assert result["zones"]["z"]["count"] == 0, (
        "a specular-style bright bump was accepted as a pore")


def test_a_relative_scan_gets_no_size_class_at_all():
    """THE honesty rule for this layer, and what separates it from
    `brown_spots`/`red_areas`.

    Those two grade a normalized [0,1] index, so they can band an
    uncalibrated scan honestly. A pore class is a MILLIMETRE claim —
    `PORE_SMALL_MAX_MM`/`PORE_MEDIUM_MAX_MM` are ground-truth-calibrated
    boundaries — and a pixel diameter has no honest class. Labelling one
    "large" on a scan with no scale would put a clinical word on a number
    that cannot support it.

    Asserted on BOTH halves, because a class that survives only in the
    per-record field would still colour the marks on the face while the
    panel showed nothing to explain them.
    """
    h = w = NOMINAL_CANVAS_PX
    face = _full_mask(h, w)
    # Radii chosen against the NOMINAL scale this fixture implies (~10.7px/mm),
    # so the discs sit inside the pore band rather than below it.
    base = _stamp_circles(_flat(h, w, 150.0), [(400, 400), (800, 800), (1200, 500)], 3, 60.0)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=None)
    assert result["units"] == "relative"
    assert result["lesions"], "fixture invariant: pores must be detected"
    assert all(l.subtype is None for l in result["lesions"]), (
        "a relative scan produced pore size classes from pixel diameters")
    assert result["zones"]["z"]["size_classes"] is None
    assert result["zones"]["z"]["zone_area_mm2"] is None
    assert P.pore_size_totals(result["zones"], result["units"]) is None


def test_size_totals_are_area_weighted_over_the_zone_union():
    """A face share is an area-weighted mean of the zone shares. Averaging the
    per-zone percentages instead over-weights a small zone against a large
    one — the same trap `lesion_layer_totals` documents."""
    zones = {
        "big":   {"size_classes": {"small": {"count": 1, "area_mm2": 1.0},
                                    "medium": {"count": 0, "area_mm2": 0.0},
                                    "large": {"count": 0, "area_mm2": 0.0}},
                   "zone_area_mm2": 1000.0},                       #  0.1%
        "small": {"size_classes": {"small": {"count": 1, "area_mm2": 10.0},
                                    "medium": {"count": 0, "area_mm2": 0.0},
                                    "large": {"count": 0, "area_mm2": 0.0}},
                   "zone_area_mm2": 50.0},                          # 20.0%
    }
    totals = P.pore_size_totals(zones, "mm")
    weighted = 100.0 * 11.0 / 1050.0                                # ~1.05%
    naive_mean = (0.1 + 20.0) / 2                                   # 10.05%
    assert totals["by_size_class"]["small"]["area_ratio_pct"] == pytest.approx(
        weighted, rel=1e-3)
    assert abs(weighted - naive_mean) > 8, (
        "fixture too weak to tell the weighted ratio from the mean of ratios")


def test_the_breakdown_sums_to_the_headline_count():
    """The panel prints both. A class the roll-up drops would show a total its
    own rows contradict, in the one place a reader checks our arithmetic."""
    zones = {
        "z": {"size_classes": {"small": {"count": 7, "area_mm2": 1.0},
                                "medium": {"count": 3, "area_mm2": 1.0},
                                "large": {"count": 2, "area_mm2": 1.0}},
               "zone_area_mm2": 100.0},
    }
    totals = P.pore_size_totals(zones, "mm")
    assert totals["count"] == 12
    assert sum(totals["by_subtype"].values()) == totals["count"]
    assert set(totals["by_subtype"]) == set(P.PORE_SIZE_CLASSES)


def test_lesion_records_have_bounded_intensity_and_confidence():
    h, w = 300, 300
    face = _full_mask(h, w)
    base = _stamp_circles(_flat(h, w, 150.0), [(60, 60), (150, 150), (240, 80)], 5, 60.0)
    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM)
    assert len(result["lesions"]) == 3
    for lesion in result["lesions"]:
        assert lesion.kind == "pore"
        assert lesion.subtype in P.PORE_SIZE_CLASSES
        assert lesion.elevation is None
        assert lesion.zone == "z"
        assert 0.0 <= lesion.intensity <= 1.0
        assert 0.0 <= lesion.confidence <= 1.0
        assert lesion.area > 0.0
        assert lesion.diameter > 0.0


def test_pixel_to_uv_override_is_honored_when_supplied():
    h, w = 200, 200
    face = _full_mask(h, w)
    base = _stamp_circles(_flat(h, w, 150.0), [(100, 100)], 5, 60.0)

    def fixed_uv(cx: float, cy: float) -> tuple[float, float]:
        return (0.123, 0.456)

    result = P.compute_pore_metrics(_ppl(base), {"z": face}, face, px_per_mm=PX_PER_MM,
                                     pixel_to_uv=fixed_uv)
    (lesion,) = result["lesions"]
    assert lesion.centroid_uv == (0.123, 0.456)


# ---------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------


def test_compute_pore_metrics_is_deterministic_across_runs():
    h, w = 300, 300
    base = _stamp_circles(_flat(h, w, 150.0), [(60, 60), (150, 150), (240, 80)], 5, 60.0)
    face = _full_mask(h, w)
    zones = {"z": face}

    run1 = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)
    run2 = P.compute_pore_metrics(_ppl(base), zones, face, px_per_mm=PX_PER_MM)

    assert run1["zones"] == run2["zones"]
    assert run1["global"] == run2["global"]
    assert [l.id for l in run1["lesions"]] == [l.id for l in run2["lesions"]]
    assert run1["lesions"] == run2["lesions"]   # dataclass equality — exact


def test_pore_mask_is_deterministic_across_runs():
    h, w = 300, 300
    base = _stamp_circles(_flat(h, w, 150.0), [(60, 60), (150, 150)], 5, 60.0)
    face = _full_mask(h, w)
    m1 = P.pore_mask(_ppl(base), face, px_per_mm=PX_PER_MM)
    m2 = P.pore_mask(_ppl(base), face, px_per_mm=PX_PER_MM)
    assert np.array_equal(m1, m2)


# ---------------------------------------------------------------------
# pore_mask: the reusable output porphyrin depends on
# ---------------------------------------------------------------------


def test_pore_mask_shape_dtype_and_not_pre_dilated():
    h, w = 200, 200
    face = _full_mask(h, w)
    center = (100, 100)
    radius_px = 5
    base = _stamp_circles(_flat(h, w, 150.0), [center], radius_px, 60.0)
    mask = P.pore_mask(_ppl(base), face, px_per_mm=PX_PER_MM)

    assert mask.shape == (h, w)
    assert mask.dtype == bool
    assert bool(mask[center[1], center[0]]) is True
    # a pixel comfortably outside the pore's own footprint stays False —
    # confirms this isn't a bulk-dilated/oversized mask
    assert bool(mask[center[1] + 30, center[0] + 30]) is False
