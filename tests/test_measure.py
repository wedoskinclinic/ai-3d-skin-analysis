# SPDX-License-Identifier: Apache-2.0
"""analysis.measure — landmark measurements extractor.

Synthetic-mesh only (no GPU, no upstream assets, no `open3d`): the module's
own contract is that it reads an already-canonical-frame mesh, so
`fixtures.synthetic_mesh.face_like` (built directly in that convention —
nose bump on +Z, height on +Y) is a faithful stand-in without needing the
real `ai3dskin.recon.topology.canonical_face_frame` transform this repo's
tests can't run (no pinned assets/`open3d` locally).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fixtures.synthetic_mesh import face_like, icosphere  # noqa: E402

from ai3dskin.analysis import measure  # noqa: E402

METRIC_SCALE = {"kind": "metric-approx", "factor_mm_per_unit": 1.2}
RELATIVE_SCALE = {"kind": "relative", "reason": "no fixtures detected"}


def _ring_near(V: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Fake eye/mouth "ring" for tests: every band vertex within radius `r`
    of an (x, y) center — a stand-in for the real k-ring `part_tables.build`
    would hand us, close enough for corner/centroid math."""
    d = np.sqrt((V[:, 0] - cx) ** 2 + (V[:, 1] - cy) ** 2)
    return np.where(d < r)[0]


@pytest.fixture
def face_mesh():
    return face_like()


@pytest.fixture
def part_tables(face_mesh):
    V, _ = face_mesh
    return {
        "left_eye": _ring_near(V, -25, 30, 8),
        "right_eye": _ring_near(V, 25, 30, 8),
        "mouth": _ring_near(V, 0, -50, 12),
    }


# ── landmark heuristics find sane extremes ─────────────────────────────


def test_nose_tip_is_the_most_anterior_band_point(face_mesh):
    V, F = face_mesh
    landmarks = measure._extract_landmarks(V)
    # the bump is the only +Z protrusion on the midline -> nose_tip must
    # clear the bare-ellipsoid Z extent (radius 60), not just tie it.
    assert landmarks["nose_tip"][2] > 60.0
    assert abs(landmarks["nose_tip"][0]) < 10.0   # midline, not off to a side


def test_forehead_top_and_menton_are_the_vertical_extremes(face_mesh):
    V, F = face_mesh
    landmarks = measure._extract_landmarks(V)
    assert landmarks["forehead_top"][1] == pytest.approx(V[:, 1].max(), abs=1e-6)
    assert landmarks["menton"][1] == pytest.approx(V[:, 1].min(), abs=1e-6)


def test_glabella_and_subnasale_sit_between_forehead_and_menton(face_mesh):
    V, F = face_mesh
    landmarks = measure._extract_landmarks(V)
    top_y, glab_y = landmarks["forehead_top"][1], landmarks["glabella"][1]
    sub_y, chin_y = landmarks["subnasale"][1], landmarks["menton"][1]
    assert top_y > glab_y > sub_y > chin_y


def test_extraction_raises_on_too_few_vertices():
    with pytest.raises(Exception):
        measure._extract_landmarks(np.zeros((3, 3)))


# ── proportions: thirds sum to 100 within 0.1 ──────────────────────────


def test_thirds_sum_to_100_within_tolerance(face_mesh):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, None)
    thirds = out["proportions"]["thirds"]
    total = thirds["upper_pct"] + thirds["middle_pct"] + thirds["lower_pct"]
    assert total == pytest.approx(100.0, abs=0.1)


def test_thirds_present_without_part_tables(face_mesh):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, None)
    assert out["proportions"] is not None
    assert "thirds" in out["proportions"]
    assert "fifths" not in out["proportions"]


def test_fifths_present_and_sum_to_100_when_eye_rings_available(face_mesh, part_tables):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, part_tables)
    fifths = out["proportions"]["fifths"]
    total = sum(fifths.values())
    assert total == pytest.approx(100.0, abs=0.1)
    assert all(v > 0 for v in fifths.values())


def test_fifths_absent_when_only_one_eye_ring_available(face_mesh, part_tables):
    V, F = face_mesh
    tables = {"left_eye": part_tables["left_eye"]}
    out = measure.compute_measurements(V, F, None, tables)
    assert "fifths" not in (out["proportions"] or {})


# ── angles: plausible ranges ────────────────────────────────────────────


def test_nasofrontal_angle_is_plausible(face_mesh):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, None)
    angle = out["angles"]["nasofrontal_deg"]
    assert 90.0 < angle < 180.0
    assert "nasolabial_deg" not in out["angles"]   # no mouth ring supplied


def test_nasolabial_angle_present_and_plausible_with_mouth_ring(face_mesh, part_tables):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, part_tables)
    angle = out["angles"]["nasolabial_deg"]
    assert 0.0 < angle < 180.0


def test_angles_use_up_lip_down_lip_fallback_when_mouth_key_absent(face_mesh, part_tables):
    V, F = face_mesh
    mouth = part_tables["mouth"]
    half = len(mouth) // 2
    tables = {"left_eye": part_tables["left_eye"], "right_eye": part_tables["right_eye"],
              "up_lip": mouth[:half], "down_lip": mouth[half:]}
    out = measure.compute_measurements(V, F, None, tables)
    assert "nasolabial_deg" in out["angles"]


# ── distances_mm gated on scale.kind == metric-approx ──────────────────


def test_distances_mm_null_when_scale_is_relative(face_mesh, part_tables):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, RELATIVE_SCALE, part_tables)
    assert out["distances_mm"] is None


def test_distances_mm_null_when_scale_is_none(face_mesh, part_tables):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, None, part_tables)
    assert out["distances_mm"] is None


def test_distances_mm_present_when_scale_is_metric_approx(face_mesh, part_tables):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, METRIC_SCALE, part_tables)
    dist = out["distances_mm"]
    assert dist is not None
    assert dist["face_width_mm"] == pytest.approx(
        (V[:, 0].max() - V[:, 0].min()) * METRIC_SCALE["factor_mm_per_unit"], abs=0.1)
    assert dist["face_height_mm"] > 0
    assert dist["intercanthal_mm"] > 0


def test_intercanthal_mm_null_without_eye_rings_even_when_metric(face_mesh):
    V, F = face_mesh
    out = measure.compute_measurements(V, F, METRIC_SCALE, None)
    assert out["distances_mm"]["intercanthal_mm"] is None
    assert out["distances_mm"]["face_width_mm"] > 0


def test_distances_mm_null_when_factor_missing_or_non_positive(face_mesh, part_tables):
    V, F = face_mesh
    bad = {"kind": "metric-approx"}   # no factor_mm_per_unit
    assert measure.compute_measurements(V, F, bad, part_tables)["distances_mm"] is None
    bad2 = {"kind": "metric-approx", "factor_mm_per_unit": 0}
    assert measure.compute_measurements(V, F, bad2, part_tables)["distances_mm"] is None


# ── determinism ──────────────────────────────────────────────────────────


def test_compute_measurements_is_deterministic(face_mesh, part_tables):
    V, F = face_mesh
    out1 = measure.compute_measurements(V, F, METRIC_SCALE, part_tables)
    out2 = measure.compute_measurements(V, F, METRIC_SCALE, part_tables)
    assert out1 == out2


# ── fail-open on garbage input ───────────────────────────────────────────


def test_fail_open_on_empty_verts():
    out = measure.compute_measurements(np.zeros((0, 3)), np.zeros((0, 3), int), None, None)
    assert out == {"proportions": None, "angles": None, "distances_mm": None,
                   "method": measure.METHOD, "approximate": True}


def test_fail_open_on_too_few_vertices():
    out = measure.compute_measurements(np.random.default_rng(0).random((3, 3)), None, None, None)
    assert out["proportions"] is None
    assert out["angles"] is None
    assert out["method"] == measure.METHOD


def test_fail_open_on_wrong_shape():
    out = measure.compute_measurements(np.zeros((10, 2)), None, None, None)
    assert out["proportions"] is None


def test_fail_open_on_nan_vertices():
    V = np.random.default_rng(0).random((20, 3))
    V[5, 1] = np.nan
    out = measure.compute_measurements(V, None, None, None)
    assert out["proportions"] is None
    assert out["angles"] is None
    assert out["distances_mm"] is None


def test_fail_open_on_flat_mesh_zero_x_extent():
    V = np.zeros((20, 3))
    V[:, 1] = np.linspace(-1, 1, 20)   # varies in Y only -> zero X extent
    out = measure.compute_measurements(V, None, None, None)
    assert out["proportions"] is None
    assert out["angles"] is None


def test_fail_open_never_raises_on_a_sphere_with_no_features(face_mesh):
    # An icosphere has no anterior protrusion — nose_tip/glabella/subnasale
    # still resolve to SOME point (no exception), just not a meaningful one.
    V, F = icosphere(subdivisions=2, radius=50.0)
    out = measure.compute_measurements(V, F, None, None)
    assert out["method"] == measure.METHOD
    assert out["proportions"] is not None   # extremes always exist on a closed shape


def test_part_tables_with_out_of_range_indices_degrade_gracefully(face_mesh):
    V, F = face_mesh
    bad_tables = {"left_eye": np.array([10_000, -1]), "right_eye": np.array([10_001])}
    out = measure.compute_measurements(V, F, METRIC_SCALE, bad_tables)
    assert "fifths" not in (out["proportions"] or {})
    assert out["distances_mm"]["intercanthal_mm"] is None
