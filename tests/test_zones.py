# SPDX-License-Identifier: Apache-2.0
"""texturing.zones — polygon geometry, rasterizer, and manifest coverage.

Fixtures are synthetic (no real MediaPipe landmarks, no torch/GPU) per the
project's testing convention — this module never imports mediapipe, and these
tests don't either.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from ai3dskin.texturing import zones as z


def _signed_area(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) / 2.0


def _edge_cross_signs(poly: np.ndarray) -> list[bool]:
    """Sign of each consecutive-edge turn. Consistent signs throughout (all
    True or all False, ignoring near-zero/collinear turns) is exactly the
    "simple convex polygon, consistently wound" property the deliverable
    calls "shoelace sign consistent"."""
    n = len(poly)
    signs = []
    for i in range(n):
        a, b, c = poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-9:
            signs.append(cross > 0)
    return signs


@pytest.fixture
def frontal_landmarks() -> np.ndarray:
    """(468, 2) synthetic landmarks: every index sits on a jittered oval
    inside [0, 1] so every zone's bounding-index-set is well-formed. Not a
    real face — just deterministic, full-coverage, in-frame geometry."""
    rng = np.random.default_rng(0)
    n = 468
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rx = 0.35 + 0.01 * rng.standard_normal(n)
    ry = 0.42 + 0.01 * rng.standard_normal(n)
    x = 0.5 + rx * np.cos(t)
    y = 0.5 + ry * np.sin(t)
    return np.stack([x, y], axis=1)


# ---------------------------------------------------------------------
# zone_polygons: closure & orientation, drop rule
# ---------------------------------------------------------------------


def test_zone_polygons_closed_and_ccw(frontal_landmarks):
    polys = z.zone_polygons(frontal_landmarks)
    assert set(polys) == {zd.id for zd in z.ZONES}
    for zid, poly in polys.items():
        assert poly.ndim == 2 and poly.shape[1] == 2
        assert len(poly) >= 3, zid
        # simple + consistently wound (see _edge_cross_signs docstring)
        signs = _edge_cross_signs(poly)
        assert signs and (all(signs) or not any(signs)), f"{zid} self-intersects"
        # convex-hull construction is CCW in (x, y) order by construction
        assert _signed_area(poly) > 0, f"{zid} not CCW"


def test_zone_polygons_drop_rule(frontal_landmarks):
    lm = frontal_landmarks.copy()
    oob_idx = np.asarray(z.ZONE_LANDMARKS["periorbital_right"])
    lm[oob_idx] = 5.0   # push the whole zone far outside [0, 1]

    polys = z.zone_polygons(lm)
    assert "periorbital_right" not in polys
    # unaffected zones (including the mirror zone) still come through
    assert "periorbital_left" in polys
    assert "forehead" in polys


def test_zone_polygons_rejects_short_landmarks():
    with pytest.raises(ValueError):
        z.zone_polygons(np.zeros((10, 2)))


# ---------------------------------------------------------------------
# rasterize_zone: scanline correctness on known shapes
# ---------------------------------------------------------------------


def test_rasterize_zone_rect():
    poly = np.array([[2, 2], [8, 2], [8, 6], [2, 6]], dtype=np.float64)
    mask = z.rasterize_zone(poly, (10, 10))
    expected = np.zeros((10, 10), dtype=bool)
    expected[2:6, 2:8] = True
    assert np.array_equal(mask, expected)


def test_rasterize_zone_triangle():
    poly = np.array([[0, 0], [4, 0], [0, 4]], dtype=np.float64)
    mask = z.rasterize_zone(poly, (4, 4))
    row_counts = mask.sum(axis=1).tolist()
    assert row_counts == [4, 3, 2, 1]
    assert mask.sum() == 10


def test_rasterize_zone_degenerate_returns_empty():
    mask = z.rasterize_zone(np.array([[0, 0], [1, 1]]), (5, 5))
    assert mask.sum() == 0


# ---------------------------------------------------------------------
# MINI_FACE: bounds, simplicity, non-overlap
# ---------------------------------------------------------------------


def test_mini_face_within_unit_square_and_simple():
    assert set(z.MINI_FACE) == {zd.id for zd in z.ZONES}
    for zid, poly in z.MINI_FACE.items():
        assert np.all(poly >= 0) and np.all(poly <= 1), zid
        signs = _edge_cross_signs(poly)
        assert signs and (all(signs) or not any(signs)), f"{zid} self-intersects"


def test_mini_face_non_overlapping():
    res = 200
    masks = {
        zid: z.rasterize_zone(poly * (res - 1), (res, res))
        for zid, poly in z.MINI_FACE.items()
    }
    ids = list(masks)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            overlap = int((masks[a] & masks[b]).sum())
            assert overlap == 0, f"{a} overlaps {b} by {overlap}px"


def test_as_svg_paths_shape():
    paths = z.as_svg_paths()
    assert set(paths) == {zd.id for zd in z.ZONES}
    for d in paths.values():
        assert d.startswith("M ") and d.endswith(" Z")


# ---------------------------------------------------------------------
# bake_template_masks: disjointness + coverage on synthetic UV/faces
# ---------------------------------------------------------------------


def test_bake_template_masks_disjoint_and_covers():
    forehead = z.ZONE_INDEX["forehead"]
    chin = z.ZONE_INDEX["chin"]
    uv_coords = np.array([
        [0.00, 0.00], [0.45, 0.00], [0.00, 1.00],   # left triangle -> forehead
        [0.55, 0.00], [1.00, 0.00], [1.00, 1.00],   # right triangle -> chin
    ])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    vertex_zone_ids = np.array([forehead, forehead, forehead, chin, chin, chin])

    masks = z.bake_template_masks(uv_coords, faces, vertex_zone_ids, atlas_size=32)

    assert set(masks) == {zd.id for zd in z.ZONES}
    assert masks["forehead"].any()
    assert masks["chin"].any()
    assert not (masks["forehead"] & masks["chin"]).any()
    # every other zone got no triangle -> empty
    for zid in masks:
        if zid not in ("forehead", "chin"):
            assert not masks[zid].any(), zid


def test_bake_template_masks_unassigned_vertex_dropped():
    uv_coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    faces = np.array([[0, 1, 2]])
    vertex_zone_ids = np.array([-1, -1, -1])   # no zone owns this triangle
    masks = z.bake_template_masks(uv_coords, faces, vertex_zone_ids, atlas_size=16)
    assert all(not m.any() for m in masks.values())


def test_bake_template_masks_validates_shapes():
    with pytest.raises(ValueError):
        z.bake_template_masks(np.zeros((3, 3)), np.array([[0, 1, 2]]),
                               np.array([0, 0, 0]), atlas_size=8)
    with pytest.raises(ValueError):
        z.bake_template_masks(np.zeros((3, 2)), np.array([[0, 1, 2]]),
                               np.array([0, 0]), atlas_size=8)


# ---------------------------------------------------------------------
# manifest: stability + policy flags
# ---------------------------------------------------------------------


def _manifest_hash() -> str:
    payload = json.dumps(z.zone_manifest(), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def test_zone_manifest_stable_hash():
    assert _manifest_hash() == _manifest_hash()


def test_zone_manifest_shape():
    m = z.zone_manifest()
    assert m["version"] == z.ZONES_VERSION
    assert len(m["zones"]) == len(z.ZONES) == 12
    ids = [zd["id"] for zd in m["zones"]]
    assert ids == [zd.id for zd in z.ZONES]   # order is part of the contract
    for zd in m["zones"]:
        assert isinstance(zd["svg_path"], str) and zd["svg_path"]


def test_periorbital_texture_only_flags():
    for zd in z.ZONES:
        expected = zd.id.startswith("periorbital_")
        assert zd.texture_only is expected, zd.id


def test_neck_is_the_only_approximate_zone():
    approximate_ids = {zd.id for zd in z.ZONES if zd.approximate}
    assert approximate_ids == {"neck"}
