# SPDX-License-Identifier: Apache-2.0
"""analysis.wrinkles — vectorised, named, graded wrinkle lines.

Every fixture here is synthetic with a KNOWN ground truth (a drawn line of
known length/orientation in a known zone, a carved mesh groove of known
depth, a spur of known pixel length) — never a bare "returns a dict" check.
No network, no GPU, no mediapipe.

A note on testing the FULL statistical front end (Frangi -> percentile
hysteresis -> skeletonise) end to end: percentile-based hysteresis is, by
construction, a RANK statistic over the whole masked region — ground
rule 5 already flags these thresholds `bands_provisional` pending a golden
set, and on a synthetic scene (mostly flat, none of a real photo's
continuous micro-texture) that rank statistic is far more sensitive to the
exact scene than on a real capture. So this file tests the pipeline at TWO
levels, matching `tests/test_lesions.py`'s own precedent of feeding
`detect_blobs` a controlled field/mask directly rather than a raw photo:

 1. The deterministic GEOMETRY chain (`fit_smooth_path` -> `rc_to_uv` ->
    `assign_line_zone` -> `path_length_uv` -> `path_orientation_deg` ->
    `classify_name`) is tested directly against a known pixel path — this
    is where "recovered length within tolerance, correct anatomical name"
    is proven tightly (see `test_geometry_chain_recovers_*`).
 2. `detect_lines` end to end (image in, lines out) is tested for the
    weaker, honestly-scoped claim the statistical front end can actually
    promise pre-calibration: it does not crash, and the known drawn
    feature is FINDABLE among its output with roughly correct geometry —
    not that it is the only thing found (see `test_detect_lines_*`).
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import wrinkles as W  # noqa: E402
from ai3dskin.texturing.zones import MINI_FACE, rasterize_zone  # noqa: E402

# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _zone_masks(h: int, w: int) -> dict[str, np.ndarray]:
    """Real zone geometry (`texturing.zones.MINI_FACE`), rasterised to an
    HxW atlas grid — reuse, not a hand-rolled parallel layout, so zone
    assignment is tested against the SAME polygons the rest of the
    pipeline uses."""
    out = {}
    for zid, poly in MINI_FACE.items():
        px = poly.copy()
        px[:, 0] *= (w - 1)
        px[:, 1] *= (h - 1)
        out[zid] = rasterize_zone(px, (h, w))
    return out


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _wline(zone: str = "forehead", length: float = 10.0, severity: float = 2.0,
           uv0: tuple[float, float] = (0.3, 0.5), uv1: tuple[float, float] = (0.5, 0.5),
           dynamic: bool = False) -> W.WrinkleLine:
    """A directly-constructed WrinkleLine for tests that exercise
    concern_score/zone_aggregates/classify_static_dynamic in isolation from
    the detection pipeline — a 2-point path is enough for those, which
    only ever look at `.zone`, `.length`, `.severity`, `.path_uv`."""
    path_uv = (uv0, uv1)
    return W.WrinkleLine(
        id=W.line_id(zone, path_uv), name="x", name_vi="x", slug="x", zone=zone,
        path_uv=path_uv, length=length, length_units="relative", width=None,
        width_units=None, orientation_deg=0.0, depth_mean=None, depth_max=None,
        depth_units=None, severity=severity, severity_source="response",
        confidence=0.5, dynamic=dynamic,
    )


def _grid_mesh(nx: int = 40, ny: int = 40, size: float = 40.0,
                groove_depth: float = 0.3, groove_x_frac: float = 0.5,
                groove_sigma: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A flat rectangular grid mesh with a straight Gaussian-cross-section
    groove carved along one column (a physically plausible model of a
    wrinkle valley in mesh geometry) — known analytic ground truth. Returns
    (verts (N,3), faces (F,3), vertex_uv (N,2)); `vertex_uv` is a plain
    linear (x/size, y/size) map — a stand-in for a real UV parameterisation,
    valid for these tests since they only need a consistent, invertible
    correspondence, not a real unwrap.
    """
    xs = np.linspace(0.0, size, nx)
    ys = np.linspace(0.0, size, ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    d = np.abs(xx - groove_x_frac * size)
    zz = -groove_depth * np.exp(-(d ** 2) / (2 * groove_sigma ** 2))
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00, v10 = j * nx + i, j * nx + i + 1
            v01, v11 = (j + 1) * nx + i, (j + 1) * nx + i + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    faces = np.asarray(faces, dtype=np.int64)
    vertex_uv = np.stack([xx.ravel() / size, yy.ravel() / size], axis=1)
    return verts, faces, vertex_uv


# ---------------------------------------------------------------------
# WrinkleLine / line_id
# ---------------------------------------------------------------------


def test_wrinkle_line_is_frozen():
    line = _wline()
    with pytest.raises(Exception):
        line.severity = 4.0  # type: ignore[misc]


def test_line_id_deterministic_for_identical_inputs():
    path = ((0.1, 0.2), (0.3, 0.4))
    a = W.line_id("forehead", path)
    b = W.line_id("forehead", path)
    assert a == b


def test_line_id_differs_when_zone_or_endpoints_differ():
    base_path = ((0.1, 0.2), (0.3, 0.4))
    base = W.line_id("forehead", base_path)
    assert base != W.line_id("glabella", base_path)                       # zone
    assert base != W.line_id("forehead", ((0.11, 0.2), (0.3, 0.4)))       # start
    assert base != W.line_id("forehead", ((0.1, 0.2), (0.31, 0.4)))       # end


def test_line_id_does_not_collide_on_shared_midpoint_different_extent():
    """Two lines sharing a midpoint but differing in extent must not
    collide — the whole reason `line_id` hashes BOTH endpoints, not just a
    midpoint (see its own docstring)."""
    short = W.line_id("forehead", ((0.40, 0.5), (0.60, 0.5)))
    long_ = W.line_id("forehead", ((0.30, 0.5), (0.70, 0.5)))
    assert short != long_


# ---------------------------------------------------------------------
# clahe_face
# ---------------------------------------------------------------------


def test_clahe_face_returns_float64_same_shape():
    h, w = 100, 120
    atlas = np.full((h, w), 180.0)
    mask = _full_mask(h, w)
    out = W.clahe_face(atlas, mask)
    assert out.shape == (h, w)
    assert out.dtype == np.float64


def test_clahe_face_handles_empty_mask_without_crashing():
    h, w = 50, 50
    atlas = np.full((h, w), 180.0)
    mask = np.zeros((h, w), dtype=bool)
    out = W.clahe_face(atlas, mask)
    assert out.shape == (h, w)


def test_clahe_face_accepts_rgb_input():
    h, w = 80, 80
    atlas = np.full((h, w, 3), 180.0)
    mask = _full_mask(h, w)
    out = W.clahe_face(atlas, mask)
    assert out.shape == (h, w)


# ---------------------------------------------------------------------
# multiscale_ridge_response: Frangi vesselness
# ---------------------------------------------------------------------


def test_ridge_response_high_on_a_dark_line_zero_on_flat_background():
    h, w = 200, 200
    face = _full_mask(h, w)
    img = np.full((h, w), 180.0)
    cv2.line(img, (20, 100), (180, 100), 120.0, thickness=6, lineType=cv2.LINE_AA)

    resp = W.multiscale_ridge_response(img, face_mask=face, sigmas_px=(1.5, 2.5, 3.5))
    on_line = resp[100, 60:140].mean()
    background = resp[10:30, 10:30].mean()
    assert on_line > 0.3
    assert background == pytest.approx(0.0)


def test_ridge_response_discriminates_line_from_blob():
    """The whole point of real Frangi over `concerns._ridge_response`'s
    plain clipped eigenvalue: an elongated ridge and a round blob of
    similar darkness/scale must NOT score the same — a wrinkle is not a
    pore. `S`/`Rb` (see `_frangi_response`) are exactly this
    discriminator."""
    h, w = 200, 200
    face = _full_mask(h, w)

    line_img = np.full((h, w), 180.0)
    cv2.line(line_img, (20, 100), (180, 100), 120.0, thickness=6, lineType=cv2.LINE_AA)

    blob_img = np.full((h, w), 180.0)
    cv2.circle(blob_img, (100, 100), 20, 120.0, thickness=-1, lineType=cv2.LINE_AA)

    sigmas = (1.5, 2.5, 3.5)
    resp_line = W.multiscale_ridge_response(line_img, face_mask=face, sigmas_px=sigmas)
    resp_blob = W.multiscale_ridge_response(blob_img, face_mask=face, sigmas_px=sigmas)

    line_peak = resp_line[100, 90:110].mean()
    blob_peak = resp_blob[100, 90:110].mean()   # blob's own centre region
    assert line_peak > 10 * blob_peak   # line response dominates by an order of magnitude


def test_ridge_response_is_never_negative():
    h, w = 100, 100
    face = _full_mask(h, w)
    rng = np.random.default_rng(0)
    img = 180.0 + rng.normal(0, 5.0, (h, w))
    resp = W.multiscale_ridge_response(img, face_mask=face, sigmas_px=(1.5, 2.5))
    assert (resp >= 0.0).all()


def test_ridge_response_ignores_a_bright_ridge():
    """Dark ridges only (matches `concerns._ridge_response`'s established
    scope) — a BRIGHT raised line must not register."""
    h, w = 200, 200
    face = _full_mask(h, w)
    img = np.full((h, w), 120.0)
    cv2.line(img, (20, 100), (180, 100), 220.0, thickness=6, lineType=cv2.LINE_AA)
    resp = W.multiscale_ridge_response(img, face_mask=face, sigmas_px=(1.5, 2.5, 3.5))
    assert resp[100, 60:140].max() == pytest.approx(0.0)


def test_ridge_response_auto_scales_sigma_with_face_width():
    """Explicit `sigmas_px` bypasses auto-scaling; without it, sigma is
    derived from the mask's measured width against the 4096px
    reference — a narrower mask should floor at MIN_SIGMA_PX."""
    narrow_mask = np.zeros((50, 50), dtype=bool)
    narrow_mask[:, 20:25] = True   # ~5px wide face
    gray = np.full((50, 50), 150.0)
    # should not raise, and should behave as if using near-minimum sigma
    resp = W.multiscale_ridge_response(gray, face_mask=narrow_mask)
    assert resp.shape == (50, 50)


# ---------------------------------------------------------------------
# hysteresis_mask
# ---------------------------------------------------------------------


def test_hysteresis_mask_keeps_high_response_drops_low():
    h, w = 40, 40
    valid = _full_mask(h, w)
    response = np.zeros((h, w))
    response[10:30, 10:30] = 1.0   # a broad "strong+weak" block, most of the area
    response[0:5, 0:5] = 0.01      # a small weak-only patch elsewhere, isolated
    mask = W.hysteresis_mask(response, valid, lo_pct=50.0, hi_pct=90.0)
    assert mask[15, 15]                 # inside the strong block
    assert not mask[0, 0]               # isolated weak patch, never reached by strong growth


def test_hysteresis_mask_degenerate_sparse_scene_does_not_mark_everything():
    """The bug this module found and fixed while being built: on a scene
    where the ridge signal covers a small fraction of `valid` (percentiles
    both land on the shared 0.0 floor), hysteresis must NOT degrade to
    'mark the whole region' just because `response >= 0.0` is trivially
    true everywhere."""
    h, w = 100, 100
    valid = _full_mask(h, w)
    response = np.zeros((h, w))
    response[50, 40:60] = 5.0   # one thin strong line, < 8% of the area
    mask = W.hysteresis_mask(response, valid)
    assert mask.sum() < 0.5 * valid.sum()   # nowhere near "everything"
    assert mask[50, 50]                       # but the real signal IS kept


def test_hysteresis_mask_all_zero_response_detects_nothing():
    h, w = 30, 30
    valid = _full_mask(h, w)
    response = np.zeros((h, w))
    mask = W.hysteresis_mask(response, valid)
    assert not mask.any()


def test_hysteresis_mask_empty_valid_returns_empty():
    h, w = 20, 20
    valid = np.zeros((h, w), dtype=bool)
    response = np.ones((h, w))
    mask = W.hysteresis_mask(response, valid)
    assert not mask.any()


# ---------------------------------------------------------------------
# skeletonize (Zhang-Suen)
# ---------------------------------------------------------------------


def test_skeletonize_thins_a_thick_bar_to_one_pixel_wide():
    h, w = 60, 200
    bar = np.zeros((h, w), dtype=bool)
    bar[25:35, 20:180] = True   # 10px thick, 160px long
    skel = W.skeletonize(bar)

    rows_hit = np.where(skel.any(axis=1))[0]
    assert len(rows_hit) <= 2   # collapses to (about) one row
    per_col = skel.sum(axis=0)   # a horizontal line: each populated COLUMN is 1px tall
    assert (per_col[per_col > 0] == 1).all()
    # length recovered close to the original span (Zhang-Suen trims a few
    # px at free ends — a well-known, small, documented effect)
    assert skel.sum() == pytest.approx(160, rel=0.15)


def test_skeletonize_preserves_connectivity():
    h, w = 60, 60
    bar = np.zeros((h, w), dtype=bool)
    bar[25:35, 5:55] = True
    skel = W.skeletonize(bar)
    adj = W._skeleton_neighbors(skel)
    degree = {p: len(n) for p, n in adj.items()}
    # a simple thinned bar is a single open chain: exactly 2 endpoints,
    # everything else degree 2, nothing disconnected/isolated
    endpoints = [p for p, d in degree.items() if d == 1]
    isolated = [p for p, d in degree.items() if d == 0]
    assert len(endpoints) == 2
    assert isolated == []


def test_skeletonize_empty_mask_stays_empty():
    mask = np.zeros((40, 40), dtype=bool)
    skel = W.skeletonize(mask)
    assert not skel.any()


def test_skeletonize_is_deterministic():
    h, w = 50, 80
    rng = np.random.default_rng(1)
    mask = rng.random((h, w)) > 0.6
    a = W.skeletonize(mask)
    b = W.skeletonize(mask)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------
# trace_polylines: junction splitting (incl. the multi-pixel-cluster fix)
# ---------------------------------------------------------------------


def test_trace_polylines_simple_open_line():
    h, w = 60, 200
    bar = np.zeros((h, w), dtype=bool)
    bar[25:35, 20:180] = True
    skel = W.skeletonize(bar)
    lines = W.trace_polylines(skel)
    assert len(lines) == 1
    assert W._chain_length(lines[0]) == pytest.approx(160, rel=0.15)


def test_trace_polylines_splits_a_t_junction_into_three():
    """A real Zhang-Suen T-junction is a small CLUSTER of mutually-adjacent
    degree>=3 pixels, not one clean pixel — verified empirically while
    building this module. Without collapsing that cluster to one logical
    node, this would explode into ~8 fragments (several spurious 2px
    micro-segments between cluster-internal pixels); the fix must produce
    exactly 3 branches, all anchored at the SAME shared point."""
    h, w = 60, 60
    mask = np.zeros((h, w), dtype=bool)
    mask[18:23, 5:55] = True     # horizontal bar
    mask[18:40, 25:30] = True    # vertical stub hanging down from it
    skel = W.skeletonize(mask)

    lines = W.trace_polylines(skel)
    assert len(lines) == 3

    anchors = [(l[0], l[-1]) for l in lines]
    shared_points = [p for pair in anchors for p in pair]
    from collections import Counter
    counts = Counter(shared_points)
    # exactly one point is shared by all 3 branches (the collapsed junction)
    assert max(counts.values()) == 3


def test_trace_polylines_empty_skeleton_returns_no_lines():
    skel = np.zeros((30, 30), dtype=bool)
    assert W.trace_polylines(skel) == []


def test_trace_polylines_is_deterministic():
    h, w = 60, 60
    mask = np.zeros((h, w), dtype=bool)
    mask[18:23, 5:55] = True
    mask[18:40, 25:30] = True
    skel = W.skeletonize(mask)
    a = W.trace_polylines(skel)
    b = W.trace_polylines(skel)
    assert [sorted(l) for l in a] == [sorted(l) for l in b]


# ---------------------------------------------------------------------
# prune_spurs: the acceptance criterion — 1mm pruned, 3mm survives
# ---------------------------------------------------------------------

_PX_PER_MM = 20.0   # arbitrary but explicit test scale


def _bar_with_spur(spur_len_px: int, h: int = 160, w: int = 200) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    mask[95:100, 10:190] = True                    # long main line
    top = max(0, 97 - spur_len_px)
    mask[top:97, 90:95] = True                      # spur hanging off it
    return mask


def test_prune_spurs_removes_a_1mm_spur_but_keeps_a_3mm_one():
    floor_px = W.SPUR_PRUNE_MM * _PX_PER_MM   # 1.5mm -> 30px

    short_mask = _bar_with_spur(int(round(1.0 * _PX_PER_MM)))   # ~1mm drawn
    long_mask = _bar_with_spur(int(round(3.0 * _PX_PER_MM)))    # ~3mm drawn

    short_skel = W.skeletonize(short_mask)
    long_skel = W.skeletonize(long_mask)

    short_raw = W.trace_polylines(short_skel)
    long_raw = W.trace_polylines(long_skel)
    # sanity: both raw skeletons really do have a 3rd (spur) branch before pruning
    assert len(short_raw) == 3
    assert len(long_raw) == 3

    short_pruned = W.prune_spurs(short_skel, min_length_px=floor_px)
    long_pruned = W.prune_spurs(long_skel, min_length_px=floor_px)

    short_lines = W.trace_polylines(short_pruned)
    long_lines = W.trace_polylines(long_pruned)

    # 1mm spur: removed -> only the (now merged) main line remains
    assert len(short_lines) == 2
    # 3mm spur: survives -> still 3 branches, one of them close to 3mm
    assert len(long_lines) == 3
    long_lengths_mm = [W._chain_length(l) / _PX_PER_MM for l in long_lines]
    assert any(2.5 <= length <= 3.5 for length in long_lengths_mm)


def test_prune_spurs_does_not_touch_a_standalone_short_segment():
    """A short segment with NO junction at either end (both ends are free
    endpoints) is a different topological case than a spur — explicitly
    out of `prune_spurs`'s scope (see its docstring); filtering it is a
    separate, length-based step at assembly time, not this function's job.
    """
    h, w = 40, 40
    mask = np.zeros((h, w), dtype=bool)
    mask[20, 10:15] = True   # a tiny isolated 5px segment, no junction anywhere
    skel = W.skeletonize(mask)
    pruned = W.prune_spurs(skel, min_length_px=100.0)   # a floor far above its length
    assert pruned.sum() == skel.sum()   # untouched


def test_prune_spurs_deterministic_and_idempotent():
    mask = _bar_with_spur(int(round(1.0 * _PX_PER_MM)))
    skel = W.skeletonize(mask)
    floor_px = W.SPUR_PRUNE_MM * _PX_PER_MM
    once = W.prune_spurs(skel, min_length_px=floor_px)
    twice = W.prune_spurs(once, min_length_px=floor_px)
    assert np.array_equal(once, twice)   # nothing left to prune the 2nd time


# ---------------------------------------------------------------------
# fit_smooth_path (Catmull-Rom -> Bezier)
# ---------------------------------------------------------------------


def test_fit_smooth_path_preserves_length_of_a_straight_line():
    raw = [(10.0 + i, 20.0) for i in range(101)]   # perfectly straight, length 100
    smoothed = W.fit_smooth_path(raw)
    length = float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum())
    assert length == pytest.approx(100.0, rel=0.02)
    # stays on the line (col constant at 20) — Catmull-Rom of collinear
    # points cannot leave that line
    assert np.allclose(smoothed[:, 1], 20.0, atol=1e-6)


def test_fit_smooth_path_preserves_endpoints_approximately():
    raw = [(10.0 + i, 20.0) for i in range(101)]
    smoothed = W.fit_smooth_path(raw)
    assert smoothed[0] == pytest.approx(raw[0], abs=1.0)
    assert smoothed[-1] == pytest.approx(raw[-1], abs=1.0)


def test_fit_smooth_path_short_input_passes_through_unchanged():
    raw = [(0.0, 0.0), (1.0, 1.0)]
    out = W.fit_smooth_path(raw)
    assert np.array_equal(np.asarray(out), np.asarray(raw))


def test_fit_smooth_path_smooths_a_jagged_staircase():
    """A jagged 1px staircase (typical raw skeleton output) should end up
    with a shorter, smoother path than the raw jagged length — smoothing
    literally means removing the artificial extra length of small
    stair-step jaggies, not just resampling them."""
    raw = []
    r, c = 0.0, 0.0
    for i in range(60):
        raw.append((r, c))
        if i % 2 == 0:
            r += 1
        else:
            c += 1
    raw_length = float(np.linalg.norm(np.diff(np.asarray(raw), axis=0), axis=1).sum())
    smoothed = W.fit_smooth_path(raw)
    smooth_length = float(np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum())
    assert smooth_length < raw_length


# ---------------------------------------------------------------------
# rc_to_uv / assign_line_zone
# ---------------------------------------------------------------------


def test_rc_to_uv_matches_bake_template_masks_convention():
    """row 0 (raster top) -> v=1 (UV top); row H-1 (raster bottom) -> v=0.
    col 0 -> u=0; col W-1 -> u=1. Matches `texturing.zones.
    bake_template_masks`'s own documented convention exactly."""
    h, w = 101, 101
    pts = np.array([[0, 0], [0, 100], [100, 0], [100, 100]], dtype=np.float64)
    uv = W.rc_to_uv(pts, (h, w))
    assert uv[0] == pytest.approx([0.0, 1.0])    # top-left raster -> u=0,v=1
    assert uv[1] == pytest.approx([1.0, 1.0])    # top-right
    assert uv[2] == pytest.approx([0.0, 0.0])    # bottom-left
    assert uv[3] == pytest.approx([1.0, 0.0])    # bottom-right


def test_assign_line_zone_majority_vote():
    h = w = 400
    zm = _zone_masks(h, w)
    # a path entirely inside the forehead box (see MINI_FACE geometry)
    raw = [(0.10 * h, (0.3 + 0.01 * i) * w) for i in range(20)]
    smoothed = W.fit_smooth_path(raw)
    uv = W.rc_to_uv(smoothed, (h, w))
    assert W.assign_line_zone(uv, zm) == "forehead"


def test_assign_line_zone_none_when_entirely_outside_every_zone():
    h = w = 400
    zm = _zone_masks(h, w)
    uv = np.array([[0.0, 0.0], [0.01, 0.01]])   # corner, outside every MINI_FACE box
    assert W.assign_line_zone(uv, zm) is None


def test_assign_line_zone_ties_broken_deterministically():
    """Two equal-size zones, a path split exactly 50/50 — result must be
    stable across repeated calls (whatever it picks, it picks the SAME
    thing every time)."""
    h, w = 20, 20
    top = np.zeros((h, w), dtype=bool)
    bottom = np.zeros((h, w), dtype=bool)
    top[:10, :] = True
    bottom[10:, :] = True
    zm = {"top": top, "bottom": bottom}
    uv = np.array([[0.5, 0.9], [0.5, 0.1]])   # one point in each half
    a = W.assign_line_zone(uv, zm)
    b = W.assign_line_zone(uv, zm)
    assert a == b
    assert a in ("top", "bottom")


# ---------------------------------------------------------------------
# path_length_uv / path_orientation_deg / line_width_fwhm
# ---------------------------------------------------------------------


def test_path_length_uv_metric_vs_relative_units():
    path = np.array([[0.0, 0.0], [0.1, 0.0]])   # UV distance 0.1
    length_mm, units_mm = W.path_length_uv(path, px_per_mm=0.02)   # 0.02 UV-units/mm
    assert units_mm == "mm"
    assert length_mm == pytest.approx(0.1 / 0.02)

    length_rel, units_rel = W.path_length_uv(path, px_per_mm=None)
    assert units_rel == "relative"
    assert length_rel == pytest.approx(0.1 / W.lesions.RELATIVE_UV_PER_MM)
    assert length_rel != length_mm   # never silently mixed


def test_path_orientation_deg_cardinal_and_diagonal():
    horiz = np.array([[10.0, 0.0], [10.0, 50.0]])     # constant row, changing col
    vert = np.array([[0.0, 10.0], [50.0, 10.0]])       # constant col, changing row
    diag = np.array([[0.0, 0.0], [30.0, 30.0]])         # 45deg

    assert W.path_orientation_deg(horiz) == pytest.approx(0.0, abs=1e-6)
    assert W.path_orientation_deg(vert) == pytest.approx(90.0, abs=1e-6)
    assert W.path_orientation_deg(diag) == pytest.approx(45.0, abs=1e-6)


def test_line_width_fwhm_wider_line_measures_wider():
    h, w = 200, 200
    path = np.array([[100.0, c] for c in range(30, 170)])

    narrow_resp = np.zeros((h, w))
    wide_resp = np.zeros((h, w))
    for c in range(30, 170):
        for r in range(h):
            narrow_resp[r, c] = np.exp(-((r - 100) ** 2) / (2 * 1.0 ** 2))
            wide_resp[r, c] = np.exp(-((r - 100) ** 2) / (2 * 4.0 ** 2))

    narrow_width = W.line_width_fwhm(narrow_resp, path)
    wide_width = W.line_width_fwhm(wide_resp, path)
    assert narrow_width is not None and wide_width is not None
    assert wide_width > narrow_width


def test_line_width_fwhm_none_for_too_short_path():
    resp = np.zeros((20, 20))
    assert W.line_width_fwhm(resp, np.array([[5.0, 5.0], [6.0, 6.0]])) is None


# ---------------------------------------------------------------------
# geometry chain: the KEY acceptance criterion — recovered length +
# correct anatomical name, on the deterministic (non-statistical) path
# ---------------------------------------------------------------------


def _through_geometry_chain(raw_rc: list[tuple[float, float]], zone_masks: dict, shape):
    smoothed = W.fit_smooth_path(raw_rc)
    uv = W.rc_to_uv(smoothed, shape)
    zone = W.assign_line_zone(uv, zone_masks)
    length, units = W.path_length_uv(uv, px_per_mm=None)
    orientation = W.path_orientation_deg(smoothed)
    slug, name_en, name_vi = W.classify_name(zone, orientation)
    return zone, length, units, orientation, slug, name_en, name_vi


def test_geometry_chain_recovers_vertical_glabellar_line():
    h = w = 800
    zm = _zone_masks(h, w)
    raw = [(215.0 + i, 400.0) for i in range(51)]   # 50px vertical, in glabella

    zone, length, units, orientation, slug, name_en, name_vi = _through_geometry_chain(raw, zm, (h, w))
    expected_length = (50 / (h - 1)) * 150   # nominal mm-equivalent, RELATIVE_UV_PER_MM contract

    assert zone == "glabella"
    assert orientation == pytest.approx(90.0, abs=2.0)
    assert length == pytest.approx(expected_length, rel=0.05)
    assert units == "relative"
    assert slug == "glabellar"
    assert "11" in name_en
    assert name_vi == "Nếp nhăn số 11"


def test_geometry_chain_recovers_horizontal_forehead_line():
    h = w = 800
    zm = _zone_masks(h, w)
    raw = [(120.0, 250.0 + i) for i in range(301)]   # 300px horizontal, in forehead

    zone, length, units, orientation, slug, name_en, name_vi = _through_geometry_chain(raw, zm, (h, w))
    expected_length = (300 / (w - 1)) * 150

    assert zone == "forehead"
    assert orientation == pytest.approx(0.0, abs=2.0)
    assert length == pytest.approx(expected_length, rel=0.05)
    assert slug == "forehead"
    assert name_en == "Forehead lines"


def test_geometry_chain_recovers_length_at_a_different_known_length():
    """Same chain, a different length — proves recovery isn't hardcoded to
    one specific span."""
    h = w = 800
    zm = _zone_masks(h, w)
    raw = [(120.0, 250.0 + i) for i in range(151)]   # 150px, half the other test's span
    zone, length, units, *_ = _through_geometry_chain(raw, zm, (h, w))
    expected_length = (150 / (w - 1)) * 150
    assert zone == "forehead"
    assert length == pytest.approx(expected_length, rel=0.05)


# ---------------------------------------------------------------------
# classify_name: the six named patterns + fallback
# ---------------------------------------------------------------------


@pytest.mark.parametrize("zone,orientation,expected_slug", [
    ("glabella", 90.0, "glabellar"),
    ("forehead", 0.0, "forehead"),
    ("periorbital_left", 45.0, "crows_feet"),
    ("periorbital_right", 10.0, "crows_feet"),
    ("cheek_left", 45.0, "nasolabial"),
    ("cheek_right", 45.0, "nasolabial"),
    ("perioral", 90.0, "marionette"),
    ("chin", 45.0, "marionette"),
    ("jaw_left", 90.0, "marionette"),
    ("jaw_right", 45.0, "marionette"),
    ("neck", 0.0, "neck_bands"),
])
def test_classify_name_matches_the_six_named_patterns(zone, orientation, expected_slug):
    slug, name_en, name_vi = W.classify_name(zone, orientation)
    assert slug == expected_slug
    assert name_en and name_vi   # every named pattern carries both languages


def test_classify_name_falls_back_for_unmatched_orientation():
    """A zone that DOES have a named pattern, but the WRONG orientation for
    it, falls back to the generic '<zone> wrinkle' label rather than
    misapplying the special name."""
    slug, name_en, name_vi = W.classify_name("forehead", 90.0)   # forehead wants horizontal
    assert slug == "forehead_line"
    assert "wrinkle" in name_en.lower()


def test_classify_name_falls_back_for_a_zone_with_no_named_pattern():
    slug, name_en, name_vi = W.classify_name("nose", 45.0)
    assert slug == "nose_line"
    assert name_en != ""
    assert name_vi != ""


def test_classify_name_never_raises_on_an_unknown_zone_id():
    slug, name_en, name_vi = W.classify_name("not_a_real_zone", 0.0)
    assert slug == "not_a_real_zone_line"


# ---------------------------------------------------------------------
# to_line_severity: monotonic in depth/response, both bands
# ---------------------------------------------------------------------


def test_severity_monotonic_in_depth_metric():
    depths = [0.0, 0.02, 0.06, 0.12, 0.20, 0.30, 0.50, 1.0]
    severities = [W.to_line_severity(d, metric=True) for d in depths]
    assert severities == sorted(severities)
    assert severities[0] == pytest.approx(W.MIN_SEVERITY)
    assert severities[-1] == pytest.approx(W.MAX_SEVERITY)


def test_severity_monotonic_in_response_relative():
    responses = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0]
    severities = [W.to_line_severity(r, metric=False) for r in responses]
    assert severities == sorted(severities)
    assert severities[0] == pytest.approx(W.MIN_SEVERITY)
    assert severities[-1] == pytest.approx(W.MAX_SEVERITY)


def test_severity_clamped_to_bounds():
    assert W.to_line_severity(-5.0, metric=True) == W.MIN_SEVERITY
    assert W.to_line_severity(1000.0, metric=True) == W.MAX_SEVERITY
    assert W.to_line_severity(-5.0, metric=False) == W.MIN_SEVERITY
    assert W.to_line_severity(1000.0, metric=False) == W.MAX_SEVERITY


def test_severity_metric_and_relative_bands_are_independent():
    """The SAME raw number means something different in each band — never
    silently share one scale."""
    same_raw = 0.10
    assert W.to_line_severity(same_raw, metric=True) != W.to_line_severity(same_raw, metric=False)


def test_normalise_response_scales_against_face_ceiling():
    assert W.normalise_response(np.array([0.5]), face_response_p99=1.0) == pytest.approx(0.5)
    assert W.normalise_response(np.array([2.0]), face_response_p99=1.0) == pytest.approx(1.0)  # clamped
    assert W.normalise_response(np.array([0.5]), face_response_p99=0.0) == pytest.approx(0.0)   # guarded


# ---------------------------------------------------------------------
# concern_score: the KEY acceptance criterion — length-weighted
# ---------------------------------------------------------------------


def test_concern_score_is_length_weighted_long_mild_outweighs_short_severe():
    long_mild = _wline(length=100.0, severity=1.0)
    short_severe = _wline(length=5.0, severity=5.0)
    score = W.concern_score([long_mild, short_severe])
    plain_average = (long_mild.severity + short_severe.severity) / 2.0   # 3.0
    # a plain (unweighted) average would land at 3.0 — length-weighting
    # must pull the result MUCH closer to the long line's mild severity
    # than to that unweighted midpoint
    assert score < 1.5
    assert score > W.MIN_SEVERITY
    assert score < plain_average - 1.0


def test_concern_score_matches_hand_computed_weighted_mean():
    lines = [_wline(length=10.0, severity=2.0), _wline(length=30.0, severity=4.0)]
    expected = (10.0 * 2.0 + 30.0 * 4.0) / (10.0 + 30.0)
    assert W.concern_score(lines) == pytest.approx(expected, abs=0.05)


def test_concern_score_empty_lines_is_mildest_not_none():
    assert W.concern_score([]) == W.MIN_SEVERITY


def test_concern_score_single_line_equals_its_own_severity():
    line = _wline(length=42.0, severity=3.3)
    assert W.concern_score([line]) == pytest.approx(3.3)


# ---------------------------------------------------------------------
# zone_aggregates
# ---------------------------------------------------------------------


def test_zone_aggregates_scopes_score_to_each_zones_own_lines():
    lines = [
        _wline(zone="forehead", length=10.0, severity=1.0),
        _wline(zone="forehead", length=10.0, severity=3.0),
        _wline(zone="glabella", length=5.0, severity=5.0),
    ]
    agg = W.zone_aggregates(lines, ["forehead", "glabella", "nose"])
    assert agg["forehead"]["count"] == 2
    assert agg["forehead"]["score"] == pytest.approx(2.0)   # mean of 1,3 weighted equally (equal length)
    assert agg["glabella"]["count"] == 1
    assert agg["glabella"]["score"] == pytest.approx(5.0)
    assert agg["nose"] == {"fine_count": 0, "fine_total_length": 0.0, "fine_density_per_cm2": None,
                           "count": 0, "total_length": 0.0, "score": W.MIN_SEVERITY,
                            "extent": None, "burden": None,
                            "severity_sources": {"depth": 0, "response": 0}, "flags": []}


# ---------------------------------------------------------------------
# zone_burden — the raw the wrinkles CONCERN is banded from
# ---------------------------------------------------------------------


def test_zone_burden_is_extent_times_line_severity():
    """One 5mm crow's foot at 4.5 in a 1000mm^2 zone is NOT a 4.5 zone.
    extent = 5 / (K * sqrt(1000)) ~ 0.079; burden = extent * 3.5 / 4."""
    line = _wline(zone="periorbital_left", length=5.0, severity=4.5)
    b = W.zone_burden([line], 1000.0)
    extent = 5.0 / (W.WRINKLE_FULL_EXTENT_K * math.sqrt(1000.0))
    assert b["extent"] == pytest.approx(extent, abs=1e-4)
    assert b["mean_severity"] == pytest.approx(4.5)
    assert b["burden"] == pytest.approx(extent * 3.5 / 4.0, abs=1e-4)
    # banded: a 1 + extent * 3.5 concern score, i.e. ~1.3, not 4.5
    from ai3dskin.analysis import severity as S
    assert 1.2 <= S.to_severity("wrinkles", b["burden"]) <= 1.4


def test_zone_burden_saturates_at_the_line_severity_when_the_zone_is_lined_through():
    """A forehead crossed by lines totalling more than K * sqrt(area):
    extent clamps at 1 and the zone scores exactly its lines' severity."""
    lines = [_wline(zone="forehead", length=90.0, severity=3.0),
             _wline(zone="forehead", length=90.0, severity=3.0)]
    b = W.zone_burden(lines, 4900.0)            # sqrt = 70, full = 140mm
    assert b["extent"] == 1.0
    assert b["burden"] == pytest.approx(2.0 / 4.0)
    from ai3dskin.analysis import severity as S
    assert S.to_severity("wrinkles", b["burden"]) == pytest.approx(3.0)


def test_zone_burden_no_lines_is_measured_clean_and_no_area_is_unscorable():
    assert W.zone_burden([], 1000.0) == {"extent": 0.0, "mean_severity": W.MIN_SEVERITY, "burden": 0.0}
    assert W.zone_burden([_wline(length=5.0, severity=4.0)], None)["burden"] is None
    assert W.zone_burden([_wline(length=5.0, severity=4.0)], 0.0)["extent"] is None


def test_zone_aggregates_carries_burden_when_given_areas():
    lines = [_wline(zone="forehead", length=70.0, severity=5.0)]
    agg = W.zone_aggregates(lines, ["forehead", "nose"], zone_areas={"forehead": 4900.0, "nose": 500.0})
    assert agg["forehead"]["extent"] == pytest.approx(0.5)
    assert agg["forehead"]["burden"] == pytest.approx(0.5)
    assert agg["nose"] == {"fine_count": 0, "fine_total_length": 0.0, "fine_density_per_cm2": None,
                           "count": 0, "total_length": 0.0, "score": W.MIN_SEVERITY,
                           "extent": 0.0, "burden": 0.0,
                           "severity_sources": {"depth": 0, "response": 0}, "flags": []}


def test_zone_aggregates_discloses_a_mixed_depth_response_population():
    """`detect_lines` picks `severity_source` PER LINE, so on a metric
    scan a line whose mesh depth comes back entirely nan (a mesh hole, or
    a line off the reconstructed region) silently drops to the RESPONSE
    band while its neighbours keep the DEPTH band. Depth in mm and
    normalised shading response are not calibrated against each other, and
    `concern_score` length-weights both into ONE 1-5 number — so a mesh
    defect could move a zone's wrinkle score with no signal at all. The
    per-line `severity_source` disclosed it; the aggregate did not."""
    depth_line = dataclasses.replace(_wline(zone="forehead", length=10.0, severity=2.0),
                                     severity_source="depth")
    response_line = _wline(zone="forehead", length=10.0, severity=4.0, uv0=(0.6, 0.5),
                            uv1=(0.8, 0.5))
    assert response_line.severity_source == "response"

    mixed = W.zone_aggregates([depth_line, response_line], ["forehead"])["forehead"]
    assert mixed["severity_sources"] == {"depth": 1, "response": 1}
    assert W.MIXED_SEVERITY_SOURCE_FLAG in mixed["flags"]

    pure = W.zone_aggregates([depth_line], ["forehead"])["forehead"]
    assert pure["severity_sources"] == {"depth": 1, "response": 0}
    assert pure["flags"] == []


def test_zone_aggregates_total_length_sums_correctly():
    lines = [_wline(zone="forehead", length=10.0), _wline(zone="forehead", length=25.0)]
    agg = W.zone_aggregates(lines, ["forehead"])
    assert agg["forehead"]["total_length"] == pytest.approx(35.0)


# ---------------------------------------------------------------------
# valley_depth_at_points / line_depths: MESH GEOMETRY, never shading
# ---------------------------------------------------------------------


def test_valley_depth_at_points_signature_has_no_image_or_intensity_argument():
    """Structural proof of the ground rule: this primitive CANNOT derive
    depth from shading even by accident, because no pixel/intensity array
    is anywhere in its parameter list."""
    import inspect
    params = set(inspect.signature(W.valley_depth_at_points).parameters)
    for forbidden in ("image", "img", "gray", "intensity", "atlas", "photo", "rgb"):
        assert forbidden not in params


def test_valley_depth_at_points_recovers_a_known_carved_groove():
    verts, faces, vertex_uv = _grid_mesh(groove_depth=0.3, groove_sigma=0.6)
    line_uv = np.stack([np.full(15, 0.5), np.linspace(0.2, 0.8, 15)], axis=1)
    idx, _ = W._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]
    true_depth = float(-verts[idx, 2].mean())   # the mesh's OWN true depth at those vertices

    depths = W.valley_depth_at_points(verts, faces, query_points, query_points,
                                       smooth_radius=6.0, exclude_radius=2.0)
    assert not np.isnan(depths).any()
    assert float(np.mean(depths)) == pytest.approx(true_depth, rel=0.1)


def test_valley_depth_at_points_is_near_zero_away_from_the_groove():
    verts, faces, vertex_uv = _grid_mesh()
    away_uv = np.stack([np.full(10, 0.05), np.linspace(0.2, 0.8, 10)], axis=1)   # far from groove at x=0.5
    idx, _ = W._nearest_vertices_by_uv(away_uv, vertex_uv)
    query_points = verts[idx]
    depths = W.valley_depth_at_points(verts, faces, query_points, query_points,
                                       smooth_radius=6.0, exclude_radius=2.0)
    assert np.nanmax(depths) < 0.01


def test_valley_depth_at_points_exclusion_matters():
    """Without properly excluding the groove's OWN points from its local
    reference-plane fit, the fit is dragged down toward the groove itself,
    UNDERESTIMATING true depth — exactly the failure mode
    `analysis.lesions.local_background`'s own mask-fill avoids in 2D. A
    near-zero exclude_radius must recover LESS depth than a properly-sized
    one."""
    verts, faces, vertex_uv = _grid_mesh(groove_depth=0.3, groove_sigma=0.6)
    line_uv = np.stack([np.full(15, 0.5), np.linspace(0.2, 0.8, 15)], axis=1)
    idx, _ = W._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]

    proper = W.valley_depth_at_points(verts, faces, query_points, query_points,
                                       smooth_radius=6.0, exclude_radius=2.0)
    under_excluded = W.valley_depth_at_points(verts, faces, query_points, query_points,
                                               smooth_radius=6.0, exclude_radius=0.01)
    assert np.nanmean(under_excluded) < np.nanmean(proper)


def test_valley_depth_at_points_nan_when_too_few_neighbors():
    verts, faces, vertex_uv = _grid_mesh(nx=6, ny=6, size=6.0)   # sparse mesh
    query_points = verts[:1]
    depths = W.valley_depth_at_points(
        verts, faces, query_points, query_points,
        smooth_radius=0.01,   # radius far smaller than the grid spacing -> no neighbours survive
        exclude_radius=0.0, min_neighbors=6,
    )
    assert np.isnan(depths[0])


def test_valley_depth_never_negative():
    """A point PROUD of its surroundings (not a valley) clips to 0, same
    'ridges only' posture the 2D response takes."""
    verts, faces, vertex_uv = _grid_mesh(groove_depth=-0.3)   # inverted: a BUMP, not a valley
    line_uv = np.stack([np.full(10, 0.5), np.linspace(0.3, 0.7, 10)], axis=1)
    idx, _ = W._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]
    depths = W.valley_depth_at_points(verts, faces, query_points, query_points,
                                       smooth_radius=6.0, exclude_radius=2.0)
    assert (depths[~np.isnan(depths)] >= 0.0).all()


def test_line_depths_mm_vs_relative_units_never_mixed():
    verts, faces, vertex_uv = _grid_mesh(groove_depth=0.3, groove_sigma=0.6)
    line_uv = np.stack([np.full(10, 0.5), np.linspace(0.3, 0.7, 10)], axis=1)

    mean_mm, max_mm, units_mm = W.line_depths(
        line_uv, verts, faces, vertex_uv,
        smooth_radius=6.0, exclude_radius=2.0, factor_mm_per_unit=2.0)
    mean_rel, max_rel, units_rel = W.line_depths(
        line_uv, verts, faces, vertex_uv,
        smooth_radius=6.0, exclude_radius=2.0, factor_mm_per_unit=None)

    assert units_mm == "mm"
    assert units_rel == "relative"
    assert mean_mm == pytest.approx(mean_rel * 2.0, rel=1e-6)
    assert max_mm == pytest.approx(max_rel * 2.0, rel=1e-6)


def test_line_depths_none_when_wholly_undeterminable():
    verts, faces, vertex_uv = _grid_mesh(nx=6, ny=6, size=6.0)
    line_uv = np.array([[0.5, 0.5]])
    mean_d, max_d, units = W.line_depths(
        line_uv, verts, faces, vertex_uv,
        smooth_radius=0.01, exclude_radius=0.0, factor_mm_per_unit=None)
    assert (mean_d, max_d, units) == (None, None, None)


# ---------------------------------------------------------------------
# classify_static_dynamic
# ---------------------------------------------------------------------


def test_classify_static_dynamic_matched_line_is_static():
    neutral = [_wline(zone="forehead", uv0=(0.30, 0.5), uv1=(0.50, 0.5))]
    expression = [_wline(zone="forehead", uv0=(0.31, 0.5), uv1=(0.51, 0.5))]   # nearly same spot
    out = W.classify_static_dynamic(neutral, expression, gate_uv=0.05)
    exp_result = [l for l in out if l not in neutral][0]
    assert exp_result.dynamic is False


def test_classify_static_dynamic_new_line_is_dynamic():
    neutral = [_wline(zone="forehead", uv0=(0.30, 0.5), uv1=(0.50, 0.5))]
    expression = [_wline(zone="forehead", uv0=(0.80, 0.5), uv1=(0.90, 0.5))]   # far away
    out = W.classify_static_dynamic(neutral, expression, gate_uv=0.05)
    exp_result = [l for l in out if l not in neutral][0]
    assert exp_result.dynamic is True


def test_classify_static_dynamic_never_matches_across_zones():
    neutral = [_wline(zone="cheek_left", uv0=(0.50, 0.5), uv1=(0.52, 0.5))]
    expression = [_wline(zone="cheek_right", uv0=(0.50, 0.5), uv1=(0.52, 0.5))]   # same spot, different zone
    out = W.classify_static_dynamic(neutral, expression, gate_uv=0.5)
    exp_result = [l for l in out if l not in neutral][0]
    assert exp_result.dynamic is True   # not matched, despite near-zero UV distance


def test_classify_static_dynamic_neutral_lines_always_static():
    neutral = [_wline(zone="forehead", dynamic=False)]
    out = W.classify_static_dynamic(neutral, [], gate_uv=0.05)
    assert out == neutral
    assert all(not l.dynamic for l in out)


def test_classify_static_dynamic_preserves_counts():
    neutral = [_wline(zone="forehead", uv0=(0.1, 0.5), uv1=(0.2, 0.5))]
    expression = [
        _wline(zone="forehead", uv0=(0.10, 0.5), uv1=(0.20, 0.5)),   # matches neutral
        _wline(zone="forehead", uv0=(0.90, 0.5), uv1=(0.95, 0.5)),   # new
    ]
    out = W.classify_static_dynamic(neutral, expression, gate_uv=0.05)
    assert len(out) == 3
    assert sum(l.dynamic for l in out) == 1


# ---------------------------------------------------------------------
# detect_lines: end-to-end orchestration (steps 1-10)
# ---------------------------------------------------------------------


def test_detect_lines_empty_face_returns_no_lines():
    h, w = 100, 100
    atlas = np.full((h, w), 180.0)
    face = np.zeros((h, w), dtype=bool)
    zm = _zone_masks(h, w)
    assert W.detect_lines(atlas, face, zm) == []


def test_detect_lines_flat_atlas_finds_nothing():
    h, w = 200, 200
    atlas = np.full((h, w), 180.0)
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    assert W.detect_lines(atlas, face, zm) == []


def test_detect_lines_finds_a_drawn_forehead_line_with_roughly_correct_geometry():
    h = w = 800
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    cv2.line(atlas, (250, 120), (550, 120), 160.0, thickness=1, lineType=cv2.LINE_8)

    lines = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    assert lines   # something was found

    expected_length = (300 / (w - 1)) * 150
    best = min(lines, key=lambda l: abs(l.length - expected_length))
    assert best.zone == "forehead"
    assert best.slug == "forehead"
    assert best.length == pytest.approx(expected_length, rel=0.15)
    assert best.orientation_deg < 10.0   # roughly horizontal


def test_detect_lines_every_field_is_plain_python_not_numpy():
    """JSON-serialisability contract (matches `analysis.lesions.Lesion`'s
    own convention) — every numeric field must be a real Python float, not
    a numpy scalar that would break `json.dumps`."""
    h = w = 400
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    cv2.line(atlas, (100, 60), (300, 60), 160.0, thickness=1, lineType=cv2.LINE_8)
    lines = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    assert lines
    for line in lines:
        assert type(line.length) is float
        assert type(line.orientation_deg) is float
        assert type(line.severity) is float
        for u, v in line.path_uv:
            assert type(u) is float and type(v) is float


def test_detect_lines_is_deterministic():
    h = w = 300
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    cv2.line(atlas, (80, 90), (220, 90), 160.0, thickness=1, lineType=cv2.LINE_8)
    cv2.line(atlas, (150, 40), (150, 80), 160.0, thickness=1, lineType=cv2.LINE_8)

    run1 = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    run2 = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    assert run1 == run2   # dataclass equality — exact, not approximate


def test_detect_lines_every_line_carries_bands_provisional_and_static_by_default():
    h = w = 300
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    cv2.line(atlas, (80, 90), (220, 90), 160.0, thickness=1, lineType=cv2.LINE_8)
    lines = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    assert lines
    assert all(l.bands_provisional for l in lines)
    assert all(l.dynamic is False for l in lines)   # dynamic_available is a caller-level flag


def test_detect_lines_requires_mesh_smooth_and_exclude_radius_with_mesh_geometry():
    h = w = 200
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    verts, faces, vertex_uv = _grid_mesh()
    with pytest.raises(ValueError):
        W.detect_lines(atlas, face, zm, verts=verts, faces=faces, vertex_uv=vertex_uv)


def test_detect_lines_partial_mesh_args_raises():
    h = w = 200
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    verts, faces, vertex_uv = _grid_mesh()
    with pytest.raises(ValueError):
        W.detect_lines(atlas, face, zm, verts=verts)   # faces/vertex_uv missing


def test_detect_lines_depth_none_without_mesh_geometry():
    h = w = 300
    face = _full_mask(h, w)
    zm = _zone_masks(h, w)
    atlas = np.full((h, w), 200.0)
    cv2.line(atlas, (80, 90), (220, 90), 160.0, thickness=1, lineType=cv2.LINE_8)
    lines = W.detect_lines(atlas, face, zm, sigmas_px=(2.0,))
    assert lines
    for line in lines:
        assert line.depth_mean is None
        assert line.depth_max is None
        assert line.depth_units is None
        assert line.severity_source == "response"   # never fabricated as 'depth'


# ═══════════════════════════════════════════════════════════════════════
# Rasteriser — vectors -> the coverage atlas the viewer binds
# ═══════════════════════════════════════════════════════════════════════


def _line(path_uv, **kw):
    """A WrinkleLine carrying only what the rasteriser reads."""
    from ai3dskin.analysis.wrinkles import WrinkleLine

    base = dict(
        id="w1", name="Test", name_vi="Thu", slug="test", zone="forehead",
        path_uv=tuple(path_uv), length=1.0, length_units="relative",
        width=None, width_units=None, orientation_deg=0.0,
        depth_mean=None, depth_max=None, depth_units=None,
        severity=2.0, severity_source="response", confidence=0.5,
    )
    base.update(kw)
    return WrinkleLine(**base)


def test_uv_to_rc_is_the_exact_inverse_of_rc_to_uv():
    """Asymmetric point on purpose: a v-flip round-trips perfectly on a
    centred or symmetric fixture and is invisible until it is on a face."""
    from ai3dskin.analysis.wrinkles import rc_to_uv, uv_to_rc

    rc = np.array([[10.0, 30.0], [200.0, 5.0]])
    assert np.allclose(uv_to_rc(rc_to_uv(rc, (256, 256)), (256, 256)), rc)


def test_rasterised_line_lands_where_the_uv_says_top_stays_top():
    """THE test this file exists for. A line across the TOP of UV space
    (v near 1) must land in the TOP rows of the raster (row near 0). Getting
    this backwards draws forehead wrinkles on the chin — geometrically
    self-consistent, completely wrong, and it looks fine in a thumbnail."""
    from ai3dskin.analysis.wrinkles import rasterise_lines

    top = _line([(0.2, 0.9), (0.8, 0.9)])       # high v == top of the atlas
    img = rasterise_lines([top], 128)
    rows = np.where(img.max(axis=1) > 0)[0]
    assert rows.size, "nothing was drawn"
    assert rows.mean() < 128 * 0.25, (
        f"v=0.9 drew at rows {rows.min()}..{rows.max()} — expected the top quarter")


def test_rasteriser_is_deterministic():
    """Ground rule 5 — the whole module is diffed across two runs."""
    from ai3dskin.analysis.wrinkles import rasterise_lines

    lines = [_line([(0.1, 0.8), (0.5, 0.55), (0.9, 0.7)])]
    a = rasterise_lines(lines, 256)
    b = rasterise_lines(lines, 256)
    assert np.array_equal(a, b)


def test_rasteriser_emits_coverage_not_colour():
    """The client owns the severity ramp. A 2-D single-channel
    array is the contract that keeps it that way."""
    from ai3dskin.analysis.wrinkles import rasterise_lines

    img = rasterise_lines([_line([(0.2, 0.5), (0.8, 0.5)])], 64)
    assert img.ndim == 2 and img.dtype == np.uint8
    assert img.max() > 0 and img.min() == 0


def test_line_width_scales_between_the_two_tiers_that_actually_ship():
    """A fixed pixel width vanishes at the 1024 preview tier — which is the
    tier the viewer binds FIRST, so the layer would look empty and then
    thicken when the 4096 master arrives.

    The two sizes here are the real ones (`VIEW_PREVIEW_SIZE` and `ATLAS_S`
    in `ai3dskin/recon/texture.py`), not round numbers: at very small sizes the
    supersampled stroke rounds up to a whole pixel and the fraction inflates,
    which is true and irrelevant — nothing renders a 512 atlas."""
    from ai3dskin.analysis.wrinkles import rasterise_lines

    path = [(0.1, 0.5), (0.9, 0.5)]
    small = rasterise_lines([_line(path)], 1024)
    large = rasterise_lines([_line(path)], 4096)
    # The coverage FRACTION should be near-constant: width is proportional to
    # the atlas edge, so the stroke is the same fraction of the face at every
    # tier. A generous band still catches a width that stopped scaling.
    fs = (small > 0).sum() / small.size
    fl = (large > 0).sum() / large.size
    assert 0.7 < fs / fl < 1.4, f"coverage fraction diverged: {fs:.5f} vs {fl:.5f}"


def test_empty_and_degenerate_lines_are_survivable():
    """A detector that found nothing must yield an empty atlas, not a crash —
    every other absence in this pipeline is a first-class answer."""
    from ai3dskin.analysis.wrinkles import rasterise_lines

    assert rasterise_lines([], 64).max() == 0
    assert rasterise_lines([_line([])], 64).max() == 0
    assert rasterise_lines([_line([(0.5, 0.5)])], 64).max() == 0   # single point


# ═══════════════════════════════════════════════════════════════════════
# Physical scale, absolute response, and line reconnection
# ═══════════════════════════════════════════════════════════════════════
#
# Live evidence, all measured on a real scan whose forehead is visibly SMOOTH:
#   * the auto-scaled sigmas came out (0.6, 1.1, 1.66) px = features
#     0.08-0.22 mm wide — pores, not wrinkles (a fine crow's foot is ~0.3 mm,
#     a nasolabial fold ~2 mm). The detector had never been looking at
#     wrinkles at all;
#   * that smooth forehead still produced thousands of "lines", because BOTH
#     the Frangi structureness term (c = s.max()*0.5) and `hysteresis_mask`
#     (percentiles) normalise against the region's own content, so a fixed
#     share of any region always survives;
#   * tracing shattered a 62 mm ridge into stubs no longer than 6.5 mm.


def test_sigmas_for_widths_mm_targets_real_groove_widths_not_image_size():
    from ai3dskin.analysis.wrinkles import sigmas_for_widths_mm

    # 15.1 px/mm is the measured scale of a real 4096 atlas.
    sig = sigmas_for_widths_mm(15.1, (0.3, 1.2))
    assert sig[0] == pytest.approx(0.3 * 15.1 / 2, rel=0.01)
    assert sig[-1] == pytest.approx(1.2 * 15.1 / 2, rel=0.01)
    # every scale must be resolvable — the collapse this replaces produced
    # three identical 0.6px sigmas, which is not multiscale at all
    assert all(s >= 1.0 for s in sig)
    assert len(set(sig)) == len(sig)


def test_sigmas_scale_with_resolution_so_mm_stay_mm():
    from ai3dskin.analysis.wrinkles import sigmas_for_widths_mm

    coarse = sigmas_for_widths_mm(7.5, (0.4, 1.2))
    fine = sigmas_for_widths_mm(15.0, (0.4, 1.2))
    for a, b in zip(coarse, fine):
        assert b == pytest.approx(2 * a, rel=0.02)


def _smooth_and_grooved(size=200):
    rng = np.random.default_rng(3)
    smooth = np.clip(180 + rng.normal(0, 4, (size, size)), 0, 255).astype(np.uint8)
    grooved = smooth.copy()
    cv2.line(grooved, (20, size // 2), (size - 20, size // 2), 120, 7)
    return smooth, grooved, np.ones((size, size), bool)


def test_absolute_response_separates_smooth_skin_from_a_real_groove():
    """The property the percentile route cannot have: featureless skin scores
    near zero on an ABSOLUTE scale instead of being renormalised up to look
    like a finding."""
    from ai3dskin.analysis.wrinkles import absolute_ridge_response

    smooth, grooved, m = _smooth_and_grooved()
    sig = (2.0, 4.0)
    lo = absolute_ridge_response(smooth, m, sig).max()
    hi = absolute_ridge_response(grooved, m, sig).max()
    assert hi > 5 * lo, f"no separation: smooth={lo:.2f} grooved={hi:.2f}"


def test_percentile_route_fires_on_smooth_skin_but_absolute_route_does_not():
    """Pins the actual bug: the same featureless input yields a mask either
    way, but only the absolute route can answer 'nothing here'."""
    from ai3dskin.analysis.wrinkles import (absolute_ridge_response, hysteresis_mask,
                                    multiscale_ridge_response)

    smooth, _, m = _smooth_and_grooved()
    relative = hysteresis_mask(multiscale_ridge_response(smooth, face_mask=m,
                                                          sigmas_px=(2.0, 4.0)), m)
    assert relative.any(), "guard: the relative route is expected to fire here"
    absolute = absolute_ridge_response(smooth, m, (2.0, 4.0)) > 40.0
    assert not absolute.any(), "smooth skin must score below an absolute bar"


def test_detect_lines_absolute_route_reports_nothing_on_smooth_skin():
    from ai3dskin.analysis.wrinkles import detect_lines

    smooth, _, m = _smooth_and_grooved()
    zones = {"forehead": m}
    assert detect_lines(smooth, m, zones, sigmas_px=(2.0, 4.0),
                        absolute_threshold=40.0) == []


def test_detect_lines_absolute_route_still_finds_a_real_groove():
    from ai3dskin.analysis.wrinkles import detect_lines

    _, grooved, m = _smooth_and_grooved()
    lines = detect_lines(grooved, m, {"forehead": m}, sigmas_px=(2.0, 4.0),
                          absolute_threshold=40.0, min_length_mm=0.5)
    assert lines, "the planted groove must survive the absolute bar"


def test_absolute_threshold_requires_explicit_sigmas():
    """Auto-scaled sigmas are derived from image size — the very relative
    reasoning the absolute route exists to avoid."""
    from ai3dskin.analysis.wrinkles import detect_lines

    smooth, _, m = _smooth_and_grooved()
    with pytest.raises(ValueError, match="sigmas_px"):
        detect_lines(smooth, m, {"forehead": m}, absolute_threshold=40.0)


def test_close_gaps_oriented_bridges_along_the_grain_not_across_it():
    from ai3dskin.analysis.wrinkles import close_gaps_oriented

    m = np.zeros((90, 90), bool)
    # a broken HORIZONTAL line (gap at col 40) and, well clear of it, a broken
    # VERTICAL line (gap at row 40) — the two never touch, so each gap tests
    # only its own orientation
    m[40, 10:35] = True; m[40, 45:70] = True
    m[10:35, 85] = True; m[45:70, 85] = True
    closed = close_gaps_oriented(m, orientation_deg=0.0, length_px=20)
    assert closed[40, 40], "collinear horizontal gap should be bridged"
    assert not closed[40, 85], "the perpendicular gap must be left alone"


def test_link_collinear_paths_rejoins_one_wrinkle_and_refuses_a_corner():
    from ai3dskin.analysis.wrinkles import link_collinear_paths

    a = [(50, c) for c in range(10, 40)]
    b = [(50, c) for c in range(46, 76)]              # same line, small gap
    corner = [(r, 76) for r in range(50, 80)]         # meets b at 90 degrees
    out = link_collinear_paths([a, b, corner], max_gap_px=12, max_angle_deg=30)
    lens = sorted(len(p) for p in out)
    assert lens[-1] >= len(a) + len(b), "the two halves should have merged"
    assert len(out) == 2, f"the corner must stay separate, got {len(out)} paths"


def test_link_collinear_paths_is_deterministic():
    from ai3dskin.analysis.wrinkles import link_collinear_paths

    ps = [[(50, c) for c in range(10, 40)], [(50, c) for c in range(46, 76)]]
    assert link_collinear_paths(ps, max_gap_px=12) == link_collinear_paths(ps, max_gap_px=12)


def test_min_skin_ratio_drops_a_line_drawn_along_hair():
    """Live evidence: the detector traced the lower LASH LINE and reported it
    as an infraorbital wrinkle. Lashes are darker than any skin, so a line
    sitting on them is hair — regardless of how strong a ridge it makes."""
    from ai3dskin.analysis.wrinkles import detect_lines

    rng = np.random.default_rng(5)
    img = np.clip(180 + rng.normal(0, 4, (200, 200)), 0, 255).astype(np.uint8)
    cv2.line(img, (20, 100), (180, 100), 20, 7)      # a very dark "lash" band
    m = np.ones((200, 200), bool)

    kw = dict(sigmas_px=(2.0, 4.0), absolute_threshold=40.0, min_length_mm=0.5)
    assert detect_lines(img, m, {"periorbital_left": m}, **kw), (
        "guard: without the skin gate this dark band is detected")
    assert detect_lines(img, m, {"periorbital_left": m},
                         min_skin_ratio=0.45, **kw) == []


def test_min_skin_ratio_keeps_a_normal_skin_groove():
    """The gate must not cost real wrinkles — a groove is darker than its
    surroundings but nowhere near as dark as hair."""
    from ai3dskin.analysis.wrinkles import detect_lines

    rng = np.random.default_rng(6)
    img = np.clip(180 + rng.normal(0, 4, (200, 200)), 0, 255).astype(np.uint8)
    cv2.line(img, (20, 100), (180, 100), 120, 7)     # an ordinary skin groove
    m = np.ones((200, 200), bool)
    assert detect_lines(img, m, {"forehead": m}, sigmas_px=(2.0, 4.0),
                         absolute_threshold=40.0, min_length_mm=0.5,
                         min_skin_ratio=0.45), "a real groove must survive"


def test_min_skin_ratio_is_relative_so_a_shadowed_face_is_not_blinded():
    """An absolute grey cut-off would delete the shadowed side's real
    wrinkles (measured at grey 72-98 on a real scan) while keeping the lit
    side's (115-170). Scaling by the face's own median keeps both."""
    from ai3dskin.analysis.wrinkles import detect_lines

    rng = np.random.default_rng(7)
    dark_face = np.clip(90 + rng.normal(0, 3, (200, 200)), 0, 255).astype(np.uint8)
    cv2.line(dark_face, (20, 100), (180, 100), 60, 7)
    m = np.ones((200, 200), bool)
    assert detect_lines(dark_face, m, {"periorbital_left": m}, sigmas_px=(2.0, 4.0),
                         absolute_threshold=15.0, min_length_mm=0.5,
                         min_skin_ratio=0.45), (
        "a groove on a dimly-lit face is still a groove")


# ═══════════════════════════════════════════════════════════════════════
# Shallow furrows — the early lines a ridge filter cannot see
# ═══════════════════════════════════════════════════════════════════════
#
# Live evidence: a clinician pointed at two faint horizontal furrows on a
# forehead the ridge detector reported as completely clean. Mapping the
# horizontal ridge response over that forehead returned the hairline, the
# brows and pore speckle — nothing at the furrows, at every scale from
# 0.4 mm to 9 mm. A Frangi filter keys on transverse CURVATURE, and a broad
# shallow undulation is exactly the shape that has none. Category error, not
# a threshold: hence a second detector.

PPM = 15.1        # atlas px per mm, measured on a real 4096 scan


def _shallow_furrow(size=400, depth=7.0, width_px=18.0, vertical=False, seed=1):
    """A broad, shallow, low-amplitude undulation — NOT a sharp groove."""
    rng = np.random.default_rng(seed)
    img = np.clip(180 + rng.normal(0, 4, (size, size)), 0, 255)
    yy, xx = np.mgrid[0:size, 0:size]
    axis = xx if vertical else yy
    img = img - depth * np.exp(-((axis - size // 2) ** 2) / (2 * width_px ** 2))
    return np.clip(img, 0, 255).astype(np.uint8), np.ones((size, size), bool)


def test_ridge_pass_cannot_see_a_shallow_furrow_but_the_shallow_pass_can():
    """The whole reason the second detector exists — pins both halves, so a
    future 'simplification' back to one detector fails loudly."""
    from ai3dskin.analysis.wrinkles import (ABSOLUTE_RIDGE_THRESHOLD, detect_lines,
                                    detect_shallow_furrows, sigmas_for_widths_mm)

    img, m = _shallow_furrow()
    assert detect_lines(img, m, {"forehead": m},
                        sigmas_px=sigmas_for_widths_mm(PPM),
                        absolute_threshold=ABSOLUTE_RIDGE_THRESHOLD,
                        min_length_mm=4.0) == []
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM)


def test_shallow_pass_reports_nothing_on_featureless_skin():
    """It must stay capable of saying 'nothing here' — the property whose
    absence made the original detector invent wrinkles on smooth skin."""
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    rng = np.random.default_rng(2)
    img = np.clip(180 + rng.normal(0, 4, (400, 400)), 0, 255).astype(np.uint8)
    m = np.ones((400, 400), bool)
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM) == []


def test_shallow_pass_rejects_a_blob_because_a_furrow_is_elongated():
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    rng = np.random.default_rng(3)
    img = np.clip(180 + rng.normal(0, 4, (400, 400)), 0, 255)
    yy, xx = np.mgrid[0:400, 0:400]
    img = img - 9 * np.exp(-(((yy - 200) ** 2 + (xx - 200) ** 2)) / (2 * 30.0 ** 2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    m = np.ones((400, 400), bool)
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM) == []


def test_shallow_pass_uses_the_expected_direction():
    """The directional smear is what separates a real furrow from undirected
    speckle — so a furrow running the WRONG way for its region is not one."""
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    img, m = _shallow_furrow(vertical=True)
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM,
                                   orientation_deg=0.0) == []
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM,
                                   orientation_deg=90.0)


def test_shallow_furrow_severity_is_capped_because_they_are_shallow():
    """Reporting an emerging line as an established fold would misinform the
    consultation in the direction that costs trust."""
    from ai3dskin.analysis.wrinkles import SHALLOW_FURROW_MAX_SEVERITY, detect_shallow_furrows

    img, m = _shallow_furrow(depth=40.0)          # exaggerated on purpose
    for ln in detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM):
        assert ln.severity <= SHALLOW_FURROW_MAX_SEVERITY


def test_shallow_furrows_are_named_and_json_safe_like_any_other_line():
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    img, m = _shallow_furrow()
    lines = detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM)
    assert lines
    ln = lines[0]
    assert ln.name == "Forehead lines" and ln.name_vi == "Nếp nhăn trán"
    assert ln.zone == "forehead" and ln.severity_source == "response"
    import json
    from dataclasses import asdict
    json.dumps(asdict(ln))                         # numpy scalars would break here


def test_shallow_pass_is_deterministic():
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    img, m = _shallow_furrow()
    a = detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM)
    b = detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM)
    assert a == b


def test_percentile_alone_would_fire_on_smooth_skin_the_depth_floor_stops_it():
    """Regression guard for a trap this detector fell into once already.

    The percentile is a RELATIVE gate: 'the darkest 10%' always selects
    something, whatever the region contains. Raising it from 6 to 10 to reach
    a real forehead furrow immediately made featureless skin report one too —
    the same flaw that made the original ridge detector invent wrinkles on a
    smooth forehead. The absolute depth floor is what actually decides, so the
    percentile can be loosened for sensitivity without giving that up.
    """
    from ai3dskin.analysis.wrinkles import detect_shallow_furrows

    rng = np.random.default_rng(2)
    flat = np.clip(180 + rng.normal(0, 4, (400, 400)), 0, 255).astype(np.uint8)
    m = np.ones((400, 400), bool)

    # generous percentile AND no depth floor -> the relative gate fires
    assert detect_shallow_furrows(flat, m, {"forehead": m}, px_per_mm=PPM,
                                   percentile=25.0, min_depth_grey=0.0)
    # the depth floor is what makes "nothing here" expressible
    assert detect_shallow_furrows(flat, m, {"forehead": m}, px_per_mm=PPM,
                                   percentile=25.0) == []


def test_depth_floor_keeps_a_real_furrow_it_only_removes_noise():
    from ai3dskin.analysis.wrinkles import SHALLOW_FURROW_MIN_DEPTH_GREY, detect_shallow_furrows

    img, m = _shallow_furrow(depth=7.0)
    assert detect_shallow_furrows(img, m, {"forehead": m}, px_per_mm=PPM), (
        f"a 7-grey furrow must clear the {SHALLOW_FURROW_MIN_DEPTH_GREY} floor")


# ═══════════════════════════════════════════════════════════════════════
# The nasolabial fold — anchored, not searched
# ═══════════════════════════════════════════════════════════════════════
#
# Live evidence: a free search over the cheek ZONE labelled a mid-cheek line
# "nasolabial fold" several centimetres from the real fold, and a clinician
# rejected it. The signal was never the problem — measured on a real scan the
# fold's corridor carries 2.2-2.4x the ridge response of the cheek beside it —
# the SEARCH SPACE was. These pin the properties that fixes it.


#: Scale for the fold fixtures. Chosen so the scene covers a FACE-sized area
#: (1024 px / 4 px per mm = 256 mm) — at the atlas's own 15 px/mm a 1024 px
#: fixture would be 68 mm across and the 9 mm corridor would span a third of
#: it, so a path could satisfy the corridor while being nowhere near the fold.
FOLD_PPM = 4.0


def _fold_scene(size=1024, put_groove=True, seed=4):
    """A synthetic cheek with (optionally) one diagonal fold where the
    anchors say a nasolabial fold belongs."""
    rng = np.random.default_rng(seed)
    img = np.clip(180 + rng.normal(0, 4, (size, size)), 0, 255)
    if put_groove:
        for t in np.linspace(0, 1, 600):
            u = 0.4504 + (0.4252 - 0.4504) * t
            v = 0.4856 + (0.5711 - 0.4856) * t
            c = int(u * (size - 1)); r = int((1 - v) * (size - 1))
            cv2.circle(img, (c, r), int(1.0 * FOLD_PPM), 120, -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.5 * FOLD_PPM / 2)
    return np.clip(img, 0, 255).astype(np.uint8), np.ones((size, size), bool)


def test_nasolabial_is_found_where_the_anatomy_says_it_is():
    from ai3dskin.analysis.wrinkles import detect_nasolabial_folds

    img, m = _fold_scene()
    folds = detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM,
                                     anchors={'cheek_right':
                                              ((0.4504, 0.4856), (0.4409, 0.5257),
                                               (0.4252, 0.5711))})
    assert len(folds) == 1
    assert folds[0].name == 'Nasolabial fold' and folds[0].name_vi == 'Rãnh mũi má'
    assert folds[0].zone == 'cheek_right'


def test_nasolabial_reports_nothing_on_a_cheek_with_no_fold():
    """The gate is calibrated against a control corridor on plain cheek, so a
    smooth face must come back empty rather than being handed the strongest
    thing in the corridor."""
    from ai3dskin.analysis.wrinkles import detect_nasolabial_folds

    img, m = _fold_scene(put_groove=False)
    assert detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM) == []


def test_nasolabial_returns_at_most_one_fold_per_side():
    """Anatomy has one fold per side. A detector that can return a family of
    them is a detector that will eventually draw a family."""
    from ai3dskin.analysis.wrinkles import NASOLABIAL_UV_ANCHORS, detect_nasolabial_folds

    img, m = _fold_scene()
    folds = detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM)
    zones = [f.zone for f in folds]
    assert len(zones) == len(set(zones))
    assert set(zones) <= set(NASOLABIAL_UV_ANCHORS)


def test_nasolabial_path_is_continuous_and_stays_in_its_corridor():
    """The seam search runs end to end through the corridor, so the result is
    one connected line that cannot wander onto mid-cheek — the actual failure
    this replaces."""
    from ai3dskin.analysis.wrinkles import (NASOLABIAL_CORRIDOR_MM, NASOLABIAL_UV_ANCHORS,
                                    detect_nasolabial_folds)

    img, m = _fold_scene()
    folds = detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM)
    assert folds
    anchors = np.array(NASOLABIAL_UV_ANCHORS[folds[0].zone])
    path = np.array(folds[0].path_uv)
    assert len(path) >= 8, 'a fold should be a path, not a couple of points'

    def dist_to_polyline(p: np.ndarray) -> float:
        """Distance to the anchor LINE, not to its vertices — a point halfway
        along a segment is legitimately far from either end."""
        best = np.inf
        for a, b in zip(anchors, anchors[1:]):
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best

    half_uv = (NASOLABIAL_CORRIDOR_MM / 2.0) * FOLD_PPM / 1023.0   # in UV
    for p in path:
        assert dist_to_polyline(p) < half_uv * 1.5, f'path point {p} left its corridor'


def test_nasolabial_is_deterministic():
    from ai3dskin.analysis.wrinkles import detect_nasolabial_folds

    img, m = _fold_scene()
    assert (detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM)
            == detect_nasolabial_folds(img, m, {}, px_per_mm=FOLD_PPM))


# ── two wrinkles never cross, and one wrinkle never turns a corner ─────────
#
# Live evidence: the crow's feet rendered as an X over the outer canthus (one
# crossing pair on EACH side) and one line came back visibly hooked. Both are
# anatomically impossible — crow's feet radiate from the canthus, and a
# wrinkle follows a muscle line rather than turning a corner — and neither is
# catchable by looking at a line on its own: the crossing is a property of the
# PAIR, and the hook only shows against the line's own smooth neighbours.


def _wl(zone, pts, conf=0.8, length=10.0):
    from ai3dskin.analysis.wrinkles import WrinkleLine, line_id
    p = tuple((float(u), float(v)) for u, v in pts)
    return WrinkleLine(id=line_id(zone, p), name='x', name_vi='x', slug='x',
                        zone=zone, path_uv=p, length=length, length_units='mm',
                        width=None, width_units=None, orientation_deg=0.0,
                        depth_mean=None, depth_max=None, depth_units=None,
                        severity=2.0, severity_source='response',
                        confidence=conf, dynamic=False, bands_provisional=True)


def test_crossing_lines_keep_the_stronger_one():
    from ai3dskin.analysis.wrinkles import drop_crossing_lines

    weak = _wl('periorbital_left', [(0.0, 0.0), (1.0, 1.0)], conf=0.3, length=5.0)
    strong = _wl('periorbital_left', [(0.0, 1.0), (1.0, 0.0)], conf=0.9, length=20.0)
    out = drop_crossing_lines([weak, strong])
    assert [ln.id for ln in out] == [strong.id]


def test_crossing_rule_is_scoped_to_one_zone():
    """Two lines in DIFFERENT regions may overlap in UV without either being
    wrong — the rule is about wrinkles sharing a piece of anatomy."""
    from ai3dskin.analysis.wrinkles import drop_crossing_lines

    a = _wl('periorbital_left', [(0.0, 0.0), (1.0, 1.0)])
    b = _wl('forehead', [(0.0, 1.0), (1.0, 0.0)])
    assert len(drop_crossing_lines([a, b])) == 2


def test_parallel_lines_are_both_kept():
    from ai3dskin.analysis.wrinkles import drop_crossing_lines

    a = _wl('forehead', [(0.0, 0.40), (1.0, 0.40)])
    b = _wl('forehead', [(0.0, 0.60), (1.0, 0.60)])
    assert len(drop_crossing_lines([a, b])) == 2


def test_a_hooked_line_is_dropped_but_a_gently_curved_one_is_kept():
    from ai3dskin.analysis.wrinkles import drop_kinked_lines, line_max_turn_deg

    t = np.linspace(0, 1, 60)
    gentle = _wl('forehead', np.stack([t, 0.5 + 0.02 * np.sin(t * np.pi)], 1))
    hook = _wl('periorbital_left',
               np.stack([np.concatenate([t[:30] * 0.5, np.full(30, 0.25)]),
                         np.concatenate([np.full(30, 0.5), 0.5 - t[:30] * 0.5])], 1))
    assert line_max_turn_deg(hook.path_uv) > 45.0
    assert line_max_turn_deg(gentle.path_uv) < 45.0
    kept = [ln.id for ln in drop_kinked_lines([gentle, hook])]
    assert kept == [gentle.id]


# ── trace_polylines_straight: a wrinkle survives the crossings on real skin ──
#
# These pin the ONE property that made the detector fail on wrinkled faces:
# a long line crossed by short noise branches must come back as one long
# line. `trace_polylines` is asserted to FAIL it, so the contrast is in the
# suite and not just in a commit message.


def _crossed_line(n_cross: int = 8, length: int = 240, arm: int = 6) -> np.ndarray:
    """A horizontal skeleton line with `n_cross` short vertical branches
    crossing it — the shape a real groove takes through micro-crease
    texture. All 1px, already skeleton-thin."""
    sk = np.zeros((64, length + 40), dtype=bool)
    r0 = 32
    sk[r0, 20:20 + length] = True
    for i in range(n_cross):
        c = 20 + int((i + 1) * length / (n_cross + 1))
        sk[r0 - arm:r0 + arm + 1, c] = True
    return sk


def _longest_mm(paths, ppm: float = 1.0) -> float:
    if not paths:
        return 0.0
    return max(float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())
               for p in paths if len(p) > 1) / ppm


def test_split_at_junction_tracer_destroys_a_crossed_wrinkle():
    """The failure, pinned: the old tracer turns one 240px line into stubs
    no longer than the gap between crossings."""
    sk = _crossed_line(n_cross=8, length=240)
    paths = W.trace_polylines(sk)
    assert _longest_mm(paths) < 240 / 8 * 1.5, "old tracer must fragment at crossings"


def test_straight_tracer_walks_through_crossings():
    """The fix: the same skeleton comes back with ONE polyline spanning the
    whole groove, and the branches as their own short lines."""
    sk = _crossed_line(n_cross=8, length=240)
    paths = W.trace_polylines_straight(sk)
    assert _longest_mm(paths) >= 240 * 0.97
    # Every skeleton pixel is visited, and no EDGE twice. Counted as edges
    # rather than Euclidean length: the 8-connected crossings introduce
    # diagonal steps of length sqrt(2), so a length total over-counts even
    # when the walk is exactly right.
    edges = set()
    visited = set()
    for p in paths:
        visited.update(p)
        for a, b in zip(p, p[1:]):
            e = frozenset((a, b))
            assert e not in edges, f"edge {tuple(e)} walked twice"
            edges.add(e)
    assert visited == set(zip(*np.nonzero(sk)))


def test_straight_tracer_stops_at_a_real_corner():
    """The turn limit is what stops a side branch being welded on: an L is
    two lines, not one."""
    sk = np.zeros((80, 80), dtype=bool)
    sk[40, 10:60] = True          # horizontal
    sk[10:40, 59] = True          # vertical, meeting at (40, 59)
    paths = W.trace_polylines_straight(sk, max_turn_deg=50.0)
    longest = _longest_mm(paths)
    assert 45 <= longest <= 52, f"an L must not be walked as one 80px line (got {longest})"


def test_straight_tracer_is_deterministic():
    sk = _crossed_line(n_cross=5, length=120)
    a = W.trace_polylines_straight(sk)
    b = W.trace_polylines_straight(sk)
    assert a == b


# ── detect_lines_photo: the 2D path, end to end ─────────────────────────────


def _photo_fixture(h: int = 400, w: int = 400, ppm: float = 10.0):
    """A flat-skin photo (grey 150, mild noise) with one drawn 12mm groove
    crossed by 6 short branches, a face mask, one zone covering the face,
    and an identity-ish pixel->UV map. The groove is 4 px = 0.4 mm wide:
    a 2 px stroke would be 0.2 mm, narrower than the narrowest groove the
    detector is built for and rightly rejected as a hair."""
    rng = np.random.default_rng(3)
    photo = np.full((h, w), 150.0) + rng.normal(0, 2.0, (h, w))
    r0 = h // 2
    cv2.line(photo, (100, r0), (100 + int(12 * ppm), r0), 70, 4)    # the groove
    for i in range(6):
        c = 100 + int((i + 1) * 12 * ppm / 7)
        cv2.line(photo, (c, r0 - 8), (c, r0 + 8), 110, 1)          # crease noise
    photo = np.clip(photo, 0, 255)
    face = np.zeros((h, w), dtype=bool); face[40:-40, 40:-40] = True
    zones = {"forehead": face.copy()}
    def px_to_uv(x: float, y: float):
        return (x / (w - 1), 1.0 - y / (h - 1))
    return photo, face, zones, px_to_uv


def test_detect_lines_photo_finds_the_crossed_groove_as_one_line():
    photo, face, zones, px_to_uv = _photo_fixture()
    lines = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                 pixel_to_uv=px_to_uv, min_length_mm=4.0)
    assert lines, "the drawn 12mm groove must be found"
    longest = max(lines, key=lambda ln: ln.length)
    assert longest.length == pytest.approx(12.0, abs=1.5)
    assert longest.length_units == "mm"
    assert longest.zone == "forehead"
    assert longest.severity_source == "response"
    assert longest.depth_mean is None, "no mesh: the 2D path never invents a depth"
    assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in longest.path_uv)


def test_detect_lines_photo_drops_a_line_with_no_surface():
    """A point that maps nowhere is skipped; a line left with too few mapped
    points is dropped whole rather than drawn as a 2-point stub."""
    photo, face, zones, _ = _photo_fixture()
    lines = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                 pixel_to_uv=lambda x, y: None, min_length_mm=4.0)
    assert lines == []


def test_detect_lines_photo_is_deterministic():
    photo, face, zones, px_to_uv = _photo_fixture()
    a = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0, pixel_to_uv=px_to_uv)
    b = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0, pixel_to_uv=px_to_uv)
    assert [dataclasses.asdict(x) for x in a] == [dataclasses.asdict(x) for x in b]


def test_valley_depth_on_a_ridge_is_undeterminable_not_zero():
    """A line sitting on a RIDGE of the smoothed mesh — convex geometry with
    no groove in it — must report NaN, never 0.0.

    The old clamp `max(0.0, signed)` made such a point look MEASURED at depth
    zero, which `line_depths` then averaged into `depth_mean == 0.0` and
    `to_line_severity` turned into a forced severity of 1.0. On a real capture
    half the depth-sourced lines were exactly that. A FLAME fit is convex
    wherever the real groove is absent from it, so this is the common case.
    """
    # Carve the groove NEGATIVE: a ridge, not a valley.
    verts, faces, vertex_uv = _grid_mesh(groove_depth=-0.3, groove_sigma=0.6)
    line_uv = np.stack([np.full(15, 0.5), np.linspace(0.2, 0.8, 15)], axis=1)
    idx, _ = W._nearest_vertices_by_uv(line_uv, vertex_uv)
    pts = verts[idx]
    depths = W.valley_depth_at_points(verts, faces, pts, pts,
                                       smooth_radius=6.0, exclude_radius=2.0)
    assert np.isnan(depths).all(), "a ridge has no valley depth to report"
    # ...and so the line falls through to the response route with NO depth,
    # rather than carrying a fabricated 0.0 that forces severity 1.0.
    mean, mx, units = W.line_depths(line_uv, verts, faces, vertex_uv,
                                    smooth_radius=6.0, exclude_radius=2.0,
                                    factor_mm_per_unit=1.0)
    assert (mean, mx, units) == (None, None, None)


def test_detect_lines_photo_accepts_the_rgb_photo_the_stage_hands_it():
    """`stage.py` passes `mode_images[MODE_PPL]` — an HxWx3 uint8 RGB array,
    never greyscale. The detector must read it through `to_gray_u8` like
    every other photo-space detector, and find the same groove it finds on
    the greyscale version."""
    photo, face, zones, px_to_uv = _photo_fixture()
    rgb = np.stack([photo, photo, photo], axis=-1).astype(np.uint8)
    grey_lines = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                      pixel_to_uv=px_to_uv, min_length_mm=4.0)
    rgb_lines = W.detect_lines_photo(rgb, face, zones, px_per_mm=10.0,
                                     pixel_to_uv=px_to_uv, min_length_mm=4.0)
    assert rgb_lines, "the RGB input must produce lines"
    assert max(l.length for l in rgb_lines) == pytest.approx(
        max(l.length for l in grey_lines), abs=0.5)


# ── photo-path physical gates ────────────────────────────────────────────


def _flat(h=400, w=400, level=150.0, seed=3):
    rng = np.random.default_rng(seed)
    return np.full((h, w), level) + rng.normal(0, 2.0, (h, w))


def _horizontal_path(r, c0, c1, n=25):
    return np.stack([np.full(n, float(r)), np.linspace(c0, c1, n)], axis=1)


def test_groove_profile_tells_a_valley_from_a_step_edge():
    """A wrinkle is darker than BOTH flanks; a boundary is darker than one."""
    ppm = 10.0
    valley = _flat()
    cv2.line(valley, (100, 200), (300, 200), 90, 6)
    depth, width = W.groove_profile(valley, _horizontal_path(200, 110, 290), px_per_mm=ppm)
    assert depth > W.GROOVE_MIN_DEPTH_FRAC
    assert width == pytest.approx(0.6, abs=0.15)

    step = _flat()
    step[200:, :] = 40.0                 # skin above, background below
    # the ridge filter's halo sits a pixel or two inside the bright side
    depth_s, _ = W.groove_profile(step, _horizontal_path(198, 110, 290), px_per_mm=ppm)
    assert depth_s < W.GROOVE_MIN_DEPTH_FRAC


def test_groove_profile_measures_the_core_width_not_the_filter_sigma():
    ppm = 10.0
    # `cv2.line` thickness t covers t..t+1 rows, so bands rather than points;
    # what matters is that a 1 px hair reads under the 0.3 mm floor and a
    # 4 px groove reads over it, and that the number follows the stroke.
    for px, lo, hi in ((1, 0.05, 0.25), (4, 0.4, 0.65), (10, 0.95, 1.3)):
        img = _flat()
        cv2.line(img, (100, 200), (300, 200), 60, px)
        _, width = W.groove_profile(img, _horizontal_path(200, 110, 290), px_per_mm=ppm)
        assert lo <= width <= hi, (px, width)


def test_detect_lines_photo_rejects_a_step_edge_as_not_a_groove():
    """The face/background boundary is the strongest 'ridge' in any photo.
    The both-flanks test, and only that test, removes it."""
    ppm = 10.0
    photo = _flat()
    photo[220:, :] = 40.0
    face = np.zeros(photo.shape, bool); face[40:-40, 40:-40] = True
    zones = {"forehead": face.copy()}
    px_to_uv = lambda x, y: (x / 399.0, 1.0 - y / 399.0)
    gated = W.detect_lines_photo(photo, face, zones, px_per_mm=ppm, pixel_to_uv=px_to_uv,
                                 min_length_mm=4.0, min_skin_ratio=None)
    assert gated == []
    ungated = W.detect_lines_photo(photo, face, zones, px_per_mm=ppm, pixel_to_uv=px_to_uv,
                                   min_length_mm=4.0, min_skin_ratio=None,
                                   groove_min_depth_frac=None, min_core_width_mm=None,
                                   hair_density_max=None)
    assert ungated, "without the gate the boundary halo IS traced — the gate must be what removes it"


def test_detect_lines_photo_rejects_a_single_hair_by_width():
    ppm = 10.0
    photo = _flat()
    # 12 mm long, 0.1 mm wide, grey 90: a real hair reads 0.4-0.6 of skin
    # after the optics' blur — ABOVE the skin-brightness floor (0.45 x 150),
    # which is why that older gate does not catch it and this one must.
    cv2.line(photo, (100, 200), (220, 200), 90, 1)
    face = np.zeros(photo.shape, bool); face[40:-40, 40:-40] = True
    zones = {"forehead": face.copy()}
    px_to_uv = lambda x, y: (x / 399.0, 1.0 - y / 399.0)
    kw = {"px_per_mm": ppm, "pixel_to_uv": px_to_uv, "min_length_mm": 4.0, "hair_density_max": None}
    assert W.detect_lines_photo(photo, face, zones, **kw) == []
    assert W.detect_lines_photo(photo, face, zones, min_core_width_mm=None, **kw), \
        "the hair is traced without the width gate"


def _hatched(photo, x0, x1, y0, y1, n=260, seed=7):
    """Dense short dark hairs at random orientations — a beard."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        cx, cy = rng.integers(x0, x1), rng.integers(y0, y1)
        a = rng.uniform(0, np.pi); L = rng.integers(8, 20)
        dx, dy = int(L * np.cos(a)), int(L * np.sin(a))
        cv2.line(photo, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), 45, 1)


def test_detect_lines_photo_rejects_a_groove_through_hair_covered_skin():
    """Skin under a beard is not assessable. The same 0.4 mm groove is
    reported on bare skin and dropped inside hatching."""
    ppm = 10.0
    photo = _flat()
    _hatched(photo, 60, 340, 60, 340)
    cv2.line(photo, (100, 200), (300, 200), 70, 4)
    face = np.zeros(photo.shape, bool); face[40:-40, 40:-40] = True
    zones = {"chin": face.copy()}
    px_to_uv = lambda x, y: (x / 399.0, 1.0 - y / 399.0)
    kw = {"px_per_mm": ppm, "pixel_to_uv": px_to_uv, "min_length_mm": 4.0}
    dens = W.hair_region_density(photo, face, px_per_mm=ppm)
    assert dens is not None and float(np.median(dens[190:210, 110:290])) > W.HAIR_REGION_DENSITY_MAX
    assert W.detect_lines_photo(photo, face, zones, **kw) == []
    assert any(ln.length > 8 for ln in
               W.detect_lines_photo(photo, face, zones, hair_density_max=None, **kw)), \
        "the groove itself is traceable — only the regional gate removes it"

    bare = _flat()
    cv2.line(bare, (100, 200), (300, 200), 70, 4)
    lines = W.detect_lines_photo(bare, face, zones, **kw)
    assert lines and max(ln.length for ln in lines) == pytest.approx(20.0, abs=1.5)


def test_hair_region_density_is_none_when_a_hair_is_subpixel():
    """At 2 px/mm a 0.15 mm hair is a third of a pixel: the gate cannot be
    evaluated and must say so rather than fill the groove itself."""
    photo = _flat()
    face = np.ones(photo.shape, bool)
    assert W.hair_region_density(photo, face, px_per_mm=2.0) is None
    assert W.hair_region_density(photo, face, px_per_mm=10.0) is not None


def test_detect_lines_photo_reports_relative_lengths_for_a_nominal_scale():
    photo, face, zones, px_to_uv = _photo_fixture()
    lines = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                 pixel_to_uv=px_to_uv, min_length_mm=4.0, metric=False)
    assert lines
    assert {ln.length_units for ln in lines} == {"relative"}
    assert {ln.width_units for ln in lines if ln.width is not None} <= {"relative"}
    metric = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                  pixel_to_uv=px_to_uv, min_length_mm=4.0)
    assert {ln.length_units for ln in metric} == {"mm"}
    # same numbers either way — the label is the only thing a nominal scale changes
    assert sorted(ln.length for ln in lines) == pytest.approx(sorted(ln.length for ln in metric))


# ── corners: split in photo space, not dropped ───────────────────────────


def test_split_at_corners_cuts_an_l_into_two_straight_pieces():
    horiz = [(200.0, 100.0 + 4.0 * i) for i in range(30)]          # 30 samples east
    vert = [(200.0 - 4.0 * i, horiz[-1][1]) for i in range(1, 25)]  # then north
    pieces = W.split_at_corners(horiz + vert, max_turn_deg=45.0, span=6)
    assert len(pieces) == 2
    assert all(W.line_max_turn_deg(p, span=6) <= 45.0 for p in pieces)
    assert len(pieces[0]) >= 20 and len(pieces[1]) >= 15
    straight = [(200.0, 100.0 + 4.0 * i) for i in range(40)]
    assert len(W.split_at_corners(straight, max_turn_deg=45.0, span=6)) == 1


def test_detect_lines_photo_splits_a_hooked_line_instead_of_dropping_it():
    """An L-shaped groove: one traced path with a 90 deg corner. The atlas
    path's `drop_kinked_lines` would discard the whole thing; the photo
    path cuts it at the corner and reports the two straight grooves."""
    ppm = 10.0
    photo = _flat()
    cv2.line(photo, (100, 250), (250, 250), 70, 4)     # 15 mm east
    cv2.line(photo, (250, 250), (250, 130), 70, 4)     # 12 mm north
    face = np.zeros(photo.shape, bool); face[40:-40, 40:-40] = True
    zones = {"forehead": face.copy()}
    px_to_uv = lambda x, y: (x / 399.0, 1.0 - y / 399.0)
    lines = W.detect_lines_photo(photo, face, zones, px_per_mm=ppm, pixel_to_uv=px_to_uv,
                                 min_length_mm=4.0, hair_density_max=None)
    assert len(lines) == 2, [ln.length for ln in lines]
    lengths = sorted(ln.length for ln in lines)
    assert lengths[0] == pytest.approx(12.0, abs=2.5) and lengths[1] == pytest.approx(15.0, abs=2.5)
    for ln in lines:
        assert W.line_max_turn_deg(ln.path_uv) <= W.MAX_LINE_TURN_DEG
    assert W.drop_kinked_lines(lines) == lines


# ── the FINE tier ────────────────────────────────────────────────────────


def test_tier_defaults_to_wrinkle_for_every_existing_constructor():
    photo, face, zones, px_to_uv = _photo_fixture()
    lines = W.detect_lines_photo(photo, face, zones, px_per_mm=10.0,
                                 pixel_to_uv=px_to_uv, min_length_mm=4.0)
    assert lines and all(ln.tier == "wrinkle" for ln in lines)
    from dataclasses import asdict, fields
    assert fields(W.WrinkleLine)[-1].name == "tier", "trailing, so positional constructors survive"
    assert asdict(lines[0])["tier"] == "wrinkle"


def test_groove_profile_vectorised_matches_the_per_offset_reference():
    """The one-call interpolation must be BIT-identical to sampling each
    offset separately — that is the whole claim behind the speed-up."""
    from scipy.ndimage import map_coordinates
    ppm = 10.0
    img = _flat()
    cv2.line(img, (100, 200), (300, 200), 80, 5)
    cv2.line(img, (150, 120), (250, 280), 60, 3)
    path = np.stack([np.full(25, 200.0) + np.linspace(-3, 3, 25), np.linspace(110, 290, 25)], axis=1)
    got = W.groove_profile(img, path, px_per_mm=ppm)

    pts = path.astype(np.float64)
    tangent = np.gradient(pts, axis=0); tangent /= (np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    step = W.GROOVE_PROFILE_STEP_MM
    offs = np.arange(-W.GROOVE_PROFILE_HALF_MM, W.GROOVE_PROFILE_HALF_MM + 1e-9, step)
    g = img.astype(np.float64)
    ref = np.stack([map_coordinates(g, [pts[:, 0] + normal[:, 0] * o * ppm,
                                        pts[:, 1] + normal[:, 1] * o * ppm],
                                    order=1, mode="nearest") for o in offs], axis=1)
    rows = pts[:, 0][:, None] + normal[:, 0][:, None] * offs[None, :] * ppm
    cols = pts[:, 1][:, None] + normal[:, 1][:, None] * offs[None, :] * ppm
    vec = map_coordinates(g, [rows.ravel(), cols.ravel()], order=1, mode="nearest").reshape(rows.shape)
    assert np.array_equal(ref, vec), "vectorised sampling must be bit-identical"
    assert got is not None and got[0] > W.GROOVE_MIN_DEPTH_FRAC


def test_fine_pass_finds_the_line_the_coarse_pass_is_built_to_reject():
    """A 0.2 mm x 3 mm groove: narrower than the coarse width floor, shorter
    than its 4 mm length floor, fainter than its threshold. The coarse pass
    must NOT report it (that floor is what keeps hairs out of the coarse
    layer); the fine parameter set must, stamped `tier="fine"`."""
    ppm = 20.0                       # the device's real scale
    photo = _flat(h=600, w=600)
    # 20 short, faint, thin parallel lines — crepe under an eye
    for i in range(20):
        y = 200 + i * 12
        cv2.line(photo, (260, y), (260 + int(3.0 * ppm), y), 125, 4)   # 0.2 mm wide at 20 px/mm
    face = np.zeros(photo.shape, bool); face[40:-40, 40:-40] = True
    zones = {"periorbital_left": face.copy()}
    px_to_uv = lambda x, y: (x / 599.0, 1.0 - y / 599.0)
    coarse = W.detect_lines_photo(photo, face, zones, px_per_mm=ppm, pixel_to_uv=px_to_uv,
                                  min_length_mm=4.0, hair_density_max=None)
    assert coarse == [], "the coarse pass must stay blind to 0.2 mm x 3 mm crepe"
    fine = W.detect_lines_photo(
        photo, face, zones, px_per_mm=ppm, pixel_to_uv=px_to_uv,
        min_length_mm=W.FINE_LINE_MIN_LENGTH_MM,
        absolute_threshold=W.FINE_LINE_RIDGE_THRESHOLD,
        min_core_width_mm=W.FINE_LINE_MIN_CORE_WIDTH_MM,
        widths_mm=W.FINE_LINE_WIDTH_RANGE_MM,
        control_spacing_mm=W.FINE_LINE_CONTROL_SPACING_MM,
        min_control_points=W.FINE_LINE_MIN_CONTROL_POINTS,
        groove_flank_mm=W.FINE_LINE_GROOVE_FLANKS_MM,
        groove_centre_search_mm=W.FINE_LINE_GROOVE_CENTRE_SEARCH_MM,
        groove_width_flank_mm=W.FINE_LINE_GROOVE_WIDTH_FLANK_MM,
        groove_half_mm=W.FINE_LINE_GROOVE_HALF_MM,
        hair_density_max=None, tier="fine")
    assert len(fine) >= 15, f"expected the crepe rows, got {len(fine)}"
    assert all(ln.tier == "fine" for ln in fine)
    assert all(2.0 <= ln.length <= 4.0 for ln in fine), [round(ln.length, 1) for ln in fine]


def test_zone_aggregates_counts_fine_lines_beside_the_score_never_inside_it():
    coarse = [_wl("cheek_left", [(0.5, 0.5), (0.52, 0.5), (0.54, 0.5), (0.56, 0.5)], length=12.0)]
    fine = [_wl("cheek_left", [(0.6, 0.6), (0.605, 0.6), (0.61, 0.6)], length=2.0) for _ in range(50)]
    from dataclasses import replace
    fine = [replace(f, tier="fine", severity=5.0) for f in fine]
    areas = {"cheek_left": 2000.0, "forehead": 3000.0}
    without = W.zone_aggregates(coarse, ["cheek_left", "forehead"], zone_areas=areas)
    with_fine = W.zone_aggregates(coarse, ["cheek_left", "forehead"], zone_areas=areas, fine_lines=fine)
    for zid in ("cheek_left", "forehead"):
        for key in ("count", "total_length", "score", "extent", "burden"):
            assert without[zid][key] == with_fine[zid][key], (zid, key)
    assert with_fine["cheek_left"]["fine_count"] == 50
    assert with_fine["cheek_left"]["fine_total_length"] == 100.0
    assert with_fine["cheek_left"]["fine_density_per_cm2"] == pytest.approx(100.0 / 2000.0 * 100.0)
    assert with_fine["forehead"]["fine_count"] == 0 and with_fine["forehead"]["fine_density_per_cm2"] is None


# ── the fine tier's PERIORBITAL threshold map ────────────────────────────────

def test_periorbital_map_is_near_at_the_eye_and_the_base_beyond_the_radius():
    eye = np.zeros((200, 200), dtype=bool); eye[90:110, 90:110] = True
    m = W.periorbital_threshold_map(eye, px_per_mm=2.0, base=18.0, near=14.0, radius_mm=20.0)
    assert m is not None and m.shape == eye.shape
    assert np.allclose(m[eye], 14.0), "on the eye itself: near"
    assert np.isclose(m[100, 109], 14.0), "the eye's last pixel: near"
    assert np.isclose(m[100, 110], 14.1), "one px (of the 40 px radius) out: 14 + 4/40"
    assert np.isclose(m[100, 129], 16.0), "20 px = 10 mm of the 20 mm radius out: midway"
    assert np.allclose(m[100, 149:], 18.0), "at and beyond the radius (40 px): the base"
    assert np.allclose(m[:10, :], 18.0)
    assert np.all(np.diff(m[100, 110:150]) >= -1e-9), "one monotone ramp, no step"
    assert m.min() >= 14.0 and m.max() <= 18.0


def test_periorbital_map_is_none_without_eyes_or_without_anything_to_lower():
    none_eye = np.zeros((50, 50), dtype=bool)
    assert W.periorbital_threshold_map(none_eye, px_per_mm=2.0, base=18.0, near=14.0) is None
    eye = none_eye.copy(); eye[20:30, 20:30] = True
    assert W.periorbital_threshold_map(eye, px_per_mm=2.0, base=18.0, near=18.0) is None
    assert W.periorbital_threshold_map(eye, px_per_mm=2.0, base=18.0, near=20.0) is None
    assert W.periorbital_threshold_map(eye, px_per_mm=2.0, base=18.0, near=14.0, radius_mm=0.0) is None


def _fine_line_photo(seed=3, ppm=20.0):
    """A flat 150-grey photo with twelve 0.2 mm x 3 mm dark lines and mild
    noise; face = everything but a margin."""
    rng = np.random.default_rng(seed)
    photo = np.full((360, 360), 150.0) + rng.normal(0, 2.0, (360, 360))
    for i in range(12):
        r = 40 + i * 25; c0 = 60 + (i % 3) * 80
        photo[r:r + 4, c0:c0 + int(3.0 * ppm)] = 112.0
    photo = np.clip(photo, 0, 255)
    face = np.zeros(photo.shape, dtype=bool); face[10:-10, 10:-10] = True
    h, w = photo.shape
    return photo, face, (lambda x, y: (x / (w - 1), 1 - y / (h - 1)))


def _fine_kw(px_to_uv):
    return {"px_per_mm": 20.0, "pixel_to_uv": px_to_uv, "min_length_mm": W.FINE_LINE_MIN_LENGTH_MM,
            "min_core_width_mm": W.FINE_LINE_MIN_CORE_WIDTH_MM, "widths_mm": W.FINE_LINE_WIDTH_RANGE_MM,
            "control_spacing_mm": W.FINE_LINE_CONTROL_SPACING_MM,
            "min_control_points": W.FINE_LINE_MIN_CONTROL_POINTS,
            "groove_flank_mm": W.FINE_LINE_GROOVE_FLANKS_MM,
            "groove_centre_search_mm": W.FINE_LINE_GROOVE_CENTRE_SEARCH_MM,
            "groove_width_flank_mm": W.FINE_LINE_GROOVE_WIDTH_FLANK_MM,
            "groove_half_mm": W.FINE_LINE_GROOVE_HALF_MM, "tier": "fine"}


def test_detector_threshold_map_wiring_is_exact():
    """A constant map must trace exactly what the same single threshold
    traces, line for line, at both 12 and 18; the wrong shape is refused."""
    photo, face, px_to_uv = _fine_line_photo()
    kw = _fine_kw(px_to_uv)
    at_12 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=12.0, **kw)
    at_18 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=18.0, **kw)
    assert len(at_12) >= 10, len(at_12)
    via_map_12 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=18.0,
                                      threshold_map=np.full(photo.shape, 12.0), **kw)
    via_map_18 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=12.0,
                                      threshold_map=np.full(photo.shape, 18.0), **kw)
    assert via_map_12 == at_12
    assert via_map_18 == at_18
    assert all(ln.tier == "fine" for ln in via_map_12)
    with pytest.raises(ValueError):
        W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=18.0,
                             threshold_map=np.full((10, 10), 12.0), **kw)


def test_detector_threshold_map_lowers_only_where_it_says():
    """Lines under a 12 half of the map and an 18 half: the 12 half traces
    what 12 traces there, the 18 half what 18 traces there."""
    photo, face, px_to_uv = _fine_line_photo()
    kw = _fine_kw(px_to_uv)
    at_12 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=12.0, **kw)
    at_18 = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=18.0, **kw)
    m = np.full(photo.shape, 18.0); m[:180, :] = 12.0
    mixed = W.detect_lines_photo(photo, face, {"face": face}, absolute_threshold=18.0,
                                 threshold_map=m, **kw)
    top = lambda lines: sorted(ln.id for ln in lines if ln.path_uv[0][1] > 0.5)     # v > 0.5 = upper rows
    bottom = lambda lines: sorted(ln.id for ln in lines if ln.path_uv[0][1] <= 0.5)
    assert top(mixed) == top(at_12)
    assert bottom(mixed) == bottom(at_18)


def test_periorbital_constants_are_ordered():
    assert 0 < W.FINE_LINE_PERIORBITAL_THRESHOLD < W.FINE_LINE_RIDGE_THRESHOLD
    assert W.FINE_LINE_PERIORBITAL_RADIUS_MM > 0
