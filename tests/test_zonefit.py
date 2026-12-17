# SPDX-License-Identifier: Apache-2.0
"""texturing.zonefit — parser-channel geometric zoning.

Synthetic fixtures only (no MediaPipe, no real photo, no GPU) per the
project's testing convention: a superellipse "face" mask (closer to a real
jaw silhouette than a pure ellipse — a pure ellipse pinches too hard at
the jaw corners for a meaningful coverage baseline) plus Gaussian blobs at
controlled centroids standing in for the 7 parser part channels.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai3dskin.texturing.zonefit import (
    COVERAGE_OK_THRESHOLD,
    PART_KEYS,
    ZoneFit,
    aggregate_coverage,
    fit_zones,
    primary_pose_map,
)
from ai3dskin.texturing.zones import ZONES

ZONE_IDS = [z.id for z in ZONES]
H = W = 320

# Designed neighbors: zone pairs whose specified geometry is EXPECTED
# to overlap substantially, not a defect —
#   forehead/glabella   — glabella straddles the brow line by design ("brow
#                          line +/- 10% face height"), half of it sits inside
#                          forehead's "above brow line" half-space.
#   glabella/periorbital* — periorbital's eye-bbox-dilated-60% box reaches
#                          up toward the brow line, same band glabella sits in.
#   periorbital*/nose,cheek* — the same 60% dilation reaches sideways into
#                          the nose corridor and the near cheek.
#   nose/perioral, perioral/chin — corridor bottom / mouth-box edges sit
#                          flush against each other; a sliver of shared
#                          boundary is expected at raster resolution.
DESIGNED_NEIGHBORS = {
    frozenset({"forehead", "glabella"}),
    frozenset({"glabella", "periorbital_left"}),
    frozenset({"glabella", "periorbital_right"}),
    frozenset({"periorbital_left", "nose"}),
    frozenset({"periorbital_right", "nose"}),
    frozenset({"periorbital_left", "cheek_left"}),
    frozenset({"periorbital_right", "cheek_right"}),
    frozenset({"nose", "perioral"}),
    frozenset({"perioral", "chin"}),
}
MAX_STRAY_OVERLAP = 0.05   # pairwise overlap < 5% except designed neighbors


def _gaussian(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    return np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))


def _face_mask(cx: float = 160, cy: float = 160, rx: float = 112, ry: float = 145) -> np.ndarray:
    """Superellipse face silhouette — flatter near the jaw than a pure
    ellipse, which otherwise pinches the jaw band below any reasonable
    coverage floor."""
    yy, xx = np.mgrid[0:H, 0:W]
    return (np.abs((xx - cx) / rx) ** 3.2 + np.abs((yy - cy) / ry) ** 3.2) <= 1.0


def _full_parts(*, face_cx: float = 160) -> dict[str, np.ndarray]:
    """A complete, well-separated set of 7 part channels on a face centered
    at `face_cx`, spaced generously enough that the specified dilation
    percentages (60% eye bbox, 10% eye mask, 15% mouth box) don't bleed
    bilateral zones into each other (see the spacing-math note in
    zonefit.py's module docstring)."""
    dx = face_cx - 160
    return {
        "rb": _gaussian(118 + dx, 95, 16, 6),
        "lb": _gaussian(202 + dx, 95, 16, 6),
        "re": _gaussian(120 + dx, 122, 10, 6),
        "le": _gaussian(200 + dx, 122, 10, 6),
        "imouth": _gaussian(160 + dx, 205, 18, 5),
        "llip": _gaussian(160 + dx, 212, 20, 5),
        "ulip": _gaussian(160 + dx, 198, 20, 5),
    }


@pytest.fixture
def face() -> np.ndarray:
    return _face_mask()


@pytest.fixture
def parts(face) -> dict[str, np.ndarray]:
    return _full_parts()


@pytest.fixture
def fits(face, parts) -> dict[str, ZoneFit]:
    return fit_zones(face, parts)


# ---------------------------------------------------------------------
# vocabulary coverage
# ---------------------------------------------------------------------


def test_returns_every_zone_id(fits):
    assert set(fits) == set(ZONE_IDS)


def test_neck_is_never_scored(fits):
    assert fits["neck"].status == "not_scored"


def test_happy_path_all_scored_zones_ok(fits):
    for zid, zf in fits.items():
        if zid == "neck":
            continue
        assert zf.status == "ok", (zid, zf.status, zf.coverage)
        assert zf.coverage >= COVERAGE_OK_THRESHOLD


# ---------------------------------------------------------------------
# adjacency + disjointness
# ---------------------------------------------------------------------


def test_zone_disjointness_except_designed_neighbors(fits):
    ids = [zid for zid in ZONE_IDS if zid != "neck"]
    stray = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ma, mb = fits[a].mask, fits[b].mask
            area_a, area_b = int(ma.sum()), int(mb.sum())
            if area_a == 0 or area_b == 0:
                continue
            overlap = int((ma & mb).sum())
            frac = overlap / min(area_a, area_b)
            if frozenset({a, b}) in DESIGNED_NEIGHBORS:
                continue
            if frac > MAX_STRAY_OVERLAP:
                stray.append((a, b, round(frac, 3)))
    assert stray == []


def test_designed_neighbors_actually_touch(fits):
    """The whitelist in DESIGNED_NEIGHBORS should be doing real work — if a
    pair on it never overlaps, it doesn't belong there."""
    for pair in DESIGNED_NEIGHBORS:
        a, b = tuple(pair)
        ma, mb = fits[a].mask, fits[b].mask
        assert (ma & mb).any(), f"{a}/{b} listed as designed neighbors but never touch"


# ---------------------------------------------------------------------
# brow / eye line ordering
# ---------------------------------------------------------------------


def test_forehead_above_periorbital_above_cheeks(fits):
    def y_extent(zid):
        ys, _ = np.nonzero(fits[zid].mask)
        return float(ys.mean())

    forehead_y = y_extent("forehead")
    peri_y = (y_extent("periorbital_left") + y_extent("periorbital_right")) / 2
    cheek_y = (y_extent("cheek_left") + y_extent("cheek_right")) / 2

    assert forehead_y < peri_y < cheek_y


def test_chin_below_perioral_below_nose_top(fits):
    def y_top(zid):
        ys, _ = np.nonzero(fits[zid].mask)
        return float(ys.min())

    assert y_top("nose") < y_top("perioral") < y_top("chin")


# ---------------------------------------------------------------------
# subject-left/right convention
# ---------------------------------------------------------------------


def test_periorbital_side_follows_documented_convention(face):
    """Documented convention (zonefit.py module docstring): a blob's own
    centroid x < the FACE centroid x => subject-RIGHT; >= => subject-LEFT.
    An eye blob placed on the smaller-x side of the face must therefore
    become periorbital_right, and must NOT show up in periorbital_left."""
    parts = _full_parts()
    # Drop the "le" channel so only the smaller-x eye is scored — isolates
    # the side assignment to a single blob.
    parts.pop("le")
    out = fit_zones(face, parts)

    assert out["periorbital_right"].status == "ok"
    assert out["periorbital_right"].mask.any()
    assert not out["periorbital_left"].mask.any()
    assert out["periorbital_left"].status == "insufficient_data"


def test_cheek_and_jaw_side_split_matches_periorbital_side(fits):
    """cheek_right/jaw_right must sit on the same (smaller-x) side as
    periorbital_right, and likewise for the left pair — one convention,
    applied consistently across every bilateral zone."""

    def cx(zid):
        _, xs = np.nonzero(fits[zid].mask)
        return float(xs.mean())

    assert cx("periorbital_right") < cx("periorbital_left")
    assert cx("cheek_right") < cx("cheek_left")
    assert cx("jaw_right") < cx("jaw_left")


# ---------------------------------------------------------------------
# missing-channel degradation ("and only that zone")
# ---------------------------------------------------------------------


BROW_ZONES = {"forehead", "glabella"}
# nose/cheeks need BOTH eye centroids (the corridor's inner x-gap + the eye
# line); periorbital_left/right are resolved per-side independently (see
# module docstring), so losing one eye channel degrades only ITS side.
BOTH_EYE_ZONES = {"nose", "cheek_left", "cheek_right"}
PERIORBITAL_ZONES = {"periorbital_left", "periorbital_right"}
EYE_ZONES = BOTH_EYE_ZONES | PERIORBITAL_ZONES
MOUTH_ZONES = {"perioral", "chin", "jaw_left", "jaw_right"}
ALL_SCORED = BROW_ZONES | EYE_ZONES | MOUTH_ZONES


@pytest.mark.parametrize("missing_key,degraded", [
    ("rb", BROW_ZONES),
    ("lb", BROW_ZONES),
    ("re", BOTH_EYE_ZONES | {"periorbital_right"}),
    ("le", BOTH_EYE_ZONES | {"periorbital_left"}),
    # `imouth` is the inner-mouth class — empty on every closed mouth, which
    # is every protocol capture — so its absence must degrade NOTHING.
    ("imouth", set()),
    ("llip", MOUTH_ZONES),
    ("ulip", MOUTH_ZONES),
])
def test_missing_channel_degrades_only_dependent_zones(face, missing_key, degraded):
    parts = _full_parts()
    parts.pop(missing_key)
    out = fit_zones(face, parts)

    for zid in ALL_SCORED:
        if zid in degraded:
            assert out[zid].status == "insufficient_data", zid
        else:
            assert out[zid].status == "ok", (zid, out[zid].status, out[zid].coverage)


def test_empty_channel_treated_same_as_missing(face):
    """A present-but-all-zero probability array is "empty" by definition —
    same degradation as an absent key."""
    parts = _full_parts()
    parts["rb"] = np.zeros((H, W), dtype=np.float32)
    out_empty = fit_zones(face, parts)

    parts2 = _full_parts()
    del parts2["rb"]
    out_missing = fit_zones(face, parts2)

    assert out_empty["forehead"].status == out_missing["forehead"].status == "insufficient_data"
    assert out_empty["glabella"].status == out_missing["glabella"].status == "insufficient_data"


def test_wrong_shape_channel_treated_as_missing(face):
    parts = _full_parts()
    parts["rb"] = np.zeros((H // 2, W // 2), dtype=np.float32)
    out = fit_zones(face, parts)
    assert out["forehead"].status == "insufficient_data"


def test_all_channels_missing_degrades_gracefully_not_crashing(face):
    out = fit_zones(face, {})
    for zid in ALL_SCORED:
        assert out[zid].status == "insufficient_data"
        assert out[zid].mask.shape == (H, W)
    assert out["neck"].status == "not_scored"


def test_empty_face_mask_degrades_everything(parts):
    empty_face = np.zeros((H, W), dtype=bool)
    out = fit_zones(empty_face, parts)
    for zid in ALL_SCORED:
        assert out[zid].status == "insufficient_data"
        assert out[zid].coverage == 0.0
    assert out["neck"].status == "not_scored"


# ---------------------------------------------------------------------
# coverage math
# ---------------------------------------------------------------------


def test_coverage_drops_when_zone_is_occluded(face, parts):
    """Blank out an INTERIOR chunk of the forehead's own scored pixels
    (simulating a segmentation gap), well clear of the face silhouette's
    own bounding extremes so the "expected" geometric region — which is
    derived from the face bbox, not the face mask's fine silhouette — is
    unaffected. Coverage must fall and status must flip to
    insufficient_data, while an unrelated zone (chin) is untouched."""
    baseline = fit_zones(face, parts)
    assert baseline["forehead"].status == "ok"

    ys, xs = np.nonzero(baseline["forehead"].mask)
    margin = 12
    y_lo, y_hi = ys.min() + margin, ys.max() - margin
    x_lo, x_hi = xs.min() + margin, xs.max() - margin
    hole = (ys > y_lo) & (ys < y_hi) & (xs > x_lo) & (xs < x_hi)
    assert hole.sum() > 0, "fixture too small to carve a safe interior hole"

    occluded_face = face.copy()
    occluded_face[ys[hole], xs[hole]] = False
    # sanity: the occlusion must not have moved the face bbox at all
    fys, fxs = np.nonzero(face)
    oys, oxs = np.nonzero(occluded_face)
    face_bbox = (fys.min(), fys.max(), fxs.min(), fxs.max())
    occluded_bbox = (oys.min(), oys.max(), oxs.min(), oxs.max())
    assert face_bbox == occluded_bbox

    out = fit_zones(occluded_face, parts)
    assert out["forehead"].coverage < baseline["forehead"].coverage
    assert out["forehead"].status == "insufficient_data"
    # chin's own channels/geometry are untouched by the forehead occlusion
    assert out["chin"].status == baseline["chin"].status == "ok"


def test_coverage_is_actual_over_expected_not_trivially_one(fits):
    """If `mask` were literally the geometric region (never separately
    compared to an 'expected' shape independent of the true face
    silhouette), coverage would trivially read 1.0 for every zone against
    a non-convex superellipse face. It doesn't — jaw's rectangular band
    only partially overlaps the tapering jaw silhouette."""
    assert fits["jaw_left"].coverage < 1.0
    assert fits["jaw_right"].coverage < 1.0


def test_coverage_in_unit_range(fits):
    for zid, zf in fits.items():
        assert 0.0 <= zf.coverage <= 1.0, (zid, zf.coverage)


# ---------------------------------------------------------------------
# primary-pose aggregation
# ---------------------------------------------------------------------


def test_primary_pose_map_covers_every_zone():
    pm = primary_pose_map()
    assert set(pm) == set(ZONE_IDS)
    assert all(pose in ("front", "left", "right") for pose in pm.values())


def test_primary_pose_assignment_matches_brief():
    pm = primary_pose_map()
    front_zones = {"forehead", "glabella", "periorbital_left", "periorbital_right",
                    "nose", "perioral", "chin"}
    for zid in front_zones:
        assert pm[zid] == "front"
    assert pm["cheek_left"] == pm["jaw_left"] == "left"
    assert pm["cheek_right"] == pm["jaw_right"] == "right"


def test_aggregate_coverage_selects_primary_pose(face):
    front_fits = fit_zones(face, _full_parts())
    left_fits = fit_zones(face, _full_parts(face_cx=140))
    right_fits = fit_zones(face, _full_parts(face_cx=180))

    agg = aggregate_coverage({"front": front_fits, "left": left_fits, "right": right_fits})

    assert agg["forehead"] is front_fits["forehead"]
    assert agg["cheek_left"] is left_fits["cheek_left"]
    assert agg["cheek_right"] is right_fits["cheek_right"]
    assert agg["jaw_left"] is left_fits["jaw_left"]
    assert agg["jaw_right"] is right_fits["jaw_right"]
    assert agg["neck"].status == "not_scored"


def test_aggregate_coverage_missing_pose_degrades_only_its_primary_zones(face):
    front_fits = fit_zones(face, _full_parts())
    left_fits = fit_zones(face, _full_parts(face_cx=140))
    # right pose entirely absent (e.g. capture failed / was never uploaded)
    agg = aggregate_coverage({"front": front_fits, "left": left_fits})

    assert agg["cheek_right"].status == "insufficient_data"
    assert agg["jaw_right"].status == "insufficient_data"
    assert agg["cheek_right"].coverage == 0.0
    # zones whose primary pose IS present are unaffected
    assert agg["forehead"].status == "ok"
    assert agg["cheek_left"].status == "ok"


def test_aggregate_coverage_missing_zone_within_a_present_pose(face):
    front_fits = dict(fit_zones(face, _full_parts()))
    del front_fits["forehead"]
    left_fits = fit_zones(face, _full_parts(face_cx=140))
    right_fits = fit_zones(face, _full_parts(face_cx=180))

    agg = aggregate_coverage({"front": front_fits, "left": left_fits, "right": right_fits})
    assert agg["forehead"].status == "insufficient_data"
    assert agg["glabella"].status == "ok"


def test_aggregate_coverage_totally_empty_input_does_not_crash():
    agg = aggregate_coverage({})
    for zid in ALL_SCORED:
        assert agg[zid].status == "insufficient_data"
    assert agg["neck"].status == "not_scored"


# ---------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------


def test_fit_zones_deterministic(face, parts):
    a = fit_zones(face, parts)
    b = fit_zones(face, parts)
    for zid in ZONE_IDS:
        assert a[zid].status == b[zid].status
        assert a[zid].coverage == b[zid].coverage
        assert np.array_equal(a[zid].mask, b[zid].mask)


def test_aggregate_coverage_deterministic(face, parts):
    per_pose = {"front": fit_zones(face, parts), "left": fit_zones(face, parts),
                "right": fit_zones(face, parts)}
    a = aggregate_coverage(per_pose)
    b = aggregate_coverage(per_pose)
    for zid in ZONE_IDS:
        assert a[zid].status == b[zid].status
        assert a[zid].coverage == b[zid].coverage
        assert np.array_equal(a[zid].mask, b[zid].mask)


# ---------------------------------------------------------------------
# threshold parameter
# ---------------------------------------------------------------------


def test_threshold_is_respected(face, parts):
    """A near-1.0 threshold should shrink (or empty) thresholded channel
    masks relative to the default 0.5 — Gaussian blobs peak at 1.0 so a
    stricter threshold keeps a strictly smaller footprint."""
    lax = fit_zones(face, parts, threshold=0.5)
    strict = fit_zones(face, parts, threshold=0.99)
    assert strict["forehead"].mask.sum() <= lax["forehead"].mask.sum()


def test_part_keys_constant_matches_expected_vocabulary():
    assert set(PART_KEYS) == {"rb", "lb", "re", "le", "imouth", "llip", "ulip"}
