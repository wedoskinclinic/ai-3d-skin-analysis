# SPDX-License-Identifier: Apache-2.0
"""`analysis.redness` — the banded erythema finding layer.

The tests that matter here are about the BANDING MODEL, not about tuning.
Every constant in that module is provisional and derived from one scan, so a
test asserting a count would pin an arbitrary number and fail the first time
anyone recalibrates. What must not change is the structure: bands partition
the field, the halo is bigger than the core, absence propagates, and the
exclusion mask is honoured.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from ai3dskin.analysis import concerns as C
from ai3dskin.analysis import lesions as L
from ai3dskin.analysis import redness as R
from ai3dskin.analysis import severity as S

PX_PER_MM = 8.0


def _face(h: int = 600, w: int = 600) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _zones(h: int = 600, w: int = 600) -> dict[str, np.ndarray]:
    top = np.zeros((h, w), bool); top[: h // 2, :] = True
    bot = np.zeros((h, w), bool); bot[h // 2:, :] = True
    return {"forehead": top, "cheek_left": bot}


def _radial_flare(h: int = 600, w: int = 600, centre=(300, 300), reach: float = 200.0):
    """A single inflamed patch: hottest at the centre, fading outward. The
    shape erythema actually has, and the one that makes the halo/core
    relationship testable."""
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(yy - centre[0], xx - centre[1])
    return np.clip(1.0 - d / reach, 0.0, None)


# ── the banding model ────────────────────────────────────────────────────


def test_bands_partition_the_field_rather_than_nesting():
    """A texel belongs to exactly one band. If the bands nested (each one
    "everything above its floor"), the three areas would double-count and
    their sum would exceed the affected area — which is the number the panel
    prints as a coverage percentage."""
    field = _radial_flare()
    mask = _face()
    recs, _u, fp = L.detect_banded_regions(
        field, mask, px_per_mm=PX_PER_MM, band_edges=(0.1, 0.4, 0.7),
        min_area_mm2=0.5)
    assert recs, "fixture invariant: the flare must produce regions"

    # No texel carries two labels — `fp` is single-valued by construction, so
    # the real check is that the labelled area equals the sum of the records.
    labelled = int((fp > 0).sum()) / (PX_PER_MM ** 2)
    assert labelled == pytest.approx(sum(r[2] for r in recs), rel=1e-6)

    # And the affected area is exactly the texels above the mild floor.
    above_floor = int((mask & (field >= 0.1)).sum()) / (PX_PER_MM ** 2)
    assert sum(r[2] for r in recs) <= above_floor + 1e-6, (
        "the bands cover more area than the field has above its own floor — "
        "they are nesting, not partitioning")


def test_the_mild_halo_is_larger_than_the_severe_core():
    """The device's own signature, and the thing that tells a reader the
    bands mean what they say: mild is the broad outer ring of an inflamed
    patch, severe is the hot centre. Inverted, and the ramp is backwards."""
    recs, _u, _fp = L.detect_banded_regions(
        _radial_flare(), _face(), px_per_mm=PX_PER_MM,
        band_edges=(0.1, 0.4, 0.7), min_area_mm2=0.5)
    area = {g: sum(r[2] for r in recs if r[1] == g) for g in L.SPOT_GRADES}
    assert area["mild"] > area["moderate"] > area["severe"] > 0, (
        f"bands are not ordered halo -> core: {area}")


def test_a_flat_field_produces_no_bands():
    """A field sitting below the mild floor everywhere is unaffected skin
    and must produce nothing — the failure mode a percentile threshold (or
    a per-face baseline) would have: it always finds a top N%."""
    recs, _u, _fp = L.detect_banded_regions(
        np.zeros((400, 400)), np.ones((400, 400), bool), px_per_mm=PX_PER_MM,
        band_edges=(0.1, 0.4, 0.7), min_area_mm2=0.5)
    assert recs == []


def test_band_edges_must_ascend():
    with pytest.raises(ValueError, match="ascending"):
        L.detect_banded_regions(
            np.zeros((10, 10)), np.ones((10, 10), bool),
            band_edges=(0.5, 0.2, 0.9), min_area_mm2=0.1)


# ── classify_red_areas ───────────────────────────────────────────────────


def _red_scene(h: int = 600, w: int = 600) -> np.ndarray:
    """A red index map with one inflamed cheek patch on otherwise even skin."""
    base = np.full((h, w), 0.25, np.float64)
    flare = _radial_flare(h, w, centre=(420, 300), reach=140.0) * 0.6
    return np.clip(base + flare, 0.0, 1.0)


def test_every_region_carries_a_band_and_the_right_kind():
    res = R.classify_red_areas(_red_scene(), _zones(), _face(), px_per_mm=PX_PER_MM)
    les = res["lesions"]
    assert les, "fixture invariant: the flare must be detected"
    assert {l.kind for l in les} == {"red_area"}
    assert all(l.subtype in R.RED_AREA_SUBTYPES for l in les), (
        f"unbanded regions reached the caller: "
        f"{sorted({l.subtype for l in les} - set(R.RED_AREA_SUBTYPES))}")
    assert all(l.elevation is None for l in les), "erythema has no elevation"


def test_the_band_vocabulary_is_the_shared_one():
    """`red_areas` and `brown_spots` must name their severities identically —
    the viewer resolves both through one palette, and the overlay index
    tables in `stage.py` are pinned against this list."""
    assert R.RED_AREA_SUBTYPES is L.SPOT_GRADES


def test_zone_totals_agree_with_the_records():
    res = R.classify_red_areas(_red_scene(), _zones(), _face(), px_per_mm=PX_PER_MM,
                                emit_footprints=True)
    for zid, stats in res["zone_counts"].items():
        mine = [l for l in res["lesions"] if l.zone == zid]
        assert stats["count"] == len(mine)
        # The zone's red AREA is the banded skin inside the zone, whichever
        # region it belongs to (regions are no longer cut at zone borders).
        red_px = int((res["red_mask"] & _zones()[zid]).sum())
        assert stats["total_area"] == pytest.approx(red_px / PX_PER_MM ** 2, rel=1e-9)
        assert sum(stats["by_class"].values()) == len(mine), (
            "the per-band breakdown does not sum to the zone count — the "
            "panel would print a total its own rows contradict")
        # The denominator has to travel with the ratio, or a face-level share
        # cannot be recombined from zones. Same contract brown emits.
        assert stats["zone_area"] > 0
        assert stats["pct_coverage"] == pytest.approx(
            100.0 * stats["total_area"] / stats["zone_area"], rel=1e-9)


def test_excluded_pixels_never_become_findings():
    """Load-bearing for THIS layer specifically. The red index is close to
    "1 - darkness" (see `red_index_map`), so brows, lashes and lips read as
    strongly red — measured on a real atlas, a brow strip scored 0.505
    against a cheek's 0.480, i.e. essentially no separation. A scalar mean
    barely notices those pixels; a banded overlay DRAWS them in bright red
    across the eyebrows."""
    h = w = 600
    red = np.full((h, w), 0.2, np.float64)
    brow = np.zeros((h, w), bool)
    brow[100:150, 150:450] = True
    red[brow] = 0.95                       # as red as anything on the face
    excl = brow.copy()

    res = R.classify_red_areas(red, _zones(h, w), _face(h, w),
                                px_per_mm=PX_PER_MM, exclude_mask=excl)
    fp_hit = [l for l in res["lesions"] if l.zone == "forehead"]
    assert not fp_hit, (
        "an excluded brow band was reported as erythema — the layer would "
        "draw a severe finding across the eyebrows")


def test_absence_propagates_when_no_red_source_exists():
    """Ground rule 1. Neither the red export nor CPL means the layer is
    ABSENT, never zeroed — a zero would read as "measured, and healthy"."""
    assert R.detect_red_areas({}, _zones(), _face()) is None
    assert R.red_index_map({}, _face()) is None


def test_units_are_relative_without_a_scale_and_mm_with_one():
    scene, zones, face = _red_scene(), _zones(), _face()
    assert R.classify_red_areas(scene, zones, face)["units"] == "relative"
    assert R.classify_red_areas(scene, zones, face,
                                 px_per_mm=PX_PER_MM)["units"] == "mm"


def test_area_is_mm2_when_metric_and_px2_otherwise():
    """One dataclass serves every concern and `area` carries no unit suffix,
    so the two calls must differ by exactly the scale factor — not agree,
    which would mean one of them is lying.

    The scale passed here is the SAME one the relative path derives for
    itself (`_effective_px_per_mm`: mask span over a nominal 150mm face).
    With any other value the two calls also gate `min_area_mm2` at different
    pixel areas, so they would legitimately keep different region sets and
    the comparison would be measuring the gate rather than the units.
    """
    scene, zones, face = _red_scene(), _zones(), _face()
    same_scale, _is_metric = L._effective_px_per_mm(face, None)
    rel = R.classify_red_areas(scene, zones, face)
    met = R.classify_red_areas(scene, zones, face, px_per_mm=same_scale)
    assert len(rel["lesions"]) == len(met["lesions"]), (
        "fixture invariant: matched scales must keep the same regions")
    a_rel = sum(l.area for l in rel["lesions"])
    a_met = sum(l.area for l in met["lesions"])
    assert a_rel == pytest.approx(a_met * same_scale ** 2, rel=1e-6)


def test_diameter_is_the_equivalent_circle_of_area():
    res = R.classify_red_areas(_red_scene(), _zones(), _face(), px_per_mm=PX_PER_MM)
    for l in res["lesions"]:
        assert l.diameter == pytest.approx(2 * math.sqrt(l.area / math.pi), rel=1e-6)


def test_confidence_is_lowest_at_a_band_edge():
    """A region whose mean sits a hair above its own floor is a coin flip
    between two bands and should say so."""
    e0, e1, e2 = R.RED_AREA_BAND_EDGES
    assert R._band_confidence("moderate", e1 + 1e-9) < 0.01
    assert R._band_confidence("moderate", e2 - 1e-9) > 0.99
    assert R._band_confidence("severe", e2) == pytest.approx(0.0)


def test_red_mask_covers_exactly_the_reported_regions():
    """Feeds the same double-counting exclusion brown's `spot_mask` does."""
    res = R.classify_red_areas(_red_scene(), _zones(), _face(),
                                px_per_mm=PX_PER_MM, emit_footprints=True)
    assert np.array_equal(res["red_mask"], res["footprints"] > 0)


# ── payload shape ────────────────────────────────────────────────────────


def test_red_areas_is_a_finding_layer_not_a_scored_concern():
    """`red` is already a calibrated radar axis for the same clinical
    question. This layer carries no score and stays off the radar."""
    assert "red_areas" in C.FINDING_LAYERS
    assert "red_areas" not in C.CONCERNS


def test_the_payload_block_carries_no_numpy():
    """`red_mask` / `footprints` are internal handoffs — JSON has nowhere to
    put a 4096^2 array, and the block travels straight into it."""
    h = w = 400
    face = _face(h, w)
    red_u8 = np.zeros((h, w, 3), np.uint8)
    cv2.circle(red_u8, (200, 200), 60, (40, 40, 40), -1)   # dark == red here
    out = C.compute_new_concern_payloads({5: red_u8}, _zones(h, w), face,
                                          emit_footprints=True)
    blk = out["red_areas"]
    assert blk["concern"] == "red_areas"
    assert blk["global"] is None, "a finding layer carries no face score"
    assert not any(isinstance(v, np.ndarray) for v in blk.values())
    assert "red_mask" not in blk and "footprints" not in blk
    # Handed out of band instead, beside its own lesion list.
    assert "red_area_footprints" in out


def test_the_layer_goes_absent_with_a_reason_rather_than_vanishing():
    """A client must be able to tell "no red capture" from "no redness"."""
    out = C.compute_new_concern_payloads({}, _zones(400, 400), _face(400, 400))
    blk = out["red_areas"]
    assert blk["available"] is False
    assert blk["reason_absent"] and "red" in blk["reason_absent"].lower()
    assert blk["lesions"] == [] and blk["global"] is None


# ── absolute levels, clinical scale ──────────────────────────────────────
# Measured against the device's own red heat map on five real faces: that
# map is a fixed absolute colormap of the pixel-grainy channel `red` index, and it
# turns yellow / orange / red at 0.42 / 0.54 / 0.73 on every face. The layer
# now reads the index at 2mm and bands it at the scalar concern's anchors,
# with no per-face baseline. See the constants block in `analysis/redness.py`.

def test_band_edges_are_the_scalar_concern_s_own_anchors():
    """One set of red levels. A zone the radar scores "moderate" and the
    "moderate" band drawn over it must describe the same pixels — and both
    sit where the device's heat map changes colour, so a reader holding the
    device printout beside the overlay sees the same regions."""
    assert R.RED_AREA_BAND_EDGES == (S.RED_RAW_MILD, S.RED_RAW_MODERATE, S.RED_RAW_NOTABLE)
    # The device colormap's own transitions, measured (per-face medians of
    # the index inside each colour class agreed to ±0.01 across five faces).
    device_yellow, device_orange, device_red = 0.42, 0.54, 0.73
    for ours, theirs in zip(R.RED_AREA_BAND_EDGES, (device_yellow, device_orange, device_red)):
        assert abs(ours - theirs) <= 0.02, (ours, theirs)


def _grainy_skin(h: int, w: int, level: float, sigma: float, seed: int = 5) -> np.ndarray:
    """What channel `red` actually looks like: a level with per-pixel grain of the
    measured size (residual MAD sigma 0.07-0.12 on real faces)."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(level, sigma, (h, w)), 0.0, 1.0)


def test_pixel_grain_is_not_erythema():
    """Clear skin at 0.33 with the device's own grain (sigma 0.12): a third
    of the pixels clear the mild floor on their own, which is past the
    percolation threshold — banded per pixel this came back as thousands of
    lacy regions per face. Read at 2mm it must produce NOTHING, and the same
    skin with one 10mm flushed patch must produce exactly that patch."""
    h = w = 600
    zones, face = _zones(h, w), _face(h, w)
    clear = _grainy_skin(h, w, 0.33, 0.12)
    assert np.mean(clear >= S.RED_RAW_MILD) > 0.25, "fixture invariant: grain crosses the floor"
    res = R.classify_red_areas(clear, zones, face, px_per_mm=PX_PER_MM)
    assert res["lesions"] == [], f"grain reported as {len(res['lesions'])} red areas"

    flushed = clear.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    patch = np.hypot(yy - 450, xx - 300) <= 5.0 * PX_PER_MM          # 10mm across
    flushed[patch] = np.clip(flushed[patch] + 0.25, 0.0, 1.0)          # ~0.58: moderate
    res = R.classify_red_areas(flushed, zones, face, px_per_mm=PX_PER_MM)
    les = res["lesions"]
    assert 1 <= len(les) <= 2, f"one patch, {len(les)} findings: {[(l.subtype, round(l.area)) for l in les]}"
    assert all(l.zone == "cheek_left" for l in les)
    # its centre is the patch's centre, in photo-frame UV (v flipped)
    big = max(les, key=lambda l: l.area)
    cu, cv = big.centroid_uv
    assert abs(cu - 300 / (w - 1)) < 0.02 and abs(cv - (1 - 450 / (h - 1))) < 0.02, big.centroid_uv
    # and a 10mm patch that is moderate at its core is reported at its
    # level, not diluted to nothing by its own surroundings
    assert {l.subtype for l in les} <= {"mild", "moderate"}


def test_a_uniformly_flushed_face_is_one_large_region_not_nothing():
    """The semantics that a per-face baseline got wrong. Rosacea-grade
    redness across a whole cheek IS a red area — the device colours the
    whole cheek, and a clinician would too. Flat at a level below the floor
    is the opposite case and must stay empty."""
    h = w = 600
    zones, face = _zones(h, w), _face(h, w)
    flushed = R.classify_red_areas(_grainy_skin(h, w, 0.50, 0.08), zones, face, px_per_mm=PX_PER_MM)
    # ONE region over the whole face — it crosses the zone border and is not
    # cut there — attributed to one zone, while BOTH zones report their area.
    assert [l.subtype for l in flushed["lesions"]] == ["mild"], flushed["lesions"]
    assert sum(s["count"] for s in flushed["zone_counts"].values()) == 1
    for zid in zones:
        stats = flushed["zone_counts"][zid]
        assert stats["pct_coverage"] > 95.0, (zid, stats["pct_coverage"])
    clear = R.classify_red_areas(_grainy_skin(h, w, 0.35, 0.08), zones, face, px_per_mm=PX_PER_MM)
    assert clear["lesions"] == []


def test_smooth_index_stays_inside_the_mask():
    """Excluded lips at 0.95 beside skin at 0.20: a plain blur would paint
    the lip margin red across the skin next to it, and the zero outside
    coverage would darken every edge. Normalised convolution does neither."""
    h = w = 200
    field = np.full((h, w), 0.20)
    mask = np.ones((h, w), bool)
    mask[80:120, :] = False                  # a lip band, excluded
    field[80:120, :] = 0.95
    out = R.smooth_index(field, mask, sigma_px=6.0)
    assert np.all(out[~mask] == 0.0)
    assert out[mask].max() < 0.20 + 1e-6 and out[mask].min() > 0.20 - 1e-6, (
        out[mask].min(), out[mask].max())
    # and with nothing to smooth (sigma 0) the field passes through
    assert np.array_equal(R.smooth_index(field, mask, 0.0)[mask], field[mask])



# ── zones attribute, they never cut ──────────────────────────
#
# The overlay used to be cut along straight lines: each zone (a rectangle in
# photo space) was banded on its own, so a patch crossing a zone border came
# back as two regions with a straight edge — and a rim line — along it, a
# sliver of a big patch inside one zone fell under the minimum area, and skin
# in the gaps between the rectangles was never read.


def _bar_scene(h: int = 400, w: int = 400) -> np.ndarray:
    """Clear skin with one moderate horizontal bar crossing the vertical
    border between two zones at x = 200. 100 px (12.5mm) tall so its core
    survives the 2mm read at its own level."""
    red = np.full((h, w), 0.25, np.float64)
    red[150:250, 60:340] = 0.62            # moderate, 280 x 100 px
    return red


def _lr_zones(h: int = 400, w: int = 400, split: int = 200) -> dict[str, np.ndarray]:
    left = np.zeros((h, w), bool); left[:, :split] = True
    right = np.zeros((h, w), bool); right[:, split:] = True
    return {"cheek_right": left, "nose": right}


def test_a_region_spanning_two_zones_stays_one_region():
    h = w = 400
    res = R.classify_red_areas(_bar_scene(h, w), _lr_zones(h, w, split=180),
                                np.ones((h, w), bool), px_per_mm=PX_PER_MM,
                                emit_footprints=True)
    moderate = [l for l in res["lesions"] if l.subtype == "moderate"]
    assert len(moderate) == 1, [(l.zone, l.subtype, round(l.area)) for l in res["lesions"]]
    # majority zone: the border is at 180, the bar spans 60..340
    assert moderate[0].zone == "nose"
    # both zones still report the red skin inside them
    assert res["zone_counts"]["cheek_right"]["total_area"] > 0
    assert res["zone_counts"]["cheek_right"]["count"] == 0
    # and the label map has no seam down the border: one label across it
    fp = res["footprints"]
    row = fp[200, 80:320]
    assert len(set(row[(row > 0)].tolist())) == 1


def test_the_drawn_overlay_has_no_gap_or_rim_at_a_zone_border():
    """The reported defect: a straight line down the zone border. Render the
    footprints the way the atlas overlay does and look along the bar."""
    from ai3dskin.analysis import stage
    h = w = 400
    res = R.classify_red_areas(_bar_scene(h, w), _lr_zones(h, w),
                                np.ones((h, w), bool), px_per_mm=PX_PER_MM,
                                emit_footprints=True)
    rgba = stage._spot_overlay(res["footprints"], res["lesions"], h,
                                stage.RED_AREA_SUBTYPE_INDEX)
    inner = rgba[190:211, 190:211]           # the bar's interior at the border
    assert (inner[..., 3] == 255).all(), "a hole along the zone border"
    assert (inner[..., 1] == 0).all(), "a rim line drawn down the zone border"


def test_a_sliver_inside_one_zone_is_kept_as_part_of_its_region():
    """The zone border clips a big region to a sliver smaller than
    RED_AREA_MIN_AREA_MM2 on one side. Per-zone banding dropped it; the whole
    region is what the area gate is about."""
    h = w = 400
    red = np.full((h, w), 0.25, np.float64)
    red[150:250, 100:216] = 0.62             # moderate core ends just past 200
    res = R.classify_red_areas(red, _lr_zones(h, w), np.ones((h, w), bool),
                                px_per_mm=PX_PER_MM, emit_footprints=True)
    mod = [i for i, l in enumerate(res["lesions"]) if l.subtype == "moderate"]
    assert len(mod) == 1
    sliver = res["footprints"][:, 200:] == mod[0] + 1
    assert sliver.any(), "fixture invariant: the moderate core must cross the border"
    assert sliver.sum() < R.RED_AREA_MIN_AREA_MM2 * PX_PER_MM ** 2, (
        "fixture invariant: on its own the sliver is under the area gate")


def test_a_region_in_a_gap_between_zones_goes_to_the_nearest_zone():
    h = w = 400
    zones = {"forehead": np.zeros((h, w), bool), "glabella": np.zeros((h, w), bool)}
    zones["forehead"][:120] = True
    zones["glabella"][300:] = True           # a 180 px gap with no zone
    red = np.full((h, w), 0.25, np.float64)
    red[210:290, 150:250] = 0.62             # in the gap, nearer the glabella
    res = R.classify_red_areas(red, zones, np.ones((h, w), bool), px_per_mm=PX_PER_MM)
    les = [l for l in res["lesions"] if l.subtype == "moderate"]
    assert len(les) == 1 and les[0].zone == "glabella", les


def test_a_region_owned_by_another_pose_is_left_to_it():
    """Per-pose analysis: the side pose owns the cheek. A region mostly in the
    cheek is reported by the side pose — whole — not also by the front; its
    texels inside the front's own zone still count toward that zone's area."""
    h = w = 400
    zones = _lr_zones(h, w, split=300)       # front owns "cheek_right" (x<300)
    owned = {"cheek_right": zones["cheek_right"]}
    foreign = {"nose": zones["nose"]}        # x>=300 belongs to another pose
    red = np.full((h, w), 0.25, np.float64)
    red[150:250, 260:390] = 0.62             # 40 px owned, 90 px foreign
    res = R.classify_red_areas(red, owned, np.ones((h, w), bool), px_per_mm=PX_PER_MM,
                                emit_footprints=True, foreign_zone_masks=foreign)
    assert [l for l in res["lesions"] if l.subtype == "moderate"] == []
    assert not res["footprints"][200, 290:370].any(), "drawn by the wrong pose"
    assert res["zone_counts"]["cheek_right"]["total_area"] > 0
    assert "nose" not in res["zone_counts"], "a foreign zone leaked into this pose's stats"
    # and the owner pose, holding the same picture, reports it
    res2 = R.classify_red_areas(red, foreign, np.ones((h, w), bool), px_per_mm=PX_PER_MM,
                                 foreign_zone_masks=owned)
    assert len([l for l in res2["lesions"] if l.subtype == "moderate"]) == 1


def test_a_crescent_region_is_placed_on_skin():
    """A ring-shaped region whose centroid falls in an excluded hole (a
    nostril, an eye) must not read its UV there — the pose's UV field has no
    answer off the face and the viewer would have nowhere to put it."""
    h = w = 300
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(yy - 150, xx - 150)
    red = np.full((h, w), 0.25)
    red[(d > 40) & (d < 70)] = 0.62
    excl = d < 45
    calls = []

    def px_to_uv(x, y):
        calls.append((x, y))
        if np.hypot(y - 150, x - 150) < 45:
            return None                      # no UV inside the hole
        return x / (w - 1), 1 - y / (h - 1)

    res = R.classify_red_areas(red, {"nose": np.ones((h, w), bool)}, np.ones((h, w), bool),
                                px_per_mm=PX_PER_MM, exclude_mask=excl, px_to_uv=px_to_uv)
    ring = [l for l in res["lesions"] if l.subtype == "moderate"]
    assert len(ring) == 1
    assert ring[0].uv_space == L.UV_SPACE_ATLAS
    u, v = ring[0].centroid_uv
    assert np.hypot((1 - v) * (h - 1) - 150, u * (w - 1) - 150) >= 40
