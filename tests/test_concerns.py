# SPDX-License-Identifier: Apache-2.0
"""analysis.concerns + analysis.severity — metric extraction, banding, and
the assembled analysis payload.

Fixtures are fully synthetic (numpy arrays with a known, deliberately
exaggerated property — "this patch is redder", "this patch has blobs"), or a
small deterministic skin-tone patch with drawn spots and lines
(`_synthetic_skin_patch`). No real skin images, no network, no GPU, no
mediapipe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import concerns as C  # noqa: E402
from ai3dskin.analysis import severity as S  # noqa: E402

def _synthetic_skin_patch(seed: int = 0, size: int = 256) -> np.ndarray:
    """A deterministic size x size uint8 RGB skin-tone patch: a flat base with
    mild spatially-correlated noise, a few brown spots and some fine dark
    lines. Synthetic on purpose — this repository ships no real skin."""
    rng = np.random.default_rng(seed)
    img = np.empty((size, size, 3), dtype=np.float64)
    img[...] = (214.0, 176.0, 150.0)
    noise = cv2.GaussianBlur(rng.normal(0.0, 6.0, (size, size)), (0, 0), 1.5)
    img += noise[..., None]
    for _ in range(12):
        cy, cx = rng.integers(16, size - 16, size=2)
        r = int(rng.integers(3, 8))
        cv2.circle(img, (int(cx), int(cy)), r, (150.0, 105.0, 80.0), thickness=-1)
    for _ in range(6):
        x0, y0, x1, y1 = (int(v) for v in rng.integers(8, size - 8, size=4))
        cv2.line(img, (x0, y0), (x1, y1), (170.0, 135.0, 115.0), thickness=1)
    return np.clip(img, 0, 255).astype(np.uint8)


def _solid(h: int, w: int, value: float) -> np.ndarray:
    return np.full((h, w), value, dtype=np.float64)


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([np.clip(gray, 0, 255).astype(np.uint8)] * 3, axis=-1)


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


# ---------------------------------------------------------------------
# metric monotonicity — synthetic pairs with a known-direction difference
# ---------------------------------------------------------------------


def test_red_metric_redder_patch_scores_higher():
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    redder = _rgb(_solid(h, w, 40.0))     # channel `red`: dark = high red signal
    neutral = _rgb(_solid(h, w, 220.0))   # channel `red`: near-white = low signal
    raw_red = C.compute_zone_metrics({C.MODE_RED: redder}, zones, face)["red"]["z"]
    raw_neutral = C.compute_zone_metrics({C.MODE_RED: neutral}, zones, face)["red"]["z"]
    assert raw_red > raw_neutral


def test_brown_metric_pigmented_patch_scores_higher():
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    pigmented = _rgb(_solid(h, w, 50.0))   # channel `brown`: dark = high brown signal
    neutral = _rgb(_solid(h, w, 225.0))
    raw_brown = C.compute_zone_metrics({C.MODE_BROWN: pigmented}, zones, face)["brown"]["z"]
    raw_neutral = C.compute_zone_metrics({C.MODE_BROWN: neutral}, zones, face)["brown"]["z"]
    assert raw_brown > raw_neutral


def test_brown_metric_excludes_masked_pixels():
    """The brow/lash latch bug: a small very-dark patch (simulating brow
    hair) inside an otherwise neutral zone must NOT move the brown raw once
    `exclude_mask` covers it."""
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    img = _solid(h, w, 225.0)
    img[40:80, 40:80] = 10.0   # a "brow" — near-black block
    exclude = np.zeros((h, w), dtype=bool)
    exclude[40:80, 40:80] = True

    contaminated = C.compute_zone_metrics(
        {C.MODE_BROWN: _rgb(img)}, zones, face)["brown"]["z"]
    cleaned = C.compute_zone_metrics(
        {C.MODE_BROWN: _rgb(img)}, zones, face, exclude_mask=exclude)["brown"]["z"]
    neutral_only = C.compute_zone_metrics(
        {C.MODE_BROWN: _rgb(_solid(h, w, 225.0))}, zones, face)["brown"]["z"]

    assert contaminated > cleaned
    assert cleaned == pytest.approx(neutral_only, abs=1e-9)


def test_texture_metric_rough_patch_scores_higher():
    h, w = 160, 160
    face = _full_mask(h, w)
    zones = {"z": face}
    rng = np.random.default_rng(42)
    smooth = _solid(h, w, 180.0)
    rough = _solid(h, w, 180.0) + rng.normal(0, 25.0, (h, w))
    raw_smooth = C.compute_zone_metrics({C.MODE_TEXTURE: _rgb(smooth)}, zones, face)["texture"]["z"]
    raw_rough = C.compute_zone_metrics({C.MODE_TEXTURE: _rgb(rough)}, zones, face)["texture"]["z"]
    assert raw_rough > raw_smooth


def test_pores_metric_blobby_patch_scores_higher():
    """A perfectly flat gradient (zero pore-scale variation, by
    construction) against the same gradient with discrete dark blobs
    stamped on it — the cleanest possible separation for a blob-density
    metric, avoiding the ambiguity of comparing against a noisy baseline
    (see concerns.py's `_local_maxima` docstring for why noise and blobs
    aren't trivially separable in general)."""
    h, w = 160, 160
    face = _full_mask(h, w)
    zones = {"z": face}
    yy, xx = np.mgrid[0:h, 0:w]
    base = 170.0 + 0.05 * xx
    blobby = base.copy()
    for by in range(20, h, 20):
        for bx in range(20, w, 20):
            y0, y1 = max(0, by - 2), min(h, by + 3)
            x0, x1 = max(0, bx - 2), min(w, bx + 3)
            blobby[y0:y1, x0:x1] -= 40.0

    raw_flat = C.compute_zone_metrics({C.MODE_PPL: _rgb(base)}, zones, face)["pores"]["z"]
    raw_blobby = C.compute_zone_metrics({C.MODE_PPL: _rgb(blobby)}, zones, face)["pores"]["z"]
    assert raw_blobby > raw_flat
    assert raw_flat == pytest.approx(0.0)


def test_wrinkles_metric_ridgy_patch_scores_higher():
    h, w = 160, 160
    face = _full_mask(h, w)
    zones = {"z": face}
    flat = _solid(h, w, 180.0)
    ridgy = _solid(h, w, 180.0)
    for y in range(20, h, 25):
        for dy in range(-2, 3):
            yy = y + dy
            if 0 <= yy < h:
                ridgy[yy, :] -= (20 - 4 * abs(dy))

    raw_flat = C.compute_zone_metrics({C.MODE_TEXTURE: _rgb(flat)}, zones, face)["wrinkles"]["z"]
    raw_ridgy = C.compute_zone_metrics({C.MODE_TEXTURE: _rgb(ridgy)}, zones, face)["wrinkles"]["z"]
    assert raw_ridgy > raw_flat
    assert raw_flat == pytest.approx(0.0, abs=1e-6)


def test_missing_primary_and_fallback_mode_omits_the_concern():
    h, w = 40, 40
    face = _full_mask(h, w)
    zones = {"z": face}
    metrics = C.compute_zone_metrics({}, zones, face)
    for concern in C.CONCERNS:
        assert metrics[concern] == {}


# ---------------------------------------------------------------------
# overlays — synthetic skin-tone patch
# ---------------------------------------------------------------------


def test_detect_overlays_returns_masks_shaped_like_the_source():
    img = _synthetic_skin_patch()
    h, w = img.shape[:2]
    face = _full_mask(h, w)
    overlays = C.detect_overlays({C.MODE_TEXTURE: img, C.MODE_PPL: img}, face)
    assert overlays["wrinkles"].shape == (h, w)
    assert overlays["wrinkles"].dtype == bool
    assert overlays["pores"].shape == (h, w)
    assert overlays["pores"].dtype == bool


# ---------------------------------------------------------------------
# banding: round trip + edges
# ---------------------------------------------------------------------


def test_to_severity_below_first_threshold_clamps_to_one():
    assert S.to_severity("texture", 0.0) == 1.0
    assert S.to_severity("texture", S.TEXTURE_RAW_MILD - 5.0) == 1.0


def test_to_severity_above_last_threshold_clamps_to_five():
    assert S.to_severity("texture", S.TEXTURE_RAW_MAX + 1000.0) == 5.0


def test_to_severity_interpolates_between_named_anchors():
    lo, hi = S.TEXTURE_RAW_MODERATE, S.TEXTURE_RAW_NOTABLE
    midpoint = (lo + hi) / 2.0
    assert S.to_severity("texture", midpoint) == pytest.approx(2.5, abs=1e-9)
    assert S.to_severity("texture", lo) == pytest.approx(2.0, abs=1e-9)
    assert S.to_severity("texture", hi) == pytest.approx(3.0, abs=1e-9)


def test_to_severity_rounds_to_one_decimal():
    lo, hi = S.RED_RAW_MILD, S.RED_RAW_MODERATE
    raw = lo + 0.37 * (hi - lo)
    sev = S.to_severity("red", raw)
    assert round(sev, 1) == sev


def test_bands_cover_every_concern():
    assert set(S.CONCERNS) == set(C.CONCERNS)
    assert set(S.CONCERNS) <= set(S.BANDS)
    # `BANDS` is a REGISTRY of live band tables, not a concern list: it
    # additionally holds the richer per-lesion/per-line tables
    # `analysis.pores`/`analysis.wrinkles` actually score against, so
    # `recalibrate_band` can reach them (they are not concerns of their
    # own — see severity.py's own comment at the registration site).
    assert set(S.BANDS) - set(S.CONCERNS) == {
        "pores_lesion", "wrinkles_line_depth", "wrinkles_line_response"}


# ---------------------------------------------------------------------
# skin_health: weight renormalization
# ---------------------------------------------------------------------


def test_skin_health_all_concerns_perfect_score():
    assert S.skin_health({c: 1.0 for c in S.CONCERNS}) == 100


def test_skin_health_all_concerns_worst_score():
    assert S.skin_health({c: 5.0 for c in S.CONCERNS}) == 0


def test_skin_health_renormalizes_over_present_concerns_only():
    # Only "wrinkles" (weight .25) has a global — renormalized weight is 1.0,
    # so the whole index tracks that one concern's severity linearly.
    assert S.skin_health({"wrinkles": 1.0}) == 100
    assert S.skin_health({"wrinkles": 5.0}) == 0
    assert S.skin_health({"wrinkles": 3.0}) == 50   # midpoint severity -> midpoint health


def test_skin_health_matches_manual_renormalized_formula():
    globals_ = {"red": 2.0, "pores": 4.0}   # weights .20 and .15 -> renorm 4/7, 3/7
    w_red, w_pores = 0.20, 0.15
    total = w_red + w_pores
    penalty = (w_red / total) * (2.0 - 1.0) / 4.0 + (w_pores / total) * (4.0 - 1.0) / 4.0
    expected = round(100.0 - 100.0 * penalty)
    assert S.skin_health(globals_) == expected


def test_skin_health_is_absent_when_nothing_was_scorable():
    """A default of 100 would read as "perfect skin" on the scanned person's
    own report for a capture we could not measure at all. Absence is the only
    honest answer — same rule as a zone with no score key."""
    assert S.skin_health({}) is None
    assert S.skin_health({"red": None, "brown": None}) is None


def test_assembled_payload_omits_skin_health_when_nothing_scorable():
    payload = S.assemble_payload(
        zone_fits={}, metrics={}, overlays_uris={},
        zone_manifest={"version": 1, "zones": []}, source={"engine": "vggt"},
    )
    indices = payload["indices"]
    assert "skin_health" not in indices
    assert indices["method_note"]


# ---------------------------------------------------------------------
# assemble_payload: honesty rules + exact contract key set
# ---------------------------------------------------------------------

_ZONE_IDS = ["forehead", "glabella", "cheek_left", "cheek_right", "nose", "chin", "neck"]


def _manifest() -> dict:
    return {
        "version": 3,
        "zones": [{"id": zid, "name_en": zid, "svg_path": "M 0,0 Z"} for zid in _ZONE_IDS],
    }


def _source() -> dict:
    return {"engine": "vggt", "texture_version": 2, "poses_used": [0, 1, 2]}


def _ok_fit(area: float = 100.0, coverage: float = 0.9) -> dict:
    return {"status": "ok", "coverage": coverage, "area": area}


TOP_LEVEL_KEYS = {
    "analysis_version", "zones_version", "status", "concerns", "indices",
    "measurements", "overlays", "zone_geometry", "source",
}
INDICES_KEYS = {"skin_health", "method_note"}
OK_ZONE_KEYS = {"status", "coverage", "raw", "score"}
INSUFFICIENT_ZONE_KEYS = {"status", "coverage", "raw"}
NOT_SCORED_ZONE_KEYS = {"status"}


def test_assemble_payload_top_level_key_set_matches_contract_exactly():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    assert set(payload) == TOP_LEVEL_KEYS
    assert payload["analysis_version"] == S.ANALYSIS_VERSION
    assert payload["zones_version"] == 3
    assert payload["status"] == "completed"
    assert payload["measurements"] is None
    assert set(payload["indices"]) == INDICES_KEYS
    assert "skin_age_est" not in payload["indices"]
    assert payload["zone_geometry"] == _manifest()
    assert payload["source"] == _source()


def test_assemble_payload_occluded_zone_has_no_score_key():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    zone_fits["nose"] = {"status": "insufficient_data", "coverage": 0.31, "area": 100.0}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())

    nose = payload["concerns"]["red"]["zones"]["nose"]
    assert "score" not in nose
    assert nose["status"] == "insufficient_data"
    assert set(nose) == INSUFFICIENT_ZONE_KEYS


def test_assemble_payload_zone_fit_claims_ok_but_coverage_missing_is_downgraded():
    """A defensive case: zone_fits says "ok" but supplies no coverage
    number — assemble_payload must not trust that blindly into a score."""
    zone_fits = {zid: {"status": "ok"} for zid in _ZONE_IDS}   # no coverage/area
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    for zid in _ZONE_IDS:
        entry = payload["concerns"]["red"]["zones"][zid]
        assert entry["status"] == "insufficient_data"
        assert "score" not in entry


def test_assemble_payload_zone_missing_from_fits_is_not_scored():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS if zid != "neck"}   # neck never attempted
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    neck = payload["concerns"]["red"]["zones"]["neck"]
    assert neck == {"status": "not_scored"}
    assert set(neck) == NOT_SCORED_ZONE_KEYS


def test_assemble_payload_concern_global_absent_below_three_ok_zones():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    # Only 2 zones get a raw metric -> only 2 ok-with-score zones.
    metrics = {"red": {"forehead": 0.5, "glabella": 0.5}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    assert "global" not in payload["concerns"]["red"]
    # the other 5 zones had coverage but no raw -> downgraded, no score
    assert "score" not in payload["concerns"]["red"]["zones"]["nose"]


def test_assemble_payload_concern_global_present_at_three_ok_zones_and_area_weighted():
    zone_fits = {
        "forehead": _ok_fit(area=200.0), "glabella": _ok_fit(area=100.0),
        "cheek_left": _ok_fit(area=100.0),
    }
    metrics = {"red": {"forehead": S.RED_RAW_MODERATE, "glabella": S.RED_RAW_SEVERE,
                       "cheek_left": S.RED_RAW_SEVERE}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    block = payload["concerns"]["red"]
    assert "global" in block
    # scores: forehead=2.0 (w=200), glabella=4.0 (w=100), cheek_left=4.0 (w=100)
    expected = round((200 * 2.0 + 100 * 4.0 + 100 * 4.0) / 400.0, 1)
    assert block["global"] == expected


def test_assemble_payload_ok_zone_key_set():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    for zid in _ZONE_IDS:
        assert set(payload["concerns"]["red"]["zones"][zid]) == OK_ZONE_KEYS


def test_assemble_payload_concern_block_key_set_with_and_without_global():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    metrics_enough = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    metrics_not_enough = {"red": {"forehead": 0.5}}
    payload_ok = S.assemble_payload(zone_fits, metrics_enough, {}, _manifest(), _source())
    payload_absent = S.assemble_payload(zone_fits, metrics_not_enough, {}, _manifest(), _source())
    assert set(payload_ok["concerns"]["red"]) == {"zones", "global"}
    assert set(payload_absent["concerns"]["red"]) == {"zones"}


def test_assemble_payload_overlays_pass_through():
    overlays = {"wrinkles": {"uri": "overlays/overlay_wrinkles.png", "space": "uv"}}
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    payload = S.assemble_payload(zone_fits, {}, overlays, _manifest(), _source())
    assert payload["overlays"] == overlays


def test_assemble_payload_empty_overlays_defaults_to_empty_dict():
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}
    payload = S.assemble_payload(zone_fits, {}, {}, _manifest(), _source())
    assert payload["overlays"] == {}


# ---------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------


def test_pipeline_is_deterministic_across_runs():
    img = _synthetic_skin_patch()
    h, w = img.shape[:2]
    face = _full_mask(h, w)
    zone_fits = {zid: _ok_fit() for zid in _ZONE_IDS}

    def run() -> str:
        zones = {zid: face for zid in _ZONE_IDS}
        metrics = C.compute_zone_metrics({C.MODE_BROWN: img}, zones, face)
        payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
        return json.dumps(payload, sort_keys=True)

    assert run() == run()


# ═══════════════════════════════════════════════════════════════════════
# brown_spots — merged units, and a face total that is not a mean of percentages
# ═══════════════════════════════════════════════════════════════════════


def _bs_block(units, zones, *, available=True):
    return {"concern": "brown_spots", "available": available, "source_modes": [2],
            "units": units, "bands_provisional": True, "flags": [], "reason_absent": None,
            "zones": zones, "global": None, "lesions": [], "uv_space": "atlas"}


def _zone(count, total_area, zone_area, by_class=None):
    return {"count": count, "total_area": total_area, "zone_area": zone_area,
            "pct_coverage": 100.0 * total_area / zone_area if zone_area else 0.0,
            "by_class": by_class or {}}


def test_poses_scaled_differently_merge_to_mixed_units():
    """A fixture-scaled front plus nominal-scaled sides is the COMMON case,
    not a corner: only the front pose sees the chin cup. First-one-wins would
    put a millimetre label on lesions measured against a standard face."""
    merged = C.merge_new_concern_payloads([
        {"brown_spots": _bs_block("mm", {"cheek_left": _zone(3, 6.0, 1000.0)})},
        {"brown_spots": _bs_block("relative", {"cheek_right": _zone(2, 900.0, 90000.0)})},
    ])["brown_spots"]

    assert merged["units"] == "mixed"
    # ...and having said "mixed", it must not publish an AREA in no unit —
    # but a count has no unit, and every real scan is mixed (fixture-scaled
    # front pose, nominal sides), so the count must still be there.
    t = merged["totals"]
    assert t is not None and t["area"] is None and t["area_pct"] is None and t["measured_area"] is None, \
        "a mm2 area summed with a px2 area is not an area"
    assert isinstance(t["count"], int) and isinstance(t["by_subtype"], dict)


def test_one_scale_across_poses_keeps_its_units_and_totals():
    merged = C.merge_new_concern_payloads([
        {"brown_spots": _bs_block("mm", {"cheek_left": _zone(3, 6.0, 1000.0)})},
        {"brown_spots": _bs_block("mm", {"cheek_right": _zone(2, 4.0, 3000.0)})},
    ])["brown_spots"]

    assert merged["units"] == "mm"
    assert merged["totals"]["count"] == 5
    assert merged["totals"]["area"] == pytest.approx(10.0)


def test_the_face_area_ratio_is_area_weighted_not_a_mean_of_zone_ratios():
    """A 1%-covered forehead and a 21%-covered nose is not an 11% face — the
    forehead is ~19x the nose's area, so the true figure is near 2%."""
    zones = {
        "forehead": _zone(10, 10.0, 1000.0),     # 1.0%
        "nose":     _zone(20, 11.0, 52.38),      # 21.0%
    }
    totals = C.brown_spot_totals(zones, "mm")

    naive_mean = (1.0 + 21.0) / 2
    assert totals["area_pct"] == pytest.approx(100.0 * 21.0 / 1052.38, rel=1e-3)
    assert totals["area_pct"] < 3.0
    assert abs(totals["area_pct"] - naive_mean) > 8.0


def test_an_unmeasured_face_reports_no_coverage_rather_than_zero_coverage():
    """0% reads as "we looked and found none"; the truth is that no zone was
    measured at all."""
    assert C.brown_spot_totals({}, "mm")["area_pct"] is None


def test_totals_carry_the_subtype_split_the_panel_renders():
    zones = {
        "cheek_left":  _zone(3, 6.0, 1000.0, {"freckle": 2, "lentigo": 1}),
        "cheek_right": _zone(2, 4.0, 1000.0, {"freckle": 1, "melasma": 1}),
    }
    totals = C.brown_spot_totals(zones, "mm")
    assert totals["by_subtype"] == {"freckle": 3, "lentigo": 1, "melasma": 1}
    assert sum(totals["by_subtype"].values()) == totals["count"]
