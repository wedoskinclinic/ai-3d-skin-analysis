# SPDX-License-Identifier: Apache-2.0
"""analysis.pigment — the `pigment` concern (continuous melanin-evenness
field) and the `brown` upgrade (discrete lesion classification).

Every fixture here is synthetic with a KNOWN ground truth (a melanin field
built from an exact mean/SD, a hand-placed circle of a known radius, a pair
of hand-placed blobs at a known mirrored position) — never a bare "returns a
dict" check. No network, no GPU, no mediapipe.

THE bias test (`test_pigment_severity_*`) is the single most important test
in this file — the load-bearing bias-safety rule: severity must be driven
by unevenness (SD, spread), never by absolute melanin. A bug that let mean
leak into severity would be a clinical/fairness bug, not a cosmetic one.

Noise-fixture note: several detection-pipeline tests build a background with
SPATIALLY CORRELATED noise (i.i.d. noise blurred by a small Gaussian) rather
than raw per-pixel i.i.d. noise. This is deliberate, not decoration —
verified empirically while building this suite: `lesions.local_background`'s
median-filter background estimate cannot distinguish genuine skin texture
from i.i.d. per-pixel noise (there is no spatial trend to "see through"),
which starves `lesions.robust_floor`'s median/MAD of the separation it
needs. Real skin melanin texture is smooth at the pixel scale this pipeline
works at; a correlated-noise fixture is the honest stand-in, not an
IID-noise fixture (which every other `analysis/lesions.py`-adjacent test in
this repo also avoids for spot-detection fixtures — see
`test_lesions.py::test_local_background_tracks_smooth_trend...`'s own smooth
`true_bg`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import math

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import lesions as L  # noqa: E402
from ai3dskin.analysis import pigment as P  # noqa: E402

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
    """Spatially-correlated noise field — see module docstring for why this
    (not raw i.i.d. noise) is the right stand-in for skin texture."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, amp, (h, w))
    return cv2.GaussianBlur(raw, (0, 0), sigmaX=blur_sigma)


def _rgb_from_gray(gray01: np.ndarray) -> np.ndarray:
    """A [0,1] plane -> a flat HxWx3 uint8 RGB `mode_images`-style image
    (arbitrary but fixed mapping — only used by the CPL-sourcing wrapper
    tests, which don't need a specific melanin value, just "CPL present")."""
    u8 = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    return np.stack([u8] * 3, axis=-1)


PX_PER_MM = 8.0   # shared scale for every metric-mode test in this file


# =====================================================================
# melanin_index_map
# =====================================================================


def test_melanin_index_map_absent_without_cpl():
    h, w = 40, 40
    face = _full_mask(h, w)
    assert P.melanin_index_map({}, face) is None
    assert P.melanin_index_map({P.MODE_CPL - 1: np.zeros((h, w, 3), np.uint8)}, face) is None


def test_melanin_index_map_present_with_cpl():
    h, w = 60, 60
    face = _full_mask(h, w)
    cpl = np.full((h, w, 3), 180, dtype=np.uint8)
    out = P.melanin_index_map({P.MODE_CPL: cpl}, face)
    assert out is not None
    assert out.shape == (h, w)
    assert out.dtype == np.float64


# =====================================================================
# mirrored zone vocabulary
# =====================================================================


def test_mirror_zone_pairs_are_symmetric_and_cover_known_bilateral_zones():
    for zid, partner in P.MIRROR_ZONE_PAIRS.items():
        assert P.MIRROR_ZONE_PAIRS[partner] == zid
    for stem in ("cheek", "jaw", "periorbital"):
        assert P.MIRROR_ZONE_PAIRS[f"{stem}_left"] == f"{stem}_right"
        assert P.MIRROR_ZONE_PAIRS[f"{stem}_right"] == f"{stem}_left"
    # unilateral zones never appear as keys
    assert "forehead" not in P.MIRROR_ZONE_PAIRS
    assert "nose" not in P.MIRROR_ZONE_PAIRS


# =====================================================================
# _tone_stats / severity bands — exact ground truth
# =====================================================================


def test_tone_stats_matches_hand_computed_moments():
    vals = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    stats = P._tone_stats(vals)
    assert set(stats) == set(P.TONE_STAT_KEYS)
    assert stats["mean"] == pytest.approx(0.55)
    assert stats["sd"] == pytest.approx(float(np.std(vals, ddof=0)))
    assert stats["n_px"] == 10
    p10, p90 = np.percentile(vals, [10, 90])
    assert stats["p90_p10_spread"] == pytest.approx(p90 - p10)


def test_to_pigment_severity_clamps_below_first_and_above_last_band():
    assert P.to_pigment_severity(0.0, 0.0) == 1.0
    assert P.to_pigment_severity(10.0, 10.0) == 5.0


def test_to_pigment_severity_interpolates_between_named_anchors():
    lo, hi = P.PIGMENT_UNEVENNESS_MODERATE, P.PIGMENT_UNEVENNESS_NOTABLE
    mid = (lo + hi) / 2.0
    # spread=0 isolates the SD-only half of `_unevenness_raw`; feed 2x the
    # target raw as `sd` so `0.5*sd + 0.5*0 == raw` lands exactly on target.
    assert P.to_pigment_severity(2 * lo, 0.0) == pytest.approx(2.0, abs=1e-9)
    assert P.to_pigment_severity(2 * hi, 0.0) == pytest.approx(3.0, abs=1e-9)
    assert P.to_pigment_severity(2 * mid, 0.0) == pytest.approx(2.5, abs=1e-9)


def test_unevenness_raw_combines_sd_and_spread_equally():
    # spread alone (sd=0) must drive the SAME raw as its SD-equivalent value
    # (spread/GAUSSIAN_P90_P10_TO_SD) fed through the SD argument instead —
    # `_unevenness_raw` averages `sd` with `spread/K`, so `raw(0, K*x) ==
    # raw(x, 0)` for any x: 0.5*0 + 0.5*(K*x/K) == 0.5*x + 0.5*0.
    spread = 10.0
    sd_equivalent = spread / P.GAUSSIAN_P90_P10_TO_SD
    raw_from_spread = P._unevenness_raw(0.0, spread)
    raw_from_equivalent_sd = P._unevenness_raw(sd_equivalent, 0.0)
    assert raw_from_spread == pytest.approx(raw_from_equivalent_sd)


def test_pigment_bands_strictly_increasing():
    thresholds = [t for t, _ in P.PIGMENT_BANDS]
    assert thresholds == sorted(thresholds)
    assert len(set(thresholds)) == len(thresholds)


# =====================================================================
# *** THE BIAS TEST *** — the single most important rule here
# =====================================================================


def test_pigment_severity_identical_for_very_different_means_same_unevenness():
    """Two synthetic melanin fields with the SAME noise pattern (hence
    IDENTICAL SD and P90-P10 spread) translated to VERY different means
    (0.15 vs 0.85 — a light-skinned vs a deep-skinned constitutive tone)
    must produce the EXACT SAME severity. `noise` is generated ONCE and
    reused for both fields (not independently sampled) so SD/spread match
    EXACTLY, not just approximately — this isolates the claim from any
    sampling-variance ambiguity."""
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    rng = np.random.default_rng(101)
    noise = rng.normal(0.0, 0.05, (h, w))

    light_field = 0.15 + noise
    dark_field = 0.85 + noise

    light = P.pigment_field_stats(light_field, zones, face)["zones"]["z"]
    dark = P.pigment_field_stats(dark_field, zones, face)["zones"]["z"]

    assert light["mean"] == pytest.approx(0.15 + noise.mean())
    assert dark["mean"] == pytest.approx(0.85 + noise.mean())
    assert abs(light["mean"] - dark["mean"]) > 0.5   # means are genuinely very different

    assert light["sd"] == pytest.approx(dark["sd"])                     # SD: exactly equal
    assert light["p90_p10_spread"] == pytest.approx(dark["p90_p10_spread"])  # spread: exactly equal
    assert light["severity"] == dark["severity"]                        # => severity: exactly equal


def test_pigment_severity_worsens_only_for_the_zone_whose_sd_actually_rose():
    """Continuation of the SAME scenario: now raise the SD on the DARK
    field only (scale its own noise up) and leave the light field
    untouched. Only the dark field's severity may change, and it must
    WORSEN (increase) — proving severity tracks unevenness, not the mean
    that also happens to differ between the two fields."""
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    rng = np.random.default_rng(101)
    noise = rng.normal(0.0, 0.05, (h, w))

    light_field = 0.15 + noise
    dark_uneven_field = 0.85 + noise * 4.0   # SD now 4x larger

    light = P.pigment_field_stats(light_field, zones, face)["zones"]["z"]
    dark_uneven = P.pigment_field_stats(dark_uneven_field, zones, face)["zones"]["z"]

    assert dark_uneven["sd"] == pytest.approx(light["sd"] * 4.0, rel=1e-6)
    assert dark_uneven["severity"] > light["severity"]
    assert dark_uneven["tone_evenness"] < light["tone_evenness"]


def test_fitzpatrick_band_normalization_is_the_identity():
    """THE OTHER HALF OF THE BIAS RULE — and the one no other test covers.

    `to_pigment_severity` multiplies its raw by
    `FITZPATRICK_BAND_NORMALIZATION[fitzpatrick]`, and `fitzpatrick` comes
    from `estimate_fitzpatrick`, which is a pure function of MEAN MELANIN.
    So a non-identity table is absolute skin tone moving a clinical score
    through the one live pathway the mean-leak test above cannot see (it
    only exercises `fitzpatrick=None`). Replacing this table with e.g.
    {"I": 0.7 ... "VI": 1.6} — literally "deeper skin scores worse" — used
    to leave the WHOLE suite green.

    Changing these values requires a golden set AND an explicit fairness
    review. This assertion is the CI signal that says so."""
    assert set(P.FITZPATRICK_BAND_NORMALIZATION) == set(P.FITZPATRICK_TYPES)
    assert set(P.FITZPATRICK_BAND_NORMALIZATION.values()) == {1.0}


@pytest.mark.parametrize("sd,spread", [(0.02, 0.05), (0.09, 0.23), (0.18, 0.46)])
def test_pigment_severity_is_identical_for_every_fitzpatrick_type(sd, spread):
    """The behavioural twin of the assertion above: at fixed unevenness,
    every Fitzpatrick type — the estimator's entire output range — must
    score the same. Structural (no `mean` parameter) + tabular (identity
    factors) + behavioural (this) is what makes the bias rule actually
    hold, since the type itself is derived from the mean."""
    baseline = P.to_pigment_severity(sd, spread, None)
    for fz_type in P.FITZPATRICK_TYPES:
        assert P.to_pigment_severity(sd, spread, fz_type) == baseline, (
            f"Fitzpatrick {fz_type} scores differently at identical unevenness — "
            "absolute skin tone is moving a clinical score")


def test_estimate_fitzpatrick_spans_its_whole_range_over_plausible_means():
    """Fixture invariant behind the test above: the estimator really does
    return different types for different mean melanin, so "identical
    severity for every type" is a meaningful claim rather than a vacuous
    one about a constant."""
    seen = {P.estimate_fitzpatrick({z: m for z in P.FITZPATRICK_UNEXPOSED_ZONES})
            for m in (0.05, 0.25, 0.45, 0.60, 0.75, 0.95)}
    assert seen == set(P.FITZPATRICK_TYPES)


def test_to_pigment_severity_signature_has_no_mean_parameter():
    """Structural enforcement, not just a behavioural check: `mean` cannot
    leak into severity because the function computing it never receives
    it. A future edit that tried to add a `mean` argument would have to
    change this signature, which is the point."""
    import inspect
    params = list(inspect.signature(P.to_pigment_severity).parameters)
    assert "mean" not in params
    assert params[:2] == ["sd", "spread_p90_p10"]


# =====================================================================
# tone_evenness_headline — monotonic in 1/SD
# =====================================================================


def test_tone_evenness_headline_is_100_at_zero_sd():
    assert P.tone_evenness_headline(0.0) == 100


def test_tone_evenness_headline_strictly_decreases_as_sd_increases():
    sds = [0.0, 0.01, 0.05, P.evenness_sd_ref(), 0.2, 1.0]
    headlines = [P.tone_evenness_headline(s) for s in sds]
    assert headlines == sorted(headlines, reverse=True)
    assert len(set(headlines)) == len(headlines)   # strictly, not just non-increasing


def test_tone_evenness_headline_is_50_at_its_own_reference_sd():
    assert P.tone_evenness_headline(P.evenness_sd_ref()) == 50


def test_tone_evenness_headline_stays_bounded_for_extreme_sd():
    assert 0 <= P.tone_evenness_headline(1000.0) <= 1


def test_tone_evenness_reference_tracks_a_recalibrated_pigment_band():
    """The headline's documented invariant — "headline == 50 at the SAME
    SD where severity crosses moderate" — must survive
    `severity.recalibrate_band("pigment", ...)`, which mutates
    `PIGMENT_BANDS` in place. A module-level `PIGMENT_EVENNESS_SD_REF =
    PIGMENT_UNEVENNESS_MODERATE` bound at import kept the OLD anchor, so
    the 0-100 evenness number and the 1-5 severity would quietly start
    telling different stories about the same skin — in the one operation
    whose whole purpose is to make them right."""
    from ai3dskin.analysis import severity as S

    original = list(P.PIGMENT_BANDS)
    new_moderate = 0.30
    try:
        S.recalibrate_band("pigment", [(0.10, 1.0), (new_moderate, 2.0), (0.50, 3.0),
                                        (0.70, 4.0), (0.90, 5.0)])
        assert P.evenness_sd_ref() == pytest.approx(new_moderate)
        assert P.tone_evenness_headline(new_moderate) == 50
        # ... and the two really do still cross together:
        assert P.to_pigment_severity(new_moderate, new_moderate * P.GAUSSIAN_P90_P10_TO_SD) == 2.0
    finally:
        P.PIGMENT_BANDS[:] = original
    assert P.tone_evenness_headline(P.evenness_sd_ref()) == 50


# =====================================================================
# estimate_fitzpatrick
# =====================================================================


def test_estimate_fitzpatrick_absent_without_any_unexposed_zone():
    assert P.estimate_fitzpatrick({}) is None
    assert P.estimate_fitzpatrick({"forehead": 0.5}) is None   # exposed zone only


def test_estimate_fitzpatrick_monotonic_in_mean_melanin():
    light = P.estimate_fitzpatrick({"jaw_left": 0.05, "jaw_right": 0.05})
    mid = P.estimate_fitzpatrick({"jaw_left": 0.5, "jaw_right": 0.5})
    dark = P.estimate_fitzpatrick({"jaw_left": 0.95, "jaw_right": 0.95})
    order = list(P.FITZPATRICK_TYPES)
    assert order.index(light) < order.index(mid) < order.index(dark)


def test_estimate_fitzpatrick_uses_only_unexposed_zones():
    # A very dark EXPOSED zone must not pull the estimate if the unexposed
    # zones are light — only FITZPATRICK_UNEXPOSED_ZONES may contribute.
    result = P.estimate_fitzpatrick({"jaw_left": 0.05, "jaw_right": 0.05, "forehead": 0.99})
    assert result == P.FITZPATRICK_TYPES[0]


# =====================================================================
# pigment_asymmetry
# =====================================================================


def test_pigment_asymmetry_is_zero_for_a_mirror_symmetric_face():
    zone_means = {
        "cheek_left": 0.42, "cheek_right": 0.42,
        "jaw_left": 0.30, "jaw_right": 0.30,
        "periorbital_left": 0.55, "periorbital_right": 0.55,
        "forehead": 0.5,   # unilateral — must not affect the pairwise result
    }
    asym = P.pigment_asymmetry(zone_means)
    assert asym["mean_abs_lr_delta"] == 0.0
    assert asym["pairs_compared"] == 3
    assert all(d == 0.0 for d in asym["per_pair"].values())


def test_pigment_asymmetry_matches_hand_computed_deltas():
    zone_means = {"cheek_left": 0.60, "cheek_right": 0.40, "jaw_left": 0.55, "jaw_right": 0.50}
    asym = P.pigment_asymmetry(zone_means)
    assert asym["pairs_compared"] == 2
    expected = (abs(0.60 - 0.40) + abs(0.55 - 0.50)) / 2.0
    assert asym["mean_abs_lr_delta"] == pytest.approx(expected)


def test_pigment_asymmetry_skips_pairs_missing_one_side():
    # Only cheek_left present (no cheek_right) -> that pair contributes nothing.
    asym = P.pigment_asymmetry({"cheek_left": 0.9})
    assert asym == {"pairs_compared": 0, "mean_abs_lr_delta": None, "per_pair": {}}


# =====================================================================
# pigment_field_stats — zone handling, spot_mask exclusion (exact, hand-built)
# =====================================================================


def test_pigment_field_stats_omits_zones_with_no_covered_pixels():
    h, w = 50, 50
    face = _full_mask(h, w)
    empty_zone = np.zeros((h, w), dtype=bool)
    zones = {"present": face, "absent": empty_zone}
    result = P.pigment_field_stats(np.full((h, w), 0.4), zones, face)
    assert "present" in result["zones"]
    assert "absent" not in result["zones"]


def test_pigment_field_stats_exclude_mask_matches_manually_removing_pixels():
    h, w = 60, 60
    rng = np.random.default_rng(5)
    field = rng.normal(0.4, 0.1, (h, w))
    face = _full_mask(h, w)
    zones = {"z": face}
    exclude = np.zeros((h, w), dtype=bool)
    exclude[:20, :20] = True   # a corner block, arbitrary but fixed

    excluded_stats = P.pigment_field_stats(field, zones, face, exclude_mask=exclude)["zones"]["z"]
    manual_stats = P._tone_stats(field[~exclude])
    assert excluded_stats["mean"] == pytest.approx(manual_stats["mean"])
    assert excluded_stats["sd"] == pytest.approx(manual_stats["sd"])
    assert excluded_stats["n_px"] == manual_stats["n_px"] == int((~exclude).sum())


def test_pigment_field_stats_spot_mask_matches_manually_removing_those_pixels():
    """Exact, hand-built exclusion mask (not routed through blob
    detection) — isolates the EXCLUSION MECHANISM itself from detector
    precision, complementing the full-pipeline test below."""
    h, w = 60, 60
    rng = np.random.default_rng(9)
    field = rng.normal(0.3, 0.08, (h, w))
    face = _full_mask(h, w)
    zones = {"z": face}
    spot_mask = np.zeros((h, w), dtype=bool)
    spot_mask[10:15, 10:15] = True
    spot_mask[40:48, 30:36] = True

    with_exclusion = P.pigment_field_stats(field, zones, face, spot_mask=spot_mask)["zones"]["z"]
    manual = P._tone_stats(field[~spot_mask])
    assert with_exclusion["mean"] == pytest.approx(manual["mean"])
    assert with_exclusion["sd"] == pytest.approx(manual["sd"])
    assert with_exclusion["n_px"] == int((~spot_mask).sum())


def test_pigment_field_stats_exclude_and_spot_mask_compose():
    h, w = 40, 40
    face = _full_mask(h, w)
    zones = {"z": face}
    field = np.full((h, w), 0.5)
    field[:10, :10] = 0.9    # excluded via exclude_mask
    field[30:, 30:] = 0.1    # excluded via spot_mask
    exclude = np.zeros((h, w), dtype=bool)
    exclude[:10, :10] = True
    spot = np.zeros((h, w), dtype=bool)
    spot[30:, 30:] = True

    result = P.pigment_field_stats(field, zones, face, exclude_mask=exclude, spot_mask=spot)
    # every remaining pixel is exactly 0.5 -> SD must be exactly 0
    assert result["zones"]["z"]["sd"] == 0.0
    assert result["zones"]["z"]["mean"] == pytest.approx(0.5)


# =====================================================================
# pigment_face_aggregate
# =====================================================================


def test_pigment_face_aggregate_empty_input():
    assert P.pigment_face_aggregate({}) == {}


def test_pigment_face_aggregate_matches_unweighted_mean_of_zone_stats():
    zone_stats = {
        "a": {"mean": 0.2, "sd": 0.02, "p90_p10_spread": 0.05},
        "b": {"mean": 0.6, "sd": 0.10, "p90_p10_spread": 0.20},
        "c": {"mean": 0.4, "sd": 0.06, "p90_p10_spread": 0.125},
    }
    face = P.pigment_face_aggregate(zone_stats)
    assert face["zones_measured"] == 3
    assert face["mean"] == pytest.approx(0.4)
    assert face["sd"] == pytest.approx(0.06)
    assert face["p90_p10_spread"] == pytest.approx(0.125)
    assert face["severity"] == P.to_pigment_severity(0.06, 0.125)
    assert face["tone_evenness"] == P.tone_evenness_headline(0.06)


@pytest.mark.parametrize("n_zones", [1, 2])
def test_pigment_face_aggregate_is_gated_at_min_ok_zones(n_zones):
    """"Tone evenness" is a WHOLE-FACE headline — from one or two zones it is
    not a face measurement. Every sibling concern (`uv_spots`,
    `porphyrin`, `acne`) and `severity._concern_block` gate their `global`
    at 3 ok zones; without the same gate here a partially-covered scan
    shipped a confident pigment headline next to correctly-absent globals
    for everything else, which reads as "pigment was measurable and the
    others weren't"."""
    stats = {"mean": 0.4, "sd": 0.20, "p90_p10_spread": 0.5}
    zone_stats = {f"z{i}": dict(stats) for i in range(n_zones)}
    assert n_zones < P.MIN_OK_ZONES_FOR_GLOBAL
    face = P.pigment_face_aggregate(zone_stats)
    assert face == {"zones_measured": n_zones}
    assert "severity" not in face and "tone_evenness" not in face
    # ... and the same stats DO produce a headline once coverage is there.
    zone_stats[f"z{n_zones}"] = dict(stats)
    if n_zones + 1 >= P.MIN_OK_ZONES_FOR_GLOBAL:
        assert P.pigment_face_aggregate(zone_stats)["severity"] is not None


# =====================================================================
# compute_pigment — mode_images wrapper (CPL absence propagation)
# =====================================================================


def test_compute_pigment_absent_without_cpl():
    h, w = 40, 40
    face = _full_mask(h, w)
    zones = {"z": face}
    assert P.compute_pigment({}, zones, face) is None


def test_compute_pigment_present_with_cpl_and_device_score_passthrough():
    h, w = 60, 60
    face = _full_mask(h, w)
    zones = {"z": face}
    cpl = np.full((h, w, 3), 170, dtype=np.uint8)
    result = P.compute_pigment({P.MODE_CPL: cpl}, zones, face, device_score=61.0)
    assert result is not None
    assert "z" in result["zones"]
    assert result["bands_provisional"] is True
    assert result["device_score"] == 61.0
    assert result["device_scale"] == "0-100-higher-better"


def test_compute_pigment_omits_device_score_when_not_supplied():
    h, w = 40, 40
    face = _full_mask(h, w)
    zones = {"z": face}
    cpl = np.full((h, w, 3), 170, dtype=np.uint8)
    result = P.compute_pigment({P.MODE_CPL: cpl}, zones, face)
    assert "device_score" not in result
    assert "device_scale" not in result


# =====================================================================
# classify_brown_spots — geometry recovery (isolated, exact ground truth)
# =====================================================================


def test_a_spot_is_graded_by_how_much_pigment_it_carries():
    """The grade must track CONTRAST, not size. Three discs of identical
    radius and increasing melanin excess must come back mild / moderate /
    severe in that order — if grade tracked area instead, all three would
    tie."""
    h = w = 400
    face = np.ones((h, w), dtype=bool)
    mel = np.zeros((h, w), np.float64)
    # A flat field: the residual spread is ~0, so the detection cut is the
    # BROWN_SPOT_CONTRAST_MIN floor and the grade cuts are its ratios.
    # Peaks chosen to straddle those cuts from both sides.
    cut = P.BROWN_SPOT_CONTRAST_MIN
    lo, hi = cut * P.BROWN_SPOT_GRADE_RATIOS[0], cut * P.BROWN_SPOT_GRADE_RATIOS[1]
    depths = [(cut + lo) / 2, (lo + hi) / 2, hi + 0.2]
    # Radius well above the freckle-scale read (0.3mm = 2.4px here): the
    # read erodes a faint disc's edge by ~sigma and dilates a dark one's by
    # about as much, which on a 12px disc was a 2x area spread.
    for k, depth in enumerate(depths):
        cv2.circle(mel, (60 + 130 * k, 200), 30, depth, thickness=-1)
    result = P.classify_brown_spots(mel, {"cheek_left": face}, face, px_per_mm=8.0)
    spots = sorted((l for l in result["lesions"] if l.kind == "brown_spot"),
                    key=lambda l: l.centroid_uv[0])
    assert [l.subtype for l in spots] == list(P.BROWN_SPOT_SUBTYPES), (
        f"expected one spot per grade in ascending order, got "
        f"{[(l.subtype, round(l.intensity, 3)) for l in spots]}")
    areas = [l.area for l in spots]
    assert max(areas) - min(areas) < 0.5 * max(areas), (
        "fixture invariant: the three discs must be near-identical in area, "
        "or this test cannot tell contrast-grading from size-grading")


def test_no_brown_spot_is_ever_ungraded():
    """Every detected spot clears `BROWN_SPOT_CONTRAST_MIN` by construction,
    so it always lands in a tier. `subtype=None` used to be more than half
    the output of the morphological classifier this replaced; a null here
    now means a real bug, not an honest "could not tell"."""
    h = w = 240
    result = P.classify_brown_spots(_spotty_face(h, w), _two_zones(h, w),
                                     _full_mask(h, w), px_per_mm=SPOTTY_PX_PER_MM)
    spots = [l for l in result["lesions"] if l.kind == "brown_spot"]
    assert spots, "fixture invariant: this scene must produce point spots"
    assert all(l.subtype in P.BROWN_SPOT_SUBTYPES for l in spots), (
        f"ungraded spots reached the caller: "
        f"{sorted({l.subtype for l in spots} - set(P.BROWN_SPOT_SUBTYPES))}")


def test_an_elongated_dark_ribbon_is_not_a_spot():
    """A crease, a lash line and a stray hair are all long, thin and dark,
    and every one of them clears a pure contrast threshold. Before the shape
    gate they dominated the severe tier on a real face, tracing the anatomy.

    The ribbon here carries a HIGHER peak than the disc beside it, so a
    detector without the gate would rank it as the more severe finding."""
    h = w = 400
    face = np.ones((h, w), dtype=bool)
    mel = np.zeros((h, w), np.float64)
    cv2.line(mel, (40, 120), (360, 120), 0.45, thickness=7)   # ribbon, elongation ~46
    cv2.circle(mel, (200, 280), 12, 0.35, thickness=-1)        # a genuine spot
    result = P.classify_brown_spots(mel, {"cheek_left": face}, face, px_per_mm=8.0)
    spots = [l for l in result["lesions"] if l.kind == "brown_spot"]
    assert len(spots) == 1, (
        f"expected only the disc to survive the shape gate, got {len(spots)} spots")
    # Compare in the module's OWN uv convention rather than assuming the
    # raster orientation — `_default_px_to_uv` flips v, and hardcoding
    # `280 / h` here silently asserts the ribbon instead of the disc.
    expect_u, expect_v = P._default_px_to_uv((h, w))(200.0, 280.0)
    got_u, got_v = spots[0].centroid_uv
    assert abs(got_v - expect_v) < 0.05 and abs(got_u - expect_u) < 0.05, (
        f"the surviving spot is at {(round(got_u, 3), round(got_v, 3))}, not the "
        f"disc at {(round(expect_u, 3), round(expect_v, 3))} — the ribbon was kept")


# =====================================================================
# classify_brown_spots — shared multi-zone scene
# =====================================================================
#
# One 800x800 canvas, three zones (cheek_left/right + a nose strip), used
# by the zone-assignment, exclusion and patch-handoff tests below.
#
# The morphological scenario this section used to carry (isolated sharp
# blob -> lentigo, clustered small blobs -> freckles, mirrored diffuse pair
# -> melasma) went away with the classifier it exercised; grading is
# covered by `test_a_spot_is_graded_by_how_much_pigment_it_carries` and
# friends above.


def _classification_zone_masks(h: int = 800, w: int = 800) -> dict[str, np.ndarray]:
    return {
        "cheek_right": _rect_mask(h, w, 100, 350, 300, 600),
        "cheek_left": _rect_mask(h, w, 450, 700, 300, 600),
        "nose": _rect_mask(h, w, 380, 420, 50, 750),
    }


def _classification_face_mask(zone_masks: dict[str, np.ndarray]) -> np.ndarray:
    face = np.zeros(next(iter(zone_masks.values())).shape, dtype=bool)
    for m in zone_masks.values():
        face |= m
    return face


def test_classify_brown_spots_relative_units_when_not_metric():
    h, w = 800, 800
    zone_masks = _classification_zone_masks(h, w)
    face = _classification_face_mask(zone_masks)
    rng = np.random.default_rng(17)
    melanin = np.clip(rng.normal(0.05, 0.008, (h, w)), 0.0, None)
    cv2.circle(melanin, (400, 500), 16, 0.35, thickness=-1, lineType=cv2.LINE_8)

    result = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=None)
    assert result["units"] == "relative"
    assert len(result["lesions"]) >= 1


def test_classify_brown_spots_empty_zone_masks_returns_no_lesions():
    h, w = 60, 60
    face = _full_mask(h, w)
    melanin = np.full((h, w), 0.2)
    result = P.classify_brown_spots(melanin, {}, face, px_per_mm=PX_PER_MM)
    # Key set asserted by NAME rather than by whole-dict equality: the values
    # include numpy arrays, whose `==` is elementwise, so a dict comparison
    # raises on ambiguity instead of failing with a readable diff.
    #
    # `"footprints"` is ABSENT here, not present-with-`None`: E4b's patch pass
    # needs the point footprint map INTERNALLY regardless of what the caller
    # asked for (to dedup against it), so it is now always built and only
    # ATTACHED to the result when requested — matching E5b's UV contract
    # exactly, "same pattern" including this detail.
    assert set(result) == {"lesions", "zone_counts", "spot_mask",
                            "units", "source_modes", "uv_space"}
    assert result["lesions"] == []
    assert result["zone_counts"] == {}
    assert result["units"] == "mm"
    assert result["source_modes"] == [P.MODE_CPL]
    assert result["uv_space"] == L.UV_SPACE_PHOTO_FRAME_APPROX
    assert result["spot_mask"].shape == (h, w)
    assert not result["spot_mask"].any()
    assert "footprints" not in result


# =====================================================================
# PIH: co-located with a resolved acne lesion overrides classification
# =====================================================================


# =====================================================================
# *** brown spots excluded from the pigment field ***
# =====================================================================


def test_brown_spots_excluded_from_pigment_field_full_pipeline():
    """The other mandatory test: a face WITH spots, once those spots are
    excluded via `classify_brown_spots`' own `spot_mask`, must give a
    pigment SD close to the same face WITH THE SPOTS NEVER ADDED — and
    much closer than the un-excluded ("with spots") SD, which must be
    visibly inflated by the outliers."""
    h, w = 600, 600
    zone_masks = {"z": _full_mask(h, w)}
    face = _full_mask(h, w)

    background = _smooth_noise(h, w, seed=21, amp=0.01, blur_sigma=4.0)
    clean = np.clip(0.15 + background, 0.0, None)

    with_spots = clean.copy()
    for cx, cy in [(150, 150), (450, 450)]:
        cv2.circle(with_spots, (cx, cy), 12, 0.5, thickness=-1, lineType=cv2.LINE_8)

    brown = P.classify_brown_spots(with_spots, zone_masks, face, px_per_mm=PX_PER_MM)
    assert len(brown["lesions"]) == 2   # both hand-placed spots recovered
    spot_mask = brown["spot_mask"]

    sd_clean = P.pigment_field_stats(clean, zone_masks, face)["zones"]["z"]["sd"]
    sd_contaminated = P.pigment_field_stats(with_spots, zone_masks, face)["zones"]["z"]["sd"]
    sd_excluded = P.pigment_field_stats(
        with_spots, zone_masks, face, spot_mask=spot_mask)["zones"]["z"]["sd"]

    assert sd_contaminated > sd_clean * 5   # the un-excluded field is visibly inflated
    assert sd_excluded == pytest.approx(sd_clean, rel=0.2)   # excluded ~= spot-free baseline
    assert sd_excluded < sd_contaminated / 5   # exclusion did the overwhelming majority of the work


def test_brown_spot_mask_covers_a_meaningful_but_not_excessive_fraction():
    """Sanity bound on `_spot_mask_from_blobs`'s own inflation margin: it
    must cover more than the bare stamped area (the margin is real) but
    stay a small minority of the whole face (it must not degenerate into
    "exclude almost everything", which would silently gut the pigment
    concern's own sample)."""
    h, w = 600, 600
    zone_masks = {"z": _full_mask(h, w)}
    face = _full_mask(h, w)
    background = _smooth_noise(h, w, seed=23, amp=0.01, blur_sigma=4.0)
    with_spots = np.clip(0.15 + background, 0.0, None)
    cv2.circle(with_spots, (300, 300), 12, 0.5, thickness=-1, lineType=cv2.LINE_8)

    brown = P.classify_brown_spots(with_spots, zone_masks, face, px_per_mm=PX_PER_MM)
    frac = brown["spot_mask"].mean()
    assert 0.0005 < frac < 0.05


# =====================================================================
# match_brown_spots
# =====================================================================


def _lesion(kind: str, zone: str, uv: tuple[float, float], id_: str) -> L.Lesion:
    return L.Lesion(id=id_, kind=kind, subtype=None, zone=zone, centroid_uv=uv,
                     area=1.0, diameter=1.0, elevation=None, intensity=0.5, confidence=0.9)


def test_match_brown_spots_filters_to_brown_spot_kind_only():
    baseline = [
        _lesion("brown_spot", "nose", (0.5, 0.5), "b1"),
        _lesion("pore", "nose", (0.5, 0.5), "b2"),          # must be ignored
    ]
    target = [
        _lesion("brown_spot", "nose", (0.51, 0.5), "t1"),
        _lesion("acne", "nose", (0.5, 0.5), "t2"),          # must be ignored
    ]
    result = P.match_brown_spots(baseline, target, gate_mm=2.0, px_per_mm=0.5)
    matched_base_ids = {m[0].id for m in result["matched"]}
    matched_tgt_ids = {m[1].id for m in result["matched"]}
    assert matched_base_ids == {"b1"}
    assert matched_tgt_ids == {"t1"}
    all_ids = matched_base_ids | matched_tgt_ids | {b.id for b in result["resolved"]} \
        | {t.id for t in result["new"]}
    assert "b2" not in all_ids and "t2" not in all_ids


# =====================================================================
# detect_brown_spots — mode_images wrapper (CPL absence propagation)
# =====================================================================


def test_detect_brown_spots_absent_without_cpl():
    h, w = 40, 40
    face = _full_mask(h, w)
    assert P.detect_brown_spots({}, {"z": face}, face) is None


def test_detect_brown_spots_present_with_cpl_and_device_score_passthrough():
    h, w = 60, 60
    face = _full_mask(h, w)
    cpl = np.full((h, w, 3), 170, dtype=np.uint8)
    result = P.detect_brown_spots({P.MODE_CPL: cpl}, {"z": face}, face, device_score=52.0)
    assert result is not None
    assert result["device_score"] == 52.0
    assert result["device_scale"] == "0-100-higher-better"
    assert "lesions" in result and "spot_mask" in result


# =====================================================================
# determinism
# =====================================================================


def test_classify_brown_spots_is_deterministic_across_runs():
    h, w = 500, 500
    zone_masks = {"z": _full_mask(h, w)}
    face = _full_mask(h, w)
    rng = np.random.default_rng(31)
    melanin = np.clip(rng.normal(0.1, 0.01, (h, w)), 0.0, None)
    cv2.circle(melanin, (250, 250), 14, 0.4, thickness=-1, lineType=cv2.LINE_8)

    run1 = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=PX_PER_MM)
    run2 = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=PX_PER_MM)

    assert run1["lesions"] == run2["lesions"]           # frozen dataclass equality — exact
    assert run1["zone_counts"] == run2["zone_counts"]
    assert np.array_equal(run1["spot_mask"], run2["spot_mask"])


def test_pigment_field_stats_is_deterministic_across_runs():
    h, w = 100, 100
    rng = np.random.default_rng(33)
    field = rng.normal(0.4, 0.1, (h, w))
    face = _full_mask(h, w)
    zones = {"z": face}
    run1 = P.pigment_field_stats(field, zones, face)
    run2 = P.pigment_field_stats(field, zones, face)
    assert run1 == run2


# ═══════════════════════════════════════════════════════════════════════
# brown_spots — footprints survive the per-zone merge
# ═══════════════════════════════════════════════════════════════════════


#: Scale for `_spotty_face`, and it must be passed explicitly.
#:
#: Without it `_effective_px_per_mm` falls back to "the mask spans a 150mm
#: face", which on a 240px canvas is 1.6 px/mm — at which the fixture's own
#: ellipses measure 84-184 mm^2 and are correctly rejected as patch-scale.
#: The fixture then silently tests nothing. 8 px/mm puts them at ~2-5 mm^2:
#: ordinary brown spots, which is what every test using this scene means.
SPOTTY_PX_PER_MM = 8.0


def _spotty_face(h=240, w=240):
    melanin = np.full((h, w), 0.25, np.float32)
    for (cy, cx, ry, rx) in [(50, 60, 7, 13), (60, 170, 8, 8), (170, 70, 6, 14),
                              (180, 165, 9, 9), (120, 120, 7, 7)]:
        cv2.ellipse(melanin, (cx, cy), (rx, ry), 30, 0, 360, 0.75, -1)
    return cv2.GaussianBlur(melanin, (5, 5), 0)


def _two_zones(h=240, w=240):
    top = np.zeros((h, w), bool); top[:h // 2, :] = True
    bot = np.zeros((h, w), bool); bot[h // 2:, :] = True
    return {"forehead": top, "perioral": bot}


def test_footprint_labels_index_the_merged_lesion_list_not_the_per_zone_one():
    """Detection runs PER ZONE, so every zone's labels start at 1. Merging
    them without re-basing onto the global order would make label 1 mean
    "the first spot in whichever zone" — every zone after the first would
    render in the wrong records' colours, and the picture would still look
    like a face covered in plausible spots."""
    h = w = 240
    melanin, zones = _spotty_face(h, w), _two_zones(h, w)
    face = _full_mask(h, w)

    result = P.classify_brown_spots(melanin, zones, face, px_per_mm=SPOTTY_PX_PER_MM,
                                     emit_footprints=True)
    lesions_out, fp = result["lesions"], result["footprints"]
    assert len(lesions_out) >= 4, "fixture must span both zones"
    assert fp is not None and fp.max() == len(lesions_out)

    # Spots were placed in BOTH halves, so a per-zone-local labelling would
    # collide — this is the assertion that catches it.
    zone_of_label = {}
    for i, les in enumerate(lesions_out):
        ys, _xs = np.where(fp == i + 1)
        assert ys.size, f"lesion {i} has no footprint"
        zone_of_label[i + 1] = les.zone
        in_top = (ys.mean() < h / 2)
        assert (les.zone == "forehead") == in_top, (
            f"lesion {i} is filed under {les.zone} but its footprint sits in "
            f"the {'top' if in_top else 'bottom'} half")
    assert len(set(zone_of_label.values())) == 2, "fixture did not exercise the merge"


def test_footprint_area_matches_the_area_the_record_reports():
    """The number in the panel and the shape on the face must come from the
    same pixels — otherwise a spot can read 4 mm² and be drawn half that."""
    h = w = 240
    result = P.classify_brown_spots(_spotty_face(h, w), _two_zones(h, w),
                                     _full_mask(h, w), px_per_mm=SPOTTY_PX_PER_MM,
                                     emit_footprints=True)
    # `area` is mm^2 on a metric call; the footprint is counted in pixels.
    px2_per_mm2 = SPOTTY_PX_PER_MM ** 2
    for i, les in enumerate(result["lesions"]):
        drawn_mm2 = int((result["footprints"] == i + 1).sum()) / px2_per_mm2
        assert drawn_mm2 == pytest.approx(les.area, rel=0.02)


def test_spot_mask_is_each_spot_grown_to_the_detection_cut():
    """`spot_mask` feeds the double-counting exclusion that keeps a spot's
    pixels out of the continuous `pigment`/`brown` field. It used to be
    equivalent-AREA circles at each centroid; then the detector's own
    footprints; and since the footprints became HALF-MAXIMUM shapes
    (`lesions.GRADED_SPOT_HALF_MAX` — a size that does not move with the
    read's blur or the cut) the mask is each accepted spot grown back out
    to the detection cut: the skirt between half-max and the cut is still
    the spot's pigment, and leaving it in inflated the evenness SD 5x.

    So: every drawn footprint is inside the mask, the mask is larger than
    the footprints, and nothing outside an accepted spot's own threshold
    component is in it.
    """
    h = w = 240
    result = P.classify_brown_spots(_spotty_face(h, w), _two_zones(h, w),
                                     _full_mask(h, w), px_per_mm=SPOTTY_PX_PER_MM,
                                     emit_footprints=True)
    mask, shapes = result["spot_mask"], result["footprints"] > 0
    assert shapes.any(), "fixture invariant: this scene must produce footprints"
    assert np.all(mask[shapes]), "a drawn footprint outside the exclusion mask"
    assert mask.sum() > shapes.sum(), "the skirt below half-maximum is not excluded"
    # nothing far from any spot: the mask is a grown footprint, not a field
    import cv2
    far = cv2.dilate(shapes.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    assert not mask[~far].any(), "exclusion reaches texels no accepted spot could own"


# ═══════════════════════════════════════════════════════════════════════
# E4b — macro patches for brown spots (same pattern as E5b / UV spots)
# ═══════════════════════════════════════════════════════════════════════


def _brown_patch_scene(h=800, w=800, band_centre=(350, 330), n_points=()):
    """A melanin field: realistic baseline noise, one elongated ~30x8mm
    melanin-EXCESS band with BLOTCHY internal texture (the structure a
    clinician circles), and optionally some independent small round blobs
    for the point detector to classify.

    The blotchiness is load-bearing, not decoration: a SMOOTH uniform-fill
    ellipse of this size is well within `BROWN_SPOT_SCALE_RANGE_MM`'s own
    30mm reach, and the point pass legitimately Otsu-refines it as ONE valid
    blob (classified `lentigo` by `_classify_one`, correctly, since it never
    got a mirrored partner) — the dedup then (correctly) drops the patch
    pass's candidate as a duplicate, and the resulting fixture tests nothing
    about patches at all. Real internal texture — many small overlapping
    blobs of varying depth, confined to the band's silhouette — defeats the
    point pass's circularity/single-blob assumptions (confirmed empirically:
    0 point blobs on this exact fixture) while the median-based patch pass,
    built to survive exactly this kind of texture, still finds the whole
    region as one piece.
    """
    rng = np.random.default_rng(23)
    melanin = np.clip(rng.normal(0.05, 0.008, (h, w)), 0.0, None)
    band = np.zeros((h, w), np.uint8)
    cv2.ellipse(band, band_centre, (int(15 * PX_PER_MM), int(4 * PX_PER_MM)),
                20, 0, 360, 1, -1)
    ys, xs = np.where(band.astype(bool))
    patchy = np.zeros((h, w), np.float64)
    for _ in range(300):
        j = int(rng.integers(0, len(ys)))
        cy, cx = int(ys[j]), int(xs[j])
        r = int(rng.integers(4, 11))
        depth = float(rng.uniform(0.10, 0.30))
        cv2.circle(patchy, (cx, cy), r, depth, -1)
    melanin = np.maximum(melanin, cv2.GaussianBlur(patchy, (5, 5), 0))
    for cx, cy in n_points:
        cv2.circle(melanin, (cx, cy), 16, 0.35, thickness=-1, lineType=cv2.LINE_8)
    return melanin


def test_brown_footprints_are_off_by_default_and_indexed_when_asked_for():
    zone_masks = _classification_zone_masks()
    face = _classification_face_mask(zone_masks)
    melanin = _brown_patch_scene(band_centre=(120, 450))

    plain = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=PX_PER_MM)
    assert "footprints" not in plain, "the map must not ride along unrequested"

    out = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=PX_PER_MM,
                                  emit_footprints=True)
    fp = out["footprints"]
    assert fp is not None and fp.max() == len(out["lesions"])


# ── no macro-patch pass ─────────────────────────────────────────────────────
# The brown layer used to run `lesions.detect_dark_patches` as a second pass
# and emit `kind="brown_patch"`. Like the UV layer before it, it
# thresholded at the 75th percentile of its own field and so always claimed
# the darkest quarter of the face — on every real face the eye sockets, tear
# troughs, alar creases and lip corners. The point pass now keeps lentigines
# up to BROWN_SPOT_MAX_AREA_MM2 itself; nothing emits a patch any more.

def test_no_brown_patch_is_ever_emitted_and_a_large_lentigo_stays_a_point_spot():
    h, w = 800, 800
    zone_masks = _classification_zone_masks(h, w)
    face = _classification_face_mask(zone_masks)
    rng = np.random.default_rng(3)
    melanin = np.clip(rng.normal(0.05, 0.008, (h, w)), 0.0, None)
    # ~8 mm lentigo at the module's nominal scale (800 px / 150 mm): inside
    # the raised point-spot cap, so it is a point finding, not a "patch"
    cv2.circle(melanin, (400, 500), 21, 0.40, thickness=-1, lineType=cv2.LINE_8)
    # and a 30x8 mm band — the shape the old patch pass existed for — which
    # must now produce NO finding of kind brown_patch (it is diffuse field,
    # scored by `brown`/`pigment` at zone level, not a discrete spot)
    cv2.ellipse(melanin, (250, 300), (80, 21), 0, 0, 360, 0.30, -1)

    result = P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=None)
    kinds = {l.kind for l in result["lesions"]}
    assert "brown_patch" not in kinds
    assert not any(l.subtype == "patch" for l in result["lesions"])
    assert any(l.kind == "brown_spot" for l in result["lesions"]), "the lentigo is a point spot"
    by_class = {k for zc in result["zone_counts"].values() for k in zc["by_class"]}
    assert "patch" not in by_class


def test_brown_spot_threshold_scales_with_the_face_s_own_noise():
    """Same planted spot, two faces: a quiet face and a grainy one. The quiet
    face reports the spot and little else; the grainy face (sigma above the
    0.07 floor, as every real face measured) must not report its grain as
    hundreds of spots — the cut follows 3.5 * sigma."""
    h, w = 800, 800
    zone_masks = _classification_zone_masks(h, w)
    face = _classification_face_mask(zone_masks)
    counts = {}
    for label, sigma in (("quiet", 0.008), ("grainy", 0.08)):
        rng = np.random.default_rng(11)
        melanin = np.clip(rng.normal(0.30, sigma, (h, w)), 0.0, None)
        cv2.circle(melanin, (400, 500), 12, 0.95, thickness=-1, lineType=cv2.LINE_8)
        counts[label] = len(P.classify_brown_spots(melanin, zone_masks, face, px_per_mm=None)["lesions"])
    assert counts["quiet"] >= 1
    assert counts["grainy"] <= 5, counts   # grain is not spots; before the noise gate this was hundreds


# ── brown_spot_field + the freckle-scale read ───────────────────────────

def test_brown_spot_field_prefers_the_device_map_and_falls_back_to_cpl():
    """The scalar `brown` has always read channel `brown` first; the spot layer now
    does too, so the two brown numbers describe the same pixels. Dark in
    channel `brown` = more pigment = HIGHER in the field; outside coverage = 0."""
    h = w = 64
    face = np.ones((h, w), bool); face[:, :8] = False
    m7 = np.full((h, w, 3), 230, np.uint8); m7[30:34, 30:34] = 30        # one dark spot
    field, mode = P.brown_spot_field({7: m7, 2: np.full((h, w, 3), 190, np.uint8)}, face)
    assert mode == 7
    assert field[32, 32] > field[10, 40] > 0.0
    assert np.all(field[:, :8] == 0.0)
    # no channel `brown` -> the CPL unmixing, the same map `melanin_index_map` gives
    cpl = np.full((h, w, 3), 190, np.uint8)
    field2, mode2 = P.brown_spot_field({2: cpl}, face)
    assert mode2 == 2 and np.array_equal(field2, P.melanin_index_map({2: cpl}, face))
    assert P.brown_spot_field({1: cpl}, face) == (None, None)


def test_pore_grain_is_not_a_spot_but_a_freckle_is():
    """What the device's brown map actually looks like: per-texel grain
    at pore scale with the measured spread (sigma ~0.12). Thresholded per
    texel this was thousands of "spots" per face; read at freckle scale it
    must be NONE — and a 1.2mm freckle of ordinary contrast on the same
    grain must still be found, once."""
    h = w = 480
    ppm = 12.0                                   # the capture's own scale
    face = np.ones((h, w), bool)
    rng = np.random.default_rng(9)
    grain = np.clip(rng.normal(0.30, 0.12, (h, w)), 0.0, 1.0)
    res = P.classify_brown_spots(grain, {"cheek_left": face}, face, px_per_mm=ppm)
    assert res["lesions"] == [], f"grain reported as {len(res['lesions'])} spots"
    freckled = grain.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    disc = np.hypot(yy - 240, xx - 240) <= 0.6 * ppm         # 1.2mm across
    freckled[disc] = np.clip(freckled[disc] + 0.45, 0.0, 1.0)
    res = P.classify_brown_spots(freckled, {"cheek_left": face}, face, px_per_mm=ppm)
    assert len(res["lesions"]) == 1, [(l.subtype, round(l.area, 2)) for l in res["lesions"]]
    cu, cv = res["lesions"][0].centroid_uv
    assert abs(cu - 240 / (w - 1)) < 0.02 and abs(cv - (1 - 240 / (h - 1))) < 0.02



# =====================================================================
# Zones attribute, they never cut — see
# docs/ARCHITECTURE.md. Spots are found ONCE over the whole covered
# face; zones only decide which zone reports each spot.
# =====================================================================


def _lr_zones(h: int, w: int, left_end: int, right_start: int) -> dict[str, np.ndarray]:
    left = np.zeros((h, w), bool); left[:, :left_end] = True
    right = np.zeros((h, w), bool); right[:, right_start:] = True
    return {"cheek_right": left, "nose": right}


def _one_disc(h: int, w: int, centre: tuple[int, int], r: int) -> np.ndarray:
    mel = np.zeros((h, w), np.float64)
    cv2.circle(mel, centre, r, 0.2, thickness=-1)
    return mel


def _solo_area(h: int, w: int, mel: np.ndarray) -> float:
    face = np.ones((h, w), bool)
    (ref,) = P.classify_brown_spots(mel, {"cheek_left": face}, face,
                                    px_per_mm=PX_PER_MM)["lesions"]
    return ref.area


def test_a_spot_on_a_zone_border_stays_one_spot_with_its_full_area():
    h = w = 400
    face = np.ones((h, w), bool)
    mel = _one_disc(h, w, (210, 200), 30)
    res = P.classify_brown_spots(mel, _lr_zones(h, w, 200, 200), face,
                                 px_per_mm=PX_PER_MM, emit_footprints=True)
    spots = res["lesions"]
    assert len(spots) == 1, [(s.zone, round(s.area, 1)) for s in spots]
    assert spots[0].zone == "nose"                     # holds most of it
    assert spots[0].area == pytest.approx(_solo_area(h, w, mel), rel=1e-6)
    assert "cheek_right" not in res["zone_counts"]
    assert res["zone_counts"]["nose"]["total_area"] == pytest.approx(spots[0].area)
    # one label straight across the border — no cut in the drawn footprint
    assert set(np.unique(res["footprints"][195:205, 170:250]).tolist()) <= {0, 1}
    assert (res["footprints"][200, 185:235] == 1).all()


def test_a_spot_in_a_gap_between_zones_is_found_and_goes_to_the_nearest_zone():
    h = w = 400
    face = np.ones((h, w), bool)
    mel = _one_disc(h, w, (185, 200), 20)              # gap is x 150..260
    res = P.classify_brown_spots(mel, _lr_zones(h, w, 150, 260), face,
                                 px_per_mm=PX_PER_MM)
    spots = res["lesions"]
    assert len(spots) == 1
    assert spots[0].zone == "cheek_right"              # 15 px to it, 55 to nose
    assert spots[0].area == pytest.approx(_solo_area(h, w, mel), rel=1e-6)
    assert res["zone_counts"]["cheek_right"]["count"] == 1


def test_a_spot_in_another_poses_zone_is_left_to_that_pose():
    h = w = 400
    face = np.ones((h, w), bool)
    zones = _lr_zones(h, w, 200, 200)
    mel = _one_disc(h, w, (215, 200), 30)              # mostly in "nose"
    res = P.classify_brown_spots(mel, {"cheek_right": zones["cheek_right"]}, face,
                                 px_per_mm=PX_PER_MM,
                                 foreign_zone_masks={"nose": zones["nose"]},
                                 emit_footprints=True)
    assert res["lesions"] == [] and res["zone_counts"] == {}
    assert not res["footprints"].any()
    # still excluded from this pose's evenness field: it is a spot, wherever reported
    assert res["spot_mask"][200, 190:240].all()
    # and the owner pose, holding the same fit, reports it whole
    own = P.classify_brown_spots(mel, {"nose": zones["nose"]}, face, px_per_mm=PX_PER_MM,
                                 foreign_zone_masks={"cheek_right": zones["cheek_right"]})
    assert len(own["lesions"]) == 1 and own["lesions"][0].zone == "nose"
