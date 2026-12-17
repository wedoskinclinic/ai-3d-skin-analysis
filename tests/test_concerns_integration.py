# SPDX-License-Identifier: Apache-2.0
"""The full 9-concern integration surface (the provenance block, the
5 -> 9 vocabulary, cross-concern wiring):

  * `analysis.concerns.CONCERNS` (5 -> 9), `compute_new_concern_payloads`,
    `compute_all_concerns` — the new orchestration entry points.
  * `analysis.severity`'s matching split (`LEGACY_CONCERNS`), the 4 new
    concerns' bands folded into `BANDS`, `recalibrate_band` (the
    calibration hook), and `assemble_payload`'s new `extra_concerns` kwarg.

Every fixture is synthetic with mild spatially-correlated noise (never a
perfectly flat field — see test_pigment.py's / test_uvmetrics.py's own
module docstrings for why a perfectly constant field degenerates the
`median + k*MAD` noise floors this whole pipeline leans on) and real zone
geometry (`texturing.zones.MINI_FACE`, the same reuse test_acne.py's own
`_zone_masks` helper already establishes) — never a bare "returns a dict"
check. No network, no GPU, no mediapipe.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import concerns as C  # noqa: E402
from ai3dskin.analysis import severity as S  # noqa: E402
from ai3dskin.texturing.zones import MINI_FACE, rasterize_zone  # noqa: E402

# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _zone_masks(h: int, w: int) -> dict[str, np.ndarray]:
    """Real zone geometry, rasterised to an HxW grid — same reuse
    `test_acne.py::_zone_masks` already establishes, so this integration
    test exercises the SAME polygons the rest of the pipeline uses, not a
    hand-rolled parallel layout."""
    out = {}
    for zid, poly in MINI_FACE.items():
        px = poly.copy()
        px[:, 0] *= (w - 1)
        px[:, 1] *= (h - 1)
        out[zid] = rasterize_zone(px, (h, w))
    return out


def _smooth_noise(h: int, w: int, seed: int, amp: float, blur_sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, amp, (h, w))
    return cv2.GaussianBlur(raw, (0, 0), sigmaX=blur_sigma)


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([np.clip(gray, 0, 255).astype(np.uint8)] * 3, axis=-1)


def _skin_like(h: int, w: int, base: float, seed: int) -> np.ndarray:
    return np.clip(base + _smooth_noise(h, w, seed, amp=3.0, blur_sigma=3.0), 0, 255)


def _full_mode_images(h: int, w: int, *, include_uv: bool = True,
                       include_cpl: bool = True) -> dict[int, np.ndarray]:
    """One synthetic "pose" carrying every mode the 9-concern pipeline
    ever reads. Channel `red`/7 (red/brown, device-computed) use a near-white
    base — `analysis.concerns`'s own module docstring: those exports
    paint concern-free skin near-white, dark = signal — so this fixture
    reads as ordinary, unremarkable skin, not a red/brown flare."""
    imgs: dict[int, np.ndarray] = {
        C.MODE_RGB: _rgb(_skin_like(h, w, 180.0, seed=1)),
        C.MODE_PPL: _rgb(_skin_like(h, w, 175.0, seed=3)),
        C.MODE_RED: _rgb(_skin_like(h, w, 230.0, seed=5)),
        C.MODE_BROWN: _rgb(_skin_like(h, w, 230.0, seed=7)),
    }
    if include_cpl:
        imgs[C.MODE_CPL] = _rgb(_skin_like(h, w, 190.0, seed=2))
    if include_uv:
        # Both callers of `include_uv=False` want NEITHER UV-reading concern
        # available — porphyrin still gates on channel `uv` alone, but uv_spots now
        # reads channel `bw_texture` (`uvmetrics.MODE_BW_TEXTURE`, the device's
        # black-and-white chart, not the raw UV photo), so channel `bw_texture` has to
        # leave with channel `uv` or uv_spots would stay available on its own.
        # texture/wrinkles fall back to channel `ppl` (still present here) either
        # way, so this costs those two nothing.
        imgs[C.MODE_TEXTURE] = _rgb(_skin_like(h, w, 160.0, seed=4))
        imgs[C.MODE_UV] = _rgb(_skin_like(h, w, 40.0, seed=8))
    return imgs


def _assert_no_fabricated_metric(block: dict) -> None:
    """Ground rule 1 ("never zero, never a default, never a good score")
    for an ABSENT concern: `zones`/`global` must be the trivially-empty
    shape every absent block in this tree already ships (never omitted
    silently, never populated with a fabricated number), and — walked
    recursively, defensively — no numeric metric key may appear ANYWHERE
    in the block."""
    assert block["available"] is False
    assert block["zones"] == {}
    assert block["global"] is None
    forbidden = {"severity", "score", "count", "raw", "pct_area", "pct_coverage",
                 "density_per_cm2", "density_relative", "total_area", "mean_diameter"}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                assert k not in forbidden, f"fabricated metric key {k!r} found in absent block"
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(block)


# =====================================================================
# 1. CONCERNS vocabulary
# =====================================================================


def test_all_nine_concerns_present_in_CONCERNS():
    expected = {"red", "brown", "texture", "pores", "wrinkles",
                "pigment", "uv_spots", "porphyrin", "acne"}
    assert set(C.CONCERNS) == expected
    assert len(C.CONCERNS) == 9
    assert set(S.CONCERNS) == expected


def test_legacy_and_new_concerns_partition_CONCERNS_exactly():
    assert set(C.LEGACY_CONCERNS) | set(C.NEW_CONCERNS) == set(C.CONCERNS)
    assert set(C.LEGACY_CONCERNS) & set(C.NEW_CONCERNS) == set()
    assert C.LEGACY_CONCERNS == S.LEGACY_CONCERNS
    assert C.NEW_CONCERNS == S.NEW_CONCERNS


# =====================================================================
# 2. full run, all modes -> 9 available concerns
# =====================================================================


def test_full_run_all_modes_yields_nine_available_concerns():
    h, w = 600, 600
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)

    # Concerns AND finding layers. `brown_spots` is emitted and merged exactly
    # like a concern but is deliberately outside `CONCERNS`: it
    # is a finding layer whose value is identity, not a 1-5 burden score, and a
    # second uncalibrated brown gauge beside the calibrated `brown` would be a
    # weaker claim next to a stronger one for the same question.
    assert set(result) == set(C.CONCERNS) | set(C.FINDING_LAYERS)
    assert not set(C.FINDING_LAYERS) & set(C.CONCERNS), (
        "a finding layer must never join CONCERNS — that would band it and put "
        "it on the radar")
    for concern in C.CONCERNS:
        block = result[concern]
        assert block["concern"] == concern
        assert block["available"] is True, f"{concern} unexpectedly absent: {block.get('reason_absent')}"
        assert block["reason_absent"] is None
        assert block["source_modes"], f"{concern} available but source_modes is empty"


def test_full_run_new_concerns_carry_zones_and_lesions_not_only_scalars():
    """The schema now carries counts/lists, not only `{zone: float}`
    scalars — the 4 new concerns' own zone entries are rich dicts
    (counts/areas/severity), and three of the four ship a `lesions` list."""
    h, w = 600, 600
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)

    for concern in ("uv_spots", "porphyrin", "acne"):
        assert isinstance(result[concern]["lesions"], list)
    for concern in C.NEW_CONCERNS:
        block = result[concern]
        assert isinstance(block["zones"], dict) and block["zones"], f"{concern} has no zone entries"
        one_zone = next(iter(block["zones"].values()))
        assert isinstance(one_zone, dict) and len(one_zone) > 1, (
            f"{concern}'s zone entry is a bare scalar, not the richer counts/lists shape")


# =====================================================================
# 3. missing channel `uv` -> uv_spots + porphyrin absent, no fabricated metrics
# =====================================================================


def test_missing_uv_mode_yields_uv_spots_and_porphyrin_absent():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w, include_uv=False), zones, face)

    for concern in ("uv_spots", "porphyrin"):
        block = result[concern]
        assert isinstance(block["reason_absent"], str) and block["reason_absent"], (
            f"{concern} has no human-readable reason_absent")
        assert "8" in block["reason_absent"] or "UV" in block["reason_absent"]
        _assert_no_fabricated_metric(block)

    # every OTHER concern is unaffected by UV's absence
    for concern in C.CONCERNS:
        if concern in ("uv_spots", "porphyrin"):
            continue
        assert result[concern]["available"] is True, (
            f"{concern} incorrectly went absent when only UV mode was missing")


# =====================================================================
# 4. missing channel `cpl` (CPL) degrades the chromophore concerns correctly
# =====================================================================


def test_missing_cpl_mode_degrades_chromophore_concerns():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w, include_cpl=False), zones, face)

    # pigment has NO fallback off natural RGB -> absent.
    _assert_no_fabricated_metric(result["pigment"])
    assert "2" in result["pigment"]["reason_absent"] or "CPL" in result["pigment"]["reason_absent"]

    # acne's only source mode is CPL -> absent too.
    assert result["acne"]["available"] is False
    assert result["acne"]["zones"] == {}
    assert result["acne"]["global"] is None

    # red/brown have a NON-CPL primary mode (5/7) that IS present in this
    # fixture -> unaffected. texture/pores/wrinkles don't touch CPL at all.
    for concern in ("red", "brown", "texture", "pores", "wrinkles"):
        assert result[concern]["available"] is True, f"{concern} wrongly degraded by CPL absence"
    # uv_spots/porphyrin need UV, not CPL -> still available (porphyrin's
    # OWN pore-mask brown-co-location rejection degrades silently, which
    # is `analysis.uvmetrics`'s own documented, tested behaviour, not
    # this integration layer's).
    assert result["uv_spots"]["available"] is True
    assert result["porphyrin"]["available"] is True


def test_missing_ppl_mode_makes_porphyrin_absent_not_a_clean_zero():
    """Porphyrin's source is "UV (8) + the pore mask from concern 3": with
    no PPL there is no pore mask, and porphyrin's step-3 gate is empty by
    construction — so every zone would report count 0 and therefore the
    MILDEST severity for a concern that was never measured. Absence
    propagates for the SECOND required mode exactly as it does for the first."""
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = {m: img for m, img in _full_mode_images(h, w).items() if m != C.MODE_PPL}

    result = C.compute_all_concerns(mode_images, zones, face)
    block = result["porphyrin"]
    assert "pore_mask_unavailable" in block["flags"]
    assert isinstance(block["reason_absent"], str) and "3" in block["reason_absent"]
    _assert_no_fabricated_metric(block)
    # uv_spots shares the UV mode and is unaffected — the absence is
    # scoped to the concern that actually lost a required source.
    assert result["uv_spots"]["available"] is True


# =====================================================================
# 5. regression guard: 5 legacy concerns produce the SAME values
# =====================================================================


def test_five_legacy_concerns_match_pre_integration_values():
    """`compute_zone_metrics` is untouched by the 9-concern integration —
    this pins that claim by comparing its OWN direct output against what
    `compute_all_concerns` reports for the same 5 concerns, byte for
    byte, on the same input."""
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = _full_mode_images(h, w)

    before = C.compute_zone_metrics(mode_images, zones, face)
    after = C.compute_all_concerns(mode_images, zones, face)

    for concern in C.LEGACY_CONCERNS:
        assert after[concern]["available"] is True
        assert after[concern]["raw_by_zone"] == before[concern], (
            f"{concern}'s raw values changed after the 9-concern integration pass")


def test_legacy_concern_direct_call_matches_precomputed_snapshot():
    """A second, independent form of the same regression guard: a fixed,
    hand-computed-once snapshot of `compute_zone_metrics`'s own numbers on
    a deterministic fixture, asserted verbatim — catches a future edit to
    `compute_zone_metrics` itself (not just the integration wrapper
    around it), which the comparison above cannot."""
    h, w = 120, 120
    face = _full_mask(h, w)
    zones = {"z": face}
    redder = _rgb(np.full((h, w), 40.0))
    metrics = C.compute_zone_metrics({C.MODE_RED: redder}, zones, face)
    # Same fixture/expectation as test_concerns.py::
    # test_red_metric_redder_patch_scores_higher's own "dark = high red
    # signal" convention — captured here as a concrete number, not just a
    # direction, precisely so a silent magnitude change would be caught.
    assert metrics["red"]["z"] == pytest.approx(1.0 - 40.0 / 255.0, abs=1e-9)


# =====================================================================
# 6. every new concern reports bands_provisional true
# =====================================================================


def test_new_concerns_report_bands_provisional_true():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)
    for concern in C.NEW_CONCERNS:
        assert result[concern]["bands_provisional"] is True

    # ... and still true in the ABSENT case (uv_spots/porphyrin without UV).
    absent = C.compute_all_concerns(_full_mode_images(h, w, include_uv=False), zones, face)
    assert absent["uv_spots"]["bands_provisional"] is True
    assert absent["porphyrin"]["bands_provisional"] is True


def test_bands_provisional_is_per_concern_and_true_for_the_uncalibrated_ones():
    """Provisional bands must be LABELLED as such. Only red/brown/texture
    were calibrated, against real-skin crops that are not distributed with
    this repository; severity.py's own band comment
    says pores/wrinkles anchors are "order-of-magnitude estimates ...
    expected to move once golden-set data exists" — so reporting them as
    non-provisional gave two of the nine scores a clinician reads the same
    authority as the three that were actually tuned. Asserted per concern,
    never as a blanket value, so the next edit has to state its intent."""
    assert S.BANDS_PROVISIONAL == {
        "red": False, "brown": False, "texture": False,
        "pores": True, "wrinkles": True,
        "pigment": True, "uv_spots": True, "porphyrin": True, "acne": True,
    }

    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)
    for concern in C.CONCERNS:
        assert result[concern]["bands_provisional"] is S.BANDS_PROVISIONAL[concern], (
            f"{concern} reports a bands_provisional that disagrees with severity.py's table")
    # and the fixture-calibrated three are genuinely the only False ones
    assert {c for c in C.CONCERNS if not result[c]["bands_provisional"]} == {
        "red", "brown", "texture"}


# =====================================================================
# 7. drift guard: _legacy_provenance's mode table matches real behaviour
# =====================================================================


@pytest.mark.parametrize("concern,primary,fallback", [
    ("red", C.MODE_RED, C.MODE_CPL),
    ("brown", C.MODE_BROWN, C.MODE_CPL),
    ("texture", C.MODE_TEXTURE, C.MODE_PPL),
    ("pores", C.MODE_PPL, C.MODE_RGB),
    ("wrinkles", C.MODE_TEXTURE, C.MODE_PPL),
])
def test_legacy_provenance_matches_compute_zone_metrics_real_fallback(concern, primary, fallback):
    """Independently states (not imports) each legacy concern's own
    primary/fallback pair, then checks BOTH `compute_all_concerns`'s
    `available` flag AND `compute_zone_metrics`'s own actual per-zone
    output against it — so a future edit that changes one side (say, a
    new fallback mode added to `_texture_map`) without updating
    `_LEGACY_SOURCE_MODES` fails this test, loudly, instead of silently
    reporting a wrong `available`/`source_modes`."""
    h, w = 80, 80
    face = _full_mask(h, w)
    zones = {"z": face}
    img = _rgb(_skin_like(h, w, 150.0, seed=11))

    only_primary = {primary: img}
    only_fallback = {fallback: img}
    neither = {}

    for mode_images, want_available, want_source in (
        (only_primary, True, primary),
        (only_fallback, True, fallback),
        (neither, False, None),
    ):
        result = C.compute_all_concerns(mode_images, zones, face)
        block = result[concern]
        assert block["available"] is want_available
        if want_available:
            assert block["source_modes"] == [want_source]
            assert concern in C.compute_zone_metrics(mode_images, zones, face)
            assert C.compute_zone_metrics(mode_images, zones, face)[concern] != {}
        else:
            assert block["reason_absent"]
            assert C.compute_zone_metrics(mode_images, zones, face)[concern] == {}


# =====================================================================
# 8. cross-concern wiring: uv_spots hidden_pct registers against brown
# =====================================================================


def test_uv_spots_hidden_vs_visible_available_only_when_brown_was_computed():
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)

    with_cpl = C.compute_all_concerns(_full_mode_images(h, w, include_cpl=True), zones, face)
    assert with_cpl["uv_spots"]["hidden_vs_visible"]["available"] is True

    # Brown spots read the device's brown map first (channel `brown`), so dropping
    # CPL alone no longer removes them — the registration stays available.
    without_cpl = C.compute_all_concerns(_full_mode_images(h, w, include_cpl=False), zones, face)
    assert without_cpl["uv_spots"]["hidden_vs_visible"]["available"] is True
    without_both = _full_mode_images(h, w, include_cpl=False)
    without_both.pop(C.MODE_BROWN)
    no_brown = C.compute_all_concerns(without_both, zones, face)
    assert no_brown["brown_spots"]["available"] is False
    assert no_brown["uv_spots"]["hidden_vs_visible"]["available"] is False


def test_pigment_payload_normalises_zones_and_face_with_ONE_fitzpatrick():
    """`pigment_field_stats` banded the zones with the CALLER's
    `fitzpatrick` (None in practice) while `pigment_face_aggregate` used
    the ESTIMATED one — so one payload could carry two different
    normalisations of the same quantity. Harmless while
    `FITZPATRICK_BAND_NORMALIZATION` is the identity (it must stay so —
    see test_pigment.py's fairness tests), which is exactly why this test
    installs a NON-identity table temporarily: it is the only way to see
    which value each half actually used."""
    from ai3dskin.analysis import pigment as P

    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = _full_mode_images(h, w)

    original = dict(P.FITZPATRICK_BAND_NORMALIZATION)
    try:
        # A deliberately WRONG table (never ship this — the point is only
        # that the two halves must agree). Uniform across types on
        # purpose: what this test discriminates is "was the ESTIMATED
        # Fitzpatrick applied, or the caller's None", and a factor far
        # from 1.0 makes those two answers land in different bands no
        # matter which type the estimator returns for this fixture.
        P.FITZPATRICK_BAND_NORMALIZATION.update({t: 0.2 for t in P.FITZPATRICK_TYPES})
        block = C.compute_new_concern_payloads(mode_images, zones, face)["pigment"]
        fz = block["fitzpatrick_estimate"]
        assert fz is not None, "fixture invariant: unexposed zones must be measured here"

        for zid, stats in block["zones"].items():
            normalised = P.to_pigment_severity(stats["sd"], stats["p90_p10_spread"], fz)
            unnormalised = P.to_pigment_severity(stats["sd"], stats["p90_p10_spread"], None)
            assert normalised != unnormalised, (
                f"fixture invariant: zone {zid}'s raw must sit where the factor actually "
                "changes the band, or this test cannot discriminate")
            assert stats["severity"] == normalised, (
                f"zone {zid} was normalised with a different Fitzpatrick than the face")
        agg = block["face_aggregate"]
        assert agg["severity"] == P.to_pigment_severity(agg["sd"], agg["p90_p10_spread"], fz)
        assert block["global"] == agg["severity"]
    finally:
        P.FITZPATRICK_BAND_NORMALIZATION.clear()
        P.FITZPATRICK_BAND_NORMALIZATION.update(original)


def test_acne_is_told_it_is_being_handed_photo_space_coordinates():
    """`compute_acne` documents UV-ATLAS input; this function works in
    PHOTO space. With no real mapping to inject, acne must refuse mesh
    elevation rather than sample the mesh at a photo-frame coordinate
    (which fails silently — wrong vertices still have neighbours). Pinned
    here at the SEAM, because the mesh kwarg is already wired and
    supplying one is a one-line change at any call site."""
    from ai3dskin.analysis import acne as A

    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    # A trivial flat mesh is enough: the assertion is that geometry is
    # REFUSED, so its content is irrelevant.
    n = 6
    uu, vv = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    vertex_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    verts = np.stack([uu.ravel() * 20.0, vv.ravel() * 20.0, np.zeros(n * n)], axis=1)
    faces = np.array([[0, 1, n], [1, n + 1, n]], dtype=np.int64)

    block = C.compute_new_concern_payloads(
        _full_mode_images(h, w), zones, face,
        mesh={"verts": verts, "faces": faces, "vertex_uv": vertex_uv,
              "factor_mm_per_unit": 1.0, "smooth_radius": 6.0, "exclude_radius": 1.5},
    )["acne"]

    assert A.FLAG_COORDINATE_SPACE_UNVERIFIED in block["flags"]
    assert block["elevation_units"] is None
    assert all(al.lesion.subtype == A.SUBTYPE_UNKNOWN for al in block["lesions"])


def test_every_lesion_bearing_concern_declares_its_uv_space():
    """Cross-scan identity runs on `centroid_uv`, and every concern falls
    back to normalising this pose's own crop while no photo->atlas mapping
    is wired. A consumer must be able to tell a real-UV list from a
    photo-frame stand-in — otherwise `new`/`resolved` (the headline
    progress numbers) are indistinguishable from a differing crop."""
    from ai3dskin.analysis import lesions as L

    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)

    for concern in C.NEW_CONCERNS:
        assert result[concern]["uv_space"] == L.UV_SPACE_PHOTO_FRAME_APPROX, (
            f"{concern} claims atlas UV with no mapping injected")
        for lesion in result[concern].get("lesions", []):
            rec = getattr(lesion, "lesion", lesion)   # acne wraps its Lesion
            assert rec.uv_space == L.UV_SPACE_PHOTO_FRAME_APPROX

    # ... and an injected mapping is what upgrades the claim.
    with_mapping = C.compute_all_concerns(
        _full_mode_images(h, w), zones, face,
        pixel_to_uv=lambda x, y: (x / (w - 1), 1.0 - y / (h - 1)))
    assert with_mapping["acne"]["uv_space"] == L.UV_SPACE_ATLAS


# =====================================================================
# 9. severity.py: BANDS registry + the calibration hook
# =====================================================================


def test_bands_registry_covers_all_nine_and_matches_source_modules():
    from ai3dskin.analysis.acne import ACNE_SEVERITY_BAND
    from ai3dskin.analysis.pigment import PIGMENT_BANDS
    from ai3dskin.analysis.pores import PORE_SEVERITY_BAND
    from ai3dskin.analysis.uvmetrics import PORPHYRIN_SEVERITY_BAND, UV_SPOT_SEVERITY_BAND
    from ai3dskin.analysis.wrinkles import WRINKLE_LINE_DEPTH_BAND, WRINKLE_LINE_RESPONSE_BAND

    assert set(S.CONCERNS) == set(C.CONCERNS) <= set(S.BANDS)
    # by-reference, not a copy — the calibration hook's whole premise.
    assert S.BANDS["pigment"] is PIGMENT_BANDS
    assert S.BANDS["uv_spots"] is UV_SPOT_SEVERITY_BAND
    assert S.BANDS["porphyrin"] is PORPHYRIN_SEVERITY_BAND
    assert S.BANDS["acne"] is ACNE_SEVERITY_BAND
    # ... and the richer tables `analysis.pores`/`analysis.wrinkles`
    # actually score against are reachable too — `BANDS["pores"]` is the
    # LEGACY scalar band, so without these a "pores" calibration would
    # appear to succeed while changing nothing in `compute_pore_metrics`.
    assert S.BANDS["pores_lesion"] is PORE_SEVERITY_BAND
    assert S.BANDS["wrinkles_line_depth"] is WRINKLE_LINE_DEPTH_BAND
    assert S.BANDS["wrinkles_line_response"] is WRINKLE_LINE_RESPONSE_BAND
    assert S.BANDS["pores_lesion"] is not S.BANDS["pores"]


def test_recalibrate_band_retargets_the_pore_lesion_scoring_path():
    """The pores half of the hook, end to end: recalibrating
    `pores_lesion` changes what `analysis.pores.compute_pore_metrics`
    itself returns on its very next call. Before the registry carried this
    key there was no `recalibrate_band` call that could reach that band at
    all."""
    from ai3dskin.analysis import pores as pores_lib

    original = list(S.BANDS["pores_lesion"])
    try:
        assert pores_lib._piecewise_severity(pores_lib.PORE_SEVERITY_BAND, 1e9) == 5.0
        S.recalibrate_band("pores_lesion", [(0.0, 1.0), (100.0, 1.0)])
        assert pores_lib._piecewise_severity(pores_lib.PORE_SEVERITY_BAND, 1e9) == 1.0
    finally:
        S.BANDS["pores_lesion"][:] = original
    assert pores_lib._piecewise_severity(pores_lib.PORE_SEVERITY_BAND, 1e9) == 5.0


def test_recalibrate_band_rejects_unknown_concern():
    with pytest.raises(KeyError):
        S.recalibrate_band("not_a_real_concern", [(1.0, 1.0), (2.0, 5.0)])


def test_recalibrate_band_rejects_non_monotonic_thresholds():
    original = list(S.BANDS["pigment"])
    try:
        with pytest.raises(ValueError):
            S.recalibrate_band("pigment", [(2.0, 1.0), (1.0, 5.0)])
        with pytest.raises(ValueError):
            S.recalibrate_band("pigment", [(1.0, 5.0), (2.0, 1.0)])
        # a rejected calibration must not have partially applied.
        assert S.BANDS["pigment"] == original
    finally:
        S.BANDS["pigment"][:] = original


def test_recalibrate_band_actually_retargets_the_live_concern_module():
    """The hook must be REAL, not decorative: recalibrating `pigment`'s
    band here changes what `analysis.pigment.compute_pigment` itself
    returns on its very next call, with no edit to that module. Restores
    the original band in a `finally` — `PIGMENT_BANDS` is process-wide
    mutable state shared with every other test in this session."""
    from ai3dskin.analysis import pigment as pigment_lib

    original = list(S.BANDS["pigment"])
    h, w = 200, 200
    face = _full_mask(h, w)
    zones = {"z": face}
    # A fixed melanin field with a KNOWN sd (0.10) via
    # pigment.pigment_field_stats directly — bypasses melanin_index_map
    # entirely so the recalibration effect is isolated from any photo
    # fixture noise.
    rng = np.random.default_rng(99)
    field = np.clip(0.5 + rng.normal(0.0, 0.10, (h, w)), 0.0, 1.0)

    try:
        before = pigment_lib.pigment_field_stats(field, zones, face)["zones"]["z"]["severity"]

        # Recalibrate so EVERY raw value clamps to the mildest severity.
        S.recalibrate_band("pigment", [(0.0, 1.0), (100.0, 1.0)])
        after = pigment_lib.pigment_field_stats(field, zones, face)["zones"]["z"]["severity"]

        assert after == 1.0
        assert before != after or before == 1.0  # the recalibration must have had SOME effect
        assert before > after or before == after == 1.0
    finally:
        S.BANDS["pigment"][:] = original

    # confirm the restore actually took: recompute with the ORIGINAL band.
    restored = pigment_lib.pigment_field_stats(field, zones, face)["zones"]["z"]["severity"]
    assert restored == before


def test_recalibrate_band_also_retargets_to_severity_for_legacy_concerns():
    original = list(S.BANDS["red"])
    try:
        S.recalibrate_band("red", [(0.0, 1.0), (1.0, 1.0)])
        assert S.to_severity("red", 0.9) == 1.0
    finally:
        S.BANDS["red"][:] = original
    assert S.to_severity("red", S.RED_RAW_MODERATE) == pytest.approx(2.0)


# =====================================================================
# 10. assemble_payload's extra_concerns kwarg
# =====================================================================


_ZONE_IDS = ["forehead", "glabella", "cheek_left", "cheek_right", "nose", "chin", "neck"]


def _manifest() -> dict:
    return {"version": 3,
            "zones": [{"id": zid, "name_en": zid, "svg_path": "M 0,0 Z"} for zid in _ZONE_IDS]}


def _source() -> dict:
    return {"engine": "vggt", "texture_version": 2, "poses_used": [0, 1, 2]}


def test_assemble_payload_without_extra_concerns_is_unchanged():
    """Omitting the new kwarg entirely (every existing caller/test) must
    produce EXACTLY the pre-integration 5-concern payload — the regression
    guard for `severity.py`'s own side of this build."""
    zone_fits = {zid: {"status": "ok", "coverage": 0.9, "area": 100.0} for zid in _ZONE_IDS}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    assert set(payload["concerns"]) == set(S.LEGACY_CONCERNS)


def test_assemble_payload_extra_concerns_merge_without_touching_skin_health():
    zone_fits = {zid: {"status": "ok", "coverage": 0.9, "area": 100.0} for zid in _ZONE_IDS}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    extra = {
        "pigment": {"concern": "pigment", "available": True, "global": 2.0, "zones": {}},
        "acne": {"concern": "acne", "available": True,
                 "global": {"active_total": 3, "severity": 4.0}, "zones": {}},
    }
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source(),
                                  extra_concerns=extra)
    assert set(payload["concerns"]) == set(S.LEGACY_CONCERNS) | {"pigment", "acne"}
    assert payload["concerns"]["pigment"] == extra["pigment"]
    assert payload["concerns"]["acne"] == extra["acne"]

    # skin_health is unaffected: SKIN_HEALTH_WEIGHTS only ever names the 5
    # legacy concerns (see severity.py) — folding four
    # uncalibrated, `bands_provisional` concerns into a user-facing
    # composite is a product/clinical decision, not a wiring detail. A
    # deliberate choice, not an oversight, so this pins it — and the
    # docstrings on `assemble_payload`/the module now say the same thing
    # (they used to claim the opposite, inviting a future maintainer to "fix" a
    # bug that isn't there).
    payload_without_extra = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source())
    assert payload["indices"]["skin_health"] == payload_without_extra["indices"]["skin_health"]
    assert set(S.SKIN_HEALTH_WEIGHTS) == set(S.LEGACY_CONCERNS)


def test_assemble_payload_merges_the_legacy_provenance_envelope():
    """The other half of the same contract: with no envelope a legacy block
    is `{zones, global}` and NOTHING downstream can tell "measured, and the
    skin is fine" from "this concern was never computed" — which is exactly
    how the viewer's provenance surface came to report all nine concerns
    unmeasured on scans that had real scores sitting beside it."""
    zone_fits = {zid: {"status": "ok", "coverage": 0.9, "area": 100.0} for zid in _ZONE_IDS}
    metrics = {"red": {zid: 0.5 for zid in _ZONE_IDS}}
    prov = {"red": {"concern": "red", "available": True, "source_modes": [5],
                     "units": "relative", "bands_provisional": False, "flags": [],
                     "reason_absent": None,
                     # `_legacy_provenance` also carries this convenience key;
                     # the merge must NOT copy it (one number, one home).
                     "raw_by_zone": {"forehead": 0.5}},
            "brown": {"concern": "brown", "available": False, "source_modes": [],
                       "units": None, "bands_provisional": False, "flags": [],
                       "reason_absent": "channel `brown` or 2 not present in export"}}
    payload = S.assemble_payload(zone_fits, metrics, {}, _manifest(), _source(),
                                  legacy_provenance=prov)
    red = payload["concerns"]["red"]
    assert red["available"] is True and red["source_modes"] == [5]
    assert "raw_by_zone" not in red
    assert "global" in red and red["zones"], "the envelope must not displace the metrics"
    assert payload["concerns"]["brown"]["available"] is False
    assert payload["concerns"]["brown"]["reason_absent"]
    # Untouched concerns keep the pre-integration shape exactly.
    assert set(payload["concerns"]["texture"]) <= {"zones", "global"}


# =====================================================================
# 10b. cross-pose merge (the caller-side rule every module defers to)
# =====================================================================


def _pose_block(concern: str, zones: dict, *, available=True, **extra) -> dict:
    block = {"concern": concern, "available": available,
             "source_modes": [8] if concern in ("uv_spots", "porphyrin") else [2],
             "units": "relative" if available else None, "bands_provisional": True,
             "flags": [], "reason_absent": None if available else "no mode",
             "zones": zones, "global": None, "lesions": []}
    block.update(extra)
    return block


def test_merge_new_concerns_unions_zones_and_lesions_across_poses():
    front = {"uv_spots": _pose_block("uv_spots", {"forehead": {"severity": 2.0}},
                                      lesions=[{"id": "a"}])}
    left = {"uv_spots": _pose_block("uv_spots", {"cheek_left": {"severity": 4.0}},
                                     lesions=[{"id": "b"}])}
    merged = C.merge_new_concern_payloads([front, left], zone_areas={})
    assert set(merged["uv_spots"]["zones"]) == {"forehead", "cheek_left"}
    assert [le["id"] for le in merged["uv_spots"]["lesions"]] == ["a", "b"]
    assert merged["uv_spots"]["available"] is True


def test_merge_new_concerns_recomputes_uv_totals_and_hidden_visible_over_the_union():
    """Measured on a real three-pose scan: the merged uv_spots
    block carried 688 lesions over 11 zones and a totals `count` of 183 —
    the FRONT pose's — with a hidden/visible split to match. Totals and
    the headline are face figures and must come from the union, exactly
    as brown's and red's already did."""
    def zone(count, hidden, visible):
        return {"count": count, "total_area": float(count), "zone_area": 100.0,
                "pct_coverage": count, "severity": 1.0,
                "by_class": {"hidden": hidden, "visible": visible}}
    front = {"uv_spots": _pose_block(
        "uv_spots", {"forehead": zone(3, 2, 1)},
        lesions=[{"id": "f1", "subtype": "hidden"}, {"id": "f2", "subtype": "hidden"},
                 {"id": "f3", "subtype": "visible"}],
        totals={"count": 3, "area": 3.0, "area_pct": 3.0, "measured_area": 100.0,
                "by_subtype": {"hidden": 2, "visible": 1}},
        hidden_vs_visible={"available": True, "hidden": 2, "visible": 1,
                           "hidden_pct": 2 / 3, "headline_key": "uv_hidden_pct"})}
    left = {"uv_spots": _pose_block(
        "uv_spots", {"cheek_left": zone(5, 1, 4)},
        lesions=[{"id": f"l{i}", "subtype": "visible"} for i in range(4)]
                + [{"id": "l4", "subtype": "hidden"}],
        totals={"count": 5, "area": 5.0, "area_pct": 5.0, "measured_area": 100.0,
                "by_subtype": {"hidden": 1, "visible": 4}},
        hidden_vs_visible={"available": True, "hidden": 1, "visible": 4,
                           "hidden_pct": 0.2, "headline_key": "uv_hidden_pct"})}
    merged = C.merge_new_concern_payloads([front, left], zone_areas={})["uv_spots"]
    assert merged["totals"]["count"] == 8 == len(merged["lesions"])
    assert merged["totals"]["by_subtype"] == {"hidden": 3, "visible": 5}
    hv = merged["hidden_vs_visible"]
    assert (hv["hidden"], hv["visible"]) == (3, 5)
    assert hv["hidden_pct"] == pytest.approx(3 / 8)
    assert hv["headline_key"] == "uv_hidden_pct"


def test_merge_new_concerns_area_weights_the_face_global():
    """Two poses, so no single module's own face aggregate covers the whole
    face — the merged global is the area-weighted mean over EVERY measured
    zone, the same aggregate `severity._concern_block` computes for the 5
    legacy concerns."""
    front = {"uv_spots": _pose_block("uv_spots", {
        "forehead": {"severity": 1.0}, "nose": {"severity": 1.0}})}
    left = {"uv_spots": _pose_block("uv_spots", {"cheek_left": {"severity": 5.0}})}
    areas = {"forehead": 300.0, "nose": 100.0, "cheek_left": 400.0}
    merged = C.merge_new_concern_payloads([front, left], zone_areas=areas)
    # (300*1 + 100*1 + 400*5) / 800 = 3.0
    assert merged["uv_spots"]["global"] == 3.0


def test_merge_new_concerns_keeps_a_single_poses_own_aggregate_verbatim():
    """One contributing pose already aggregated over every zone there is —
    re-deriving it through a second path would silently disagree with the
    module's own number for no gain."""
    only = {"uv_spots": _pose_block("uv_spots", {"forehead": {"severity": 1.0},
                                                  "nose": {"severity": 1.0},
                                                  "chin": {"severity": 1.0}},
                                     **{"global": 4.4})}
    merged = C.merge_new_concern_payloads([only], zone_areas={"forehead": 1.0})
    assert merged["uv_spots"]["global"] == 4.4


def test_merge_new_concerns_absent_everywhere_stays_absent_with_a_reason():
    absent = {c: _pose_block(c, {}, available=False) for c in C.NEW_CONCERNS}
    merged = C.merge_new_concern_payloads([absent, absent], zone_areas={})
    for concern in C.NEW_CONCERNS:
        assert merged[concern]["available"] is False
        assert merged[concern]["reason_absent"]
        assert merged[concern]["global"] is None


def test_merge_new_concerns_never_omits_a_concern_no_pose_produced():
    """An omitted key reads downstream as "this schema has no such concern",
    not "this scan did not measure it" — the four must always be present."""
    merged = C.merge_new_concern_payloads([], zone_areas={})
    assert set(merged) == set(C.NEW_CONCERNS) | set(C.FINDING_LAYERS)
    for block in merged.values():
        assert block["available"] is False and block["reason_absent"]


def test_merge_porphyrin_group_densities_are_dropped_not_recomputed_wrong():
    front = {"porphyrin": _pose_block("porphyrin", {"forehead": {"severity": 2.0}},
                                       t_zone={"count": 4, "zones_included": ["forehead"],
                                               "density_relative": 1.5, "severity": 2.0},
                                       u_zone=None)}
    left = {"porphyrin": _pose_block("porphyrin", {"cheek_left": {"severity": 3.0}},
                                      t_zone={"count": 2, "zones_included": ["nose"],
                                              "density_relative": 0.5, "severity": 1.0},
                                      u_zone=None)}
    merged = C.merge_new_concern_payloads([front, left], zone_areas={})["porphyrin"]
    assert merged["t_zone"]["count"] == 6                     # counts are additive
    assert merged["t_zone"]["zones_included"] == ["forehead", "nose"]
    assert merged["t_zone"]["density_relative"] is None        # denominators are not
    assert merged["t_zone"]["severity"] is None


def test_merge_acne_global_sums_the_breakdown_and_keeps_the_unknown_refusal():
    zones_f = {"forehead": {"counts": {"papule": 2}, "severity": 2.0}}
    zones_l = {"cheek_left": {"counts": {"macule": 1, "unknown": 3}, "severity": 3.0}}
    merged = C.merge_new_concern_payloads(
        [{"acne": _pose_block("acne", zones_f)}, {"acne": _pose_block("acne", zones_l)}],
        zone_areas={"forehead": 1.0, "cheek_left": 1.0},
    )["acne"]
    assert merged["global"]["active_total"] == 2
    assert merged["global"]["post_total"] == 1
    assert merged["global"]["unknown_total"] == 3
    # Only 2 scored zones < MIN_OK_ZONES_FOR_GLOBAL -> no face severity.
    assert merged["global"]["severity"] is None

    # Nothing classifiable anywhere: refuse to score at all rather than
    # average the zones that merely found nothing (compute_acne's own rule).
    only_unknown = {"forehead": {"counts": {"unknown": 5}, "severity": 1.0},
                     "nose": {"counts": {"unknown": 5}, "severity": 1.0},
                     "chin": {"counts": {"unknown": 5}, "severity": 1.0}}
    merged2 = C.merge_new_concern_payloads(
        [{"acne": _pose_block("acne", only_unknown)},
         {"acne": _pose_block("acne", {"cheek_left": {"counts": {}, "severity": 1.0}})}],
        zone_areas={},
    )["acne"]
    assert merged2["global"]["severity"] is None
    assert "unknown_dominant" in merged2["global"]["flags"]


def test_merge_provenance_blocks_ors_availability_and_unions_modes():
    front = C.legacy_provenance_blocks({C.MODE_RED: np.zeros((4, 4, 3), np.uint8)})
    side = C.legacy_provenance_blocks({C.MODE_CPL: np.zeros((4, 4, 3), np.uint8)})
    merged = C.merge_provenance_blocks([front, side])
    assert merged["red"]["available"] is True
    assert merged["red"]["source_modes"] == [C.MODE_CPL, C.MODE_RED]
    assert merged["red"]["reason_absent"] is None
    assert "raw_by_zone" not in merged["red"]
    # texture's primary (4) and fallback (3) are in neither pose.
    assert merged["texture"]["available"] is False
    assert merged["texture"]["reason_absent"]


def test_extra_global_severity_handles_flat_and_nested_shapes():
    assert S._extra_global_severity({"global": 3.5}) == 3.5
    assert S._extra_global_severity({"global": {"severity": 2.5, "active_total": 1}}) == 2.5
    assert S._extra_global_severity({"global": None}) is None
    assert S._extra_global_severity({}) is None
    assert S._extra_global_severity({"global": {"active_total": 1}}) is None


# =====================================================================
# 11. determinism
# =====================================================================


def test_compute_all_concerns_is_deterministic():
    h, w = 300, 300
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = _full_mode_images(h, w)

    def run() -> dict:
        return C.compute_all_concerns(mode_images, zones, face)

    r1, r2 = run(), run()
    for concern in C.CONCERNS:
        assert r1[concern]["available"] == r2[concern]["available"]
    # new concerns: same zone keys run to run
    for concern in C.NEW_CONCERNS:
        assert r1[concern]["zones"].keys() == r2[concern]["zones"].keys()
    # legacy concerns: raw values, bit-for-bit
    for concern in C.LEGACY_CONCERNS:
        assert r1[concern]["raw_by_zone"] == r2[concern]["raw_by_zone"]


# =====================================================================
# 12. performance (the integration "must not blow up runtime")
# =====================================================================


def test_full_nine_concern_run_completes_within_a_generous_ceiling():
    """Not a tight perf assertion (this machine's speed is not a
    contract) — a smoke test against a catastrophic O(n^2)-in-face-area
    regression, at a size (800x800, 12 real zones, all 7 relevant modes)
    representative of a real per-pose call. The measured wall time is
    not asserted here beyond the generous ceiling."""
    h, w = 800, 800
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = _full_mode_images(h, w)

    start = time.perf_counter()
    result = C.compute_all_concerns(mode_images, zones, face, px_per_mm=6.0)
    elapsed = time.perf_counter() - start

    for concern in C.CONCERNS:
        assert result[concern]["available"] is True
    assert elapsed < 60.0, f"9-concern integration took {elapsed:.1f}s on an 800x800 synthetic pose"
