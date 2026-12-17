# SPDX-License-Identifier: Apache-2.0
"""THE ABSENCE MATRIX — pipeline leg.

The single, PARAMETRISED source of truth that every one of the 9 concerns,
with its own required source mode(s) missing, is ABSENT — never zero, never
a good score — and that every OTHER concern is unaffected by that one
concern's absence.

Existing suites already prove pieces of this ad hoc:
  * test_concerns.py::test_missing_primary_and_fallback_mode_omits_the_concern
    — one legacy concern, mode-agnostic.
  * test_concerns_integration.py's UV/CPL/PPL absence tests — three of the
    nine, chosen because they are the interesting CROSS-concern cases
    (porphyrin's second, independent trigger; pigment/acne sharing CPL).
  * test_concerns_integration.py::test_legacy_provenance_matches_compute_zone_metrics_real_fallback
    — the 5 legacy concerns' own primary/fallback pair, independently
    re-stated rather than imported (so a drift on either side is caught).

This file's job is different and additive: ONE declared table
(`REQUIRED_MODES`), keyed off `analysis.concerns.CONCERNS` ITSELF, every
concern present exactly once, so a TENTH concern landing in that tuple
without a matching entry here fails THIS file immediately and by name
(`test_every_concern_declares_its_required_modes`) — "a new concern cannot
be added without declaring its absence behaviour", enforced by
the suite rather than a code-review reminder that can be missed.

It also closes one gap none of the existing suites walks end to end: mode
absence -> `compute_all_concerns` -> `severity.assemble_payload`'s
`extra_concerns` merge. Every existing absence test stops at
`compute_all_concerns`'s own return value; nothing proves the absence
survives the LAST hand-off before the consuming application would store it.

Same fixture shapes as test_concerns_integration.py (real zone geometry,
mild spatially-correlated noise, near-white red/brown base so the fixture
reads as ordinary skin) — deliberately re-stated locally rather than
imported, matching that file's own established "independently state, don't
import" idiom for exactly the same reason: a helper IMPORTED from the
module it exercises can drift with it silently; one written fresh here
cannot. No network, no GPU, no mediapipe.

Run:
  OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python -m pytest \
    tests/test_absence_matrix.py -q
"""

from __future__ import annotations

import sys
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
    test_concerns_integration.py::_zone_masks already establishes, so this
    matrix exercises the SAME polygons the rest of the pipeline uses."""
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


def _full_mode_images(h: int, w: int) -> dict[int, np.ndarray]:
    """One synthetic pose carrying EVERY real channel this pipeline
    ever reads (1, 2, 3, 4, 5, 7, 8) — the full 7-mode export. Each
    per-concern test removes exactly THAT concern's declared required
    mode(s) from a copy of this dict, so "with its source mode missing"
    always means "everything else present", never a degenerate near-empty
    fixture that could hide a real isolation bug behind a second, unrelated
    absence. Bases mirror test_concerns_integration.py::_full_mode_images
    (near-white red/brown so the fixture reads as unremarkable skin, not a
    flare)."""
    bases = {
        C.MODE_RGB: 180.0, C.MODE_CPL: 190.0, C.MODE_PPL: 175.0,
        C.MODE_TEXTURE: 160.0, C.MODE_RED: 230.0, C.MODE_BROWN: 230.0,
        C.MODE_UV: 40.0,
    }
    return {mode: _rgb(_skin_like(h, w, base, seed=mode)) for mode, base in bases.items()}


def _no_fabricated_metric(block: dict) -> None:
    """Absence propagates — for an ABSENT block, tolerant of BOTH shapes this tree
    ships: the 4 new concerns carry a trivially-empty `zones: {}` /
    `global: None` (their own `_absent_*` builders in analysis/concerns.py,
    analysis/uvmetrics.py, analysis/acne.py); the 5 legacy concerns OMIT
    both keys entirely (`_legacy_provenance`'s `available: False` branch
    never adds `raw_by_zone`). Either way, walked recursively: no
    numeric/metric-shaped key may appear ANYWHERE in the block — this is
    the exact bug this matrix exists to catch ("a concern with no source
    mode does not render a value" — a rendered default tells the person
    scanned that unmeasured skin is perfect)."""
    assert block["available"] is False
    assert isinstance(block["reason_absent"], str) and block["reason_absent"], (
        "an absent concern must carry a human-readable reason_absent"
    )
    # `zones`/`global`/`lesions` are the three keys this tree's absent
    # builders (analysis/concerns.py::_absent_new_concern_block,
    # analysis/uvmetrics.py's _absent_uv_spots/_absent_porphyrin,
    # analysis/acne.py's _absent) legitimately ship even while absent — each
    # one's TRIVIALLY EMPTY value ({}/None/[]) IS the honest "nothing here"
    # shape, the same way `zones == {}` already is. Checked here for exact
    # emptiness, then excluded from the generic walk below so an empty list
    # under the name "lesions" is not confused with a fabricated one.
    if "zones" in block:
        assert block["zones"] == {}
    if "global" in block:
        assert block["global"] is None
    if "lesions" in block:
        assert block["lesions"] == []
    forbidden = {"severity", "score", "count", "raw", "raw_by_zone", "pct_area",
                 "pct_coverage", "density_per_cm2", "density_relative",
                 "total_area", "mean_diameter"}
    already_checked = {"zones", "global", "lesions"}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in already_checked:
                    continue
                assert k not in forbidden, f"fabricated metric key {k!r} found in an ABSENT block"
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(block)


# ---------------------------------------------------------------------
# THE required-modes declaration
# ---------------------------------------------------------------------
#
# Independently stated (not imported from analysis.concerns'
# `_LEGACY_SOURCE_MODES`) — matching test_concerns_integration.py::
# test_legacy_provenance_matches_compute_zone_metrics_real_fallback's own
# established idiom: a table that MIRRORS the implementation by import can
# never catch the implementation drifting away from it; one that STATES the
# expectation independently and compares real OUTCOMES against it can.
#
# One SUFFICIENT trigger per concern (the mode(s) that alone, with every
# other mode present, make it absent) — not every possible trigger.
# porphyrin, for instance, ALSO goes absent if only PPL (channel `ppl`) is missing
# (its pore-mask gate) — already covered by
# test_concerns_integration.py::test_missing_ppl_mode_makes_porphyrin_absent_not_a_clean_zero.
# This matrix's job is uniform, COMPLETE coverage across all nine concerns
# with one mechanism, not exhaustively enumerating every trigger of one.

REQUIRED_MODES: dict[str, tuple[int, ...]] = {
    "red": (C.MODE_RED, C.MODE_CPL),
    "brown": (C.MODE_BROWN, C.MODE_CPL),
    "texture": (C.MODE_TEXTURE, C.MODE_PPL),
    "pores": (C.MODE_PPL, C.MODE_RGB),
    "wrinkles": (C.MODE_TEXTURE, C.MODE_PPL),
    "pigment": (C.MODE_CPL,),
    # `C.MODE_TEXTURE` (4), NOT `C.MODE_UV` (8) — uv_spots reads the device's
    # black-and-white UV high-contrast chart (`uvmetrics.MODE_BW_TEXTURE`,
    # same mode number, separately declared per this file's own
    # not-imported-across-modules convention), not the raw UV photo. Same
    # numeric mode "texture"/"wrinkles" already require above — coincidental
    # sharing, not a dependency on the texture concern — see
    # EXPECTED_COUPLED_ABSENCES for the coupling this creates.
    "uv_spots": (C.MODE_TEXTURE,),
    "porphyrin": (C.MODE_UV,),
    "acne": (C.MODE_CPL,),
    # A FINDING LAYER, not a concern — but its absence is just
    # as user-visible as a concern's, and the matrix iterated `CONCERNS` only,
    # so nothing was checking it. A layer nobody asserts on is exactly where a
    # silent "key stopped being emitted" regression lands. Reads the device's
    # brown map OR CPL (`pigment.brown_spot_field`, the scalar `brown`'s own
    # preference order), so it goes absent on exactly the mode set
    # `brown` does — and couples to the same blocks.
    "brown_spots": (C.MODE_BROWN, C.MODE_CPL),
    # The second finding layer, same reasoning. It needs the red export OR
    # CPL (`redness.red_index_map`'s preference order, itself a copy of the
    # scalar `red` concern's own), so it goes absent on exactly the same mode
    # set `red` does — and therefore couples to the same blocks.
    "red_areas": (C.MODE_RED, C.MODE_CPL),
}

# Not every one of the 9 is source-independent of every other — four modes
# (CPL/PPL/UV, and the TEXTURE+PPL pair) are each shared by more than one
# concern's OWN trigger, so dropping one concern's REQUIRED_MODES can
# legitimately, correctly take a second concern down as a side effect. Each
# entry below is a REAL, currently-true pipeline fact, verified by running
# this file (not guessed), and documented with why:
#
#   * `texture`/`wrinkles` read the IDENTICAL (MODE_TEXTURE, MODE_PPL)
#     primary/fallback pair (analysis/concerns.py::_LEGACY_SOURCE_MODES) —
#     aligning the pipeline to the capture device's own ground truth is the
#     separate follow-up that gives each its own real extractor; today they
#     deliberately still share one.
#   * dropping PPL (part of texture/wrinkles/pores' own required pairs)
#     ALSO trips porphyrin's SECOND, independent absence gate (its
#     pore-mask requirement — analysis/uvmetrics.py::compute_porphyrin,
#     already directly covered in isolation by test_concerns_integration.py::
#     test_missing_ppl_mode_makes_porphyrin_absent_not_a_clean_zero). This
#     matrix deliberately declares porphyrin's OWN REQUIRED_MODES as UV
#     alone (see the comment above that table), so this second trigger only
#     shows up here, as an expected side effect of testing a DIFFERENT
#     concern.
#   * `uv_spots` reads MODE_TEXTURE (4) — the SAME mode number
#     texture/wrinkles' own required pair already contains, coincidentally
#     (uv_spots reads the device's black-and-white chart; texture/wrinkles
#     read it for an unrelated reason). So dropping texture's OR wrinkles'
#     full required pair (which always includes channel `bw_texture`) ALSO takes uv_spots
#     down; dropping uv_spots' OWN single-mode requirement does NOT take
#     texture/wrinkles down, because channel `ppl` (their fallback) is still
#     present in that scenario — the coupling is one-directional.
#   * `porphyrin` gates on MODE_UV (8) alone — uv_spots no longer shares
#     that gate (it moved to channel `bw_texture`), so dropping either's own required
#     mode(s) no longer couples to the other at all.
#   * `red`/`brown` each pair their own primary with CPL as fallback, so
#     dropping either's full required pair ALSO removes CPL — `pigment`'s
#     and `acne`'s ONLY required mode.
#   * `pigment`/`acne` both gate on MODE_CPL alone.
#
# Every one of the 9 concerns not named as a VALUE below, for a given KEY,
# must stay fully isolated — this table is an ALLOWLIST of expected
# coupling, not a general escape hatch.
#: Everything the matrix observes: the 9 concerns PLUS the finding layers.
#: Finding layers are deliberately outside `CONCERNS`, so iterating `CONCERNS`
#: alone silently exempted them from every isolation check in this file.
OBSERVED: tuple[str, ...] = tuple(C.CONCERNS) + tuple(C.FINDING_LAYERS)

EXPECTED_COUPLED_ABSENCES: dict[str, frozenset[str]] = {
    # `brown_spots` reads the (7, 2) pair exactly as `brown` does, so the two
    # go absent together and only together: removing CPL alone (what dropping
    # pigment's / acne's / red's modes does) leaves both on channel `brown`.
    # Removing red's modes removes CPL with them, so every CPL-only block
    # goes too — plus `red_areas`, which reads the identical pair.
    "red": frozenset({"pigment", "acne", "red_areas"}),
    "brown": frozenset({"pigment", "acne", "brown_spots"}),
    "texture": frozenset({"wrinkles", "porphyrin", "uv_spots"}),
    "pores": frozenset({"porphyrin"}),
    "wrinkles": frozenset({"texture", "porphyrin", "uv_spots"}),
    "pigment": frozenset({"acne"}),
    "brown_spots": frozenset({"pigment", "acne", "brown"}),
    # Neither couples to the other any more — uv_spots moved to channel `bw_texture`,
    # porphyrin stayed on channel `uv` (see the comment above this table).
    "uv_spots": frozenset(),
    "porphyrin": frozenset(),
    "acne": frozenset({"pigment"}),
    # Mirror of `red` above: same required pair, so the same set goes absent,
    # with `red` itself in place of `red_areas`.
    "red_areas": frozenset({"pigment", "acne", "red"}),
}


def test_every_concern_declares_its_required_modes():
    """THE completeness guard: a concern OR FINDING LAYER landing in
    `analysis.concerns` without a matching entry in `REQUIRED_MODES` fails
    THIS test immediately, by name — the matrix cannot silently skip a new
    block's absence behaviour.

    Guards `FINDING_LAYERS` too, and that is the whole point of `OBSERVED`:
    the layers ride in the same payload dict but sit outside `CONCERNS`, so a
    completeness guard written against `CONCERNS` alone would wave through
    every future finding layer without a single assertion on it."""
    missing = set(OBSERVED) - set(REQUIRED_MODES)
    stale = set(REQUIRED_MODES) - set(OBSERVED)
    assert not missing, (
        f"a concern or finding layer grew without declaring absence behaviour "
        f"in this matrix: {sorted(missing)}"
    )
    assert not stale, (
        f"REQUIRED_MODES names a block the payload no longer has: {sorted(stale)}"
    )
    assert set(C.CONCERNS) == set(C.LEGACY_CONCERNS) | set(C.NEW_CONCERNS)
    assert set(REQUIRED_MODES) == set(OBSERVED)
    # Every key AND every value inside the coupling allowlist must name a
    # real concern — a typo here would silently stop enforcing isolation
    # for whichever concern it meant to name.
    for key, coupled in EXPECTED_COUPLED_ABSENCES.items():
        assert key in OBSERVED, f"EXPECTED_COUPLED_ABSENCES names unknown block {key!r}"
        assert coupled <= set(OBSERVED), (
            f"EXPECTED_COUPLED_ABSENCES[{key!r}] names unknown block(s) {coupled - set(OBSERVED)}"
        )
        assert key not in coupled, f"EXPECTED_COUPLED_ABSENCES[{key!r}] must not name itself"


@pytest.mark.parametrize("concern", sorted(OBSERVED))
def test_concern_absent_when_its_required_modes_are_missing_isolated_from_the_rest(concern):
    """THE matrix: drop `concern`'s declared required mode(s) from
    a full 7-mode export, then assert BOTH halves of the contract:
      1. `concern` itself reports absent, with a reason, no fabricated
         metric anywhere in its block (`_no_fabricated_metric`).
      2. every OTHER of the 9 concerns is UNAFFECTED — proving an
         isolated, single-concern absence, not a wholesale computation
         failure that happens to also mark this one concern absent (which
         would pass a naive "block['available'] is False" check for the
         wrong reason).
    """
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    mode_images = {
        m: img for m, img in _full_mode_images(h, w).items()
        if m not in REQUIRED_MODES[concern]
    }

    result = C.compute_all_concerns(mode_images, zones, face)

    _no_fabricated_metric(result[concern])

    allowed_coupled = EXPECTED_COUPLED_ABSENCES.get(concern, frozenset())
    for other in OBSERVED:
        if other == concern or other in allowed_coupled:
            continue
        assert result[other]["available"] is True, (
            f"{other} incorrectly went absent when only {concern}'s required "
            f"modes {REQUIRED_MODES[concern]} were missing — absence must be "
            f"isolated to the concern that actually lost a required source"
        )
    # The one documented exception, asserted explicitly rather than merely
    # skipped: texture/wrinkles going absent TOGETHER is expected, not
    # silently ignored.
    for coupled in allowed_coupled:
        assert result[coupled]["available"] is False, (
            f"{coupled} was expected to share {concern}'s absence (both read "
            f"the same {REQUIRED_MODES[concern]} pair) but stayed available — "
            f"either the shared-mode coupling changed (update "
            f"EXPECTED_COUPLED_ABSENCES) or this is a real regression"
        )


@pytest.mark.parametrize("concern", sorted(OBSERVED))
def test_concern_available_when_its_required_modes_are_present(concern):
    """Counterpart sanity check: the SAME concern, on the FULL fixture
    (nothing missing), IS available. Without this, `REQUIRED_MODES` could
    name a mode the concern does not actually need (or misname a concern
    that is unconditionally absent for some unrelated reason) and the
    absence test above would pass for the wrong reason — this pins that
    the declared trigger is a real, necessary one."""
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    result = C.compute_all_concerns(_full_mode_images(h, w), zones, face)
    assert result[concern]["available"] is True, (
        f"{concern} did not become available even with every mode present — "
        f"REQUIRED_MODES{REQUIRED_MODES[concern]} may be wrong, or the fixture "
        f"is not exercising this concern's real gate"
    )


def test_mode_absence_survives_the_full_assemble_payload_chain():
    """Chains mode absence all the way through
    `severity.assemble_payload`'s `extra_concerns` merge — the hand-off
    into the exact shape the consuming application stores as its concerns.
    Every other absence test in this tree stops at `compute_all_concerns`'s
    own return value; this is the one place that return value is proven to
    survive the LAST pipeline-side transformation unchanged."""
    h, w = 400, 400
    face = _full_mask(h, w)
    zones = _zone_masks(h, w)
    # Drop BOTH channel `uv` (porphyrin's own gate) and channel `bw_texture` (uv_spots' — see
    # REQUIRED_MODES/EXPECTED_COUPLED_ABSENCES above; the two no longer
    # share one gate). Channel `ppl` (PPL) stays, so texture/wrinkles are
    # unaffected — this drops only what the two UV-ish concerns need.
    mode_images = {m: img for m, img in _full_mode_images(h, w).items()
                   if m not in (C.MODE_UV, C.MODE_TEXTURE)}

    legacy_metrics = C.compute_zone_metrics(mode_images, zones, face)
    new_concerns = C.compute_new_concern_payloads(mode_images, zones, face)

    zone_ids = list(zones)
    zone_fits = {zid: {"status": "ok", "coverage": 0.9, "area": 100.0} for zid in zone_ids}
    manifest = {"version": 1, "zones": [{"id": zid, "name_en": zid} for zid in zone_ids]}
    payload = S.assemble_payload(
        zone_fits, legacy_metrics, {}, manifest, {"engine": "vggt"},
        extra_concerns=new_concerns,
    )

    for concern in ("uv_spots", "porphyrin"):
        assert new_concerns[concern]["available"] is False, "test setup: UV must be the gap"
        assert payload["concerns"][concern] == new_concerns[concern], (
            "assemble_payload must pass an absent extra concern's block through "
            "VERBATIM — any reshaping here is exactly where a fabricated value "
            "could sneak in unnoticed"
        )
        _no_fabricated_metric(payload["concerns"][concern])

    # skin_health never named uv_spots/porphyrin to begin with (severity.py's
    # own SKIN_HEALTH_WEIGHTS assertion), so their absence cannot have moved
    # it — restated here for the "something is actually absent" case, not
    # just the "everything present" case test_concerns_integration.py
    # already covers.
    assert set(S.SKIN_HEALTH_WEIGHTS) & {"uv_spots", "porphyrin"} == set()
