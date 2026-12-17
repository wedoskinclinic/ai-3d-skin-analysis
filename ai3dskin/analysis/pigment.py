# SPDX-License-Identifier: Apache-2.0
"""analysis.pigment — the `pigment` concern (continuous melanin-evenness
field, NEW) and the `brown` upgrade (discrete lesion classification).
Two concerns that read the SAME melanin source
and must never double-count each other's signal.

Shared source
-------------
Both concerns read `melanin_index_map` — CPL (channel `cpl`) through the existing
`texturing.chroma.chromophore_maps` unmixing, the identical call
`analysis.concerns._brown_intensity_map` already makes for its own (scalar,
existing) `brown` metric's CPL fallback, including that function's
brow/lash exclusion fix (see `melanin_index_map`'s docstring). A
chromophore is never measured off natural RGB, so unlike
`concerns.py`'s red/brown intensity maps this one has NO `red`/`brown`-channel
fallback: CPL absent => BOTH `pigment` and `brown` are absent (absence
propagates — `compute_pigment`/`detect_brown_spots` return `None`, never a
zeroed or defaulted result).

No double-counting
-------------------
`pigment`'s field explicitly EXCLUDES discrete brown-spot pixels
("no double-counting"). The composition is explicit, not implicit: run
`detect_brown_spots` (or its core, `classify_brown_spots`) first, then feed its `spot_mask`
into `compute_pigment(..., spot_mask=...)`. Each function also works
standalone (`spot_mask` is optional) — brown-spot detection failing must
never take the pigment concern down with it.

Architecture: per-pose now, face-level later
---------------------------------------------
Mirrors `analysis.concerns.compute_zone_metrics`'s own established split
(that module's docstring; `analysis/stage.py` is the caller that actually
exercises it): `compute_pigment`/`detect_brown_spots` take PHOTO-space
`mode_images`/`zone_masks`/`face_mask` for ONE pose at a time, matching
`compute_zone_metrics`'s exact parameter shape so a future integration
step can call this module the same way it already calls that one. This is
not a stylistic choice: `stage.py` assigns each zone to exactly ONE
"primary" pose (`zonefit.primary_pose_map`), so a single pose's own
`zone_masks` generally does NOT contain both halves of a mirrored pair
(e.g. cheek_left from the "left" side capture, cheek_right from "right")
— asymmetry and the face-level headline are therefore
NOT computed inside the per-pose functions at all. `pigment_face_aggregate`
and `pigment_asymmetry` take an ALREADY-MERGED `{zone_id: stats}` dict
(merged across every pose's own `compute_pigment` call, exactly how
`analysis/stage.py::_run` already merges `compute_zone_metrics`'s output
today) — the merge itself lives with the caller
(`analysis.concerns.merge_new_concern_payloads`), not in this file.

UV space / cross-scan matching
-------------------------------
`Lesion.centroid_uv` is contractually UV-space (`analysis/lesions.py`),
but this v1 pipeline computes concern metrics in PHOTO space
(`analysis/stage.py`'s own docstring: "concern metrics... need PHOTO-space
pixels") — there is no photo-to-shared-atlas mapping wired end to end yet.
`texturing/photoproject.py` has camera-based machinery that COULD produce
one (`texel_table` + `fit_pose_camera`/`project_pose`), but building/wiring
that per-scan is a pipeline-integration job, well outside a single
concern's own file. `classify_brown_spots` therefore takes an OPTIONAL
`px_to_uv` callable — inject the real mapping wherever this eventually
gets wired in. Absent, it falls back to `_default_px_to_uv`, a documented
photo-frame normalization: honest for a single scan's own classification
(which never needs true cross-pose UV — see next paragraph), but NOT
claimed accurate for cross-scan `centroid_uv` comparison without a real
mapping supplied (`match_brown_spots` inherits whatever `px_to_uv` built
its inputs).

Symmetry (melasma) and clustering (freckle) are evaluated ENTIRELY in
photo PIXEL space, never UV — a single scan's own geometry needs no atlas
at all to answer "does this zone have a mirrored zone, and is there a spot
near the reflection of this one's position." The mirror axis is DERIVED
per scan from the two zones' own mask centroids (`_has_mirror_partner`),
never a hardcoded constant — robust to whatever framing/crop this
particular capture used, and requires no assumption about a real UV
atlas's own layout (which this module has no access to verify).

Bias safety (the load-bearing rule)
------------------------------------
Pigment severity is a function of SD and P90-P10 spread ONLY
(`to_pigment_severity`) — `mean` never appears in its parameter list, by
construction, not by convention. `pigment_field_stats` computes `mean`
purely for DISPLAY and Fitzpatrick estimation, structurally separate from
anything that feeds a band. `estimate_fitzpatrick` — itself never an input
to `to_pigment_severity` beyond an IDENTITY normalization factor (see
`FITZPATRICK_BAND_NORMALIZATION`) — carries its own caveat: the melanin
map it reads is PERCENTILE-NORMALIZED PER FACE (`texturing/chroma.py`'s
own docstring: "RELATIVE visualizations... never absolute
concentrations"), so its absolute level carries only as much true
cross-person skin-tone signal as that per-face stretch preserves. Treat
`fitzpatrick_estimate` as a provisional, imaging-device-style proxy for
labelling/normalizing bands — never as a substitute for a real
clinical Fitzpatrick assessment, and never let it move a score beyond the
identity-mapped hook that already exists for that purpose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ai3dskin.analysis import lesions as L
from ai3dskin.analysis.concerns import MODE_BROWN, MODE_CPL
from ai3dskin.texturing import chroma
from ai3dskin.texturing.zones import ZONES

# ── melanin source (shared by both concerns) ────────────────────────────


def melanin_index_map(mode_images: dict[int, np.ndarray], face_mask: np.ndarray,
                       exclude_mask: np.ndarray | None = None) -> np.ndarray | None:
    """CPL (channel `cpl`) -> melanin channel via the existing chromophore
    unmixing (`texturing.chroma.chromophore_maps`'s first return value —
    `concerns.py`'s own `_brown_intensity_map` CPL fallback already treats
    this identically, INCLUDING its `exclude_mask` handling: brow/lash
    pixels are near-black in every mode and would otherwise latch onto the
    white-reference/normalization percentiles `chromophore_maps` computes
    internally, corrupting the map face-wide from a local artifact — see
    that function's own comment for the full story). None when CPL is
    absent (absence propagates) — there is no RGB fallback
    here, unlike `concerns.py`'s red/brown intensity maps: a chromophore
    is never measured off natural RGB, so this map has
    nothing to fall back TO."""
    cpl = mode_images.get(MODE_CPL)
    if cpl is None:
        return None
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    melanin, _red = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), covered)
    return melanin.astype(np.float64)


def brown_spot_field(mode_images: dict[int, np.ndarray], face_mask: np.ndarray,
                     exclude_mask: np.ndarray | None = None,
                     ) -> tuple[np.ndarray | None, int | None]:
    """The field `classify_brown_spots` reads, and the mode it came from:
    the device's own brown map (channel `brown`, inverted so darker = higher, zero
    outside coverage) when the export has one, else the CPL unmixing
    (`melanin_index_map`). `(None, None)` when neither exists.

    Channel `brown` first, for the reason `redness.red_index_map` reads channel `red`
    first — the scalar `brown` (`concerns._brown_intensity_map`) already
    prefers it, and the two brown numbers must not describe different
    pixels. It is also simply the better field: measured on five real
    faces, the CPL unmixing keeps eye-socket and nostril
    shading as "melanin" (on deep skin it is almost nothing else), where
    the device's map shows the freckles and moles as crisp dots on an even
    ground — the thing a clinician would circle. `melanin_index_map` stays
    the source for `pigment` (evenness), whose bands were fitted on it.
    """
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    img = mode_images.get(MODE_BROWN)
    if img is not None:
        arr = np.asarray(img)
        gray = (arr if arr.ndim == 2 else arr[..., :3].mean(axis=2)).astype(np.float64)
        field = 1.0 - gray / 255.0
        field[~covered] = 0.0
        return field, MODE_BROWN
    melanin = melanin_index_map(mode_images, face_mask, exclude_mask)
    return (melanin, MODE_CPL) if melanin is not None else (None, None)


# ── mirrored zone vocabulary (derived from texturing.zones, not guessed) ──

MIRROR_ZONE_PAIRS: dict[str, str] = {}
_zone_ids = {z.id for z in ZONES}
for _z in ZONES:
    if _z.id.endswith("_left"):
        _partner = _z.id[: -len("_left")] + "_right"
        if _partner in _zone_ids:
            MIRROR_ZONE_PAIRS[_z.id] = _partner
            MIRROR_ZONE_PAIRS[_partner] = _z.id
assert MIRROR_ZONE_PAIRS, "expected at least one bilateral zone pair in texturing.zones.ZONES"
# Derived from the REAL zone vocabulary (texturing.zones.ZONES's own
# `_left`/`_right` id suffixes: periorbital, cheek, jaw) rather than
# hardcoded here — stays correct if that vocabulary ever grows another
# bilateral pair, and never drifts from what `texturing.zones` actually
# ships. Used both by `pigment_asymmetry` (zone-MEAN L/R deltas) and
# `classify_brown_spots`'s melasma mirror-partner check (per-SPOT
# position deltas) — two different granularities of the same underlying
# "which zone mirrors which" fact, computed once here.


# =====================================================================
# `pigment` — continuous melanin-evenness field
# =====================================================================

TONE_STAT_KEYS = ("mean", "sd", "p90_p10_spread", "n_px")

MIN_OK_ZONES_FOR_GLOBAL = 3   # matches analysis.severity's own threshold,
                               # re-declared locally per this module family's
                               # established convention (see analysis.pores /
                               # analysis.uvmetrics / analysis.acne)


def _tone_stats(values: np.ndarray) -> dict[str, float]:
    """mean / SD / P90-P10 spread of one already-selected pixel
    population. Population SD (ddof=0): the caller already selected the
    WHOLE population being described (a zone's own covered pixels), not a
    sample of some larger population, so there is no correction to make.
    `n_px` is reported because a 4-pixel zone slice and a 40,000-pixel one
    are not the same evidentiary weight even when their SD happens to
    match — cheap, deterministic, and worth surfacing rather than hiding."""
    v = np.asarray(values, dtype=np.float64).ravel()
    p10, p90 = np.percentile(v, [10.0, 90.0])
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=0)),
        "p90_p10_spread": float(p90 - p10),
        "n_px": int(v.size),
    }


# ── severity: SD + spread, NEVER mean (the load-bearing rule) ──────────
# Provisional piecewise-linear ramp, same SHAPE as `severity.py`'s own
# `to_severity` (raw -> 1.0..5.0, clamped, 1 decimal) — reimplemented
# locally rather than imported: `severity.BANDS`/`to_severity` are keyed to
# the 5 EXISTING concerns only, and this file must not edit that module
# (`PIGMENT_BANDS` can be folded into `severity.BANDS` verbatim once the
# concern is wired end to end — "copy the constants across, don't fight
# the seam"). Anchors are fractions of the
# metric's own theoretical range: melanin index is percentile-stretched to
# [0,1] per face (`texturing/chroma.py`), so SD tops out at 0.5 for a
# maximally bimodal 0/1 split — realistic skin mottling sits far short of
# that, so these bands stay well below it. No golden set yet (so
# `bands_provisional: true`).

PIGMENT_UNEVENNESS_MILD = 0.05
PIGMENT_UNEVENNESS_MODERATE = 0.09
PIGMENT_UNEVENNESS_NOTABLE = 0.14
PIGMENT_UNEVENNESS_SEVERE = 0.20
PIGMENT_UNEVENNESS_MAX = 0.28

PIGMENT_BANDS: list[tuple[float, float]] = [
    (PIGMENT_UNEVENNESS_MILD, 1.0), (PIGMENT_UNEVENNESS_MODERATE, 2.0),
    (PIGMENT_UNEVENNESS_NOTABLE, 3.0), (PIGMENT_UNEVENNESS_SEVERE, 4.0),
    (PIGMENT_UNEVENNESS_MAX, 5.0),
]
_thresholds = [t for t, _ in PIGMENT_BANDS]
_severities = [s for _, s in PIGMENT_BANDS]
assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
    "PIGMENT_BANDS thresholds must be strictly increasing"
assert _severities == sorted(_severities), "PIGMENT_BANDS severities must be non-decreasing"

GAUSSIAN_P90_P10_TO_SD = 2.563
# For a normal distribution, P90-P10 ~= 2.563 sigma. Used ONLY to bring the
# spread metric onto the same SD-equivalent scale before averaging it with
# SD itself — never to claim the melanin distribution actually IS Gaussian.

FITZPATRICK_TYPES = ("I", "II", "III", "IV", "V", "VI")

FITZPATRICK_BAND_NORMALIZATION: dict[str, float] = {t: 1.0 for t in FITZPATRICK_TYPES}
# Per-type multiplier on the unevenness raw value before banding
# ("normalise the bands per type"). Provisional v1: every type maps
# to 1.0 (no differentiation) — there is no golden set yet to derive a
# real per-type factor from, and inventing one would fabricate precision
# this module has no basis for (the same posture every other provisional
# constant here/`analysis/lesions.py` already takes). The HOOK is real —
# `to_pigment_severity` already threads `fitzpatrick` through the whole
# call chain — so recalibrating later is a one-line constant change, not a
# signature change.
#
# ⚠ FAIRNESS GATE, not a tuning knob. `fitzpatrick` here is
# `estimate_fitzpatrick`'s output, which is a pure function of MEAN
# MELANIN — so any non-identity value in this table is absolute skin tone
# moving a clinical score, the exact thing the load-bearing bias-safety
# rule (module docstring) forbids. Keeping every value at 1.0 is what
# makes `to_pigment_severity` bias-free in practice as well as in
# signature. Changing it requires a golden set AND an explicit fairness
# review, and `tests/test_pigment.py::
# test_fitzpatrick_normalization_is_identity_so_skin_tone_cannot_move_severity`
# (plus its behavioural twin over the hook itself) is the CI signal that
# says so out loud — that pair is the only thing standing between this
# constant and a fairness regression no other test would catch.


def _piecewise_severity(bands: list[tuple[float, float]], raw: float) -> float:
    """Same clamped piecewise-linear ramp as `severity.to_severity` —
    duplicated, not imported; see module docstring."""
    if raw <= bands[0][0]:
        return bands[0][1]
    if raw >= bands[-1][0]:
        return bands[-1][1]
    for (t0, s0), (t1, s1) in zip(bands, bands[1:]):
        if t0 <= raw <= t1:
            frac = (raw - t0) / (t1 - t0)
            return round(float(s0 + frac * (s1 - s0)), 1)
    return bands[-1][1]   # unreachable given strictly-increasing bands (asserted above)


def _unevenness_raw(sd: float, spread_p90_p10: float) -> float:
    """The severity-driving raw value — "driven by unevenness
    (SD and spread), NEVER by absolute melanin." Combines both NAMED
    signals on one scale (spread converted to an SD-equivalent) rather than
    picking one and silently ignoring the other half of the sentence.
    `mean` has no parameter here — structurally, not just by convention."""
    return 0.5 * sd + 0.5 * (spread_p90_p10 / GAUSSIAN_P90_P10_TO_SD)


def to_pigment_severity(sd: float, spread_p90_p10: float,
                         fitzpatrick: str | None = None) -> float:
    """1.0 (very even) .. 5.0 (very uneven). Takes ONLY `sd` and
    `spread_p90_p10` — no `mean` parameter exists on this function, which
    is the actual enforcement of the bias rule (see module docstring):
    absolute darkness cannot influence this number because it is never
    handed to it."""
    raw = _unevenness_raw(sd, spread_p90_p10)
    factor = FITZPATRICK_BAND_NORMALIZATION.get(fitzpatrick, 1.0) if fitzpatrick else 1.0
    return _piecewise_severity(PIGMENT_BANDS, raw * factor)


# ── face headline: tone evenness, 0-100, monotonic in 1/SD ─────────────

PIGMENT_EVENNESS_MODERATE_SEVERITY = 2.0
# The band severity the headline's half-max reference SD is pinned to.


def evenness_sd_ref() -> float:
    """The headline's half-max reference SD: the raw value at which
    `PIGMENT_BANDS` crosses "moderate" (severity 2.0), READ AT CALL TIME.

    Deliberately reuses the severity band's own "moderate" anchor
    (headline == 50 at the SAME SD where `to_pigment_severity` crosses
    2.0) — the two provisional numbers agree with each other even before a
    golden set exists to calibrate either, rather than drifting on two
    unrelated magic constants. Derived rather than bound at import
    specifically so that invariant SURVIVES `severity.recalibrate_band(
    "pigment", ...)`: that hook mutates `PIGMENT_BANDS` in place (it IS
    `severity.BANDS["pigment"]`), and a module-level `PIGMENT_EVENNESS_SD_
    REF = PIGMENT_UNEVENNESS_MODERATE` would keep the OLD anchor
    afterwards — the 0-100 tone-evenness number and the 1-5 severity would
    quietly start telling different stories about the same skin, in the
    one operation whose entire purpose is to make them right.

    Falls back to the band's own midpoint threshold if a recalibration
    ever ships a band with no exact 2.0 anchor — still derived from the
    live table, never a stale constant.
    """
    for threshold, sev in PIGMENT_BANDS:
        if sev == PIGMENT_EVENNESS_MODERATE_SEVERITY:
            return float(threshold)
    return float(PIGMENT_BANDS[len(PIGMENT_BANDS) // 2][0])


def tone_evenness_headline(sd: float) -> int:
    """0..100, "tone evenness" — monotonic in 1/SD via a bounded
    harmonic blend `100 * REF / (REF + SD)`: as a function of x = 1/SD this
    is `100 * REF*x / (REF*x + 1)`, strictly increasing in x, so it is
    LITERALLY monotonic in 1/SD (not just "decreasing in SD", which the
    definition's wording also permits but this satisfies more precisely) — and
    stays bounded in (0, 100] for every SD >= 0, unlike a raw `k/SD` which
    blows up as SD -> 0."""
    sd = max(float(sd), 0.0)
    if sd <= 0.0:
        return 100
    ref = evenness_sd_ref()
    evenness = ref / (ref + sd)
    return int(round(100.0 * evenness))


# ── Fitzpatrick estimate (provisional proxy — see module docstring) ─────

FITZPATRICK_UNEXPOSED_ZONES = ("jaw_left", "jaw_right", "chin", "neck")
# Provisional "least sun-exposed facial zone" set. No zone on a FACE
# capture is truly sun-protected the way a clinical Fitzpatrick assessment
# site is (inner arm, buttock); these four are the closest proxy available
# — partially shadowed by the jaw/chin angle, rarely lit at the same
# overhead angle as forehead/nose/cheeks.


def estimate_fitzpatrick(zone_means: dict[str, float]) -> str | None:
    """Mean melanin index over `FITZPATRICK_UNEXPOSED_ZONES` (whichever of
    them were actually measured), binned into 6 equal-width buckets over
    [0,1]. None (never a default) when none of those zones were measured —
    the same absence-propagates posture as everywhere else in this module.
    See module docstring for why this is a provisional imaging-device-style
    proxy, not a clinical assessment, and is never permitted to influence
    severity beyond the identity-mapped `FITZPATRICK_BAND_NORMALIZATION`
    hook."""
    vals = [zone_means[z] for z in FITZPATRICK_UNEXPOSED_ZONES if z in zone_means]
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    idx = int(np.clip(mean, 0.0, 0.999999) * len(FITZPATRICK_TYPES))
    return FITZPATRICK_TYPES[idx]


# ── left/right asymmetry over mirrored zone pairs ──────────────────────


def pigment_asymmetry(zone_means: dict[str, float]) -> dict[str, Any]:
    """mean |L-R| over every mirrored zone pair PRESENT in `zone_means`
    (typically each zone's own `mean` melanin index, merged across poses —
    see module docstring's architecture note for why this is a separate,
    face-level-merge-time function rather than something `compute_pigment`
    computes per pose). Pairs absent from `zone_means` (a scan missing a
    side, or a unilateral zone like `forehead`/`nose`) are simply skipped —
    partial coverage degrades to "fewer pairs compared", never a guess."""
    seen: set[frozenset[str]] = set()
    diffs: list[float] = []
    per_pair: dict[str, float] = {}
    for zid, partner in MIRROR_ZONE_PAIRS.items():
        if zid not in zone_means or partner not in zone_means:
            continue
        key = frozenset((zid, partner))
        if key in seen:
            continue
        seen.add(key)
        d = abs(zone_means[zid] - zone_means[partner])
        diffs.append(d)
        per_pair["_".join(sorted((zid, partner)))] = d
    if not diffs:
        return {"pairs_compared": 0, "mean_abs_lr_delta": None, "per_pair": {}}
    return {"pairs_compared": len(diffs), "mean_abs_lr_delta": float(np.mean(diffs)),
            "per_pair": per_pair}


# ── per-pose zone stats + face-level aggregate ──────────────────────────


def pigment_field_stats(melanin_map: np.ndarray, zone_masks: dict[str, np.ndarray],
                         face_mask: np.ndarray, *,
                         exclude_mask: np.ndarray | None = None,
                         spot_mask: np.ndarray | None = None,
                         fitzpatrick: str | None = None) -> dict[str, Any]:
    """Per-zone tone-evenness stats for ONE pose's already-extracted melanin
    map — the pure, directly-testable core (exact control over the input
    array, unlike routing through `chroma.chromophore_maps`'s own per-face
    percentile stretch). `spot_mask` (typically
    `classify_brown_spots(...)["spot_mask"]`) is EXCLUDED from every zone's
    pixel population before any statistic is taken — "discrete brown
    spots excluded from the field", enforced here,
    not by convention.

    Zones with zero covered pixels are simply absent from the result
    (mirrors `concerns.compute_zone_metrics`'s own `if m.any():` skip
    pattern) — coverage/status thresholds belong to a later integration
    step, same division of labour that function already has with
    `severity.assemble_payload`."""
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    if spot_mask is not None:
        covered = covered & ~spot_mask

    zones: dict[str, dict[str, float]] = {}
    for zid, zmask in zone_masks.items():
        m = zmask & covered
        if not m.any():
            continue
        stats = _tone_stats(melanin_map[m])
        stats["severity"] = to_pigment_severity(stats["sd"], stats["p90_p10_spread"], fitzpatrick)
        stats["tone_evenness"] = tone_evenness_headline(stats["sd"])
        zones[zid] = stats

    return {"zones": zones, "bands_provisional": True, "source_modes": [MODE_CPL],
            "units": "index"}


def pigment_face_aggregate(zone_stats: dict[str, dict[str, float]], *,
                            fitzpatrick: str | None = None) -> dict[str, Any]:
    """Face-level aggregate from an ALREADY-MERGED per-zone stats dict
    ("Report per-zone values and a face-level aggregate;
    never only the aggregate.") — see module docstring's architecture note
    for why merging poses is the caller's job, not this function's
    (mirrors `severity._concern_block`'s own split of responsibility).

    Unweighted mean of zone SD/spread/mean — unlike `severity.py`'s
    AREA-weighted concern global, this module has no per-zone pixel-area
    figure to weight by here; unweighted ("one zone, one vote") is the more
    conservative choice when a real weight isn't honestly available, rather
    than inventing an area proxy.

    Gated at `MIN_OK_ZONES_FOR_GLOBAL`, the same threshold `severity._
    concern_block` and every sibling new concern (`uv_spots`, `porphyrin`,
    `acne`) apply to their own `global`: below it, the return carries
    `zones_measured` and nothing else. "Tone evenness" is a WHOLE-FACE
    headline; computed from one zone it is not a face measurement, and
    shipping it anyway would put a confident pigment number beside
    correctly-absent globals for every other concern — which reads as
    "pigment was measurable and the others weren't" rather than "this scan
    did not cover enough face"."""
    if len(zone_stats) < MIN_OK_ZONES_FOR_GLOBAL:
        return {} if not zone_stats else {"zones_measured": len(zone_stats)}
    sds = [s["sd"] for s in zone_stats.values()]
    spreads = [s["p90_p10_spread"] for s in zone_stats.values()]
    means = [s["mean"] for s in zone_stats.values()]
    face_sd = float(np.mean(sds))
    face_spread = float(np.mean(spreads))
    return {
        "zones_measured": len(zone_stats),
        "mean": float(np.mean(means)),
        "sd": face_sd,
        "p90_p10_spread": face_spread,
        "severity": to_pigment_severity(face_sd, face_spread, fitzpatrick),
        "tone_evenness": tone_evenness_headline(face_sd),
    }


def compute_pigment(mode_images: dict[int, np.ndarray], zone_masks: dict[str, np.ndarray],
                     face_mask: np.ndarray, *,
                     exclude_mask: np.ndarray | None = None,
                     spot_mask: np.ndarray | None = None,
                     fitzpatrick: str | None = None,
                     device_score: float | None = None) -> dict[str, Any] | None:
    """`pigment_field_stats`, sourced from `mode_images` — mirrors
    `concerns.compute_zone_metrics`'s calling convention exactly (see
    module docstring). Returns **None** when CPL (channel `cpl`) is absent —
    the whole concern is absent, not zeroed, not defaulted.

    `device_score`, when supplied by a caller that has the capture device's
    own surface-pigment health score handy, is passed through VERBATIM
    alongside `device_scale: "0-100-higher-better"` — this module never
    derives or converts it; our own severity stays self-computed, never derived from the device score."""
    melanin = melanin_index_map(mode_images, face_mask, exclude_mask)
    if melanin is None:
        return None
    result = pigment_field_stats(melanin, zone_masks, face_mask, exclude_mask=exclude_mask,
                                  spot_mask=spot_mask, fitzpatrick=fitzpatrick)
    if device_score is not None:
        result["device_score"] = device_score
        result["device_scale"] = "0-100-higher-better"
    return result


# =====================================================================
# `brown` upgrade — discrete lesion classification
# =====================================================================

BROWN_LOCAL_BG_SIGMA_MM = 8.0
BROWN_SPOT_MIN_AREA_MM2 = 0.3
# ~0.6mm across. Was 0.15 (0.44mm — a pore), chosen against the reference
# device's tier means (0.95 / 0.58 / 0.44 mm^2) so its smallest tier stayed
# reachable; it still is, and the field is now read at
# BROWN_SPOT_SMOOTH_SIGMA_MM first, below which a component is a pore or a
# grain of the index, not a spot.
BROWN_SPOT_SMOOTH_SIGMA_MM = 0.3
# Freckle scale. The brown map is pixel-grainy at pore scale (0.1-0.2mm:
# pores read dark in every mode), and a detector that thresholds it per
# texel is measuring pores — 4,624 "spots" on the demo scan. At 0.3mm the
# grain averages out (residual MAD sigma 0.12-0.135 -> 0.05-0.08 on five
# real faces) while a 1mm freckle keeps most of its contrast; at 0.5mm
# neighbouring freckles start merging into blobs.
BROWN_SPOT_SCALE_RANGE_MM = (1.0, 30.0)

# ── Point-spot detection: graded segmentation ──────────────────────────
#
# Replaces the `lesions.detect_blobs` LoG pass this module used to run.
# Why, in one line: that pass fused a face's spots into a handful of
# amoebas (measured — see `lesions.detect_graded_spots`' docstring, which
# carries the numbers and the full reasoning). Everything below is the
# segmentation's own calibration.
#
# ALL SIX ARE PROVISIONAL. They were derived on ONE real scan (the demo
# CPL atlas) by sweeping each against what is visibly a spot in the image,
# with the device's own published breakdown as a sanity check on the
# regime rather than as a fitting target — the device readout to hand is a
# different face. They are the same posture as `EDGE_SHARP_GRADIENT_MIN`
# below: checked against something concrete, not hand-waved, and expected
# to move once a golden set exists. Do not read them as calibrated.

BROWN_SPOT_BG_SIGMA_MM = 5.0
# Baseline scale. Above the spots themselves (a lentigo reaches ~4mm) so a
# spot cannot be its own background, below the broad pigment field that
# `pigment`/`brown` measure as a scalar and this layer must NOT re-detect.

BROWN_SPOT_BG_PCTL = 35.0
# NOT the median — see `lesions.local_background`'s `pctl` note for the
# measurement. On densely freckled skin the median rides up inside the
# spot population and erases half the spots; this estimates clean skin.

BROWN_SPOT_CONTRAST_MIN = 0.07
# Melanin-index excess over baseline for a texel to belong to a spot at
# all. In `chromophore_maps`' own [0,1] index units. A FLOOR, not the
# threshold: see BROWN_SPOT_NOISE_K.
BROWN_SPOT_NOISE_K = 3.5
# The threshold actually used is max(BROWN_SPOT_CONTRAST_MIN, K * sigma),
# sigma being the robust spread (1.4826 * MAD) of `field - baseline` over
# the covered face AFTER the freckle-scale read — THIS face's own residual
# texture. Measured on five real faces (channel `brown` at 0.3mm): sigma
# 0.051-0.078, cut 0.18-0.27, and 55-130 spots on the front capture of each — on the freckles and moles a reader can point
# to in the photograph, on light and deep skin alike. Per texel, without
# the read, sigma was 0.12-0.135 and the same K found almost nothing
# (the survivors were lash lines and lip corners).

BROWN_SPOT_GRADE_RATIOS = (1.6, 2.5)
# (moderate, severe) peak-contrast cuts as MULTIPLES of the detection cut.
# Relative, because the cut is: fixed index cuts (the old 0.15 / 0.30)
# either sat below a noisier face's own detection cut — making every spot
# there "moderate" — or, once scaled by the noise factor, put "severe"
# above 1.0 where nothing can reach it, so every spot was "mild". At 1.6x
# and 2.5x the tiers fill the way the device's own breakdown does: most
# mild, some moderate, a few severe (the moles).

BROWN_SPOT_MAX_AREA_MM2 = 80.0
# ~10 mm across — the top of the lentigo range this layer exists to count.
# Was 12 mm2 while a second, macro-patch pass took everything above it;
# that pass is gone (see "no macro-patch pass" below), so the point pass
# keeps the large lentigines itself. Anything bigger is a diffuse field,
# which `brown`/`pigment` score at zone level — not a discrete finding.
# ── no macro-patch pass ────────────────────────────────────────────────
#
# `classify_brown_spots` used to run `lesions.detect_dark_patches` over the
# melanin map as a second pass (kind="brown_patch"). Removed for
# the reason the UV layer dropped its own patch class (`uvmetrics.py`):
# that function thresholds at the 75th percentile of its
# own darkness field, so it claims the darkest quarter of the face BY
# CONSTRUCTION, and on every real face measured those quarters were the
# eye sockets, the tear troughs, the alar creases and the lip corners —
# shading, on light and dark skin alike. Chromophore unmixing does not
# remove that shading well enough to make the pass mean "pigment". Diffuse
# pigmentation is still scored where it belongs: `brown` (the zone melanin
# field) and `pigment` (evenness). Readers should keep their `patch`
# subtype handling so results analysed before the removal still render.
# Diameter range handed to `lesions.detect_blobs`'s LoG stage — provisional,
# chosen to span the whole classification range this module needs in ONE
# pass: freckles/lentigines (~1-10mm) through melasma patches (up to
# ~30mm). No golden set yet to split this into per-class passes.
#: Brown-spot grade vocabulary, faintest first. Re-exported from
#: `lesions.SPOT_GRADES` so the tier names have ONE definition: the
#: overlay index table in `stage.py`, the viewer's palette and this list
#: must agree, and a second copy here is a second thing to forget to
#: update.
BROWN_SPOT_SUBTYPES = L.SPOT_GRADES
# `Lesion.subtype` is `str | None` generically (its docstring's "acne only"
# note describes THAT concern's own vocabulary, not a type-level
# restriction). For a brown spot it is the INTENSITY GRADE, never None:
# every detected spot clears `BROWN_SPOT_CONTRAST_MIN` by construction, so
# every spot lands in a tier. The old morphological vocabulary
# (lentigo / melasma / freckle / pih) was retired along with the detector
# whose measurements it read — see `classify_brown_spots`.


@dataclass(frozen=True)
class _RawSpot:
    """One `detect_graded_spots` record + the zone it was found in, before
    it becomes a `lesions.Lesion` — the intermediate `classify_brown_spots`
    builds its `raw` list from. Kept separate from `lesions.Lesion` because
    it carries the PIXEL centroid (`Lesion` only keeps UV, and recovering
    pixels from it would need a UV->pixel inverse this module does not
    have).

    `grade` is one of `lesions.SPOT_GRADES`; `peak` is the spot's densest
    melanin excess over its own local baseline, in `chromophore_maps`'
    [0,1] index units; `area` is mm^2 or px^2 per the call's own metric
    state, matching `lesions.Lesion.area`'s convention."""

    zone: str
    grade: str
    area: float
    peak: float
    centroid: tuple[float, float]

    @property
    def diameter(self) -> float:
        """Equivalent circular diameter of `area`, the same quantity
        `lesions.Blob.diameter` reports and in the same units — so a
        `Lesion` built from this record is indistinguishable in shape from
        one built from a blob."""
        return 2.0 * math.sqrt(max(self.area, 0.0) / math.pi)


def _effective_px_per_mm(face_mask: np.ndarray, px_per_mm: float | None) -> float:
    """Same contract/fallback as `lesions._effective_px_per_mm` — re-derived
    locally rather than reaching into that module's private helper,
    matching this codebase's own established precedent (`lesions.py`'s own
    docstring re-derives `_mask_span_px` rather than importing
    `concerns.py`'s private `_face_width_px`, for the same reason: a
    leading-underscore name is private to its OWN module)."""
    if px_per_mm is not None:
        if px_per_mm <= 0:
            raise ValueError(f"px_per_mm must be positive, got {px_per_mm!r}")
        return float(px_per_mm)
    cols = np.where(face_mask.any(axis=0))[0]
    span = float(cols.max() - cols.min() + 1) if cols.size else float(face_mask.shape[1])
    return span / L.NOMINAL_FACE_WIDTH_MM


def _grade_confidence(grade: str, peak: float,
                      cuts: tuple[float, float, float]) -> float:
    """How far into its own grade band a spot sits: 0.0 at the boundary it
    just cleared, 1.0 at the next boundary up. `severe` is open-ended, so
    it saturates a full melanin-index unit above its own cut.

    A `confidence` on a thresholded classification should say "how sure is
    this TIER", and the only thing that makes a tier uncertain is
    proximity to its own boundary — a spot one thousandth above the severe
    cut is a coin flip between two tiers, and should say so. `cuts` are
    `(detection, moderate, severe)` — per face, see BROWN_SPOT_NOISE_K.
    """
    lo_mild, lo_mod, lo_sev = cuts       # the cuts THIS face was graded with
    if grade == L.SPOT_GRADES[2]:        # severe — no upper boundary
        lo, hi = lo_sev, lo_sev + 1.0
    elif grade == L.SPOT_GRADES[1]:      # moderate
        lo, hi = lo_mod, lo_sev
    else:                                 # mild
        lo, hi = lo_mild, lo_mod
    span = max(hi - lo, 1e-6)
    return float(np.clip((peak - lo) / span, 0.0, 1.0))


def _default_px_to_uv(shape: tuple[int, int]) -> Callable[[float, float], tuple[float, float]]:
    """Photo-frame-normalized (u, v) — an HONEST APPROXIMATION for a single
    scan's own `centroid_uv` when no real photo-to-atlas mapping is
    supplied (see module docstring's "UV space / cross-scan" section):
    `u = x/(W-1)`, `v = 1 - y/(H-1)`. The v-flip matches
    `texturing.zones.bake_template_masks`'s own "UV v=0 is atlas bottom"
    convention, so a caller mixing this fallback with a real atlas-space
    `zone_map` at least agrees on which way is up. NOT claimed accurate for
    cross-scan matching without a real mapping — different poses/crops are
    not directly comparable in this frame; documented, not hidden."""
    h, w = shape

    def _fn(x: float, y: float) -> tuple[float, float]:
        u = x / max(w - 1, 1)
        v = 1.0 - y / max(h - 1, 1)
        return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))

    return _fn


def classify_brown_spots(melanin_map: np.ndarray, zone_masks: dict[str, np.ndarray],
                          face_mask: np.ndarray, *,
                          px_per_mm: float | None = None,
                          exclude_mask: np.ndarray | None = None,
                          px_to_uv: Callable[[float, float], tuple[float, float]] | None = None,
                          emit_footprints: bool = False,
                          foreign_zone_masks: dict[str, np.ndarray] | None = None,
                          ) -> dict[str, Any]:
    """Discrete brown-spot detection + intensity grading from an ALREADY
    EXTRACTED melanin map — the pure, directly-testable core (see module
    docstring's UV/pixel-space notes).

    1.   the field read at freckle scale (`lesions.smooth_field` at
         `BROWN_SPOT_SMOOTH_SIGMA_MM`) — pore grain averaged out, a 1mm
         freckle intact.
    2.   local baseline (`lesions.local_background` at
         `BROWN_SPOT_BG_SIGMA_MM`, taken at `BROWN_SPOT_BG_PCTL` rather
         than the median — see that function's `pctl` note) ->
         `foreground = field - baseline`, the pigment EXCESS over what
         this patch of skin carries where it is not spotted; the cut on it
         is this face's own residual spread (`BROWN_SPOT_NOISE_K`).
    3.   segmentation ONCE over the whole covered face (`lesions.
         detect_graded_spots`), gated on area and on shape over each WHOLE
         spot, then each spot attributed to a zone (`lesions.
         attribute_to_zones`) — see "Zones attribute, they never cut"
         below. The cut is already this face's own (step 2), so nothing
         per-zone was being normalised by the old per-zone calls. Replaces
         the LoG blob pass this used to run; `detect_graded_spots`'
         docstring carries the measurements that motivated the change.
    4.   per-spot area / peak contrast / centroid come straight from that
         segmentation, over the spot's half-maximum footprint (see
         `lesions.GRADED_SPOT_HALF_MAX`).
    5.   grade: each spot's `subtype` is its intensity tier — one of
         `BROWN_SPOT_SUBTYPES` — cut from peak contrast at
         `BROWN_SPOT_GRADE_RATIOS` times the detection cut. There is no
         morphological classification here any more (no lentigo/melasma/
         freckle/pih); see the comment at the grading loop for why.
    6.   (no macro-patch pass any more — see the module constants.)
    7.   per-zone count / area / %coverage / by-class over the spots
         ATTRIBUTED to the zone (a spot's `area` is its whole area, so a
         zone's `total_area` is the sum of its own spots'). Zone-level SEVERITY
         is still not computed here — `brown_spots` is a finding layer, not
         a scored concern (`concerns.FINDING_LAYERS`); the radar's brown
         axis comes from the separate, calibrated `brown` scalar.

    Zones attribute, they never cut
    --------------------------------------------
    This used to segment each zone separately (`zone_mask & covered`, one
    `detect_graded_spots` call per zone, first claim winning where zones
    overlapped). Zones are axis-aligned rectangles in photo space
    (`texturing.zonefit`), so a spot on a zone border came back clipped —
    or as two spots, or not at all when each piece fell under the minimum
    area — and a spot in a gap between the rectangles was never found. Now
    a spot is found whole and reported by the zone holding most of it, a
    spot touching no zone by the NEAREST zone. `foreign_zone_masks` is this
    pose's own fit of the zones OTHER poses report (see
    `redness.classify_red_areas`): a spot whose zone comes out foreign is
    left to that pose, so no spot is counted twice. Omitted, every zone is
    owned. See docs/ARCHITECTURE.md ("Zones attribute, they never cut").

    Returns `{"lesions": [Lesion, ...], "zone_counts": {...}, "spot_mask":
    HxW bool, "units": "mm"|"relative", "source_modes": [2]}`. `spot_mask`
    covers EVERY spot found, reported here or by the pose owning its zone,
    because it excludes spots from this pose's evenness field. Never
    returns None (unlike `detect_brown_spots`) — by the time a caller has
    a `melanin_map` in hand, absence has already been resolved. The map is
    whatever `brown_spot_field` produced (channel `brown`, else CPL); the name is
    historical."""
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    is_metric = px_per_mm is not None
    eff_px_per_mm = _effective_px_per_mm(face_mask, px_per_mm)
    units = "mm" if is_metric else "relative"

    # The field read at freckle scale (see BROWN_SPOT_SMOOTH_SIGMA_MM);
    # `covered` is the smoothing support, so an excluded brow cannot darken
    # the skin beside it.
    field = L.smooth_field(melanin_map, covered, BROWN_SPOT_SMOOTH_SIGMA_MM * eff_px_per_mm)
    background = L.local_background(field, covered, sigma_mm=BROWN_SPOT_BG_SIGMA_MM,
                                     px_per_mm=px_per_mm, pctl=BROWN_SPOT_BG_PCTL)
    residual = field - background
    foreground = np.clip(residual, 0.0, None)
    # This face's own residual texture sets the cut (see BROWN_SPOT_NOISE_K).
    # The residual under `covered` is overwhelmingly unspotted skin, so its
    # MAD is an estimate the spots themselves barely move.
    noise_sigma = L.noise_sigma_of(residual, covered)
    contrast_min = max(BROWN_SPOT_CONTRAST_MIN, BROWN_SPOT_NOISE_K * noise_sigma)
    grade_thresholds = (contrast_min * BROWN_SPOT_GRADE_RATIOS[0],
                        contrast_min * BROWN_SPOT_GRADE_RATIOS[1])
    cuts = (contrast_min, *grade_thresholds)

    # ONE segmentation over the whole covered face, then attribution — see
    # "Zones attribute, they never cut" above.
    records, _units, all_fp = L.detect_graded_spots(
        foreground, covered, px_per_mm=px_per_mm,
        contrast_min=contrast_min,
        grade_thresholds=grade_thresholds,
        min_area_mm2=BROWN_SPOT_MIN_AREA_MM2,
        max_area_mm2=BROWN_SPOT_MAX_AREA_MM2,
        scale_mask=covered,
    )
    spot_zone = L.attribute_to_zones(all_fp, [rec[4] for rec in records],
                                     zone_masks, foreign_zone_masks)
    # Global footprint map: label `i + 1` is `lesions[i]` — the spots THIS
    # pose reports, relabelled in the order `raw` (and so `lesions`) is
    # built in. Those staying in step is what lets a renderer colour a
    # footprint by its own record. Attached to the RESULT only when asked
    # (see the final return) — the payload contract is unchanged.
    raw: list[_RawSpot] = []
    remap = np.zeros(len(records) + 1, dtype=np.int32)
    for (label, grade, area, peak, centroid), zid in zip(records, spot_zone):
        if zid is None or zid not in zone_masks:
            continue                        # another pose reports it, whole
        raw.append(_RawSpot(zone=zid, grade=grade, area=area, peak=peak, centroid=centroid))
        remap[label] = len(raw)
    footprints = remap[all_fp]

    # The TRUE footprints, not equivalent-area circles at each centroid.
    # `_spot_mask_from_blobs` existed because `detect_blobs` threw its
    # refined masks away and a circle was the best reconstruction
    # available; the segmentation keeps every spot's own pixels, so the
    # approximation (and the `SPOT_MASK_MARGIN` inflation that covered for
    # its centroid error) is simply not needed here any more.
    # Every accepted spot, grown back to the detection cut — see
    # `lesions.spots_exclusion_mask`. The overlay draws `footprints` (the
    # half-max shapes); the evenness field excludes the whole of each spot.
    # Every spot found, this pose's or not: the evenness field of this
    # pose's zones must not read a foreign-attributed spot's skirt either.
    spot_mask = L.spots_exclusion_mask(all_fp, foreground, contrast_min)

    # NOT an early return on `not raw` any more: E4b's macro patches (below)
    # are independent of point spots, and a face can carry a real patch with
    # zero qualifying point spots. Returning here would silently drop it.
    #
    # Every accepted point spot must own at least one texel — see
    # `guarantee_every_footprint` for the two ways overlap can otherwise
    # erase one entirely. A no-op when `raw` is empty (0 labels to rescue).
    L.guarantee_every_footprint(
        footprints, [r.centroid for r in raw], len(raw))

    px_to_uv_fn = px_to_uv or _default_px_to_uv(melanin_map.shape)
    uv_space = L.UV_SPACE_ATLAS if px_to_uv is not None else L.UV_SPACE_PHOTO_FRAME_APPROX

    # `subtype` CARRIES THE INTENSITY GRADE, not a morphological class.
    #
    # This layer used to name each spot lentigo / melasma / freckle / PIH
    # from its size, edge sharpness, bilateral symmetry and clustering.
    # That vocabulary is retired from the shipped path for two reasons, one
    # measured and one clinical:
    #
    #   - It could not classify. On the demo scan more than half of every
    #     spot came back `None` ("unclassified"), which is not a finding a
    #     reader can act on and not a layer a reader can filter.
    #   - The morphology it read was largely an artefact of the detector
    #     underneath it. Edge sharpness and circularity measured on a fused
    #     multi-spot amoeba (see `lesions.detect_graded_spots`) describe the
    #     fusion, not the lesion.
    #
    # What replaces it is what the capture devices themselves report and
    # what a clinician actually grades: HOW MUCH pigment each spot carries,
    # in three tiers. That is a direct measurement of the melanin map — no
    # inference about a lesion's aetiology — so it is honest at this
    # evidence level in a way "this is melasma" never was.
    #
    # The morphology helpers (`_classify_one` and friends) are deliberately
    # KEPT in this module, unused by this path: they are correct code whose
    # premise was a golden set that does not exist yet; with one, they can
    # be wired back in.
    lesions: list[L.Lesion] = []
    zone_counts: dict[str, dict[str, Any]] = {}
    for r in raw:
        cx, cy = r.centroid
        centroid_uv = px_to_uv_fn(float(cx), float(cy))
        lesion = L.Lesion(
            id=L.lesion_id("brown_spot", r.zone, centroid_uv),
            kind="brown_spot", subtype=r.grade, zone=r.zone, centroid_uv=centroid_uv,
            area=r.area, diameter=r.diameter, elevation=None,
            # The spot's own peak melanin excess — the SAME quantity its
            # grade was cut from, so a reader who disagrees with a tier
            # boundary can see exactly what it was applied to.
            intensity=float(np.clip(r.peak, 0.0, 1.0)),
            # How far into its own grade band the spot sits: 0 at the
            # boundary it just cleared, 1 at the next one up (or at a full
            # index unit for `severe`, which has no upper boundary). A
            # borderline spot reads as low-confidence, which is what a
            # confidence on a THRESHOLDED classification should mean.
            confidence=_grade_confidence(r.grade, r.peak, cuts),
            uv_space=uv_space,
        )
        lesions.append(lesion)
        zc = zone_counts.setdefault(r.zone, {"count": 0, "total_area": 0.0, "by_class": {}})
        zc["count"] += 1
        zc["total_area"] += lesion.area
        zc["by_class"][r.grade] = zc["by_class"].get(r.grade, 0) + 1

    for zid, stats in zone_counts.items():
        zone_px = int((zone_masks[zid] & covered).sum())
        zone_area_units = (zone_px / (eff_px_per_mm ** 2)) if is_metric else float(zone_px)
        stats["pct_coverage"] = (100.0 * stats["total_area"] / zone_area_units
                                  if zone_area_units > 0 else 0.0)
        # The DENOMINATOR, not just the ratio. A face-level area ratio is an
        # area-weighted mean of the zone ratios, so a reader given only
        # `pct_coverage` cannot recombine them without re-deriving zone
        # areas it does not have — and averaging the percentages instead
        # over-weights the forehead against the nose by a factor of ten.
        stats["zone_area"] = zone_area_units

    result = {"lesions": lesions, "zone_counts": zone_counts, "spot_mask": spot_mask,
              "units": units, "source_modes": [MODE_CPL],
              "uv_space": L.block_uv_space(px_to_uv is not None, lesions)}
    if emit_footprints:
        # An int32 the size of the melanin map — an out-of-band handoff for
        # the overlay renderer only, like `spot_mask`. Neither ever goes
        # near the payload; `concerns.py` asserts that.
        result["footprints"] = footprints
    return result


def detect_brown_spots(mode_images: dict[int, np.ndarray], zone_masks: dict[str, np.ndarray],
                        face_mask: np.ndarray, *,
                        px_per_mm: float | None = None,
                        exclude_mask: np.ndarray | None = None,
                        px_to_uv: Callable[[float, float], tuple[float, float]] | None = None,
                        device_score: float | None = None,
                        foreign_zone_masks: dict[str, np.ndarray] | None = None,
                        ) -> dict[str, Any] | None:
    """`classify_brown_spots`, sourced from `mode_images` — mirrors
    `concerns.compute_zone_metrics`'s calling convention (see module
    docstring). Returns **None** when CPL (channel `cpl`) is absent (absence
    propagates); `device_score`/`device_scale` pass through as in
    `compute_pigment`."""
    melanin, _mode = brown_spot_field(mode_images, face_mask, exclude_mask)
    if melanin is None:
        return None
    result = classify_brown_spots(
        melanin, zone_masks, face_mask, px_per_mm=px_per_mm, exclude_mask=exclude_mask,
        px_to_uv=px_to_uv, foreign_zone_masks=foreign_zone_masks,
    )
    if device_score is not None:
        result["device_score"] = device_score
        result["device_scale"] = "0-100-higher-better"
    return result


def match_brown_spots(baseline: Sequence[L.Lesion], target: Sequence[L.Lesion], *,
                       gate_mm: float = L.DEFAULT_MATCH_GATE_MM,
                       px_per_mm: float | None = None) -> dict[str, list]:
    """Thin, brown-spot-scoped wrapper over `lesions.match_lesions`
    (cross-scan identity, per-spot lightening/darkening, new/resolved-spot
    detection). Filters both lists to `kind ==
    'brown_spot'` first so a caller holding a mixed lesion list (pores +
    brown + ...) doesn't have to pre-filter itself; the matching logic
    itself is entirely `lesions.match_lesions`'s — this module owns none
    of it."""
    base = [lesion for lesion in baseline if lesion.kind == "brown_spot"]
    tgt = [lesion for lesion in target if lesion.kind == "brown_spot"]
    return L.match_lesions(base, tgt, gate_mm=gate_mm, px_per_mm=px_per_mm)
