# SPDX-License-Identifier: Apache-2.0
"""Raw metric -> display severity, composite indices, and the final
analysis payload assembler (the payload the analysis stage emits).

`assemble_payload` is the ONLY function in this module that touches the
payload contract a downstream consumer reads. Two shape decisions worth
stating explicitly:

1. A skin-age estimate is deliberately OMITTED from `indices` in v1 (it
   ships after golden-set calibration) — `indices` carries only
   `skin_health` + `method_note`.
2. A concern block is `{"global": ..., "zones": {...}}` — no
   concern-level `status` key. The <3-ok-zones case ("concern global
   absent, status insufficient_data") is a CONCEPT (the concern behaves as
   insufficient_data once `global` is absent), not a literal extra JSON
   key — so a concern block is exactly `{"zones": ...}` plus `global` when
   present.

Provenance extension (the concern definition's "provenance block") — three
additions, all additive, none of them change `assemble_payload`'s existing default behaviour (no `extra_concerns`
kwarg, called positionally exactly as `analysis/stage.py` calls it today):

1. `CONCERNS` grows from 5 to 9; the ORIGINAL 5 live on as `LEGACY_CONCERNS`
   and `assemble_payload`'s own concern loop iterates that, not the grown
   `CONCERNS` — so the 4 new concerns can never be silently routed through
   `_concern_block`'s scalar-raw banding (which has no idea how to band a
   lesion list) and misreport as "insufficient_data" for a mode that was
   actually present. See `analysis/concerns.py`'s own provenance notes for
   the matching split there.
2. `BANDS` gains the 4 new concerns' band tables, imported BY REFERENCE
   (not copied) from `analysis.pigment` / `analysis.uvmetrics` /
   `analysis.acne` — those modules' own docstrings already earmark this
   exact move ("a later integration step can fold PIGMENT_BANDS into
   severity.BANDS verbatim"). `recalibrate_band()` is the resulting
   calibration hook: because `BANDS[concern]` IS that module's own
   list object, mutating it in place retargets that module's `compute_*`
   entry point on its very next call — no edit to that module, no change
   to any call site. The richer `analysis.pores` / `analysis.wrinkles`
   tables are registered the same way, under `pores_lesion` /
   `wrinkles_line_depth` / `wrinkles_line_response`, so the hook reaches
   every band a concern is actually scored against rather than only the
   legacy scalar one that shares its name.
3. `assemble_payload` takes an optional `extra_concerns` kwarg: pre-built
   provenance-shaped blocks (typically `analysis.concerns.
   compute_new_concern_payloads`'s output) merged into `concerns` verbatim.
   It also takes an optional `legacy_provenance` kwarg: the SAME 7-field
   envelope for the 5 legacy concerns (`analysis.concerns.
   legacy_provenance_blocks`), merged ONTO each legacy block. Without it a
   legacy block is exactly `{zones, global}` — no `available` key at all —
   and every downstream consumer that asks "was this concern measured?"
   (e.g. a viewer's provenance panel) has nothing to read. Omitted, output
   is byte-identical to before this extension.
   Each one's `global` severity is COLLECTED into the composite's input
   dict but deliberately does NOT move `skin_health`: that composite
   averages over `SKIN_HEALTH_WEIGHTS`, which names only the 5 legacy
   concerns, so folding four uncalibrated, `bands_provisional` concerns
   into a user-facing score is a product/clinical decision this
   science-integration pass does not make unilaterally (see
   `SKIN_HEALTH_WEIGHTS`' own assertion comment). Revisit after golden-set
   calibration — and change the WEIGHTS table when you do, not this
   sentence. Omitted (as every existing caller/test does), the returned
   payload is byte-identical to before this extension.
"""

from __future__ import annotations

from typing import Any

from ai3dskin.analysis.acne import ACNE_SEVERITY_BAND
from ai3dskin.analysis.pigment import PIGMENT_BANDS
from ai3dskin.analysis.pores import PORE_SEVERITY_BAND
from ai3dskin.analysis.uvmetrics import PORPHYRIN_SEVERITY_BAND, UV_SPOT_SEVERITY_BAND
from ai3dskin.analysis.wrinkles import WRINKLE_LINE_DEPTH_BAND, WRINKLE_LINE_RESPONSE_BAND

# Version of the analysis payload's METHOD (not of its shape). Bump it — and
# add a line to CHANGELOG.md — whenever a change makes a re-run of the same
# scan produce different numbers, so results of two versions are never
# compared as if they were the same measurement.
#
# 1: first public release. Zones are fitted geometrically (brows and lips
# from the parser, eyes from the template's eyelid rings through each view's
# UV field), so they do not depend on the parser finding open eyes or an
# open mouth. Brown spots follow the face's own noise floor; red areas are
# read at 2 mm and banded at absolute levels (the `red` scalar's anchors);
# the wrinkle concern score is the line layer's burden; lesion totals on
# mixed units keep the count and withhold the areas. Red areas, brown spots
# and UV spots are detected once over the whole covered face and then
# ATTRIBUTED to zones (`lesions.attribute_to_zones`: a finding belongs to the
# zone holding most of its area, else the nearest zone) — zones never cut a
# finding, border findings are not clipped or split, gap findings are found.
ANALYSIS_VERSION = 1

# The 5 concerns `assemble_payload`'s scalar-raw banding path
# (`_concern_block`/`to_severity`) understands — unchanged since v1. Kept
# as its own name so growing `CONCERNS` below can never change which
# concerns actually flow through that path (see this module's provenance
# extension and `analysis/concerns.py`'s matching `LEGACY_CONCERNS`).
LEGACY_CONCERNS: tuple[str, ...] = ("red", "brown", "texture", "pores", "wrinkles")

# The 4 new concerns (pigment, UV spots, porphyrin, acne) — never routed
# through `_concern_block`; their own modules already band their own
# severity (see `BANDS`/`recalibrate_band` below for why that is still
# genuinely re-calibratable from here).
NEW_CONCERNS: tuple[str, ...] = ("pigment", "uv_spots", "porphyrin", "acne")

# CONCERNS grows from 5 -> 9. Order matches the concern definition's own
# naming table; must stay equal to `analysis.concerns.CONCERNS` — see
# `tests/test_concerns.py::test_bands_cover_every_concern`.
CONCERNS: tuple[str, ...] = LEGACY_CONCERNS + NEW_CONCERNS

# ── severity bands ──────────────────────────────────────────────────────
# Each concern's band is a piecewise-linear ramp: raw metric value -> display
# severity 1.0 (very mild) .. 5.0 (very severe). Anchors are named per-concern
# so the calibration target is legible without cross-referencing the table.
# red/brown/texture were calibrated so small patches cut from real captures
# land in the ~2.0-3.5 mid-range; those patches are NOT distributed with this
# release (they are real skin), so the calibration cannot be re-run from this
# repository. pores/wrinkles were never calibrated that way —
# their anchors are order-of-magnitude estimates from synthetic + informal
# real-crop probes, expected to move once golden-set data exists.

RED_RAW_MILD = 0.40
RED_RAW_MODERATE = 0.55
RED_RAW_NOTABLE = 0.72
RED_RAW_SEVERE = 0.86
RED_RAW_MAX = 1.00

BROWN_RAW_MILD = 0.25
BROWN_RAW_MODERATE = 0.40
BROWN_RAW_NOTABLE = 0.57
BROWN_RAW_SEVERE = 0.72
BROWN_RAW_MAX = 0.87

TEXTURE_RAW_MILD = 10.0
TEXTURE_RAW_MODERATE = 25.0
TEXTURE_RAW_NOTABLE = 50.0
TEXTURE_RAW_SEVERE = 75.0
TEXTURE_RAW_MAX = 100.0

PORES_RAW_MILD = 5.0
PORES_RAW_MODERATE = 15.0
PORES_RAW_NOTABLE = 30.0
PORES_RAW_SEVERE = 50.0
PORES_RAW_MAX = 70.0

# wrinkles: the raw is `wrinkles.zone_burden`'s `burden` in [0, 1] — the
# lined fraction of the zone times the lines' own (length-weighted)
# severity, from the line layer the viewer draws. A straight ramp, so the
# concern score is `1 + extent * (mean_line_severity - 1)`: no lines -> 1.0;
# a zone lined through by lines of severity s -> s. Previously this
# raw was `concerns.compute_zone_metrics`' top-decile ridge response (band
# 2/6/12/20/30), which read 25-36 on every zone of six real faces aged
# 20-35 — "severe" for everyone, with one to five lines traced. The stage
# no longer feeds that statistic to this band; see `wrinkles.zone_burden`.
WRINKLES_RAW_MILD = 0.0
WRINKLES_RAW_MODERATE = 0.25
WRINKLES_RAW_NOTABLE = 0.50
WRINKLES_RAW_SEVERE = 0.75
WRINKLES_RAW_MAX = 1.0

# {concern: [(raw_threshold, severity), ...]} — strictly increasing on both
# columns; raw <= first threshold clamps to the first severity (1.0), raw >=
# last threshold clamps to the last (5.0).
BANDS: dict[str, list[tuple[float, float]]] = {
    "red": [(RED_RAW_MILD, 1.0), (RED_RAW_MODERATE, 2.0), (RED_RAW_NOTABLE, 3.0),
            (RED_RAW_SEVERE, 4.0), (RED_RAW_MAX, 5.0)],
    "brown": [(BROWN_RAW_MILD, 1.0), (BROWN_RAW_MODERATE, 2.0), (BROWN_RAW_NOTABLE, 3.0),
              (BROWN_RAW_SEVERE, 4.0), (BROWN_RAW_MAX, 5.0)],
    "texture": [(TEXTURE_RAW_MILD, 1.0), (TEXTURE_RAW_MODERATE, 2.0), (TEXTURE_RAW_NOTABLE, 3.0),
                (TEXTURE_RAW_SEVERE, 4.0), (TEXTURE_RAW_MAX, 5.0)],
    "pores": [(PORES_RAW_MILD, 1.0), (PORES_RAW_MODERATE, 2.0), (PORES_RAW_NOTABLE, 3.0),
              (PORES_RAW_SEVERE, 4.0), (PORES_RAW_MAX, 5.0)],
    "wrinkles": [(WRINKLES_RAW_MILD, 1.0), (WRINKLES_RAW_MODERATE, 2.0),
                 (WRINKLES_RAW_NOTABLE, 3.0), (WRINKLES_RAW_SEVERE, 4.0),
                 (WRINKLES_RAW_MAX, 5.0)],
}

# The 4 new concerns' bands, folded in BY REFERENCE (not copied) —
# see this module's own provenance-extension docstring for why that is exactly the
# point (`recalibrate_band` below relies on it). Each is already
# `bands_provisional: true` at its own concern module (no golden set yet);
# `BANDS_PROVISIONAL` a few lines down is the single place that fact is
# recorded for API/UI consumption, derived from `NEW_CONCERNS`, never
# hand-listed a second time.
BANDS["pigment"] = PIGMENT_BANDS
BANDS["uv_spots"] = UV_SPOT_SEVERITY_BAND
BANDS["porphyrin"] = PORPHYRIN_SEVERITY_BAND
BANDS["acne"] = ACNE_SEVERITY_BAND

# The richer per-lesion / per-line band tables that `analysis.pores` and
# `analysis.wrinkles` score against TODAY, registered here under their own
# keys so `recalibrate_band` can actually reach them. Without this, a
# golden-set calibration of "pores" would retarget `BANDS["pores"]` — the
# LEGACY scalar band, the only one `assemble_payload` reads — and change
# nothing at all in `analysis.pores.compute_pore_metrics`, which reads its
# own `PORE_SEVERITY_BAND` object. That is a calibration that appears to
# succeed and silently does nothing, which is worse than one that fails.
# Same by-reference mechanism as the four above (`recalibrate_band`
# mutates the list in place, so the owning module's next call sees it).
# NOT members of `CONCERNS`: these are alternative scoring paths for two
# concerns already in the vocabulary, never new concerns of their own.
BANDS["pores_lesion"] = PORE_SEVERITY_BAND
BANDS["wrinkles_line_depth"] = WRINKLE_LINE_DEPTH_BAND
BANDS["wrinkles_line_response"] = WRINKLE_LINE_RESPONSE_BAND

for _concern, _band in BANDS.items():
    _thresholds = [t for t, _ in _band]
    _severities = [s for _, s in _band]
    assert _thresholds == sorted(_thresholds) and len(set(_thresholds)) == len(_thresholds), \
        f"BANDS[{_concern!r}] thresholds must be strictly increasing"
    assert _severities == sorted(_severities), \
        f"BANDS[{_concern!r}] severities must be non-decreasing"

# Project ground rule: "provisional severity bands ... must be labelled as
# such in API and UI." An EXPLICIT
# table, not derived from `NEW_CONCERNS`: `pores` and `wrinkles` are just
# as uncalibrated as the four new concerns, and this module's own band
# comment above says so ("pores/wrinkles have no committed fixture ...
# their anchors are order-of-magnitude estimates ... expected to move once
# golden-set data exists"). Deriving the flag from "is it new?" reported
# `False` for both — so two of the nine scores a clinician reads carried
# the same authority as the three genuinely tuned against committed
# fixture crops, with the ONLY mechanism the UI has to tell them apart
# saying the wrong thing. red/brown/texture are False because they were
# calibrated against real-capture fixture crops (see
# `tests/test_concerns.py::test_fixture_*`); everything else is True until
# a golden set exists.
# The concern definition's "provenance block" — the exact 7-field envelope
# every concern carries, old and new alike. Stated once here because
# `assemble_payload` merges exactly these onto the legacy blocks and nothing
# else (a legacy block's own `zones`/`global` must never be overwritten by a
# provenance dict that happens to carry a key of the same name).
PROVENANCE_FIELDS: tuple[str, ...] = (
    "concern", "available", "source_modes", "units",
    "bands_provisional", "flags", "reason_absent",
)

BANDS_PROVISIONAL: dict[str, bool] = {
    "red": False,
    "brown": False,
    "texture": False,
    "pores": True,
    "wrinkles": True,
    "pigment": True,
    "uv_spots": True,
    "porphyrin": True,
    "acne": True,
}
assert set(BANDS_PROVISIONAL) == set(CONCERNS), \
    "BANDS_PROVISIONAL must name every concern exactly once"
assert all(BANDS_PROVISIONAL[c] for c in NEW_CONCERNS), \
    "every NEW concern's bands are provisional by definition (no golden set)"


def recalibrate_band(concern: str, band: list[tuple[float, float]]) -> None:
    """The golden-set calibration hook: retarget a PROVISIONAL
    concern's severity bands without touching any call site. Mutates
    `BANDS[concern]` IN PLACE (`[:] = ...`, never a rebind) — for the 4 new
    concerns, `BANDS[concern]` IS the exact same list object that
    concern's own module-level severity function already reads by name on
    every call (`pigment.PIGMENT_BANDS`, `uvmetrics.UV_SPOT_SEVERITY_BAND`
    / `PORPHYRIN_SEVERITY_BAND`, `acne.ACNE_SEVERITY_BAND` — imported by
    reference above, not copied), so recalibrating here retargets that
    module's own `compute_*` entry point on its very next call: zero edits
    to that module, zero changes to `analysis.concerns`'s integration
    code, zero changes to any caller. For the 5 legacy concerns this
    equally retargets `to_severity` / `assemble_payload`, which already
    read `BANDS` by name on every call — the same mechanism, uniformly.

    Note the non-concern keys (`pores_lesion`, `wrinkles_line_depth`,
    `wrinkles_line_response`): `BANDS["pores"]`/`BANDS["wrinkles"]` are the
    LEGACY scalar zone-mean bands `assemble_payload` reads, while
    `analysis.pores`/`analysis.wrinkles` score their per-lesion/per-line
    findings against separate tables. Calibrating one does not calibrate
    the other, so both are reachable by name rather than one silently
    standing in for the other.

    Validated the same way this module's own module-load assertions
    validate every band (strictly increasing thresholds, non-decreasing
    severities) — a bad calibration fails loudly at the call site that
    supplies it, never silently inside some later concern computation.
    """
    if concern not in BANDS:
        raise KeyError(f"unknown concern {concern!r}; must be one of {sorted(BANDS)}")
    band = [(float(t), float(s)) for t, s in band]
    thresholds = [t for t, _ in band]
    severities = [s for _, s in band]
    if not (thresholds == sorted(thresholds) and len(set(thresholds)) == len(thresholds)):
        raise ValueError(f"recalibrate_band({concern!r}): thresholds must be strictly increasing")
    if severities != sorted(severities):
        raise ValueError(f"recalibrate_band({concern!r}): severities must be non-decreasing")
    BANDS[concern][:] = band


def to_severity(concern: str, raw: float) -> float:
    """Piecewise-linear raw -> severity, clamped to [1.0, 5.0], 1 decimal."""
    band = BANDS[concern]
    if raw <= band[0][0]:
        sev = band[0][1]
    elif raw >= band[-1][0]:
        sev = band[-1][1]
    else:
        sev = band[-1][1]
        for (t0, s0), (t1, s1) in zip(band, band[1:]):
            if t0 <= raw <= t1:
                frac = (raw - t0) / (t1 - t0)
                sev = s0 + frac * (s1 - s0)
                break
    return round(float(sev), 1)


# ── composite indices ───────────────────────────────────────────────────

SKIN_HEALTH_WEIGHTS: dict[str, float] = {
    "red": 0.20, "brown": 0.20, "texture": 0.20, "pores": 0.15, "wrinkles": 0.25,
}
assert abs(sum(SKIN_HEALTH_WEIGHTS.values()) - 1.0) < 1e-9
# `<=`, not `==`: intentionally scoped to a SUBSET of `CONCERNS` now that
# the latter has grown to 9. `skin_health` folding the 4 new,
# not-yet-golden-set-calibrated concerns into a user-facing composite
# score is a product/clinical weighting decision this science-integration
# pass does not make unilaterally (see `analysis/concerns.py`'s provenance
# notes) — `present` below only ever looks at keys THIS dict names, so
# leaving it at the 5 legacy concerns means `skin_health` keeps computing
# exactly as it always has, unaffected by `CONCERNS` growing.
assert set(SKIN_HEALTH_WEIGHTS) <= set(CONCERNS)

def skin_health(globals_: dict[str, float]) -> int | None:
    """100 − 100 × Σ w_c·((global_c − 1)/4), weights renormalized over the
    concerns that actually have a global (i.e. concerns with < 3 ok zones
    contribute nothing rather than dragging the index toward a fabricated
    number). `globals_` maps concern -> its severity global (1.0–5.0);
    concerns absent or mapped to None are excluded before renormalization.

    Returns **None** when nothing was scorable. There is no honest index for
    a capture we could not measure: a default of 100 would mean "perfect
    skin", and it would be shown to the person scanned in every report a
    consumer renders. Absence is the only truthful answer, and every
    consumer already has an insufficient-data state to render.
    """
    present = {c: w for c, w in SKIN_HEALTH_WEIGHTS.items()
               if globals_.get(c) is not None}
    if not present:
        return None
    weight_sum = sum(present.values())
    penalty = sum((w / weight_sum) * ((globals_[c] - 1.0) / 4.0) for c, w in present.items())
    health = 100.0 - 100.0 * penalty
    return int(round(min(100.0, max(0.0, health))))


METHOD_NOTE_TEMPLATE = (
    "Scores from analysis_version={version}, zones_version={zones_version} "
    "(geometric zone fit: brows and lips from the parser, eyes from the "
    "template's eyelid rings through each pose's UV field). "
    "Skin-age estimation ships after golden-set calibration."
)


def method_note(zones_version: int) -> str:
    return METHOD_NOTE_TEMPLATE.format(version=ANALYSIS_VERSION, zones_version=zones_version)


# ── payload assembly ────────────────────────────────────────────────────

COVERAGE_OK_THRESHOLD = 0.6   # status "ok" requires coverage >= 0.6
MIN_OK_ZONES_FOR_GLOBAL = 3   # concern global needs >= 3 ok zones
DEFAULT_ZONE_STATUS = "not_scored"   # a zone absent from zone_fits was never attempted
DEFAULT_ZONE_AREA_WEIGHT = 1.0       # fallback when a zone_fit carries no "area"


def _zone_entry(concern: str, zone_id: str, fit: dict[str, Any] | None,
                 raw_by_zone: dict[str, float]) -> dict[str, Any]:
    if fit is None:
        return {"status": DEFAULT_ZONE_STATUS}

    status = fit.get("status", "insufficient_data")
    coverage = fit.get("coverage")
    raw = raw_by_zone.get(zone_id)

    entry: dict[str, Any] = {"status": status}
    if coverage is not None:
        entry["coverage"] = coverage
    if raw is not None:
        entry["raw"] = raw

    # zone_fit said "ok" but the coverage/raw actually available disagree —
    # never let a score through on borrowed confidence.
    if status == "ok" and (coverage is None or coverage < COVERAGE_OK_THRESHOLD or raw is None):
        entry["status"] = status = "insufficient_data"

    if status == "ok":
        entry["score"] = to_severity(concern, raw)

    return entry


def _concern_block(concern: str, zone_ids: list[str], zone_fits: dict[str, dict[str, Any]],
                    raw_by_zone: dict[str, float]) -> dict[str, Any]:
    zones = {zid: _zone_entry(concern, zid, zone_fits.get(zid), raw_by_zone) for zid in zone_ids}

    ok_ids = [zid for zid, z in zones.items() if z.get("status") == "ok" and "score" in z]
    block: dict[str, Any] = {"zones": zones}
    if len(ok_ids) >= MIN_OK_ZONES_FOR_GLOBAL:
        weights = [zone_fits.get(zid, {}).get("area", DEFAULT_ZONE_AREA_WEIGHT) for zid in ok_ids]
        scores = [zones[zid]["score"] for zid in ok_ids]
        total_w = sum(weights) or float(len(ok_ids))
        block["global"] = round(
            sum(w * s for w, s in zip(weights, scores)) / total_w, 1
        )
    return block



def _extra_global_severity(block: dict[str, Any]) -> float | None:
    """A new concern's own `global` value, normalised to the flat
    1.0-5.0 float `skin_health`'s weighted average expects. Handles both
    shapes already shipping in this tree: a plain float (pigment,
    uv_spots, porphyrin) and a nested dict carrying its own `severity` key
    (acne's `global` is `{active_total, post_total, comedone_total,
    unknown_total, severity}` — a multi-part breakdown, not a bare score —
    see `analysis.acne.compute_acne`'s own docstring). Anything else
    (missing, `None`, an unrecognised shape) is simply excluded from the
    composite, never coerced into a number."""
    g = block.get("global")
    if isinstance(g, (int, float)):
        return float(g)
    if isinstance(g, dict):
        sev = g.get("severity")
        if isinstance(sev, (int, float)):
            return float(sev)
    return None


def _indices(globals_: dict[str, float], zones_version) -> dict:
    """`skin_health` is OMITTED (not null, not 0, not 100) when nothing was
    scorable — same doctrine as a zone with no score key. The method note
    always ships so the surface can explain itself."""
    out: dict = {"method_note": method_note(zones_version)}
    health = skin_health(globals_)
    if health is not None:
        out["skin_health"] = health
    return out

def assemble_payload(zone_fits: dict[str, dict[str, Any]],
                      metrics: dict[str, dict[str, float]],
                      overlays_uris: dict[str, dict[str, Any]],
                      zone_manifest: dict[str, Any],
                      source: dict[str, Any],
                      *,
                      extra_concerns: dict[str, dict[str, Any]] | None = None,
                      legacy_provenance: dict[str, dict[str, Any]] | None = None,
                      ) -> dict[str, Any]:
    """Build the full analysis payload matching the consumer-facing
    analysis contract exactly — see module docstring for the two shape
    decisions stated there.

    `extra_concerns` (provenance extension, keyword-only, default `None`): pre-built
    provenance-shaped blocks for the 4 new concerns — typically
    `analysis.concerns.compute_new_concern_payloads`'s own output, already
    merged across poses by the caller — merged into `concerns` VERBATIM
    (never re-banded, never coverage-gated the way the 5 legacy concerns
    are: those modules already gate their own zone coverage internally).
    Each block's `global` (a float, or acne's nested `{..., "severity":
    ...}`) is read via `_extra_global_severity` and collected into the
    composite's input dict, but does NOT move `skin_health` — that index
    weights the 5 legacy concerns only, on purpose (module docstring's
    provenance extension, item 3). Omitted, `assemble_payload`'s
    output is byte-identical to every version of this function before this
    extension — every existing caller (`analysis/stage.py`, this module's
    own test suite) calls it positionally with no `extra_concerns`, so
    none of them exercises this path at all.

    `legacy_provenance` (keyword-only, default `None`): the same 7-field
    envelope (`PROVENANCE_FIELDS`) for the 5 LEGACY concerns — typically
    `analysis.concerns.legacy_provenance_blocks`'s output, already merged
    across poses by the caller. Only those 7 keys are copied onto each
    legacy block, never the whole dict: `_legacy_provenance` also carries a
    `raw_by_zone` convenience key, and the block's own `zones`/`global`
    must not be reachable from the provenance side at all. Without it a
    legacy block ships as `{zones, global}` with no `available` key, and
    every consumer downstream has to GUESS whether the concern was measured
    — the exact ambiguity the provenance block exists to remove.

    `zone_fits`: {zone_id -> {"status": str, "coverage": float, "area":
    float (optional, photo-space pixel count used as the area weight for
    the concern global — falls back to equal weighting across ok-zones when
    absent)}} — one entry per zone the zone-fitting stage attempted; a zone
    absent from this dict is treated as never-attempted (`not_scored`,
    matching the neck zone's own default).
    `metrics`: `concerns.compute_zone_metrics`'s output, already merged
    across all primary-pose calls the caller made (one zone's raw only ever
    comes from its own primary pose per the per-pose pose→zone map —
    merging that is the caller's job, not this function's).
    `overlays_uris`: {concern -> {"uri": str, "space": "uv"|"photo"}},
    already-resolved storage URIs — passed through verbatim.
    `zone_manifest`: `texturing.zones.zone_manifest()`'s return value,
    verbatim — supplies both the zone id list iterated here and the
    `zone_geometry` payload block.
    `source`: `{"engine", "texture_version", "poses_used"}` — passed
    through verbatim.
    """
    zone_ids = [z["id"] for z in zone_manifest["zones"]]

    concerns: dict[str, Any] = {}
    globals_: dict[str, float] = {}
    # `LEGACY_CONCERNS`, not the (now 9-concern) `CONCERNS` — see this
    # module's provenance extension: the 4 new concerns do not have a scalar `raw`
    # per zone for `_concern_block` to band, and routing them through it
    # would misreport a genuinely-measured concern as `insufficient_data`
    # for every zone.
    for concern in LEGACY_CONCERNS:
        block = _concern_block(concern, zone_ids, zone_fits, metrics.get(concern, {}))
        prov = (legacy_provenance or {}).get(concern)
        if prov:
            block.update({k: prov[k] for k in PROVENANCE_FIELDS if k in prov})
        concerns[concern] = block
        if "global" in block:
            globals_[concern] = block["global"]

    for concern, block in (extra_concerns or {}).items():
        concerns[concern] = block
        g = _extra_global_severity(block)
        if g is not None:
            globals_[concern] = g

    zones_version = zone_manifest.get("version")

    return {
        "analysis_version": ANALYSIS_VERSION,
        "zones_version": zones_version,
        "status": "completed",
        "concerns": concerns,
        "indices": _indices(globals_, zones_version),
        "measurements": None,   # filled in by the stage (analysis.measure)
        "overlays": overlays_uris or {},
        "zone_geometry": zone_manifest,
        "source": source,
    }
