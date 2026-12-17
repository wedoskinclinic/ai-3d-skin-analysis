# SPDX-License-Identifier: Apache-2.0
"""analysis.redness — `red_areas`, the discrete finding layer for erythema.

Sits beside the existing SCALAR `red` concern the way `brown_spots` sits
beside `brown`: `concerns.compute_zone_metrics` already averages a red index
per zone and `severity.BANDS["red"]` bands it into one of the calibrated
radar scores. That answers "how red is this face". This module answers the
different question a clinician asks next — "how much of it, and how badly" —
by partitioning the same field into three severity bands and reporting the
area sitting in each.

Why bands and not blobs
-----------------------
`brown_spots` detects OBJECTS: a freckle is a thing, it gets one record, and
its grade comes from its own peak. Erythema has no objects. There is no "a
redness" to count, only a field that is more or less inflamed from place to
place, so the meaningful quantity is AREA AT EACH LEVEL.

This is not a stylistic preference — the object treatment was tried on a real
red atlas and fails structurally. Thresholding once at the faintest level
merges the whole cheek into one connected component, whose peak is high, so
~34% of the face came back as a handful of "severe" regions averaging 111mm^2
each while mild and moderate held under 3% between them. `lesions.
detect_banded_regions` carries the full note; this module is its caller.

The banded shape also reproduces what the capture devices print, which is a
useful check that the model is the right one: the mild band is the broad
outer halo (few, large regions), severe is the hot cores (many, small),
moderate in between.

Absolute, not relative
----------------------
The field is read at a clinical scale (2mm) and banded at ABSOLUTE index
levels — the same anchors `severity.BANDS["red"]` scores the scalar with,
and the levels at which the device's own heat map changes colour. There is
no per-face baseline: one would find "red areas" on every face by
construction, including the clear ones, and that is exactly what the first
version of this layer did (hundreds to thousands of lacy regions per face,
on the noise topology of the pixel-grainy index). The constants block
carries the measurements.

Source and absence
------------------
`red_index_map` prefers the device's own red export (channel `red`) and falls back
to the haemoglobin channel of the CPL unmixing — the identical preference
`concerns._red_intensity_map` already applies for the scalar concern, so the
two red numbers can never disagree about which pixels they read. Both are
device modes, so the rule never to measure a chromophore off natural RGB
holds with no RGB fallback. Absent both => `detect_red_areas` returns None
and the layer is absent, never zeroed (absence propagates).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ai3dskin.analysis import lesions as L
from ai3dskin.analysis.concerns import MODE_CPL, MODE_RED
from ai3dskin.analysis.severity import RED_RAW_MILD, RED_RAW_MODERATE, RED_RAW_NOTABLE
from ai3dskin.texturing import chroma

# ── constants ────────────────────────────────────────────────────────────
#
# Measured on five real device captures (a demo capture plus four real
# faces spanning light to deep skin), against the device's own
# red heat map (channel `red_heat`). Two findings fixed the shape of this layer:
#
# 1. Channel `red_heat` is a pixel-wise jet colormap of the channel `red` index with ONE fixed
#    scale on every face: the colour turns yellow at an index of ~0.42,
#    orange at ~0.54 and red at ~0.73 (per-face medians within ±0.01 of each
#    other). It is an ABSOLUTE display. The two clear faces read blue/green
#    almost everywhere (0.7% / 2.1% of the face yellow-or-hotter); the three
#    flushed faces read 27-40%. That is also what the eye sees in the RGB.
# 2. Channel `red` is pixel-grainy (residual MAD sigma 0.07-0.12 index units at
#    full resolution, on every face). Banding it per pixel put 27-39% of the
#    face above the old mild floor, which is past the 8-connected percolation
#    threshold, so the "mild" band came back as thousands of lacy regions
#    per face (365-1855 after the area gate) — noise topology, not erythema.
#
# The previous design subtracted a 12mm local baseline and banded the EXCESS
# at (0.05, 0.15, 0.30). A per-face baseline manufactures "red areas" on a
# clear face by construction (it always finds the reddest part of whatever
# it is given), and the device it is compared against does no such thing.

RED_AREA_SMOOTH_SIGMA_MM = 2.0
# Clinical scale at which the index is read before banding. Erythema is a
# millimetre-scale phenomenon at its smallest (a papule's flare); the grain
# in the device index is sub-millimetre sensor/texture noise and averages
# out here (white-noise attenuation at 2mm is ~1/90, i.e. below 0.002). At
# 1mm the level sets still fragmented (86-110 regions per face); at 3mm a
# real 4mm patch starts losing its band. 2mm: 17-52 regions per face on the
# relative field during the sweep, and every one landed on skin the channel `red_heat`
# map also coloured.

RED_AREA_BAND_EDGES = (RED_RAW_MILD, RED_RAW_MODERATE, RED_RAW_NOTABLE)
# (mild, moderate, severe) floors on the SMOOTHED INDEX ITSELF, in the red
# index's own [0,1] units — no baseline subtracted. These are the scalar
# `red` concern's own severity anchors (`severity.BANDS["red"]`), so a zone
# the radar calls "moderate" and the "moderate" band drawn over it describe
# the same pixels at the same level; and they sit within 0.02 of where the
# device's heat map turns yellow / orange / red (0.42 / 0.54 / 0.73), so a
# reader holding the device printout beside this overlay sees the same
# regions in the same colours. A uniformly flushed cheek is one large mild
# region here — correct, and the thing a local baseline normalised away.

RED_AREA_MIN_AREA_MM2 = 4.0
# ~2.3mm across. Tied to the smoothing scale: below ~sigma^2 a region is a
# sliver where a level set grazes the threshold, not an area with a band of
# its own. Above the device's own smallest reported tier mean (2.5mm^2) by a
# hair — that tier was a pixel-resolution figure and is not reachable from a
# field read at 2mm.

RED_AREA_SUBTYPES = L.SPOT_GRADES
#: The band vocabulary. Aliases `lesions.SPOT_GRADES` so `red_areas` and
#: `brown_spots` name their severities identically — a reader learns one
#: vocabulary, and the overlay index tables in `stage.py` and the viewer
#: palettes stay pinned against ONE definition.


def red_index_map(mode_images: dict[int, np.ndarray], face_mask: np.ndarray,
                   exclude_mask: np.ndarray | None = None) -> np.ndarray | None:
    """Red index in [0,1], higher = more erythema, zero outside coverage.

    Channel `red` (the device's own red export) inverted to "more red = higher",
    else the haemoglobin channel of `chroma.chromophore_maps`. Same
    preference order as `concerns._red_intensity_map`, deliberately: the
    scalar `red` score and this layer must never end up describing different
    pixels.

    `exclude_mask` matters more here than it does for the scalar. Lips,
    nostril rims and the inner canthus are the reddest things on a face and
    none of them are erythema; feeding them to `chromophore_maps` also lets
    them capture its internal normalization percentiles and skew the map
    face-wide from a local artifact — the same failure `pigment.
    melanin_index_map` documents for brows and lashes.
    """
    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    img = mode_images.get(MODE_RED)
    if img is not None:
        arr = np.asarray(img)
        gray = (arr if arr.ndim == 2 else arr[..., :3].mean(axis=2)).astype(np.float64)
        out = 1.0 - gray / 255.0
        out[~covered] = 0.0
        return out
    cpl = mode_images.get(MODE_CPL)
    if cpl is None:
        return None
    _melanin, red = chroma.chromophore_maps(np.asarray(cpl, dtype=np.uint8), covered)
    return red.astype(np.float64)


def classify_red_areas(red_map: np.ndarray, zone_masks: dict[str, np.ndarray],
                        face_mask: np.ndarray, *,
                        px_per_mm: float | None = None,
                        exclude_mask: np.ndarray | None = None,
                        px_to_uv: Callable[[float, float], tuple[float, float] | None] | None = None,
                        emit_footprints: bool = False,
                        foreign_zone_masks: dict[str, np.ndarray] | None = None,
                        ) -> dict[str, Any]:
    """Banded erythema regions from an ALREADY EXTRACTED red index map — the
    pure, directly-testable core, mirroring `pigment.classify_brown_spots`'s
    shape so the two finding layers stay readable side by side.

    1. `smooth_index` at `RED_AREA_SMOOTH_SIGMA_MM` over `covered` — the
       index read at the scale erythema exists at, with the device's pixel
       grain averaged out. Nothing is subtracted: the field is banded at
       absolute levels (see the constants block for why a per-face baseline
       was wrong).
    2. banding ONCE over the whole of `covered` (`lesions.
       detect_banded_regions`, `RED_AREA_BAND_EDGES`, `RED_AREA_MIN_AREA_MM2`
       applied to the WHOLE region). Zones play no part in finding a region.
    3. each region is then ATTRIBUTED to a zone — see "Zones attribute, they
       never cut" below — and its `subtype` is its band, one of
       `RED_AREA_SUBTYPES`.
    4. per-zone statistics: `count` / `by_class` over the regions attributed
       to the zone; `total_area` / `pct_coverage` from the INTERSECTION of
       every banded texel with the zone, so a zone's red area is the red
       skin inside it whichever region that skin belongs to.

    Zones attribute, they never cut
    -------------------------------
    This used to band each zone separately (`zone_mask & covered`, one
    `detect_banded_regions` call per zone). Zones are axis-aligned
    rectangles in photo space (`texturing.zonefit`), so on a real face the
    overlay came out cut along straight lines — a flushed patch over the
    nose bridge and both cheeks drew as three pieces with straight edges and
    a rim line down each zone border; a sliver of a large region that fell
    inside one zone was dropped for being under the minimum area; skin in
    the gaps between the rectangles (above the glabella band, beside the
    mouth box) was never read at all. See docs/ARCHITECTURE.md ("Zones attribute, they never cut").

    Now: a region's `zone` is the zone holding most of its area. A region
    touching no zone at all (it sits in a gap between the rectangles) goes
    to the NEAREST zone — every red region is reported somewhere, and the
    zone vocabulary stays the closed 12-id set every consumer knows. Ties go
    to the first zone in `zone_masks`, then `foreign_zone_masks`, order.

    `foreign_zone_masks` — the zones OTHER poses report. A scan is analysed
    per pose and each zone is scored by exactly one primary pose
    (`zonefit.primary_pose_map`); the caller passes this pose's own fit of
    the zones it does NOT own. A region whose majority lies in a foreign
    zone is not reported here (its owner pose reports it — whole, from its
    own photograph), but its texels still count toward the owned zones'
    `total_area`. Omitted, every zone is owned and every region reported.

    Zone-level SEVERITY is not computed here and `global` stays None one
    layer up: `red_areas` is a finding layer, not a scored concern. The
    radar's red axis comes from the separate, calibrated `red` scalar, and a
    second uncalibrated gauge for the same clinical question would put a
    weaker claim beside a stronger one.

    Returns `{"lesions", "zone_counts", "red_mask", "units", "source_modes",
    "uv_space"}` (+ `"footprints"` on request: label `i + 1` is
    `lesions[i]`, reported regions only). `red_mask` is every banded texel,
    reported here or by another pose. Never returns None — by the time a
    caller holds a `red_map`, absence is already resolved.
    """
    from scipy import ndimage

    covered = face_mask if exclude_mask is None else (face_mask & ~exclude_mask)
    is_metric = px_per_mm is not None
    units = "mm" if is_metric else "relative"
    eff_px_per_mm, _ = L._effective_px_per_mm(face_mask, px_per_mm)
    # The index read at clinical scale, and banded as-is: absolute levels,
    # the scalar concern's own anchors, no per-face baseline. `covered` is
    # the smoothing support too, so an excluded brow or lip cannot bleed red
    # into the skin beside it.
    foreground = smooth_index(red_map, covered, RED_AREA_SMOOTH_SIGMA_MM * eff_px_per_mm)
    default_px_to_uv = _default_px_to_uv(red_map.shape)
    px_to_uv_fn = px_to_uv or default_px_to_uv
    mapping_injected = px_to_uv is not None

    # ONE pass over the whole covered face — see "Zones attribute, they
    # never cut" above.
    records, _units, all_fp = L.detect_banded_regions(
        foreground, covered, px_per_mm=px_per_mm,
        band_edges=RED_AREA_BAND_EDGES,
        min_area_mm2=RED_AREA_MIN_AREA_MM2,
        scale_mask=covered,
    )
    n = len(records)
    owned_ids = list(zone_masks)
    # Majority zone, else nearest; foreign = another pose's to report.
    region_zone = L.attribute_to_zones(all_fp, [r[4] for r in records],
                                       zone_masks, foreign_zone_masks)

    owned = set(owned_ids)
    boxes = ndimage.find_objects(all_fp, max_label=n) if n else []
    lesions: list[L.Lesion] = []
    footprints = np.zeros(red_map.shape[:2], dtype=np.int32)
    zone_counts: dict[str, dict[str, Any]] = {}
    for i, (label, grade, area, mean_v, centroid) in enumerate(records):
        zid = region_zone[i]
        if zid is None or zid not in owned:
            continue                      # another pose reports it, whole
        box = boxes[i]
        if box is None:
            continue
        crop = all_fp[box] == label
        footprints[box][crop] = len(lesions) + 1
        centroid_uv, uv_space = _region_uv(crop, box, centroid, covered, px_to_uv_fn,
                                           default_px_to_uv, mapping_injected)
        lesions.append(L.Lesion(
            id=L.lesion_id("red_area", zid, centroid_uv),
            kind="red_area", subtype=grade, zone=zid, centroid_uv=centroid_uv,
            area=area, diameter=2.0 * float(np.sqrt(max(area, 0.0) / np.pi)),
            elevation=None,
            # The region's mean smoothed index — the same quantity its band
            # was cut from, so a reader who disagrees with a band edge can
            # see exactly what it was applied to.
            intensity=float(np.clip(mean_v, 0.0, 1.0)),
            confidence=_band_confidence(grade, mean_v),
            uv_space=uv_space,
        ))
        zc = zone_counts.setdefault(zid, {"count": 0, "total_area": 0.0, "by_class": {}})
        zc["count"] += 1
        zc["by_class"][grade] = zc["by_class"].get(grade, 0) + 1

    banded = all_fp > 0
    px2_per_unit = (eff_px_per_mm ** 2) if is_metric else 1.0
    for zid in owned_ids:
        zone_cov = np.asarray(zone_masks[zid], bool) & covered
        red_px = int((banded & zone_cov).sum())
        if red_px == 0 and zid not in zone_counts:
            continue                      # no red skin here: no entry, as before
        stats = zone_counts.setdefault(zid, {"count": 0, "total_area": 0.0, "by_class": {}})
        stats["total_area"] = red_px / px2_per_unit
        zone_px = int(zone_cov.sum())
        zone_area_units = zone_px / px2_per_unit
        stats["pct_coverage"] = (100.0 * stats["total_area"] / zone_area_units
                                  if zone_area_units > 0 else 0.0)
        # The DENOMINATOR, not just the ratio — a face-level area share is an
        # area-weighted mean of the zone ratios, and a reader given only
        # `pct_coverage` cannot recombine them without zone areas it does not
        # have. Same contract `pigment.classify_brown_spots` emits.
        stats["zone_area"] = zone_area_units

    result = {
        "lesions": lesions,
        "zone_counts": zone_counts,
        # Every banded texel, for the same double-counting reason
        # `brown_spots` emits `spot_mask`: these texels are reported as a
        # discrete finding (here or by the pose that owns their zone) and
        # must not ALSO inflate something that describes everything but them.
        "red_mask": banded,
        "units": units,
        "source_modes": [MODE_RED, MODE_CPL],
        "uv_space": L.block_uv_space(mapping_injected, lesions),
    }
    if emit_footprints:
        result["footprints"] = footprints
    return result


def _region_uv(crop: np.ndarray, box: tuple[slice, slice], centroid: tuple[float, float],
               covered: np.ndarray,
               px_to_uv: Callable[[float, float], tuple[float, float] | None],
               default_px_to_uv: Callable[[float, float], tuple[float, float]],
               mapping_injected: bool) -> tuple[tuple[float, float], str]:
    """(centroid_uv, uv_space) for one region.

    The centroid, as always — unless it is not on covered skin. A whole-face
    region can be a crescent (a flush along the jaw, around a nostril) whose
    centroid lies outside the face or in an excluded part, where the pose's
    UV field has no answer and the viewer would have no surface to put the
    region's sprite on. Then the region texel nearest the centroid stands in.
    A centroid in the hole of a ring (a mild halo around its own moderate
    core) is on skin and is kept: that is where the region is centred. If
    the real mapping still has no answer, the honest photo-frame
    approximation is used and the record says so (`uv_space`), exactly like
    `uvmetrics` does per spot."""
    cx, cy = centroid
    h, w = covered.shape[:2]
    ri, ci = int(round(cy)), int(round(cx))
    on_skin = 0 <= ri < h and 0 <= ci < w and bool(covered[ri, ci])
    uv = px_to_uv(float(cx), float(cy)) if on_skin else None
    if uv is not None:
        return (float(uv[0]), float(uv[1])), (L.UV_SPACE_ATLAS if mapping_injected
                                              else L.UV_SPACE_PHOTO_FRAME_APPROX)
    y0, x0 = box[0].start, box[1].start
    ys, xs = np.nonzero(crop)
    j = int(np.argmin((ys - (cy - y0)) ** 2 + (xs - (cx - x0)) ** 2))
    ax, ay = float(xs[j] + x0), float(ys[j] + y0)
    uv = px_to_uv(ax, ay)
    if uv is None:
        return default_px_to_uv(ax, ay), L.UV_SPACE_PHOTO_FRAME_APPROX
    return (float(uv[0]), float(uv[1])), (L.UV_SPACE_ATLAS if mapping_injected
                                          else L.UV_SPACE_PHOTO_FRAME_APPROX)


#: The masked-Gaussian read of the index — `lesions.smooth_field`, re-exported
#: under the name this module's callers and tests use.
smooth_index = L.smooth_field


def _band_confidence(grade: str, mean_v: float) -> float:
    """How far into its own band a region's mean sits: 0.0 at the edge it
    just cleared, 1.0 at the next edge up. `severe` is open-ended and
    saturates a full index unit above its own floor.

    Same reasoning as `pigment._grade_confidence`: the only thing that makes
    a THRESHOLDED classification uncertain is proximity to its own boundary.
    """
    e0, e1, e2 = RED_AREA_BAND_EDGES
    if grade == L.SPOT_GRADES[2]:
        lo, hi = e2, e2 + 1.0
    elif grade == L.SPOT_GRADES[1]:
        lo, hi = e1, e2
    else:
        lo, hi = e0, e1
    return float(np.clip((mean_v - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def _default_px_to_uv(shape: tuple[int, int]) -> Callable[[float, float], tuple[float, float]]:
    """Photo-frame-normalized (u, v) — `u = x/(W-1)`, `v = 1 - y/(H-1)`.

    Byte-identical to `pigment._default_px_to_uv`, including the v-flip that
    matches the engine's own "UV v=0 is atlas bottom" convention (which
    `stage._scatter_labels_to_atlas` inverts as `row = (1 - v) * (size - 1)`,
    and which the viewer flips again for glTF). Not
    imported from `pigment` because that name is private to that module,
    matching this codebase's own precedent for re-deriving a private helper
    rather than reaching across a module boundary.

    An HONEST APPROXIMATION, not a real mapping: correct when detection runs
    in atlas space (the frame IS the atlas), a documented placeholder when it
    runs per-pose in photo space. `stage._pixel_to_uv_for_pose` supplies the
    real one wherever it exists.
    """
    h, w = shape[:2]

    def _fn(x: float, y: float) -> tuple[float, float]:
        u = x / max(w - 1, 1)
        v = 1.0 - y / max(h - 1, 1)
        return float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))

    return _fn


def detect_red_areas(mode_images: dict[int, np.ndarray], zone_masks: dict[str, np.ndarray],
                      face_mask: np.ndarray, *,
                      px_per_mm: float | None = None,
                      exclude_mask: np.ndarray | None = None,
                      px_to_uv: Callable[[float, float], tuple[float, float]] | None = None,
                      emit_footprints: bool = False,
                      foreign_zone_masks: dict[str, np.ndarray] | None = None,
                      device_score: float | None = None) -> dict[str, Any] | None:
    """`classify_red_areas`, sourced from `mode_images` — mirrors
    `concerns.compute_zone_metrics`'s calling convention. Returns **None**
    when neither the red export nor CPL is present (absence propagates);
    `device_score`/`device_scale` pass through as elsewhere."""
    red = red_index_map(mode_images, face_mask, exclude_mask)
    if red is None:
        return None
    result = classify_red_areas(
        red, zone_masks, face_mask, px_per_mm=px_per_mm, exclude_mask=exclude_mask,
        px_to_uv=px_to_uv, emit_footprints=emit_footprints,
        foreign_zone_masks=foreign_zone_masks,
    )
    if device_score is not None:
        result["device_score"] = device_score
        result["device_scale"] = "0-100-higher-better"
    return result
