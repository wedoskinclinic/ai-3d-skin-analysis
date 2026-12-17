# SPDX-License-Identifier: Apache-2.0
"""Zone fitting v1 — parser-channel geometric zoning.

The reconstruction environment ships no MediaPipe and this module adds no
dependency for it, so it derives the same 12-zone vocabulary
(`texturing.zones.ZONES`) PURELY from what every run already has per view:
the facer face mask plus the 7 persisted part-probability channels
`{rb, lb, re, le, imouth, llip, ulip}` (see `ai3dskin.recon.parts.PART_CHANNELS`).
Everything here is axis-aligned rectangle/band geometry on top of channel
centroids and bounding boxes — no MediaPipe, no torch, numpy only.

Coverage semantics (the one thing that makes the metric mean anything):
for every zone we build an "expected" region from PURE GEOMETRY (a
rectangle or per-column band derived from centroids/bboxes/face bbox —
never from the actual face mask silhouette itself). `ZoneFit.mask` is that
expected region intersected with the REAL face mask; `coverage` is
`mask.sum() / expected.sum()`. Because "expected" never depends on the
true mask, an occluded or truncated face genuinely drags coverage down
instead of trivially reading 1.0 (which is what you'd get if "expected"
were itself computed by intersecting with the real mask, as some zone
formulas read at a literal glance — e.g. "face ∧ above brow
line" is the ZONE, not the coverage denominator).

Subject-left/right convention (documented explicitly because it is easy to
get backwards): a blob's side is decided by comparing ITS OWN centroid x to
the FACE centroid x — smaller x than face centroid => subject-RIGHT,
larger => subject-LEFT. This is the same "as-faced" convention
`texturing/zones.py`'s MINI_FACE already commits to (its docstring: "the
subject's own right side appears on the viewer's left ... periorbital_
right/cheek_right/jaw_right sit at the SMALLER x values") — picked here
specifically so the two zone-geometry routes ("two routes, one
vocabulary", per zones.py's module docstring) never need a translation
table between them. Deciding sidedness against the FACE centroid (not
against the other eye's centroid) is deliberate: it degrades gracefully
when only one of a bilateral pair's channels is present — see the
per-zone channel-dependency table below.

Channel-dependency table (which channels a zone's OWN geometric formula
consumes — losing one degrades exactly the zones that read it, never
others):
    forehead, glabella                    -> rb, lb
    periorbital_left, periorbital_right   -> re and/or le (independently
                                              per side, via the face-centroid
                                              convention above)
    nose, cheek_left, cheek_right         -> re, le (eye line + the nose
                                              corridor's inner x-gap)
    perioral, chin, jaw_left, jaw_right   -> llip, ulip (the mouth box, and
                                              chin/jaw need its bottom/top
                                              edges); imouth only ADDS to
                                              the box when present
    neck                                  -> none persisted (v1: never
                                              scored, see zones.py)
A zone is "insufficient_data" whenever any channel in its row is missing
or empty (thresholds to zero pixels), OR its coverage falls below
`COVERAGE_OK_THRESHOLD` — whichever fires first. `imouth` is deliberately
NOT in any row: it is the parser's INNER-mouth class, and the capture
protocol closes the mouth, so on every real scan measured (6 scans, 18
poses) it thresholds to zero pixels — requiring it made
perioral/chin/jaw "insufficient_data" on every face ever analysed while the
lips that actually bound the box were found on all of them. When every channel in a
zone's row is missing, the geometry still gets built from documented
fallback proportions (below) so the run degrades honestly instead of
crashing; the fallbacks are never precise, but the zone is already flagged
insufficient_data so precision doesn't matter there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ai3dskin.texturing.zones import ZONES

PartName = Literal["rb", "lb", "re", "le", "imouth", "llip", "ulip"]
PART_KEYS: tuple[PartName, ...] = ("rb", "lb", "re", "le", "imouth", "llip", "ulip")

ZoneStatus = Literal["ok", "insufficient_data", "not_scored"]
Pose = Literal["front", "left", "right"]

# -- tuning points -----------------------------------------------------------
COVERAGE_OK_THRESHOLD = 0.6          # coverage >= 0.6 -> "ok"
MOUTH_BOX_DILATE_FRAC = 0.15         # mouth box "dilated 15% each side"
EYE_BBOX_DILATE_FRAC = 0.60          # eye bbox "dilated 60%" (each-side, mouth-box style)
EYE_MASK_DILATE_FRAC = 0.10          # eye mask "dilated 10%" (of its own bbox diagonal)
GLABELLA_BAND_FRAC = 0.10            # brow line +/- 10% face height
JAW_BAND_FRAC = 0.25                 # lowest 25% of the face mask

# Fallback proportions — used ONLY when every channel a construction needs is
# missing, so the geometry stays well-formed rather than degenerate. The
# zone is already forced to "insufficient_data" via the channel-dependency
# rule in those cases, so these do not need to be anatomically precise.
_BROW_FALLBACK_Y_FRAC = 0.30
_EYE_FALLBACK_Y_FRAC = 0.40
_NOSE_FALLBACK_HALF_W_FRAC = 0.08
_GLABELLA_FALLBACK_HALF_W_FRAC = 0.05
_MOUTH_FALLBACK_W_FRAC = 0.35
_MOUTH_FALLBACK_H_FRAC = 0.14
_MOUTH_FALLBACK_Y_FRAC = 0.62


@dataclass
class ZoneFit:
    mask: np.ndarray
    coverage: float
    status: ZoneStatus


# -----------------------------------------------------------------------
# small geometry helpers
# -----------------------------------------------------------------------


def _rect_mask(shape: tuple[int, int], x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    h, w = shape
    xa = int(np.clip(np.floor(min(x0, x1)), 0, w))
    xb = int(np.clip(np.ceil(max(x0, x1)), 0, w))
    ya = int(np.clip(np.floor(min(y0, y1)), 0, h))
    yb = int(np.clip(np.ceil(max(y0, y1)), 0, h))
    m = np.zeros(shape, dtype=bool)
    if xb > xa and yb > ya:
        m[ya:yb, xa:xb] = True
    return m


def _region_above_line(shape: tuple[int, int], x0: float, x1: float,
                        line_fn, row_top: float) -> np.ndarray:
    """Per-column band from `row_top` down to `line_fn(x)`, exclusive of the
    line itself — used for forehead's brow-line envelope, the one zone whose
    top boundary is genuinely non-rectangular."""
    h, w = shape
    xa = int(np.clip(np.floor(x0), 0, w))
    xb = int(np.clip(np.ceil(x1), 0, w))
    m = np.zeros(shape, dtype=bool)
    for x in range(xa, xb):
        ya = int(np.clip(np.floor(row_top), 0, h))
        yb = int(np.clip(np.ceil(line_fn(x)), 0, h))
        if yb > ya:
            m[ya:yb, x] = True
    return m


def _fit_line(points_xy: list[tuple[float, float]], fallback_y: float):
    """A line through 1-2 (x, y) centroids. 0 points -> constant fallback;
    1 point -> horizontal line through it; 2 -> the line through both,
    extrapolated. Order of the two points is irrelevant (symmetric fit)."""
    if not points_xy:
        return lambda _x, _y=fallback_y: _y
    if len(points_xy) == 1:
        y0 = points_xy[0][1]
        return lambda _x, _y=y0: _y
    (x1, y1), (x2, y2) = points_xy[0], points_xy[1]
    if x2 == x1:
        ym = (y1 + y2) / 2.0
        return lambda _x, _y=ym: _y
    slope = (y2 - y1) / (x2 - x1)
    return lambda x, _x1=x1, _y1=y1, _m=slope: _y1 + _m * (x - _x1)


def _dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Separable box dilation (x pass then y pass) — pure numpy, no cv2/scipy
    dependency for a single small structuring element."""
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    for dx in range(1, radius + 1):
        out[:, dx:] |= mask[:, :-dx]
        out[:, :-dx] |= mask[:, dx:]
    x_dilated = out.copy()
    for dy in range(1, radius + 1):
        out[dy:, :] |= x_dilated[:-dy, :]
        out[:-dy, :] |= x_dilated[dy:, :]
    return out


def _centroid_bbox(mask: np.ndarray) -> tuple[float, float, int, int, int, int]:
    """(cy, cx, y0, y1_inclusive, x0, x1_inclusive) of a non-empty bool mask."""
    ys, xs = np.nonzero(mask)
    return (float(ys.mean()), float(xs.mean()), int(ys.min()), int(ys.max()),
            int(xs.min()), int(xs.max()))


def _finalize(expected: np.ndarray, face_mask: np.ndarray, channels_ok: bool) -> ZoneFit:
    expected_area = int(expected.sum())
    zmask = expected & face_mask
    coverage = float(zmask.sum()) / expected_area if expected_area > 0 else 0.0
    if not channels_ok:
        status: ZoneStatus = "insufficient_data"
    elif coverage >= COVERAGE_OK_THRESHOLD:
        status = "ok"
    else:
        status = "insufficient_data"
    return ZoneFit(mask=zmask, coverage=coverage, status=status)


# -----------------------------------------------------------------------
# fit_zones
# -----------------------------------------------------------------------


def fit_zones(face_mask: np.ndarray, parts: dict[str, np.ndarray], *,
              threshold: float = 0.5) -> dict[str, ZoneFit]:
    """Geometric zone masks for ONE view (one pose's registration/framing).

    `face_mask` is the (H, W) bool facer face mask. `parts` maps a subset of
    `PART_KEYS` to (H, W) float probability arrays (probs, not yet
    thresholded) — a missing key, a wrong-shaped array, or an array with no
    pixel reaching `threshold` are all treated as "no data" for that channel
    per the module docstring's channel-dependency table.
    """
    face_mask = np.asarray(face_mask, dtype=bool)
    shape = face_mask.shape
    h, w = shape

    def chan_mask(key: str) -> np.ndarray | None:
        arr = parts.get(key)
        if arr is None:
            return None
        arr = np.asarray(arr)
        if arr.shape != shape:
            return None
        m = arr >= threshold
        return m if m.any() else None

    chans = {k: chan_mask(k) for k in PART_KEYS}

    out: dict[str, ZoneFit] = {}
    out["neck"] = ZoneFit(mask=np.zeros(shape, dtype=bool), coverage=0.0, status="not_scored")

    face_ys, face_xs = np.nonzero(face_mask)
    if face_ys.size == 0:
        for z in ZONES:
            if z.id == "neck":
                continue
            out[z.id] = ZoneFit(mask=np.zeros(shape, dtype=bool), coverage=0.0,
                                 status="insufficient_data")
        return out

    face_cx = float(face_xs.mean())
    face_xmin, face_xmax = int(face_xs.min()), int(face_xs.max())
    face_ymin, face_ymax = int(face_ys.min()), int(face_ys.max())
    face_w = face_xmax - face_xmin + 1
    face_h = face_ymax - face_ymin + 1

    # -- brow line (forehead, glabella) --------------------------------
    rb_m, lb_m = chans["rb"], chans["lb"]
    brow_boxes = [_centroid_bbox(m) for m in (rb_m, lb_m) if m is not None]
    brow_ok = rb_m is not None and lb_m is not None
    brow_line = _fit_line([(cx, cy) for cy, cx, *_ in brow_boxes],
                           fallback_y=face_ymin + _BROW_FALLBACK_Y_FRAC * face_h)

    forehead_region = _region_above_line(shape, face_xmin, face_xmax + 1, brow_line, face_ymin)
    out["forehead"] = _finalize(forehead_region, face_mask, brow_ok)

    if len(brow_boxes) == 2:
        a, b = sorted(brow_boxes, key=lambda t: t[1])   # sort by cx
        gx0, gx1 = a[5], b[4]                           # a's right edge .. b's left edge
        if gx1 <= gx0:
            gx0, gx1 = a[1], b[1]                       # overlapping bboxes: centroid gap fallback
    elif len(brow_boxes) == 1:
        cx = brow_boxes[0][1]
        half = _GLABELLA_FALLBACK_HALF_W_FRAC * face_w
        gx0, gx1 = cx - half, cx + half
    else:
        half = _GLABELLA_FALLBACK_HALF_W_FRAC * face_w
        gx0, gx1 = face_cx - half, face_cx + half
    if gx1 <= gx0:
        gx1 = gx0 + 1
    gy_center = brow_line((gx0 + gx1) / 2.0)
    glabella_region = _rect_mask(shape, gx0, gx1,
                                  gy_center - GLABELLA_BAND_FRAC * face_h,
                                  gy_center + GLABELLA_BAND_FRAC * face_h)
    out["glabella"] = _finalize(glabella_region, face_mask, brow_ok)

    # -- eye line + nose corridor (periorbital, nose, cheeks) ------------
    re_m, le_m = chans["re"], chans["le"]
    eye_boxes = [_centroid_bbox(m) for m in (re_m, le_m) if m is not None]
    eye_line = _fit_line([(cx, cy) for cy, cx, *_ in eye_boxes],
                          fallback_y=face_ymin + _EYE_FALLBACK_Y_FRAC * face_h)
    eye_line_y = eye_line(face_cx)

    eyes_ok = re_m is not None and le_m is not None
    if eyes_ok:
        cxs = sorted(t[1] for t in eye_boxes)
        nose_x0, nose_x1 = cxs[0], cxs[1]
        if nose_x1 <= nose_x0:
            nose_x1 = nose_x0 + 1
    else:
        half = _NOSE_FALLBACK_HALF_W_FRAC * face_w
        nose_x0, nose_x1 = face_cx - half, face_cx + half

    # -- periorbital_left / periorbital_right: per-side, face-centroid
    # convention, independently per available eye channel (see module
    # docstring) --------------------------------------------------------
    side_entries: dict[str, list[tuple[np.ndarray, tuple[int, int, int, int]]]] = {
        "left": [], "right": []}
    for m in (re_m, le_m):
        if m is None:
            continue
        cy, cx, y0, y1, x0, x1 = _centroid_bbox(m)
        side = "right" if cx < face_cx else "left"
        side_entries[side].append((m, (y0, y1, x0, x1)))

    for side in ("left", "right"):
        entries = side_entries[side]
        zid = f"periorbital_{side}"
        if not entries:
            out[zid] = ZoneFit(mask=np.zeros(shape, dtype=bool), coverage=0.0,
                                status="insufficient_data")
            continue
        y0 = min(e[1][0] for e in entries)
        y1 = min(h - 1, max(e[1][1] for e in entries))
        x0 = min(e[1][2] for e in entries)
        x1 = min(w - 1, max(e[1][3] for e in entries))
        bw, bh = (x1 - x0 + 1), (y1 - y0 + 1)
        dx, dy = EYE_BBOX_DILATE_FRAC * bw, EYE_BBOX_DILATE_FRAC * bh
        bbox_region = _rect_mask(shape, x0 - dx, x1 + 1 + dx, y0 - dy, y1 + 1 + dy)
        eye_union = np.zeros(shape, dtype=bool)
        for m, _bb in entries:
            eye_union |= m
        diag = float(np.hypot(bw, bh)) or 1.0
        radius = max(1, round(EYE_MASK_DILATE_FRAC * diag))
        eye_carve = _dilate_box(eye_union, radius)
        out[zid] = _finalize(bbox_region & ~eye_carve, face_mask, True)

    # -- mouth box (perioral, chin, jaw, nose bottom) ----------------------
    imouth_m, llip_m, ulip_m = chans["imouth"], chans["llip"], chans["ulip"]
    lip_masks = [m for m in (imouth_m, llip_m, ulip_m) if m is not None]
    # The two lips bound the box; a closed mouth has no inner-mouth pixels
    # by definition (see the channel table in the module docstring).
    mouth_ok = llip_m is not None and ulip_m is not None
    if lip_masks:
        lips_union = np.zeros(shape, dtype=bool)
        for m in lip_masks:
            lips_union |= m
        lys, lxs = np.nonzero(lips_union)
        mx0, mx1 = float(lxs.min()), float(lxs.max()) + 1.0
        my0, my1 = float(lys.min()), float(lys.max()) + 1.0
    else:
        lips_union = np.zeros(shape, dtype=bool)
        mw = _MOUTH_FALLBACK_W_FRAC * face_w
        mh = _MOUTH_FALLBACK_H_FRAC * face_h
        mcy = face_ymin + _MOUTH_FALLBACK_Y_FRAC * face_h
        mx0, mx1 = face_cx - mw / 2, face_cx + mw / 2
        my0, my1 = mcy - mh / 2, mcy + mh / 2
    mbw, mbh = (mx1 - mx0), (my1 - my0)
    dx, dy = MOUTH_BOX_DILATE_FRAC * mbw, MOUTH_BOX_DILATE_FRAC * mbh
    mouth_x0, mouth_x1 = mx0 - dx, mx1 + dx
    mouth_y0, mouth_y1 = my0 - dy, my1 + dy
    mouth_box_rect = _rect_mask(shape, mouth_x0, mouth_x1, mouth_y0, mouth_y1)

    # nose corridor: eye line down to the (dilated) mouth box's TOP edge
    nose_region = _rect_mask(shape, nose_x0, nose_x1, eye_line_y, mouth_y0)
    out["nose"] = _finalize(nose_region, face_mask, eyes_ok)

    # -- cheeks: lateral of the nose corridor, between eye line and mouth
    # box top; split at the nose band itself (not per-eye-centroid — cheeks
    # are a spatial partition, not a per-channel-side assignment) ----------
    cheek_right_region = _rect_mask(shape, face_xmin, nose_x0, eye_line_y, mouth_y0)
    cheek_left_region = _rect_mask(shape, nose_x1, face_xmax + 1, eye_line_y, mouth_y0)
    out["cheek_right"] = _finalize(cheek_right_region, face_mask, eyes_ok)
    out["cheek_left"] = _finalize(cheek_left_region, face_mask, eyes_ok)

    # -- perioral: mouth box minus the lips themselves ----------------------
    perioral_region = mouth_box_rect & ~lips_union
    out["perioral"] = _finalize(perioral_region, face_mask, mouth_ok)

    # -- chin: directly below the mouth box, spanning the mouth box's OWN
    # x-range (not the full face width — that width belongs to jaw, and a
    # full-width chin would swallow jaw entirely once jaw's own band starts
    # above the mouth box's bottom edge) -------------------------------------
    chin_region = _rect_mask(shape, mouth_x0, mouth_x1, mouth_y1, face_ymax + 1)
    out["chin"] = _finalize(chin_region, face_mask, mouth_ok)

    # -- jaw: lowest 25% of the face, per lateral half, minus chin -----------
    jaw_y0 = face_ymax + 1 - JAW_BAND_FRAC * face_h
    jaw_right_region = (_rect_mask(shape, face_xmin, face_cx, jaw_y0, face_ymax + 1)
                         & ~chin_region)
    jaw_left_region = (_rect_mask(shape, face_cx, face_xmax + 1, jaw_y0, face_ymax + 1)
                        & ~chin_region)
    out["jaw_right"] = _finalize(jaw_right_region, face_mask, mouth_ok)
    out["jaw_left"] = _finalize(jaw_left_region, face_mask, mouth_ok)

    return out


# -----------------------------------------------------------------------
# primary-pose selection
# -----------------------------------------------------------------------


def primary_pose_map() -> dict[str, Pose]:
    """Which of the 3 capture poses scores each zone (zone fitting v1). `neck` is never scored (v1) so its pose choice is inert; it is
    pinned to "front" only so every zone id has an entry."""
    return {
        "forehead": "front",
        "glabella": "front",
        "periorbital_left": "front",
        "periorbital_right": "front",
        "nose": "front",
        "perioral": "front",
        "chin": "front",
        "cheek_left": "left",
        "jaw_left": "left",
        "cheek_right": "right",
        "jaw_right": "right",
        "neck": "front",
    }


def aggregate_coverage(zone_fits_per_pose: dict[str, dict[str, ZoneFit]]) -> dict[str, ZoneFit]:
    """Collapse per-pose `fit_zones()` outputs into one fit per zone by
    selecting each zone's primary-pose fit (`primary_pose_map`). A pose
    that is entirely absent, or missing a particular zone, degrades exactly
    the zones whose primary pose that is — never the others. `neck` is
    always "not_scored" regardless of what any pose produced for it.
    """
    pose_map = primary_pose_map()

    fallback_shape: tuple[int, ...] = ()
    for fits in zone_fits_per_pose.values():
        for zf in fits.values():
            if zf.mask is not None:
                fallback_shape = zf.mask.shape
                break
        if fallback_shape:
            break

    out: dict[str, ZoneFit] = {}
    for z in ZONES:
        if z.id == "neck":
            out[z.id] = ZoneFit(mask=np.zeros(fallback_shape, dtype=bool), coverage=0.0,
                                 status="not_scored")
            continue
        pose = pose_map[z.id]
        pose_fits = zone_fits_per_pose.get(pose)
        if pose_fits is None or z.id not in pose_fits:
            out[z.id] = ZoneFit(mask=np.zeros(fallback_shape, dtype=bool), coverage=0.0,
                                 status="insufficient_data")
        else:
            out[z.id] = pose_fits[z.id]
    return out
