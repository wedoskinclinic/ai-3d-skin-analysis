# SPDX-License-Identifier: Apache-2.0
"""Shared face-zone vocabulary ("two routes, one vocabulary").

Both scoring routes (per-photo MediaPipe fit, and the static FLAME-UV bake
used as the VGGTFace fast path) resolve to the SAME 12 zone ids, so a score
computed on one route and displayed via the other never has to translate
names. This module owns that vocabulary plus the pure-geometry primitives
both routes need — nothing here imports mediapipe (kept behind a seam with
fixture-injected landmarks, the project's testing convention) and nothing
here needs GPU/weights, so it runs anywhere numpy runs.

Design decisions worth flagging for the next reader:

* `ZONE_LANDMARKS` lists each zone's MediaPipe FaceMesh (468-topology) index
  set as an UNORDERED bounding set, not a hand-authored perimeter walk. A
  hand-ordered perimeter is only guaranteed simple (non-self-intersecting)
  for the exact anatomy it was eyeballed against, and this module has no
  real landmark fixtures to verify one against locally (mediapipe stays
  behind the seam). `zone_polygons` instead derives the true CCW perimeter
  via a convex hull, which is simple by construction for ANY input point
  set — correct on real predictions where a manual guess could silently
  break the moment a face isn't convex-consistent with the guess.
* `zone_polygons` assumes landmarks are MediaPipe's normalized screen-space
  output (x, y in [0, 1]) — that is what "image bounds" means for the
  20%-out-of-frame drop rule. Pixel-space callers must normalize first.
* `neck` has no MediaPipe landmarks at all (FaceMesh stops at the jaw). It
  is approximated by extrapolating the jaw-bottom silhouette downward
  (`approximate=True` — surfaced to the UI so it can caveat the overlay).
* `periorbital_left`/`periorbital_right` carry `texture_only=True`: the
  standing eye-region policy is that periorbital findings
  come from 2D texture only, never 3D height, on either engine.
* The rasterizer is a plain even-odd scanline fill in numpy/python — no
  matplotlib/cv2 dependency added — numpy only, keeping new deps out of the
  pipeline tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# 1. Zone vocabulary
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneDef:
    id: str
    name_en: str
    name_vi: str
    # 'photo': MediaPipe FaceLandmarker fit per source photo — the v1 default
    # scoring route for every zone (§7.5). Kept per-zone (not a single global
    # constant) so a future zone can declare a different primary route
    # without reshaping the manifest.
    geometry_source: str
    texture_only: bool = False   # never scored from 3D height (standing eye-region policy)
    approximate: bool = False    # geometry is an extrapolation, not a fitted landmark region


ZONES: list[ZoneDef] = [
    ZoneDef("forehead", "Forehead", "Trán", geometry_source="photo"),
    ZoneDef("glabella", "Glabella", "Ấn đường", geometry_source="photo"),
    ZoneDef("periorbital_left", "Left periorbital", "Quanh mắt trái",
            geometry_source="photo", texture_only=True),
    ZoneDef("periorbital_right", "Right periorbital", "Quanh mắt phải",
            geometry_source="photo", texture_only=True),
    ZoneDef("cheek_left", "Left cheek", "Má trái", geometry_source="photo"),
    ZoneDef("cheek_right", "Right cheek", "Má phải", geometry_source="photo"),
    ZoneDef("nose", "Nose", "Mũi", geometry_source="photo"),
    ZoneDef("perioral", "Perioral", "Quanh miệng", geometry_source="photo"),
    ZoneDef("chin", "Chin", "Cằm", geometry_source="photo"),
    ZoneDef("jaw_left", "Left jaw", "Quai hàm trái", geometry_source="photo"),
    ZoneDef("jaw_right", "Right jaw", "Quai hàm phải", geometry_source="photo"),
    ZoneDef("neck", "Neck", "Cổ", geometry_source="photo", approximate=True),
]

ZONE_INDEX: dict[str, int] = {z.id: i for i, z in enumerate(ZONES)}

# --------------------------------------------------------------------------
# 2. MediaPipe FaceMesh (468-topology) zone polygon definitions
# --------------------------------------------------------------------------
# Groups match the community-standard MediaPipe FaceMesh index sets
# (face_mesh_connections.py FACEMESH_* constants). "left"/"right" are
# anatomical — the SUBJECT's own left/right, MediaPipe's own convention —
# and consistently the high-index cluster (~250-470) for left, low-index
# cluster (~0-250) for right, across every bilateral zone below.

# Full face-oval silhouette ring, forehead arc through jawline back to chin.
_SILHOUETTE = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
               365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58,
               132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

_LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386,
             387, 388, 466]
_RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159,
              160, 161, 246]

_LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
_RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]

_OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270,
               269, 267, 0, 37, 39, 40, 185]

_NOSE_BRIDGE = [168, 6, 197, 195, 5, 4]
_NOSE_WINGS = [129, 98, 97, 2, 326, 327, 358, 294, 278, 48]

# Small cluster between the eyebrows (no dedicated MediaPipe "glabella" set).
_GLABELLA = [9, 8, 336, 107, 6]

# Zygomatic/cheek clusters (below eye, above mouth, between nose and ear).
_CHEEK_LEFT = [280, 347, 330, 266, 425, 411, 376]
_CHEEK_RIGHT = [50, 118, 101, 36, 205, 187, 147]

_CHIN = [175, 199, 200, 18, 152, 148, 377]

# Silhouette segment from cheekbone through the jaw angle to the chin
# (excludes the top/forehead arc of _SILHOUETTE).
_JAW_LEFT = [454, 323, 361, 288, 397, 365, 379, 378, 400]
_JAW_RIGHT = [234, 127, 162, 132, 172, 136, 150, 149, 176]

# MediaPipe FaceMesh has no neck landmarks — this is the jaw-bottom anchor
# `zone_polygons` extrapolates downward for the (approximate=True) neck zone.
_NECK_ANCHOR = [152, 148, 377, 400, 176, 149]

ZONE_LANDMARKS: dict[str, list[int]] = {
    "forehead": sorted(set(_LEFT_BROW + _RIGHT_BROW +
                            [10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21])),
    "glabella": list(_GLABELLA),
    "periorbital_left": sorted(set(_LEFT_EYE + [285, 295, 282])),
    "periorbital_right": sorted(set(_RIGHT_EYE + [55, 65, 52])),
    "cheek_left": list(_CHEEK_LEFT),
    "cheek_right": list(_CHEEK_RIGHT),
    "nose": sorted(set(_NOSE_BRIDGE + _NOSE_WINGS)),
    "perioral": list(_OUTER_LIPS),
    "chin": list(_CHIN),
    "jaw_left": list(_JAW_LEFT),
    "jaw_right": list(_JAW_RIGHT),
    "neck": list(_NECK_ANCHOR),
}
assert set(ZONE_LANDMARKS) == {z.id for z in ZONES}, "ZONE_LANDMARKS must cover every zone"
assert max(i for ids in ZONE_LANDMARKS.values() for i in ids) < 468, \
    "index outside the 468-point FaceMesh topology"

OOB_DROP_FRACTION = 0.20   # drop a zone if > 20% of its indices land outside [0, 1]
NECK_EXTENSION_RATIO = 0.16   # neck extrapolation depth, as a fraction of face bbox height

# --------------------------------------------------------------------------
# 3. zone_polygons — per-photo polygons from a landmark array
# --------------------------------------------------------------------------


def _convex_hull_ccw(points: np.ndarray) -> np.ndarray | None:
    """Andrew's monotone chain. Returns a simple, CCW-ordered hull, or None
    if fewer than 3 distinct points remain (degenerate — caller drops it).
    """
    pts = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(pts) < 3:
        return None
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    return np.asarray(hull, dtype=np.float64)


def zone_polygons(landmarks: np.ndarray) -> dict[str, np.ndarray]:
    """Zone polygons for one photo, given its MediaPipe landmarks.

    `landmarks` is (>=468, 2 or 3) normalized screen-space coordinates
    (x, y in [0, 1] — the FaceLandmarker default). A zone is dropped from
    the result if more than `OOB_DROP_FRACTION` of its landmark indices
    fall outside [0, 1] (face partly out of frame). Returned polygons are
    simple, CCW-ordered, open point lists (N, 2) — the edge from the last
    point back to the first is implicit.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.ndim != 2 or lm.shape[0] < 468 or lm.shape[1] < 2:
        raise ValueError("zone_polygons expects a (>=468, >=2) MediaPipe landmark array")
    xy = lm[:, :2]
    face_h = float(xy[:, 1].max() - xy[:, 1].min()) or 1.0

    out: dict[str, np.ndarray] = {}
    for z in ZONES:
        idx = np.asarray(ZONE_LANDMARKS[z.id], dtype=np.int64)
        pts = xy[idx]
        oob = (pts[:, 0] < 0) | (pts[:, 0] > 1) | (pts[:, 1] < 0) | (pts[:, 1] > 1)
        if oob.mean() > OOB_DROP_FRACTION:
            continue
        if z.approximate:
            # Neck: extrapolate the jaw-bottom anchor points downward and
            # hull the union — gives a below-jaw quad without any real
            # landmark to fit against.
            shifted = pts.copy()
            shifted[:, 1] = shifted[:, 1] + NECK_EXTENSION_RATIO * face_h
            pts = np.concatenate([pts, shifted], axis=0)
        hull = _convex_hull_ccw(pts)
        if hull is None:
            continue
        out[z.id] = hull
    return out


# --------------------------------------------------------------------------
# 4. rasterize_zone — pure-numpy scanline polygon fill
# --------------------------------------------------------------------------


def rasterize_zone(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Even-odd scanline fill of a simple polygon into a (H, W) bool mask.

    `poly` coordinates are in the SAME pixel space as `shape` (callers
    scale normalized polygons by (W, H) first) — kept shape-agnostic so it
    serves both per-photo masks and atlas baking. Samples at pixel centers
    (y + 0.5), so a poly that exactly bounds `[a, b)` fills columns/rows
    `a..b-1` — the same half-open convention as numpy slicing.
    """
    h, w = shape
    poly = np.asarray(poly, dtype=np.float64)
    mask = np.zeros((h, w), dtype=bool)
    n = len(poly)
    if n < 3:
        return mask

    y_min = max(int(np.floor(poly[:, 1].min())), 0)
    y_max = min(int(np.ceil(poly[:, 1].max())), h - 1)
    for y in range(y_min, y_max + 1):
        yc = y + 0.5
        xs: list[float] = []
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            if y1 == y2:
                continue
            if (y1 <= yc < y2) or (y2 <= yc < y1):
                t = (yc - y1) / (y2 - y1)
                xs.append(x1 + t * (x2 - x1))
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            x_start = max(int(np.ceil(xs[j] - 0.5)), 0)
            x_end = min(int(np.floor(xs[j + 1] - 0.5)), w - 1)
            if x_start <= x_end:
                mask[y, x_start:x_end + 1] = True
    return mask


# --------------------------------------------------------------------------
# 5. MINI_FACE — stylized frontal mini-face for the UI
# --------------------------------------------------------------------------
# Hand-authored, normalized (0..1) rectangles with deliberate gaps between
# neighbors so non-overlap holds by construction at any raster resolution
# (no reliance on rounding at shared edges). Displayed "as faced" — the
# subject's own right side appears on the viewer's left, the usual
# face-to-face clinical convention — so periorbital_right/cheek_right/
# jaw_right sit at the SMALLER x values below.

MINI_FACE: dict[str, np.ndarray] = {
    "forehead": np.array([[0.20, 0.06], [0.80, 0.06], [0.80, 0.24], [0.20, 0.24]]),
    "glabella": np.array([[0.46, 0.26], [0.54, 0.26], [0.54, 0.34], [0.46, 0.34]]),
    "periorbital_right": np.array([[0.20, 0.26], [0.44, 0.26], [0.44, 0.40], [0.20, 0.40]]),
    "periorbital_left": np.array([[0.56, 0.26], [0.80, 0.26], [0.80, 0.40], [0.56, 0.40]]),
    "nose": np.array([[0.44, 0.36], [0.56, 0.36], [0.56, 0.66], [0.44, 0.66]]),
    "cheek_right": np.array([[0.20, 0.42], [0.44, 0.42], [0.44, 0.66], [0.20, 0.66]]),
    "cheek_left": np.array([[0.56, 0.42], [0.80, 0.42], [0.80, 0.66], [0.56, 0.66]]),
    "perioral": np.array([[0.38, 0.68], [0.62, 0.68], [0.62, 0.78], [0.38, 0.78]]),
    "chin": np.array([[0.42, 0.80], [0.58, 0.80], [0.58, 0.90], [0.42, 0.90]]),
    "jaw_right": np.array([[0.20, 0.68], [0.36, 0.68], [0.36, 0.90], [0.20, 0.90]]),
    "jaw_left": np.array([[0.64, 0.68], [0.80, 0.68], [0.80, 0.90], [0.64, 0.90]]),
    "neck": np.array([[0.30, 0.92], [0.70, 0.92], [0.70, 0.98], [0.30, 0.98]]),
}
assert set(MINI_FACE) == {z.id for z in ZONES}, "MINI_FACE must cover every zone"


def as_svg_paths(mini_face: dict[str, np.ndarray] | None = None,
                  precision: int = 4) -> dict[str, str]:
    """SVG path `d` strings for a `viewBox="0 0 1 1"` <svg>, one per zone.
    Consumed verbatim by the web UI (serialized into the analysis payload).
    """
    src = MINI_FACE if mini_face is None else mini_face
    out: dict[str, str] = {}
    for zid, poly in src.items():
        pts = np.round(np.asarray(poly, dtype=np.float64), precision)
        head = f"M {pts[0, 0]},{pts[0, 1]}"
        tail = " ".join(f"L {x},{y}" for x, y in pts[1:])
        out[zid] = f"{head} {tail} Z" if tail else f"{head} Z"
    return out


MINI_FACE_SVG: dict[str, str] = as_svg_paths(MINI_FACE)

# --------------------------------------------------------------------------
# 6. bake_template_masks — static FLAME-UV zone masks (vggt fast path)
# --------------------------------------------------------------------------

ZONE_OVERLAP_TOLERANCE = 0.02   # allowed neighbor-mask overlap, as a fraction of the smaller zone


def _assert_disjoint(masks: dict[str, np.ndarray]) -> None:
    ids = list(masks)
    for i, a in enumerate(ids):
        area_a = int(masks[a].sum())
        if area_a == 0:
            continue
        for b in ids[i + 1:]:
            area_b = int(masks[b].sum())
            if area_b == 0:
                continue
            overlap = int((masks[a] & masks[b]).sum())
            frac = overlap / min(area_a, area_b)
            if frac > ZONE_OVERLAP_TOLERANCE:
                raise ValueError(
                    f"zone masks '{a}' and '{b}' overlap {frac:.1%} "
                    f"(> {ZONE_OVERLAP_TOLERANCE:.0%} tolerance) — bake input degenerate"
                )


def bake_template_masks(uv_coords: np.ndarray, faces: np.ndarray,
                         vertex_zone_ids: np.ndarray, atlas_size: int
                         ) -> dict[str, np.ndarray]:
    """Static per-zone atlas masks for the FLAME-UV template — the VGGTFace
    fast path and the viewer's default zone geometry source. Needs no
    asset at import: caller supplies the template's own UV/faces/zone
    assignment (from the pinned FLAME asset, loaded elsewhere).

    `vertex_zone_ids` is (V,) int, one entry per vertex: the index into
    `ZONES` that vertex belongs to, or -1 if unassigned. Each FACE is
    assigned its vertices' majority zone (ties broken by `np.unique`'s
    ascending order) and rasterized whole — offline/spike-grade cost, not a
    per-request path.
    """
    uv = np.asarray(uv_coords, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    vz = np.asarray(vertex_zone_ids, dtype=np.int64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv_coords must be (V, 2)")
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
        raise ValueError("faces must be (F, 3)")
    if vz.shape[0] != uv.shape[0]:
        raise ValueError("vertex_zone_ids must have one entry per uv_coords vertex")

    px = uv.copy()
    px[:, 0] = px[:, 0] * (atlas_size - 1)
    px[:, 1] = (1.0 - px[:, 1]) * (atlas_size - 1)   # UV v=0 is atlas bottom; raster row 0 is top

    masks: dict[str, np.ndarray] = {z.id: np.zeros((atlas_size, atlas_size), dtype=bool)
                                     for z in ZONES}
    for tri in faces_arr:
        vals, counts = np.unique(vz[tri], return_counts=True)
        zid = int(vals[np.argmax(counts)])
        if zid < 0 or zid >= len(ZONES):
            continue   # unassigned majority — no zone owns this triangle
        masks[ZONES[zid].id] |= rasterize_zone(px[tri], (atlas_size, atlas_size))

    _assert_disjoint(masks)
    return masks


# --------------------------------------------------------------------------
# 7. Manifest
# --------------------------------------------------------------------------

ZONES_VERSION = 1


def zone_manifest() -> dict:
    """Stable, JSON-serializable zone vocabulary for the analysis payload.
    Deterministic across runs (fixed zone order, rounded SVG coordinates)
    so its hash can be diffed to detect an accidental vocabulary change.
    """
    return {
        "version": ZONES_VERSION,
        "zones": [
            {
                "id": z.id,
                "name_en": z.name_en,
                "name_vi": z.name_vi,
                "texture_only": z.texture_only,
                "approximate": z.approximate,
                "svg_path": MINI_FACE_SVG[z.id],
            }
            for z in ZONES
        ],
    }
