# SPDX-License-Identifier: Apache-2.0
"""Landmark measurements extractor.

Runtime-geometric landmarking on the CANONICAL-FRAME mesh — the precondition
this whole module assumes and never itself establishes: +Y up (eyes above
mouth), +Z out of the face toward the viewer, origin near the mesh centroid.
The caller (`analysis.stage`) is responsible for producing that frame (via
`ai3dskin.recon.topology.canonical_face_frame`, the same transform
`recon.texture.bake` applies to its viewer GLB) — this module only ever reads
`verts`/`faces` as handed to it. Every synthetic-mesh test fixture
(`tests/fixtures/synthetic_mesh.py::face_like`) is built directly in this
convention (nose bump on +Z, height on +Y) for exactly that reason.

No real per-scan landmark detector exists for the 3D mesh (2D facer 5-point
detection only ever ran on photos, for scale — `ai3dskin/recon/scale.py`).
v1 substitutes a small set of GEOMETRIC EXTREMES within a narrow midline
strip ("central lateral band" — central along the LATERAL/X axis, spanning
the full vertical extent): the highest point is `forehead_top`, the lowest
is `menton` (chin base), and the most-anterior (max +Z) is `nose_tip`. Two
more anatomical points that have no clean geometric extreme of their own —
`glabella` (brow ridge) and `subnasale` (nose base) — are placed by the
classical "facial thirds" canon (trichion→glabella ≈ glabella→subnasale ≈
subnasale→menton, each ~1/3 of forehead-to-chin height) using `forehead_top`
as a trichion stand-in, then snapped to the actual most-anterior mesh point
at that height. This is why the reported `thirds` proportions land close to
33/33/33 by construction — see `_facial_thirds`'s docstring for the
follow-up this should get once independent glabella/subnasale detection
exists (brow-ridge/nose-base curvature, not just height fractions).

Eye corners come from `ai3dskin/recon/part_tables.py`'s eye k-rings when the
caller can supply them (that module needs the pinned upstream assets +
`open3d`, unavailable in this repo's tests/CI — see that module's own
docstring); without them, `proportions.fifths`, `angles.nasolabial_deg`
(also needs the mouth ring), and `distances_mm.intercanthal_mm` are simply
absent rather than guessed.

Output shape (always a dict; NEVER raises — see `compute_measurements`):
    {"proportions": {...} | None,
     "angles": {...} | None,
     "distances_mm": {...} | None,
     "method": "template-landmark-v1",
     "approximate": True}

Everything in `proportions`/`angles` is scale-free (ratios/angles), valid
on relative-gauge meshes from EITHER engine. `distances_mm` is the one
metric-unit block, gated on `scale["kind"] == "metric-approx"` — the only
metric kind this codebase produces (`texturing/scale.py::estimate_scale`;
the `"relative"` fallback in `ai3dskin/pipeline.py` is the other kind in
play and never carries a usable factor).
"""

from __future__ import annotations

from typing import Any

import numpy as np

METHOD = "template-landmark-v1"

# Central band: vertices within this fraction of the total X-extent of the
# BOUNDING BOX (not centroid — robust to asymmetric vertex density) around
# its midline. Wide enough to keep the nose ridge/tip inside it across a
# range of face shapes, narrow enough to exclude the cheeks (which would
# otherwise win the "highest/lowest" extremes on a tilted or asymmetric
# reconstruction).
BAND_FRAC = 0.12

# facial-thirds canon (documented v1 approximation — see module docstring).
THIRD_FRAC = 1.0 / 3.0

# Height-slice tolerance for snapping glabella/subnasale to an actual mesh
# point: fraction of total forehead->menton height searched around the
# canon height before falling back to the single nearest-height vertex.
HEIGHT_SLICE_FRAC = 0.03

MIN_VERTS = 8   # below this, "central band"/"extremes" stop being meaningful


def compute_measurements(
    verts: np.ndarray,
    faces: np.ndarray | None,
    scale: dict[str, Any] | None,
    part_tables_available: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Landmarks + derived proportions/angles/distances for one canonical-
    frame mesh. `faces` is accepted for interface symmetry with every other
    mesh-consuming function in this pipeline but unused — every quantity
    here is a vertex-position measurement, not a surface one.

    Never raises: garbage input (too few vertices, degenerate/collinear
    band, NaNs) degrades to the all-None shape rather than propagating —
    the same fail-open contract `analysis.stage` itself follows, applied
    one layer deeper so a landmark bug can never cost the rest of the
    analysis payload even if a future caller forgets to wrap this call.
    """
    out: dict[str, Any] = {
        "proportions": None, "angles": None, "distances_mm": None,
        "method": METHOD, "approximate": True,
    }
    try:
        V = np.asarray(verts, dtype=np.float64)
        if V.ndim != 2 or V.shape[1] != 3 or len(V) < MIN_VERTS:
            return out
        if not np.all(np.isfinite(V)):
            return out
        landmarks = _extract_landmarks(V)
    except Exception:  # noqa: BLE001 — fail-open on any garbage-input shape
        return out

    tables = part_tables_available if isinstance(part_tables_available, dict) else None

    try:
        out["proportions"] = _proportions(V, landmarks, tables)
    except Exception:  # noqa: BLE001
        out["proportions"] = None
    try:
        out["angles"] = _angles(V, landmarks, tables)
    except Exception:  # noqa: BLE001
        out["angles"] = None
    try:
        out["distances_mm"] = _distances_mm(V, landmarks, scale, tables)
    except Exception:  # noqa: BLE001
        out["distances_mm"] = None
    return out


# ── landmark extraction ─────────────────────────────────────────────────


def _central_band(V: np.ndarray) -> np.ndarray:
    x = V[:, 0]
    lo, hi = float(x.min()), float(x.max())
    width = hi - lo
    if width <= 1e-9:
        raise ValueError("degenerate mesh — zero X extent")
    mid = (lo + hi) / 2.0
    return np.abs(x - mid) <= BAND_FRAC * width


def _extract_landmarks(V: np.ndarray) -> dict[str, np.ndarray]:
    """`forehead_top`/`menton`/`nose_tip` as the max-Y/min-Y/max-Z points
    within the central band, then `glabella`/`subnasale` snapped to the
    most-anterior (max +Z) band point near their facial-thirds height."""
    band = _central_band(V)
    idx = np.where(band)[0]
    if idx.size < 3:
        raise ValueError("central band too sparse to landmark")
    Vb = V[idx]

    forehead_top = Vb[np.argmax(Vb[:, 1])]
    menton = Vb[np.argmin(Vb[:, 1])]
    nose_tip = Vb[np.argmax(Vb[:, 2])]

    height = float(forehead_top[1] - menton[1])
    if height <= 1e-9:
        raise ValueError("degenerate face height")

    glabella_y = forehead_top[1] - THIRD_FRAC * height
    subnasale_y = menton[1] + THIRD_FRAC * height
    glabella = _snap_to_band_at_height(Vb, glabella_y, height)
    subnasale = _snap_to_band_at_height(Vb, subnasale_y, height)

    return {
        "forehead_top": forehead_top, "glabella": glabella, "nose_tip": nose_tip,
        "subnasale": subnasale, "menton": menton,
    }


def _snap_to_band_at_height(Vb: np.ndarray, y_target: float, height: float) -> np.ndarray:
    """The most-anterior (max +Z) band vertex within a height slice around
    `y_target`; widens to the single nearest-height vertex when the slice
    is empty (sparse band) rather than raising — the height itself already
    carries the real information, the Z snap is a refinement on top."""
    tol = HEIGHT_SLICE_FRAC * height
    mask = np.abs(Vb[:, 1] - y_target) <= tol
    if not mask.any():
        return Vb[np.argmin(np.abs(Vb[:, 1] - y_target))]
    sub = Vb[mask]
    return sub[np.argmax(sub[:, 2])]


def _eye_corners(V: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(inner, outer) corner of one eye ring — inner/outer decided by
    distance from the face midline (X=0 in the canonical frame the caller
    established), not by any assumption about which physical side the ring
    belongs to."""
    ring = np.asarray(ring, dtype=np.int64)
    ring = ring[(ring >= 0) & (ring < len(V))]
    if ring.size < 2:
        return None
    Vr = V[ring]
    ax = np.abs(Vr[:, 0])
    inner = Vr[np.argmin(ax)]
    outer = Vr[np.argmax(ax)]
    return inner, outer


# ── proportions ──────────────────────────────────────────────────────────


def _proportions(V: np.ndarray, lm: dict[str, np.ndarray],
                  tables: dict[str, np.ndarray] | None) -> dict[str, Any] | None:
    height = float(lm["forehead_top"][1] - lm["menton"][1])
    if height <= 1e-9:
        return None
    thirds = {
        "upper_pct": round(float(lm["forehead_top"][1] - lm["glabella"][1]) / height * 100, 2),
        "middle_pct": round(float(lm["glabella"][1] - lm["subnasale"][1]) / height * 100, 2),
        "lower_pct": round(float(lm["subnasale"][1] - lm["menton"][1]) / height * 100, 2),
    }
    result: dict[str, Any] = {"thirds": thirds}

    fifths = _fifths(V, tables) if tables else None
    if fifths is not None:
        result["fifths"] = fifths
    return result


def _fifths(V: np.ndarray, tables: dict[str, np.ndarray]) -> dict[str, float] | None:
    """Classical "rule of fifths": face width split by the four eye-corner
    X positions into 5 segments, each reported as a % of total width.
    `left`/`right` below mean smaller-X/larger-X in THIS mesh's canonical
    frame (a screen-orientation label, like `analysis.stage`'s own pose-role
    heuristic) — not a claim about the subject's anatomical left/right."""
    le, re = tables.get("left_eye"), tables.get("right_eye")
    if le is None or re is None:
        return None
    left_corners = _eye_corners(V, le)
    right_corners = _eye_corners(V, re)
    if left_corners is None or right_corners is None:
        return None
    a_inner, a_outer = left_corners
    b_inner, b_outer = right_corners
    if a_outer[0] > b_outer[0]:
        a_inner, a_outer, b_inner, b_outer = b_inner, b_outer, a_inner, a_outer

    face_min_x, face_max_x = float(V[:, 0].min()), float(V[:, 0].max())
    xs = [face_min_x, float(a_outer[0]), float(a_inner[0]),
          float(b_inner[0]), float(b_outer[0]), face_max_x]
    if any(xs[i] > xs[i + 1] + 1e-6 for i in range(len(xs) - 1)):
        return None   # corners not in the expected order — skip rather than mislead
    total = face_max_x - face_min_x
    if total <= 1e-9:
        return None
    segs = [xs[i + 1] - xs[i] for i in range(5)]
    return {
        "left_outer_pct": round(segs[0] / total * 100, 2),
        "left_eye_pct": round(segs[1] / total * 100, 2),
        "intercanthal_pct": round(segs[2] / total * 100, 2),
        "right_eye_pct": round(segs[3] / total * 100, 2),
        "right_outer_pct": round(segs[4] / total * 100, 2),
    }


# ── angles ───────────────────────────────────────────────────────────────


def _angle_deg(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float | None:
    v1, v2 = a - vertex, b - vertex
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 <= 1e-9 or n2 <= 1e-9:
        return None
    cos = np.clip(float((v1 @ v2) / (n1 * n2)), -1.0, 1.0)
    return round(float(np.degrees(np.arccos(cos))), 1)


def _angles(V: np.ndarray, lm: dict[str, np.ndarray],
            tables: dict[str, np.ndarray] | None) -> dict[str, float] | None:
    """`nasofrontal_deg`: angle at glabella between forehead_top and
    nose_tip (a proxy for the clinical nasofrontal angle, whose true vertex
    is the nasion — not separately landmarked here). `nasolabial_deg`:
    angle at subnasale between nose_tip and the mouth centroid, only when a
    mouth ring is available."""
    out: dict[str, float] = {}
    nasofrontal = _angle_deg(lm["forehead_top"], lm["glabella"], lm["nose_tip"])
    if nasofrontal is not None:
        out["nasofrontal_deg"] = nasofrontal

    mouth_centroid = _mouth_centroid(V, tables)
    if mouth_centroid is not None:
        nasolabial = _angle_deg(lm["nose_tip"], lm["subnasale"], mouth_centroid)
        if nasolabial is not None:
            out["nasolabial_deg"] = nasolabial
    return out or None


def _mouth_centroid(V: np.ndarray, tables: dict[str, np.ndarray] | None) -> np.ndarray | None:
    if not tables:
        return None
    mouth_idx = tables.get("mouth")
    if mouth_idx is None and "up_lip" in tables and "down_lip" in tables:
        mouth_idx = np.concatenate([np.asarray(tables["up_lip"]), np.asarray(tables["down_lip"])])
    if mouth_idx is None:
        return None
    mouth_idx = np.asarray(mouth_idx, dtype=np.int64)
    mouth_idx = mouth_idx[(mouth_idx >= 0) & (mouth_idx < len(V))]
    if mouth_idx.size == 0:
        return None
    return V[mouth_idx].mean(axis=0)


# ── metric distances ────────────────────────────────────────────────────


def _distances_mm(V: np.ndarray, lm: dict[str, np.ndarray], scale: dict[str, Any] | None,
                   tables: dict[str, np.ndarray] | None) -> dict[str, float | None] | None:
    if not isinstance(scale, dict) or scale.get("kind") != "metric-approx":
        return None
    factor = scale.get("factor_mm_per_unit")
    if not isinstance(factor, (int, float)) or factor <= 0:
        return None
    factor = float(factor)

    face_width_mm = round(float(V[:, 0].max() - V[:, 0].min()) * factor, 1)
    face_height_mm = round(float(lm["forehead_top"][1] - lm["menton"][1]) * factor, 1)

    intercanthal_mm = None
    if tables:
        le, re = tables.get("left_eye"), tables.get("right_eye")
        if le is not None and re is not None:
            left_corners = _eye_corners(V, le)
            right_corners = _eye_corners(V, re)
            if left_corners is not None and right_corners is not None:
                inner_left, _ = left_corners
                inner_right, _ = right_corners
                intercanthal_mm = round(
                    float(np.linalg.norm(inner_left - inner_right)) * factor, 1)

    return {
        "intercanthal_mm": intercanthal_mm,
        "face_width_mm": face_width_mm,
        "face_height_mm": face_height_mm,
    }
