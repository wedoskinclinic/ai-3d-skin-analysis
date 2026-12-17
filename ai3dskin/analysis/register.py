# SPDX-License-Identifier: Apache-2.0
"""Rigid registration for same-engine scan pairs (the alignment step behind
`analysis.compare`).

Two scans of the same person are never captured at the same head pose, so a
volume/displacement claim needs the pair in one coordinate frame first. This
module answers exactly that: given a BASE mesh (the earlier scan) and a
TARGET mesh (the later one), find the rigid transform (rotation + translation,
no scale — the honesty rules forbid inventing a scale factor between two
same-device captures) that best aligns them, and report how much to trust it.

Anchor region — why forehead + nose bridge, not the whole face
----------------------------------------------------------------
Registering on the whole face is wrong on purpose here: cheeks, lips and jaw
are exactly the tissue a treatment or simple weight change is expected to
move, so fitting ICP to the whole surface would let the registration itself
absorb the very signal the comparison is meant to measure (the transform
would "explain away" a real volume change as a rigid shift). Forehead and
nasal bone are the least soft-tissue-deformable parts of a face — registering
on them anchors the alignment to skeleton, not to the thing being compared.

The anchor is selected with a deliberately simple, data-independent geometric
heuristic (no landmarker dependency for this stage — see `anchor_mask`):
top 40% of the mesh by height (forehead), unioned with a narrow vertical band
through the 30-70% height range (nose ridge). Both are documented, not tuned;
replacing them with a landmark-anchored region (a planned follow-up) is
a drop-in swap of `anchor_mask` alone.

Nearest-neighbor backend
-------------------------
`scipy.spatial.cKDTree` is used when scipy is importable — and in practice it
almost always is: `pyproject.toml` lists scipy as a dependency (and
`open3d`'s own wheel depends on `scikit-learn`, which itself depends on
scipy, so any environment with open3d resolved via pip carries scipy
transitively anyway). The scipy path is the one that actually runs.

When scipy genuinely is not importable, the fine ICP step delegates to
open3d's own `pipelines.registration.registration_icp` (point-to-plane) —
the same call `ai3dskin/eval/gtdist.py` already uses successfully in this
codebase — rather than re-driving a hand-rolled correspondence loop through
`open3d.geometry.KDTreeFlann.search_knn_vector_3d`. That per-point Python
binding was tried first and rejected: verified empirically (see git history
of this file) to return silently WRONG, non-deterministic nearest-neighbor
matches for a nontrivial fraction of queries on this platform — no exception,
just a wrong index — which is disqualifying for a step that gates a clinical
number. `_coarse_align`'s tiny 4-candidate scoring step uses a pure-numpy
brute-force nearest neighbor instead of a KD-tree at all (the point counts
there are small enough that a tree buys nothing), so it never depends on
either library. `KDTREE_BACKEND` reports which path scipy availability
picked, once, at import time, so a caller can log/report it without
re-deriving the check.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

try:
    from scipy.spatial import cKDTree as _CKDTree

    KDTREE_BACKEND = "scipy"
except ImportError:  # pragma: no cover — exercised only where scipy is absent
    _CKDTree = None
    try:
        import open3d as _o3d

        KDTREE_BACKEND = "open3d"
    except ImportError:  # pragma: no cover — both missing means nothing can run
        _o3d = None
        KDTREE_BACKEND = "none"


class RegistrationQualityError(RuntimeError):
    """Registration ran to convergence but the fit is too poor to trust for a
    clinical volume/distance claim — final RMS above gate or too few anchor
    correspondences agreed. Raised deliberately instead of returning a
    plausible-looking bad transform: an honest rejection here is what lets
    the caller report `ok=false` with a real reason instead of
    shipping numbers nobody should act on.
    """


# Defaults assume mesh vertices are in millimeters (depth-sensor pairs — the
# only pairs metric claims are allowed for). A caller registering
# a non-metric (e.g. vggt) pair must pass a gate scaled to that mesh's own
# units; this module has no way to know a unitless mesh's real scale.
DEFAULT_RMS_GATE_MM = 1.5
DEFAULT_INLIER_GATE = 0.5
_MAX_ICP_ITERATIONS = 50
_CORRESPONDENCE_TRIM = 0.9   # fraction of correspondences kept for each solve step
_MIN_ANCHOR_POINTS = 20


@dataclass(frozen=True)
class RegistrationResult:
    """Full diagnostics behind the `rigid_register()` tuple — used internally
    and by `compare.py`, which wants the backend/iteration count in its
    payload for debugging a bad comparison without re-running it."""

    R: np.ndarray
    t: np.ndarray
    rms: float
    inlier_frac: float
    iterations: int
    kdtree_backend: str
    n_anchor_base: int
    n_anchor_target: int

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        return self.R, self.t, self.rms, self.inlier_frac


class _KDTree:
    """scipy.spatial.cKDTree wrapper — the nearest-neighbor backend for the
    scipy path only (see the module docstring for why open3d's equivalent
    binding is not used here). `compare.py` also builds one of these
    directly for its own signed-distance search, so this stays the one
    place that construction lives.

    Raises immediately if scipy is not importable — callers on the open3d
    fallback path must not reach this class at all; see `_icp_via_open3d`
    and `_bruteforce_nn`."""

    def __init__(self, points: np.ndarray):
        if KDTREE_BACKEND != "scipy":
            raise RuntimeError(
                f"_KDTree requires scipy (backend is {KDTREE_BACKEND!r}) — "
                "the open3d/no-backend paths never construct one"
            )
        self._points = np.ascontiguousarray(points, dtype=np.float64)
        self._impl = _CKDTree(self._points)

    def query(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest neighbor of each row of `points` in the built set.
        Returns (distances, indices), each shape (M,)."""
        q = np.ascontiguousarray(points, dtype=np.float64)
        d, i = self._impl.query(q, k=1)
        return (
            np.atleast_1d(np.asarray(d, dtype=np.float64)),
            np.atleast_1d(np.asarray(i, dtype=np.int64)),
        )


_BRUTEFORCE_CHUNK = 256   # rows of the pairwise distance matrix per batch


def _bruteforce_nn(
    query_pts: np.ndarray, ref_pts: np.ndarray, *, chunk: int = _BRUTEFORCE_CHUNK
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbor of each row of `query_pts` in `ref_pts`, plain numpy
    pairwise distances — no tree, no backend dependency at all. Chunked over
    the query axis so a full-mesh call (tens of thousands of vertices on
    each side, `compare.py`'s fallback path) stays bounded (256 x 40,000 x 3
    float64 per batch is ~245MB, not the ~40GB an unchunked call would form)
    rather than fast at the cost of the container's memory. `_coarse_align`'s
    4-candidate scoring is small enough that chunking is a no-op there."""
    q = np.asarray(query_pts, dtype=np.float64)
    r = np.asarray(ref_pts, dtype=np.float64)
    n = len(q)
    dist = np.empty(n, dtype=np.float64)
    idx = np.empty(n, dtype=np.int64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        d2 = ((q[start:end, None, :] - r[None, :, :]) ** 2).sum(axis=2)
        local_idx = np.argmin(d2, axis=1)
        idx[start:end] = local_idx
        dist[start:end] = np.sqrt(d2[np.arange(end - start), local_idx])
    return dist, idx


def nearest_neighbor(query_pts: np.ndarray, ref_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-shot nearest neighbor of each row of `query_pts` against
    `ref_pts` — builds no reusable index, just answers a single query.
    `compare.py`'s whole-mesh signed-distance search uses this (there is
    only ever one query against that tree, so a throwaway index is fine);
    the ICP loop inside this module builds `_KDTree` directly instead
    because it re-queries the same base points every iteration. Same
    scipy-else-brute-force split as the rest of the module.
    """
    if KDTREE_BACKEND == "scipy":
        return _KDTree(ref_pts).query(query_pts)
    return _bruteforce_nn(query_pts, ref_pts)


def anchor_mask(verts: np.ndarray) -> np.ndarray:
    """Upper-face anchor region: forehead ∪ nose-bridge band.

    Heuristic, documented rather than learned (no landmarker dependency at
    this stage):
      * height_frac = normalized position along the mesh's own vertical (Y)
        bounding-box extent, 0 = lowest point, 1 = highest.
      * forehead  = height_frac >= 0.60 (top 40% of the mesh by height).
      * nose band = 0.30 <= height_frac <= 0.70 AND within 15% of the bbox
        width of the horizontal (X) centerline — the nose ridge runs through
        mid-face and this keeps cheeks/ears/jaw corners out without needing
        landmarks.
    The mask is evaluated per-mesh against ITS OWN bounding box, so it is
    stable under the small pose differences typical between two scans of the
    same person (the coarse alignment step handles the rest).
    """
    verts = np.asarray(verts, dtype=np.float64)
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    extent = hi - lo
    if extent[0] <= 0 or extent[1] <= 0:
        raise ValueError("degenerate mesh bounding box — cannot select an anchor region")

    height_frac = (verts[:, 1] - lo[1]) / extent[1]
    x_center = (lo[0] + hi[0]) / 2.0
    lateral_frac = np.abs(verts[:, 0] - x_center) / extent[0]

    forehead = height_frac >= 0.60
    nose_band = (height_frac >= 0.30) & (height_frac <= 0.70) & (lateral_frac <= 0.15)
    return forehead | nose_band


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted per-vertex normals, numpy-only (no mesh library needed).
    Shared with compare.py so ICP and the SDF sign use identical normals."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    # Cross-product magnitude is 2x the triangle area; summing it per vertex
    # is exactly area-weighted averaging without a separate normalize-then-
    # weight pass.
    face_normals = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], face_normals)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vn / norms


def face_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def vertex_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Third-of-triangle area per vertex — the standard cheap substitute for
    a true Voronoi area, good enough for a surface integral over a
    reasonably regular mesh (fusion output is remeshed/decimated, not raw
    scan noise). Shared with compare.py's volume integral."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    areas = face_areas(verts, faces) / 3.0
    out = np.zeros(len(verts), dtype=np.float64)
    for k in range(3):
        np.add.at(out, faces[:, k], areas)
    return out


def _pca_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid + principal axes (rows, descending variance) via SVD of the
    centered point cloud."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    return c, vt


def _coarse_align(
    base_full: np.ndarray, target_full: np.ndarray,
    base_anchor: np.ndarray, target_anchor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid + PCA-axis coarse init.

    PCA is run on the FULL mesh, not the anchor alone: the anchor patch
    (forehead + a thin nose band) is close to planar/linear and leaves the
    axis order/signs poorly conditioned on its own. The full face gives PCA
    real shape to lock onto; the anchor is reserved for the fine ICP step
    that actually produces the reported transform.

    SVD gives axis DIRECTIONS but not a consistent handedness, so every
    proper-rotation sign combination (4 of the 8 possible flips keep
    det=+1 — which 4 depends on the arbitrary handedness SVD happened to
    return for each cloud) is tried, and the one with the lowest mean
    squared nearest-neighbor distance on the ANCHOR points wins. Scored via
    `_bruteforce_nn`, not a KD-tree: 4 candidates x a few hundred anchor
    points is cheaper done directly than built as a tree, and it keeps this
    step independent of which backend (or neither) is available.
    """
    bc, vb = _pca_axes(base_full)
    tc, vt = _pca_axes(target_full)

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for signs in itertools.product((1.0, -1.0), repeat=3):
        s = np.diag(signs)
        r = vb.T @ s @ vt
        if np.linalg.det(r) < 0:
            continue  # reflection, not a rigid rotation — skip
        t = bc - r @ tc
        transformed = target_anchor @ r.T + t
        d, _ = _bruteforce_nn(transformed, base_anchor)
        score = float(np.mean(d**2))
        if best is None or score < best[0]:
            best = (score, r, t)

    if best is None:  # pragma: no cover — algebraically unreachable (4 of 8 always pass)
        raise RegistrationQualityError("coarse PCA alignment found no valid orientation")
    return best[1], best[2]


def _rodrigues(alpha: np.ndarray) -> np.ndarray:
    """Small rotation vector -> rotation matrix (exact, not the linearized
    I + [alpha]_x approximation — cheap to do exactly and avoids compounding
    error over many ICP iterations)."""
    theta = float(np.linalg.norm(alpha))
    if theta < 1e-12:
        return np.eye(3)
    axis = alpha / theta
    k = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)


def _icp_point_to_plane(
    base_pts: np.ndarray, base_normals: np.ndarray, target_pts: np.ndarray,
    r0: np.ndarray, t0: np.ndarray, *,
    max_iterations: int, correspondence_trim: float, inlier_distance: float,
) -> RegistrationResult:
    tree = _KDTree(base_pts)
    r, t = r0.copy(), t0.copy()
    prev_rms: float | None = None
    iterations_run = 0

    for iteration in range(max_iterations):
        iterations_run = iteration + 1
        transformed = target_pts @ r.T + t
        dist, idx = tree.query(transformed)
        matched_pts = base_pts[idx]
        matched_normals = base_normals[idx]
        residual = np.einsum("ij,ij->i", matched_normals, transformed - matched_pts)

        # Trim the worst correspondences for the SOLVE step only (a classic
        # trimmed-ICP outlier guard) — final rms/inlier_frac below are always
        # computed against the untrimmed, full correspondence set so trimming
        # can never inflate the reported quality.
        n_keep = max(6, int(len(dist) * correspondence_trim))
        keep = np.argsort(dist)[:n_keep]
        if len(keep) < 6:
            break

        p, n, r_res = transformed[keep], matched_normals[keep], residual[keep]
        # Point-to-plane linearization: for a small (alpha, t_delta),
        # n . ((alpha x p) + t_delta) = -residual  =>  [(p x n), n] . x = -residual
        a = np.hstack([np.cross(p, n), n])
        b = -r_res
        ata = a.T @ a + 1e-8 * np.eye(6)
        try:
            x = np.linalg.solve(ata, a.T @ b)
        except np.linalg.LinAlgError:
            break
        alpha, t_delta = x[:3], x[3:]
        r_delta = _rodrigues(alpha)
        r = r_delta @ r
        t = r_delta @ t + t_delta
        # Re-orthonormalize against numerical drift accumulated over iterations.
        u, _, vt = np.linalg.svd(r)
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            r = u @ vt

        cur_rms = float(np.sqrt(np.mean(dist[keep] ** 2)))
        if prev_rms is not None and abs(prev_rms - cur_rms) < 1e-5:
            break
        prev_rms = cur_rms

    transformed = target_pts @ r.T + t
    dist, _ = tree.query(transformed)
    inliers = dist <= inlier_distance
    inlier_frac = float(np.mean(inliers)) if len(dist) else 0.0
    rms = float(np.sqrt(np.mean(dist[inliers] ** 2))) if inliers.any() else float("inf")

    return RegistrationResult(
        R=r, t=t, rms=rms, inlier_frac=inlier_frac, iterations=iterations_run,
        kdtree_backend=KDTREE_BACKEND,
        n_anchor_base=len(base_pts), n_anchor_target=len(target_pts),
    )


def _icp_via_open3d(
    base_pts: np.ndarray, base_normals: np.ndarray, target_pts: np.ndarray,
    r0: np.ndarray, t0: np.ndarray, *,
    max_iterations: int, inlier_distance: float,
) -> RegistrationResult:
    """Fine ICP refinement when scipy is unavailable: delegate to open3d's
    own `registration_icp` (point-to-plane) instead of a hand-rolled
    correspondence loop — see the module docstring for why. Same pattern
    `ai3dskin/eval/gtdist.py` already uses in this codebase."""
    reg = _o3d.pipelines.registration

    base_pcd = _o3d.geometry.PointCloud(_o3d.utility.Vector3dVector(
        np.ascontiguousarray(base_pts, dtype=np.float64)))
    base_pcd.normals = _o3d.utility.Vector3dVector(
        np.ascontiguousarray(base_normals, dtype=np.float64))
    target_pcd = _o3d.geometry.PointCloud(_o3d.utility.Vector3dVector(
        np.ascontiguousarray(target_pts, dtype=np.float64)))

    init = np.eye(4)
    init[:3, :3] = r0
    init[:3, 3] = t0

    # open3d aligns SOURCE onto TARGET; our target_pts is the thing being
    # moved onto base_pts, so it is open3d's "source" here.
    result = reg.registration_icp(
        target_pcd, base_pcd, inlier_distance, init,
        reg.TransformationEstimationPointToPlane(),
        reg.ICPConvergenceCriteria(max_iteration=max_iterations),
    )
    t_final = np.asarray(result.transformation)
    r = t_final[:3, :3]
    t = t_final[:3, 3]
    # open3d reports inlier_rmse == 0.0 when fitness == 0 (no correspondences
    # within max_correspondence_distance) rather than an undefined value —
    # normalize that to inf so it reads as "no fit", matching the scipy path.
    fitness = float(result.fitness)
    rms = float(result.inlier_rmse) if fitness > 0 else float("inf")

    return RegistrationResult(
        R=r, t=t, rms=rms, inlier_frac=fitness,
        # open3d's ICPConvergenceCriteria does not report how many
        # iterations it actually ran — this is the ceiling passed in, not a
        # measured count.
        iterations=max_iterations,
        kdtree_backend=KDTREE_BACKEND,
        n_anchor_base=len(base_pts), n_anchor_target=len(target_pts),
    )


def register_full(
    base_verts: np.ndarray, base_faces: np.ndarray,
    target_verts: np.ndarray, target_faces: np.ndarray, *,
    rms_gate_mm: float = DEFAULT_RMS_GATE_MM,
    inlier_gate: float = DEFAULT_INLIER_GATE,
    inlier_distance_mm: float | None = None,
    max_iterations: int = _MAX_ICP_ITERATIONS,
    correspondence_trim: float = _CORRESPONDENCE_TRIM,
) -> RegistrationResult:
    """Full diagnostics version of `rigid_register` — same computation, richer
    return. `rigid_register` is the contract callers outside this module use;
    `compare.py` uses this one so it can carry the backend/iteration count
    into its own payload without a second registration run."""
    base_verts = np.asarray(base_verts, dtype=np.float64)
    target_verts = np.asarray(target_verts, dtype=np.float64)
    base_faces = np.asarray(base_faces, dtype=np.int64)
    target_faces = np.asarray(target_faces, dtype=np.int64)
    if inlier_distance_mm is None:
        inlier_distance_mm = rms_gate_mm

    base_mask = anchor_mask(base_verts)
    target_mask = anchor_mask(target_verts)
    n_base_anchor = int(base_mask.sum())
    n_target_anchor = int(target_mask.sum())
    if n_base_anchor < _MIN_ANCHOR_POINTS or n_target_anchor < _MIN_ANCHOR_POINTS:
        raise RegistrationQualityError(
            f"anchor region too small to register reliably "
            f"(base={n_base_anchor}, target={n_target_anchor} points, "
            f"need >={_MIN_ANCHOR_POINTS} each)"
        )

    base_anchor_pts = base_verts[base_mask]
    target_anchor_pts = target_verts[target_mask]
    base_anchor_normals = vertex_normals(base_verts, base_faces)[base_mask]

    r0, t0 = _coarse_align(base_verts, target_verts, base_anchor_pts, target_anchor_pts)
    if KDTREE_BACKEND == "scipy":
        result = _icp_point_to_plane(
            base_anchor_pts, base_anchor_normals, target_anchor_pts, r0, t0,
            max_iterations=max_iterations, correspondence_trim=correspondence_trim,
            inlier_distance=inlier_distance_mm,
        )
    elif KDTREE_BACKEND == "open3d":
        result = _icp_via_open3d(
            base_anchor_pts, base_anchor_normals, target_anchor_pts, r0, t0,
            max_iterations=max_iterations, inlier_distance=inlier_distance_mm,
        )
    else:
        raise RegistrationQualityError(
            "neither scipy nor open3d is importable — no ICP backend available"
        )

    if result.rms > rms_gate_mm or result.inlier_frac < inlier_gate:
        raise RegistrationQualityError(
            f"registration quality gate failed: rms={result.rms:.3f} "
            f"(gate {rms_gate_mm}), inlier_frac={result.inlier_frac:.2f} "
            f"(gate {inlier_gate}) after {result.iterations} ICP iterations "
            f"[{KDTREE_BACKEND} backend, anchor points base={n_base_anchor} "
            f"target={n_target_anchor}]"
        )
    return result


def rigid_register(
    base_verts: np.ndarray, base_faces: np.ndarray,
    target_verts: np.ndarray, target_faces: np.ndarray, *,
    rms_gate_mm: float = DEFAULT_RMS_GATE_MM,
    inlier_gate: float = DEFAULT_INLIER_GATE,
    inlier_distance_mm: float | None = None,
    max_iterations: int = _MAX_ICP_ITERATIONS,
    correspondence_trim: float = _CORRESPONDENCE_TRIM,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Rigid-register `target` onto `base`.

    Coarse init: centroid + PCA axis alignment on the full meshes. Fine:
    point-to-plane ICP restricted to the upper-face anchor region (forehead +
    nose bridge — see `anchor_mask`).

    Returns `(R, t, rms, inlier_frac)` where the transform is applied as
    `target_verts @ R.T + t` to land TARGET in BASE's coordinate frame.
    `rms` is the inlier RMS Euclidean nearest-neighbor distance in the same
    units as the input vertices (mm for depth-sensor pairs); `inlier_frac` is
    the fraction of anchor correspondences within `inlier_distance_mm`
    (defaults to `rms_gate_mm`) of their match.

    Raises `RegistrationQualityError` — not a silent bad transform — when the
    final fit misses either gate. Meshes are assumed millimeter-scale by the
    default gate; a caller registering a non-metric pair must pass a gate
    scaled to that mesh's own units.
    """
    return register_full(
        base_verts, base_faces, target_verts, target_faces,
        rms_gate_mm=rms_gate_mm, inlier_gate=inlier_gate,
        inlier_distance_mm=inlier_distance_mm, max_iterations=max_iterations,
        correspondence_trim=correspondence_trim,
    ).as_tuple()
