# SPDX-License-Identifier: Apache-2.0
"""Part-IoU: does the reconstructed mesh's mouth/eyes land where the photo's
own parser says they are? (3DDFA-V3's Part-IoU benchmark — Table 1 of
arXiv 2312.00311 — adapted from a training benchmark to per-scan QC.)

Motivation: one test reconstruction showed a closed mouth ~11 mm open and
every scalar that could have said so went unread. This module turns part placement into a number the summary carries.

Inputs are the run's own preprocess artifacts (mv_image/uv/mask/parts under
the recon base dir) plus result.ply and the upstream assets dir. Upstream
inference does not export its cameras, so each view's pinhole camera is
re-fitted HERE from the same UV↔template correspondence the pipeline itself uses (KNN
in UV space): a RANSAC seed, a seeded focal+pose refinement and an iterated
reprojection trim (see `fit_view_camera`). That makes this evaluator
independent of reconstruction internals — it can score any past run whose
debug artifacts were kept, and its cameras cannot silently inherit a BA bug.

The same fit is what `texturing/photoproject.fit_pose_camera` uses for the
photo-projective texture pass, so this module is a bake source
(`texturing/version.TEXTURE_SOURCE_FILES`): a change here changes pixels.

Caveat by construction: the camera fit trusts the UV predictor GLOBALLY
(RANSAC + trimming shield it from local corruption — the eye/mouth errors
this metric exists to measure, and the mirrored far cheek a turned face
produces). A view whose fit is poor is dropped and disclosed, never guessed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Class channels persisted beside the upstream preprocess output (facer
# farl/celebm/448 indices — see ai3dskin.recon.parts.PART_CHANNELS): target
# classes per evaluated part.
PART_TARGETS: dict[str, tuple[str, ...]] = {
    "mouth": ("ulip", "llip", "imouth"),
    "left_eye": ("le",),
    "right_eye": ("re",),
}
PROB_THRESH = 0.5
MIN_PAIRS = 100          # below this a view's camera cannot be trusted
MAX_RMS_PX = 10.0        # post-trim reprojection rms gate
MIN_PART_PX = 8          # visible projected vertices needed to rasterize

# ---- camera fit robustness (see fit_view_camera) ---------------------------
#
# The correspondences are the UV predictor's, so a wrong prediction is a
# CONFIDENT wrong 2D↔3D pair, not noise — and how many there are is a property
# of the face, not of the capture. On one real scan ~27% of the
# left view's pairs were wrong, the single median trim kept all of them, and
# the fit reported 155.5 px. The whole photo-projective pass was skipped, so
# every layer front-projected and smeared across the side of the head.
RANSAC_PX = 12.0         # agreement radius for the seed hypothesis (518 px crop)
RANSAC_ITERS = 2000
TRIM_PASSES = 4          # iterated 3·median trims after the seed
MIN_INLIER_FRAC = 0.30   # survivors / given — a fit that "explains" less is a guess
# A pinhole camera is physical only if every mesh vertex sits IN FRONT of it
# and its focal length is one a face crop could have. cv2 checks neither:
# calibrateCamera's own initial pose for a near-planar point set is the
# MIRROR solution as often as the real one, and projectPoints divides by z
# without caring about its sign — so a camera behind the head, every point
# at negative depth and a focal length of 58 000 px still reports rms 6.9 px
# and walks through the gate. Measured on that scan's pose 1: the RANSAC seed
# was a correct camera (fx 622, silhouette IoU 0.84) and the intrinsics refit
# flipped it. The bounds are deliberately loose: they only have to exclude
# that degenerate branch (true focals here measure 1.7–2.3× the crop size).
FX_BOUNDS = (0.3, 5.0)   # × crop size
# Share of the fitted points that must sit in front of the camera. Not 100%:
# one stray reconstructed vertex behind the lens must not reject a correct
# camera, and the mirror solution this guards against puts EVERY point
# behind it (0% on both real scans where it occurred), so the margin costs
# nothing.
MIN_FRONT_FRAC = 0.995


# ── mesh side ────────────────────────────────────────────────────────────────

def part_vertex_sets(assets_dir: Path, F: np.ndarray) -> dict[str, np.ndarray]:
    """Vertex ids per part on the WORKING topology: closure loops (proven
    reproduction; eyes BASE-indexed, mouth _refine — ai3dskin.recon.topology
    handles the split) grown by a small BFS ring."""
    from ai3dskin.recon.topology import closure_loops_in_result, k_ring

    loops = closure_loops_in_result(assets_dir, F)
    n = int(F.max()) + 1
    return {
        "mouth": k_ring(F, np.asarray(loops["mouth"]), 2, n),
        "left_eye": k_ring(F, np.asarray(loops["left_eye"]), 1, n),
        "right_eye": k_ring(F, np.asarray(loops["right_eye"]), 1, n),
    }


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-12)


# ── camera side ──────────────────────────────────────────────────────────────

def correspondences(uv_map: np.ndarray, mask: np.ndarray, vert_uvs: np.ndarray,
                    V: np.ndarray, *, max_pairs: int = 4000,
                    uv_eps: float = 0.015, seed: int = 0,
                    min_pairs: int = MIN_PAIRS
                    ) -> tuple[np.ndarray, np.ndarray] | None:
    """2D↔3D pairs: masked pixel → its predicted UV → nearest template vertex
    (the pipeline's own correspondence, one direction reversed) → that
    vertex's 3D position. Returns (px (N,2), X (N,3)) or None."""
    from scipy.spatial import cKDTree

    ys, xs = np.where(mask > 0.5)
    if len(ys) == 0:
        return None
    if len(ys) > max_pairs:
        sel = np.random.default_rng(seed).choice(len(ys), max_pairs, replace=False)
        ys, xs = ys[sel], xs[sel]
    puv = uv_map[ys, xs, :2].astype(np.float64)
    d, idx = cKDTree(vert_uvs).query(puv)
    keep = d < uv_eps
    if keep.sum() < min_pairs:
        return None
    px = np.stack([xs[keep] + 0.5, ys[keep] + 0.5], axis=1).astype(np.float64)
    return px, V[idx[keep]]


def _pinhole(f: float, size: int) -> np.ndarray:
    """Centred, square-pixel intrinsics for a `size`² crop at focal `f`."""
    return np.array([[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]],
                    np.float64)


def _reproj(px: np.ndarray, X: np.ndarray, f: float, rvec: np.ndarray,
            tvec: np.ndarray, size: int) -> np.ndarray:
    """Per-pair reprojection error in pixels."""
    import cv2

    proj, _ = cv2.projectPoints(X, rvec, tvec, _pinhole(f, size), None)
    return np.linalg.norm(proj.reshape(-1, 2) - px, axis=1)


def _is_physical(f: float, rvec: np.ndarray, tvec: np.ndarray, X: np.ndarray,
                 size: int) -> bool:
    """(Almost) every point in front of the camera, focal inside FX_BOUNDS."""
    import cv2

    if not (FX_BOUNDS[0] * size <= f <= FX_BOUNDS[1] * size):
        return False
    R, _ = cv2.Rodrigues(rvec)
    z = (X @ R.T + tvec.reshape(1, 3))[:, 2]
    return bool(np.mean(z > 0.0) >= MIN_FRONT_FRAC)


def _refine(px: np.ndarray, X: np.ndarray, f: float, rvec: np.ndarray,
            tvec: np.ndarray, size: int
            ) -> tuple[float, np.ndarray, np.ndarray]:
    """Joint (focal, pose) least squares FROM A SEED.

    Why not cv2.calibrateCamera: it chooses its own starting pose, and for a
    face — a near-planar point set under weak perspective — that initial
    pose is the mirror-image camera about as often as the true one. Once it
    starts in the wrong basin it converges there and reports a small rms.
    Seeding from a pose that was scored by AGREEMENT (RANSAC) and refining
    locally keeps the solve in the physical basin; on that real pose this
    lands on fx 879 / camera 0.89 units out — the same optimum
    calibrateCamera finds from the one initial guess that happens to work.
    Focal is optimised in log space so the step size is scale-free.
    """
    from scipy.optimize import least_squares

    def residual(p: np.ndarray) -> np.ndarray:
        return _reproj(px, X, float(np.exp(p[0])), p[1:4], p[4:7], size)

    p0 = np.concatenate([[np.log(f)], np.asarray(rvec, np.float64).ravel(),
                         np.asarray(tvec, np.float64).ravel()])
    sol = least_squares(residual, p0, method="trf", x_scale="jac",
                        max_nfev=200)
    return float(np.exp(sol.x[0])), sol.x[1:4].copy(), sol.x[4:7].copy()


def fit_view_camera(px: np.ndarray, X: np.ndarray, size: int = 518
                    ) -> dict[str, Any]:
    """Single-view pinhole fit (f + pose; principal point centred, no
    distortion) robust to a heavily contaminated correspondence set.
    Raises on unusable fits — a view whose camera cannot be trusted is
    dropped and disclosed by the caller, never guessed.

    Shape of the solve, and why each step is there:

    1. **Seed by agreement** — `solvePnPRansac` (EPnP, focal fixed at a
       neutral guess). RANSAC scores a hypothesis by how many pairs agree
       with it, so its breakdown point does not fall away as contamination
       rises. A median trim's does: once a quarter of the pairs are wrong,
       the median that sets the trim threshold is itself pulled up by the
       outliers, `3·median` spans the whole residual range, and the trim
       removes nothing (155.5 px on the real scan above). Fail-open: if RANSAC finds
       no hypothesis the whole set seeds the refinement, as before.
    2. **Refine from the seed** — focal and pose jointly, by local least
       squares (`_refine`), never by `calibrateCamera` choosing its own
       start (see `_refine` for the mirror-solution failure that causes).
    3. **Iterate the trim** from a set the outliers no longer dominate,
       re-refining from the previous solution each pass.
    4. **Gate**: rms, the share of input pairs the camera explains
       (`MIN_INLIER_FRAC` — iterating a trim is a new degree of freedom, and
       a hopeless fit can reach a low rms by discarding everything it
       cannot explain), and physical plausibility (`_is_physical` — every
       mesh vertex in front of the camera, focal inside `FX_BOUNDS`). The
       last gate is what cv2's own rms cannot provide: `projectPoints` is
       sign-blind in depth, so a mirror camera reprojects "well".
    """
    import cv2

    px = np.asarray(px, np.float64)
    X = np.asarray(X, np.float64)
    n_given = len(px)
    if n_given < MIN_PAIRS:
        raise ValueError(f"too few correspondences: {n_given}")

    f0 = 1.2 * size
    idx = np.arange(n_given)
    rvec = tvec = None
    try:
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            X.reshape(-1, 1, 3), px.reshape(-1, 1, 2), _pinhole(f0, size), None,
            reprojectionError=RANSAC_PX, iterationsCount=RANSAC_ITERS,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if ok and inliers is not None and len(inliers) >= MIN_PAIRS:
            idx = inliers.ravel().astype(np.int64)
            rvec, tvec = rv.ravel(), tv.ravel()
    except cv2.error:
        pass
    if rvec is None:
        # No agreement-scored seed: start from a plain PnP on everything.
        # An unphysical start would only be refined deeper into its basin,
        # so it is refused here rather than gated later.
        try:
            ok, rv, tv = cv2.solvePnP(X.reshape(-1, 1, 3), px.reshape(-1, 1, 2),
                                      _pinhole(f0, size), None,
                                      flags=cv2.SOLVEPNP_EPNP)
        except cv2.error as e:
            raise ValueError(f"camera fit found no usable seed: {e}") from e
        if not ok:
            raise ValueError("camera fit found no usable seed")
        rvec, tvec = rv.ravel(), tv.ravel()
    if not _is_physical(f0, rvec, tvec, X, size):
        raise ValueError("camera fit seed is unphysical (mesh behind the camera)")

    f = f0
    for _ in range(TRIM_PASSES):
        f, rvec, tvec = _refine(px[idx], X[idx], f, rvec, tvec, size)
        res = _reproj(px[idx], X[idx], f, rvec, tvec, size)
        keep = res < max(3.0 * float(np.median(res)), 8.0)
        if keep.all() or keep.sum() < MIN_PAIRS:
            break
        idx = idx[keep]
    else:
        # Every pass trimmed something: the last survivors have not been
        # refit yet, and the camera returned must be the one fitted to the
        # set its rms is reported on.
        f, rvec, tvec = _refine(px[idx], X[idx], f, rvec, tvec, size)
        res = _reproj(px[idx], X[idx], f, rvec, tvec, size)

    rms = float(np.sqrt((res ** 2).mean()))
    if rms > MAX_RMS_PX:
        raise ValueError(f"camera fit rms {rms:.1f}px exceeds {MAX_RMS_PX}")
    frac = len(idx) / float(n_given)
    if frac < MIN_INLIER_FRAC:
        raise ValueError(
            f"camera fit explains only {frac:.0%} of {n_given} correspondences "
            f"(min {MIN_INLIER_FRAC:.0%})")
    if not _is_physical(f, rvec, tvec, X, size):
        raise ValueError(
            f"camera fit is unphysical (fx {f:.0f}px, or mesh behind the camera)")
    return {"K": _pinhole(f, size), "rvec": rvec.reshape(3, 1),
            "tvec": tvec.reshape(3, 1), "rms": rms, "n_used": len(idx),
            "inlier_frac": round(frac, 4)}


def project_visible(V_part: np.ndarray, N_part: np.ndarray, cam: dict[str, Any]
                    ) -> np.ndarray:
    """Project part vertices, keeping only those whose normal faces the
    camera. Returns (M,2) pixel coordinates."""
    import cv2

    R, _ = cv2.Rodrigues(cam["rvec"])
    Xc = V_part @ R.T + cam["tvec"].reshape(1, 3)
    Nc = N_part @ R.T
    toward_cam = -Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    vis = (Nc * toward_cam).sum(axis=1) > 0.0
    if vis.sum() == 0:
        return np.empty((0, 2))
    proj, _ = cv2.projectPoints(V_part[vis], cam["rvec"], cam["tvec"],
                                cam["K"], None)
    return proj.reshape(-1, 2)


# ── the metric ───────────────────────────────────────────────────────────────

def rasterize_hull(px: np.ndarray, size: int) -> np.ndarray:
    """Convex-hull region mask of projected part points (lips/eye regions are
    convex enough at this granularity)."""
    import cv2

    m = np.zeros((size, size), np.uint8)
    if len(px) < 3:
        return m.astype(bool)
    hull = cv2.convexHull(px.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float | None:
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return None
    return float(np.logical_and(a, b).sum() / union)


def target_mask(parts_npz: dict[str, np.ndarray], classes: tuple[str, ...]
                ) -> np.ndarray | None:
    names = [str(n) for n in parts_npz["names"]]
    idx = [names.index(c) for c in classes if c in names]
    if not idx:
        return None
    probs = parts_npz["probs"][idx].astype(np.float32)
    return probs.max(axis=0) >= PROB_THRESH


def evaluate(base: Path, result_ply: Path, assets_dir: Path,
             *, size: int = 518) -> dict[str, Any]:
    """Score one run. Per view: fit camera, project each part, IoU against
    the parser's classes. Eyes are scored under both label assignments and
    the better one is reported (the pkl's left/right and the parser's le/re
    conventions are independent — a fixed swap is legitimate, a per-view
    swap would be cheating, so the assignment is chosen globally)."""
    import open3d as o3d

    from ai3dskin.texturing.flame_uv import result_vertex_uvs

    mesh = o3d.io.read_triangle_mesh(str(result_ply))
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles).astype(np.int64)
    vert_uvs = result_vertex_uvs(assets_dir, F)
    parts = part_vertex_sets(assets_dir, F)
    normals = vertex_normals(V, F)

    stems = sorted(p.stem for p in (base / "mask").glob("*.npy"))
    views: dict[str, Any] = {}
    # accumulated intersections/unions per (part, assignment) for the swap vote
    per_part_ious: dict[str, list[float]] = {p: [] for p in PART_TARGETS}
    swapped_eye_ious: dict[str, list[float]] = {"left_eye": [], "right_eye": []}

    for stem in stems:
        row: dict[str, Any] = {}
        try:
            mask = np.load(base / "mask" / f"{stem}.npy")
            uv_map = np.load(base / "uv" / f"{stem}_uv.npy")
            if uv_map.shape[:2] != mask.shape:
                # Pixel3DMM predicts at 512²; the pipeline works in VGGT's
                # 518² — mirror load_data's bilinear resize exactly.
                import cv2

                uv_map = cv2.resize(uv_map, (mask.shape[1], mask.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
            pairs = correspondences(uv_map, mask, vert_uvs, V)
            if pairs is None:
                raise ValueError("no usable UV correspondences")
            cam = fit_view_camera(*pairs, size=size)
            row["cam_rms_px"] = round(cam["rms"], 2)
        except Exception as e:  # noqa: BLE001 — a view drops, never the metric
            views[stem] = {"skipped": f"{type(e).__name__}: {e}"}
            continue

        parts_file = base / "parts" / f"{stem}.npz"
        if not parts_file.exists():
            views[stem] = {**row, "skipped": "no parts channels saved"}
            continue
        pz = dict(np.load(parts_file, allow_pickle=False))

        region_px = {p: project_visible(V[ids], normals[ids], cam)
                     for p, ids in parts.items()}
        for part, classes in PART_TARGETS.items():
            tgt = target_mask(pz, classes)
            if tgt is None or not tgt.any():
                row[part] = {"iou": None, "target_px": 0}
                continue
            px = region_px[part]
            if len(px) < MIN_PART_PX:
                row[part] = {"iou": None, "target_px": int(tgt.sum()),
                             "note": "part not visible in view"}
                continue
            pred = rasterize_hull(px, size)
            v = iou(pred, tgt)
            row[part] = {"iou": None if v is None else round(v, 3),
                         "target_px": int(tgt.sum())}
            if v is not None:
                per_part_ious[part].append(v)
            # swap vote: score this eye's region against the OTHER label
            if part in ("left_eye", "right_eye"):
                other = ("le",) if part == "right_eye" else ("re",)
                tgt2 = target_mask(pz, other)
                if tgt2 is not None and tgt2.any():
                    v2 = iou(pred, tgt2)
                    if v2 is not None:
                        swapped_eye_ious[part].append(v2)
        views[stem] = row

    mean_as_labeled = {p: (round(float(np.mean(v)), 3) if v else None)
                       for p, v in per_part_ious.items()}
    swap_gain = (np.mean(swapped_eye_ious["left_eye"] + swapped_eye_ious["right_eye"])
                 if (swapped_eye_ious["left_eye"] or swapped_eye_ious["right_eye"])
                 else None)
    as_is = (np.mean(per_part_ious["left_eye"] + per_part_ious["right_eye"])
             if (per_part_ious["left_eye"] or per_part_ious["right_eye"]) else None)
    eye_label_swap = bool(swap_gain is not None and as_is is not None
                          and swap_gain > as_is + 0.05)
    if eye_label_swap:
        mean_as_labeled["left_eye"] = (round(float(np.mean(swapped_eye_ious["left_eye"])), 3)
                                       if swapped_eye_ious["left_eye"] else None)
        mean_as_labeled["right_eye"] = (round(float(np.mean(swapped_eye_ious["right_eye"])), 3)
                                        if swapped_eye_ious["right_eye"] else None)

    out = {"mean_iou": mean_as_labeled, "eye_label_swap": eye_label_swap,
           "views": views,
           "config": {"prob_thresh": PROB_THRESH, "region": "loop+k-ring hull",
                      "cameras": "uv-pnp refit",
                      "note": ("hull-vs-band IoU DIPS on properly closed "
                               "mouths (thinner projected region) — "
                               "gap_before + clay are the primary geometry "
                               "signals; IoU tracks gross placement")}}
    logger.info("part-iou", extra={"mean_iou": mean_as_labeled,
                                   "eye_label_swap": eye_label_swap})
    return out
