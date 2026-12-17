# SPDX-License-Identifier: Apache-2.0
"""Closed-eye texture decal: paste the photo's REAL closed-eye appearance
over the atlas region the UV-splat cannot be trusted to texture.

The UV predictor is weakest exactly at the eyes (upstream's own admission —
its fissure tracks collapse on closed lids), so splatted texels there smear:
duplicated lash lines, sclera tones on skin. But the PHOTO is ground truth,
and the splat's own correspondences are reliable in the ANNULUS around the
eye (brow, nose bridge, upper cheek). So per eye:

  1. collect (atlas → photo) correspondences from the front pose's dense UV
     field, restricted to the annulus;
  2. fit a local affine (least squares, one outlier-trim pass) — locally the
     face is nearly planar and the pose frontal, so affine is enough;
  3. EXTRAPOLATE that mapping inward and resample the photo directly for
     every texel of the eye patch, feather-blended at the border.

The closed lid, lashes and crease arrive as one coherent patch. Because all
channels of a pose share the camera frame, ONE fit per eye serves every
mode's front image. Fail-open by design: a bad fit (few samples, high
residual) skips that eye and says so — a smeared eye beats a wrong paste.

Pure data-in/data-out: callers supply ring UVs, the UV field, and images;
no asset IO here.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Patch sizing, in units of the ring hull's diagonal: the smear extends past
# the lid margin, so the pasted patch must too.
PAD_FRAC = 0.45          # hull → patch growth
ANNULUS_GAP_FRAC = 0.18  # clearance between patch edge and the sample band
ANNULUS_WIDTH_FRAC = 0.60   # sample band width
FEATHER_FRAC = 0.18      # blend band width at the patch border
MIN_SAMPLES = 500
MAX_RESIDUAL_FRAC = 0.012     # of the crop side — affine must fit this well


def fit_affine(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Least-squares affine src→dst with ONE trim pass (drop residuals >3×
    median, refit). Returns (2×3 matrix, median residual, samples used)."""
    def solve(s, d):
        A = np.hstack([s, np.ones((len(s), 1))])
        M, *_ = np.linalg.lstsq(A, d, rcond=None)
        r = np.linalg.norm(A @ M - d, axis=1)
        return M.T, r

    M, r = solve(src, dst)
    keep = r <= max(3 * np.median(r), 1e-9)
    if keep.sum() >= max(MIN_SAMPLES // 2, 3) and keep.sum() < len(src):
        M, r = solve(src[keep], dst[keep])
        return M, float(np.median(r)), int(keep.sum())
    return M, float(np.median(r)), int(len(src))


def _quad_features(pts: np.ndarray, scale: float) -> np.ndarray:
    """[1, x, y, x², xy, y²] on coordinates normalized by `scale` — the raw
    atlas range (0..4095) squared would wreck lstsq conditioning."""
    x, y = pts[:, 0] / scale, pts[:, 1] / scale
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


def fit_mapping(src: np.ndarray, dst: np.ndarray, scale: float):
    """Quadratic src→dst fit with one trim pass, affine fallback if it is
    somehow worse (degenerate sample geometry). The face around an eye is
    CURVED: measured on a real scan, an affine over the annulus left a 44px
    median residual — real UV-field curvature, not noise. Returns
    (predict(pts)->(n,2), median residual, samples used, model name)."""
    def solve(s, d):
        A = _quad_features(s, scale)
        W, *_ = np.linalg.lstsq(A, d, rcond=None)
        r = np.linalg.norm(A @ W - d, axis=1)
        return W, r

    W, r = solve(src, dst)
    keep = r <= max(3 * np.median(r), 1e-9)
    used = len(src)
    if keep.sum() >= max(MIN_SAMPLES // 2, 6) and keep.sum() < len(src):
        W, r = solve(src[keep], dst[keep])
        used = int(keep.sum())
    med_q = float(np.median(r))

    M_a, med_a, used_a = fit_affine(src, dst)
    if med_a < med_q:
        return (lambda pts: np.hstack([pts, np.ones((len(pts), 1))]) @ M_a.T,
                med_a, used_a, "affine")
    return (lambda pts: _quad_features(pts, scale) @ W,
            med_q, used, "quadratic")


def _hull_mask(pts_px: np.ndarray, S: int, grow_px: float) -> np.ndarray:
    import cv2

    m = np.zeros((S, S), np.uint8)
    hull = cv2.convexHull(pts_px.astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1)
    if grow_px > 0:
        r = max(1, int(round(grow_px)))
        m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return m.astype(bool)


def eye_zones(ring_uvs: np.ndarray, S: int) -> dict[str, np.ndarray] | None:
    """Atlas-space zones for one eye from its boundary-ring UVs:
    {'patch', 'annulus', 'alpha'} — alpha is the feathered blend weight of
    the patch (1 inside, →0 across FEATHER at the border)."""
    import cv2

    pts = np.stack([ring_uvs[:, 0] * (S - 1),
                    (1.0 - ring_uvs[:, 1]) * (S - 1)], axis=1)
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    if diag < 4:
        return None
    pad = diag * PAD_FRAC
    patch = _hull_mask(pts, S, pad)
    inner_a = _hull_mask(pts, S, pad + diag * ANNULUS_GAP_FRAC)
    outer_a = _hull_mask(pts, S, pad + diag * (ANNULUS_GAP_FRAC + ANNULUS_WIDTH_FRAC))
    annulus = outer_a & ~inner_a
    feather = max(2.0, diag * FEATHER_FRAC)
    dist = cv2.distanceTransform(patch.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(dist / feather, 0.0, 1.0)
    alpha[~patch] = 0.0
    return {"patch": patch, "annulus": annulus, "alpha": alpha.astype(np.float32)}


def correspondences(uv_field: np.ndarray, mask: np.ndarray, s: int, S: int,
                    zone: np.ndarray, max_samples: int = 20000
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(atlas px, photo px) pairs from the dense UV field, restricted to
    photo pixels whose atlas position lands in `zone`. Photo coords are in
    the s×s center-crop frame every mode shares."""
    import cv2

    uv = cv2.resize(uv_field.astype(np.float32), (s, s),
                    interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(np.asarray(mask, np.float32), (s, s),
                   interpolation=cv2.INTER_LINEAR) > 0.5
    u, v = uv[..., 0], uv[..., 1]
    valid = m & (u > 0) & (u < 1) & (v > 0) & (v < 1)
    col = (u * (S - 1)).astype(np.int64).clip(0, S - 1)
    row = ((1.0 - v) * (S - 1)).astype(np.int64).clip(0, S - 1)
    sel = valid & zone[row, col]
    ys, xs = np.nonzero(sel)
    if len(ys) > max_samples:
        step = len(ys) // max_samples + 1
        ys, xs = ys[::step], xs[::step]
    atlas = np.stack([col[ys, xs], row[ys, xs]], axis=1).astype(np.float64)
    photo = np.stack([xs, ys], axis=1).astype(np.float64)
    return atlas, photo


def apply_decals(
    atlases_raw: dict[str, np.ndarray],    # slug → S×S×3 uint8, MUTATED
    ring_uvs_per_eye: list[np.ndarray],    # per eye: (m, 2) template UVs
    uv_field: np.ndarray,                  # front pose 512² UV field
    mask_field: np.ndarray,                # front pose face mask
    front_crops: dict[str, np.ndarray],    # slug → s×s×3 uint8 RGB center-crop
    S: int,
) -> tuple[np.ndarray, dict]:
    """Paste every mode's front-photo eye patches into its atlas. Returns
    (decal_mask S×S bool, report for texture_set)."""
    import cv2

    if not front_crops:
        return np.zeros((S, S), bool), {"applied": 0, "reason": "no front crops"}
    s = next(iter(front_crops.values())).shape[0]

    decal_mask = np.zeros((S, S), bool)
    eyes_report = []
    for ring_uvs in ring_uvs_per_eye:
        zones = eye_zones(ring_uvs, S)
        if zones is None:
            eyes_report.append({"applied": False, "reason": "degenerate ring uvs"})
            continue
        atlas_pts, photo_pts = correspondences(
            uv_field, mask_field, s, S, zones["annulus"])
        if len(atlas_pts) < MIN_SAMPLES:
            eyes_report.append({"applied": False, "reason": f"samples={len(atlas_pts)}"})
            continue
        predict, med_res, used, model = fit_mapping(atlas_pts, photo_pts, float(S))
        if med_res > MAX_RESIDUAL_FRAC * s:
            eyes_report.append({"applied": False, "model": model,
                                "reason": f"residual={med_res:.1f}px"})
            continue

        rows, cols = np.nonzero(zones["patch"])
        r0, r1 = rows.min(), rows.max() + 1
        c0, c1 = cols.min(), cols.max() + 1
        gc, gr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        pts = np.stack([gc.ravel(), gr.ravel()], axis=1).astype(np.float64)
        photo = predict(pts)
        map_x = photo[:, 0].reshape(gr.shape).astype(np.float32)
        map_y = photo[:, 1].reshape(gr.shape).astype(np.float32)
        inb = ((map_x >= 0) & (map_x <= s - 1) &
               (map_y >= 0) & (map_y <= s - 1))
        alpha = zones["alpha"][r0:r1, c0:c1] * inb
        for slug, crop in front_crops.items():
            samp = cv2.remap(crop, map_x, map_y, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
            dst = atlases_raw[slug][r0:r1, c0:c1].astype(np.float32)
            blended = alpha[..., None] * samp.astype(np.float32) + \
                (1 - alpha[..., None]) * dst
            atlases_raw[slug][r0:r1, c0:c1] = np.clip(
                np.round(blended), 0, 255).astype(np.uint8)
        decal_mask[r0:r1, c0:c1] |= alpha > 0.02
        eyes_report.append({"applied": True, "samples": int(used),
                            "model": model, "residual_px": round(med_res, 2)})

    report = {"applied": sum(1 for e in eyes_report if e.get("applied")),
              "eyes": eyes_report, "modes": sorted(front_crops)}
    logger.info("eye decals", extra=report)
    return decal_mask, report
