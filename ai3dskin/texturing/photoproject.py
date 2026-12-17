# SPDX-License-Identifier: Apache-2.0
"""Photo-projective texturing for the VGGTFace reconstruction.

WHY: the UV-splat routes photo pixels through Pixel3DMM's 512² UV field —
correspondence-limited exactly at lips/lashes, and the decal repair fits
LOCAL 2D mappings whose ~28 px residual concentrates as smears and doubled
edges (visible on close zoom). This module instead projects the
photos THEMSELVES through per-pose cameras onto the mesh:

    texel → 3D point (barycentric table) → camera → full-res photo sample

The front photo becomes the front texture BY CONSTRUCTION; a rigid camera
distributes residual as a smooth global shift (no doubling), and one
optical-flow refinement pass (render-vs-photo → warp) brings edges to
sub-pixel. Cameras are the harness's own UV-PnP fit (proven 4–6 px rms).

Everything here is deterministic numpy/cv2; the only external inputs are the
run's own preprocess artifacts and photos. Fail-open at the bake site: any
error leaves the splat pipeline's atlas untouched.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

COS_POWER = 4.0            # view-angle falloff for side poses
MIN_COS = 0.12             # grazing cutoff
DEPTH_TOL_FRAC = 0.02      # occlusion tolerance, fraction of depth range
FRONT_FEATHER = 0.05       # weight where front fades into sides
RASTER_SIZE = 518          # camera image space (the preprocess crop space)

# ── display harmonisation at the front/side switch ─────────────
#
# `splat.equalize_exposure` matches each side pose to the front with ONE
# gain per channel over their whole overlap. The poses are lit by different
# lamps from different directions, so what is left after a global gain is a
# LOCAL difference that changes sign across the face — measured on a real
# scan: median 5, up to 16 L* across the line where the fused
# atlas switches from the front photograph to a side photograph (the side
# lighter on the cheeks and temples, darker in places), with the switch made
# over ~12-18 texels (the sigma=6 weight blur under FRONT_FEATHER). A step that size along a line is
# what the eye reads as a seam at ~38 degrees of yaw.
#
# The fix is a low-frequency GAIN FIELD on the side colour, measured on the
# texels both poses saw just inside the front's edge and faded out with
# distance from that edge: at the switch line the side's local mean equals
# the front's, a centimetre away the side photo is itself again. It is
# multiplicative and smooth on the scale of millimetres, so pores and fine
# lines keep their contrast — nothing is blurred, only re-lit. DISPLAY
# RGB ONLY (`fuse_projective(..., harmonize=True)` is passed for the rgb
# channel alone): the other channels carry absolute levels the analysis bands
# on (the red index bands are absolute), and must keep reading what the
# device measured.

HARMONIZE_SIGMA_FRAC = 0.02
#: Low-pass scale of the gain field AND its reach past the seam, as a
#: fraction of the atlas side: ~82 texels on a 4096 atlas, ~6 mm on the
#: cheek. The full correction holds through the blend feather and then fades
#: to nothing over 2 sigma (~1 cm) beyond it — gradual enough that the
#: transition itself is invisible.
HARMONIZE_BAND_FRAC = 0.02
#: How far INSIDE the front's edge the two photographs are compared. Local
#: on purpose: the lighting difference changes sign across the face, so the
#: comparison must be made where the switch happens.
HARMONIZE_MAX_GAIN = 2.0
#: Clamp, both ways — the same (0.5, 2.0) range `equalize_exposure` allows:
#: a pathological pose must not be "fixed" into garbage. Reached on the
#: real scan only at the temples, where the front photograph is at grazing
#: incidence and the side lamp is full on (1.6 left a 3.5 L* step there).


# ── shared triangle rasterizer core ──────────────────────────────────────────

def _raster_triangles(pts2: np.ndarray, F: np.ndarray, size: int,
                      attrs: np.ndarray | None = None,
                      zvals: np.ndarray | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize triangles given 2D vertex positions `pts2` (N,2 in pixel
    coords of a size×size grid). Returns (face_id int32 [-1 empty],
    bary float32 (size,size,3), zbuf float32 [inf empty]).

    With `zvals` (per-vertex depth) nearer fragments win (z-buffer);
    without, later triangles win (fine for disjoint UV islands)."""
    face_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    zbuf = np.full((size, size), np.inf, np.float32)

    for fi in range(len(F)):
        i0, i1, i2 = F[fi]
        p0, p1, p2 = pts2[i0], pts2[i1], pts2[i2]
        xmin = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        xmax = min(size - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        ymin = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        ymax = min(size - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if xmax < xmin or ymax < ymin:
            continue
        xs = np.arange(xmin, xmax + 1)
        ys = np.arange(ymin, ymax + 1)
        gx, gy = np.meshgrid(xs, ys)
        d = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / d
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        if zvals is not None:
            z = w0 * zvals[i0] + w1 * zvals[i1] + w2 * zvals[i2]
            better = inside & (z < zbuf[ymin:ymax + 1, xmin:xmax + 1])
        else:
            better = inside
            z = np.zeros_like(w0)
        sub = better
        yy, xx = np.where(sub)
        if not len(yy):
            continue
        face_id[ymin + yy, xmin + xx] = fi
        bary[ymin + yy, xmin + xx, 0] = w0[sub]
        bary[ymin + yy, xmin + xx, 1] = w1[sub]
        bary[ymin + yy, xmin + xx, 2] = w2[sub]
        if zvals is not None:
            zbuf[ymin + yy, xmin + xx] = z[sub]
    del attrs
    return face_id, bary, zbuf


# ── texel → surface table ────────────────────────────────────────────────────

def texel_table(V: np.ndarray, F: np.ndarray, vert_uvs: np.ndarray, S: int
                ) -> dict[str, np.ndarray]:
    """Per-atlas-texel surface geometry: 3D position + normal (+ coverage).
    Atlas row convention matches the splat: row = (1 - v)·(S - 1)."""
    pts2 = np.stack([vert_uvs[:, 0] * (S - 1),
                     (1.0 - vert_uvs[:, 1]) * (S - 1)], axis=1)
    face_id, bary, _ = _raster_triangles(pts2, F, S)
    covered = face_id >= 0
    fid = face_id[covered]
    b = bary[covered]
    tri = F[fid]
    pos = (V[tri[:, 0]] * b[:, :1] + V[tri[:, 1]] * b[:, 1:2]
           + V[tri[:, 2]] * b[:, 2:3]).astype(np.float32)
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    nrm = fn[fid].astype(np.float32)
    return {"covered": covered, "pos": pos, "nrm": nrm}


# ── cameras ─────────────────────────────────────────────────────────────────

def fit_pose_camera(uv_field: np.ndarray, mask: np.ndarray,
                    vert_uvs: np.ndarray, V: np.ndarray) -> dict[str, Any]:
    """UV-PnP camera in 518² crop space (the harness's own machinery)."""
    import cv2

    from ai3dskin.eval.partiou import correspondences, fit_view_camera

    if uv_field.shape[:2] != (RASTER_SIZE, RASTER_SIZE):
        uv_field = cv2.resize(uv_field.astype(np.float32),
                              (RASTER_SIZE, RASTER_SIZE),
                              interpolation=cv2.INTER_LINEAR)
    if mask.shape != (RASTER_SIZE, RASTER_SIZE):
        mask = cv2.resize(np.asarray(mask, np.float32),
                          (RASTER_SIZE, RASTER_SIZE),
                          interpolation=cv2.INTER_LINEAR)
    pairs = correspondences(uv_field, mask, vert_uvs, V)
    if pairs is None:
        raise ValueError("no usable UV correspondences for camera fit")
    return fit_view_camera(*pairs, size=RASTER_SIZE)


def crop_to_full(px518: np.ndarray, photo_shape: tuple[int, int]
                 ) -> np.ndarray:
    """Map 518-crop-space pixels to FULL-RES photo pixels (the preprocess
    center-crops the short side square then resizes to 518)."""
    H, W = photo_shape[:2]
    s = min(H, W)
    scale = s / RASTER_SIZE
    x0 = (W - s) // 2 if W > H else 0
    y0 = (H - s) // 2 if H > W else 0
    out = px518 * scale
    out[:, 0] += x0
    out[:, 1] += y0
    return out


def _bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample img (H,W,3) at float pixel coords pts (N,2 as x,y).
    cv2.remap caps dimensions at SHRT_MAX; this doesn't.

    Gather THEN convert: `img.astype(np.float32)` up front materialised a
    ~146 MB float copy of the 12 MP photo on every call — 54 calls per bake
    once the fused and the view passes are counted. Converting the four
    gathered corner sets instead touches only N texels' worth and is
    bit-identical (uint8 -> float32 is exact either way round)."""
    H, W = img.shape[:2]
    x = np.clip(pts[:, 0], 0, W - 1.001)
    y = np.clip(pts[:, 1], 0, H - 1.001)
    x0 = x.astype(np.int64)
    y0 = y.astype(np.int64)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    f00 = img[y0, x0].astype(np.float32)
    f10 = img[y0, x0 + 1].astype(np.float32)
    f01 = img[y0 + 1, x0].astype(np.float32)
    f11 = img[y0 + 1, x0 + 1].astype(np.float32)
    return (f00 * (1 - fx) * (1 - fy) + f10 * fx * (1 - fy)
            + f01 * (1 - fx) * fy + f11 * fx * fy)


# ── projection ──────────────────────────────────────────────────────────────

def _project(pos: np.ndarray, cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    R, _ = cv2.Rodrigues(cam["rvec"])
    Xc = pos @ R.T + cam["tvec"].reshape(1, 3)
    z = Xc[:, 2]
    uvw = Xc @ cam["K"].T
    px = uvw[:, :2] / np.maximum(z[:, None], 1e-9)
    return px, Xc


def depth_buffer(V: np.ndarray, F: np.ndarray, cam: dict[str, Any],
                 size: int = RASTER_SIZE) -> np.ndarray:
    px, Xc = _project(V, cam)
    _, _, zbuf = _raster_triangles(px, F, size, zvals=Xc[:, 2])
    return zbuf


def pose_geometry(table: dict[str, np.ndarray], cam: dict[str, Any],
                  zbuf: np.ndarray) -> dict[str, np.ndarray]:
    """The MODE-INDEPENDENT half of a pose's projection: where each covered
    texel lands in the camera (`px`), which texels the camera actually sees
    (`vis` — in-frame, unoccluded, non-grazing) and at what view angle
    (`cosang`). One pose used to recompute all of this once per MODE — nine
    times in the fused pass and again per mode in the view-atlas pass, for
    identical answers, and it was most of the projective phase's time
    (`texture phases`: projective 160 s of a 312 s bake). Computed once per
    pose now; `sample_pose_colors` and
    `pose_contribution` below consume it per mode."""
    import cv2

    pos, nrm = table["pos"], table["nrm"]
    px, Xc = _project(pos, cam)
    z = Xc[:, 2]

    view = -Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    Rm, _ = cv2.Rodrigues(cam["rvec"])
    ncam = nrm @ Rm.T
    cosang = (ncam * view).sum(1)

    inb = (px[:, 0] >= 0) & (px[:, 0] < RASTER_SIZE - 1) \
        & (px[:, 1] >= 0) & (px[:, 1] < RASTER_SIZE - 1) & (z > 1e-6)
    xi = np.clip(px[:, 0].astype(np.int32), 0, RASTER_SIZE - 1)
    yi = np.clip(px[:, 1].astype(np.int32), 0, RASTER_SIZE - 1)
    zb = zbuf[yi, xi]
    depth_range = float(np.nanmax(zb[np.isfinite(zb)]) -
                        np.nanmin(zb[np.isfinite(zb)])) if np.isfinite(zb).any() else 1.0
    unoccluded = np.abs(z - zb) < max(1e-6, DEPTH_TOL_FRAC * depth_range) * 4
    vis = inb & unoccluded & (cosang > MIN_COS)
    return {"px": px, "cosang": cosang, "vis": vis}


def sample_pose_colors(geom: dict[str, np.ndarray], photo: np.ndarray,
                       flow: np.ndarray | None = None) -> np.ndarray:
    """The photo-sampling half: this pose's photo of ONE mode, bilinearly
    sampled at every visible texel. (N_vis, 3) float32 — the only per-mode
    array, so it is also the natural unit to cache when the same (pose,
    mode) pair feeds both the fused pass and the view-atlas pass."""
    vis = geom["vis"]
    if not vis.any():
        return np.zeros((0, 3), np.float32)
    px_s = geom["px"][vis].copy()
    if flow is not None:
        fx = np.clip(px_s[:, 0].astype(np.int32), 0, RASTER_SIZE - 1)
        fy = np.clip(px_s[:, 1].astype(np.int32), 0, RASTER_SIZE - 1)
        px_s += flow[fy, fx]
    full = crop_to_full(px_s, photo.shape)
    return _bilinear(photo, full)


def pose_contribution(table: dict[str, np.ndarray], geom: dict[str, np.ndarray],
                      colors: np.ndarray, S: int,
                      cos_power: float = COS_POWER
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Scatter one pose's sampled colors into atlas space under this
    consumer's view-angle falloff. Cheap relative to the two halves above —
    the fused pass (cos_power 1.5/4.0) and the view pass (1.0) each call
    this on the SAME geometry and samples and differ only here."""
    vis, cosang = geom["vis"], geom["cosang"]
    n = len(vis)
    w_tex = np.zeros(n, np.float32)
    w_tex[vis] = np.power(np.clip(cosang[vis], 0, 1), cos_power)

    color = np.zeros((n, 3), np.float32)
    if colors.size:
        color[vis] = colors

    acc = np.zeros((S, S, 3), np.float32)
    wacc = np.zeros((S, S), np.float32)
    acc[table["covered"]] = color * w_tex[:, None]
    wacc[table["covered"]] = w_tex
    return acc, wacc


def project_pose(table: dict[str, np.ndarray], cam: dict[str, Any],
                 photo: np.ndarray, zbuf: np.ndarray, S: int,
                 flow: np.ndarray | None = None,
                 cos_power: float = COS_POWER
                 ) -> tuple[np.ndarray, np.ndarray]:
    """One pose's projective contribution: (color S×S×3 f32, weight S×S f32).

    `flow` (518², 2) refines sampling sub-pixel: a texel projected at p reads
    the photo at p + flow(p) — registration_flow's render→photo residual.

    The one-shot composition of the three pieces above, kept for callers
    with a single (pose, mode) pair. `ai3dskin.recon.texture.bake` does not go through
    it — it holds the geometry per pose and the samples per (pose, mode)."""
    geom = pose_geometry(table, cam, zbuf)
    colors = sample_pose_colors(geom, photo, flow)
    return pose_contribution(table, geom, colors, S, cos_power)


# ── flow refinement ──────────────────────────────────────────────────────────

def render_view(table: dict[str, np.ndarray], V: np.ndarray, F: np.ndarray,
                vert_uvs: np.ndarray, atlas: np.ndarray,
                cam: dict[str, Any], size: int = RASTER_SIZE) -> np.ndarray:
    """Unlit render of the textured mesh from `cam` (barycentric raster +
    atlas gather). Used for flow refinement AND the front-SSIM metric."""
    S = atlas.shape[0]
    px, Xc = _project(V, cam)
    face_id, bary, _ = _raster_triangles(px, F, size, zvals=Xc[:, 2])
    out = np.zeros((size, size, 3), atlas.dtype)
    hit = face_id >= 0
    fid = face_id[hit]
    b = bary[hit]
    tri = F[fid]
    uv = (vert_uvs[tri[:, 0]] * b[:, :1] + vert_uvs[tri[:, 1]] * b[:, 1:2]
          + vert_uvs[tri[:, 2]] * b[:, 2:3])
    pts = np.stack([uv[:, 0] * (S - 1), (1 - uv[:, 1]) * (S - 1)], axis=1)
    out[hit] = _bilinear(atlas, pts).astype(out.dtype)
    return out


def registration_flow(photo_crop: np.ndarray, rendered: np.ndarray,
                      mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Sub-pixel registration residual between the photo and the projective
    render (both 518-crop space): sampling the photo at p − flow(p) lands its
    edges exactly on the mesh's. Returns (flow (518,518,2), median |flow| px).
    The flow is heavily smoothed — it corrects rigid-fit residual, it must
    never invent local warps."""
    import cv2

    g1 = cv2.cvtColor(rendered.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(photo_crop.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    # Convention (pinned by the synthetic sign test): Farneback(prev=render,
    # next=photo) yields f with render(p) ≈ photo(p + f(p)) — so a texel
    # projected at p samples the photo at p + f(p), no negation.
    flow = cv2.calcOpticalFlowFarneback(
        g1, g2, None, pyr_scale=0.5, levels=4, winsize=31,
        iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
    m = (np.asarray(mask, np.float32) > 0.5)
    flow[~m] = 0
    flow = cv2.GaussianBlur(flow, (0, 0), 9)
    mag = float(np.median(np.linalg.norm(flow[m], axis=-1))) if m.any() else 0.0
    return flow.astype(np.float32), mag


# ── fusion ──────────────────────────────────────────────────────────────────

def _soft_color(acc: np.ndarray, w: np.ndarray, sigma: float
                ) -> tuple[np.ndarray, np.ndarray]:
    """Sharp color where observed; blurred continuation in the ~sigma band
    beyond (for feathering); smoothed weight field for blending."""
    import cv2

    col = np.where(w[..., None] > 0, acc / np.maximum(w, 1e-9)[..., None], 0)
    if sigma <= 0:
        return col.astype(np.float32), w.astype(np.float32)
    acc_b = cv2.GaussianBlur(acc, (0, 0), sigma)
    w_b = cv2.GaussianBlur(w, (0, 0), sigma)
    fill = np.where(w_b[..., None] > 1e-6,
                    acc_b / np.maximum(w_b, 1e-9)[..., None], 0)
    col = np.where(w[..., None] > 0, col, fill)
    return col.astype(np.float32), w_b.astype(np.float32)


def harmonize_side_to_front(front_col: np.ndarray, front_seen: np.ndarray,
                            side_col: np.ndarray, side_seen: np.ndarray,
                            min_sigma: float = 0.0, feather: float = 0.0,
                            ) -> tuple[np.ndarray, dict[str, float]]:
    """`side_col` re-lit so its local mean matches the front's at the
    front's edge — see the constants block above. Returns (side colour,
    report). A no-op (gain 1) wherever the two photographs share no texels
    near the front's edge.

    Measured on the SAME texels for both sources (the band both saw, just
    inside the front's edge), so the ratio compares like with like and
    misregistered texture averages out. Computed at 1/4 resolution: the
    field is a few-millimetre low-pass, and a sigma-82 blur on three 4096²
    planes is the slowest thing in the bake for no difference in a field
    that smooth.

    `min_sigma` (texels) floors the scale: the correction has to reach well
    past the blend feather, whose width is fixed in texels rather than in a
    fraction of the atlas. Irrelevant at the default 4096 (82 vs 30), it
    is what keeps a small atlas honest. `feather` (texels past the front's
    edge) is how far the front still blends in: the gain holds at full
    strength through it — a correction already fading where the photographs
    switch would leave part of the step — and fades out after."""
    import cv2

    S = front_col.shape[0]
    both = front_seen & side_seen
    if not both.any() or not front_seen.any():
        return side_col, {"applied": 0.0}
    d_in = cv2.distanceTransform(front_seen.astype(np.uint8), cv2.DIST_L2, 5)
    sigma_full = max(HARMONIZE_SIGMA_FRAC * S, min_sigma)
    band = both & (d_in <= max(HARMONIZE_BAND_FRAC * S, min_sigma))
    if band.sum() < 100:
        return side_col, {"applied": 0.0}

    k = 4 if S >= 512 else 1
    small = (S // k, S // k)
    m = band.astype(np.float32)
    m_s = cv2.resize(m, small, interpolation=cv2.INTER_AREA)
    f_s = cv2.resize(front_col * m[..., None], small, interpolation=cv2.INTER_AREA)
    s_s = cv2.resize(side_col * m[..., None], small, interpolation=cv2.INTER_AREA)
    sig = sigma_full / k
    den = cv2.GaussianBlur(m_s, (0, 0), sig)
    f_b = cv2.GaussianBlur(f_s, (0, 0), sig)
    s_b = cv2.GaussianBlur(s_s, (0, 0), sig)
    ok = den > 1e-4
    lg = np.zeros(small + (3,), np.float32)
    lg[ok] = (np.log(f_b[ok] / den[ok, None] + 1.0)
              - np.log(s_b[ok] / den[ok, None] + 1.0))
    lim = float(np.log(HARMONIZE_MAX_GAIN))
    lg = np.clip(lg, -lim, lim)
    # Full strength inside the front's coverage and through the feather,
    # then a smoothstep to nothing over 2 sigma: the side photograph is
    # itself again a centimetre past the line.
    fs_small = cv2.resize(front_seen.astype(np.float32), small,
                          interpolation=cv2.INTER_AREA) > 0.5
    d_out = cv2.distanceTransform((~fs_small).astype(np.uint8), cv2.DIST_L2, 5) * k
    t = np.clip((d_out - feather) / (2.0 * sigma_full), 0.0, 1.0)
    fade = 1.0 - t * t * (3.0 - 2.0 * t)
    lg *= (fade * ok)[..., None]
    gain = np.exp(cv2.resize(lg, (S, S), interpolation=cv2.INTER_LINEAR))
    at_seam = gain[band]
    report = {"applied": 1.0,
              "seam_gain_median": float(np.median(at_seam)),
              "seam_gain_p05": float(np.percentile(at_seam, 5)),
              "seam_gain_p95": float(np.percentile(at_seam, 95))}
    return (side_col * gain).astype(np.float32), report


def fuse_projective(front: tuple[np.ndarray, np.ndarray],
                    sides: list[tuple[np.ndarray, np.ndarray]],
                    fallback: np.ndarray | None = None,
                    smooth_sigma: float = 6.0,
                    harmonize: bool = False,
                    report: dict[str, float] | None = None,
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Front-primary partition-of-unity: colors stay SHARP (blur applies to
    the blend WEIGHTS only — the per-texel visibility gates flicker at
    coverage edges and raw weights produce jagged source-switch seams);
    the front photo owns every texel it saw, sides fill by smoothed cos
    weight, the splat atlas backstops the never-observed. Returns
    (atlas f32, observed mask).

    `harmonize` re-lights the side colour to the front's at the switch line
    (`harmonize_side_to_front`) — for the DISPLAY photo only, never for a
    device mode whose absolute level something downstream reads. `report`,
    when given, receives what it did."""
    facc, fw_raw = front
    front_col, fw = _soft_color(facc, fw_raw, smooth_sigma)
    sacc = np.zeros_like(facc)
    sw_raw = np.zeros_like(fw_raw)
    for acc, w in sides:
        sacc += acc
        sw_raw += w
    side_col, sw = _soft_color(sacc, sw_raw, smooth_sigma)
    if harmonize:
        side_col, rep = harmonize_side_to_front(front_col, fw_raw > 0, side_col, sw_raw > 0,
                                                min_sigma=5.0 * smooth_sigma,
                                                feather=3.0 * smooth_sigma)
        if report is not None:
            report.update(rep)

    t = np.clip(fw / FRONT_FEATHER, 0, 1)[..., None]
    have_side = (sw > 1e-6)[..., None]
    have_front = (fw > 1e-6)[..., None]
    out = np.where(have_front & have_side,
                   front_col * t + side_col * (1 - t),
                   np.where(have_front, front_col, side_col))
    observed = (fw_raw > 0) | (sw_raw > 0)
    if fallback is not None:
        out = np.where(observed[..., None], out, fallback.astype(np.float32))
    return out, observed
