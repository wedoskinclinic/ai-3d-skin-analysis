# SPDX-License-Identifier: Apache-2.0
"""UV-field splatting: full-resolution photos → template-space texture atlases.

The recon preprocessing predicts, per photo, a per-pixel UV map into the FLAME
template (512², over the SAME center-crop square its network saw) plus a face
mask (518², same square). Splatting pushes every full-res cropped photo pixel
through its (bilinearly upsampled) UV to accumulate into an S×S atlas — no
cameras, no mesh raycasts, pixel-accurate by construction. Because every
channel of a pose shares the camera frame, ONE pose's UV field splats all
nine mode images.

Conventions fixed here and honoured by glbout.py:
  atlas column = u * (S-1),  atlas row = (1 - v) * (S-1)
(i.e. v=1 is the TOP image row — OpenGL-style UVs against a standard image).

crop: byte-equal to upstream VGGTFace preprocess.center_crop_square (verified
against the pinned upstream revision): portrait keeps full width, rows (H-W)//2 … +W; landscape the
transpose. UV/mask upsampling is legitimate because UV fields are smooth; the
512² field is the correspondence-precision floor (~6 px at 3036 — texture-
grade, not measurement-grade — the honesty split the outputs disclose).
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)
_LOGGED_BACKENDS: set = set()


def center_crop_square(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Their crop + its origin: returns (crop, (y0, x0, side))."""
    h, w = img.shape[:2]
    if h > w:
        y0 = (h - w) // 2
        return img[y0:y0 + w], (y0, 0, w)
    x0 = (w - h) // 2
    return img[:, x0:x0 + h], (0, x0, h)


def splat_image(
    image: np.ndarray,          # (H, W, 3) uint8/float — FULL-res photo (any mode)
    uv_field: np.ndarray,       # (512, 512, 2) float in [0,1] — the pose's UV map
    mask: np.ndarray,           # (Hm, Wm) float/bool — the pose's face mask
    S: int = 4096,
    source_step: int = 1,       # subsample source pixels (speed knob; 1 = all)
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate one image into atlas space. Returns (acc S×S×3, wsum S×S).

    Bilinear 4-tap splat so texel energy is smooth; divide acc/wsum for the
    per-image atlas, or keep the pair for cross-pose fusion.
    """
    import cv2

    crop, _ = center_crop_square(image)
    s = crop.shape[0]
    uv = cv2.resize(uv_field.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(np.asarray(mask, np.float32), (s, s), interpolation=cv2.INTER_LINEAR) > 0.5

    if source_step > 1:
        crop = crop[::source_step, ::source_step]
        uv = uv[::source_step, ::source_step]
        m = m[::source_step, ::source_step]

    u, v = uv[..., 0], uv[..., 1]
    # Background pixels carry meaningless UV; the mask gates them. The range
    # guard also drops the mirror-ensemble edge artefacts at exactly 0/1.
    valid = m & (u > 0) & (u < 1) & (v > 0) & (v < 1)
    if not valid.any():
        return np.zeros((S, S, 3), np.float64), np.zeros((S, S), np.float64)

    px = crop[valid].astype(np.float64).reshape(-1, 3)
    col = u[valid].astype(np.float64) * (S - 1)
    row = (1.0 - v[valid].astype(np.float64)) * (S - 1)

    if _torch_device() is not None:
        return _accumulate_torch(px, col, row, S)
    return _accumulate_numpy(px, col, row, S)


def _accumulate_numpy(px: np.ndarray, col: np.ndarray, row: np.ndarray,
                      S: int) -> tuple[np.ndarray, np.ndarray]:
    c0 = np.floor(col).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    fc, fr = col - c0, row - r0

    acc = np.zeros(S * S * 3, np.float64)
    wsum = np.zeros(S * S, np.float64)
    for rr, cc, w in (
        (r0, c0, (1 - fr) * (1 - fc)),
        (r0, np.minimum(c0 + 1, S - 1), (1 - fr) * fc),
        (np.minimum(r0 + 1, S - 1), c0, fr * (1 - fc)),
        (np.minimum(r0 + 1, S - 1), np.minimum(c0 + 1, S - 1), fr * fc),
    ):
        idx = rr * S + cc
        wsum += np.bincount(idx, weights=w, minlength=S * S)
        for ch in range(3):
            acc[ch::3] += np.bincount(idx, weights=w * px[:, ch], minlength=S * S)

    return _unflatten(acc, S), wsum.reshape(S, S)


def _torch_device() -> str | None:
    """GPU acceleration decision (measured: the texture stage was 871s at
    4096², ~all of it these bincounts — the same math is milliseconds as
    scatter-adds on a GPU that otherwise sits idle during texturing).

      SPLAT_BACKEND=numpy  force the reference path (tests, debugging)
      SPLAT_BACKEND=torch  force torch even on CPU (the equivalence test)
      unset/auto           torch iff CUDA is actually available
    """
    mode = os.environ.get("SPLAT_BACKEND", "auto").lower()
    if mode == "numpy":
        dev = None
    else:
        try:
            import torch
        except Exception:  # noqa: BLE001 — no torch installed → numpy path
            if mode == "torch":
                raise
            torch = None
        if torch is None:
            dev = None
        elif mode == "torch":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = "cuda" if torch.cuda.is_available() else None
    if dev not in _LOGGED_BACKENDS:   # once per process per decision
        _LOGGED_BACKENDS.add(dev)
        logger.info("splat backend", extra={"backend": dev or "numpy"})
    return dev


def _accumulate_torch(px: np.ndarray, col: np.ndarray, row: np.ndarray,
                      S: int) -> tuple[np.ndarray, np.ndarray]:
    """index_add_ mirror of _accumulate_numpy. float64 on CPU (bit-comparable
    to the reference); float32 accumulation on CUDA — per-texel sums of a few
    hundred ≤255 contributions, so the error is far below the u8 quantum (the
    equivalence test pins it)."""
    import torch

    dev = _torch_device()
    dt = torch.float64 if dev == "cpu" else torch.float32
    pxT = torch.from_numpy(px).to(dev, dt)
    colT = torch.from_numpy(col).to(dev, dt)
    rowT = torch.from_numpy(row).to(dev, dt)

    c0 = colT.floor().long()
    r0 = rowT.floor().long()
    fc, fr = colT - c0, rowT - r0

    acc = torch.zeros((S * S, 3), dtype=dt, device=dev)
    wsum = torch.zeros(S * S, dtype=dt, device=dev)
    for rr, cc, w in (
        (r0, c0, (1 - fr) * (1 - fc)),
        (r0, (c0 + 1).clamp_max(S - 1), (1 - fr) * fc),
        ((r0 + 1).clamp_max(S - 1), c0, fr * (1 - fc)),
        ((r0 + 1).clamp_max(S - 1), (c0 + 1).clamp_max(S - 1), fr * fc),
    ):
        idx = rr * S + cc
        wsum.index_add_(0, idx, w)
        acc.index_add_(0, idx, pxT * w[:, None])

    return (acc.reshape(S, S, 3).cpu().numpy().astype(np.float64),
            wsum.reshape(S, S).cpu().numpy().astype(np.float64))


def _unflatten(acc_flat: np.ndarray, S: int) -> np.ndarray:
    """acc was accumulated channel-interleaved over flat texel index."""
    out = np.empty((S * S, 3), np.float64)
    for ch in range(3):
        out[:, ch] = acc_flat[ch::3]
    return out.reshape(S, S, 3)


def equalize_exposure(pairs: list[tuple[np.ndarray, np.ndarray]],
                      min_weight: float = 1e-3,
                      ref_index: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per-pose × per-channel gain so every pose agrees with the reference on
    the texels they BOTH observe (without it: visible brightness steps at pose
    seams — the analyser's illumination shifts slightly between shots).

    Reference = the pose with the largest observed area; gain = median ratio
    of per-texel means over the overlap, clamped to a sane range so a
    pathological pose cannot be 'fixed' into garbage."""
    if len(pairs) < 2:
        return pairs
    means, masks = [], []
    for acc, wsum in pairs:
        ok = wsum > min_weight
        m = np.zeros_like(acc)
        m[ok] = acc[ok] / wsum[ok, None]
        means.append(m)
        masks.append(ok)
    ref = ref_index if ref_index is not None else int(np.argmax([m.sum() for m in masks]))
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for i, (acc, wsum) in enumerate(pairs):
        if i == ref:
            out.append((acc, wsum))
            continue
        both = masks[i] & masks[ref]
        if both.sum() < 500:                       # not enough overlap to trust
            out.append((acc, wsum))
            continue
        gain = np.ones(3)
        for ch in range(3):
            a = means[i][..., ch][both]
            b = means[ref][..., ch][both]
            sel = a > 1.0                           # ignore near-black texels
            if sel.sum() >= 100:
                gain[ch] = np.clip(np.median(b[sel] / a[sel]), 0.5, 2.0)
        out.append((acc * gain[None, None, :], wsum))
    return out


def fuse_median(pairs: list[tuple[np.ndarray, np.ndarray]],
                min_weight: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Per-texel MEDIAN across poses — one lying pose per texel is ignored
    outright (the failure shape multi-view capture actually produces).
    Returns (atlas S×S×3 float, coverage S×S uint8 = contributing poses).

    ≤3 poses (the analyser's protocol) take a branchless comparison path:
    measured on a real bake, np.nanmedian's sort machinery over the 9 stacked
    1.2GB mode arrays was 509s of a 769s texture stage. The fast path is
    value-identical — the 3-median picks by comparison (no arithmetic), the
    2-median is the same (a+b)/2 nanmedian computes, and the property test
    pins all of it against nanmedian."""
    values, oks = [], []
    for acc, wsum in pairs:
        ok = wsum > min_weight
        z = np.zeros_like(acc)
        z[ok] = acc[ok] / wsum[ok, None]
        values.append(z)
        oks.append(ok)
    coverage = np.sum(oks, axis=0).astype(np.uint8)

    if len(pairs) > 3:   # not the analyser's shape — keep the general path
        stack = np.stack([np.where(ok[..., None], z, np.nan)
                          for z, ok in zip(values, oks)])
        with np.errstate(all="ignore"):
            fused = np.nanmedian(stack, axis=0)
        return np.nan_to_num(fused), coverage

    total = np.sum(values, axis=0)   # absent poses contribute 0
    fused = total.copy()                                   # count 1 → the value
    two = coverage == 2
    fused[two] = total[two] / 2                            # count 2 → their mean
    if len(pairs) == 3:
        three = coverage == 3
        a, b, c = values
        mid = np.maximum(np.minimum(a, b),
                         np.minimum(np.maximum(a, b), c))  # comparison 3-median
        fused[three] = mid[three]
    fused[coverage == 0] = 0.0
    return fused, coverage


def to_u8(atlas: np.ndarray) -> np.ndarray:
    return np.clip(np.round(atlas), 0, 255).astype(np.uint8)


def fuse_front_primary(pairs: list[tuple[np.ndarray, np.ndarray]],
                       front_idx: int, feather_px: int = 24,
                       min_weight: float = 1e-3,
                       front_min_weight: float = 0.25,
                       front_erode_px: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """FRONT pose wins wherever it observed the texel; the side poses only
    fill what the front cannot see, blended across a feather band at the
    front-coverage boundary.

    Why not the median (found in review): the analyser's front photo is the
    sharpest, best-registered view of most of the face — median across three
    poses whose UV registrations disagree by a few pixels averages that
    sharpness away. The protocol's fixed poses make "front primary, sides
    fill" the correct prior; the median stays for callers without a
    front pick. Returns (atlas, coverage) like fuse_median."""
    import cv2

    values, oks = [], []
    for acc, wsum in pairs:
        ok = wsum > min_weight
        z = np.zeros_like(acc)
        z[ok] = acc[ok] / wsum[ok, None]
        values.append(z)
        oks.append(ok)
    coverage = np.sum(oks, axis=0).astype(np.uint8)

    front_v = values[front_idx]
    front_ok = pairs[front_idx][1] > front_min_weight

    # PINHOLES: a forward splat leaves sampling gaps wherever the atlas
    # out-resolves the source (seen in review as bright speckles where the
    # brighter side poses showed through mid-face). Close small interior gaps
    # from the front's OWN neighbourhood (normalized convolution), so the
    # sides only ever own genuinely-unseen texels.
    closed = cv2.morphologyEx(front_ok.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((7, 7), np.uint8)).astype(bool)
    holes = closed & ~front_ok
    if holes.any():
        w = front_ok.astype(np.float32)
        num = cv2.GaussianBlur(front_v.astype(np.float32) * w[..., None], (9, 9), 0)
        den = cv2.GaussianBlur(w, (9, 9), 0)
        ok_fill = den > 1e-4
        patch = holes & ok_fill
        front_v = front_v.copy()
        front_v[patch] = (num[patch] / den[patch, None]).astype(front_v.dtype)
        front_ok = front_ok | patch

    # The front's coverage RIM is thin, aliased data (glancing pixels, mask
    # edge) — exactly what the median used to vote down. Erode a couple of
    # texels so the sides own the rim (border-protected: the atlas edge
    # itself must not erode).
    if front_erode_px > 0:
        k = 2 * front_erode_px + 1
        front_ok = cv2.erode(front_ok.astype(np.uint8), np.ones((k, k), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    rest = [(v, o) for i, (v, o) in enumerate(zip(values, oks)) if i != front_idx]
    if rest:
        fill, _ = fuse_median([(v * o[..., None], o.astype(np.float64)) for v, o in rest],
                              min_weight=0.5)
        fill_ok = np.zeros_like(front_ok)
        for _, o in rest:
            fill_ok |= o
    else:
        fill, fill_ok = np.zeros_like(front_v), np.zeros_like(front_ok)

    alpha = cv2.distanceTransform(front_ok.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(alpha / max(feather_px, 1), 0.0, 1.0)
    alpha[~front_ok] = 0.0           # no (trusted) front data — pure fill
    loose_front = oks[front_idx]
    alpha[~fill_ok & loose_front] = 1.0   # nothing to blend toward — keep front
    fused = alpha[..., None] * front_v + (1.0 - alpha[..., None]) * fill
    fused[coverage == 0] = 0.0
    return fused, coverage
