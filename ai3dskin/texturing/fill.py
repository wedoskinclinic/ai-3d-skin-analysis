# SPDX-License-Identifier: Apache-2.0
"""Coverage-fallback fill (no black no-data margins).

Unseen texels get inpainted from their surroundings and then visibly
DESATURATED + darkened — the filled zone must read as "no data here", never as
measured skin (same honesty rule as the eye region and the bracket). The
coverage map ships with the texture_set so any consumer can draw the boundary.

The desaturation is deliberate and stays. What this module takes care over
is the BOUNDARY. On a profile view of any layer
whose uncovered region is not painted over by a per-pose view atlas, it read
as a hard sawtooth staircase across the cheek — a rendering fault, not an
honesty signal. Three separate causes, all handled below:

1. the atlas downsample area-averaged the BLACK no-data texels into the
   blocks the inpaint reads as source, dragging a dark fringe inward;
2. the coverage mask was downsampled NEAREST, snapping the boundary to a
   k-texel grid — the staircase itself;
3. the tone switched on in one binary step at the boundary.

Max luminance step across the boundary on the synthetic wavy-edge case:
85 → 2.3. The information is unchanged ("the data stops here"); it just no
longer arrives looking like a torn patch.
"""

from __future__ import annotations

import numpy as np

#: Width of the fade from measured skin into the no-data tone, in texels at a
#: 4096² atlas (scaled proportionally for other sizes). Wide enough to read as
#: a deliberate falloff, far narrower than the smallest region we would ever
#: want a clinician to interpret.
FEATHER_TEXELS_AT_4K = 24


def fill_uncovered(atlas_u8: np.ndarray, covered: np.ndarray,
                   desaturate: float = 0.55, darken: float = 0.85,
                   inpaint_radius: int = 4,
                   max_inpaint_side: int = 1024,
                   feather_texels: int | None = None) -> np.ndarray:
    """Inpaint texels where `covered` is False (TELEA), then blend the filled
    region toward gray so it cannot pass for data. Fully-empty atlases return
    unchanged.

    Above `max_inpaint_side` the inpaint runs DOWNSCALED and only the
    uncovered texels take the upsampled result: TELEA at 4096² was 210s of a
    769s texture stage (measured), and the filled zone is by
    definition not data — it is desaturated below precisely so nobody reads
    it — so full-resolution structure synthesis there bought nothing.

    `feather_texels` is the width of the ramp from measured skin into the
    no-data tone; `None` scales `FEATHER_TEXELS_AT_4K` to the atlas size.
    Pass `0` to restore the pre-v3 hard edge (used by the regression test that
    proves the ramp is what removes the staircase).
    """
    import cv2

    if covered.all() or not covered.any():
        return atlas_u8.copy()

    S = atlas_u8.shape[0]
    uncovered = ~covered

    if S > max_inpaint_side:
        k = max(2, round(S / max_inpaint_side))
        s = S // k
        covf = covered.astype(np.float32)
        # INTER_AREA + threshold, never INTER_NEAREST: nearest-sampling the
        # mask snaps the inpaint boundary to a k-texel grid, and that grid is
        # exactly the staircase that showed up on profile views. Area-average
        # then threshold keeps the boundary where the geometry actually put
        # it, to within a texel.
        small_cov = cv2.resize(covf, (s, s), interpolation=cv2.INTER_AREA)
        # COVERAGE-WEIGHTED downsample. A plain INTER_AREA of the atlas
        # averages each k×k block including its BLACK no-data texels, so every
        # block straddling the boundary comes out dark — and the blocks that
        # land on the covered side of the threshold are then read by TELEA as
        # valid source. That is what dragged a dark fringe into the fill and
        # left an ~85-level luminance cliff at the boundary even after the
        # mask was fixed (measured: 85 → 25). Dividing by the
        # coverage fraction averages only measured texels.
        num = cv2.resize(atlas_u8.astype(np.float32) * covf[..., None], (s, s),
                         interpolation=cv2.INTER_AREA)
        small = np.clip(num / np.maximum(small_cov, 1e-6)[..., None],
                        0, 255).astype(np.uint8)
        small_mask = (small_cov < 0.5).astype(np.uint8) * 255
        if not small_mask.any():
            # The hole vanished under downsampling — too thin to matter, and
            # cv2.inpaint with an all-zero mask is a no-op anyway.
            filled = atlas_u8.copy()
        else:
            small_filled = cv2.inpaint(small, small_mask, inpaint_radius,
                                       cv2.INPAINT_TELEA)
            up = cv2.resize(small_filled, (S, S),
                            interpolation=cv2.INTER_LINEAR)
            filled = atlas_u8.copy()
            filled[uncovered] = up[uncovered]
    else:
        mask = uncovered.astype(np.uint8) * 255
        filled = cv2.inpaint(atlas_u8, mask, inpaint_radius, cv2.INPAINT_TELEA)

    f = filled.astype(np.float32)
    gray = f.mean(axis=2, keepdims=True)
    toned = (f * (1 - desaturate) + gray * desaturate) * darken

    width = (max(1, round(S * FEATHER_TEXELS_AT_4K / 4096))
             if feather_texels is None else int(feather_texels))

    if width <= 0:
        out = filled.copy()
        out[uncovered] = np.clip(np.round(toned), 0, 255).astype(np.uint8)[uncovered]
        return out

    # Distance from each uncovered texel to the nearest covered one, so the
    # tone ramps in with depth into the hole. Covered texels keep their
    # measured values EXACTLY — the ramp only ever eats into no-data area, so
    # feathering can never tint real skin toward "unmeasured".
    dist = cv2.distanceTransform(uncovered.astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(dist / float(width), 0.0, 1.0)[..., None]

    blended = f * (1.0 - alpha) + toned * alpha
    out = filled.copy()
    out[uncovered] = np.clip(np.round(blended), 0, 255).astype(np.uint8)[uncovered]
    return out
