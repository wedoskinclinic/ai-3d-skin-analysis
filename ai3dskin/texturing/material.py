# SPDX-License-Identifier: Apache-2.0
"""The polarized-pair material decomposition (atlas-space parts).

Physics gives a real PBR material for free:
  albedo   ≈ CPL atlas (cross-polarization removes surface specular
             reflection — what remains is diffuse/subsurface color)
  specular ≈ PPL − CPL (registered difference isolates the surface lobe)
  normal   ≈ high-passed PPL luminance (micro-relief lives in surface
             reflection; CPL suppresses it)

All three are per-texel operations because the atlases are already in one
UV space — that is the payoff of splatting every mode through the same
registration. Mesh-space maps (AO, curvature) belong with future
pre-integrated skin shading work.
"""

from __future__ import annotations

import numpy as np


def specular_map(ppl_u8: np.ndarray, cpl_u8: np.ndarray, covered: np.ndarray,
                 p_hi: float = 97.0) -> np.ndarray:
    """Single-channel specular intensity in [0,1] (float32). Negative
    differences (shadowed texels) clamp to zero; normalized to a robust
    percentile so one glint cannot flatten the map."""
    diff = ppl_u8.astype(np.float64).mean(2) - cpl_u8.astype(np.float64).mean(2)
    diff = np.clip(diff, 0, None)
    if covered.any():
        hi = max(np.percentile(diff[covered], p_hi), 1e-6)
    else:
        hi = 1.0
    out = np.clip(diff / hi, 0.0, 1.0).astype(np.float32)
    out[~covered] = 0.0
    return out


def detail_normal_map(ppl_u8: np.ndarray, covered: np.ndarray,
                      blur_sigma: float = 3.0, strength: float = 2.0) -> np.ndarray:
    """Tangent-space normal map (uint8 RGB, +Z out) from high-passed PPL
    luminance — a height PROXY for display lighting only, never measured
    (the doctrine: 2D owns texture, 3D owns shape)."""
    import cv2

    lum = ppl_u8.astype(np.float32).mean(2) / 255.0
    low = cv2.GaussianBlur(lum, (0, 0), blur_sigma)
    height = (lum - low) * strength
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[~covered] = (0.0, 0.0, 1.0)
    return np.clip(np.round((n * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
