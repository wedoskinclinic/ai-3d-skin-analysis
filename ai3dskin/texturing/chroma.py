# SPDX-License-Identifier: Apache-2.0
"""Our own chromophore maps from the cross-polarized atlas.

Classic optical-density unmixing, no ML:
  OD = -log10(I / I0) per channel, I0 = robust white reference (P99 of the
  covered region — a gray-card hook can replace it later without touching
  callers). OD is projected onto fixed absorption direction vectors for
  melanin and (oxy)hemoglobin in RGB log-space (Tsumura et al., "Image-based
  skin color and texture analysis", the standard two-chromophore model:
  melanin rises smoothly toward blue; hemoglobin absorbs green strongly
  relative to red/blue).

Outputs are SINGLE-CHANNEL maps normalized per-face to robust percentiles —
RELATIVE visualizations by construction ("relative to your own skin baseline"),
never absolute concentrations. The viewer applies the clinical LUT; raw maps
survive for later science. Validation target: rank correlation of
zone means vs the device's own 05/07 maps ≥ 0.8.
"""

from __future__ import annotations

import numpy as np

# Unit absorption directions in OD-RGB space. Rows: melanin, hemoglobin.
# Constants follow the two-chromophore linear model used by Tsumura-style
# separation: melanin ~ broadband with mild blue emphasis, hemoglobin ~
# strongly green-absorbing. Exact scaling is irrelevant downstream because
# the maps are percentile-normalized per face.
_MELANIN = np.array([1.0, 1.2, 1.6])
_HEMOGLOBIN = np.array([0.6, 1.8, 0.9])


def _unmix_matrix() -> np.ndarray:
    m = _MELANIN / np.linalg.norm(_MELANIN)
    h = _HEMOGLOBIN / np.linalg.norm(_HEMOGLOBIN)
    basis = np.stack([m, h])                      # 2×3
    return np.linalg.pinv(basis.T)                # 2×3 pseudo-inverse: OD → (mel, hem)


def chromophore_maps(cpl_atlas_u8: np.ndarray, covered: np.ndarray,
                     p_lo: float = 5.0, p_hi: float = 95.0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """(brown, red) maps in [0,1] float32, zero outside coverage."""
    rgb = cpl_atlas_u8.astype(np.float64)
    i0 = np.percentile(rgb[covered].reshape(-1, 3), 99, axis=0)
    i0 = np.maximum(i0, 1.0)
    od = -np.log10(np.clip(rgb / i0[None, None, :], 1e-3, 1.0))

    conc = od.reshape(-1, 3) @ _unmix_matrix().T   # N×2  (mel, hem)
    conc = conc.reshape(od.shape[0], od.shape[1], 2)

    out = []
    for k in range(2):
        c = conc[..., k]
        vals = c[covered]
        lo, hi = np.percentile(vals, [p_lo, p_hi])
        n = np.clip((c - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        n[~covered] = 0.0
        out.append(n.astype(np.float32))
    return out[0], out[1]


# Clinical LUTs — mirror the device's own visual language (05 red-on-white,
# 07 brown-on-white) so clinicians read ours the way they read the device's screen.
def apply_lut(map01: np.ndarray, covered: np.ndarray, tint: str) -> np.ndarray:
    base = {"brown": np.array([90.0, 55.0, 25.0]),
            "red": np.array([185.0, 30.0, 45.0])}[tint]
    white = np.array([250.0, 248.0, 246.0])
    img = white[None, None, :] * (1 - map01[..., None]) + base[None, None, :] * map01[..., None]
    img[~covered] = 25.0
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
