# SPDX-License-Identifier: Apache-2.0
"""Standardized lit-CLAY renders per run. Texture masks geometry failures —
one test run's textured posters looked fine over a mouth reconstructed
~11 mm open; the lit clay showed it instantly. Every run now ships a fixed
set of clay views so shape regressions are visible without local tooling.

Pure-matplotlib (already a dependency via texturing.encode); Lambertian
two-light shading, canonical face frame, fixed cameras. `render_views` is the
pure testable core; `clay_grid` is the result.ply wrapper the pipeline calls.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# (name, elev, azim, zoom, band) — band frames a vertical slice of the face
# (fractions of the plot-frame up axis), None = whole head.
VIEWS: tuple = (
    ("front", 0, 0, 1.0, None),
    ("threequarter", 8, 35, 1.0, None),
    ("profile", 0, 78, 1.0, None),
    ("mouth", -8, 0, 1.0, (0.05, 0.42)),
    ("eyes", 4, 0, 1.0, (0.55, 0.95)),
)

KEY_LIGHT = np.array([0.8, 0.3, 0.5])
FILL_LIGHT = np.array([0.6, -0.6, 0.1])


def render_views(V_plot: np.ndarray, F: np.ndarray, out_dir: Path,
                 *, views: tuple = VIEWS, prefix: str = "clay-",
                 dpi: int = 120) -> list[Path]:
    """Lit clay renders of a mesh already in PLOT frame (+x toward the
    default camera, +z up). Never raises for a cosmetic — returns what it
    managed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tri = V_plot[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    k = KEY_LIGHT / np.linalg.norm(KEY_LIGHT)
    f = FILL_LIGHT / np.linalg.norm(FILL_LIGHT)
    sh = 0.15 + 0.65 * np.clip(n @ k, 0, 1) + 0.25 * np.clip(n @ f, 0, 1)
    colors = np.stack([sh] * 3, axis=1).clip(0, 1)

    z = V_plot[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    out: list[Path] = []
    for name, elev, azim, zoom, band in views:
        try:
            if band is None:
                sel = np.ones(len(V_plot), bool)
            else:
                lo = z0 + band[0] * (z1 - z0)
                hi = z0 + band[1] * (z1 - z0)
                sel = (z >= lo) & (z <= hi)
                if sel.sum() < 8:
                    sel = np.ones(len(V_plot), bool)
            ctr = V_plot[sel].mean(0)
            r = float(np.abs(V_plot[sel] - ctr).max()) * 1.02 / zoom

            fig = plt.figure(figsize=(5, 6), dpi=dpi)
            ax = fig.add_subplot(111, projection="3d")
            coll = Poly3DCollection(tri, linewidths=0)
            coll.set_facecolor(colors)
            coll.set_edgecolor("none")
            ax.add_collection3d(coll)
            for setter, kk in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
                setter(ctr[kk] - r, ctr[kk] + r)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            try:
                ax.set_box_aspect((1, 1, 1))
            except AttributeError:
                pass
            p = out_dir / f"{prefix}{name}.png"
            fig.savefig(p, bbox_inches="tight", transparent=False)
            plt.close(fig)
            out.append(p)
        except Exception:  # noqa: BLE001 — cosmetic; ship what rendered
            logger.exception("clay view failed", extra={"view": name})
            continue
    return out


def clay_grid(result_ply: Path, assets_dir: Path, out_dir: Path) -> list[Path]:
    """Canonical-frame clay views of a run's result.ply."""
    import open3d as o3d

    from ai3dskin.recon.topology import canonical_face_frame

    mesh = o3d.io.read_triangle_mesh(str(result_ply))
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles).astype(np.int64)
    R, c = canonical_face_frame(V, F, assets_dir)
    Vc = (V - c) @ R
    # canonical (x right, y up, z out of face) → plot frame (x out, y right, z up)
    return render_views(Vc[:, [2, 0, 1]], F, out_dir)
