# SPDX-License-Identifier: Apache-2.0
"""Synthetic mesh generators shared by test_register.py and test_compare.py.

Pure numpy — no mesh library dependency, matching the project's test
convention (no new deps). An icosphere subdivided a few times gives a
reasonably uniform vertex density, which both the anchor-region heuristic
and the vector-field grid downsample assume.
"""

from __future__ import annotations

import numpy as np

_PHI = (1.0 + 5.0**0.5) / 2.0


def icosahedron() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [-1, _PHI, 0], [1, _PHI, 0], [-1, -_PHI, 0], [1, -_PHI, 0],
        [0, -1, _PHI], [0, 1, _PHI], [0, -1, -_PHI], [0, 1, -_PHI],
        [_PHI, 0, -1], [_PHI, 0, 1], [-_PHI, 0, -1], [-_PHI, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)
    return verts, faces


def icosphere(subdivisions: int = 2, radius: float = 80.0) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere, subdivided and re-projected to the sphere each round,
    then scaled to `radius` (mm-scale head-sized by default: an 80mm-radius
    sphere is a plausible order-of-magnitude stand-in for a face mesh's
    bounding sphere)."""
    verts, faces = icosahedron()
    for _ in range(subdivisions):
        verts, faces = _subdivide(verts, faces)
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True) * radius
    return verts, faces


def _subdivide(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mid_cache: dict[tuple[int, int], int] = {}
    verts = list(verts)

    def midpoint(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        if key in mid_cache:
            return mid_cache[key]
        m = (verts[i] + verts[j]) / 2.0
        m = m / np.linalg.norm(m)
        verts.append(m)
        idx = len(verts) - 1
        mid_cache[key] = idx
        return idx

    new_faces = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
    return np.asarray(verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int64)


def ellipsoid(subdivisions: int = 2, radii: tuple[float, float, float] = (70.0, 90.0, 60.0)
              ) -> tuple[np.ndarray, np.ndarray]:
    """Sphere stretched per-axis — enough asymmetry to make PCA axis order
    well defined (a perfect sphere has no principal axes to lock onto)."""
    verts, faces = icosphere(subdivisions, radius=1.0)
    verts = verts * np.asarray(radii, dtype=np.float64)
    return verts, faces


def face_like(subdivisions: int = 3, radii: tuple[float, float, float] = (70.0, 90.0, 60.0),
              nose_bump: float = 8.0, nose_width: float = 15.0
              ) -> tuple[np.ndarray, np.ndarray]:
    """An ellipsoid plus a single protruding "nose" bump on the +Z side at
    mid-height/midline. A bare ellipsoid is centrally symmetric enough
    (verts -> -verts is close to a surface self-map) that coarse PCA
    alignment can lock onto a ~180deg-rotated false optimum with a
    deceptively low residual — real faces don't have this problem because
    nothing about them is that symmetric. The bump exists purely to give
    registration tests a shape with one genuine, unambiguous best fit,
    matching what an anchor region built on a real forehead+nose actually
    sees.
    """
    verts, faces = ellipsoid(subdivisions, radii)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    height_frac = (verts[:, 1] - lo[1]) / (hi[1] - lo[1])
    bump = nose_bump * np.exp(
        -(verts[:, 0] ** 2) / (2 * (nose_width / 2.0) ** 2)
        - ((height_frac - 0.5) ** 2) / (2 * 0.15**2)
    )
    verts = verts.copy()
    verts[:, 2] += bump
    return verts, faces


def mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact enclosed volume of a closed, consistently-wound triangle mesh
    via the signed-tetrahedra-from-the-origin sum (divergence theorem
    applied to triangles). Independent of `analysis.compare`'s own SDF-
    integral method — used as ground truth for the volume tests. Sign
    follows face winding; callers take `abs()`."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0


def rotation_from_euler_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rzm @ rym @ rxm
