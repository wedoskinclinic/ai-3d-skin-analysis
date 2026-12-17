# SPDX-License-Identifier: Apache-2.0
"""Forehead extension for the viewer mesh.

The upstream template (`flame_cut`) ends mid-forehead, amputating a large,
clinically important skin region the photos fully see. This module extends
the VIEWER-facing mesh only (result.ply — the science artifact — is never
touched): the top boundary arc is extruded outward ring by ring, following
each boundary vertex's own surface direction with a measured curl-back, and
stops adaptively at the hairline (the front face-mask's edge). UVs continue
into the free atlas space beyond the chart edge at the local texel density,
so the photo-projective pass textures the new region exactly like the rest.

Geometry here is an APPROXIMATION (curvature-continuous extrapolation —
disclosed as `forehead: extended`); the TEXTURE on it is photo-true, which
is what skin analysis reads.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MAX_RINGS = 16
RING_STEP_FRAC = 0.35    # ring step, fraction of local boundary edge length
CURL_PER_RING = 0.10     # radians of backward curl accumulated per ring
MIN_INSIDE_FRAC = 0.5    # stop when fewer boundary verts project inside mask


def top_boundary_arc(V: np.ndarray, F: np.ndarray, canon_R: np.ndarray,
                     canon_c: np.ndarray) -> np.ndarray:
    """The forehead cut: the outer boundary loop's contiguous upper arc, in
    loop order (canonical +Y decides 'upper')."""
    from ai3dskin.recon.topology import boundary_loops

    loops = boundary_loops(F.astype(np.int64))
    outer = max(loops, key=len)
    Vc = (V - canon_c) @ canon_R
    y = Vc[outer, 1]
    thresh = np.percentile(y, 55)
    upper = y > thresh
    # longest contiguous run of upper (cyclic)
    n = len(outer)
    best_start, best_len = 0, 0
    i = 0
    while i < 2 * n:
        if upper[i % n]:
            j = i
            while j < 2 * n and upper[j % n]:
                j += 1
            if j - i > best_len:
                best_start, best_len = i, j - i
            i = j
        else:
            i += 1
    idx = [(best_start + k) % n for k in range(min(best_len, n))]
    return outer[np.asarray(idx, dtype=np.int64)]


def _vertex_neighbors(F: np.ndarray, n: int) -> list[set[int]]:
    nbr: list[set[int]] = [set() for _ in range(n)]
    for a, b, c in F:
        nbr[a].update((b, c))
        nbr[b].update((a, c))
        nbr[c].update((a, b))
    return nbr


def extend_forehead(V: np.ndarray, F: np.ndarray, uv: np.ndarray,
                    assets_dir, *, cam: dict[str, Any] | None = None,
                    face_mask: np.ndarray | None = None,
                    covered: np.ndarray | None = None,
                    max_rings: int = MAX_RINGS
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Returns (V_ext, F_ext, uv_ext, report). Fail-open at the call site.

    cam + face_mask (518² front) provide the hairline stop; covered (the
    atlas occupancy S×S bool) guards against UV collisions."""
    from ai3dskin.recon.topology import canonical_face_frame

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    uv = np.asarray(uv, np.float64)
    R, c = canonical_face_frame(V, F, assets_dir)
    arc = top_boundary_arc(V, F, R, c)
    if len(arc) < 8:
        raise ValueError("top boundary arc too short")

    nbr = _vertex_neighbors(F, len(V))
    arc_set = set(int(a) for a in arc)

    # Per-arc-vertex outward directions from the INNER neighborhood:
    Vc = (V - c) @ R
    dir3 = np.zeros((len(arc), 3))
    dir_uv = np.zeros((len(arc), 2))
    step3 = np.zeros(len(arc))
    step_uv = np.zeros(len(arc))
    for k, b in enumerate(arc):
        inner = [j for j in nbr[b] if j not in arc_set]
        if not inner:
            inner = list(nbr[b])
        ctr3 = Vc[inner].mean(axis=0)
        d3 = Vc[b] - ctr3
        L = np.linalg.norm(d3)
        dir3[k] = d3 / max(L, 1e-12)
        step3[k] = L
        ctru = uv[inner].mean(axis=0)
        du = uv[b] - ctru
        Lu = np.linalg.norm(du)
        dir_uv[k] = du / max(Lu, 1e-12)
        step_uv[k] = Lu
    # smooth along the arc (one box pass, cyclic-free)
    for arr in (dir3, dir_uv):
        sm = arr.copy()
        sm[1:-1] = (arr[:-2] + arr[1:-1] + arr[2:]) / 3
        arr[:] = sm / np.maximum(
            np.linalg.norm(sm, axis=1, keepdims=True), 1e-12)
    step3[:] = np.median(step3)
    step_uv[:] = np.median(step_uv)

    # curl axis per vertex: horizontal, perpendicular to outward dir
    z_axis = np.array([0.0, 0.0, 1.0])
    rings3: list[np.ndarray] = []
    rings_uv: list[np.ndarray] = []
    prev = Vc[arc].copy()
    d_cur = dir3.copy()
    n_rings = 0
    active = np.ones(len(arc), bool)
    for r_i in range(max_rings):
        # curl each direction backward (−Z canonical) by CURL_PER_RING
        axis = np.cross(d_cur, z_axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
        ca, sa = np.cos(CURL_PER_RING), np.sin(CURL_PER_RING)
        d_cur = (d_cur * ca
                 + np.cross(axis, d_cur) * sa
                 + axis * (axis * d_cur).sum(1, keepdims=True) * (1 - ca))
        d_cur /= np.maximum(np.linalg.norm(d_cur, axis=1, keepdims=True), 1e-12)
        ring = prev + d_cur * (step3[:, None] * (1 + RING_STEP_FRAC))
        ring_uv = (rings_uv[-1] if rings_uv else uv[arc]) \
            + dir_uv * step_uv[:, None] * (1 + RING_STEP_FRAC)

        if cam is not None and face_mask is not None:
            from ai3dskin.texturing.photoproject import _project

            world = ring @ R.T + c
            px, Xc = _project(world, cam)
            h, w = face_mask.shape
            xi = np.clip(px[:, 0].astype(int), 0, w - 1)
            yi = np.clip(px[:, 1].astype(int), 0, h - 1)
            inside = (face_mask[yi, xi] > 0.5) & (Xc[:, 2] > 0)
            active = active & inside
        if covered is not None:
            Sc = covered.shape[0]
            cols = np.clip((ring_uv[:, 0] * (Sc - 1)).astype(int), 0, Sc - 1)
            rows = np.clip(((1 - ring_uv[:, 1]) * (Sc - 1)).astype(int), 0, Sc - 1)
            active = active & ~covered[rows, cols]
        # PER-VERTEX stop (hairline OR occupied atlas): frozen columns hold
        # their last position/uv (their quads collapse cleanly); the centre
        # keeps climbing until too few columns remain active.
        ring[~active] = prev[~active]
        ring_uv[~active] = (rings_uv[-1] if rings_uv else uv[arc])[~active]
        if active.mean() < 0.2:
            break
        rings3.append(ring.copy())
        rings_uv.append(ring_uv.copy())
        prev = ring
        n_rings += 1
    if n_rings == 0:
        raise ValueError("hairline immediately above boundary — nothing to add")

    # assemble: new vertices + quad-strip faces
    m = len(arc)
    V_out = [V]
    uv_out = [uv]
    new_faces = []
    prev_ids = arc.copy()
    next_id = len(V)
    for r_i in range(n_rings):
        world = rings3[r_i] @ R.T + c
        ids = np.arange(next_id, next_id + m)
        V_out.append(world)
        uv_out.append(rings_uv[r_i])
        next_id += m
        for k in range(m - 1):
            a, b_ = int(prev_ids[k]), int(prev_ids[k + 1])
            d_, e_ = int(ids[k]), int(ids[k + 1])
            # winding: match the shell's outward orientation
            new_faces.append([a, d_, b_])
            new_faces.append([b_, d_, e_])
        prev_ids = ids

    V_ext = np.vstack(V_out)
    uv_ext = np.vstack(uv_out)
    F_ext = np.vstack([F, np.asarray(new_faces, np.int64)])

    # Light Laplacian smoothing over the new grid (base arc pinned): the
    # per-column freezes leave stair-steps and occasional crossed columns —
    # a few relaxation passes remove notches/tears without moving the seam.
    grid = np.arange(len(V), len(V_ext)).reshape(n_rings, m)
    for _ in range(6):
        for arr, base_row in ((V_ext, V[arc] if False else None),):
            pass
        newV = V_ext.copy()
        newU = uv_ext.copy()
        for r_i in range(n_rings):
            for k in range(m):
                vid = grid[r_i, k]
                nb = []
                if k > 0:
                    nb.append(grid[r_i, k - 1])
                if k < m - 1:
                    nb.append(grid[r_i, k + 1])
                nb.append(grid[r_i - 1, k] if r_i > 0 else arc[k])
                if r_i < n_rings - 1:
                    nb.append(grid[r_i + 1, k])
                newV[vid] = 0.5 * V_ext[vid] + 0.5 * V_ext[nb].mean(axis=0)
                newU[vid] = 0.5 * uv_ext[vid] + 0.5 * uv_ext[nb].mean(axis=0)
        V_ext, uv_ext = newV, newU

    # orient new faces consistently with the global outward winding
    from ai3dskin.recon.topology import mean_outward_normal

    before = mean_outward_normal(V, F)
    tri = V_ext[F_ext[len(F):]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    if float(fn @ before) < 0:
        F_ext[len(F):] = F_ext[len(F):][:, [0, 2, 1]]

    report = {"rings": n_rings, "arc_verts": int(m),
              "added_verts": int(n_rings * m),
              "added_faces": int(2 * (m - 1) * n_rings)}
    logger.info("forehead extended", extra=report)
    return V_ext, F_ext, uv_ext, report
