# SPDX-License-Identifier: Apache-2.0
"""Part vertex tables on the working topology.

Everything is DERIVED from the pinned assets through the proven topology
reproduction — no hand-authored vertex lists to drift. The lip split uses the
TEMPLATE's own geometry (closed-mouth, canonical), so tables are deterministic
and independent of any scan's reconstruction; an upstream topology change
refuses loudly inside _reproduce_topology instead of mislabelling.

Tables (vertex ids in result.ply indexing):
    up_lip / down_lip     mouth-loop k-ring, split by the fissure frame,
                          oriented so up_lip is the eye side
    mouth                 up_lip ∪ down_lip (the coarse region partiou uses)
    left_eye / right_eye  eyelid boundary loops + k-ring

Brows are deliberately absent: a photo-vs-3D comparison showed brows
tracking well; add them only if evidence demands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai3dskin.recon.topology import (
    _reproduce_topology,
    closure_loops_in_result,
    k_ring,
)

LIP_K = 3
EYE_K = 2


def build(assets_dir: Path, F: np.ndarray, *, lip_k: int = LIP_K,
          eye_k: int = EYE_K) -> dict[str, np.ndarray]:
    F = np.asarray(F, dtype=np.int64)
    rep = _reproduce_topology(assets_dir, F)
    Vtpl = rep["V2"][~rep["kill"]]          # template geometry, result indexing
    loops = closure_loops_in_result(assets_dir, F)
    n = int(F.max()) + 1

    mouth_region = k_ring(F, loops["mouth"], lip_k, n)

    # Fissure frame from the mouth loop on the template: axis 1 of the SVD is
    # "across the slit"; orient it toward the eyes so positive = upper lip.
    P = Vtpl[loops["mouth"]]
    ctr = P.mean(axis=0)
    X = P - ctr
    _, _, W = np.linalg.svd(X, full_matrices=False)
    across = W[1]
    eyes_mid = (Vtpl[loops["left_eye"]].mean(axis=0)
                + Vtpl[loops["right_eye"]].mean(axis=0)) / 2
    if float((eyes_mid - ctr) @ across) < 0:
        across = -across
    t = (Vtpl[mouth_region] - ctr) @ across
    up_lip = mouth_region[t > 0]
    down_lip = mouth_region[t <= 0]
    if len(up_lip) < 8 or len(down_lip) < 8:
        raise ValueError("lip split degenerate — template geometry unexpected")

    return {
        "up_lip": np.sort(up_lip),
        "down_lip": np.sort(down_lip),
        "mouth": np.sort(mouth_region),
        "left_eye": np.sort(k_ring(F, loops["left_eye"], eye_k, n)),
        "right_eye": np.sort(k_ring(F, loops["right_eye"], eye_k, n)),
    }


def build_refined(assets_dir: Path, *, lip_k: int = LIP_K, eye_k: int = EYE_K
                  ) -> dict[str, np.ndarray]:
    """The same tables in REFINED-TEMPLATE indexing — the space the mesh fit
    optimizes in (the upstream pipeline removes the inner-mouth vertices only
    at export). Also returns the reproduction pieces a part-aware fit needs:
    'survivors' (result→refined id lift) and 'result_faces'."""
    import pickle

    import open3d as o3d

    from ai3dskin.recon.topology import REMOVE_KEY, subdivide_faces

    tpl = o3d.io.read_triangle_mesh(str(assets_dir / "flame_template.ply"))
    Vt = np.asarray(tpl.vertices)
    Ft = np.asarray(tpl.triangles).astype(np.int64)
    with open(assets_dir / "boundary_indices.pkl", "rb") as f:
        d = pickle.load(f)
    V2, F2, _ = subdivide_faces(Vt, Ft, np.zeros((len(Vt), 2)))
    kill = np.zeros(len(V2), bool)
    kill[np.asarray(d[REMOVE_KEY])] = True
    survivors = np.where(~kill)[0]
    remap = np.cumsum(~kill) - 1
    Fx = remap[F2[~kill[F2].any(axis=1)]].astype(np.int64)

    tables = build(assets_dir, Fx, lip_k=lip_k, eye_k=eye_k)
    out = {name: survivors[ids] for name, ids in tables.items()}
    out["survivors"] = survivors
    out["result_faces"] = Fx
    return out
