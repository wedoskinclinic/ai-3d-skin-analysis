# SPDX-License-Identifier: Apache-2.0
"""Per-vertex UVs for the VGGTFace result mesh.

result.ply is the upstream FLAME template subdivided once and mouth-trimmed
(byte-identical reproduction proven in ai3dskin/recon/topology.py — this module
reuses that machinery and threads the template's UV attribute through the SAME
subdivision + trim, so mesh vertices and atlas UVs can never drift apart).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ai3dskin.recon.topology import REMOVE_KEY, subdivide_faces


def result_vertex_uvs(assets_dir: Path, result_faces: np.ndarray) -> np.ndarray:
    """(N_result, 2) UVs aligned to result.ply's vertex order. Raises if the
    reproduced topology does not match — never guesses correspondences."""
    import open3d as o3d

    tpl = o3d.io.read_triangle_mesh(str(Path(assets_dir) / "flame_template.ply"))
    Vt = np.asarray(tpl.vertices)
    Ft = np.asarray(tpl.triangles).astype(np.int64)
    uvs = np.load(Path(assets_dir) / "flame_template_uvs.npy").astype(np.float64)
    d = pickle.load(open(Path(assets_dir) / "boundary_indices.pkl", "rb"))

    V2, F2, UV2 = subdivide_faces(Vt, Ft, uvs)
    kill = np.zeros(len(V2), bool)
    kill[np.asarray(d[REMOVE_KEY])] = True
    remap = np.cumsum(~kill) - 1
    Fx = remap[F2[~kill[F2].any(axis=1)]]

    if not np.array_equal(Fx, result_faces.astype(np.int64)):
        raise ValueError(
            "reproduced template topology != result.ply — upstream assets "
            "changed; refusing to emit UVs for a mesh they may not match"
        )
    return UV2[~kill]
