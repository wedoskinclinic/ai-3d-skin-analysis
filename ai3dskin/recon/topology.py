# SPDX-License-Identifier: Apache-2.0
"""Topology helpers for the VGGTFace result mesh: which vertex is which.

`result.ply` is VGGTFace's FLAME-topology template, subdivided once (pytorch3d
midpoint scheme) with the inner-mouth vertices removed. Everything this
project attaches to the mesh — per-vertex UVs for the texture atlases, the
eye/mouth part tables for part-IoU, the canonical viewing frame — needs to
know which result vertex came from which template vertex.

That correspondence is REPRODUCED here from the template assets VGGTFace ships
(`flame_template.ply`, `boundary_indices.pkl`), read at runtime from the
upstream checkout, and then PROVEN by exact face equality against the
result's own triangles before anything is labelled. If upstream ever changes
its refine/trim, every consumer fails loudly instead of mislabelling
vertices. `subdivide_faces` is an independent numpy implementation of the
standard midpoint subdivision (unique-edge midpoints appended after the base
vertices) — the proof above is what guarantees it matches.

Openings in the result topology, as boundary loops:
  - two eyelid openings (the template's `left/right_eye_indices` rings sit on
    them), and
  - the lip slit left where the inner-mouth vertices were removed (the loop
    nearest the removed set's centroid).
The outer face boundary is never treated as an opening.

This module only LABELS geometry; it never moves a vertex. (The clinic's
internal build also closes the eye and mouth openings for eyes-closed
captures; that mesh modification is not part of this release — see
docs/LIMITATIONS.md.)
"""

from __future__ import annotations

import logging
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

EYE_RING_KEYS = ("left_eye_indices", "right_eye_indices")
REMOVE_KEY = "mouth_indices_refine"   # what their infer removes before export



def subdivide_faces(v: np.ndarray, f: np.ndarray, attr: np.ndarray):
    """Numpy twin of vggtface utils.subdivide_meshes (pytorch3d scheme):
    unique-edge midpoints appended after the base vertices, faces [f0,f1,f2,f3]."""
    e12 = f[:, [1, 2]]; e20 = f[:, [2, 0]]; e01 = f[:, [0, 1]]
    edges = np.sort(np.concatenate([e12, e20, e01]), axis=1)
    E = edges.shape[0]; V = v.shape[0]
    h = E * edges[:, 0] + edges[:, 1]
    u, inv = np.unique(h, return_inverse=True)
    ue = np.stack([u // E, u % E], axis=1)
    f2e = inv.reshape(3, f.shape[0]).T + V
    f0 = np.stack([f[:, 0], f2e[:, 2], f2e[:, 1]], axis=1)
    f1 = np.stack([f[:, 1], f2e[:, 0], f2e[:, 2]], axis=1)
    f2_ = np.stack([f[:, 2], f2e[:, 1], f2e[:, 0]], axis=1)
    return (np.concatenate([v, v[ue].mean(1)]),
            np.concatenate([f0, f1, f2_, f2e]),
            np.concatenate([attr, attr[ue].mean(1)]))


def _reproduce_topology(assets_dir: Path, result_faces: np.ndarray) -> dict:
    """Reproduce refine+trim from the template and PROVE it by exact face
    equality. Returns the pkl dict, the survivor remap, and the removed-set
    centroid (for mouth-loop identification)."""
    import open3d as o3d

    tpl = o3d.io.read_triangle_mesh(str(assets_dir / "flame_template.ply"))
    Vt = np.asarray(tpl.vertices)
    Ft = np.asarray(tpl.triangles).astype(np.int64)
    d = pickle.load(open(assets_dir / "boundary_indices.pkl", "rb"))

    V2, F2, _ = subdivide_faces(Vt, Ft, np.zeros((len(Vt), 2)))
    kill = np.zeros(len(V2), bool)
    kill[np.asarray(d[REMOVE_KEY])] = True
    remap = np.cumsum(~kill) - 1
    Fx = remap[F2[~kill[F2].any(axis=1)]]

    if not np.array_equal(Fx, result_faces.astype(np.int64)):
        raise ValueError(
            "reproduced template topology does not match result.ply — the "
            "vendored repo's refine/trim changed; eye completion must not guess"
        )
    return {"pkl": d, "remap": remap, "kill": kill,
            "mouth_centroid": V2[kill].mean(axis=0), "V2": V2}


def eye_ring_indices_in_result(assets_dir: Path, result_faces: np.ndarray) -> np.ndarray:
    """The pkl's base-space eyelid ring vertices, in result.ply indexing."""
    rep = _reproduce_topology(assets_dir, result_faces)
    rings = np.concatenate([np.asarray(rep["pkl"][k]) for k in EYE_RING_KEYS])
    if rep["kill"][rings].any():
        raise ValueError("an eyelid ring vertex is in the removed set — assets changed")
    return rep["remap"][rings]


def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """Closed vertex loops of edges used by exactly one face."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                faces[:, [2, 0]]]), axis=1)
    cnt = Counter(map(tuple, e))
    adj: dict[int, list[int]] = {}
    for (a, b), c in cnt.items():
        if c == 1:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, cur, prev = [start], start, None
        while True:
            seen.add(cur)
            nxt = [n for n in adj[cur] if n != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            if cur == start:
                break
            loop.append(cur)
            seen.add(cur)
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def closure_loops_in_result(assets_dir: Path, result_faces: np.ndarray
                            ) -> dict[str, np.ndarray]:
    """The three openings to close, as FULL boundary loops in result indexing:
    {'left_eye': …, 'right_eye': …, 'mouth': …}. Raises when the structure is
    not what the pinned template produces — never guesses."""
    rep = _reproduce_topology(assets_dir, result_faces)
    loops = boundary_loops(result_faces.astype(np.int64))
    out: dict[str, np.ndarray] = {}
    for key, name in zip(EYE_RING_KEYS, ("left_eye", "right_eye")):
        ring = set(rep["remap"][np.asarray(rep["pkl"][key])].tolist())
        hosts = [l for l in loops if ring & set(l.tolist())]
        if len(hosts) != 1 or not ring <= set(hosts[0].tolist()):
            raise ValueError(f"{name} ring does not sit on exactly one boundary loop")
        out[name] = hosts[0]
    eye_ids = {id(out["left_eye"]), id(out["right_eye"])}
    rest = [l for l in loops if id(l) not in eye_ids]
    if not rest:
        raise ValueError("no candidate mouth loop")
    Vs = rep["V2"][~rep["kill"]]
    dists = [np.linalg.norm(Vs[l].mean(axis=0) - rep["mouth_centroid"]) for l in rest]
    out["mouth"] = rest[int(np.argmin(dists))]
    # The outer face boundary must never be welded shut: the mouth loop must
    # sit right on the removed set, everything else far away.
    if min(dists) > 0.05:
        raise ValueError("mouth loop identification failed (nearest loop too far)")
    return out


def k_ring(faces: np.ndarray, seeds: np.ndarray, k: int, n_verts: int) -> np.ndarray:
    """Vertex indices within k edge-hops of the seeds (seeds included)."""
    nbr: dict[int, set[int]] = {}
    for a, b, c in faces:
        nbr.setdefault(int(a), set()).update((int(b), int(c)))
        nbr.setdefault(int(b), set()).update((int(a), int(c)))
        nbr.setdefault(int(c), set()).update((int(a), int(b)))
    region = set(int(s) for s in seeds)
    frontier = set(region)
    for _ in range(k):
        frontier = {n for v in frontier for n in nbr.get(v, ())} - region
        region |= frontier
    return np.fromiter(region, dtype=np.int64)


def face_frame(V: np.ndarray, e_left: np.ndarray, e_right: np.ndarray,
               mouth: np.ndarray, outward: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """Canonical face frame from the two eye centroids + mouth centroid:
    +Y up (eyes above mouth), +Z out of the face, +X completing
    right-handed. Returns (R with the new axes as COLUMNS, centroid);
    apply as (V - centroid) @ R.

    `outward` is a vector known to point out of the face and fixes the
    nose-side sign. The former percentile-extent guess assumed the nose
    reaches farther from the centroid than the shell rim curls back —
    false on deeply-curved shells (an earlier build shipped a
    back-facing GLB). Winding-derived normals are truth, not a guess.

    Why: recon meshes land in the BA's arbitrary gauge — viewers got a
    glancing first view and orbit fought the user (end-to-end test). Rotation
    only, so nothing metric changes and no mirroring can occur."""
    eye_mid = (e_left + e_right) / 2
    y = eye_mid - mouth
    y = y / np.linalg.norm(y)
    z = np.cross(e_left - e_right, y)
    n = np.linalg.norm(z)
    if n < 1e-12:
        raise ValueError("degenerate eye/mouth geometry — cannot orient")
    z = z / n
    d = float(z @ outward)
    if abs(d) < 1e-6 * np.linalg.norm(outward):
        raise ValueError("outward hint perpendicular to face axis — cannot orient")
    if d < 0:
        z = -z
    x = np.cross(y, z)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    c = V.mean(axis=0)
    return np.stack([x, y, z], axis=1), c


def mean_outward_normal(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted mean triangle normal (unnormalized). For an open face
    shell whose winding comes from the FLAME template (byte-identically
    reproduced), this points decisively out of the face."""
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n.sum(axis=0)


def canonical_face_frame(V: np.ndarray, F: np.ndarray, assets_dir: Path
                         ) -> tuple[np.ndarray, np.ndarray]:
    """face_frame driven by the template's own eye/mouth boundary loops,
    nose side fixed by the template-derived winding."""
    loops = closure_loops_in_result(assets_dir, F)
    return face_frame(
        V,
        V[loops["left_eye"]].mean(axis=0),
        V[loops["right_eye"]].mean(axis=0),
        V[loops["mouth"]].mean(axis=0),
        outward=mean_outward_normal(V, F),
    )
