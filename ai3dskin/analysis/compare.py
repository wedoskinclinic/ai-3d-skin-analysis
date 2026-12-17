# SPDX-License-Identifier: Apache-2.0
"""Registered scan-pair comparison — the compare engine (registration, signed
distance, volume, and the honesty rules below).

`compare_meshes()` registers TARGET onto BASE (via `analysis.register`) and
turns the aligned pair into everything a comparison report's `volume` /
`artifacts` sections need: a per-base-vertex signed distance field, whole-face
volume (metric pairs only), a down-sampled displacement vector field, and a
confounder heuristic. Registration failure is NOT caught here — it propagates
`RegistrationQualityError` so the caller (whatever drives the comparison) can report
an honest `ok=false` instead of shipping numbers built on a bad alignment.

Design decision: v1 volume is WHOLE-FACE only. Per-zone volume
needs a landmark-anchored region engine that does not exist yet — the 3D part
tables built so far (`ai3dskin/recon/part_tables.py`) cover lips/mouth/eyes
only, nothing resembling forehead/cheek/jaw zones. Rather than fabricate zone
numbers from an engine that isn't there, `volume.zones` always ships as an
empty dict with `zones_reason` explaining why — a consumer renders "not
available", never a silent zero.

Honesty rules enforced here (device-mismatch is NOT — that is the caller's
concern):
  * `whole_face_ml` and the confounder flag/reason are `None`/`False` whenever
    `metric=False` was passed to `compare_meshes()`, full stop — no ml number
    is ever computed for a non-metric pair, so there is nothing for
    `to_payload()` to accidentally leak later.
  * `to_payload(metric=...)` is a SECOND, independent gate: even if a caller
    holds a metric `ComparisonResult`, calling `to_payload(metric=False)`
    (e.g. a downstream consumer flips it after its own device-mismatch check)
    suppresses every ml number in the emitted dict without needing a second
    computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ai3dskin.analysis import register

# ≈ area of a single cosmetic treatment zone (one cheek / half a forehead,
# order of magnitude) — NOT a real anatomical boundary (those don't exist
# until a per-zone engine is built). Used only to scale abs_mean into a
# volume-equivalent so the confounder heuristic can tell "the whole face
# moved" from "one area moved a lot": for a change confined to an area at or
# below this reference, whole_face_ml and the abs_mean-scaled noise proxy
# come out approximately equal (both integrate the same displacement over
# the same small area), so it clears the gate; a change spread over an area
# much larger than this (typically: the whole face) makes whole_face_ml grow
# past the proxy by the same ratio the change's area exceeds the reference.
CONFOUNDER_REFERENCE_ZONE_MM2 = 4000.0
CONFOUNDER_FLOOR_ML = 1.5
CONFOUNDER_MULTIPLIER = 3.0

VECTOR_FIELD_TARGET_POINTS = 500

ZONES_DEFERRED_REASON = (
    "per-zone volume requires a landmark-anchored region engine that is not "
    "built yet — whole-face volume, the signed-"
    "distance field and the displacement vector field are computed instead"
)


@dataclass
class ComparisonResult:
    """Raw comparison output — arrays stay numpy so a caller (or a test) can
    do further math without a round trip through JSON. `to_payload()` is the
    one place this gets rounded, unitized and honesty-gated for a wire body.
    """

    registration: register.RegistrationResult
    signed_distance: np.ndarray            # (N_base,) same units as input verts
    per_vertex_area: np.ndarray            # (N_base,) units^2
    target_verts_registered: np.ndarray    # (N_target,3) target in base's frame
    sdf_stats: dict[str, float]
    whole_face_ml: float | None
    zones: dict[str, Any]
    zones_reason: str
    vector_field: list[dict[str, np.ndarray | float]]
    confounder_flag: bool
    confounder_reason: str | None
    metric: bool

    def to_payload(self, metric: bool | None = None) -> dict[str, Any]:
        """JSON-safe dict for the comparison report / a stored comparison
        record. `metric=None` (default) uses the flag `compare_meshes()` was
        called with; passing an explicit value can only ever narrow it
        (`show_metric = metric AND self.metric`) — a caller cannot resurrect
        ml numbers that were never computed."""
        show_metric = self.metric if metric is None else bool(metric and self.metric)
        whole_face_ml = (
            round(self.whole_face_ml, 4)
            if show_metric and self.whole_face_ml is not None
            else None
        )
        confounder_flag = bool(self.confounder_flag) if show_metric else False
        return {
            "scale": "mm" if show_metric else "unitless",
            "registration": {
                "rms": round(self.registration.rms, 4),
                "inlier_frac": round(self.registration.inlier_frac, 4),
                "iterations": self.registration.iterations,
                "kdtree_backend": self.registration.kdtree_backend,
            },
            "volume": {
                "whole_face_ml": whole_face_ml,
                "zones": {},
                "zones_reason": self.zones_reason,
            },
            "sdf_stats": {k: round(v, 4) for k, v in self.sdf_stats.items()},
            "vector_field": [
                {
                    "origin": [round(float(c), 3) for c in v["origin"]],
                    "delta": [round(float(c), 3) for c in v["delta"]],
                    "length": round(float(v["length"]), 4),
                }
                for v in self.vector_field
            ],
            "flags": {
                "confounder_flag": confounder_flag,
                "confounder_reason": self.confounder_reason if confounder_flag else None,
            },
        }


def _as_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Accepts a `trimesh.Trimesh` (or anything duck-typed the same way —
    `.vertices`/`.faces`) or a plain `(verts, faces)` pair, so tests can stay
    on bare numpy (house convention: no new deps in tests/) while a
    caller can pass trimesh objects straight through."""
    if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
        return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    verts, faces = mesh
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _grid_downsample_indices(verts: np.ndarray, target_n: int) -> np.ndarray:
    """Deterministic, roughly-uniform downsample to ~target_n vertices.

    Grid bucketing, not farthest-point sampling: FPS needs an O(n) re-scan
    (or a KD-tree update) per point picked, which is wasted precision for a
    display vector field that only needs an even spread, not FPS's stronger
    minimum-separation guarantee. One pass: size a voxel so the mesh's own
    bounding-box volume holds ~target_n of them, keep one vertex per
    occupied voxel (nearest to that voxel's center). Fully deterministic —
    bucket keys are built by scanning vertices in index order and the
    result is index-sorted before return, so nothing depends on dict/hash
    iteration order.
    """
    n = len(verts)
    target_n = max(1, min(target_n, n))
    if target_n >= n:
        return np.arange(n, dtype=np.int64)

    lo, hi = verts.min(axis=0), verts.max(axis=0)
    extent = np.maximum(hi - lo, 1e-9)
    voxel = max(float(np.prod(extent) / target_n) ** (1.0 / 3.0), 1e-6)

    coords = np.floor((verts - lo) / voxel).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, c in enumerate(map(tuple, coords)):
        buckets.setdefault(c, []).append(i)

    picked: list[int] = []
    for c, idxs in buckets.items():
        if len(idxs) == 1:
            picked.append(idxs[0])
            continue
        center = lo + (np.array(c, dtype=np.float64) + 0.5) * voxel
        d = np.linalg.norm(verts[idxs] - center, axis=1)
        picked.append(idxs[int(np.argmin(d))])
    picked.sort()
    return np.asarray(picked, dtype=np.int64)


def compare_meshes(
    base: Any, target: Any, *, metric: bool,
    rms_gate_mm: float = register.DEFAULT_RMS_GATE_MM,
    inlier_gate: float = register.DEFAULT_INLIER_GATE,
    vector_field_points: int = VECTOR_FIELD_TARGET_POINTS,
) -> ComparisonResult:
    """Register `target` onto `base` and compute the full comparison.

    `base` / `target` are each a `trimesh.Trimesh`-like object or a
    `(vertices, faces)` pair. `metric=True` asserts the inputs are a
    same-device, millimeter-scale depth-sensor pair (honesty
    rule) — pass `False` for anything else (cross-session vggt, mixed
    engines) and no volume/ml number is computed at all.

    `rms_gate_mm`/`inlier_gate` pass straight through to
    `analysis.register.rigid_register`; the mm-scaled default only makes
    sense for `metric=True` callers — a non-metric pair should pass a gate
    scaled to that mesh's own units (see `register.rigid_register`).

    Raises `analysis.register.RegistrationQualityError` when the pair will
    not register within gate — deliberately not caught here.
    """
    base_verts, base_faces = _as_arrays(base)
    target_verts, target_faces = _as_arrays(target)

    reg = register.register_full(
        base_verts, base_faces, target_verts, target_faces,
        rms_gate_mm=rms_gate_mm, inlier_gate=inlier_gate,
    )
    target_registered = target_verts @ reg.R.T + reg.t

    base_normals = register.vertex_normals(base_verts, base_faces)
    base_areas = register.vertex_areas(base_verts, base_faces)

    nn_dist, nn_idx = register.nearest_neighbor(base_verts, target_registered)
    displacement = target_registered[nn_idx] - base_verts   # (N,3) base -> nearest target point
    sign = np.sign(np.einsum("ij,ij->i", base_normals, displacement))
    sign[sign == 0] = 1.0
    signed_distance = sign * nn_dist

    sdf_stats = {
        "p5": float(np.percentile(signed_distance, 5)),
        "p50": float(np.percentile(signed_distance, 50)),
        "p95": float(np.percentile(signed_distance, 95)),
        "mean": float(np.mean(signed_distance)),
        "abs_mean": float(np.mean(np.abs(signed_distance))),
    }

    whole_face_ml: float | None = None
    confounder_flag = False
    confounder_reason: str | None = None
    if metric:
        whole_face_ml = float(np.sum(signed_distance * base_areas) / 1000.0)
        threshold_ml = max(
            CONFOUNDER_FLOOR_ML,
            CONFOUNDER_MULTIPLIER * sdf_stats["abs_mean"] * CONFOUNDER_REFERENCE_ZONE_MM2 / 1000.0,
        )
        if abs(whole_face_ml) > threshold_ml:
            confounder_flag = True
            confounder_reason = (
                f"whole-face volume changed {whole_face_ml:+.2f} ml against a "
                f"{threshold_ml:.2f} ml localized-treatment noise floor — check for a "
                f"non-treatment cause (weight change, hydration, positioning) before "
                f"attributing this to a treated zone"
            )

    vec_idx = _grid_downsample_indices(base_verts, vector_field_points)
    vector_field = [
        {
            "origin": base_verts[i],
            "delta": displacement[i],
            "length": float(np.linalg.norm(displacement[i])),
        }
        for i in vec_idx
    ]

    return ComparisonResult(
        registration=reg,
        signed_distance=signed_distance,
        per_vertex_area=base_areas,
        target_verts_registered=target_registered,
        sdf_stats=sdf_stats,
        whole_face_ml=whole_face_ml,
        zones={},
        zones_reason=ZONES_DEFERRED_REASON,
        vector_field=vector_field,
        confounder_flag=confounder_flag,
        confounder_reason=confounder_reason,
        metric=metric,
    )
