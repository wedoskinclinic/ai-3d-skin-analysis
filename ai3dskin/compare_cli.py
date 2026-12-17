# SPDX-License-Identifier: Apache-2.0
"""Compare two scans of the same person: rigid registration on the least
deformable anatomy (forehead + nasal bridge), then a per-vertex signed
distance field, a displacement vector field and — for metric pairs only —
whole-face volume change. See `ai3dskin.analysis.compare` for the method and its
honesty rules.

Registration that fails its quality gate is a NORMAL outcome, reported as
`ok: false` with the reason — never a number built on a bad alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ai3dskin import outputs


def _load_mesh(path: Path):
    import trimesh

    mesh = trimesh.load(str(path), force="mesh")
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError(f"mesh has no usable geometry: {path}")
    return mesh


def run_compare(base: Path, target: Path, out: Path, *, metric: bool) -> dict[str, Any]:
    from ai3dskin.analysis.compare import compare_meshes
    from ai3dskin.analysis.register import RegistrationQualityError

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = compare_meshes(_load_mesh(Path(base)), _load_mesh(Path(target)),
                                metric=metric)
    except RegistrationQualityError as e:
        payload = {"ok": False, "error": str(e)}
        outputs.put_json(payload, out, "compare.json")
        return payload

    payload = result.to_payload(metric)
    np.save(out / "sdf.npy", result.signed_distance.astype(np.float32))
    (out / "vectors.json").write_text(json.dumps(payload["vector_field"]))
    summary = {
        "ok": True, "metric": metric,
        "volume": payload["volume"], "sdf_stats": payload["sdf_stats"],
        "flags": payload["flags"], "registration": payload["registration"],
        "artifacts": {"sdf": "sdf.npy", "vectors": "vectors.json"},
    }
    from ai3dskin.analysis.stage import json_safe

    outputs.put_json(json_safe(summary), out, "compare.json")
    return summary
