# SPDX-License-Identifier: Apache-2.0
"""Tests for analysis/compare.py — the comparison engine.

All synthetic (`tests/fixtures/synthetic_mesh.py`), deterministic seeds, no
network/GPU. `face_like()` (an asymmetric ellipsoid + nose bump), not a bare
sphere/ellipsoid: a centrally-symmetric shape makes the PCA coarse-alignment
step in `analysis.register` genuinely ambiguous (see test_register.py's own
note on this) — real faces don't have that problem, and neither should the
test fixtures exercising registration.

Volume/SDF fixtures displace only the NON-ANCHOR vertices (`~anchor_mask`)
along their own normal, leaving forehead+nose untouched. This mirrors the
architecture's actual assumption (the anchor is the least-deformable part
and should register near-perfectly; the rest of the face is what changes),
which a synthetic pair that scales the WHOLE mesh — including the anchor —
does not: that setup asks ICP to rigidly fit a non-rigid deformation on the
very patch it registers against, and the resulting residual swamps the
signal at any test-sized delta. With the anchor untouched, registration
converges to ~identity and `whole_face_ml` can be checked against an
independent, closed-form expectation (`dr * area of the displaced
vertices`) built from `analysis.register`'s own (already-tested) area
weights — the thing actually under test here is the registration + nearest-
neighbor + sign + aggregation pipeline, not the area formula.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai3dskin.analysis import register  # noqa: E402
from ai3dskin.analysis.compare import (  # noqa: E402
    CONFOUNDER_FLOOR_ML,
    ZONES_DEFERRED_REASON,
    compare_meshes,
)
from fixtures.synthetic_mesh import face_like  # noqa: E402

FACE_RADII = (70.0, 90.0, 60.0)
TEST_RMS_GATE_MM = 2.0

try:
    import open3d as _open3d_probe
except ImportError:
    _open3d_probe = None


@pytest.fixture()
def force_open3d_backend():
    """See test_register.py's fixture of the same name — forces the whole
    pipeline (register.py's ICP AND compare.py's own signed-distance search)
    onto the non-scipy fallback for one test."""
    if _open3d_probe is None:
        pytest.skip("open3d not importable in this environment")
    original_backend, original_o3d = register.KDTREE_BACKEND, getattr(register, "_o3d", None)
    register.KDTREE_BACKEND = "open3d"
    register._o3d = _open3d_probe
    try:
        yield
    finally:
        register.KDTREE_BACKEND = original_backend
        register._o3d = original_o3d


def _non_anchor_bump(dr_mm: float, subdivisions: int = 3):
    """base/target pair: every NON-anchor vertex pushed `dr_mm` outward along
    its own normal; the anchor (forehead + nose) is untouched."""
    base_verts, base_faces = face_like(subdivisions=subdivisions, radii=FACE_RADII)
    mask = register.anchor_mask(base_verts)
    normals = register.vertex_normals(base_verts, base_faces)
    target_verts = base_verts.copy()
    target_verts[~mask] = base_verts[~mask] + normals[~mask] * dr_mm
    return base_verts, base_faces, target_verts, mask


def test_sdf_sign_and_whole_face_volume_match_independent_area_formula():
    dr = 1.0
    base_verts, base_faces, target_verts, anchor = _non_anchor_bump(dr)

    result = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )

    # Displaced along the outward normal -> positive, essentially everywhere
    # it actually moved. The untouched anchor carries no real signal, so its
    # sign is noise and deliberately excluded from this check.
    assert np.mean(result.signed_distance[~anchor] > 0) > 0.95

    areas = register.vertex_areas(base_verts, base_faces)
    analytic_ml = float(areas[~anchor].sum()) * dr / 1000.0
    assert result.whole_face_ml is not None
    rel_err = abs(result.whole_face_ml - analytic_ml) / analytic_ml
    assert rel_err < 0.02, (
        f"whole_face_ml={result.whole_face_ml:.4f}ml vs "
        f"analytic={analytic_ml:.4f}ml ({rel_err:.2%} off)"
    )

    lengths = np.array([v["length"] for v in result.vector_field])
    assert len(lengths) > 50
    # The field samples both the displaced surface (~dr) and the untouched
    # anchor (~0) — both must show up.
    assert lengths.max() > 0.8 * dr
    assert lengths.min() < 0.2 * dr


def test_open3d_backend_sdf_and_volume_match_independent_area_formula(force_open3d_backend):
    """Same check, forced onto the open3d fallback for both register.py's
    ICP and compare.py's own nearest-neighbor search — the path that
    actually runs when scipy is not importable, and where a real bug
    (a raw open3d KDTreeFlann binding returning silently wrong matches) once
    shipped undetected because nothing exercised it."""
    dr = 1.0
    base_verts, base_faces, target_verts, anchor = _non_anchor_bump(dr)

    result = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert result.registration.kdtree_backend == "open3d"
    assert np.mean(result.signed_distance[~anchor] > 0) > 0.95

    areas = register.vertex_areas(base_verts, base_faces)
    analytic_ml = float(areas[~anchor].sum()) * dr / 1000.0
    rel_err = abs(result.whole_face_ml - analytic_ml) / analytic_ml
    assert rel_err < 0.02, (
        f"whole_face_ml={result.whole_face_ml:.4f}ml vs analytic={analytic_ml:.4f}ml "
        f"({rel_err:.2%} off)"
    )


def test_volume_none_and_confounder_silent_when_not_metric():
    base_verts, base_faces, target_verts, _ = _non_anchor_bump(1.0)
    result = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=False, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert result.whole_face_ml is None
    assert result.confounder_flag is False
    assert result.confounder_reason is None
    payload = result.to_payload()
    assert payload["scale"] == "unitless"
    assert payload["volume"]["whole_face_ml"] is None


def test_zones_are_deferred_empty_with_reason():
    """v1 never fabricates per-zone numbers — empty dict + a real reason,
    every time, metric or not."""
    base_verts, base_faces, target_verts, _ = _non_anchor_bump(1.0)
    for metric in (True, False):
        result = compare_meshes(
            (base_verts, base_faces), (target_verts, base_faces),
            metric=metric, rms_gate_mm=TEST_RMS_GATE_MM,
        )
        assert result.zones == {}
        assert result.zones_reason == ZONES_DEFERRED_REASON
        payload = result.to_payload()
        assert payload["volume"]["zones"] == {}
        assert payload["volume"]["zones_reason"] == ZONES_DEFERRED_REASON


def test_confounder_fires_on_global_inflation_not_on_local_bump():
    # Global: nearly the whole face (everything but the anchor) moves — the
    # weight-change-shaped confound.
    base_verts, base_faces, global_target, _ = _non_anchor_bump(1.0)
    global_result = compare_meshes(
        (base_verts, base_faces), (global_target, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert global_result.confounder_flag is True
    assert global_result.confounder_reason is not None

    # Local: a small patch near one pole moves, everything else — including
    # the rest of the anchor — is untouched. Sized (via the module's own
    # vertex-area math) to stay comfortably under CONFOUNDER_FLOOR_ML.
    normals = register.vertex_normals(base_verts, base_faces)
    areas = register.vertex_areas(base_verts, base_faces)
    pole = base_verts[np.argmax(base_verts[:, 1])]   # the mesh's own highest point
    bump_idx = np.argsort(np.linalg.norm(base_verts - pole, axis=1))[:12]
    dr_local = 0.8
    predicted_ml = float(areas[bump_idx].sum()) * dr_local / 1000.0
    assert predicted_ml < CONFOUNDER_FLOOR_ML * 0.8, (
        "test bump too large to be a meaningful 'local, not a confound' case"
    )

    local_target = base_verts.copy()
    local_target[bump_idx] = base_verts[bump_idx] + normals[bump_idx] * dr_local
    local_result = compare_meshes(
        (base_verts, base_faces), (local_target, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert local_result.confounder_flag is False
    assert local_result.confounder_reason is None


def test_to_payload_metric_override_can_only_narrow():
    """Passing metric=False to to_payload() must suppress ml numbers even on
    a ComparisonResult computed with metric=True — and metric=True at
    to_payload time must NOT resurrect numbers that were never computed."""
    base_verts, base_faces, target_verts, _ = _non_anchor_bump(1.0)

    metric_result = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert metric_result.to_payload(metric=False)["volume"]["whole_face_ml"] is None
    assert metric_result.to_payload(metric=False)["scale"] == "unitless"
    assert metric_result.to_payload()["volume"]["whole_face_ml"] is not None

    non_metric_result = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=False, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert non_metric_result.to_payload(metric=True)["volume"]["whole_face_ml"] is None


def test_registration_failure_propagates_not_swallowed():
    """compare_meshes must NOT catch a bad registration and paper over it —
    the caller depends on this to report an honest ok=false."""
    rng = np.random.default_rng(3)
    base_verts, base_faces = face_like(subdivisions=3, radii=FACE_RADII)
    target_verts = base_verts.copy()
    anchor_idx = np.where(register.anchor_mask(base_verts))[0]
    corrupt_idx = rng.choice(anchor_idx, size=int(len(anchor_idx) * 0.6), replace=False)
    target_verts[corrupt_idx] += rng.normal(scale=20.0, size=(len(corrupt_idx), 3))

    with pytest.raises(register.RegistrationQualityError):
        compare_meshes((base_verts, base_faces), (target_verts, base_faces), metric=True)


def test_determinism():
    base_verts, base_faces, target_verts, _ = _non_anchor_bump(1.0, subdivisions=2)
    r1 = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    r2 = compare_meshes(
        (base_verts, base_faces), (target_verts, base_faces),
        metric=True, rms_gate_mm=TEST_RMS_GATE_MM,
    )
    assert np.array_equal(r1.signed_distance, r2.signed_distance)
    assert r1.whole_face_ml == r2.whole_face_ml
    assert r1.confounder_flag == r2.confounder_flag
    assert r1.to_payload() == r2.to_payload()
