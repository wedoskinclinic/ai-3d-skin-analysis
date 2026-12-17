# SPDX-License-Identifier: Apache-2.0
"""Tests for analysis/register.py — the rigid registration engine.

All synthetic (icosphere/ellipsoid via tests/fixtures/synthetic_mesh.py): no
real meshes, no network, no GPU, deterministic seeds throughout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai3dskin.analysis import register  # noqa: E402
from ai3dskin.analysis.register import (  # noqa: E402
    KDTREE_BACKEND,
    RegistrationQualityError,
    anchor_mask,
    rigid_register,
)
from fixtures.synthetic_mesh import ellipsoid, face_like, rotation_from_euler_deg  # noqa: E402

FACE_RADII = (70.0, 90.0, 60.0)   # roughly head-sized, asymmetric per axis

try:
    import open3d as _open3d_probe
except ImportError:
    _open3d_probe = None


@pytest.fixture()
def force_open3d_backend():
    """Forces the open3d ICP fallback for the duration of one test, whatever
    the environment's real KDTREE_BACKEND is — this is the path a scipy-less
    fusion image actually runs, and it was NOT exercised by default (the
    scipy path always wins when both are present, which is the common case
    here — see the module docstring). A real bug shipped in this path once
    already (a raw open3d.geometry.KDTreeFlann binding silently returning
    wrong nearest-neighbor matches); this fixture is what would have caught
    it."""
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


def test_kdtree_backend_is_available():
    """The module must resolve to a usable backend in THIS environment —
    a silent 'none' would make every other test below meaningless."""
    assert KDTREE_BACKEND in {"scipy", "open3d"}


def test_anchor_mask_selects_upper_and_midline_only():
    verts, _ = ellipsoid(subdivisions=3, radii=FACE_RADII)
    mask = anchor_mask(verts)
    assert mask.any() and not mask.all()

    lo, hi = verts.min(axis=0), verts.max(axis=0)
    height_frac = (verts[:, 1] - lo[1]) / (hi[1] - lo[1])
    x_center = (lo[0] + hi[0]) / 2.0
    lateral_frac = np.abs(verts[:, 0] - x_center) / (hi[0] - lo[0])

    # Every selected point is either in the forehead band or the midline band —
    # nothing lateral/low (cheeks, jaw, ears) should ever be pulled in.
    forehead = height_frac >= 0.60
    nose_band = (height_frac >= 0.30) & (height_frac <= 0.70) & (lateral_frac <= 0.15)
    assert np.array_equal(mask, forehead | nose_band)

    # A point deep in "cheek" territory (mid-height, well off the midline,
    # and below the forehead band so this is unambiguously testing the
    # nose-band condition rather than overlapping it) must never be selected.
    cheek = (height_frac > 0.35) & (height_frac < 0.60) & (lateral_frac > 0.4)
    assert cheek.any()
    assert not mask[cheek].any()


def _rigidly_transform(verts: np.ndarray, r: np.ndarray, t: np.ndarray,
                        *, noise_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Build TARGET from BASE for a known (R, t) satisfying rigid_register's
    contract: target @ R.T + t ≈ base. Solving for target: target = (base - t) @ R."""
    out = (verts - t) @ r
    if noise_mm:
        out = out + rng.normal(scale=noise_mm, size=out.shape)
    return out


def test_recovers_known_rotation_translation_within_tolerance():
    """5deg rotation + 3mm translation + 0.1mm noise — the
    textbook ICP case: registration must recover the ground truth closely
    and land well inside both QC gates."""
    rng = np.random.default_rng(42)
    # face_like, not a bare ellipsoid: a plain ellipsoid is close enough to
    # centrally symmetric (verts -> -verts is nearly a surface self-map)
    # that coarse PCA alignment can lock onto a deceptively low-residual
    # ~180deg-rotated false optimum. The nose bump breaks that the way a
    # real face's asymmetry does.
    base_verts, base_faces = face_like(subdivisions=3, radii=FACE_RADII)
    r_true = rotation_from_euler_deg(5.0, 3.0, 2.0)
    t_true = np.array([3.0, -1.5, 2.0])

    target_verts = _rigidly_transform(base_verts, r_true, t_true, noise_mm=0.1, rng=rng)
    # Faces are topology only; the anchor's underlying vertex ids are the
    # same mesh, so base_faces double as target_faces here (register.py
    # never reads target_faces for anything but API symmetry).
    r, t, rms, inlier_frac = rigid_register(base_verts, base_faces, target_verts, base_faces)

    angle_err_deg = np.degrees(np.arccos(np.clip((np.trace(r_true.T @ r) - 1) / 2, -1, 1)))
    assert angle_err_deg < 1.0, f"rotation off by {angle_err_deg:.3f} deg"
    t_err = np.linalg.norm(t - t_true)
    assert t_err < 0.5, f"translation off by {t_err:.3f} mm"
    assert rms < 0.5, f"rms {rms:.3f}mm higher than the ~0.1mm noise floor should allow"
    assert inlier_frac > 0.9


def test_open3d_backend_recovers_known_rotation_translation(force_open3d_backend):
    """Same case as test_recovers_known_rotation_translation_within_tolerance,
    forced onto the open3d fallback ICP path (`_icp_via_open3d`) — the path
    that actually runs when scipy is not importable."""
    assert register.KDTREE_BACKEND == "open3d"
    rng = np.random.default_rng(42)
    base_verts, base_faces = face_like(subdivisions=3, radii=FACE_RADII)
    r_true = rotation_from_euler_deg(5.0, 3.0, 2.0)
    t_true = np.array([3.0, -1.5, 2.0])
    target_verts = _rigidly_transform(base_verts, r_true, t_true, noise_mm=0.1, rng=rng)

    r, t, rms, inlier_frac = rigid_register(base_verts, base_faces, target_verts, base_faces)

    angle_err_deg = np.degrees(np.arccos(np.clip((np.trace(r_true.T @ r) - 1) / 2, -1, 1)))
    assert angle_err_deg < 1.0, f"rotation off by {angle_err_deg:.3f} deg"
    assert np.linalg.norm(t - t_true) < 0.5
    assert rms < 0.5
    assert inlier_frac > 0.9


def test_open3d_backend_qc_gate_rejects_low_overlap_pair(force_open3d_backend):
    rng = np.random.default_rng(7)
    base_verts, base_faces = ellipsoid(subdivisions=3, radii=FACE_RADII)
    target_verts = base_verts.copy()
    anchor_idx = np.where(anchor_mask(base_verts))[0]
    corrupt_idx = rng.choice(anchor_idx, size=int(len(anchor_idx) * 0.6), replace=False)
    target_verts[corrupt_idx] += rng.normal(scale=20.0, size=(len(corrupt_idx), 3))

    with pytest.raises(RegistrationQualityError):
        rigid_register(base_verts, base_faces, target_verts, base_faces)


def test_qc_gate_rejects_low_overlap_pair():
    """A pair whose anchor region is only ~40% genuinely shared (the rest
    corrupted far off-surface) must be REJECTED, not silently registered —
    the honest-rejection contract this module exists to enforce."""
    rng = np.random.default_rng(7)
    base_verts, base_faces = ellipsoid(subdivisions=3, radii=FACE_RADII)
    target_verts = base_verts.copy()

    anchor_idx = np.where(anchor_mask(base_verts))[0]
    corrupt_n = int(len(anchor_idx) * 0.6)
    corrupt_idx = rng.choice(anchor_idx, size=corrupt_n, replace=False)
    # Push well past any plausible inlier distance — simulates a region with
    # no honest overlap between the two captures (occlusion, wildly
    # different pose) rather than a merely noisy match.
    target_verts[corrupt_idx] += rng.normal(scale=20.0, size=(corrupt_n, 3))

    with pytest.raises(RegistrationQualityError):
        rigid_register(base_verts, base_faces, target_verts, base_faces)


def test_qc_gate_message_names_the_failing_numbers():
    """The rejection reason must be legible without the logs (a caller
    reports it verbatim as the comparison's `error`)."""
    rng = np.random.default_rng(7)
    base_verts, base_faces = ellipsoid(subdivisions=3, radii=FACE_RADII)
    target_verts = base_verts.copy()
    anchor_idx = np.where(anchor_mask(base_verts))[0]
    corrupt_idx = rng.choice(anchor_idx, size=int(len(anchor_idx) * 0.6), replace=False)
    target_verts[corrupt_idx] += rng.normal(scale=20.0, size=(len(corrupt_idx), 3))

    with pytest.raises(RegistrationQualityError) as exc:
        rigid_register(base_verts, base_faces, target_verts, base_faces)
    msg = str(exc.value)
    assert "rms=" in msg and "inlier_frac=" in msg


def test_determinism():
    rng = np.random.default_rng(1)
    base_verts, base_faces = ellipsoid(subdivisions=2, radii=FACE_RADII)
    r_true = rotation_from_euler_deg(4.0, -2.0, 1.0)
    t_true = np.array([1.0, 0.5, -1.0])
    target_verts = _rigidly_transform(base_verts, r_true, t_true, noise_mm=0.1, rng=rng)

    r1, t1, rms1, if1 = rigid_register(base_verts, base_faces, target_verts, base_faces)
    r2, t2, rms2, if2 = rigid_register(base_verts, base_faces, target_verts, base_faces)

    assert np.array_equal(r1, r2)
    assert np.array_equal(t1, t2)
    assert rms1 == rms2
    assert if1 == if2


def test_too_few_anchor_points_raises_quality_error():
    """A degenerate/near-empty anchor region (e.g. a badly cropped mesh)
    must fail loudly, not divide-by-zero or silently register on nothing."""
    rng = np.random.default_rng(0)
    verts = rng.normal(scale=1.0, size=(10, 3))
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5]], dtype=np.int64)
    with pytest.raises(RegistrationQualityError):
        rigid_register(verts, faces, verts.copy(), faces)
