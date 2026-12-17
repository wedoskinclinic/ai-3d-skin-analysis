# SPDX-License-Identifier: Apache-2.0
"""Tests for texturing/photoproject.py — photo-projective texturing.

The flow-sign test pins a convention that was settled EMPIRICALLY on real
data (a real device export: right sign 0.81 SSIM, wrong sign 0.66) —
synthetic here so the pin survives refactors without a GPU round-trip.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.texturing import photoproject as pp  # noqa: E402


def _quad(z: float = 0.0, size: float = 100.0):
    """Two-triangle quad in the XY plane at depth z, facing +Z."""
    V = np.array([[-size, -size, z], [size, -size, z],
                  [size, size, z], [-size, size, z]], np.float64)
    F = np.array([[0, 2, 1], [0, 3, 2]], np.int64)  # faces -Z (the camera)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    return V, F, uv


def _camera(f: float = 600.0):
    return {"K": np.array([[f, 0, 259.0], [0, f, 259.0], [0, 0, 1]]),
            "rvec": np.zeros(3),
            "tvec": np.array([0.0, 0.0, 500.0]),
            "rms": 0.0, "n_used": 999}


def test_bilinear_exact_on_gradient():
    img = np.dstack([np.tile(np.arange(64, dtype=np.float32), (64, 1))] * 3)
    pts = np.array([[10.5, 3.0], [0.0, 0.0], [62.5, 60.0]])
    out = pp._bilinear(img, pts)
    assert np.allclose(out[:, 0], [10.5, 0.0, 62.5], atol=1e-4)


def test_crop_to_full_portrait_and_landscape():
    # portrait 4024×3036 (H>W): crop offset is vertical
    px = np.array([[0.0, 0.0], [518.0, 518.0], [259.0, 259.0]])
    full = pp.crop_to_full(px.copy(), (4024, 3036))
    s = 3036 / 518
    assert np.allclose(full[0], [0, (4024 - 3036) // 2])
    assert np.allclose(full[2], [259 * s, 259 * s + (4024 - 3036) // 2])
    # landscape
    full2 = pp.crop_to_full(px.copy(), (300, 500))
    assert np.allclose(full2[0], [(500 - 300) // 2, 0])


def test_texel_table_interpolates_positions():
    V, F, uv = _quad()
    S = 64
    t = pp.texel_table(V, F, uv, S)
    assert t["covered"].mean() > 0.9        # quad fills the atlas
    pos = np.zeros((S, S, 3), np.float32)
    pos[t["covered"]] = t["pos"]
    # atlas center should map near the quad center (0,0)
    c = pos[S // 2, S // 2]
    assert abs(c[0]) < 8 and abs(c[1]) < 8
    # texel (row≈S-1 → v≈0): y ≈ -size
    edge = pos[S - 2, S // 2]
    assert edge[1] < -80


def test_depth_buffer_occlusion():
    V1, F1, _ = _quad(z=0.0, size=100)
    V2, F2, _ = _quad(z=-100.0, size=30)     # nearer (camera at z=-500 looks +Z)
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + 4])
    cam = _camera()
    zb = pp.depth_buffer(V, F, cam)
    # center: the small near quad (depth 400) must win over the far (500)
    assert abs(zb[259, 259] - 400.0) < 2.0
    # off-center beyond the small quad: the far quad's depth
    px_far, _ = pp._project(np.array([[80.0, 0, 0]]), cam)
    x, y = int(px_far[0, 0]), int(px_far[0, 1])
    assert abs(zb[y, x] - 500.0) < 2.0


def test_project_pose_samples_photo_through_camera():
    V, F, uv = _quad()
    S = 64
    t = pp.texel_table(V, F, uv, S)
    cam = _camera()
    zb = pp.depth_buffer(V, F, cam)
    photo = np.zeros((518, 518, 3), np.float32)
    photo[:, :259] = [255, 0, 0]             # left half red
    photo[:, 259:] = [0, 0, 255]             # right half blue
    acc, w = pp.project_pose(t, cam, photo, zb, S)
    atlas = np.where(w[..., None] > 0, acc / np.maximum(w, 1e-9)[..., None], 0)
    # world x<0 projects left (red); u<0.5 is x<0 → atlas columns <32 red
    left = atlas[S // 2, 8]
    right = atlas[S // 2, 56]
    assert left[0] > 200 and left[2] < 50
    assert right[2] > 200 and right[0] < 50


def test_fuse_front_wins_and_fallback_fills():
    S = 8
    facc = np.full((S, S, 3), 100.0, np.float32)
    fw = np.zeros((S, S), np.float32)
    fw[:, :4] = 1.0                          # front sees left half
    facc *= fw[..., None]
    sacc = np.full((S, S, 3), 200.0, np.float32)
    sw = np.ones((S, S), np.float32) * 0.5
    sacc *= sw[..., None]
    fb = np.full((S, S, 3), 55.0, np.float32)
    out, observed = pp.fuse_projective((facc, fw), [(sacc, sw)], fallback=fb,
                                       smooth_sigma=0)
    assert np.allclose(out[0, 0], 100.0, atol=1)     # front wins
    assert np.allclose(out[0, 6], 200.0, atol=1)     # side fills
    assert observed.all()
    # no observation at all → fallback
    out2, obs2 = pp.fuse_projective(
        (np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32)),
        [], fallback=fb, smooth_sigma=0)
    assert np.allclose(out2[3, 3], 55.0)
    assert not obs2.any()


def test_registration_flow_sign_recovers_shift():
    """The empirically-pinned convention: sampling the photo at p + flow(p)
    must land the shifted photo back onto the render."""
    import cv2

    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(
        (rng.uniform(0, 255, (518, 518)).astype(np.float32)), (0, 0), 6)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    render = np.dstack([base] * 3).astype(np.uint8)
    shift = 4
    photo = np.roll(render, shift, axis=1)   # photo content shifted +x
    mask = np.ones((518, 518), bool)
    flow, mag = pp.registration_flow(photo, render, mask)
    assert 2.0 < mag < 6.0
    # sample photo at p + flow ≈ render at p
    gx, gy = np.meshgrid(np.arange(518, dtype=np.float32),
                         np.arange(518, dtype=np.float32))
    xs = np.clip(gx + flow[..., 0], 0, 517).astype(np.int32)
    ys = np.clip(gy + flow[..., 1], 0, 517).astype(np.int32)
    resampled = photo[ys, xs]
    inner = np.s_[40:-40, 40:-40]
    err = np.abs(resampled[inner].astype(float) - render[inner].astype(float)).mean()
    err_raw = np.abs(photo[inner].astype(float) - render[inner].astype(float)).mean()
    assert err < 0.35 * err_raw


def test_forehead_extension_invariants():
    """Extension on the real template: adds a grid above the top arc, keeps
    the base mesh untouched, winds consistently, UVs stay in [0,1]."""
    import os

    import pytest

    from ai3dskin.upstream import vggtface_dir; cand = str(vggtface_dir())
    assets = Path(cand) / "assets"
    if not (assets / "flame_template.ply").exists():
        pytest.skip("upstream VGGTFace assets not available")
    import pickle

    import open3d as o3d

    from ai3dskin.recon import topology as er
    from ai3dskin.texturing import forehead as fh
    from ai3dskin.texturing.flame_uv import result_vertex_uvs

    tpl = o3d.io.read_triangle_mesh(str(assets / "flame_template.ply"))
    Vt = np.asarray(tpl.vertices)
    Ft = np.asarray(tpl.triangles).astype(np.int64)
    with open(assets / "boundary_indices.pkl", "rb") as f:
        d = pickle.load(f)
    V2, F2, _ = er.subdivide_faces(Vt, Ft, np.zeros((len(Vt), 2)))
    kill = np.zeros(len(V2), bool)
    kill[np.asarray(d[er.REMOVE_KEY])] = True
    remap = np.cumsum(~kill) - 1
    F = remap[F2[~kill[F2].any(axis=1)]].astype(np.int64)
    V = V2[~kill]
    uv = result_vertex_uvs(assets, F)

    Ve, Fe, uve, rep = fh.extend_forehead(V, F, uv, assets)
    assert rep["rings"] >= 1
    assert len(Ve) == len(V) + rep["added_verts"]
    assert np.allclose(Ve[: len(V)], V)              # base untouched
    assert np.array_equal(Fe[: len(F)], F)
    assert uve.min() >= -0.05 and uve.max() <= 1.05
    # extension raises the canonical top
    from ai3dskin.recon.topology import canonical_face_frame

    R, c = canonical_face_frame(V, F, assets)
    yc_base = ((V - c) @ R)[:, 1].max()
    yc_ext = ((Ve - c) @ R)[:, 1].max()
    assert yc_ext > yc_base
    # winding: extended mesh's outward normal agrees with the base's
    from ai3dskin.recon.topology import mean_outward_normal

    n0 = mean_outward_normal(V, F)
    n1 = mean_outward_normal(Ve, Fe)
    assert float(n0 @ n1) > 0


# ── the front/side switch line ─────────────────────────────────
#
# Two photographs of the same skin under different lamps: one global gain per
# channel (`splat.equalize_exposure`) cannot match them everywhere, because
# the difference is LOCAL — here the side is brighter at the top of the seam
# and darker at the bottom. The fused atlas switched photographs over a
# ~12-texel feather, so that residual was a visible line down the cheek.


def _two_pose_scene(S: int = 512, edge: int = 300):
    import cv2

    rng = np.random.default_rng(7)
    # skin: a mid tone with pore-scale texture (the detail that must survive)
    pores = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.2)
    pores /= pores.std()
    skin = 120.0 * (1.0 + 0.08 * pores)
    skin = np.dstack([skin, skin * 0.8, skin * 0.65]).astype(np.float32)
    # front lamp: even. side lamp: +35% at the top of the seam, -25% at the
    # bottom — no single gain can match it.
    rows = np.linspace(1.35, 0.75, S, dtype=np.float32)[:, None, None]
    front_col, side_col = skin, skin * rows
    fw = np.zeros((S, S), np.float32); fw[:, :edge] = 1.0
    sw = np.zeros((S, S), np.float32); sw[:, edge - 150:] = 1.0
    return (front_col * fw[..., None], fw), (side_col * sw[..., None], sw), skin


def _light(out: np.ndarray, skin: np.ndarray, rows: slice) -> np.ndarray:
    """The light each atlas column ended up with. Both photographs show the
    same skin, so the row-mean of `out` over the row-mean of `skin` is the
    lighting alone — pores average out."""
    return out[rows, :, 0].mean(axis=0) / skin[rows, :, 0].mean(axis=0)


def test_a_lighting_difference_between_poses_leaves_no_step_after_fusion():
    from ai3dskin.texturing import splat

    S, edge = 512, 300
    front, side, skin = _two_pose_scene(S, edge)
    pairs = splat.equalize_exposure([front, side], ref_index=0)
    old, _ = pp.fuse_projective(pairs[0], pairs[1:])
    new, _ = pp.fuse_projective(pairs[0], pairs[1:], harmonize=True)
    for rows in (slice(20, 80), slice(S - 80, S - 20)):
        lo, ln = _light(old, skin, rows), _light(new, skin, rows)
        inside = slice(edge - 10, edge - 2)          # the front photograph
        past = slice(edge + 20, edge + 26)           # the side, just past the feather
        before = lo[past].mean() - lo[inside].mean()
        after = ln[past].mean() - ln[inside].mean()
        assert abs(before) > 0.15, f"fixture invariant: the global gain must leave a step ({before:.3f})"
        assert abs(after) < 0.03, (rows, before, after)
        # and what replaces the step is a slope, not a second edge further out
        assert np.abs(np.diff(ln[edge + 20:edge + 140])).max() < 0.01


def test_harmonisation_keeps_pore_detail_and_fades_out():
    """Re-lit, not blurred: the side's pore-scale contrast (relative to its
    own local mean) is unchanged next to the seam, and far from the seam the
    side photograph is itself again."""
    import cv2
    from ai3dskin.texturing import splat

    S, edge = 512, 300
    front, side, _skin = _two_pose_scene(S, edge)
    pairs = splat.equalize_exposure([front, side], ref_index=0)
    old, _ = pp.fuse_projective(pairs[0], pairs[1:])
    new, _ = pp.fuse_projective(pairs[0], pairs[1:], harmonize=True)

    def rel_detail(img, cols):
        g = img[..., 0]
        hp = g - cv2.GaussianBlur(g, (0, 0), 4)
        return float(hp[100:400, cols].std() / g[100:400, cols].mean())

    near = slice(edge + 4, edge + 40)
    assert rel_detail(new, near) == pytest.approx(rel_detail(old, near), rel=0.05)
    far = slice(S - 40, S - 8)               # > 2 sigma past the seam
    assert np.allclose(new[100:400, far], old[100:400, far], rtol=0.03)


def test_device_modes_are_not_harmonised_by_default():
    """The analysis bands some device modes at ABSOLUTE levels; the default
    fusion must keep the side's (globally equalised) values bit-for-bit."""
    from ai3dskin.texturing import splat

    front, side, _ = _two_pose_scene()
    pairs = splat.equalize_exposure([front, side], ref_index=0)
    a, _ = pp.fuse_projective(pairs[0], pairs[1:])
    b, _ = pp.fuse_projective(pairs[0], pairs[1:], harmonize=False)
    assert np.array_equal(a, b)
    rep: dict = {}
    pp.fuse_projective(pairs[0], pairs[1:], harmonize=True, report=rep)
    assert rep["applied"] == 1.0 and 0.5 <= rep["seam_gain_p05"] <= rep["seam_gain_p95"] <= 2.0
