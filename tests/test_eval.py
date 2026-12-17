# SPDX-License-Identifier: Apache-2.0
"""Tests for ai3dskin/eval/ — the measurement harness.

Component tests are synthetic and always run. The end-to-end partiou test
builds a fully consistent fake run (views rendered from chosen cameras over
the REAL pinned template) and requires the upstream VGGTFace assets
(`ai3dskin.upstream.assets_dir()`: the upstream checkout, or wherever
VGGTFACE_DIR points); it skips when they are absent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.eval import claygrid, partiou  # noqa: E402


def _assets_dir() -> Path | None:
    from ai3dskin.upstream import vggtface_dir
    for cand in (str(vggtface_dir()),):
        if cand and (Path(cand) / "assets" / "flame_template.ply").exists():
            return Path(cand) / "assets"
    return None


# ── camera fit ───────────────────────────────────────────────────────────────

def _synth_camera(f: float = 650.0, size: int = 518):
    import cv2

    rng = np.random.default_rng(7)
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]])
    rvec = rng.normal(0, 0.2, 3)
    tvec = np.array([0.0, 0.0, 900.0])
    X = rng.normal(0, 1, (600, 3)) * [90, 120, 40]
    proj, _ = cv2.projectPoints(X, rvec, tvec, K, None)
    px = proj.reshape(-1, 2)
    keep = ((px >= 4) & (px < size - 4)).all(axis=1)
    return K, rvec, tvec, X[keep], px[keep]


def test_fit_view_camera_recovers_pose_and_focal():
    K, rvec, tvec, X, px = _synth_camera()
    rng = np.random.default_rng(3)
    cam = partiou.fit_view_camera(px + rng.normal(0, 0.3, px.shape), X)
    assert cam["rms"] < 1.0
    assert abs(cam["K"][0, 0] - K[0, 0]) / K[0, 0] < 0.05


def test_fit_view_camera_trims_outliers():
    K, rvec, tvec, X, px = _synth_camera()
    px = px.copy()
    px[:40] += 80.0                        # gross outliers, ~7%
    cam = partiou.fit_view_camera(px, X)
    assert cam["rms"] < 2.0


def test_fit_view_camera_rejects_garbage():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        partiou.fit_view_camera(rng.uniform(0, 518, (400, 2)),
                                rng.normal(0, 100, (400, 3)))


# ── camera fit under the contamination a real face produces ─────────────────
#
# The correspondences come from the UV predictor, so a wrong prediction is a
# confident wrong 2D↔3D pair. On a turned face the predictor tends to read the
# foreshortened far cheek as the NEAR cheek — a spatially coherent block of
# mirrored vertices, not a sprinkle of noise. One real scan had ~27% of its
# left view's pairs wrong this way; the single median trim
# kept every one of them and the fit reported 155.5 px, which cost the bake
# its whole photo-projective pass. The fixture below reproduces that shape:
# an ellipsoid face cap seen at 40° yaw, with every vertex beyond a cut line
# swapped for its mirror image.

def _face_view(seed: int, yaw_deg: float = 40.0, f: float = 900.0,
               dist: float = 0.9, size: int = 518):
    """(X, px, rvec, tvec, K) for a face-sized ellipsoid cap under a known
    pinhole camera, in result.ply-like units (face ~0.35 wide, camera ~0.9 out)."""
    import cv2

    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, 2000)
    v = rng.uniform(-1, 1, 2000)
    m = u ** 2 + v ** 2 < 1
    u, v = u[m], v[m]
    X = np.stack([0.17 * u, 0.22 * v,
                  0.12 * np.sqrt(np.clip(1 - u ** 2 - v ** 2, 0, 1))], axis=1)
    Ry = cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))[0]
    R = np.diag([1.0, -1.0, -1.0]) @ Ry          # nose toward the camera, y down
    rvec = cv2.Rodrigues(R)[0]
    tvec = np.array([0.0, 0.0, dist])
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]])
    proj, _ = cv2.projectPoints(X, rvec, tvec, K, None)
    px = proj.reshape(-1, 2)
    keep = ((px >= 2) & (px < size - 2)).all(axis=1)
    px = px[keep] + rng.normal(0, 0.5, (int(keep.sum()), 2))
    return X[keep], px, rvec, tvec, K


def _rotation_error_deg(cam, rvec_true) -> float:
    import cv2

    R_fit = cv2.Rodrigues(cam["rvec"])[0]
    R_true = cv2.Rodrigues(rvec_true)[0]
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R_fit @ R_true.T)[0])))


@pytest.mark.parametrize("cut, expected_share", [(0.05, 0.30), (0.0, 0.50)])
def test_fit_view_camera_survives_coherent_far_cheek_contamination(cut, expected_share):
    """30% and 50% of the pairs point at the mirrored vertex. The previous
    single-median-trim fit raised at 67–77 px on exactly this fixture (the
    median it trims by is set by the outliers it should remove); the seeded
    fit recovers pose and focal."""
    X, px, rvec, _tvec, K = _face_view(seed=1)
    bad = X[:, 0] > cut
    assert abs(bad.mean() - expected_share) < 0.06
    X_wrong = X.copy()
    X_wrong[bad] = X[bad] * np.array([-1.0, 1.0, 1.0])

    cam = partiou.fit_view_camera(px, X_wrong)

    assert cam["rms"] < 2.0
    assert _rotation_error_deg(cam, rvec) < 2.0
    assert abs(cam["K"][0, 0] - K[0, 0]) / K[0, 0] < 0.05
    # It explains the clean share of the input, and says so.
    assert cam["inlier_frac"] >= (1.0 - expected_share) - 0.1
    assert partiou._is_physical(float(cam["K"][0, 0]), cam["rvec"],
                                cam["tvec"], X, 518)


def test_is_physical_rejects_the_mirror_camera():
    """The degenerate branch cv2 cannot see: a camera reflected through the
    face plane reprojects a near-planar set almost as well as the true one
    (projectPoints divides by z regardless of sign), but every point sits
    BEHIND it. That camera, not a high rms, is what reached the bake on
    that real scan's pose 1 under an unseeded intrinsics refit — fx 58 558 px,
    silhouette IoU 0.0, rms 6.9 px."""
    import cv2

    X, _px, rvec, tvec, K = _face_view(seed=2)
    f = float(K[0, 0])
    assert partiou._is_physical(f, rvec, tvec, X, 518)

    R = cv2.Rodrigues(rvec)[0]
    mirror_R = np.diag([1.0, 1.0, -1.0]) @ R      # look from the other side…
    mirror_t = -tvec                              # …with the face behind the camera
    assert not partiou._is_physical(f, cv2.Rodrigues(mirror_R)[0], mirror_t, X, 518)
    # One stray vertex behind the lens is a reconstruction blemish, not a
    # mirror camera: it must not reject the true camera.
    X_stray = X.copy()
    cam_centre = -R.T @ tvec
    X_stray[0] = cam_centre + (cam_centre - X.mean(0)) * 0.5  # past the lens, behind it
    assert (X_stray[0] @ R.T + tvec)[2] < 0, 'sanity: the stray point really is behind the camera'
    assert partiou._is_physical(f, rvec, tvec, X_stray, 518)
    # …and a focal length no 518 px face crop can have.
    assert not partiou._is_physical(58_558.0, rvec, tvec, X, 518)
    assert not partiou._is_physical(0.1 * 518, rvec, tvec, X, 518)


def test_fit_view_camera_refuses_to_explain_a_sliver():
    """A fit that survives only by discarding most of its input is a guess:
    with 80% of the pairs wrong the survivors are below MIN_INLIER_FRAC."""
    X, px, _rvec, _tvec, _K = _face_view(seed=3)
    rng = np.random.default_rng(3)
    bad = rng.random(len(X)) < 0.8
    X_wrong = X.copy()
    X_wrong[bad] = rng.permutation(X)[bad]         # wrong but real vertices
    with pytest.raises(ValueError):
        partiou.fit_view_camera(px, X_wrong)


# ── correspondences ─────────────────────────────────────────────────────────

def test_correspondences_maps_pixels_to_uv_nearest_vertices():
    size = 32
    vert_uvs = np.stack(np.meshgrid(np.linspace(0.1, 0.9, 5),
                                    np.linspace(0.1, 0.9, 5)), -1).reshape(-1, 2)
    V = np.arange(len(vert_uvs) * 3, dtype=float).reshape(-1, 3)
    uv_map = np.zeros((size, size, 2))
    mask = np.zeros((size, size))
    for i, (u, v) in enumerate(vert_uvs):
        y, x = 2 + i // 5, 2 + (i % 5) * 3
        uv_map[y, x] = (u, v)
        mask[y, x] = 1.0
    px, X = partiou.correspondences(uv_map, mask, vert_uvs, V, uv_eps=0.02,
                                    min_pairs=10)
    assert len(px) == len(vert_uvs)
    # each returned 3D point is the vertex whose uv was painted at that pixel
    got = {tuple(x) for x in X}
    want = {tuple(v) for v in V}
    assert got == want


def test_correspondences_none_on_empty_mask():
    out = partiou.correspondences(np.zeros((8, 8, 2)), np.zeros((8, 8)),
                                  np.zeros((4, 2)), np.zeros((4, 3)))
    assert out is None


# ── rasterize + iou ─────────────────────────────────────────────────────────

def test_hull_iou_of_shifted_squares():
    size = 100
    sq = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], float)
    a = partiou.rasterize_hull(sq, size)
    b = np.zeros((size, size), bool)
    b[25:56, 25:56] = True                 # same area, half-offset
    v = partiou.iou(a, b)
    assert v is not None and 0.10 < v < 0.30


def test_iou_none_when_both_empty():
    z = np.zeros((4, 4), bool)
    assert partiou.iou(z, z) is None


def test_target_mask_missing_class_is_none():
    pz = {"names": np.array(["ulip"]), "probs": np.zeros((1, 4, 4), np.float16)}
    assert partiou.target_mask(pz, ("nonexistent",)) is None


# ── clay grid ───────────────────────────────────────────────────────────────

def test_render_views_smoke(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    out = claygrid.render_views(V, F, tmp_path,
                                views=(("front", 0, 0, 1.0, None),
                                       ("band", 0, 0, 1.0, (0.0, 0.5))))
    assert len(out) == 2
    assert all(p.exists() and p.stat().st_size > 1000 for p in out)


# ── parts channels plumbing ─────────────────────────────────────────────────

def test_drop_empty_mask_views_removes_the_whole_view(tmp_path):
    from ai3dskin import upstream

    for sub in ("mask", "uv", "mv_image"):
        (tmp_path / sub).mkdir()
    np.save(tmp_path / "mask" / "a.npy", np.zeros((4, 4)))
    np.save(tmp_path / "mask" / "b.npy", np.ones((4, 4)))
    for stem in ("a", "b"):
        np.save(tmp_path / "uv" / f"{stem}_uv.npy", np.ones((2, 2)))
        (tmp_path / "mv_image" / f"{stem}.png").write_bytes(b"png")
    kept, dropped = upstream.drop_empty_mask_views(tmp_path)
    assert kept == 1 and dropped == ["a"]
    assert not (tmp_path / "uv" / "a_uv.npy").exists()
    assert not (tmp_path / "mv_image" / "a.png").exists()
    assert (tmp_path / "mv_image" / "b.png").exists()


# ── end-to-end on the real template ─────────────────────────────────────────

def _working_mesh(assets: Path):
    """Template → subdivide → remove mouth verts → compact reindex: the exact
    pinned recipe (_reproduce_topology's own construction), so that
    closure_loops_in_result's byte-identical assert passes."""
    import pickle

    import open3d as o3d

    from ai3dskin.recon import topology as er

    tpl = o3d.io.read_triangle_mesh(str(assets / "flame_template.ply"))
    Vt = np.asarray(tpl.vertices)
    Ft = np.asarray(tpl.triangles).astype(np.int64)
    with open(assets / "boundary_indices.pkl", "rb") as f:
        d = pickle.load(f)
    V2, F2, _ = er.subdivide_faces(Vt, Ft, np.zeros((len(Vt), 2)))
    kill = np.zeros(len(V2), bool)
    kill[np.asarray(d[er.REMOVE_KEY])] = True
    remap = np.cumsum(~kill) - 1
    F = remap[F2[~kill[F2].any(axis=1)]]
    return V2[~kill], F.astype(np.int64)


@pytest.mark.skipif(_assets_dir() is None,
                    reason="upstream VGGTFace assets not available")
def test_partiou_end_to_end_synthetic_views(tmp_path):
    """Build a fake run whose views are RENDERED from known cameras over the
    real template: uv maps painted by nearest projected vertex, masks/parts
    from projected hulls. partiou must recover high IoU — by construction
    the mesh IS where the 'parser' says."""
    import cv2
    import open3d as o3d

    from ai3dskin.texturing.flame_uv import result_vertex_uvs

    assets = _assets_dir()
    size = 518

    V, F = _working_mesh(assets)
    scale = 800.0 / float(max(V.max(0) - V.min(0)))
    Vs = (V - V.mean(0)) * scale           # metric-ish size for a sane camera

    result_ply = tmp_path / "result.ply"
    o3d.io.write_triangle_mesh(str(result_ply), o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(Vs), o3d.utility.Vector3iVector(F)))

    vert_uvs = result_vertex_uvs(assets, F)
    parts = partiou.part_vertex_sets(assets, F)
    normals = partiou.vertex_normals(Vs, F)

    base = tmp_path
    for sub in ("mask", "uv", "parts"):
        (base / sub).mkdir(exist_ok=True)

    K = np.array([[700.0, 0, size / 2], [0, 700.0, size / 2], [0, 0, 1]])
    n_views = 2
    for vi in range(n_views):
        # FLAME faces +Z; put the camera on the +Z side looking back (-Z),
        # with a slight yaw per view.
        yaw = -0.25 + 0.5 * vi
        Rv, _ = cv2.Rodrigues(np.array([0.0, np.pi + yaw, 0.0]))
        rvec, _ = cv2.Rodrigues(Rv)
        tvec = np.array([0.0, 0.0, 1400.0])
        proj, _ = cv2.projectPoints(Vs, rvec, tvec, K, None)
        px = proj.reshape(-1, 2)

        # visibility: normal toward camera
        Nc = normals @ Rv.T
        Xc = Vs @ Rv.T + tvec
        vis = (Nc * (-Xc / np.linalg.norm(Xc, axis=1, keepdims=True))).sum(1) > 0
        inb = ((px >= 1) & (px < size - 1)).all(axis=1)
        ok = vis & inb

        # uv map: nearest visible projected vertex per masked pixel
        from scipy.spatial import cKDTree

        face_mask = partiou.rasterize_hull(px[ok], size)
        ys, xs = np.where(face_mask)
        tree = cKDTree(px[ok])
        _, near = tree.query(np.stack([xs + 0.5, ys + 0.5], 1))
        uv_map = np.zeros((size, size, 2), np.float32)
        uv_map[ys, xs] = vert_uvs[ok][near]

        np.save(base / "mask" / f"v{vi}.npy", face_mask.astype(np.float32))
        np.save(base / "uv" / f"v{vi}_uv.npy", uv_map)

        name_order = ["rb", "lb", "re", "le", "imouth", "llip", "ulip"]
        probs = np.zeros((len(name_order), size, size), np.float16)
        chan = {"mouth": ["ulip", "llip", "imouth"],
                "left_eye": ["le"], "right_eye": ["re"]}
        for part, chans in chan.items():
            ids = parts[part]
            sel = ok[ids]
            if sel.sum() < 3:
                continue
            m = partiou.rasterize_hull(px[ids][sel], size)
            for cname in chans:
                probs[name_order.index(cname)][m] = 1.0
        np.savez(base / "parts" / f"v{vi}.npz",
                 probs=probs, names=np.array(name_order))

    out = partiou.evaluate(base, result_ply, assets)
    assert out["mean_iou"]["mouth"] is not None
    assert out["mean_iou"]["mouth"] > 0.5
    for eye in ("left_eye", "right_eye"):
        if out["mean_iou"][eye] is not None:
            assert out["mean_iou"][eye] > 0.35


# ── part tables ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(_assets_dir() is None,
                    reason="upstream VGGTFace assets not available")
def test_part_tables_derivation_invariants():
    from ai3dskin.recon import part_tables

    assets = _assets_dir()
    V, F = _working_mesh(assets)
    t = part_tables.build(assets, F)

    up, down = set(t["up_lip"]), set(t["down_lip"])
    assert up and down and not (up & down)
    assert up | down == set(t["mouth"])
    assert not (set(t["left_eye"]) & set(t["right_eye"]))
    assert not (set(t["mouth"]) & (set(t["left_eye"]) | set(t["right_eye"])))
    # up_lip sits above down_lip on the template's own up axis (eyes side):
    eyes_mid = (V[t["left_eye"]].mean(0) + V[t["right_eye"]].mean(0)) / 2
    mouth_ctr = V[t["mouth"]].mean(0)
    up_axis = eyes_mid - mouth_ctr
    up_axis /= np.linalg.norm(up_axis)
    assert (V[t["up_lip"]].mean(0) - V[t["down_lip"]].mean(0)) @ up_axis > 0
    # deterministic
    t2 = part_tables.build(assets, F)
    assert all(np.array_equal(t[k], t2[k]) for k in t)


# ── gtdist pure parts ───────────────────────────────────────────────────────

def test_to_mm_heuristic():
    from ai3dskin.eval import gtdist

    V_m = np.array([[0, 0, 0], [0.18, 0.2, 0.15]])
    out, f = gtdist.to_mm(V_m)
    assert f == 1000.0 and out.max() == 200.0
    V_mm = np.array([[0, 0, 0], [180.0, 200.0, 150.0]])
    out, f = gtdist.to_mm(V_mm)
    assert f == 1.0
    with pytest.raises(ValueError):
        gtdist.to_mm(np.array([[0, 0, 0], [5.0, 5.0, 5.0]]))


def _blob(seed: int = 5, n: int = 400):
    """Non-symmetric closed-ish blob mesh for registration tests."""
    import scipy.spatial

    rng = np.random.default_rng(seed)
    pts = rng.normal(0, 1, (n, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    bumps = 1.0 + 0.25 * np.sin(3 * pts[:, 0]) + 0.15 * np.cos(5 * pts[:, 1])
    pts = pts * bumps[:, None] * 80.0      # ~face-sized, mm
    hull = scipy.spatial.ConvexHull(pts)
    F = hull.simplices.astype(np.int64)
    used = np.unique(F)                    # keep only on-surface vertices
    remap = np.full(len(pts), -1, np.int64)
    remap[used] = np.arange(len(used))
    return pts[used], remap[F]


def test_register_recovers_known_transform():
    from ai3dskin.eval import gtdist

    V, F = _blob()
    ang = 0.4
    R = np.array([[np.cos(ang), -np.sin(ang), 0],
                  [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    V2 = V @ R.T + np.array([12.0, -8.0, 30.0])
    out = gtdist.register(V, F, V2, F)
    assert out["fitness"] > 0.8
    assert out["rmse_mm"] < 3.0
    assert abs(out["icp_scale"] - 1.0) < 0.05


def test_region_distances_near_zero_after_alignment():
    from ai3dskin.eval import gtdist

    V, F = _blob(seed=9)
    T = np.eye(4)
    regions = {"a": np.arange(50), "b": np.arange(50, 120)}
    out = gtdist.region_distances(V, T, V, F, regions)
    assert out["a"]["mean_mm"] is not None and out["a"]["mean_mm"] < 1.0
    assert out["whole"]["coverage"] > 0.9


def test_evaluate_resizes_uv_to_mask_space(tmp_path):
    """Pixel3DMM UVs are 512² while masks are 518² — evaluate must mirror
    load_data's bilinear upsample instead of indexing out of bounds
    (regression: an early run scored null on every view)."""
    import cv2  # noqa: F401  — exercised inside evaluate

    assets = _assets_dir()
    if assets is None:
        pytest.skip("upstream VGGTFace assets not available")
    import open3d as o3d

    for sub in ("mask", "uv", "parts"):
        (tmp_path / sub).mkdir()
    mask = np.zeros((518, 518), np.float32)
    mask[500:518, 500:518] = 1.0            # only out-of-512-bounds pixels
    np.save(tmp_path / "mask" / "v.npy", mask)
    np.save(tmp_path / "uv" / "v_uv.npy", np.zeros((512, 512, 2), np.float32))
    # real working topology (result_vertex_uvs refuses anything else); the
    # view must fail with "no usable UV correspondences" (uv=0 everywhere)
    # — NOT with an IndexError from indexing 512² uv at 518² pixels
    V, F = _working_mesh(assets)
    o3d.io.write_triangle_mesh(str(tmp_path / "result.ply"),
                               o3d.geometry.TriangleMesh(
                                   o3d.utility.Vector3dVector(V),
                                   o3d.utility.Vector3iVector(F)))
    out = partiou.evaluate(tmp_path, tmp_path / "result.ply", assets)
    row = out["views"]["v"]
    assert "skipped" in row and "IndexError" not in row["skipped"]
