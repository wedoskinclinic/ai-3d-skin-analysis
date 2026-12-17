# SPDX-License-Identifier: Apache-2.0
"""Baking texture atlases concurrently must change nothing but time.

Two loops in `ai3dskin.recon.texture.bake` used to run one unit at a time on a
box with 8 vCPU and seven of them idle: the per-pose VIEW atlases (42 atlases
at ~6.6s each on a real bake, ~205s) and the FUSED front-primary pass (one mode at a
time, ~196s). Both now run on small thread pools, which is safe only because
each unit reads shared, read-only geometry and writes under its own key.

"Safe" is exactly what is easy to assume and hard to notice losing, so this
test does not check that the fast path is fast — it checks that it is the SAME.

Scope, stated plainly: this is an EQUIVALENCE test, not a correctness one. It
compares the concurrent bake against the serial bake, so it catches bugs that
concurrency introduces (shared buffers, lost results, cross-unit leakage) and
is blind by construction to any bug that affects both arms identically — a
wrong-but-deterministic fusion looks the same run either way. Correctness of
what is baked lives in `test_view_atlases.py` and `test_texturing.py`; this
file exists solely to hold the line that going parallel changed nothing.
It bakes one 3-pose fixture twice, serial (`SKIN_VIEW_ATLAS_WORKERS=1`, the old
order) and parallel, and compares the sha256 of every artifact produced. A
threading bug that let two poses share a buffer would show up here as a
differing hash, which no amount of staring at a face on screen would catch.

The fixture is deliberately awkward in two ways, both load-bearing:
  * the vertex grid is DENSE, or no masked pixel lands within `uv_eps` of a
    template vertex and `correspondences` returns None — the whole projective
    pass then fails open and the test would pass while testing nothing;
  * the grid is NON-COPLANAR, because a flat plane is a degenerate PnP
    configuration and the camera fit will not solve.
The photos carry a gradient rather than a flat fill for the same reason: a
constant image makes any ordering bug invisible.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
trimesh = pytest.importorskip("trimesh")

RGB = "01__nh_s_ng_t__nhi_n__RGB_"
MODES = {
    RGB: (180, 140, 120),
    "02_Ph_n_c_c_ch_o__CPL_": (170, 120, 110),
    "03_Ph_n_c_c_song_song__PPL_": (200, 160, 140),
    "05_V_ng___": (240, 200, 200),
}
RASTER = 518


def _stub_open3d_if_missing() -> None:
    """`bake` only READS a mesh. Where open3d has no wheel (arm64 linux), a
    trimesh-backed reader is enough to exercise everything under test."""
    try:
        import open3d  # noqa: F401
        return
    except ImportError:
        pass

    o3d = types.ModuleType("open3d")

    class _Mesh:
        def __init__(self, v, f):
            self.vertices, self.triangles = v, f

    def _read(path):
        m = trimesh.load(path, process=False)
        return _Mesh(np.asarray(m.vertices), np.asarray(m.faces))

    o3d.io = types.SimpleNamespace(read_triangle_mesh=_read,
                                   write_triangle_mesh=lambda *a, **k: True)
    o3d.geometry = types.SimpleNamespace(TriangleMesh=_Mesh)
    o3d.utility = types.SimpleNamespace(Vector3dVector=np.asarray,
                                        Vector3iVector=np.asarray)
    sys.modules["open3d"] = o3d


def _grid(n: int = 64):
    u = np.linspace(0.1, 0.9, n)
    uu, vv = np.meshgrid(u, u)
    uvs = np.stack([uu.ravel(), vv.ravel()], -1)
    z = 0.15 * np.sin(3 * uu) * np.cos(3 * vv)          # non-coplanar: PnP needs it
    V = np.stack([uu.ravel(), vv.ravel(), z.ravel()], -1).astype(float)
    F = []
    for r in range(n - 1):
        for c in range(n - 1):
            a, b = r * n + c, r * n + c + 1
            d, e = (r + 1) * n + c, (r + 1) * n + c + 1
            F += [[a, b, d], [b, e, d]]
    return V, np.array(F), uvs


def _camera(yaw_deg: float, dist: float = 2.6):
    """A real pinhole looking at the grid's centre from `yaw_deg` off axis.

    Returned in the `{K, rvec, tvec}` shape `photoproject._project` consumes,
    so the same arithmetic that projects during the bake also builds the
    fixture — there is no second convention here to drift out of step.
    """
    import cv2

    f = RASTER * 0.9
    K = np.array([[f, 0, RASTER / 2], [0, f, RASTER / 2], [0, 0, 1]], float)
    yaw = np.radians(yaw_deg)
    centre = np.array([0.5, 0.5, 0.0])
    # Camera sits on an arc in the x-z plane, looking back at the centre.
    eye = centre + dist * np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    fwd = centre - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    R = np.stack([right, up, fwd])          # world -> camera
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ eye
    return {"K": K, "rvec": rvec, "tvec": tvec.reshape(3)}


def _uv_field(V, F, uvs, cam):
    """The recon artifact a pose really carries: for each photo pixel, the UV
    of the surface seen there (and the mask of pixels that saw any).

    Built by RENDERING the mesh through `cam`, because that is what the field
    is. It used to be an identity `linspace` grid shared by all three poses,
    which is not a view of anything: `fit_pose_camera` fitted that
    correspondence with the camera at tvec.z = -3.5e10 — infinitely far away
    and BEHIND the surface — so `project_pose`'s `z > 1e-6` test rejected
    every texel and all three poses baked all-zero weights and all-black
    atlases. The test then compared two identical piles of nothing while its
    own guard, which counts poses rather than looking at them, reported three
    healthy poses. (The giveaway was in the log all along: "invalid value
    encountered in cast" as the NaN projections were clipped to int32.)
    """
    from ai3dskin.texturing import photoproject as pp

    px, Xc = pp._project(V, cam)
    face_id, bary, _ = pp._raster_triangles(px, F, RASTER, zvals=Xc[:, 2])
    hit = face_id >= 0
    tri = F[face_id[hit]]
    b = bary[hit]
    field = np.zeros((RASTER, RASTER, 2), np.float32)
    field[hit] = (uvs[tri[:, 0]] * b[:, :1] + uvs[tri[:, 1]] * b[:, 1:2]
                  + uvs[tri[:, 2]] * b[:, 2:3])
    return field, hit.astype(np.float32)


def _build(root: Path):
    """Three poses — the device's flat ` (N)` suffix layout — times four modes."""
    mei = root / "export"
    mei.mkdir(parents=True)
    recon = root / "recon"
    (recon / "uv").mkdir(parents=True)
    (recon / "mask").mkdir()

    V, F, uvs = _grid()

    # Three DISTINCT viewpoints, as the device captures them. Identical poses
    # would make the per-pose atlases identical too, and a mapping bug that
    # swapped two of them would be invisible.
    for pose, suffix, yaw in ((0, "", 0.0), (1, " (1)", -32.0), (2, " (2)", 32.0)):
        for stem, bgr in MODES.items():
            img = np.full((256, 256, 3), tuple(min(255, c + pose * 12) for c in bgr),
                          np.uint8)
            img[:, :, 0] = (np.arange(256)[None, :] + pose * 7).astype(np.uint8)
            img[:, :, 1] = (np.arange(256)[:, None] * 2).astype(np.uint8)
            cv2.imwrite(str(mei / f"{stem}{suffix}.png"), img)
        uvf, mask = _uv_field(V, F, uvs, _camera(yaw))
        np.save(recon / "uv" / f"{RGB}{suffix}_uv.npy", uvf)
        np.save(recon / "mask" / f"{RGB}{suffix}.npy", mask)

    ply = root / "result.ply"
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(ply)
    return mei, recon, ply, uvs


def _bake(root: Path, workers: int, monkeypatch) -> tuple[dict[str, str], dict]:
    """Bake once at `workers` concurrency.

    Returns ({artifact: sha256}, view_atlases-with-paths-stripped). BOTH are
    needed: a pose pool that shared one accumulator between threads writes the
    very same bytes to the very same filenames and only corrupts the MAPPING,
    so a hash comparison alone reports success on a genuinely broken bake.
    """
    _stub_open3d_if_missing()
    # BOTH knobs: leaving the fused pass at its default would make the
    # "serial" arm parallel too, and the comparison would prove nothing about
    # it. `workers=1` has to mean the whole bake is serial.
    monkeypatch.setenv("SKIN_VIEW_ATLAS_WORKERS", str(workers))
    monkeypatch.setenv("SKIN_FUSE_WORKERS", str(workers))

    from ai3dskin.recon import texture as texture_a
    importlib.reload(texture_a)                      # the knob is read at import
    monkeypatch.setattr(texture_a, "ATLAS_S", 128)

    mei, recon, ply, uvs = _build(root)
    monkeypatch.setattr("ai3dskin.texturing.flame_uv.result_vertex_uvs",
                        lambda assets, F: uvs)

    out = root / "up"
    ts = texture_a.bake(
        recon_dir=recon, photos_dir=mei, channels_dir=mei, result_ply=ply,
        assets_dir=root, output_prefix=str(out), workdir=root / "w",
        eye_info={"policy": "completed-from-smoothness"},
    )
    # Guard the guard: if the projective pass failed open, there are no view
    # atlases and this test would compare two identical piles of nothing.
    assert set(ts.get("view_atlases") or {}) == {"0", "1", "2"}, (
        f"projective pass did not produce three poses: {ts.get('view_atlases')}")

    digests = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file()
    }
    # The two runs write to different roots on purpose, so compare basenames.
    def _strip(v):
        if isinstance(v, dict):
            return {k: _strip(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_strip(x) for x in v]
        return v.rsplit("/", 1)[-1] if isinstance(v, str) else v

    return digests, _strip(ts["view_atlases"])


def test_parallel_view_atlases_are_byte_identical_to_serial(tmp_path, monkeypatch):
    serial, va_serial = _bake(tmp_path / "serial", 1, monkeypatch)
    parallel, va_parallel = _bake(tmp_path / "par", 3, monkeypatch)

    # The mapping each pose publishes — the part a shared accumulator corrupts
    # while leaving every byte on disk identical.
    assert va_parallel == va_serial, "view_atlases mapping changed under concurrency"

    # And each pose must name only its OWN atlases: the failure this catches is
    # pose 0's entry listing pose 1's modes, which is still self-consistent and
    # still ships every file.
    for pose, entry in va_parallel.items():
        for slug, name in entry["modes"].items():
            assert name.startswith(f"atlas_view{pose}_"), (
                f"pose {pose} published {slug} -> {name}")
        assert entry["weight"].startswith(f"atlas_view{pose}_w")

    assert set(serial) == set(parallel), (
        "different artifacts were produced: "
        f"serial-only={sorted(set(serial) - set(parallel))[:5]} "
        f"parallel-only={sorted(set(parallel) - set(serial))[:5]}")

    differing = [k for k in sorted(serial) if serial[k] != parallel[k]]
    assert not differing, f"{len(differing)} artifact(s) differ under concurrency: {differing[:8]}"

    # Every pose really did emit its own set — a pool that silently dropped two
    # of the three would still pass the comparison above.
    for pose in ("0", "1", "2"):
        assert any(f"atlas_view{pose}_" in k for k in serial), f"pose {pose} produced nothing"


@pytest.mark.parametrize("env,attr", [("SKIN_VIEW_ATLAS_WORKERS", "_VIEW_ATLAS_WORKERS"),
                                      ("SKIN_FUSE_WORKERS", "_FUSE_WORKERS")])
def test_worker_counts_are_env_overridable(env, attr):
    """Cores are not the ceiling — memory is. An in-flight fused mode holds
    three full 4096^2 projections (~805 MB) before they are fused, so a smaller
    box has to be able to ask for fewer."""
    from ai3dskin.recon import texture as texture_a

    os.environ[env] = "1"
    try:
        importlib.reload(texture_a)
        assert getattr(texture_a, attr) == 1
    finally:
        os.environ.pop(env, None)
        importlib.reload(texture_a)
    assert getattr(texture_a, attr) == 3
