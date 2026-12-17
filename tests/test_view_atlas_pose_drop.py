# SPDX-License-Identifier: Apache-2.0
"""A pose whose camera cannot be fitted is dropped and disclosed — it no
longer takes the other poses, or the whole photo-projective pass, with it.

Why this is pinned: the bake once fitted its per-pose cameras in one dict
comprehension, so the first pose that raised ended the pass for all of
them. A real scan lost every view atlas to ONE unfittable side
view — every layer front-projected, the face reading as two halves at any
off-axis angle — and nothing in the record said which pose had failed. Every
consumer of the cameras already skipped a pose absent from `cams`; only the
producer was all-or-nothing.

The fixture is the 3-pose synthetic bake from test_view_atlas_parallel.py.
The failure is injected at `photoproject.fit_pose_camera` for one chosen pose
(recognised by its UV field), with the real fit running for the others.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("trimesh")

import test_view_atlas_parallel as fixture

FAILURE = "camera fit rms 155.5px exceeds 10.0"


def _bake_with_unfittable_pose(root: Path, monkeypatch, broken_pose: int) -> dict:
    fixture._stub_open3d_if_missing()
    monkeypatch.setenv("SKIN_VIEW_ATLAS_WORKERS", "1")
    monkeypatch.setenv("SKIN_FUSE_WORKERS", "1")

    from ai3dskin.recon import texture as texture_a
    from ai3dskin.texturing import photoproject as pp

    importlib.reload(texture_a)
    monkeypatch.setattr(texture_a, "ATLAS_S", 128)

    mei, recon, ply, uvs = fixture._build(root)
    monkeypatch.setattr("ai3dskin.texturing.flame_uv.result_vertex_uvs",
                        lambda assets, F: uvs)

    suffix = "" if broken_pose == 0 else f" ({broken_pose})"
    broken_uv = np.load(recon / "uv" / f"{fixture.RGB}{suffix}_uv.npy")
    real_fit = pp.fit_pose_camera

    def fit_unless_broken(uv_field, mask, vert_uvs, V):
        if uv_field.shape == broken_uv.shape and np.array_equal(uv_field, broken_uv):
            raise ValueError(FAILURE)
        return real_fit(uv_field, mask, vert_uvs, V)

    monkeypatch.setattr(pp, "fit_pose_camera", fit_unless_broken)

    return texture_a.bake(
        recon_dir=recon, photos_dir=mei, channels_dir=mei, result_ply=ply,
        assets_dir=root, output_prefix=str(root / "up"), workdir=root / "w",
        eye_info={"policy": "completed-from-smoothness"}, front_pose=0,
    )


def test_one_unfittable_side_pose_does_not_cost_the_others(tmp_path, monkeypatch):
    ts = _bake_with_unfittable_pose(tmp_path, monkeypatch, broken_pose=1)
    prov = ts["provenance"]["projective"]

    # The pass ran, and the two poses that COULD be fitted got their atlases.
    assert prov["applied"] is True
    assert set(ts["view_atlases"]) == {"0", "2"}
    assert set(prov["cam_rms_px"]) == {"0", "2"}

    # The missing pose is named, with the reason, in the bake record — both
    # as the camera failure it was and in the one list of what is absent.
    assert prov["camera_failed"] == {"1": f"ValueError: {FAILURE}"}
    assert "1" in prov["view_poses_dropped"]


def test_front_pose_failure_still_fails_the_pass_loudly(tmp_path, monkeypatch):
    """The forehead extension and the front override are built on the front
    camera, so without it there is no projective pass — but the splat atlases
    still ship, and the record says exactly what happened."""
    ts = _bake_with_unfittable_pose(tmp_path, monkeypatch, broken_pose=0)
    prov = ts["provenance"]["projective"]

    assert prov["applied"] is False
    assert "front pose 0" in prov["error"]
    assert prov["camera_failed"] == {"0": f"ValueError: {FAILURE}"}
    assert not ts.get("view_atlases")
    assert ts["atlases"]                       # the fused bake is unaffected
