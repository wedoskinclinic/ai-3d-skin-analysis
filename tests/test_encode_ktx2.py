# SPDX-License-Identifier: Apache-2.0
"""GPU-compressed-texture tests — the honesty contract for
`texturing.encode`'s optional KTX2/Draco paths: flag-off is byte-identical
to the baseline path, flag-on-without-tooling raises rather than fakes success, and
the manifest shape only ever grows a key.

No `toktx`/`basisu`/`dracox` are installed in this environment (confirmed in
review — see encode.py's module docstring), so the "encoder present" cases
below simulate presence via monkeypatch rather than skip; the "encoder
absent" cases run for real against this machine.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.texturing import encode  # noqa: E402


def _atlas(n: int = 16) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (n, n, 3), dtype=np.uint8)


# ── write_atlas: flag off is untouched ──────────────────────────────────────

def test_flag_off_output_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("SKIN_TEXTURE_KTX2_ENABLED", raising=False)
    paths = encode.write_atlas(_atlas(), tmp_path / "atlas_rgb")
    assert set(paths) == {"full", "preview"}
    assert Path(paths["full"]).exists()
    assert Path(paths["preview"]).exists()
    assert not (tmp_path / "atlas_rgb.ktx2").exists()


def test_flag_off_via_explicit_false_also_unchanged(tmp_path):
    paths = encode.write_atlas(_atlas(), tmp_path / "atlas_rgb", ktx2=False)
    assert set(paths) == {"full", "preview"}


# ── write_atlas / encode_ktx2: flag on, no binary → clear error ────────────

def test_ktx2_enabled_without_binary_raises_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(encode, "_find_ktx2_encoder", lambda: None)
    with pytest.raises(encode.Ktx2EncoderUnavailable) as exc:
        encode.write_atlas(_atlas(), tmp_path / "atlas_rgb", ktx2=True)
    msg = str(exc.value)
    assert "toktx" in msg and "basisu" in msg  # names the missing tooling
    # the jpg/preview side effects still happened before the raise —
    # existing downstream consumers of those files are unaffected
    assert (tmp_path / "atlas_rgb.jpg").exists()


def test_ktx2_enabled_via_env_without_binary_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(encode, "_find_ktx2_encoder", lambda: None)
    monkeypatch.setenv("SKIN_TEXTURE_KTX2_ENABLED", "1")
    with pytest.raises(encode.Ktx2EncoderUnavailable):
        encode.write_atlas(_atlas(), tmp_path / "atlas_rgb")


# ── write_atlas: flag on, binary present (simulated) → ktx2 key added ──────

def test_ktx2_enabled_with_encoder_adds_key_keeps_jpg_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(encode, "_find_ktx2_encoder", lambda: ("toktx", "/fake/toktx"))

    def _fake_subprocess_run(cmd, capture_output=True, text=True):
        # cmd[-2] is the out_path per our toktx invocation shape
        Path(cmd[-2]).write_bytes(b"\xabKTX 20\xbb\r\n\x1a\n")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(encode.subprocess, "run", _fake_subprocess_run)

    paths = encode.write_atlas(_atlas(), tmp_path / "atlas_rgb", ktx2=True)
    assert set(paths) == {"full", "preview", "ktx2"}
    assert Path(paths["full"]).exists()
    assert Path(paths["preview"]).exists()
    assert Path(paths["ktx2"]).exists()
    assert paths["ktx2"].endswith(".ktx2")
    # the tmp source PNG for the encoder is cleaned up, not left behind
    assert not (tmp_path / "atlas_rgb.ktx2src.png").exists()


def test_ktx2_enabled_encoder_runs_but_no_output_raises(tmp_path, monkeypatch):
    """A CLI that exits 0 but writes nothing (or a mismatched-version arg
    typo) must still surface as an error, not a silently-missing ktx2 key."""
    monkeypatch.setattr(encode, "_find_ktx2_encoder", lambda: ("toktx", "/fake/toktx"))

    def _fake_subprocess_run(cmd, capture_output=True, text=True):
        class _Result:
            returncode = 0
            stderr = ""

        return _Result()  # no file written

    monkeypatch.setattr(encode.subprocess, "run", _fake_subprocess_run)
    with pytest.raises(encode.Ktx2EncoderUnavailable):
        encode.write_atlas(_atlas(), tmp_path / "atlas_rgb", ktx2=True)


# ── manifest shape stays backward compatible ────────────────────────────────

def test_atlas_uris_shape_backward_compatible(tmp_path, monkeypatch):
    """Mirrors how ai3dskin/recon/texture.py assembles `atlas_uris[slug]` from
    write_atlas()'s return value: existing "full"/"preview" keys are always
    present and unchanged in shape; "ktx2" is additive-only."""
    off = encode.write_atlas(_atlas(), tmp_path / "off")
    monkeypatch.setattr(encode, "_find_ktx2_encoder", lambda: ("toktx", "/fake/toktx"))

    def _fake_subprocess_run(cmd, capture_output=True, text=True):
        Path(cmd[-2]).write_bytes(b"\xabKTX 20\xbb\r\n\x1a\n")

        class _Result:
            returncode = 0
            stderr = ""

        return _Result()

    monkeypatch.setattr(encode.subprocess, "run", _fake_subprocess_run)
    on = encode.write_atlas(_atlas(), tmp_path / "on", ktx2=True)
    assert off.keys() <= on.keys()
    for key in off:
        assert isinstance(on[key], str)


# ── Draco: flag off is a pure passthrough ───────────────────────────────────

def _tiny_glb(tmp_path: Path) -> Path:
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
    img = Image.fromarray(_atlas(8), mode="RGB")
    mat = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.85)
    mesh = trimesh.Trimesh(vertices=V, faces=F,
                           visual=TextureVisuals(uv=uv, material=mat), process=False)
    out = tmp_path / "mesh.glb"
    mesh.export(out)
    return out


def test_draco_flag_off_returns_path_unchanged(tmp_path):
    glb = _tiny_glb(tmp_path)
    before = glb.read_bytes()
    result = encode.compress_glb_draco(glb, draco=False)
    assert result == glb
    assert glb.read_bytes() == before  # untouched, not just unopened


def test_draco_flag_off_via_env_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SKIN_TEXTURE_DRACO_ENABLED", raising=False)
    glb = _tiny_glb(tmp_path)
    result = encode.compress_glb_draco(glb)
    assert result == glb


# ── Draco: flag on, no codec plugin registered → clear error, not a fake ───

def test_draco_flag_on_without_codec_raises_clearly(tmp_path):
    """No `dracox` package is installed, so trimesh cannot really compress —
    it would otherwise silently emit a glb that DECLARES
    KHR_draco_mesh_compression as required with no compressed payload
    (verified live against this trimesh version during implementation).
    compress_glb_draco must catch that and raise, not ship it."""
    glb = _tiny_glb(tmp_path)
    with pytest.raises(encode.DracoCompressionUnavailable) as exc:
        encode.compress_glb_draco(glb, draco=True)
    assert "DracoPy" in str(exc.value) and "dracox" in str(exc.value)


def test_glb_has_draco_primitive_detects_real_and_fake():
    import trimesh

    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2]], dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    try:
        fake_required_blob = mesh.export(file_type="glb", extension_draco=True)
    except ImportError:
        # trimesh >= 5.1 raises when its codec is missing instead of
        # writing the fake primitive below; nothing to detect then.
        fake_required_blob = None
    if fake_required_blob is not None:
        # older trimesh (no codec) declares the extension required but never
        # attaches a compressed payload — the "fake success" this helper
        # must catch
        assert encode._glb_has_draco_primitive(fake_required_blob) is False

    plain_blob = mesh.export(file_type="glb")
    assert encode._glb_has_draco_primitive(plain_blob) is False


def _make_fake_draco_blob() -> bytes:
    """Hand-build a minimal glb whose primitive DOES carry a
    KHR_draco_mesh_compression block, to exercise the true-detection branch
    without a real codec (there is none installed here)."""
    import json

    tree = {
        "asset": {"version": "2.0"},
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0},
                "extensions": {"KHR_draco_mesh_compression": {"bufferView": 0}},
            }]
        }],
    }
    body = json.dumps(tree).encode()
    pad = (-len(body)) % 4
    body += b" " * pad
    header = struct.pack("<4sII", b"glTF", 2, 20 + len(body))
    chunk_header = struct.pack("<I4s", len(body), b"JSON")
    return header + chunk_header + body


def test_glb_has_draco_primitive_true_case():
    assert encode._glb_has_draco_primitive(_make_fake_draco_blob()) is True
