# SPDX-License-Identifier: Apache-2.0
"""Input layouts -> canonical channel/view names. Synthetic noise images only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin import ingest  # noqa: E402
from ai3dskin.texturing import channelmap  # noqa: E402


def _img(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.random.default_rng(seed).random((16, 16, 3)) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _staged_names(staged: ingest.Staged) -> list[str]:
    return sorted(p.name for p in staged.export_dir.iterdir())


def test_manifest_explicit_views(tmp_path):
    cap = tmp_path / "cap"
    for v in ("front", "left", "right"):
        _img(cap / f"{v}_white.jpg")
        _img(cap / f"{v}_cross.jpg")
    _img(cap / "front_uv.jpg")
    (cap / "capture.json").write_text(json.dumps({
        "format": "ai3dskin-capture", "version": 1,
        "views": [
            {"name": "front", "channels": {"rgb": "front_white.jpg", "cpl": "front_cross.jpg",
                                           "uv": "front_uv.jpg"}},
            {"name": "left", "channels": {"rgb": "left_white.jpg", "cpl": "left_cross.jpg"}},
            {"name": "right", "channels": {"rgb": "right_white.jpg", "cpl": "right_cross.jpg"}},
        ]}))
    assert ingest.detect_layout(cap) == "manifest"
    staged = ingest.stage(cap, tmp_path / "work")
    assert staged.layout == "manifest" and staged.views == 3
    assert staged.modalities == ["rgb", "cpl", "uv"]
    assert _staged_names(staged) == sorted([
        "01_rgb.png", "01_rgb (1).png", "01_rgb (2).png",
        "02_cpl.png", "02_cpl (1).png", "02_cpl (2).png", "08_uv.png"])
    # every staged name round-trips through the channel schema
    for p in staged.export_dir.iterdir():
        assert channelmap.parse_name(p) is not None
    assert sorted(p.name for p in staged.images_dir.iterdir()) == [
        "01_rgb (1).png", "01_rgb (2).png", "01_rgb.png"]


def test_manifest_pattern_form_and_missing_file_note(tmp_path):
    cap = tmp_path / "cap"
    for v in ("front", "left", "right"):
        _img(cap / v / "white.png")
    _img(cap / "front" / "ppl.png")
    (cap / "capture.json").write_text(json.dumps({
        "format": "ai3dskin-capture", "version": 1,
        "pattern": "{view}/{token}.png", "views": ["front", "left", "right"],
        "channels": {"rgb": "white", "ppl": "ppl"}}))
    staged = ingest.stage(cap, tmp_path / "work")
    assert staged.views == 3 and staged.modalities == ["rgb", "ppl"]
    assert any("left" in n and "ppl" in n for n in staged.notes)


def test_manifest_rejects_unknown_channel(tmp_path):
    cap = tmp_path / "cap"
    _img(cap / "a.png")
    (cap / "capture.json").write_text(json.dumps({
        "format": "ai3dskin-capture", "version": 1,
        "views": [{"channels": {"rgb": "a.png", "infrared": "a.png"}}]}))
    with pytest.raises(RuntimeError, match="unknown channel 'infrared'"):
        ingest.stage(cap, tmp_path / "work")


def test_manifest_rejects_wrong_format(tmp_path):
    cap = tmp_path / "cap"
    cap.mkdir()
    (cap / "capture.json").write_text(json.dumps({"views": []}))
    with pytest.raises(RuntimeError, match="ai3dskin-capture"):
        ingest.stage(cap, tmp_path / "work")


def test_generic_layout_matches_channels_by_stem(tmp_path):
    cap = tmp_path / "cap"
    for v in ("a", "b", "c"):
        _img(cap / "rgb" / f"{v}.jpg")
    _img(cap / "cpl" / "a.jpg")
    _img(cap / "notes" / "x.png")
    assert ingest.detect_layout(cap) == "generic"
    staged = ingest.stage(cap, tmp_path / "work")
    assert staged.views == 3 and staged.modalities == ["rgb", "cpl"]
    assert any("not a known channel" in n for n in staged.notes)
    assert any("cpl: 2 view(s)" in n for n in staged.notes)
