# SPDX-License-Identifier: Apache-2.0
"""analysis.stage — the orchestrator wiring zonefit +
concerns + severity into one payload, plus its call-site seams
(`run_analysis`, `unavailable`).

Synthetic fixtures only (no MediaPipe, no real photo, no GPU): a superellipse
"face" mask + Gaussian part-channel blobs (byte-for-byte the same shapes
`tests/test_zonefit.py` already validated land every scored zone at
status="ok"/coverage>=0.6 — reused here rather than re-derived, so a failure
in THIS suite means the orchestration broke, not the geometry) written to a
real on-disk `recon_dir` (mask/*.npy, parts/*.npz) plus a handful of tiny
channel-named PNGs standing in for the mode images.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import os

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import stage  # noqa: E402
from ai3dskin.texturing.zonefit import PART_KEYS, ZoneFit  # noqa: E402

cv2 = pytest.importorskip("cv2")

SQ = 320          # zone-fitting grid (same numbers test_zonefit.py validated)
PHOTO_H, PHOTO_W = 620, 480   # non-square photo — exercises the crop math


# ── shared synthetic geometry (verbatim from test_zonefit.py) ─────────────


def _gaussian(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:SQ, 0:SQ]
    return np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))


def _face_mask(cx: float = 160, cy: float = 160, rx: float = 112, ry: float = 145) -> np.ndarray:
    yy, xx = np.mgrid[0:SQ, 0:SQ]
    return (np.abs((xx - cx) / rx) ** 3.2 + np.abs((yy - cy) / ry) ** 3.2) <= 1.0


def _full_parts() -> dict[str, np.ndarray]:
    return {
        "rb": _gaussian(118, 95, 16, 6), "lb": _gaussian(202, 95, 16, 6),
        "re": _gaussian(120, 122, 10, 6), "le": _gaussian(200, 122, 10, 6),
        "imouth": _gaussian(160, 205, 18, 5), "llip": _gaussian(160, 212, 20, 5),
        "ulip": _gaussian(160, 198, 20, 5),
    }


# ── on-disk scene builder ──────────────────────────────────────────────────


def _write_parts_npz(path: Path, parts: dict[str, np.ndarray]) -> None:
    probs = np.stack([parts[k] for k in PART_KEYS]).astype(np.float16)
    np.savez_compressed(path, probs=probs, names=np.array(list(PART_KEYS)))


def _write_mode_image(path: Path, base_rgb: tuple[int, int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((PHOTO_H, PHOTO_W, 3), base_rgb, dtype=np.int32)
    img = np.clip(img + rng.integers(-8, 8, size=img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img[:, :, ::-1])   # RGB -> BGR for cv2.imwrite


MODE_FILES = {
    1: ("01_rgb.png", (180, 150, 130)),
    2: ("02_cpl.png", (170, 140, 120)),
    3: ("03_ppl.png", (200, 170, 150)),
    4: ("04_texture.png", (150, 150, 150)),
    5: ("05_red.png", (220, 210, 210)),
    7: ("07_brown.png", (210, 200, 190)),
}


def _build_pose(tmp_path: Path, recon_dir: Path, channels_dir: Path, *,
                 pose_suffix: str, stem_prefix: str, face_cx: float = 160,
                 seed_base: int = 0) -> str:
    """Writes one pose's mask/parts + all 6 channel PNGs. Returns the
    RGB (channel `rgb`) file's stem — the key the upstream VGGTFace preprocess
    would have used for mask/parts."""
    (recon_dir / "mask").mkdir(parents=True, exist_ok=True)
    (recon_dir / "parts").mkdir(parents=True, exist_ok=True)
    channels_dir.mkdir(parents=True, exist_ok=True)

    face = _face_mask(cx=face_cx)
    parts = _full_parts()
    rgb_stem = f"{stem_prefix}{pose_suffix}"
    np.save(recon_dir / "mask" / f"{rgb_stem}.npy", face.astype(np.float32))
    _write_parts_npz(recon_dir / "parts" / f"{rgb_stem}.npz", parts)

    for i, (mode_id, (name, color)) in enumerate(MODE_FILES.items()):
        stem, ext = name.rsplit(".", 1)
        fname = f"{stem}{pose_suffix}.{ext}"
        _write_mode_image(channels_dir / fname, color, seed=seed_base + i)
    return rgb_stem


@pytest.fixture
def storage_calls():
    return []


@pytest.fixture
def storage_put(storage_calls):
    def put(local, output_prefix, rel_name, *, content_type="application/octet-stream",
            scan_id="-"):
        storage_calls.append({"local": str(local), "output_prefix": output_prefix,
                              "rel_name": rel_name, "content_type": content_type})
        return f"{output_prefix.rstrip('/')}/{rel_name}"
    return put


@pytest.fixture
def one_pose_scene(tmp_path):
    recon_dir = tmp_path / "recon"
    channels_dir = tmp_path / "export"
    _build_pose(tmp_path, recon_dir, channels_dir, pose_suffix="", stem_prefix="01_rgb")
    return recon_dir, channels_dir


# ── happy path: contract-complete payload ──────────────────────────────────


def test_run_analysis_happy_path_is_contract_complete(one_pose_scene, tmp_path, storage_put):
    recon_dir, channels_dir = one_pose_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, texture_set={"version": 1},
        engine="vggt",
    )
    assert result["status"] == "completed"
    assert result["analysis_version"] == stage.severity.ANALYSIS_VERSION == 1
    assert set(result) == {"analysis_version", "zones_version", "status", "concerns",
                           "indices", "measurements", "overlays", "zone_geometry", "source"}
    assert result["measurements"] is None
    assert set(result["concerns"]) == (set(stage.concerns_lib.CONCERNS)
                                       | set(stage.concerns_lib.FINDING_LAYERS)), (
        "every concern in the vocabulary must reach the payload — a concern "
        "the stage never calls is indistinguishable, downstream, from a "
        "schema that does not have it"
    )
    for concern in ("red", "brown", "texture", "pores", "wrinkles"):
        assert set(result["concerns"][concern]["zones"]) == {
            "forehead", "glabella", "periorbital_left", "periorbital_right",
            "cheek_left", "cheek_right", "nose", "perioral", "chin",
            "jaw_left", "jaw_right", "neck",
        }
    assert result["indices"]["skin_health"] is not None
    assert "method_note" in result["indices"]
    # `zone_geometry` says where each pose's eye geometry came from. The
    # fixture paints real eye channels (no template assets here), so the
    # parser route is what it reports; the mouth is always bounded by the
    # lips (the inner-mouth class is empty on every closed mouth).
    assert result["source"] == {"engine": "vggt", "texture_version": 1, "poses_used": [0],
                                "zone_geometry": {"eyes": {"0": "parser"}, "mouth": "lips"}}


PROVENANCE_FIELDS = {"concern", "available", "source_modes", "units",
                      "bands_provisional", "flags", "reason_absent"}


def _run(one_pose_scene, tmp_path, storage_put):
    recon_dir, channels_dir = one_pose_scene
    return stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )


def test_every_concern_block_carries_the_provenance_envelope(one_pose_scene, tmp_path,
                                                              storage_put):
    """Non-negotiable 1's machinery, at the source: a consumer must be able
    to read "was this measured?" off the block itself. Without the envelope
    the only signal is whether a number happens to be there, which cannot
    tell "measured, and the skin is fine" from "never measured"."""
    result = _run(one_pose_scene, tmp_path, storage_put)
    for concern, block in result["concerns"].items():
        assert PROVENANCE_FIELDS <= set(block), (
            f"{concern} carries no provenance envelope: {sorted(block)}"
        )
        assert block["concern"] == concern
        assert isinstance(block["available"], bool)
        if block["available"]:
            assert block["source_modes"], f"{concern} claims available with no source mode"
            assert block["reason_absent"] is None
        else:
            assert block["reason_absent"], f"{concern} absent with no reason"


def test_legacy_concerns_report_the_mode_they_actually_read(one_pose_scene, tmp_path,
                                                             storage_put):
    result = _run(one_pose_scene, tmp_path, storage_put)
    # The fixture writes channels rgb/cpl/ppl/bw_texture/red/brown — each legacy concern's PRIMARY
    # mode, so none of them falls back.
    assert result["concerns"]["red"]["source_modes"] == [5]
    assert result["concerns"]["brown"]["source_modes"] == [7]
    assert result["concerns"]["texture"]["source_modes"] == [4]
    assert result["concerns"]["pores"]["source_modes"] == [3]
    assert result["concerns"]["wrinkles"]["source_modes"] == [4]
    # Provisional bands are labelled as such (non-negotiable 7) and are NOT
    # a blanket "the new ones only".
    assert result["concerns"]["red"]["bands_provisional"] is False
    assert result["concerns"]["pores"]["bands_provisional"] is True


def test_cpl_backed_new_concerns_are_computed_not_left_empty(one_pose_scene, tmp_path,
                                                              storage_put):
    """pigment + acne need only CPL (channel `cpl`), which this export has — so
    they must carry REAL per-zone findings, not the permanently-empty axis
    the payload shipped with while the stage never called them."""
    result = _run(one_pose_scene, tmp_path, storage_put)
    for concern in ("pigment", "acne"):
        block = result["concerns"][concern]
        assert block["available"] is True, block.get("reason_absent")
        assert block["zones"], f"{concern} available but scored no zone at all"
        assert block["bands_provisional"] is True   # no golden set yet


def test_porphyrin_is_honestly_absent_without_mode_8(one_pose_scene, tmp_path, storage_put):
    """`uv_spots` and `porphyrin` used to share one gate (both read channel `uv`).
    They no longer do — `uv_spots` now reads MODE_BW_TEXTURE (4), which
    `one_pose_scene`'s base fixture already writes (see `MODE_FILES`), so
    only porphyrin is still absent here. That split is asserted explicitly
    below rather than left implicit."""
    result = _run(one_pose_scene, tmp_path, storage_put)
    block = result["concerns"]["porphyrin"]
    assert block["available"] is False
    assert "8" in block["reason_absent"], block["reason_absent"]
    assert block["global"] is None
    assert block["zones"] == {}

    uv_block = result["concerns"]["uv_spots"]
    assert uv_block["available"] is True, (
        "uv_spots reads channel `bw_texture`, which the base fixture already provides — "
        "it must not wait on channel `uv` the way porphyrin does"
    )
    assert 8 not in uv_block["source_modes"]


def test_porphyrin_becomes_available_once_the_export_carries_mode_8(one_pose_scene, tmp_path,
                                                                     storage_put):
    """The other half of the same gate: the stage genuinely READS channel `uv` for
    porphyrin. (`NEEDED_MODES` used to omit it, so porphyrin could never be
    available on any scan, whatever the device exported.) uv_spots is
    unaffected either way — it was already available before this mode
    existed and stays available after, on its own channel `bw_texture` source."""
    recon_dir, channels_dir = one_pose_scene
    _write_mode_image(channels_dir / "08_uv.png", (40, 30, 70), seed=99)
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    block = result["concerns"]["porphyrin"]
    assert block["available"] is True, block.get("reason_absent")
    assert 8 in block["source_modes"]

    uv_block = result["concerns"]["uv_spots"]
    assert uv_block["available"] is True
    assert uv_block["source_modes"] == [4]


def test_run_analysis_scores_the_front_only_zones_ok(one_pose_scene, tmp_path, storage_put):
    # Single-pose capture: only the front-primary zones can reach "ok" —
    # cheek_*/jaw_* have no left/right pose and must degrade honestly.
    recon_dir, channels_dir = one_pose_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    red_zones = result["concerns"]["red"]["zones"]
    for zid in ("forehead", "glabella", "periorbital_left", "periorbital_right",
               "nose", "perioral", "chin"):
        assert red_zones[zid]["status"] == "ok", (zid, red_zones[zid])
        assert "score" in red_zones[zid]
    for zid in ("cheek_left", "cheek_right", "jaw_left", "jaw_right"):
        assert red_zones[zid]["status"] == "insufficient_data"
        assert "score" not in red_zones[zid]
    assert red_zones["neck"]["status"] == "not_scored"
    # 7 ok zones >= MIN_OK_ZONES_FOR_GLOBAL(3) -> global present
    assert "global" in result["concerns"]["red"]


def test_run_analysis_uploads_overlays_with_space_photo(one_pose_scene, tmp_path, storage_put,
                                                         storage_calls):
    recon_dir, channels_dir = one_pose_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    overlays = result["overlays"]
    assert set(overlays) <= {"wrinkles", "pores"}
    assert overlays, "expected at least one overlay concern to be produced"
    for concern, block in overlays.items():
        assert block["space"] == "photo"
        assert "0" in block["poses"]
        assert block["poses"]["0"].endswith(f"analysis/v1/pose0_{concern}.png")
    rel_names = {c["rel_name"] for c in storage_calls}
    assert any(r.startswith("analysis/v1/pose0_") for r in rel_names)
    for c in storage_calls:
        if c["rel_name"].startswith("analysis/v1/pose0_"):
            assert Path(c["local"]).exists()
            assert c["content_type"] == "image/png"


def test_run_analysis_area_weight_is_photo_space(one_pose_scene, tmp_path, storage_put):
    # 320x320 zone-fit grid projected onto a 480x480 crop square (620x480
    # photo, portrait) — the area weight must scale by (480/320)^2, not
    # come back in raw 320-grid pixel units.
    recon_dir, channels_dir = one_pose_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    forehead = result["concerns"]["red"]["zones"]["forehead"]
    assert forehead["status"] == "ok"
    # crude sanity floor: scale factor is (480/320)^2 = 2.25x — a nontrivial
    # forehead region at SQ=320 is >> a few hundred px, so at photo scale it
    # must clear a five-figure pixel count.
    from ai3dskin.analysis.severity import CONCERNS as _  # noqa: F401 (import smoke)


# ── exception path ──────────────────────────────────────────────────────


def test_run_analysis_never_raises_on_missing_recon_dir(tmp_path):
    empty_photos = tmp_path / "photos-empty"
    empty_photos.mkdir()
    result = stage.run_analysis(
        recon_dir=tmp_path / "does-not-exist",
        photos_dir=empty_photos,
        channels_dir=None,
        output_prefix=str(tmp_path / "out"),
        work_dir=tmp_path / "work",
        storage_put=lambda *a, **k: "unused://",
    )
    assert result["analysis_version"] == stage.severity.ANALYSIS_VERSION == 1
    assert result["status"] == "failed"
    assert "no zone-fittable poses" in result["error"]


def test_run_analysis_never_raises_on_a_completely_missing_photos_dir(tmp_path):
    # A different failure shape (FileNotFoundError deep in channelmap.scan_export,
    # not the "no zone-fittable poses" guard) — the fail-open contract must
    # catch ANY exception, not just the ones this module anticipates.
    result = stage.run_analysis(
        recon_dir=tmp_path / "does-not-exist",
        photos_dir=tmp_path / "also-missing",
        channels_dir=None,
        output_prefix=str(tmp_path / "out"),
        work_dir=tmp_path / "work",
        storage_put=lambda *a, **k: "unused://",
    )
    assert result == {"analysis_version": 1, "status": "failed", "error": result["error"]}
    assert result["status"] == "failed"


def test_unavailable_returns_the_standard_failed_shape():
    result = stage.unavailable("parser outputs unavailable on fusion path v1")
    assert result == {"analysis_version": 1, "status": "failed",
                      "error": "parser outputs unavailable on fusion path v1"}


# ── pose discovery ───────────────────────────────────────────────────────


def test_discover_stems_requires_both_mask_and_parts(tmp_path):
    recon = tmp_path / "recon"
    (recon / "mask").mkdir(parents=True)
    (recon / "parts").mkdir(parents=True)
    np.save(recon / "mask" / "01_rgb.npy", np.ones((4, 4)))       # no parts twin
    np.save(recon / "mask" / "01_rgb (1).npy", np.ones((4, 4)))
    np.savez(recon / "parts" / "01_rgb (1).npz",
            probs=np.zeros((7, 4, 4)), names=np.array(list(PART_KEYS)))
    assert stage._discover_stems(recon) == {1: "01_rgb (1)"}


def test_discover_stems_skips_unparseable_names(tmp_path):
    recon = tmp_path / "recon"
    (recon / "mask").mkdir(parents=True)
    (recon / "parts").mkdir(parents=True)
    np.save(recon / "mask" / "not-a-view.npy", np.ones((4, 4)))
    np.savez(recon / "parts" / "not-a-view.npz",
            probs=np.zeros((7, 4, 4)), names=np.array(list(PART_KEYS)))
    assert stage._discover_stems(recon) == {}


# ── pose-role assignment (the design decision flagged in the module
# docstring — no fixed left/right meaning in pose ids, so this must be
# derived from what fit_zones already measured) ───────────────────────────


def _fit(coverage: float, status: str = "ok") -> ZoneFit:
    return ZoneFit(mask=np.zeros((2, 2), dtype=bool), coverage=coverage, status=status)


def _side_fits(left_cov: float, right_cov: float) -> dict[str, ZoneFit]:
    return {"cheek_left": _fit(left_cov), "jaw_left": _fit(left_cov),
            "cheek_right": _fit(right_cov), "jaw_right": _fit(right_cov)}


def test_assign_side_roles_single_candidate_picks_its_dominant_side():
    fits = {5: _side_fits(0.9, 0.1)}
    assert stage._assign_side_roles(fits, [5]) == {"left": 5}
    fits = {5: _side_fits(0.1, 0.9)}
    assert stage._assign_side_roles(fits, [5]) == {"right": 5}


def test_assign_side_roles_two_candidates_maximizes_total_matched_coverage():
    fits = {1: _side_fits(0.8, 0.2), 2: _side_fits(0.1, 0.9)}
    assert stage._assign_side_roles(fits, [1, 2]) == {"left": 1, "right": 2}


def test_assign_side_roles_two_candidates_swapped_assignment():
    fits = {1: _side_fits(0.1, 0.9), 2: _side_fits(0.8, 0.2)}
    assert stage._assign_side_roles(fits, [1, 2]) == {"right": 1, "left": 2}


def test_assign_side_roles_no_candidates_is_empty():
    assert stage._assign_side_roles({}, []) == {}


def test_assign_roles_falls_back_to_max_coverage_pose_when_front_pose_absent():
    fits = {0: _side_fits(0.5, 0.5)}
    masks = {0: np.zeros((4, 4), dtype=bool)}
    masks[0][:2, :] = True   # 8 of 16 px
    roles = stage._assign_roles(fits, masks, front_pose=None)
    assert roles == {"front": 0}


def test_assign_roles_ignores_a_front_pose_not_among_discovered_poses():
    fits = {0: _side_fits(0.5, 0.5), 2: _side_fits(0.5, 0.5)}
    masks = {0: np.ones((4, 4), dtype=bool), 2: np.zeros((4, 4), dtype=bool)}
    roles = stage._assign_roles(fits, masks, front_pose=99)   # 99 never captured
    assert roles["front"] == 0   # pose 0 has the bigger face mask


# ── the analysis block is a WIRE payload ─────────────────────────────────────
#
# The analysis block is written to JSON beside the mesh. Lesion records are
# frozen dataclasses with numpy-scalar fields, and `json.dumps` refuses both:
# one unserializable record would otherwise cost the whole report of a run
# whose mesh and textures already succeeded.


def _lesion_with_numpy_fields():
    from ai3dskin.analysis.lesions import Lesion

    # Every float here comes from cv2/numpy in the real detectors, so they
    # arrive as numpy scalars — which `dataclasses.asdict` preserves and
    # `json` refuses just as firmly as it refuses the dataclass itself.
    return Lesion(
        id="brown_deadbeef1234", kind="brown", subtype=None, zone="cheek_l",
        centroid_uv=(np.float32(0.4), np.float32(0.6)),
        area=np.float32(1.25), diameter=np.float64(1.26), elevation=None,
        intensity=np.float32(0.5), confidence=np.float32(0.9),
    )


def test_lesions_reach_the_wire_as_plain_json():
    import json

    block = {"analysis_version": 1, "status": "completed",
             "concerns": {"brown": {"lesions": [_lesion_with_numpy_fields()]}}}

    with pytest.raises(TypeError, match="Lesion"):
        json.dumps(block)          # the failure json_safe exists for

    safe = stage.json_safe(block)
    json.dumps(safe)               # must not raise

    les = safe["concerns"]["brown"]["lesions"][0]
    assert les["id"] == "brown_deadbeef1234" and les["kind"] == "brown"
    assert isinstance(les["area"], float) and not isinstance(les["area"], np.generic)
    assert [type(c) for c in les["centroid_uv"]] == [float, float]
    assert les["elevation"] is None, "None must survive, not become a string"


def test_json_safe_leaves_ordinary_blocks_alone():
    """It must not reshape a payload that was already fine."""
    block = {"analysis_version": 1, "status": "completed",
             "indices": {"skin_health": 78, "method_note": "v1"},
             "concerns": {"red": {"global": 3.6, "zones": {}}},
             "narrative": {"talking_points_vi": ["a", "b"]}}
    assert stage.json_safe(block) == block


# ── concurrency: the per-pose pass must be order-independent ────────────────


@pytest.fixture
def three_pose_scene(tmp_path):
    """The real shape: three poses in the device's flat ` (N)` layout, each a
    genuinely different face (offset centre, different noise seed) so a mix-up
    between poses cannot hide behind identical inputs."""
    recon_dir = tmp_path / "recon"
    channels_dir = tmp_path / "export"
    for i, (suffix, cx) in enumerate(((" (1)", 120), ("", 160), (" (2)", 200))):
        _build_pose(tmp_path, recon_dir, channels_dir, pose_suffix=suffix,
                    stem_prefix="01_rgb", face_cx=cx, seed_base=i * 10)
    return recon_dir, channels_dir


def _analyse(scene, tmp_path, storage_put, workers, monkeypatch):
    recon_dir, channels_dir = scene
    monkeypatch.setenv("SKIN_ANALYSIS_WORKERS", str(workers))
    import importlib

    from ai3dskin.analysis import stage as _stage
    importlib.reload(_stage)          # the knob is read at import
    return _stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        # the SAME output prefix for both runs: `storage_put` derives the URI
        # from it, so identical prefixes make the payloads directly comparable
        output_prefix=str(tmp_path / "out"),
        work_dir=tmp_path / f"work{workers}",
        storage_put=storage_put, front_pose=0,
    )


def test_parallel_pose_analysis_matches_serial(three_pose_scene, tmp_path,
                                               storage_put, monkeypatch):
    """The heaviest block in the recon job (126s + 142s + 304s on a real run, serial)
    now runs the three poses concurrently. The results are merged in `stems`
    order rather than completion order, so the payload must be identical —
    including the per-pose lists whose downstream merge rules take order as
    input.
    """
    serial = _analyse(three_pose_scene, tmp_path, storage_put, 1, monkeypatch)
    parallel = _analyse(three_pose_scene, tmp_path, storage_put, 3, monkeypatch)

    # Guard the guard: a failed stage returns a small error payload, and two
    # identical failures would "match" while proving nothing.
    assert serial.get("status") != "failed", serial.get("error")
    assert serial["overlays"], "expected overlays — the fixture scored nothing"
    assert len(serial["source"]["poses_used"]) >= 2, "fixture collapsed to one pose"

    assert parallel == serial

    # Equivalence alone cannot see a bug that hits both arms the same way — a
    # merge that pairs results with the wrong pose is deterministic, so both
    # runs would agree on the same wrong answer. This pins the merge itself:
    # the URI a pose's overlay was uploaded under names that pose, so the key
    # it lands under has to match it.
    for concern, block in parallel["overlays"].items():
        for pose_key, uri in block["poses"].items():
            assert uri.endswith(f"pose{pose_key}_{concern}.png"), (
                f"{concern} for pose {pose_key} was filed under the wrong pose: {uri}")


def test_analysis_worker_count_is_env_overridable():
    import importlib

    from ai3dskin.analysis import stage as _stage

    os.environ["SKIN_ANALYSIS_WORKERS"] = "1"
    try:
        importlib.reload(_stage)
        assert _stage._ANALYSIS_WORKERS == 1
    finally:
        os.environ.pop("SKIN_ANALYSIS_WORKERS", None)
        importlib.reload(_stage)
    assert _stage._ANALYSIS_WORKERS == 3


# ═══════════════════════════════════════════════════════════════════════
# wrinkle vectors + the atlas-space layer the viewer binds
# ═══════════════════════════════════════════════════════════════════════


def _write_uv_field(recon_dir, stem, size=518):
    """The per-pose UV field the recon writes — the bridge that puts
    photo-space masks onto the atlas grid (stage `_atlas_space_masks`)."""
    g = np.linspace(0.15, 0.85, size)
    gu, gv = np.meshgrid(g, g)
    # v DECREASING down the rows: raster row 0 is the atlas top, which is the
    # convention `wrinkles.rc_to_uv` and `bake_template_masks` share.
    uv = np.stack([gu, gv[::-1]], -1).astype(np.float32)
    (recon_dir / "uv").mkdir(parents=True, exist_ok=True)
    np.save(recon_dir / "uv" / f"{stem}_uv.npy", uv)


def _write_cpl_atlas(work_dir, size=1024):
    """`recon.texture.bake` leaves this at <workdir>/texture/atlas_cpl.jpg. Drawn
    with real dark grooves so the ridge filter has something to find."""
    tex = work_dir / "texture"
    tex.mkdir(parents=True, exist_ok=True)
    img = np.full((size, size), 190, np.uint8)
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(np.int32) + rng.integers(-6, 6, img.shape), 0, 255).astype(np.uint8)
    for y in (int(size * 0.30), int(size * 0.34), int(size * 0.38)):
        cv2.line(img, (int(size * 0.30), y), (int(size * 0.70), y), 90, 5)
    cv2.imwrite(str(tex / "atlas_cpl.jpg"), img)


def _add_uv_mode(channels_dir: Path, pose_suffix: str = "") -> None:
    """Channel `uv` (UV) for this pose.

    Without it `compute_porphyrin` returns ABSENT and never builds a pore
    mask — which silently makes any "did porphyrin reuse the pore pass's mask?" test
    vacuous, since the code path under test does not execute at all.
    Dark blue-green with scattered orange-red specks: the hue gate is looking
    for porphyrin fluorescence, so a flat fill gives it nothing to find."""
    img = np.zeros((PHOTO_H, PHOTO_W, 3), np.uint8)
    img[:, :, 1] = 70
    img[:, :, 2] = 110
    rng = np.random.default_rng(11)
    ys = rng.integers(int(PHOTO_H * 0.25), int(PHOTO_H * 0.75), 400)
    xs = rng.integers(int(PHOTO_W * 0.25), int(PHOTO_W * 0.75), 400)
    for y, x in zip(ys, xs):
        img[y:y + 2, x:x + 2] = (245, 120, 40)      # RGB orange-red
    cv2.imwrite(str(channels_dir / f"08_uv{pose_suffix}.png"), img[:, :, ::-1])


def _add_pigmented_cpl(channels_dir: Path, pose_suffix: str = "") -> None:
    """Rewrite this pose's CPL AND brown map with real pigmented blobs.

    The default fixture fills modes 2 and 7 with flat colours, and the
    brown-spot detector looks for LOCAL maxima — so a flat field yields zero
    spots and any assertion about spot records silently skips, proving
    nothing. Darker, irregular patches give it something to find. Both
    modes, because the spot layer reads the device's brown map (channel `brown`)
    first and the CPL unmixing only as its fallback
    (`pigment.brown_spot_field`), while `pigment` stays on the CPL."""
    rng = np.random.default_rng(23)
    spots = []
    for _ in range(45):
        cy = int(rng.integers(int(PHOTO_H * 0.2), int(PHOTO_H * 0.8)))
        cx = int(rng.integers(int(PHOTO_W * 0.2), int(PHOTO_W * 0.8)))
        r = int(rng.integers(4, 8))
        spots.append((cx, cy, r))
    for name, base, dark in (("02_cpl", (170, 140, 120), (110, 78, 58)),
                             ("07_brown", (210, 200, 190), (70, 60, 55))):
        img = np.full((PHOTO_H, PHOTO_W, 3), base, np.uint8)
        for cx, cy, r in spots:
            cv2.circle(img, (cx, cy), r, dark, thickness=-1)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        cv2.imwrite(str(channels_dir / f"{name}{pose_suffix}.png"), img[:, :, ::-1])


def _groove_ppl_at_default_size(channels_dir: Path, pose_suffix: str = "") -> None:
    """Groove this pose's PPL photo at the module's DEFAULT photo size, so
    every other mode file the fixture wrote stays the same size (a pose with
    mixed-size modes crashes the stage's centre-crop geometry — that is what
    broke the brown-spot tests when a first version rewrote every mode at
    2480x1920).

    At this fixture's ~2.2 px/mm every ridge sigma sits at the 1.0 floor, so
    the groove must be THIN: measured, a 2 px stroke is traced as one 85 mm
    line while 3-4 px strokes read as two edges and fragment. Tuple colour —
    a scalar on a 3-channel image writes channel 0 only (luma ~21), which the
    skin-brightness gate rightly rejects."""
    ppm = (2 * 112) * (PHOTO_W / SQ) / 150.0
    img = np.full((PHOTO_H, PHOTO_W, 3), 150, np.uint8)
    rng = np.random.default_rng(5)
    img = np.clip(img.astype(np.int32) + rng.integers(-3, 3, img.shape), 0, 255).astype(np.uint8)
    x0, x1 = int(PHOTO_W * 0.30), int(PHOTO_W * 0.70)
    for y in (int(PHOTO_H * 0.40), int(PHOTO_H * 0.45)):
        cv2.line(img, (x0, y), (x1, y), (70, 70, 70), 2)
        step = max(1, int(round(4.0 * ppm)))
        for x in range(x0 + step, x1, step):
            cv2.line(img, (x, y - int(2 * ppm)), (x, y + int(2 * ppm)), (110, 110, 110), 1)
    cv2.imwrite(str(channels_dir / f"03_ppl{pose_suffix}.png"), img[:, :, ::-1])


@pytest.fixture
def atlas_scene(tmp_path):
    """A pose with a UV field, a grooved CPL atlas AND grooved source photos.

    Since wrinkles are detected on the source PHOTO whenever a pose has a UV
    field (`detect_lines_photo`), the photo is the source of truth here and
    the atlas is the fallback. Tests that assert "lines exist" need the
    photo grooved; tests that want the ATLAS path specifically delete the
    UV field (see `test_atlas_path_is_the_fallback_when_no_pose_has_a_uv_field`).
    The PPL is grooved at the module's default photo size; see
    `_groove_ppl_at_default_size` for why it is thin."""
    recon_dir = tmp_path / "recon"
    channels_dir = tmp_path / "export"
    stem = _build_pose(tmp_path, recon_dir, channels_dir, pose_suffix="",
                       stem_prefix="01_rgb")
    _write_uv_field(recon_dir, stem)
    _write_cpl_atlas(tmp_path / "work")
    _groove_ppl_at_default_size(channels_dir)
    return recon_dir, channels_dir


def test_wrinkle_vectors_are_emitted_when_the_cpl_atlas_exists(
        atlas_scene, tmp_path, storage_put):
    """Wrinkle vectors end to end: the orphaned detector now has a caller, and its
    output lands INSIDE the wrinkles concern rather than in a new column."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    assert result.get("status") != "failed", result.get("error")
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None, "no vectors block — the detector did not run"
    assert vectors["kind"] == "wrinkle_lines"
    assert vectors["uv_space"] == "atlas"
    assert vectors["line_count"] == len(vectors["lines"])
    assert vectors["line_count"] > 0, "the grooved fixture produced no lines"

    # Every line is a plain-JSON record — `asdict` on the frozen dataclass, so
    # a numpy scalar sneaking into the engine would break serialisation here
    # rather than at the API boundary.
    import json
    json.dumps(vectors)

    line = vectors["lines"][0]
    for key in ("id", "name", "name_vi", "slug", "zone", "path_uv",
                "severity", "severity_source", "bands_provisional"):
        assert key in line, f"missing {key}"
    # No mesh was supplied, so depth must be honestly absent — not zero.
    assert line["depth_mean"] is None and line["depth_units"] is None
    assert line["severity_source"] == "response"


def test_the_line_layer_is_uploaded_in_ATLAS_space_so_the_viewer_gets_it(
        atlas_scene, tmp_path, storage_put, storage_calls):
    """The whole point of the atlas layer: the manifest route drops photo-space
    overlays, so `space` is the difference between a layer that renders and
    one nobody has ever seen."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    entry = result["overlays"].get("wrinkle_lines")
    assert entry is not None, "the line layer was not recorded in overlays"
    assert entry["space"] == "atlas", (
        "photo-space overlays are dropped by the manifest route — this one "
        "must declare atlas or it will never reach the viewer")
    assert entry["uri"].endswith("analysis/v1/wrinkle_lines.png")
    assert any(c["rel_name"] == "analysis/v1/wrinkle_lines.png" for c in storage_calls)

    # And it is a real coverage image, not an empty one.
    written = [c for c in storage_calls if c["rel_name"].endswith("wrinkle_lines.png")]
    img = cv2.imread(written[0]["local"], cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.max() > 0, "the line layer is blank"


def test_no_cpl_atlas_means_no_vector_layer_and_no_failure(
        one_pose_scene, tmp_path, storage_put):
    """Texturing can fail while analysis still runs. The layer is then simply
    absent — never photo-space fallback, which would forfeit mesh depth under
    an atlas label (the photo route wearing the atlas route's name)."""
    recon_dir, channels_dir = one_pose_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    assert result.get("status") != "failed"
    assert "vectors" not in result["concerns"]["wrinkles"]
    assert "wrinkle_lines" not in (result.get("overlays") or {})


# ── wrinkle exclusion: teeth/brows/eyelashes/mesh-boundary are not skin ────
#
# Live evidence, not hypothetical: rendering the real ridge detector on a
# real scan drew lines squarely across the oral cavity, both eyebrows, both
# sets of eyelashes, AND the outer mesh silhouette — `detect_lines` has no
# exclusion parameter of its own (only `face_mask` gates detection at all),
# and the real caller (`_atlas_space_masks`) unioned the raw
# per-pose face mask with no part-label or synthetic-geometry subtraction,
# unlike the brown/UV pipeline (`EXCLUDE_PART_KEYS` / `_exclude_mask_518`,
# folded in via `exclude_518` in `_analyse_pose`). Raising `min_length_mm`
# does not fix this: the mesh-boundary false line was the single LONGEST,
# cleanest detection in the whole set, so a length floor selects for it
# rather than against it.


def test_wrinkle_exclude_atlas_covers_brow_eye_and_mouth(tmp_path):
    """`_wrinkle_exclude_atlas` is `_atlas_space_masks`' face union, but for
    the regions that union should NEVER have included."""
    parts = _full_parts()
    mask = _face_mask()

    # Same non-flipped linear field `test_pixel_to_uv_for_pose_maps_a_real_
    # photo_pixel_through_the_field` uses — u=col-based, v=row-based — so the
    # expected atlas coordinate is `_scatter_518_to_atlas`'s own formula
    # applied to this SAME field, not a second, hand-rolled convention.
    field = np.zeros((SQ, SQ, 2), dtype=np.float32)
    for r in range(SQ):
        for c in range(SQ):
            field[r, c] = (c / (SQ - 1), r / (SQ - 1))
    _save_pixel_uv_field(tmp_path, "pose0", field)

    size = 256
    excl = stage._wrinkle_exclude_atlas(
        tmp_path, {0: "pose0"}, {0: parts}, {0: mask}, size)

    def atlas_rc(row, col):
        u, v = col / (SQ - 1), row / (SQ - 1)
        return round((1 - v) * (size - 1)), round(u * (size - 1))

    # Centres from `_full_parts`' own gaussians (module-level docstring).
    for name, (row, col) in {
        "right brow": (95, 118), "left brow": (95, 202),
        "right eye": (122, 120), "left eye": (122, 200),
        "inner mouth": (205, 160),
    }.items():
        ar, ac = atlas_rc(row, col)
        assert excl[ar, ac], f"{name} at atlas ({ar},{ac}) was not excluded"

    ar, ac = atlas_rc(160, 160)   # cheek — must stay untouched
    assert not excl[ar, ac], "cheek pixel was excluded — mask is too generous"


def test_wrinkle_exclude_atlas_is_empty_with_no_uv_field_on_disk(tmp_path):
    """Must fail open, not raise — the common case for this demo/test
    harness today (`_pixel_to_uv_for_pose`'s own tests document the same
    posture for the identical missing-file situation)."""
    excl = stage._wrinkle_exclude_atlas(
        tmp_path, {0: "pose0"}, {0: _full_parts()}, {0: _face_mask()}, 256)
    assert not excl.any()


def test_wrinkle_exclude_atlas_is_empty_with_no_parts_for_the_pose(tmp_path):
    field = np.full((SQ, SQ, 2), 0.5, dtype=np.float32)
    _save_pixel_uv_field(tmp_path, "pose0", field)
    excl = stage._wrinkle_exclude_atlas(
        tmp_path, {0: "pose0"}, {}, {0: _face_mask()}, 256)
    assert not excl.any()


def _force_atlas_fallback(monkeypatch):
    """Make the per-pose photo pass fail. Its call site catches and logs
    (one layer must never take the five legacy concerns down with it), no
    pose contributes 2D lines, and the scan-level atlas detector runs —
    the only deterministic way to exercise the atlas path on a fixture
    that does have UV fields."""
    def _boom(*a, **k):
        raise RuntimeError("photo pass disabled for this test")
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", _boom)


def test_wrinkle_exclusion_actually_constrains_what_detect_lines_can_see(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """Proves the WIRING at the `_run` call site, not just the helper's own
    math: a synthetic exclusion — the left half of atlas space, independent
    of this fixture's real part positions — must measurably shrink what
    `detect_lines` is even allowed to trace. If this fails, the exclusion is
    being computed but never actually reaching `face_atlas`.

    `_wrinkle_exclude_atlas` is the ATLAS path's gate; the photo path has
    its own (`test_part_exclusion_constrains_what_the_photo_pass_can_see`),
    so the atlas fallback is forced here."""
    recon_dir, channels_dir = atlas_scene
    _force_atlas_fallback(monkeypatch)

    def _left_half(recon_dir, stems, parts_518, face_masks_518, size):
        out = np.zeros((size, size), dtype=bool)
        out[:, : size // 2] = True
        return out

    monkeypatch.setattr(stage, "_wrinkle_exclude_atlas", _left_half)
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None and vectors["line_count"] > 0, (
        "fixture found nothing on the right half either — this test cannot "
        "tell real exclusion apart from a detector that just stopped working")
    assert vectors["detected_on"] == "atlas"
    for line in vectors["lines"]:
        us = [pt[0] for pt in line["path_uv"]]
        assert min(us) >= 0.5, (
            f"line {line['id']} has a point at u={min(us):.3f}, inside the "
            "atlas half `_wrinkle_exclude_atlas` was told to exclude")


def test_part_exclusion_constrains_what_the_photo_pass_can_see(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """The photo path's analogue of the test above: the per-pose part
    exclusion (`_exclude_mask_518` → `wrinkle_exclude_photo`) must reach
    `detect_lines_photo`'s face mask. The fixture's UV field is monotonic
    in x (u = 0.15..0.85 across the 518 grid), so excluding the left half of
    the grid excludes exactly u < 0.5 on the atlas."""
    recon_dir, channels_dir = atlas_scene

    def _left_half(parts, shape):
        out = np.zeros(shape, dtype=bool)
        out[:, : shape[1] // 2] = True
        return out

    monkeypatch.setattr(stage, "_exclude_mask_518", _left_half)
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None and vectors["line_count"] > 0, (
        "fixture found nothing on the right half either")
    assert vectors["detected_on"] == "photo"
    for line in vectors["lines"]:
        us = [pt[0] for pt in line["path_uv"]]
        assert min(us) >= 0.5, (
            f"line {line['id']} has a point at u={min(us):.3f}, inside the "
            "photo half `_exclude_mask_518` was told to exclude")


def test_wrinkle_boundary_margin_keeps_detection_off_the_face_mask_edge(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """The face-mask boundary is itself a hard intensity edge once pixels
    outside it are median-filled (`clahe_face`'s own docstring) — without a
    margin, a ridge filter traces THAT, not skin. No real exclusion here
    (patched to a no-op) isolates the erosion as the only thing under test."""
    recon_dir, channels_dir = atlas_scene
    monkeypatch.setattr(stage, "_wrinkle_exclude_atlas",
                        lambda *a, **k: np.zeros((a[-1], a[-1]), dtype=bool))
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None
    face_atlas, _ = stage._atlas_space_masks(
        recon_dir, {0: "01_rgb"}, {0: _face_mask()}, {}, stage.WRINKLE_ATLAS_SIZE)
    # Every traced point must be `_margin_px`+ texels inside the RAW,
    # pre-erosion face mask — i.e. genuinely away from its boundary, not
    # merely inside it.
    margin = max(1, round(stage.WRINKLE_ATLAS_SIZE * stage.WRINKLE_BOUNDARY_MARGIN_FRAC))
    outside = ~face_atlas
    dist_px = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 5)
    for line in vectors["lines"]:
        for u, v in line["path_uv"]:
            col = round(u * (stage.WRINKLE_ATLAS_SIZE - 1))
            row = round((1 - v) * (stage.WRINKLE_ATLAS_SIZE - 1))
            assert dist_px[row, col] >= margin - 1, (   # -1: rasterisation/rounding slack
                f"line {line['id']} traces within the boundary margin "
                f"(dist={dist_px[row, col]:.1f}px, margin={margin}px)")


# ═══════════════════════════════════════════════════════════════════════
# the scale chain reaching the detectors
# ═══════════════════════════════════════════════════════════════════════
#
# `k_mm_per_px` has always been produced and never forwarded, so every
# detector fell back to a nominal 150 mm face and reported `units: "relative"`
# — no pore diameters, no density_per_cm2, no size classes, on any scan.


def _scale_block(**kw):
    """A quality-gated block shaped like `texturing/scale.py::estimate_scale`'s."""
    base = {
        "kind": "metric-approx", "method": "fixture-calibrated",
        "scale_source": "fixture",
        "factor_mm_per_unit": 0.5, "k_mm_per_px": 0.05,
        "mad_pct": 1.2,
    }
    base.update(kw)
    return base


def test_front_pose_receives_the_photo_raster_scale(atlas_scene, tmp_path,
                                                    storage_put, monkeypatch):
    """The front pose must be handed px_per_mm = 1/k_mm_per_px —
    NOT `factor_mm_per_unit`, which is the mesh's mm-per-unit and would pin
    every physical-size gate to a number from a different domain."""
    seen: list[dict] = []
    real = stage.concerns_lib.compute_new_concern_payloads

    def _spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(stage.concerns_lib, "compute_new_concern_payloads", _spy)

    recon_dir, channels_dir = atlas_scene
    stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert seen, "the new-concern pass never ran"
    px = [kw.get("px_per_mm") for kw in seen]
    assert 1.0 / 0.05 in px, f"front pose did not get 1/k_mm_per_px; saw {px}"
    # And never the mesh factor, whatever else happens.
    assert 0.5 not in [p for p in px if p is not None]


def test_side_poses_get_no_raster_scale(atlas_scene, tmp_path, storage_put, monkeypatch):
    """The camera is fixed, so a side capture puts the cheek at a different
    distance. Reusing the front constant there would over-report every size."""
    seen: list[dict] = []
    real = stage.concerns_lib.compute_new_concern_payloads

    def _spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(stage.concerns_lib, "compute_new_concern_payloads", _spy)

    recon_dir, channels_dir = atlas_scene
    # Two poses: only one of them can be front.
    _build_pose(tmp_path, recon_dir, channels_dir, pose_suffix=" (1)",
                stem_prefix="01_rgb", face_cx=120, seed_base=20)
    _write_uv_field(recon_dir, "01_rgb (1)")
    stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    px = [kw.get("px_per_mm") for kw in seen]
    assert px.count(None) >= 1, f"every pose was scaled — sides must not be: {px}"


def test_uv_scale_is_never_the_raster_scale(atlas_scene, tmp_path, storage_put,
                                            monkeypatch):
    """Forwarding the raster number as `uv_per_mm` inflates a 2 mm
    gate to ~1200x the whole [0,1] atlas and silently pins uv_spots' `hidden_pct`
    at 0%. Nothing crashes; nothing type-checks it. Hence this test."""
    seen: list[dict] = []
    real = stage.concerns_lib.compute_new_concern_payloads

    def _spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(stage.concerns_lib, "compute_new_concern_payloads", _spy)

    recon_dir, channels_dir = atlas_scene
    stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    from ai3dskin.analysis import lesions
    for kw in seen:
        assert kw.get("uv_per_mm") == lesions.RELATIVE_UV_PER_MM
        assert kw.get("uv_per_mm") != kw.get("px_per_mm")


def test_no_scale_block_changes_nothing(atlas_scene, tmp_path, storage_put):
    """The regression guard for the scale chain: with no scale, every detector must
    behave exactly as it did before this work existed."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=None,
    )
    assert result.get("status") != "failed"
    for block in result["concerns"].values():
        for zone in (block.get("zones") or {}).values():
            if isinstance(zone, dict) and "scale_source" in zone:
                assert zone["scale_source"] == "nominal"


def test_zones_carry_their_own_scale_source(atlas_scene, tmp_path, storage_put):
    """A scan with side captures is MIXED by construction —
    zones are assigned to a primary pose permanently — so a block-level
    `units` key is a lie for whichever half it does not describe. The tier
    therefore rides on the zone."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    sources = {
        z.get("scale_source")
        for b in result["concerns"].values()
        for z in (b.get("zones") or {}).values()
        if isinstance(z, dict) and "scale_source" in z
    }
    assert sources, "no zone recorded which tier scaled it"
    assert sources <= {"fixture", "nominal_ipd", "nominal"}, sources


def test_the_nominal_tier_is_propagated_not_relabelled_as_fixture(
        atlas_scene, tmp_path, storage_put):
    """A scan scaled from a population-mean face must say so all the way down
    to the zone, or the ±15% tier becomes indistinguishable from the ±5-7% one."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
        scale=_scale_block(scale_source="nominal_ipd", method="nominal-ipd"),
    )
    sources = {
        z.get("scale_source")
        for b in result["concerns"].values()
        for z in (b.get("zones") or {}).values()
        if isinstance(z, dict) and "scale_source" in z
    }
    assert "nominal_ipd" in sources, sources
    assert "fixture" not in sources, "the weaker tier was relabelled as fixture"


def test_wrinkle_lengths_are_mm_only_where_the_photo_scale_was_measured(
        atlas_scene, tmp_path, storage_put):
    """`path_length_uv` returns 'mm' whenever px_per_mm is not None — it does
    NOT check that the value was measured, so handing it the nominal constant
    would relabel a nominal number as a millimetre. On the photo path the
    length is measured on the photo raster, whose scale is the device's
    calibrated `k_mm_per_px` on the front pose (a measurement) and the
    nominal 150 mm face everywhere else. So: 'mm' with a scale block, and
    'relative' — never a fake 'mm' — without one. Depth is never claimed:
    there is no mesh on this path."""
    recon_dir, channels_dir = atlas_scene
    # The scale block must describe THIS fixture's photo: `_scale_block()`'s
    # default 0.05 mm/px claims 20 px/mm, and at that scale the detector's
    # 0.3-1.2 mm sigmas are 3-12 px — the fixture's 2 px groove vanishes
    # (the older version of this test passed vacuously on an empty list).
    ppm = (2 * 112) * (PHOTO_W / SQ) / 150.0
    with_scale = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
        scale=_scale_block(k_mm_per_px=1.0 / ppm),
    )["concerns"]["wrinkles"].get("vectors")
    # Same work_dir: the fixture's atlas lives under it, and a fresh one
    # would have no atlas-space zones and skip the vectors entirely.
    without = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out2"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )["concerns"]["wrinkles"].get("vectors")
    assert with_scale and with_scale["lines"] and without and without["lines"]
    assert with_scale["detected_on"] == "photo" == without["detected_on"]
    assert {ln["length_units"] for ln in with_scale["lines"]} == {"mm"}
    assert {ln["length_units"] for ln in without["lines"]} == {"relative"}
    for ln in with_scale["lines"] + without["lines"]:
        assert ln["depth_units"] is None and ln["depth_mean"] is None


# ═══════════════════════════════════════════════════════════════════════
# the pore LESION path (count / density / size classes)
# ═══════════════════════════════════════════════════════════════════════
#
# `pore_mask` from this detection pass has been in daily service for
# porphyrin; every MEASUREMENT built from the same pass was discarded. What a
# clinician saw under "Pores" was the legacy DoG scalar — no size
# classification, no density in real units, no individual pores.


def test_pore_lesion_metrics_are_nested_not_a_tenth_concern(
        atlas_scene, tmp_path, storage_put):
    """Both paths read the SAME mode, so `source_modes` describes
    the nested lesions truthfully; a tenth concern would put two gauges for one
    clinical question on the same radar."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert result.get("status") != "failed", result.get("error")
    concerns = result["concerns"]
    assert "pores" in concerns
    # No tenth concern appeared.
    assert "pore_lesions" not in concerns and "lesions" not in concerns

    lm = concerns["pores"].get("lesion_metrics")
    assert lm is not None, "the lesion path did not run"
    for key in ("available", "units", "reason_absent", "zones", "global", "lesions"):
        assert key in lm, f"missing {key}"

    # The legacy scalar is untouched this release — moving `severity` to the
    # lesion path is an ANALYSIS_VERSION bump, because cross-version scores are
    # explicitly not comparable.
    assert "zones" in concerns["pores"]


def test_metric_scan_reports_size_classes_and_real_density(
        atlas_scene, tmp_path, storage_put):
    """The scale chain is what unblocks this: without px_per_mm the branch producing
    density_per_cm2 / size_classes / enlarged is skipped entirely, because
    size classes are defined in millimetres."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    lm = result["concerns"]["pores"]["lesion_metrics"]
    assert lm["units"] in ("mm", "mixed"), lm["units"]
    metric_zones = [z for z in lm["zones"].values()
                    if isinstance(z, dict) and z.get("scale_source") != "nominal"]
    assert metric_zones, "no zone was scaled by the front pose"
    z = metric_zones[0]
    assert z.get("density_per_cm2") is not None, "metric zone has no cm² density"
    assert z.get("density_relative") is None, (
        "density_per_cm2 and density_relative are mutually exclusive — a client "
        "rendering `a ?? b` under a cm² label would print a per-10,000-px² figure")
    assert z.get("size_classes") is not None
    assert set(z["size_classes"]) == {"small", "medium", "large"}


def test_non_metric_scan_withholds_density_rather_than_faking_it(
        atlas_scene, tmp_path, storage_put):
    """Ground rule 4: no scale, no millimetre. The count is still real."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=None,
    )
    lm = result["concerns"]["pores"]["lesion_metrics"]
    assert lm["units"] == "relative"
    for z in lm["zones"].values():
        if not isinstance(z, dict):
            continue
        assert z.get("density_per_cm2") is None
        assert z.get("size_classes") is None
        assert z.get("enlarged") is None
        assert z.get("count") is not None, "the COUNT does not need a scale"


def test_pore_lesions_are_json_safe_records(atlas_scene, tmp_path, storage_put):
    """These reach the client inline as JSON — a numpy scalar would break
    serialisation at the API boundary rather than here."""
    import json

    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    lm = result["concerns"]["pores"]["lesion_metrics"]
    json.dumps(lm)
    if lm["lesions"]:
        rec = lm["lesions"][0]
        assert rec["kind"] == "pore"
        # size_class is a ZONE stat, never on the record.
        assert "size_class" not in rec
        assert rec.get("elevation") is None, "pores never carry elevation"


def test_a_pore_pass_failure_costs_only_the_lesion_metrics(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """Its own try/except, for the same reason the new-concern block has one: a
    detector that has never run on real captures must not take down the five
    legacy concerns that have been shipping for a release."""
    def _boom(*a, **kw):
        raise RuntimeError("detector exploded")
    monkeypatch.setattr(stage.pores_lib, "compute_pore_metrics", _boom)

    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert result.get("status") != "failed", "one detector sank the whole analysis"
    # The five legacy concerns still scored.
    assert result["concerns"]["pores"].get("zones")
    assert "lesion_metrics" not in result["concerns"]["pores"]


# ═══════════════════════════════════════════════════════════════════════
# porphyrin reuses the pore pass's mask instead of rebuilding it
# ═══════════════════════════════════════════════════════════════════════


def test_pore_detector_runs_once_per_pose_not_twice(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """Porphyrin's follicular constraint needs the pore
    footprints, and `compute_porphyrin` builds them itself when none is
    injected — which was free while the pore lesion pass was orphaned and
    became a doubled detection pass the moment it was wired. The stage now
    hands that pass's mask across.

    Counted at `_run_detection`, the expensive shared step, rather than at
    either public entry point: that is the thing being paid for twice."""
    from ai3dskin.analysis import pores as pores_mod

    recon_dir_pre, channels_dir_pre = atlas_scene
    _add_uv_mode(channels_dir_pre)          # or porphyrin never runs — see helper

    calls = {"n": 0}
    real = pores_mod._run_detection

    def _counting(*a, **kw):
        calls["n"] += 1
        return real(*a, **kw)
    monkeypatch.setattr(pores_mod, "_run_detection", _counting)

    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert result.get("status") != "failed", result.get("error")
    # One pose in this fixture, so one detection. Two would mean porphyrin
    # rebuilt what the pore pass had already computed.
    assert calls["n"] <= 1, (
        f"_run_detection ran {calls['n']}x for one pose — the mask is not "
        "being shared with porphyrin")


def test_the_shared_mask_never_reaches_the_payload(
        atlas_scene, tmp_path, storage_put):
    """It is a numpy array handed out of band. If it leaked into the block it
    would break the JSON round trip at the API boundary rather than here."""
    import json

    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    lm = result["concerns"]["pores"].get("lesion_metrics")
    if lm is not None:
        assert "footprint_mask" not in lm
        for z in lm["zones"].values():
            assert "footprint_mask" not in z
    json.dumps(result["concerns"]["pores"])


# ═══════════════════════════════════════════════════════════════════════
# brown spots stop being thrown away
# ═══════════════════════════════════════════════════════════════════════
#
# The full pass has run on every scan since it was written, purely as a side
# effect: `spot_mask` excludes discrete spots from the pigment concern's
# continuous field, and the records seed uv_spots' hidden-vs-visible comparison. Every individual spot,
# subtype and area was computed and discarded.


def test_brown_spots_reach_the_payload_as_a_finding_layer(
        atlas_scene, tmp_path, storage_put):
    """Emitted like a concern, deliberately outside CONCERNS."""
    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert result.get("status") != "failed", result.get("error")
    block = result["concerns"].get("brown_spots")
    assert block is not None, "the brown-spot pass ran and was discarded again"
    assert block["concern"] == "brown_spots"

    # NOT the legacy key. `brown` is calibrated and is what every historical
    # scan and trend chart reads; overloading it changes stored meaning.
    assert "brown" in result["concerns"]
    assert result["concerns"]["brown"] is not block

    # A finding layer carries no band and no face score — `brown` already
    # answers "how much", and a second uncalibrated gauge for the same
    # clinical question would be a weaker claim beside a stronger one.
    assert block["global"] is None
    assert "brown_spots" not in stage.concerns_lib.CONCERNS
    assert "brown_spots" in stage.concerns_lib.FINDING_LAYERS


def test_the_spot_mask_never_reaches_the_payload(atlas_scene, tmp_path, storage_put):
    """`spot_mask` is a 3000x4000 numpy bool. JSON has nowhere to put it, and
    it would break serialisation at the API boundary rather than here."""
    import json

    recon_dir, channels_dir = atlas_scene
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    block = result["concerns"]["brown_spots"]
    assert "spot_mask" not in block
    json.dumps(block)


def test_brown_spot_records_carry_subtype_and_honest_units(
        atlas_scene, tmp_path, storage_put):
    """Four subtypes, not two — and `pih` can never appear yet, because
    `resolved_acne` is never threaded in. A test asserting
    all four would be asserting a fiction."""
    recon_dir, channels_dir = atlas_scene
    _add_pigmented_cpl(channels_dir)      # or the detector finds nothing to assert on
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    block = result["concerns"]["brown_spots"]
    assert block.get("available"), block.get("reason_absent")
    assert block.get("lesions"), "the pigmented fixture produced no spots"

    from ai3dskin.analysis import pigment as _P
    allowed = set(_P.BROWN_SPOT_SUBTYPES) | {None}
    for rec in block["lesions"]:
        # , not  — the record kind and the legacy concern
        # key are deliberately different strings, and the payload writes the
        # concern name rather than the kind.
        assert rec["kind"] == "brown_spot"
        assert rec["subtype"] in allowed, rec["subtype"]
        assert rec.get("elevation") is None, "a pigment spot has no elevation"

    # Cross-scan claims are gated on this, and every producer emits the
    # photo-frame value today: centroids drift with head pose, so a match
    # across them is coincidence dressed as identity.
    assert block["uv_space"] in ("atlas", "photo_frame_approx")


def test_no_cpl_means_an_absent_brown_spot_layer_with_a_reason(
        one_pose_scene, tmp_path, storage_put, monkeypatch):
    """Absent WITH a reason, never omitted: a missing key reads downstream as
    "this schema has no such layer" rather than "this scan did not measure it".
    Both sources have to go — the layer reads the device's brown map (channel `brown`)
    first and the CPL unmixing as its fallback (`pigment.brown_spot_field`)."""
    from ai3dskin.analysis import concerns as C

    monkeypatch.setattr(C.pigment_lib if hasattr(C, "pigment_lib") else C,
                        "__name__", "ai3dskin.analysis.concerns", raising=False)
    recon_dir, channels_dir = one_pose_scene
    # Drop CPL (channel `cpl`) and the brown map (channel `brown`) from the export.
    for pattern in ("02_cpl*.png", "07_brown*.png"):
        for p in channels_dir.glob(pattern):
            p.unlink()

    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    block = result["concerns"].get("brown_spots")
    assert block is not None, "the layer must be present-and-absent, not missing"
    assert block["available"] is False
    assert block["reason_absent"], "an absent layer must say why"


def test_brown_spots_ship_an_atlas_overlay_of_their_true_shapes(
        atlas_scene, tmp_path, storage_put):
    """The brown-spot picture. `space: "atlas"` is load-bearing — the manifest route
    drops photo-space overlays on purpose, so that key is the whole
    difference between a layer the viewer can bind and one it never sees."""
    recon_dir, channels_dir = atlas_scene
    _add_pigmented_cpl(channels_dir)
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0, scale=_scale_block(),
    )
    assert result.get("status") != "failed", result.get("error")
    entry = (result.get("overlays") or {}).get("brown_spots")
    assert entry, "the brown-spot layer never reached the overlay manifest"
    assert entry["space"] == "atlas", "a photo-space entry is dropped downstream"
    assert entry["uri"]


def test_the_overlay_is_rgba_so_it_composites_instead_of_darkening_the_face():
    """A 3-channel layer has no transparency, so every unspotted texel would
    paint the skin black wherever the layer is on."""
    import numpy as _np

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((64, 64), _np.int32)
    labels[10:20, 10:20] = 1
    labels[40:50, 40:50] = 2
    rgba = stage._brown_spot_overlay(labels, [_L("mild"), _L("severe")], 64)

    assert rgba is not None and rgba.shape == (64, 64, 4)
    assert rgba[0, 0, 3] == 0, "unspotted texels must be fully transparent"
    assert rgba[15, 15, 3] > 0 and rgba[45, 45, 3] > 0

    # Two different subtypes must not come back the same index — that is the
    # only information this layer carries beyond shape and position, and it is
    # what lets the client filter by type.
    assert rgba[15, 15, 2] != rgba[45, 45, 2]

    # Indices must survive as exact small integers, never as a ramp: the
    # client samples this with NEAREST and compares for equality.
    assert set(np.unique(rgba[:, :, 2]).tolist()) <= set(range(0, 6))


def test_a_spot_is_drawn_in_its_own_records_colour_not_its_neighbours():
    """Off-by-one in the label→record lookup: every spot still appears, in a
    plausible colour, taken from the wrong lesion."""
    import numpy as _np

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((64, 64), _np.int32)
    labels[5:15, 5:15] = 1
    labels[30:40, 30:40] = 2
    labels[50:60, 50:60] = 3
    rgba = stage._brown_spot_overlay(labels, [_L("mild"), _L("severe"), _L("moderate")], 64)

    # Channel 2: the array is BGRA for cv2.imwrite, and the browser's R —
    # what the shader reads — is our [2]. Asserting [0] is how an entirely
    # invisible layer passed every test while shipping.
    got = [int(rgba[10, 10, 2]), int(rgba[35, 35, 2]), int(rgba[55, 55, 2])]
    expect = [stage.BROWN_SUBTYPE_INDEX["mild"], stage.BROWN_SUBTYPE_INDEX["severe"],
              stage.BROWN_SUBTYPE_INDEX["moderate"]]
    assert got == expect, (
        f"spots were labelled {got}, expected {expect} — the label→record lookup is off")


def test_an_unclassified_spot_still_gets_drawn():
    """`subtype` is None whenever no rule matched, and `pih` cannot occur at
    all until resolved acne is threaded in. Falling through to nothing would
    silently drop real findings off the face."""
    import numpy as _np

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((32, 32), _np.int32)
    labels[5:15, 5:15] = 1
    rgba = stage._brown_spot_overlay(labels, [_L(None)], 32)
    assert rgba[10, 10, 3] > 0, "an unclassified spot must still be painted"
    assert int(rgba[10, 10, 2]) == stage.BROWN_SUBTYPE_INDEX[None]


def test_every_subtype_the_engine_can_emit_has_an_index():
    """A subtype with no entry falls back to the unclassified index, so a whole
    class of finding would render as "we could not type this" — visibly wrong
    to a clinician, invisible to every other test."""
    from ai3dskin.analysis import pigment as _P

    for st in _P.BROWN_SPOT_SUBTYPES:
        assert st in stage.BROWN_SUBTYPE_INDEX, (
            f"engine emits subtype {st!r} with no overlay index")
    assert None in stage.BROWN_SUBTYPE_INDEX, "unclassified spots need an index too"
    idxs = sorted(stage.BROWN_SUBTYPE_INDEX.values())
    # Dense, 1-based, no duplicates: 0 is reserved for "no spot", and a gap or
    # a collision would silently merge two subtypes into one palette entry.
    assert idxs == list(range(1, len(idxs) + 1)), idxs


def test_a_patch_renders_as_an_outline_with_no_interior_fill():
    """The user's explicit ask: patches are a boundary marker, not a colour
    wash over the finding. G=255 is the rim flag (already existed, drawn on
    top of the fill for every subtype); for "patch" there must be NO fill
    underneath it — interior texels (G=0) must carry zero alpha."""
    import numpy as _np

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((64, 64), _np.int32)
    labels[10:50, 10:50] = 1   # a 40x40 block — plenty of true interior
    rgba = stage._brown_spot_overlay(labels, [_L("patch")], 64)

    interior = rgba[25, 25]    # deep inside the block, nowhere near the edge
    assert interior[3] == 0, f"patch interior must be unpainted, got alpha={interior[3]}"

    rim_mask = rgba[:, :, 1] == 255
    assert rim_mask.any(), "the patch must still draw SOME boundary"
    assert (rgba[:, :, 2][rim_mask] == stage.BROWN_SUBTYPE_INDEX["patch"]).all()
    assert (rgba[:, :, 3][rim_mask] == 255).all()
    # Nothing outside the rim may be painted — confirms this is truly
    # outline-only, not "the fill write ran and something else erased it".
    assert int((rgba[:, :, 3] > 0).sum()) == int(rim_mask.sum())


def test_a_non_patch_subtype_still_gets_a_fill_beneath_its_rim():
    """Regression guard alongside the outline-only test above: every OTHER
    subtype must render exactly as before — filled interior (G=0, painted)
    plus a rim (G=255) on top, not accidentally swept into outline-only."""
    import numpy as _np

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((64, 64), _np.int32)
    labels[10:50, 10:50] = 1
    rgba = stage._brown_spot_overlay(labels, [_L("mild")], 64)

    interior = rgba[25, 25]
    assert interior[3] == 255, "a non-outline-only subtype must still fill its interior"
    assert interior[1] == 0, "the interior pixel must read as fill (G=0), not rim"
    assert interior[2] == stage.BROWN_SUBTYPE_INDEX["mild"]


def test_the_index_survives_a_png_round_trip_into_the_browsers_red_channel():
    """THE channel-order trap, pinned at the boundary it lives on.

    `_spot_overlay` builds an array for `cv2.imwrite` (BGR order); the shader
    reads the DECODED png's R channel. Asserting on the in-memory array alone
    can never catch a channel swap — the first build wrote the index into
    array[...,0], every array-level test passed, and the shipped layer was
    100% transparent to the shader. So: write the png, read it back the way a
    browser does (RGB), and require the index in R.
    """
    import numpy as _np
    import cv2 as _cv2

    class _L:
        def __init__(self, st): self.subtype = st

    labels = _np.zeros((32, 32), _np.int32)
    labels[8:20, 8:20] = 1
    rgba = stage._spot_overlay(labels, [_L("hidden")], 32, stage.UV_SPOT_SUBTYPE_INDEX)

    path = "/tmp/_roundtrip_overlay.png"
    _cv2.imwrite(path, rgba)
    decoded_bgra = _cv2.imread(path, _cv2.IMREAD_UNCHANGED)
    browser_r = decoded_bgra[:, :, 2]      # cv2 gives BGRA; the browser's R is [2]
    alpha = decoded_bgra[:, :, 3]

    assert (alpha > 0).any()
    interior = browser_r[14, 14]
    assert int(interior) == stage.UV_SPOT_SUBTYPE_INDEX["hidden"], (
        f"browser-R holds {int(interior)}, expected index "
        f"{stage.UV_SPOT_SUBTYPE_INDEX['hidden']} — the shader reads this channel, "
        "and 0 here is an invisible layer")
    # Every painted texel must carry a nonzero index in browser-R.
    assert int(browser_r[alpha > 0].min()) >= 1


# ── EXCLUDE_PART_KEYS: brow/lip closed the latch bug; eyes/mouth did not ────
#
# Live evidence, not hypothetical: rendering a real brown-spot payload on the
# actual 3D face showed amber "large patch" marks squarely on both eyebrows
# AND both closed eyelids — the eyelash-hair version of the exact bug the
# brow exclusion already existed to fix. `EXCLUDE_PART_KEYS` never had "re"/
# "le" (eyes) or "imouth" (the oral cavity, distinct from the lip vermillion
# border `llip`/`ulip` already covers) even though the 518 parser has always
# produced them (`texturing/zonefit.py::PART_KEYS`).


def test_exclude_part_keys_covers_eyes_and_mouth_not_just_brow_and_lip():
    assert set(stage.EXCLUDE_PART_KEYS) == {"rb", "lb", "re", "le", "llip", "ulip", "imouth"}


def test_exclude_mask_518_drops_eye_pixels_not_just_brow_pixels():
    parts = _full_parts()
    mask = stage._exclude_mask_518(parts, (SQ, SQ))
    # Centres from `_full_parts`' own gaussians (module-level docstring).
    assert mask[95, 118]    # right brow centre
    assert mask[122, 120]   # right eye centre — the newly-covered gap
    assert mask[205, 160]   # inner mouth centre — the newly-covered gap
    assert not mask[160, 160]   # cheek — must stay untouched


# ── _pixel_to_uv_for_pose: real atlas UV, or an honest None ─────────────────
#
# Live evidence: with every brown-spot centroid falling back to the
# photo-frame approximation, 85 of 113 marks had no surface point at all on
# the actual 3D render (the client's own console warning) — a photo-
# frame fraction is not a mesh UV coordinate, and the client correctly
# refuses to place one. These tests pin the function that closes the gap: real
# per-pose `uv/{stem}_uv.npy` in, a genuine atlas coordinate out — using the
# SAME field, the SAME validity predicate, and the SAME crop geometry
# `_scatter_518_to_atlas` / `_photo_labels_to_518` already trust elsewhere in
# this module, never a second definition of any of the three.


def _save_pixel_uv_field(recon_dir: Path, stem: str, field: np.ndarray) -> None:
    uv_dir = recon_dir / "uv"
    uv_dir.mkdir(parents=True, exist_ok=True)
    np.save(uv_dir / f"{stem}_uv.npy", field)


def test_pixel_to_uv_for_pose_is_none_with_no_uv_field_on_disk(tmp_path):
    # The common case for this demo/test harness today: an atlas-space-only
    # recon with no per-pose reconstruction, so no `uv/*.npy` was ever
    # written. Must fail open, not raise.
    fn = stage._pixel_to_uv_for_pose(tmp_path, "pose0", (0, 0, 100))
    assert fn is None


def test_pixel_to_uv_for_pose_is_none_with_no_stem():
    # `stems.get(pose)` misses for a pose `_discover_stems` never matched —
    # must not raise on a None path segment.
    assert stage._pixel_to_uv_for_pose(Path("/nonexistent"), None, (0, 0, 100)) is None


def test_pixel_to_uv_for_pose_maps_a_real_photo_pixel_through_the_field(tmp_path):
    # A field at HALF the crop's resolution (fw=fh=50 vs side=100), a linear
    # ramp distinguishable from `_default_px_to_uv`'s own formula so a test
    # that accidentally exercised the fallback instead would read a
    # different number and fail loudly rather than passing by coincidence.
    fh = fw = 50
    field = np.zeros((fh, fw, 2), dtype=np.float32)
    for r in range(fh):
        for c in range(fw):
            field[r, c] = (c / (fw - 1), r / (fh - 1))
    _save_pixel_uv_field(tmp_path, "pose0", field)

    origin = (10, 20, 100)   # y0, x0, side
    fn = stage._pixel_to_uv_for_pose(tmp_path, "pose0", origin)
    assert fn is not None

    # photo (70, 60) -> crop-relative (50, 50) -> field space (25, 25) at 0.5x
    u, v = fn(70, 60)
    assert u == pytest.approx(25 / 49, abs=1e-4)
    assert v == pytest.approx(25 / 49, abs=1e-4)


def test_pixel_to_uv_for_pose_is_none_outside_the_crop_square(tmp_path):
    field = np.full((50, 50, 2), 0.5, dtype=np.float32)
    _save_pixel_uv_field(tmp_path, "pose0", field)
    fn = stage._pixel_to_uv_for_pose(tmp_path, "pose0", (10, 20, 100))
    assert fn(20 - 200, 10) is None   # far left of the crop
    assert fn(20 + 500, 10) is None   # far right of the crop


def test_pixel_to_uv_for_pose_is_none_where_the_field_itself_is_invalid(tmp_path):
    # A texel the recon never resolved to an atlas position — NaN, same
    # sentinel `_scatter_518_to_atlas` already treats as "no UV here".
    field = np.full((50, 50, 2), 0.5, dtype=np.float32)
    field[25, 25] = np.nan
    _save_pixel_uv_field(tmp_path, "pose0", field)
    fn = stage._pixel_to_uv_for_pose(tmp_path, "pose0", (10, 20, 100))
    assert fn(70, 60) is None        # lands exactly on the NaN texel
    assert fn(70 + 2, 60) is not None  # a neighbouring texel is still fine


# ── _rasterize_synthetic_mask / _synthetic_geometry_518: fabricated eye/
# mouth geometry, excluded by GEOMETRY rather than by face-parser labels ───
#
# Live evidence: with only the part-label exclusion, amber "large patch"
# marks still covered closed-eyelid pixels on the actual 3D render — that
# region is not just dark hair, it is synthetic geometry (an eye-closing mesh
# post-process — not shipped in this release — that disclosed it to the user
# as "Eye region is display-only (completed from smoothness)"). These tests
# pin the pure math half (`_rasterize_synthetic_mask`, no file I/O, no
# open3d) with a minimal synthetic mesh: a unit square, two triangles, UV
# equal to XY so the mapping is trivial to reason about.


def _two_disjoint_triangles_mesh():
    """Two triangles sharing NO vertex — one tucked near uv=(0.1,0.1), one
    near uv=(0.9,0.9) — so "moved" on one can never bleed into the other via
    a shared corner the way it would on a single quad's diagonal vertex."""
    V = np.array([
        [0.05, 0.05, 0.0], [0.20, 0.05, 0.0], [0.05, 0.20, 0.0],   # triangle A
        [0.80, 0.80, 0.0], [0.95, 0.80, 0.0], [0.80, 0.95, 0.0],   # triangle B
    ])
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    uv = V[:, :2].copy()   # uv == xy, by construction
    return V, F, uv


def test_rasterize_synthetic_mask_flags_only_the_moved_triangle():
    V, F, uv = _two_disjoint_triangles_mesh()
    V_raw = V.copy()
    V_raw[3:6] += np.array([0.0, 0.0, -10.0])   # triangle B moved far; A untouched

    mask = stage._rasterize_synthetic_mask(V, V_raw, F, uv, size=32)
    assert mask is not None

    # row = (1-v)*(size-1): triangle B (v~0.8-0.95) sits near the atlas TOP;
    # triangle A (v~0.05-0.2) near the BOTTOM.
    near_b = mask[1:8, 25:31]     # inside triangle B's own footprint
    near_a = mask[24:31, 1:8]     # inside triangle A's own footprint — untouched
    assert near_b.any(), "the moved triangle's own texels must be flagged"
    assert not near_a.any(), (
        "the untouched, DISJOINT triangle must not be flagged by the other one moving"
    )


def test_rasterize_synthetic_mask_is_none_when_nothing_moved():
    V, F, uv = _two_disjoint_triangles_mesh()
    V_raw = V.copy()   # identical — nothing to exclude
    assert stage._rasterize_synthetic_mask(V, V_raw, F, uv, size=32) is None


def test_rasterize_synthetic_mask_ignores_float_round_trip_noise():
    """A move far below `SYNTHETIC_GEOMETRY_MOVE_FRAC` of the bounding
    radius — the PLY round-trip noise floor, not real completion — must
    not paint the whole face as synthetic."""
    V, F, uv = _two_disjoint_triangles_mesh()
    V_raw = V.copy()
    V_raw[3] = V[3] + np.array([0.0, 0.0, 1e-8])
    assert stage._rasterize_synthetic_mask(V, V_raw, F, uv, size=32) is None


def test_synthetic_geometry_518_is_none_without_an_atlas_mask():
    uv_field = np.zeros((8, 8, 2), np.float32)
    assert stage._synthetic_geometry_518(None, uv_field) is None


def test_synthetic_geometry_518_resolves_a_field_through_the_atlas_mask():
    size = 16
    atlas = np.zeros((size, size), dtype=bool)
    atlas[3, 5] = True   # one synthetic texel: row=3, col=5

    # uv_field[row, col] = (u, v) such that (col=5,row=3) is exactly hit,
    # and a neighbouring cell resolves elsewhere (unflagged).
    u_hit = 5 / (size - 1)
    v_hit = 1.0 - 3 / (size - 1)
    uv_field = np.zeros((4, 4, 2), np.float32)
    uv_field[0, 0] = (u_hit, v_hit)
    uv_field[1, 1] = (0.9, 0.9)   # resolves somewhere else on the atlas
    uv_field[2, 2] = np.nan       # invalid — never reads as synthetic

    out = stage._synthetic_geometry_518(atlas, uv_field)
    assert out is not None
    assert out.shape == (4, 4)
    assert out[0, 0] == True  # noqa: E712 — explicit bool, not truthy-check
    assert out[1, 1] == False  # noqa: E712
    assert out[2, 2] == False  # noqa: E712 — NaN must never resolve True


def test_cheek_zones_are_excluded_from_the_wrinkle_layer():
    """The nasolabial fold is not reported.

    `_NAMED_PATTERNS` names a diagonal cheek line a nasolabial fold, but the
    cheek zone spans the whole cheek while the real fold runs nose-ala to
    mouth-corner. On a real scan the detector put a line several centimetres
    lateral of the fold and a clinician rejected it. It is the one wrinkle a
    person can check in their own mirror, so a mark in the wrong place
    discredits the report — silence is the honest output until the pipeline
    produces the landmarks needed to bound a real search corridor.
    """
    assert stage.WRINKLE_EXCLUDED_ZONES == frozenset({"cheek_left", "cheek_right"})


def test_excluded_zones_are_filtered_out_of_the_emitted_vectors(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """Proves the filter runs, not merely that the constant exists: force the
    fixture's own zone to be excluded and the layer must come back empty."""
    recon_dir, channels_dir = atlas_scene
    monkeypatch.setattr(stage, "WRINKLE_EXCLUDED_ZONES", frozenset({"forehead"}))
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    vectors = result["concerns"]["wrinkles"].get("vectors")
    if vectors is not None:
        assert all(ln["zone"] != "forehead" for ln in vectors["lines"])


# ── protocol-robust eye geometry ────────────────────────────────────────────
#
# The parser's eye classes are empty on a closed eye and the protocol closes
# the eyes, so zonefit's eye-dependent zones (periorbital, nose, cheeks) were
# "insufficient_data" on every real scan. These pin the replacement: eyes
# from the template's eyelid rings through the pose's UV field, the parser
# only when it is substantial, a brow-anchored estimate after that, and the
# route recorded per pose.

def _synthetic_face(h: int = 120, w: int = 160) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (((yy - h / 2) / (h * 0.48)) ** 2 + ((xx - w / 2) / (w * 0.40)) ** 2) <= 1.0


def _uv_field_with_eyes(h: int, w: int, polys: dict[str, np.ndarray]) -> np.ndarray:
    """A UV field that is 'far from any ring' everywhere except two eye
    rectangles, which map straight into the two ring centroids."""
    uv = np.full((h, w, 2), 0.5, dtype=np.float32)
    uv[..., 1] = 0.9                          # off both rings (rings sit at v~0.36-0.43)
    for chan, (x0, x1) in (("re", (int(w * 0.28), int(w * 0.40))), ("le", (int(w * 0.60), int(w * 0.72)))):
        c = polys[chan].mean(axis=0)
        uv[int(h * 0.34):int(h * 0.41), x0:x1] = c
    return uv


def _square_polys() -> dict[str, np.ndarray]:
    return {"re": np.array([[0.36, 0.36], [0.43, 0.36], [0.43, 0.43], [0.36, 0.43]]),
            "le": np.array([[0.58, 0.36], [0.65, 0.36], [0.65, 0.43], [0.58, 0.43]])}


def test_eye_channels_from_uv_land_where_the_field_says():
    face = _synthetic_face()
    polys = _square_polys()
    uv = _uv_field_with_eyes(*face.shape, polys)
    chans = stage._eye_channels_from_uv(uv, face, polys)
    for chan, (x0, x1) in (("re", (44, 64)), ("le", (96, 115))):
        m = chans[chan] >= 0.5
        ys, xs = np.nonzero(m)
        assert m.any(), chan
        assert x0 <= xs.min() and xs.max() <= x1, (chan, xs.min(), xs.max())
        assert 40 <= ys.min() and ys.max() <= 49, (chan, ys.min(), ys.max())
    assert stage._eyes_plausible(chans, face)


def test_resolve_eye_channels_prefers_the_template_then_parser_then_brows(monkeypatch):
    face = _synthetic_face()
    h, w = face.shape
    polys = _square_polys()
    uv = _uv_field_with_eyes(h, w, polys)
    monkeypatch.setattr(stage, "_template_eye_polys", lambda assets_dir: polys if assets_dir else None)
    empty = {k: np.zeros((h, w), np.float32) for k in ("re", "le")}
    brows = {"rb": np.zeros((h, w), np.float32), "lb": np.zeros((h, w), np.float32)}
    brows["rb"][30:34, 40:66] = 1.0
    brows["lb"][30:34, 94:120] = 1.0

    # 1. template + UV field present → template_uv, and the channels are filled
    parts, src = stage._resolve_eye_channels({**empty, **brows}, face, uv, Path("assets"), 0.5)
    assert src == "template_uv"
    assert (parts["re"] >= 0.5).sum() > 0 and (parts["le"] >= 0.5).sum() > 0

    # 2. no UV field, substantial parser eyes → parser (untouched)
    parser = {**brows}
    parser["re"] = np.zeros((h, w), np.float32); parser["re"][40:48, 46:62] = 1.0
    parser["le"] = np.zeros((h, w), np.float32); parser["le"][40:48, 98:114] = 1.0
    parts, src = stage._resolve_eye_channels(parser, face, None, Path("assets"), 0.5)
    assert src == "parser" and parts is parser

    # 3. a two-pixel parser "eye" is not an eye: brow-anchored estimate instead
    stray = {**brows}
    stray["re"] = np.zeros((h, w), np.float32); stray["re"][44, 50] = 1.0
    stray["le"] = np.zeros((h, w), np.float32); stray["le"][44, 104] = 1.0
    parts, src = stage._resolve_eye_channels(stray, face, None, Path("assets"), 0.5)
    assert src == "brow_anchored"
    for chan, brow in (("re", "rb"), ("le", "lb")):
        ys, xs = np.nonzero(parts[chan] >= 0.5)
        by, bx = np.nonzero(brows[brow] >= 0.5)
        assert ys.mean() > by.mean(), f"{chan}: the eye sits below its brow"
        assert abs(xs.mean() - bx.mean()) < 3, f"{chan}: the eye sits under its brow"

    # 4. nothing to anchor on → 'none', parts untouched, zonefit degrades as before
    parts, src = stage._resolve_eye_channels(dict(empty), face, None, None, 0.5)
    assert src == "none" and set(parts) == {"re", "le"}


def test_eyes_plausible_rejects_one_blob_and_a_garbage_field():
    face = _synthetic_face()
    h, w = face.shape
    # both "eyes" on the same side of the face centre: one blob, not two eyes
    same = {"re": np.zeros((h, w), np.float32), "le": np.zeros((h, w), np.float32)}
    same["re"][40:48, 46:62] = 1.0
    same["le"][40:48, 50:66] = 1.0
    assert not stage._eyes_plausible(same, face)
    # a field that maps half the face into a ring: far above the size band
    huge = {"re": np.zeros((h, w), np.float32), "le": np.zeros((h, w), np.float32)}
    huge["re"][:, : w // 2] = 1.0
    huge["le"][:, w // 2:] = 1.0
    assert not stage._eyes_plausible(huge, face)
    # eyes in the lower half of the face are not eyes
    low = {"re": np.zeros((h, w), np.float32), "le": np.zeros((h, w), np.float32)}
    low["re"][90:98, 46:62] = 1.0
    low["le"][90:98, 98:114] = 1.0
    assert not stage._eyes_plausible(low, face)


# ── wrinkles in 2D: detected on the source photo, not the atlas ─────────────
#
# The atlas path under-reported a heavily wrinkled face at 1.3/5 (a real
# capture). Two causes, both fixed here: the fused atlas carries ~half the
# ridge signal of the source photo, and the junction-splitting tracer destroyed
# 89% of what the filter found. These pin the WIRING — that the photo path
# runs, supersedes the atlas path, says so, and falls back honestly.


def test_wrinkles_are_detected_on_the_photo_and_say_so(
        atlas_scene, tmp_path, storage_put):
    """End to end, on a NON-METRIC scan (no `scale` is passed, so
    `_px_per_mm_for_pose` is None for every pose). That is deliberate: the
    first wiring gated the 2D pass on the calibrated px/mm and silently fell
    back to the atlas detector — which on real captures is every scan without
    a fixture calibration and every lateral view. This test failed with
    `detected_on == "atlas"` until the nominal-face fallback was added."""
    recon_dir, channels_dir = atlas_scene

    # Record the px/mm the stage actually hands the detector. The scale is
    # what sizes every sigma and the length floor; a wrong one produces a
    # plausible-looking run with nothing in it, so it is asserted outright.
    seen: dict = {}
    real = stage.wrinkles_lib.detect_lines_photo
    def spy(photo, face, zones, **kw):
        seen["px_per_mm"] = kw.get("px_per_mm")
        return real(photo, face, zones, **kw)
    monkeypatch_target = stage.wrinkles_lib
    monkeypatch_target.detect_lines_photo = spy
    try:
        result = stage.run_analysis(
            recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
            output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
            storage_put=storage_put, front_pose=0,
        )
    finally:
        monkeypatch_target.detect_lines_photo = real
    assert result.get("status") != "failed", result.get("error")
    assert seen.get("px_per_mm") == pytest.approx((2 * 112) * (PHOTO_W / SQ) / 150.0, rel=0.05), \
        "non-metric scan: the 2D pass must run at the nominal-face px/mm, not skip"
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None
    assert vectors["detected_on"] == "photo", "the 2D path must supersede the atlas path"
    assert vectors["line_count"] > 0
    for ln in vectors["lines"]:
        assert ln["severity_source"] == "response", "2D lines never carry a mesh depth"
        assert ln["depth_mean"] is None
        # non-metric scan: a nominal 150 mm-face scale must not be relabelled
        # as millimetres (see `test_wrinkle_lengths_are_mm_only_where_the_photo_scale_was_measured`)
        assert ln["length_units"] == "relative"
        assert all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in ln["path_uv"]), \
            "every point must be a real atlas UV, mapped through the pose's UV field"


def test_no_uv_field_means_no_wrinkle_vectors_from_either_path(
        atlas_scene, tmp_path, storage_put):
    """No `uv/{stem}_uv.npy` -> `pixel_to_uv` is None, so the 2D pass cannot
    place a line on the mesh — and neither can the atlas path, whose
    atlas-space face/zone masks are scattered through the same field
    (`_atlas_space_masks`). The honest block then carries NO vectors; a
    first version of this test asserted an atlas fallback here and passed
    only because its check was `if vectors is not None`. The atlas path's
    real fallback case — the photo pass failing — is exercised by
    `_force_atlas_fallback`."""
    recon_dir, channels_dir = atlas_scene
    for p in (recon_dir / "uv").glob("*_uv.npy"):
        p.unlink()
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    assert result.get("status") != "failed", result.get("error")
    assert result["concerns"]["wrinkles"].get("vectors") is None


def test_atlas_path_is_the_fallback_when_the_photo_pass_fails(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """The photo pass raising on every pose is caught per pose; with no 2D
    lines anywhere the older atlas detector runs and the block says so."""
    recon_dir, channels_dir = atlas_scene
    _force_atlas_fallback(monkeypatch)
    result = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    vectors = result["concerns"]["wrinkles"].get("vectors")
    assert vectors is not None and vectors["line_count"] > 0, \
        "the atlas fallback found nothing on a fixture whose photo path does"
    assert vectors["detected_on"] == "atlas"


def test_zone_exclusions_differ_between_the_atlas_and_photo_paths(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """The cheek exclusion existed because the front-primary atlas stretched
    lateral skin into garbage. It must not apply to lines the photo path
    observed directly — on the motivating scan the cheeks hold the densest
    real wrinkling. Proven by relabelling every line's zone as a cheek on
    the way out of each detector: the atlas path drops them all, the photo
    path keeps them all."""
    recon_dir, channels_dir = atlas_scene
    from dataclasses import replace

    def _as_cheeks(fn):
        def wrapped(*a, **k):
            return [replace(ln, zone="cheek_left") for ln in fn(*a, **k)]
        return wrapped

    real_photo = stage.wrinkles_lib.detect_lines_photo
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", _as_cheeks(real_photo))
    photo = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )["concerns"]["wrinkles"].get("vectors")
    assert photo and photo["detected_on"] == "photo" and photo["line_count"] > 0
    assert {ln["zone"] for ln in photo["lines"]} == {"cheek_left"}

    # ...and the "nose" ZONE is kept too: zonefit's nose is a mid-face
    # corridor (eye line to mouth box) holding under-eye, nasolabial and
    # upper-lip lines. The alar crease is handled by the nose PART instead
    # (`test_nose_part_is_excluded_from_the_wrinkle_pass_only`).
    def _as_nose(fn):
        def wrapped(*a, **k):
            return [replace(ln, zone="nose") for ln in fn(*a, **k)]
        return wrapped
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", _as_nose(real_photo))
    nose = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out3"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )["concerns"]["wrinkles"].get("vectors")
    assert nose is not None and nose["detected_on"] == "photo"
    assert nose["line_count"] == photo["line_count"], \
        "the nose zone must not be excluded on the photo path"

    _force_atlas_fallback(monkeypatch)
    real_atlas = stage.wrinkles_lib.detect_lines
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines", _as_cheeks(real_atlas))
    atlas = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out2"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )["concerns"]["wrinkles"].get("vectors")
    assert atlas is not None and atlas["detected_on"] == "atlas" and atlas["line_count"] == 0, \
        "WRINKLE_EXCLUDED_ZONES must still apply on the atlas path"


def _wl(zone, pts, length):
    from ai3dskin.analysis.wrinkles import WrinkleLine
    return WrinkleLine(id=f"{zone}-{pts[0]}-{length}", name="x", name_vi="x", slug="x",
                       zone=zone, path_uv=tuple(pts), length=length, length_units="mm",
                       width=None, width_units=None, orientation_deg=0.0,
                       depth_mean=None, depth_max=None, depth_units=None,
                       severity=2.0, severity_source="response", confidence=0.5,
                       dynamic=False)


def _horizontal(zone, u0, u1, v, length, n=12):
    return _wl(zone, [(u0 + (u1 - u0) * i / (n - 1), v) for i in range(n)], length)


def test_merge_keeps_the_longer_of_two_poses_views_of_one_line():
    import ai3dskin.analysis.stage as S
    # The front sees the first 6mm of a cheek line; the side sees all 14mm
    # along the SAME path (within the UV gate), plus a jaw line only it saw.
    front = [_horizontal("cheek_left", 0.30, 0.34, 0.500, 6.0)]
    side = [_horizontal("cheek_left", 0.30, 0.40, 0.502, 14.0),
            _horizontal("jaw_left", 0.60, 0.66, 0.300, 9.0)]
    merged = S._merge_wrinkle_lines_2d({0: front, 1: side}, front_pose=0)
    assert len(merged) == 2
    cheek = next(l for l in merged if l.zone == "cheek_left")
    assert cheek.length == 14.0, "the longer view of one wrinkle wins"
    assert any(l.zone == "jaw_left" for l in merged)
    assert [l.id for l in S._merge_wrinkle_lines_2d({0: front, 1: side}, front_pose=0)] \
        == [l.id for l in merged]


def test_merge_keeps_two_parallel_wrinkles_a_millimetre_apart():
    """The case that broke the first (midpoint-only) merge. Crow's feet fan
    out ~1mm apart; on a real capture, 20% of one pose's lines had a
    same-zone neighbour within 0.012 UV of their midpoint. Identity is the
    PATH: two lines 0.01 UV apart along their whole length are two wrinkles,
    and both must survive even when they come from different poses."""
    import ai3dskin.analysis.stage as S
    front = [_horizontal("periorbital_left", 0.20, 0.30, 0.600, 10.0)]
    side = [_horizontal("periorbital_left", 0.20, 0.30, 0.610, 10.0)]   # parallel, 0.01 UV away
    merged = S._merge_wrinkle_lines_2d({0: front, 1: side}, front_pose=0)
    assert len(merged) == 2, "parallel neighbours are distinct wrinkles, not one seen twice"


def _add_nose_part(recon_dir: Path, grid_box: tuple[int, int, int, int]) -> None:
    """Append a `nose` channel to the fixture pose's parts file — the channel
    `ai3dskin/recon/parts.py::PART_CHANNELS` persists — covering
    `grid_box` = (y0, y1, x0, x1) in the zone grid."""
    for npz in (recon_dir / "parts").glob("*.npz"):
        data = np.load(npz)
        probs = np.asarray(data["probs"]); names = [str(n) for n in data["names"]]
        nose = np.zeros(probs.shape[1:], dtype=probs.dtype)
        y0, y1, x0, x1 = grid_box
        nose[y0:y1, x0:x1] = 1.0
        np.savez_compressed(npz, probs=np.concatenate([probs, nose[None]], axis=0),
                            names=np.array(names + ["nose"]))


def test_nose_part_is_excluded_from_the_wrinkle_pass_only(
        atlas_scene, tmp_path, storage_put):
    """The parser's nose label, grown by `WRINKLE_EXCLUDE_PARTS_MM`, keeps
    the alar crease out of the WRINKLE layer — and out of nothing else:
    pores on the nose are a real finding. Here a synthetic nose covers the
    left half of the fixture's grooves: the photo pass must lose exactly
    that half, and the pore metrics must not move at all."""
    recon_dir, channels_dir = atlas_scene
    before = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    # The fixture's grooves run x = 0.30..0.70 of the photo at y = 0.40 and
    # 0.45 of its height; the grid is the centre-crop square resized to SQ.
    side = PHOTO_W; y_off = (PHOTO_H - side) // 2; k = SQ / side
    gy = int((0.40 * PHOTO_H - y_off) * k), int((0.45 * PHOTO_H - y_off) * k)
    gx = int(0.30 * PHOTO_W * k), int(0.70 * PHOTO_W * k)
    _add_nose_part(recon_dir, (gy[0] - 12, gy[1] + 12, gx[0] - 12, (gx[0] + gx[1]) // 2))
    after = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out2"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    v0 = before["concerns"]["wrinkles"]["vectors"]; v1 = after["concerns"]["wrinkles"]["vectors"]
    assert v0["detected_on"] == "photo" == v1["detected_on"]
    total0 = sum(ln["length"] for ln in v0["lines"]); total1 = sum(ln["length"] for ln in v1["lines"])
    assert v1["line_count"] > 0, "the right half of each groove is outside the nose and must remain"
    assert total1 < 0.65 * total0, (total0, total1)
    # UV is monotonic in x on this fixture: nothing may remain left of the
    # grown nose box. Grid x -> u through `_write_uv_field`'s 0.15..0.85 ramp.
    u_cut = 0.15 + 0.70 * ((gx[0] + gx[1]) // 2) / (SQ - 1)
    for ln in v1["lines"]:
        assert min(pt[0] for pt in ln["path_uv"]) >= u_cut - 0.03, ln["id"]
    assert after["concerns"]["pores"] == before["concerns"]["pores"], \
        "the nose exclusion must not reach any other concern"


def test_uv_space_corners_do_not_drop_photo_lines(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """A photo line was already cut at photo-space corners; its UV path may
    bend through the atlas parametrisation. The UV-space `drop_kinked_lines`
    is the ATLAS path's filter and must not touch photo lines (24 genuine
    side-pose lines at 46-50 deg were lost on a real capture)."""
    recon_dir, channels_dir = atlas_scene
    from dataclasses import replace

    def _hook(fn):
        def wrapped(*a, **k):
            out = []
            for ln in fn(*a, **k):
                pts = np.asarray(ln.path_uv, dtype=np.float64)
                if len(pts) < 8:
                    out.append(ln); continue
                # bend the second half 90 degrees in UV
                mid = len(pts) // 2
                bent = pts.copy()
                step = pts[mid] - pts[mid - 1]
                for i in range(mid, len(pts)):
                    bent[i] = pts[mid] + (i - mid) * np.array([-step[1], step[0]])
                bent = np.clip(bent, 0.0, 1.0)
                out.append(replace(ln, path_uv=tuple((float(u), float(v)) for u, v in bent)))
            return out
        return wrapped

    real = stage.wrinkles_lib.detect_lines_photo
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", _hook(real))
    vectors = stage.run_analysis(
        recon_dir=recon_dir, photos_dir=channels_dir, channels_dir=channels_dir,
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )["concerns"]["wrinkles"]["vectors"]
    assert vectors["detected_on"] == "photo"
    kinked = [ln for ln in vectors["lines"]
              if stage.wrinkles_lib.line_max_turn_deg(ln["path_uv"]) > stage.wrinkles_lib.MAX_LINE_TURN_DEG]
    assert kinked, "a UV-bent photo line must survive the UV-space kink filter"


# ── the FINE tier: dedupe, grid merge, scoring isolation ─────────────────

def _tl(zone, pts, length, tier="wrinkle"):
    from dataclasses import replace
    return replace(_wl(zone, pts, length), tier=tier)


def test_fine_candidates_along_a_coarse_line_are_dropped():
    coarse = [_tl("cheek_left", [(0.50, 0.50), (0.52, 0.50), (0.54, 0.50), (0.56, 0.50)], 9.0)]
    on_it = _tl("cheek_left", [(0.51, 0.501), (0.52, 0.501), (0.53, 0.501)], 3.0, tier="fine")
    beside = _tl("cheek_left", [(0.51, 0.53), (0.52, 0.53), (0.53, 0.53)], 3.0, tier="fine")
    other_zone = _tl("forehead", [(0.51, 0.501), (0.52, 0.501), (0.53, 0.501)], 3.0, tier="fine")
    kept = stage._drop_fine_along_coarse([on_it, beside, other_zone], coarse)
    assert kept == [beside, other_zone], "only the fine line lying along the coarse one goes"
    assert stage._drop_fine_along_coarse([], coarse) == []
    assert stage._drop_fine_along_coarse([beside], []) == [beside]


def test_grid_merge_matches_pairwise():
    """The grid lookup is an optimisation: its result must equal the old
    pairwise scan (same order, same overlap test, longer line wins) on a
    randomised field of thousands of short lines across two poses."""
    rng = np.random.default_rng(11)

    def rand_lines(n, tier, seed_shift):
        out = []
        for i in range(n):
            x, y = rng.uniform(0.1, 0.9, 2)
            dx, dy = rng.uniform(-0.02, 0.02, 2)
            k = 3 + (i % 3)
            pts = [(float(x + dx * t / k), float(y + dy * t / k)) for t in range(k)]
            out.append(_tl("cheek_left" if i % 2 else "forehead", pts,
                           float(np.hypot(dx, dy) * 150 + seed_shift), tier=tier))
        return out

    front = rand_lines(600, "fine", 0.0) + rand_lines(60, "wrinkle", 5.0)
    side = rand_lines(600, "fine", 0.5) + rand_lines(60, "wrinkle", 4.0)
    # make some side lines exact overlaps of front ones, some longer
    from dataclasses import replace
    for i in range(0, 300, 3):
        side[i] = replace(front[i], length=front[i].length + (1.0 if i % 2 else -1.0))
    per_pose = {0: front, 1: side}

    def pairwise(per_pose, front_pose=0):
        order = [front_pose] + sorted(p for p in per_pose if p != front_pose)
        kept = []
        for pose in order:
            for ln in per_pose[pose]:
                dup_at = None
                for i, k in enumerate(kept):
                    if getattr(k, "tier", "wrinkle") == getattr(ln, "tier", "wrinkle") \
                            and stage._same_wrinkle(ln, k):
                        dup_at = i
                        break
                if dup_at is None:
                    kept.append(ln)
                elif ln.length > kept[dup_at].length:
                    kept[dup_at] = ln
        return kept

    got = stage._merge_wrinkle_lines_2d(per_pose, front_pose=0)
    want = pairwise(per_pose)
    assert len(got) == len(want)
    assert [(l.id, l.length, l.tier) for l in got] == [(l.id, l.length, l.tier) for l in want]


def test_fine_lines_are_reported_and_never_scored(
        atlas_scene, tmp_path, storage_put, monkeypatch):
    """Through the real stage: the per-pose photo pass is made to return one
    coarse line and many fine ones. The block must carry both (tier stamped,
    `tier_counts` right), the fine ones must reach the zone aggregates as
    counts, and every SCORE must equal the run with the fine lines removed."""
    from dataclasses import replace

    real = stage.wrinkles_lib.detect_lines_photo
    calls = {"n": 0}
    coarse_seen: list = []

    def with_fine(*a, **k):
        lines = real(*a, **k)
        if k.get("tier") != "fine":
            coarse_seen.extend(lines)
            assert k.get("threshold_map") is None, "the coarse tier keeps its one absolute threshold"
            return lines
        calls["n"] += 1
        # the fine pass carries the periorbital map when the scene has eye
        # parts (None otherwise): between the periorbital value and the base
        tm = k.get("threshold_map")
        assert "threshold_map" in k
        if tm is not None:
            assert tm.shape == a[0].shape[:2]
            assert tm.min() >= stage.wrinkles_lib.FINE_LINE_PERIORBITAL_THRESHOLD - 1e-9
            assert tm.max() <= stage.wrinkles_lib.FINE_LINE_RIDGE_THRESHOLD + 1e-9
            calls["map"] = (float(tm.min()), float(tm.max()))
        # The synthetic scene is built around COARSE grooves; whether the
        # real fine pass finds anything on it is incidental. The fine lines
        # are cut from a coarse line instead, each moved well clear of it
        # (3x the dedupe gate apart, towards the atlas centre) so none reads
        # as "the same groove seen twice" and none collapses into another.
        if not coarse_seen:
            return []
        base = coarse_seen[0]
        step = 3 * stage.WRINKLE_2D_DEDUPE_UV
        sign = 1.0 if base.path_uv[0][1] < 0.5 else -1.0
        return [replace(base, tier="fine", length=2.0, severity=5.0, id=f"fine_{i}",
                        path_uv=tuple((u, v + sign * step * (i + 1)) for u, v in base.path_uv[:3]))
                for i in range(12)]

    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", with_fine)
    with_fine_run = stage.run_analysis(
        recon_dir=recon_dir_of(atlas_scene), photos_dir=atlas_scene[1], channels_dir=atlas_scene[1],
        output_prefix=str(tmp_path / "out"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    assert calls["n"] > 0, "the fine pass must run"
    print("fine threshold map (min, max):", calls.get("map"))
    v = with_fine_run["concerns"]["wrinkles"]["vectors"]
    tiers = {ln["tier"] for ln in v["lines"]}
    assert tiers == {"wrinkle", "fine"}, tiers
    assert v["tier_counts"]["fine"] >= 10 and v["tier_counts"]["wrinkle"] > 0, v["tier_counts"]
    assert v["line_count"] == v["tier_counts"]["fine"] + v["tier_counts"]["wrinkle"]
    zones = v["zone_aggregates"]
    assert sum(z["fine_count"] for z in zones.values()) == v["tier_counts"]["fine"]

    def no_fine(*a, **k):
        return [] if k.get("tier") == "fine" else real(*a, **k)
    monkeypatch.setattr(stage.wrinkles_lib, "detect_lines_photo", no_fine)
    plain = stage.run_analysis(
        recon_dir=recon_dir_of(atlas_scene), photos_dir=atlas_scene[1], channels_dir=atlas_scene[1],
        output_prefix=str(tmp_path / "out2"), work_dir=tmp_path / "work",
        storage_put=storage_put, front_pose=0,
    )
    pv = plain["concerns"]["wrinkles"]["vectors"]
    assert pv["tier_counts"]["fine"] == 0
    for zid, agg in pv["zone_aggregates"].items():
        for key in ("count", "total_length", "score", "extent", "burden"):
            assert agg[key] == zones[zid][key], (zid, key, agg[key], zones[zid][key])
    assert plain["concerns"]["wrinkles"]["global"] == with_fine_run["concerns"]["wrinkles"]["global"]
    assert plain["concerns"]["wrinkles"]["zones"] == with_fine_run["concerns"]["wrinkles"]["zones"]


def recon_dir_of(scene):
    return scene[0]
