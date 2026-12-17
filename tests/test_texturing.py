# SPDX-License-Identifier: Apache-2.0
"""Texturing library tests — the invariants that make atlases trustworthy:
crop origin math, splat exactness under an identity UV field, median's
outlier-pose rejection, channel-name parsing against the real export
vocabulary, and the UV convention surviving a glb export round-trip.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.texturing import channelmap, splat  # noqa: E402


# ── crop ─────────────────────────────────────────────────────────────────────

def test_center_crop_square_matches_their_semantics():
    img = np.zeros((4024, 3036, 3), np.uint8)
    crop, (y0, x0, s) = splat.center_crop_square(img)
    assert (y0, x0, s) == ((4024 - 3036) // 2, 0, 3036)
    assert crop.shape == (3036, 3036, 3)
    img2 = np.zeros((100, 260, 3), np.uint8)
    crop2, (y02, x02, s2) = splat.center_crop_square(img2)
    assert (y02, x02, s2) == (0, 80, 100)
    assert crop2.shape == (100, 100, 3)


# ── splat exactness ──────────────────────────────────────────────────────────

def _identity_uv(n: int) -> np.ndarray:
    """UV field that maps crop pixel (x,y) → atlas (col=x, row=y) at S=n."""
    xs, ys = np.meshgrid(np.arange(n), np.arange(n))
    u = xs / (n - 1)
    v = 1.0 - ys / (n - 1)
    return np.stack([u, v], axis=-1).astype(np.float32)


def test_splat_identity_roundtrip():
    rng = np.random.default_rng(0)
    n = 64
    img = rng.integers(0, 255, (n, n, 3), np.uint8)
    uv = _identity_uv(n)
    mask = np.ones((n, n), np.float32)
    acc, wsum = splat.splat_image(img, uv, mask, S=n)
    got = np.zeros_like(acc)
    ok = wsum > 1e-6
    got[ok] = acc[ok] / wsum[ok, None]
    # interior texels must reproduce the source exactly (edges lose the
    # 0<u<1 guard band by design)
    inner = np.zeros((n, n), bool)
    inner[2:-2, 2:-2] = True
    sel = inner & ok
    assert sel.sum() > 0.8 * inner.sum()
    # float32 UV quantization leaks ~1e-4 of bilinear weight to neighbours —
    # bounded by ~0.03 of a colour step; anything near a full step is a bug.
    assert np.abs(got[sel] - img[sel]).max() < 0.1


def test_splat_respects_mask():
    n = 32
    img = np.full((n, n, 3), 200, np.uint8)
    uv = _identity_uv(n)
    mask = np.zeros((n, n), np.float32)
    mask[: n // 2] = 1.0                      # only the top half contributes
    acc, wsum = splat.splat_image(img, uv, mask, S=n)
    assert wsum[2 : n // 2 - 2].sum() > 0
    assert wsum[n // 2 + 2 :].sum() == 0


def test_fuse_median_ignores_one_lying_pose():
    S = 16
    good = np.full((S, S, 3), 100.0)
    w = np.ones((S, S))
    liar = np.full((S, S, 3), 250.0)
    atlas, cov = splat.fuse_median([(good * w[..., None], w),
                                    (good * w[..., None], w),
                                    (liar * w[..., None], w)])
    assert np.allclose(atlas, 100.0)
    assert (cov == 3).all()


def test_fuse_median_coverage_tracks_holes():
    S = 8
    w0 = np.zeros((S, S)); w0[0, 0] = 1.0
    a0 = np.zeros((S, S, 3)); a0[0, 0] = 50.0
    w1 = np.ones((S, S))
    a1 = np.full((S, S, 3), 80.0) * w1[..., None]
    atlas, cov = splat.fuse_median([(a0, w0), (a1, w1)])
    assert cov[0, 0] == 2 and cov[3, 3] == 1
    assert atlas[0, 0, 0] == pytest.approx(65.0)   # median of {50, 80}
    assert atlas[3, 3, 0] == pytest.approx(80.0)


# ── channel vocabulary ────────────────────────────────────────────────────────

REAL_NAMES = [
    "01__nh_s_ng_t__nhi_n__RGB_.png",
    "01__nh_s_ng_t__nhi_n__RGB_ (1).png",
    "02_Ph_n_c_c_ch_o__CPL_ (2).png",
    "05_V_ng___.png",
    "07_Bi_u____v_ng_n_u (1).png",
    "08_UV (2).png",
    "09_B_n____nhi_t_v_ng___.png",
]


def test_parse_real_export_names():
    parsed = [channelmap.parse_name(n) for n in REAL_NAMES]
    assert all(p is not None for p in parsed)
    assert [p.mode_id for p in parsed] == [1, 1, 2, 5, 7, 8, 9]
    assert [p.pose for p in parsed] == [0, 1, 2, 0, 1, 2, 0]
    assert parsed[3].slug == "red" and parsed[3].group == "analysis"
    assert parsed[5].slug == "uv" and parsed[5].group == "photo"


def test_parse_rejects_foreign_files():
    assert channelmap.parse_name("2607.18798v1.pdf") is None
    assert channelmap.parse_name("99_unknown.png") is None
    assert channelmap.parse_name("IMG_1234.png") is None


def test_scan_export_groups_by_pose(tmp_path):
    for n in REAL_NAMES:
        (tmp_path / n).write_bytes(b"x")
    g = channelmap.scan_export(tmp_path)
    assert set(g.keys()) == {0, 1, 2}
    assert set(g[0].keys()) == {1, 5, 9}
    assert g[1][7].slug == "brown"


# ── the angle-per-directory export ───────────────────────────────────────────
#
# Names taken verbatim from a real capture filed by an export tool that puts
# each angle in its own folder (27 files). Every angle folder repeats the SAME
# nine basenames with no ` (N)` suffix — which is exactly why the flat-export
# reader collapsed all three poses onto one and the reconstruction saw a single
# RGB frame.

ANGLE_DIR_NAMES = [
    "01__nh_s_ng_t__nhi_n__RGB_.png",
    "02_Ph_n_c_c_ch_o__CPL_.png",
    "03_Ph_n_c_c_song_song__PPL_.png",
    "08_UV.png",
]


def _make_angle_export(root, with_thumbs=True):
    """Mirrors real exports: every full capture has a `_thumb.jpg` beside it.

    A real listing of one angle folder is EIGHTEEN files,
    not nine — `01__nh_s_ng_t__nhi_n__RGB_.png` AND
    `01__nh_s_ng_t__nhi_n__RGB__thumb.jpg`, and so on for all nine modes.
    """
    for angle in ("left", "center", "right"):
        d = root / angle
        d.mkdir(parents=True)
        for n in ANGLE_DIR_NAMES:
            (d / n).write_bytes(b"x")
            if with_thumbs:
                (d / (Path(n).stem + "_thumb.jpg")).write_bytes(b"x")
    return root


def test_thumbnails_never_displace_the_full_capture(tmp_path):
    """The bug that killed the first real reconstruction from such an export.

    `{base}_thumb.jpg` matches every part of the channel naming scheme — same NN_
    ordinal, and .jpg is an accepted extension — so a thumb parsed to the SAME
    (pose, mode) as its full capture. `scan_export` keeps the last write, and
    sorted() puts `…_RGB_.png` before `…_RGB__thumb.jpg` because '.' (0x2E)
    sorts below '_' (0x5F). The thumbnail won every slot, the mesh was built
    from postage stamps, and VGGTFace returned no result.ply while swallowing
    the reason.
    """
    g = channelmap.scan_export(_make_angle_export(tmp_path))

    for pose in (0, 1, 2):
        for mode_id, mi in g[pose].items():
            assert "_thumb" not in mi.path.name, (
                f"pose {pose} mode {mode_id} resolved to a THUMBNAIL "
                f"({mi.path.name}) instead of the full capture"
            )
            assert mi.path.suffix == ".png"

    # Sanity: the ordering really does favour the thumb without the guard, so
    # this test would fail on the pre-fix code rather than pass vacuously.
    names = sorted(p.name for p in (tmp_path / "center").iterdir())
    rgb = [n for n in names if n.startswith("01_")]
    assert rgb == ["01__nh_s_ng_t__nhi_n__RGB_.png",
                   "01__nh_s_ng_t__nhi_n__RGB__thumb.jpg"], rgb


def test_parse_name_rejects_thumbnails():
    assert channelmap.parse_name("01__nh_s_ng_t__nhi_n__RGB__thumb.jpg") is None
    assert channelmap.parse_name("08_UV_thumb.jpg") is None
    # …including one already carrying a pose suffix from ingest.stage_numbered.
    assert channelmap.parse_name("01__nh_s_ng_t__nhi_n__RGB__thumb (1).png") is None
    # …but the real captures still parse.
    assert channelmap.parse_name("01__nh_s_ng_t__nhi_n__RGB_.png") is not None
    assert channelmap.parse_name("08_UV.png") is not None


def test_scan_export_reads_angle_directories(tmp_path):
    g = channelmap.scan_export(_make_angle_export(tmp_path))
    # Three poses, not one — the whole point.
    assert set(g.keys()) == {0, 1, 2}
    assert g[0][1].path.parent.name == "center"   # center is pose 0
    assert g[1][1].path.parent.name == "left"
    assert g[2][1].path.parent.name == "right"
    # Every angle keeps all four modes; nothing overwrites across folders.
    for pose in (0, 1, 2):
        assert set(g[pose].keys()) == {1, 2, 3, 8}


def test_scan_export_ignores_unknown_directories(tmp_path):
    _make_angle_export(tmp_path)
    junk = tmp_path / "thumbs"
    junk.mkdir()
    (junk / "01__nh_s_ng_t__nhi_n__RGB_.png").write_bytes(b"x")
    g = channelmap.scan_export(tmp_path)
    assert set(g.keys()) == {0, 1, 2}
    assert all(mi.path.parent.name != "thumbs"
               for per in g.values() for mi in per.values())


def test_scan_export_still_reads_the_flat_device_export(tmp_path):
    """The device layout must keep working — it is what a real device export is."""
    for n in REAL_NAMES:
        (tmp_path / n).write_bytes(b"x")
    g = channelmap.scan_export(tmp_path)
    assert set(g.keys()) == {0, 1, 2}
    assert set(g[0].keys()) == {1, 5, 9}


# ── glb round-trip pins the UV convention ────────────────────────────────────

def test_textured_glb_roundtrip(tmp_path):
    trimesh = pytest.importorskip("trimesh", reason="glb export needs trimesh")
    from ai3dskin.texturing.glbout import textured_glb

    # a unit quad; atlas left half red, right half green
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0.05, 0.5], [0.95, 0.5], [0.95, 0.5], [0.05, 0.5]], float)
    atlas = np.zeros((8, 8, 3), np.uint8)
    atlas[:, :4] = (255, 0, 0)
    atlas[:, 4:] = (0, 255, 0)
    p = textured_glb(V, F, uv, atlas, tmp_path / "q.glb")
    back = trimesh.load(p, force="mesh")
    assert back.visual.uv is not None and len(back.visual.uv) == 4
    tex = np.asarray(back.visual.material.baseColorTexture)
    # left texels red, right texels green — a silent double-flip would swap them
    assert tuple(tex[4, 1, :3]) == (255, 0, 0)
    assert tuple(tex[4, 6, :3]) == (0, 255, 0)
    assert np.allclose(back.visual.uv[:, 0], uv[:, 0], atol=1e-6)


# ── fill, exposure, chromophore, material, encode, cache ─────────────────────

def test_fill_uncovered_inpaints_and_marks():
    cv2 = pytest.importorskip("cv2")
    from ai3dskin.texturing.fill import fill_uncovered

    S = 64
    atlas = np.full((S, S, 3), (180, 140, 120), np.uint8)
    covered = np.ones((S, S), bool)
    covered[20:40, 20:40] = False
    atlas[~covered] = 0
    out = fill_uncovered(atlas, covered)
    assert (out[covered] == atlas[covered]).all()          # data untouched
    hole = out[25:35, 25:35].astype(float)
    assert hole.mean() > 40                                 # no longer black
    skin = atlas[5, 5].astype(float)
    sat_hole = np.abs(hole - hole.mean(axis=-1, keepdims=True)).mean()
    sat_skin = np.abs(skin - skin.mean()).mean()
    assert sat_hole < sat_skin                              # visibly desaturated


def test_equalize_exposure_removes_gain_step():
    from ai3dskin.texturing.splat import equalize_exposure, fuse_median

    S = 32
    w = np.ones((S, S))
    base = np.full((S, S, 3), 120.0)
    dim = base * 0.7                                        # same content, darker
    pairs = equalize_exposure([(base * w[..., None], w), (dim * w[..., None], w)])
    fused, _ = fuse_median(pairs)
    assert np.abs(fused - 120.0).max() < 2.0                # step gone

    fused_raw, _ = fuse_median([(base * w[..., None], w), (dim * w[..., None], w)])
    assert np.abs(fused_raw - 120.0).max() > 15.0           # without it, visible


def test_chromophore_separation_orders_correctly():
    from ai3dskin.texturing.chroma import apply_lut, chromophore_maps

    S = 48
    covered = np.ones((S, S), bool)
    base = np.array([200, 170, 150], float)                 # neutral skin
    atlas = np.tile(base, (S, S, 1))
    atlas[8:16, 8:16] = base * np.array([0.75, 0.72, 0.62]) # melanin-ish patch
    atlas[30:38, 30:38] = base * np.array([0.95, 0.60, 0.80])  # hemoglobin-ish
    brown, red = chromophore_maps(atlas.astype(np.uint8), covered)

    mel_patch, hem_patch = (slice(8, 16), slice(8, 16)), (slice(30, 38), slice(30, 38))
    assert brown[mel_patch].mean() > brown[hem_patch].mean()
    assert red[hem_patch].mean() > red[mel_patch].mean()
    assert brown.max() <= 1.0 and red.min() >= 0.0

    img = apply_lut(red, covered, "red")
    assert img.dtype == np.uint8 and img.shape == (S, S, 3)


def test_material_maps():
    cv2 = pytest.importorskip("cv2")
    from ai3dskin.texturing.material import detail_normal_map, specular_map

    S = 64
    covered = np.ones((S, S), bool)
    cpl = np.full((S, S, 3), 120, np.uint8)
    ppl = cpl.copy()
    ppl[20:30, 20:30] = 220                                 # a specular glint
    spec = specular_map(ppl, cpl, covered)
    assert spec[24, 24] > 0.9 and spec[5, 5] < 0.05

    nrm = detail_normal_map(ppl, covered)
    assert nrm.shape == (S, S, 3) and nrm.dtype == np.uint8
    flat = nrm[5, 5].astype(float)
    assert abs(flat[0] - 128) < 3 and flat[2] > 200         # flat area ≈ +Z


def test_write_atlas_and_posters(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from ai3dskin.texturing.encode import render_posters, write_atlas

    atlas = np.random.default_rng(1).integers(0, 255, (128, 128, 3), np.uint8)
    paths = write_atlas(atlas, tmp_path / "atlas_rgb")
    assert Path(paths["full"]).exists() and Path(paths["preview"]).exists()

    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2]])
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
    posters = render_posters(V, F, uv, atlas, tmp_path / "posters", views=((10, 5),))
    assert len(posters) == 1 and posters[0].exists()


# ── metric scale (fixture calibration) ───────────────────────────────────────

def _paste_fixtures(canvas, data_dir, bracket_y, cup_y):
    import cv2
    import json as _json

    cfg = _json.loads((data_dir / "fixture_scale.json").read_text())
    b = cv2.imread(str(data_dir / cfg["bracket"]["template"]))
    c = cv2.imread(str(data_dir / cfg["cup"]["template"]))
    by = bracket_y - cfg["bracket"]["anchor_row_in_patch"]
    cy = cup_y - cfg["cup"]["anchor_row_in_patch"]
    canvas[by:by + b.shape[0], 100:100 + b.shape[1]] = b
    canvas[cy:cy + c.shape[0], 100:100 + c.shape[1]] = c
    return cfg


def _synthetic_fixture_dir(tmp_path):
    """Two synthetic fixture templates + a calibration JSON. The release ships
    no template crops (they would come from a real capture), so the matcher is
    tested on structured noise with the same geometry contract."""
    import cv2
    import json as _json

    from ai3dskin.texturing.scale import DATA_DIR

    d = tmp_path / "fixtures"
    d.mkdir()
    rng = np.random.default_rng(11)
    for name, shape in (("bracket", (230, 390)), ("cup", (220, 550))):
        tpl = cv2.GaussianBlur(rng.integers(0, 255, (*shape, 3), np.uint8), (0, 0), 3)
        tpl = cv2.normalize(tpl, None, 0, 255, cv2.NORM_MINMAX)
        cv2.imwrite(str(d / f"synthetic_{name}.png"), tpl)
    cfg = _json.loads((DATA_DIR / "fixture_scale.json").read_text())
    cfg["bracket"]["template"] = "synthetic_bracket.png"
    cfg["cup"]["template"] = "synthetic_cup.png"
    (d / "fixture_scale.json").write_text(_json.dumps(cfg))
    return d


def test_detect_fixtures_recovers_k(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from ai3dskin.texturing.scale import detect_fixtures

    data_dir = _synthetic_fixture_dir(tmp_path)
    rng = np.random.default_rng(3)
    canvas = rng.integers(0, 40, (4024, 900, 3), np.uint8)   # dark dome-ish noise
    cfg = _paste_fixtures(canvas, data_dir, bracket_y=350, cup_y=3750)
    cal = detect_fixtures(canvas, data_dir)
    assert abs(cal.bracket_row - 350) <= 2
    assert abs(cal.cup_row - 3750) <= 2
    expected_k = cfg["separation_mm"] / 3400.0
    assert abs(cal.k_mm_per_px - expected_k) / expected_k < 0.01


def test_detect_fixtures_refuses_without_fixtures(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from ai3dskin.texturing.scale import detect_fixtures

    data_dir = _synthetic_fixture_dir(tmp_path)
    rng = np.random.default_rng(4)
    noise = rng.integers(0, 255, (2000, 800, 3), np.uint8)
    with pytest.raises(RuntimeError, match="match too weak"):
        detect_fixtures(noise, data_dir)


def test_detect_fixtures_names_a_missing_template(tmp_path):
    """No template crops ship with the release: the error must say which file
    is missing so the fallback tier is an explained outcome, not a mystery."""
    pytest.importorskip("cv2")
    import json as _json

    from ai3dskin.texturing.scale import DATA_DIR, detect_fixtures

    (tmp_path / "fixture_scale.json").write_text((DATA_DIR / "fixture_scale.json").read_text())
    cfg = _json.loads((tmp_path / "fixture_scale.json").read_text())
    with pytest.raises(RuntimeError, match=cfg["bracket"]["template"]):
        detect_fixtures(np.zeros((100, 100, 3), np.uint8), tmp_path)


def test_estimate_scale_recovers_known_factor(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from ai3dskin.texturing import scale as scale_lib

    # Bypass template matching — unit under test is the landmark→mesh chain.
    monkeypatch.setattr(scale_lib, "detect_fixtures",
                        lambda img, data_dir=None: scale_lib.FixtureCalibration(
                            k_mm_per_px=0.05, bracket_row=350, cup_row=3750,
                            bracket_score=0.9, cup_score=0.9))

    s = 512
    xs, ys = np.meshgrid(np.arange(s), np.arange(s))
    uvf = np.stack([xs / (s - 1), 1 - ys / (s - 1)], -1).astype(np.float32)

    # mesh whose vertex at uv (u,v) sits at (u,v,0)*100 units: a pixel pair D px
    # apart → uv dist D/511 → mesh dist 100·D/511 → factor = (D·0.05)/(100·D/511)
    n = 64
    gu, gv = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    vertex_uvs = np.stack([gu.ravel(), gv.ravel()], 1)
    V = np.concatenate([vertex_uvs * 100, np.zeros((n * n, 1))], 1)

    landmarks = np.array([[100, 250], [400, 250], [250, 250],
                          [150, 400], [350, 400]], float)
    block = scale_lib.estimate_scale(
        front_bgr=np.zeros((s, s, 3), np.uint8),
        landmarks_px=landmarks, uv_field_512=uvf,
        crop_origin=(0, 0, s), V=V, vertex_uvs=vertex_uvs)
    expected = 0.05 * 511 / 100
    assert abs(block["factor_mm_per_unit"] - expected) / expected < 0.05
    assert block["kind"] == "metric-approx"
    assert block["mad_pct"] <= 8.0



# ── nominal-IPD fallback: a scan whose fixtures cannot be matched ───────────
#
# Before this, a failed template match meant `kind: "relative"` and NO
# millimetres anywhere — every length, depth and lesion size unitless. The
# device's fixtures are the better anchor and stay the first choice, but a
# population-mean face beats refusing to answer: the numbers are indicative
# guidance for a doctor, and "2 mm ±15%" is more use than "0.013 relative".


def test_landmark_fallback_recovers_k_from_interpupillary_distance():
    from ai3dskin.texturing.scale import NOMINAL_IPD_MM, calibrate_from_landmarks

    # eyes 300 px apart -> 63 mm / 300 px
    pts = np.array([[100, 250], [400, 250], [250, 300], [150, 400], [350, 400]], float)
    cal = calibrate_from_landmarks(pts)
    assert abs(cal.k_mm_per_px - NOMINAL_IPD_MM / 300.0) < 1e-9
    # No fixtures were matched: the rows must be NaN, never a 0 that a plot
    # would happily plant at the top edge of the photo.
    assert np.isnan(cal.bracket_row) and np.isnan(cal.cup_row)
    assert cal.bracket_score == 0.0 and cal.cup_score == 0.0


def test_landmark_fallback_refuses_a_degenerate_ipd():
    from ai3dskin.texturing.scale import calibrate_from_landmarks

    same = np.array([[200, 250], [200, 250], [250, 300], [150, 400], [350, 400]], float)
    with pytest.raises(RuntimeError, match="degenerate"):
        calibrate_from_landmarks(same)


def _scale_fixture_inputs():
    s = 512
    xs, ys = np.meshgrid(np.arange(s), np.arange(s))
    uvf = np.stack([xs / (s - 1), 1 - ys / (s - 1)], -1).astype(np.float32)
    n = 64
    gu, gv = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    vertex_uvs = np.stack([gu.ravel(), gv.ravel()], 1)
    V = np.concatenate([vertex_uvs * 100, np.zeros((n * n, 1))], 1)
    landmarks = np.array([[100, 250], [400, 250], [250, 250],
                          [150, 400], [350, 400]], float)
    return s, uvf, V, vertex_uvs, landmarks


def test_unmatched_fixtures_fall_back_to_a_nominal_face_not_to_no_scale(monkeypatch):
    """THE point of the fallback: a scan the template matcher cannot read
    still yields millimetres, clearly labelled as the weaker tier."""
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from ai3dskin.texturing import scale as scale_lib

    def _no_fixtures(img, data_dir=None):
        raise RuntimeError("match too weak")
    monkeypatch.setattr(scale_lib, "detect_fixtures", _no_fixtures)

    s, uvf, V, vertex_uvs, landmarks = _scale_fixture_inputs()
    block = scale_lib.estimate_scale(
        front_bgr=np.zeros((s, s, 3), np.uint8),
        landmarks_px=landmarks, uv_field_512=uvf,
        crop_origin=(0, 0, s), V=V, vertex_uvs=vertex_uvs)

    # Millimetres are produced, and `kind` still admits them — that gate is
    # what every client uses to decide whether mm may be shown at all.
    assert block["kind"] == "metric-approx"
    assert block["factor_mm_per_unit"] > 0

    # But the tier is stated, and the error bar travels WITH the number.
    assert block["scale_source"] == "nominal_ipd"
    assert block["method"] == "nominal-ipd"
    assert "±15%" in block["accuracy_class"]
    assert "population-mean" in block["accuracy_class"]

    # No fixture evidence is fabricated for a match that never happened.
    assert block["fixture_rows_px"] is None
    assert block["fixture_match_scores"] is None

    # The whole block must survive the JSON round trip it takes to the client —
    # a NaN row would serialise to invalid JSON and take the summary with it.
    import json
    json.loads(json.dumps(block))


def test_the_fixture_tier_is_still_preferred_and_still_labelled(monkeypatch):
    """The fallback must not quietly become the normal path."""
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from ai3dskin.texturing import scale as scale_lib

    monkeypatch.setattr(scale_lib, "detect_fixtures",
                        lambda img, data_dir=None: scale_lib.FixtureCalibration(
                            k_mm_per_px=0.05, bracket_row=350, cup_row=3750,
                            bracket_score=0.9, cup_score=0.9))
    s, uvf, V, vertex_uvs, landmarks = _scale_fixture_inputs()
    block = scale_lib.estimate_scale(
        front_bgr=np.zeros((s, s, 3), np.uint8),
        landmarks_px=landmarks, uv_field_512=uvf,
        crop_origin=(0, 0, s), V=V, vertex_uvs=vertex_uvs)

    assert block["scale_source"] == "fixture"
    assert block["method"] == "fixture-calibrated"
    assert "±5-7%" in block["accuracy_class"]
    assert block["fixture_rows_px"] == [350, 3750]


def test_landmark_disagreement_still_refuses_on_BOTH_tiers(monkeypatch):
    """The MAD gate tests whether the pairs agree with each other, which is
    independent of where K came from — a broken UV correspondence must not be
    rescued by the fallback."""
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from ai3dskin.texturing import scale as scale_lib

    def _no_fixtures(img, data_dir=None):
        raise RuntimeError("match too weak")
    monkeypatch.setattr(scale_lib, "detect_fixtures", _no_fixtures)

    s, uvf, V, vertex_uvs, landmarks = _scale_fixture_inputs()
    # A UV field that is nonlinear in x makes the pairs disagree wildly.
    xs, ys = np.meshgrid(np.arange(s), np.arange(s))
    warped = np.stack([(xs / (s - 1)) ** 3, 1 - ys / (s - 1)], -1).astype(np.float32)
    with pytest.raises(RuntimeError, match="disagree|usable landmark"):
        scale_lib.estimate_scale(
            front_bgr=np.zeros((s, s, 3), np.uint8),
            landmarks_px=landmarks, uv_field_512=warped,
            crop_origin=(0, 0, s), V=V, vertex_uvs=vertex_uvs)


# ── GPU splat backend: torch path must match the numpy reference ─────────────

def test_splat_torch_backend_matches_numpy(monkeypatch):
    torch = pytest.importorskip("torch")  # noqa: F841 — image/CI test; local venv has no torch
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (128, 96, 3), dtype=np.uint8)   # portrait crop path
    uv = rng.random((512, 512, 2), dtype=np.float32) * 0.96 + 0.02
    mask = np.ones((518, 518), np.float32)

    monkeypatch.setenv("SPLAT_BACKEND", "numpy")
    acc_np, w_np = splat.splat_image(img, uv, mask, S=64)
    monkeypatch.setenv("SPLAT_BACKEND", "torch")   # cpu torch → float64 mirror
    acc_t, w_t = splat.splat_image(img, uv, mask, S=64)

    assert np.allclose(w_np, w_t, rtol=1e-9, atol=1e-9)
    assert np.allclose(acc_np, acc_t, rtol=1e-9, atol=1e-6)
    # And the u8 atlases derived from them are IDENTICAL.
    ok = w_np > 1e-3
    a = np.zeros_like(acc_np); a[ok] = acc_np[ok] / w_np[ok, None]
    b = np.zeros_like(acc_t); b[ok] = acc_t[ok] / w_t[ok, None]
    assert np.array_equal(splat.to_u8(a), splat.to_u8(b))


def test_splat_backend_auto_without_cuda_is_numpy(monkeypatch):
    monkeypatch.delenv("SPLAT_BACKEND", raising=False)
    try:
        import torch
        expected = "cuda" if torch.cuda.is_available() else None
    except ImportError:
        expected = None
    assert splat._torch_device() == expected


# ── fuse_median fast path must be value-identical to nanmedian ───────────────

def _reference_fuse(pairs, min_weight=1e-3):
    per = []
    for acc, wsum in pairs:
        a = np.full_like(acc, np.nan)
        ok = wsum > min_weight
        a[ok] = acc[ok] / wsum[ok, None]
        per.append(a)
    stack = np.stack(per)
    with np.errstate(all="ignore"):
        fused = np.nanmedian(stack, axis=0)
    coverage = (~np.isnan(stack[..., 0])).sum(axis=0).astype(np.uint8)
    return np.nan_to_num(fused), coverage


@pytest.mark.parametrize("n_poses", [1, 2, 3])
def test_fuse_median_fast_path_matches_nanmedian(n_poses):
    rng = np.random.default_rng(11 + n_poses)
    pairs = []
    for _ in range(n_poses):
        acc = rng.random((17, 13, 3)) * 255
        wsum = rng.random((17, 13))
        wsum[rng.random((17, 13)) < 0.35] = 0.0   # holes, differing per pose
        pairs.append((acc, wsum))
    fused, cov = splat.fuse_median(pairs)
    ref_fused, ref_cov = _reference_fuse(pairs)
    assert np.array_equal(cov, ref_cov)
    assert np.allclose(fused, ref_fused, rtol=0, atol=1e-12)


def test_fill_uncovered_downscaled_path_covers_and_tones():
    from ai3dskin.texturing.fill import fill_uncovered

    rng = np.random.default_rng(3)
    S = 256
    atlas = rng.integers(60, 200, (S, S, 3), dtype=np.uint8)
    covered = np.zeros((S, S), bool)
    covered[:, : S // 2] = True
    atlas[~covered] = 0                       # the no-data black margin
    out = fill_uncovered(atlas, covered, max_inpaint_side=64)   # forces downscale
    assert np.array_equal(out[covered], atlas[covered])         # data untouched
    filled = out[~covered]
    assert filled.mean() > 20                 # black got filled…
    gray_spread = np.abs(filled.astype(int) - filled.mean(axis=1, keepdims=True))
    assert gray_spread.mean() < 25            # …and reads desaturated


def _wavy_coverage_atlas(S=256, skin=(205, 150, 125)):
    """Skin atlas with a wavy no-data margin — the boundary shape that made
    the staircase visible. A straight axis-aligned edge hides all three of
    the defects fill.py guards against, because it lands exactly on the
    downsample grid."""
    atlas = np.zeros((S, S, 3), np.uint8)
    atlas[:] = skin
    yy, xx = np.mgrid[0:S, 0:S]
    covered = xx < (S // 2 + (12 * np.sin(yy / 9.0)).astype(int))
    atlas[~covered] = 0                       # the no-data black margin
    return atlas, covered


def _max_luma_step(img):
    lum = img.astype(np.float32).mean(axis=2)
    return float(np.abs(np.diff(lum, axis=1)).max())


def test_fill_uncovered_boundary_has_no_cliff_or_dark_fringe():
    """The no-data zone fades in; it does not tear.

    Guards all three causes of the profile-view sawtooth at once — a dark
    fringe from area-averaging black into the inpaint source, a boundary
    snapped to the downsample grid, and a binary tone switch. Any of them
    coming back shows up as a luminance cliff across the boundary.

    The DESATURATION is not under test here and must not be "fixed": the
    filled zone has to keep reading as absent data (see the assertions in
    `test_fill_uncovered_inpaints_and_marks`).
    """
    from ai3dskin.texturing.fill import fill_uncovered

    atlas, covered = _wavy_coverage_atlas()
    out = fill_uncovered(atlas, covered, max_inpaint_side=64)   # forces downscale

    assert np.array_equal(out[covered], atlas[covered])         # data untouched

    lum = out.astype(np.float32).mean(axis=2)
    # No black survives anywhere in the fill: skin luma is 160, the fully
    # toned no-data level ~136. Anything near 0 is the old fringe.
    assert lum[~covered].min() > 100, (
        "dark fringe at the coverage boundary — the atlas downsample is "
        "averaging black no-data texels into the inpaint source again"
    )
    assert _max_luma_step(out) < 15, (
        "luminance cliff across the coverage boundary; on a profile view "
        "this is the sawtooth staircase"
    )


def test_fill_uncovered_feather_is_what_softens_the_boundary():
    """The ramp must be doing the work, not an incidental blur."""
    from ai3dskin.texturing.fill import fill_uncovered

    atlas, covered = _wavy_coverage_atlas()
    hard = fill_uncovered(atlas, covered, max_inpaint_side=64, feather_texels=0)
    soft = fill_uncovered(atlas, covered, max_inpaint_side=64, feather_texels=24)
    assert _max_luma_step(soft) < _max_luma_step(hard) / 3

    # …and the interior of a wide hole still reaches full no-data tone, so
    # feathering cannot be used to quietly make absent data look measured.
    deep = soft.astype(np.float32)[128, -1]
    gray = deep.mean()
    assert np.abs(deep - gray).mean() < np.abs(np.float32(atlas[128, 0]) - 160.0).mean() / 2


def test_fill_uncovered_feather_scales_with_atlas_size():
    """A fixed texel count would be invisible at 4096² and a smear at 512²."""
    from ai3dskin.texturing.fill import FEATHER_TEXELS_AT_4K, fill_uncovered

    assert FEATHER_TEXELS_AT_4K > 0
    atlas, covered = _wavy_coverage_atlas()
    default = fill_uncovered(atlas, covered, max_inpaint_side=64)
    hard = fill_uncovered(atlas, covered, max_inpaint_side=64, feather_texels=0)
    assert not np.array_equal(default, hard), (
        "the default feather resolved to 0 texels — FEATHER_TEXELS_AT_4K is "
        "scaled by atlas size and must stay at least 1"
    )


def test_fit_mapping_quadratic_beats_affine_on_curved_field():
    from ai3dskin.texturing import eyedecal

    rng = np.random.default_rng(21)
    src = rng.random((4000, 2)) * 4096
    x, y = src[:, 0] / 4096, src[:, 1] / 4096
    dst = np.stack([3000 * x + 400 * x * x + 90 * y * y,
                    3000 * y - 250 * x * y + 60 * x * x], axis=1)
    predict, med, used, model = eyedecal.fit_mapping(src, dst, 4096.0)
    assert model == "quadratic"
    assert med < 1e-6
    probe = np.array([[2048.0, 2048.0]])
    x0, y0 = 0.5, 0.5
    expect = np.array([3000 * x0 + 400 * x0 * x0 + 90 * y0 * y0,
                       3000 * y0 - 250 * x0 * y0 + 60 * x0 * x0])
    assert np.allclose(predict(probe)[0], expect, atol=1e-6)


def test_fuse_front_primary_prefers_front_and_fills_sides():
    S = 32
    front_acc = np.full((S, S, 3), 200.0)
    front_w = np.zeros((S, S)); front_w[:, : S // 2] = 1.0   # front sees left half
    side_acc = np.full((S, S, 3), 100.0)
    side_w = np.ones((S, S))                                  # side sees all
    fused, cov = splat.fuse_front_primary(
        [(front_acc * front_w[..., None], front_w), (side_acc, side_w)],
        front_idx=0, feather_px=4)
    assert fused[16, 2, 0] == 200.0          # deep in front coverage → front
    assert fused[16, -2, 0] == 100.0         # outside front → side fill
    mid = fused[16, S // 2 - 5, 0]           # inside the eroded front boundary
    assert 100.0 < mid < 200.0               # feather band blends
    assert cov[16, 2] == 2 and cov[16, -2] == 1


def test_fuse_front_primary_front_only_texels_stay_front():
    S = 16
    front_w = np.ones((S, S))
    fused, cov = splat.fuse_front_primary(
        [(np.full((S, S, 3), 180.0), front_w),
         (np.zeros((S, S, 3)), np.zeros((S, S)))], front_idx=0, feather_px=4)
    assert np.all(fused == 180.0)            # no fill data → front everywhere
    assert np.all(cov == 1)


def test_fuse_front_primary_closes_interior_pinholes_from_front():
    S = 32
    front_w = np.ones((S, S)); front_w[10, 10] = 0.0        # one pinhole
    front_acc = np.full((S, S, 3), 200.0) * front_w[..., None]
    side = (np.full((S, S, 3), 90.0), np.ones((S, S)))      # much brighter/darker side
    fused, _ = splat.fuse_front_primary(
        [(front_acc, front_w), side], front_idx=0, feather_px=4)
    # The pinhole must take the front's neighbourhood (≈200), NOT the side (90).
    assert abs(fused[10, 10, 0] - 200.0) < 1.0


# ── mesh-input staging: the pose has to survive a flat destination ───────────


def test_stage_numbered_keeps_every_pose_distinct(tmp_path):
    """Three angle folders share one basename, so copying by name loses two.

    The texture stage re-parses each reconstructed view's name to recover its
    pose, so the staged copies must not merely be distinct — they must
    round-trip through `parse_name` to the pose they came from.
    """
    from ai3dskin.ingest import stage_numbered

    src = _make_angle_export(tmp_path / "export")
    staged = stage_numbered(src, tmp_path / "work")

    # MESH_INPUT_MODES is RGB only → one image per pose, three poses.
    assert staged.views == 3
    files = sorted(p.name for p in staged.images_dir.iterdir())
    assert len(files) == 3, f"copies collided: {files}"

    poses = sorted(channelmap.parse_name(p).pose for p in staged.images_dir.iterdir())
    assert poses == [0, 1, 2]


def test_stage_numbered_does_not_double_suffix_a_flat_export(tmp_path):
    """A device export already names its poses; re-suffixing would give
    `01_x (1) (1).png`."""
    from ai3dskin.ingest import stage_numbered

    src = tmp_path / "export"
    src.mkdir()
    for n in ("01_natural_RGB.png", "01_natural_RGB (1).png", "01_natural_RGB (2).png"):
        (src / n).write_bytes(b"x")

    staged = stage_numbered(src, tmp_path / "work")
    assert staged.views == 3
    assert sorted(p.name for p in staged.images_dir.iterdir()) == [
        "01_natural_RGB (1).png", "01_natural_RGB (2).png", "01_natural_RGB.png",
    ]
