# SPDX-License-Identifier: Apache-2.0
"""analysis.acne — the `acne` concern.

Every fixture here is synthetic with a KNOWN ground truth (a drawn erythema
blob of known hemoglobin signal, a mesh bump/dip of known height, a V-channel
plug of known brightness delta) — never a bare "returns a dict" check. No
network, no GPU, no mediapipe.

Testing strategy mirrors `test_wrinkles.py`'s own documented two-level split
(that file's module docstring): the deterministic decision chain
(`_classify`, `bump_elevation_at_points`, `candidate_elevation`,
`centre_relative_brightness`) is tested directly against exact, hand-picked
feature values / known synthetic-mesh ground truth — this is where "correct
subtype, recovered elevation within tolerance" is proven tightly. The full
`compute_acne` pipeline (image + mesh in, lesions out) is tested for the
weaker, honestly-scoped claim a statistical front end can promise
pre-calibration: it does not crash, and a known drawn lesion is FINDABLE
with roughly correct zone/subtype — plus the THREE non-negotiable honesty
assertions the acne method calls out explicitly:
  * a FLAT erythematous blob is `macule`, never `papule`;
  * a non-metric scan with no reliable relative residual is `unknown`, never
    guessed;
  * porphyrin corroboration raises confidence WITHOUT changing the subtype.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.analysis import acne as A  # noqa: E402
from ai3dskin.analysis import lesions as L  # noqa: E402
from ai3dskin.texturing.zones import MINI_FACE, rasterize_zone  # noqa: E402

# ---------------------------------------------------------------------
# shared synthetic helpers
# ---------------------------------------------------------------------


def _full_mask(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=bool)


def _zone_masks(h: int, w: int) -> dict[str, np.ndarray]:
    """Real zone geometry (`texturing.zones.MINI_FACE`), rasterised to an
    HxW atlas grid — same reuse `test_wrinkles.py::_zone_masks` already
    establishes, so zone assignment is tested against the SAME polygons
    the rest of the pipeline uses, not a hand-rolled parallel layout."""
    out = {}
    for zid, poly in MINI_FACE.items():
        px = poly.copy()
        px[:, 0] *= (w - 1)
        px[:, 1] *= (h - 1)
        out[zid] = rasterize_zone(px, (h, w))
    return out


def _zone_center_px(zone_id: str, h: int, w: int) -> tuple[int, int]:
    poly = MINI_FACE[zone_id]
    cx = float(poly[:, 0].mean()) * (w - 1)
    cy = float(poly[:, 1].mean()) * (h - 1)
    return int(round(cx)), int(round(cy))


def _skin_bg(h: int, w: int) -> np.ndarray:
    bg = np.zeros((h, w, 3), dtype=np.float64)
    bg[..., 0], bg[..., 1], bg[..., 2] = 200.0, 150.0, 140.0
    return bg


def _add_erythema_patch(atlas: np.ndarray, cx: int, cy: int, radius_px: int) -> np.ndarray:
    """Reduces G (hemoglobin absorbs green strongly relative to red/blue —
    `texturing.chroma`'s own docstring) at a disc — verified empirically to
    drive `hemoglobin_map` from ~0 (background) to ~1 (patch) at these exact
    values (see test_hemoglobin_map_separates_patch_from_background)."""
    out = atlas.copy()
    cv2.circle(out, (cx, cy), radius_px, (200.0, 90.0, 130.0), thickness=-1, lineType=cv2.LINE_8)
    return out


def _add_v_disc(atlas: np.ndarray, cx: int, cy: int, radius_px: int, v_u8: int) -> np.ndarray:
    """A disc at a fixed V (all channels equal -> V = v_u8/255 exactly),
    for comedone-pass (dark plug) fixtures — deliberately does NOT touch
    hemoglobin balance (equal RGB -> zero G-vs-R/B imbalance)."""
    out = atlas.copy()
    cv2.circle(out, (cx, cy), radius_px, (float(v_u8),) * 3, thickness=-1, lineType=cv2.LINE_8)
    return out


def _grid_mesh(nx: int = 80, ny: int = 80, size: float = 20.0,
                bump_height: float = 0.3, bump_u: float = 0.5, bump_v: float = 0.5,
                bump_sigma: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A flat grid mesh with a Gaussian bump (papule, `bump_height > 0`) or
    dip (a valley, `bump_height < 0` — used only to prove elevation never
    goes negative for a recessed point) — the mirror image of
    `test_wrinkles.py::_grid_mesh`'s own carved groove, sign-flipped:
    positive height RAISES the surface here, since this module measures
    elevation, not depth.

    `vertex_uv` follows the EXACT (u=col_frac, v=1-row_frac) convention
    `analysis.acne._rc_to_uv` uses, so a bump placed at (bump_u, bump_v)
    lands at that precise UV location — needed so a synthetic mesh can be
    aligned with a synthetic 2-D atlas image's own lesion placement in the
    end-to-end `compute_acne` tests below (verified empirically — see
    calibration notes inline on the tests that depend on exact alignment).
    """
    row_frac = np.linspace(0.0, 1.0, ny)
    col_frac = np.linspace(0.0, 1.0, nx)
    cf, rf = np.meshgrid(col_frac, row_frac, indexing="xy")
    xx, yy = cf * size, rf * size
    bump_col, bump_row = bump_u * size, (1.0 - bump_v) * size
    d2 = (xx - bump_col) ** 2 + (yy - bump_row) ** 2
    zz = bump_height * np.exp(-d2 / (2 * bump_sigma ** 2))
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00, v10 = j * nx + i, j * nx + i + 1
            v01, v11 = (j + 1) * nx + i, (j + 1) * nx + i + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    faces = np.asarray(faces, dtype=np.int64)
    vertex_uv = np.stack([cf.ravel(), 1.0 - rf.ravel()], axis=1)
    return verts, faces, vertex_uv


# Calibrated mesh scales (see the module's own build-time exploration —
# these are not guessed, they are the exact parameters that produced known,
# comfortably-inside-band elevation readings under `candidate_elevation`
# with `smooth_radius=6.0, exclude_radius=1.5`, this module's own defaults).
PAPULE_BUMP = dict(bump_height=1.5, bump_sigma=0.7)      # -> elevation_mm ~= 1.44 (0.5-3mm band)
NODULE_BUMP = dict(bump_height=6.0, bump_sigma=1.8)      # -> elevation_mm ~= 3.54 (> 3mm)
COMEDONE_CLOSED_BUMP = dict(bump_height=0.5, bump_sigma=0.3)   # -> elevation_mm ~= 0.42 (0.2-0.8mm)
SMOOTH_R, EXCLUDE_R = 6.0, 1.5


def _lesion(kind: str, zone: str, uv: tuple[float, float], *, subtype: str | None = None,
            area: float = 4.0, diameter: float = 2.0, intensity: float = 0.6,
            confidence: float = 0.8, elevation: float | None = None) -> L.Lesion:
    return L.Lesion(id=L.lesion_id(kind, zone, uv), kind=kind, subtype=subtype, zone=zone,
                     centroid_uv=uv, area=area, diameter=diameter, elevation=elevation,
                     intensity=intensity, confidence=confidence)


# =====================================================================
# value_channel / hemoglobin_map
# =====================================================================


def test_value_channel_is_max_channel_over_255():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[0, 0] = (10, 200, 50)
    v = A.value_channel(img)
    assert v[0, 0] == pytest.approx(200 / 255.0)


def test_value_channel_handles_grayscale_input():
    gray = np.array([[0, 255], [128, 64]], dtype=np.uint8)
    v = A.value_channel(gray)
    assert v[0, 1] == pytest.approx(1.0)
    assert v[0, 0] == pytest.approx(0.0)


def test_hemoglobin_map_separates_patch_from_background():
    h, w = 200, 200
    atlas = _add_erythema_patch(_skin_bg(h, w), 100, 100, 15)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    hemo = A.hemoglobin_map(atlas_u8, _full_mask(h, w))
    assert hemo[100, 100] > 0.8
    assert hemo[20, 20] < 0.2


# =====================================================================
# centre_relative_brightness (self-relative — bias-safety)
# =====================================================================


def test_centre_relative_brightness_bright_plug_is_positive():
    v = np.full((200, 200), 0.5, dtype=np.float64)
    cv2.circle(v, (100, 100), 8, 0.9, thickness=-1)
    delta = A.centre_relative_brightness(v, 100, 100, diameter_px=16)
    assert delta >= A.CENTRE_BRIGHT_DELTA_MIN


def test_centre_relative_brightness_dark_plug_is_negative():
    v = np.full((200, 200), 0.5, dtype=np.float64)
    cv2.circle(v, (100, 100), 8, 0.1, thickness=-1)
    delta = A.centre_relative_brightness(v, 100, 100, diameter_px=16)
    assert delta <= A.CENTRE_DARK_DELTA_MAX


def test_centre_relative_brightness_flat_field_is_near_zero():
    v = np.full((200, 200), 0.5, dtype=np.float64)
    delta = A.centre_relative_brightness(v, 100, 100, diameter_px=16)
    assert delta == pytest.approx(0.0, abs=1e-9)


def test_centre_relative_brightness_is_self_relative_not_absolute():
    """The SAME dark-plug-vs-surround contrast, on a globally DARKER face
    (deeper skin tone / different lighting), must read the SAME delta —
    this is the bias-safety property (module docstring): never an absolute
    V threshold."""
    v_light = np.full((200, 200), 0.7, dtype=np.float64)
    cv2.circle(v_light, (100, 100), 8, 0.45, thickness=-1)   # -0.25 contrast
    v_dark = np.full((200, 200), 0.3, dtype=np.float64)      # globally much darker face
    cv2.circle(v_dark, (100, 100), 8, 0.05, thickness=-1)    # same -0.25 contrast, no clipping needed
    d_light = A.centre_relative_brightness(v_light, 100, 100, diameter_px=16)
    d_dark = A.centre_relative_brightness(v_dark, 100, 100, diameter_px=16)
    assert d_light == pytest.approx(d_dark, abs=0.02)


# =====================================================================
# bump_elevation_at_points — MESH GEOMETRY, never shading
# =====================================================================


def test_bump_elevation_signature_has_no_image_or_intensity_argument():
    """Structural proof (mirrors test_wrinkles.py's identical check for
    valley_depth_at_points): this primitive CANNOT derive elevation from
    shading even by accident — no pixel/intensity argument exists."""
    import inspect
    params = set(inspect.signature(A.bump_elevation_at_points).parameters)
    for forbidden in ("image", "img", "gray", "intensity", "atlas", "photo", "rgb"):
        assert forbidden not in params


def test_bump_elevation_recovers_a_known_bump():
    verts, faces, vertex_uv = _grid_mesh(bump_height=0.3, bump_sigma=0.6)
    line_uv = np.stack([np.full(15, 0.5), np.linspace(0.2, 0.8, 15)], axis=1)
    idx = A._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]
    true_elev = float(verts[idx, 2].mean())   # the mesh's OWN true height there

    elevs = A.bump_elevation_at_points(verts, faces, query_points, query_points,
                                        smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R)
    assert not np.isnan(elevs).any()
    assert float(np.mean(elevs)) == pytest.approx(true_elev, rel=0.15)


def test_bump_elevation_is_near_zero_away_from_the_bump():
    verts, faces, vertex_uv = _grid_mesh()   # default bump at u=0.5
    away_uv = np.stack([np.full(10, 0.05), np.linspace(0.2, 0.8, 10)], axis=1)
    idx = A._nearest_vertices_by_uv(away_uv, vertex_uv)
    query_points = verts[idx]
    elevs = A.bump_elevation_at_points(verts, faces, query_points, query_points,
                                        smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R)
    assert np.nanmax(elevs) < 0.01


def test_bump_elevation_never_negative_for_a_valley():
    """A point RECESSED below its surroundings (a valley, not a bump) clips
    to 0 — same 'ridges only' posture the wrinkle depth primitive takes for
    the opposite half of this exact quantity."""
    verts, faces, vertex_uv = _grid_mesh(bump_height=-0.3)   # inverted: a dip
    line_uv = np.stack([np.full(10, 0.5), np.linspace(0.3, 0.7, 10)], axis=1)
    idx = A._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]
    elevs = A.bump_elevation_at_points(verts, faces, query_points, query_points,
                                        smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R)
    assert (elevs[~np.isnan(elevs)] >= 0.0).all()


def test_bump_elevation_exclusion_matters():
    """Without properly excluding the bump's OWN points from its local
    reference-plane fit, the fit is dragged UP toward the bump itself,
    UNDERESTIMATING true elevation — the exact 3-D mirror of
    test_wrinkles.py's identical exclusion-radius test."""
    verts, faces, vertex_uv = _grid_mesh(bump_height=0.3, bump_sigma=0.6)
    line_uv = np.stack([np.full(15, 0.5), np.linspace(0.2, 0.8, 15)], axis=1)
    idx = A._nearest_vertices_by_uv(line_uv, vertex_uv)
    query_points = verts[idx]

    proper = A.bump_elevation_at_points(verts, faces, query_points, query_points,
                                         smooth_radius=SMOOTH_R, exclude_radius=2.0)
    under_excluded = A.bump_elevation_at_points(verts, faces, query_points, query_points,
                                                 smooth_radius=SMOOTH_R, exclude_radius=0.01)
    assert np.nanmean(under_excluded) < np.nanmean(proper)


def test_bump_elevation_nan_when_too_few_neighbors():
    verts, faces, vertex_uv = _grid_mesh(nx=6, ny=6, size=6.0)   # sparse mesh
    query_points = verts[:1]
    elevs = A.bump_elevation_at_points(
        verts, faces, query_points, query_points,
        smooth_radius=0.01,   # far smaller than the grid spacing -> no neighbours survive
        exclude_radius=0.0, min_neighbors=6,
    )
    assert np.isnan(elevs[0])


# =====================================================================
# candidate_elevation — per-lesion aggregate, metric vs. relative
# =====================================================================


def test_candidate_elevation_metric_papule_scale():
    verts, faces, vertex_uv = _grid_mesh(size=20, **PAPULE_BUMP)
    ce = A.candidate_elevation((0.5, 0.5), 0.01, verts, faces, vertex_uv,
                                smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                factor_mm_per_unit=1.0)
    assert ce.reliable
    assert 0.5 < ce.elevation_mm <= 3.0   # papule/pustule band


def test_candidate_elevation_metric_nodule_scale():
    verts, faces, vertex_uv = _grid_mesh(size=20, **NODULE_BUMP)
    ce = A.candidate_elevation((0.5, 0.5), 0.02, verts, faces, vertex_uv,
                                smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                factor_mm_per_unit=1.0)
    assert ce.reliable
    assert ce.elevation_mm > A.NODULE_MIN_ELEVATION_MM


def test_candidate_elevation_metric_comedone_closed_scale():
    verts, faces, vertex_uv = _grid_mesh(size=20, **COMEDONE_CLOSED_BUMP)
    ce = A.candidate_elevation((0.5, 0.5), 0.005, verts, faces, vertex_uv,
                                smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                factor_mm_per_unit=1.0)
    assert ce.reliable
    assert A.COMEDONE_CLOSED_MIN_ELEVATION_MM <= ce.elevation_mm <= A.COMEDONE_CLOSED_MAX_ELEVATION_MM


def test_candidate_elevation_flat_mesh_reads_near_zero():
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_height=0.0)
    ce = A.candidate_elevation((0.5, 0.5), 0.01, verts, faces, vertex_uv,
                                smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                factor_mm_per_unit=1.0)
    assert ce.reliable
    assert ce.elevation_mm <= A.NEAR_ZERO_ELEVATION_MM


def test_candidate_elevation_none_mm_when_not_metric():
    """`factor_mm_per_unit=None` -> `elevation_mm` stays None even though
    the relative signal was measured just fine — Lesion.elevation's own
    mm-or-None contract (module docstring's 'Elevation' section)."""
    verts, faces, vertex_uv = _grid_mesh(size=20, **PAPULE_BUMP)
    ce = A.candidate_elevation((0.5, 0.5), 0.01, verts, faces, vertex_uv,
                                smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                factor_mm_per_unit=None)
    assert ce.reliable
    assert ce.elevation_mm is None
    assert ce.elevation_relative is not None and ce.elevation_relative > 0


def test_candidate_elevation_relative_aspect_ratio_separates_flat_from_raised():
    """The dimensionless flat/raised test (module docstring's 'Non-metric
    honesty' section): a raised candidate's ratio clears
    FLAT_ASPECT_FRACTION by a wide margin; a flat one reads exactly 0."""
    verts_p, faces_p, vuv_p = _grid_mesh(size=20, **PAPULE_BUMP)
    ce_p = A.candidate_elevation((0.5, 0.5), 0.01, verts_p, faces_p, vuv_p,
                                  smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                  factor_mm_per_unit=None)
    verts_f, faces_f, vuv_f = _grid_mesh(size=20, bump_height=0.0)
    ce_f = A.candidate_elevation((0.5, 0.5), 0.01, verts_f, faces_f, vuv_f,
                                  smooth_radius=SMOOTH_R, exclude_radius=EXCLUDE_R,
                                  factor_mm_per_unit=None)
    assert ce_p.elevation_relative > A.FLAT_ASPECT_FRACTION * ce_p.ring_span
    assert ce_f.elevation_relative <= A.FLAT_ASPECT_FRACTION * ce_f.ring_span


def test_candidate_elevation_unreliable_on_a_sparse_mesh():
    verts, faces, vertex_uv = _grid_mesh(nx=6, ny=6, size=6.0, bump_height=0.3, bump_sigma=0.6)
    ce = A.candidate_elevation((0.5, 0.5), 0.02, verts, faces, vertex_uv,
                                smooth_radius=0.01, exclude_radius=0.0,
                                factor_mm_per_unit=1.0, min_reliable_samples=3)
    assert ce.reliable is False
    assert (ce.elevation_mm, ce.elevation_relative, ce.ring_span) == (None, None, None)


# =====================================================================
# _classify — the deterministic decision chain, step 4's subtype table
# =====================================================================


@pytest.mark.parametrize("elevation_mm,centre_delta,expected", [
    (1.5, 0.0, A.SUBTYPE_PAPULE),
    (1.5, 0.3, A.SUBTYPE_PUSTULE),        # bright centre flips papule -> pustule
    (0.5, 0.0, A.SUBTYPE_PAPULE),         # lower edge of the papule/pustule band
    (3.0, 0.0, A.SUBTYPE_PAPULE),         # AT the nodule boundary, still papule/pustule
    (3.01, 0.0, A.SUBTYPE_NODULE),        # just past it -> nodule
    (8.0, 0.0, A.SUBTYPE_NODULE),
])
def test_classify_erythema_metric_branch(elevation_mm, centre_delta, expected):
    got = A._classify(source="erythema", elevation_state="metric", elevation_mm=elevation_mm,
                       elevation_relative=elevation_mm, ring_span=None, centre_delta=centre_delta)
    assert got == expected


def test_classify_flat_erythematous_blob_is_macule_never_papule():
    """THE non-negotiable assertion: flat + erythema-positive
    is `macule` (post), and must NEVER be `papule` (active) — flat-vs-raised
    is exactly what geometry gives us that a photograph cannot."""
    got = A._classify(source="erythema", elevation_state="metric", elevation_mm=0.0,
                       elevation_relative=0.0, ring_span=None, centre_delta=0.0)
    assert got == A.SUBTYPE_MACULE
    assert got != A.SUBTYPE_PAPULE

    # also true right up to (and including) the documented flatness cutoff
    got_edge = A._classify(source="erythema", elevation_state="metric",
                            elevation_mm=A.NEAR_ZERO_ELEVATION_MM,
                            elevation_relative=A.NEAR_ZERO_ELEVATION_MM,
                            ring_span=None, centre_delta=0.4)   # even with a bright centre
    assert got_edge == A.SUBTYPE_MACULE


def test_classify_comedone_open_needs_dark_centre_and_near_zero_elevation():
    got = A._classify(source="comedone", elevation_state="metric", elevation_mm=0.05,
                       elevation_relative=0.05, ring_span=None, centre_delta=-0.3)
    assert got == A.SUBTYPE_COMEDONE_OPEN


def test_classify_comedone_closed_needs_pale_centre_and_small_positive_elevation():
    got = A._classify(source="comedone", elevation_state="metric", elevation_mm=0.42,
                       elevation_relative=0.42, ring_span=None, centre_delta=0.0)
    assert got == A.SUBTYPE_COMEDONE_CLOSED


def test_classify_comedone_with_contradicting_signal_is_unknown_not_guessed():
    """Dark centre but elevation in the CLOSED band (contradicts both
    comedone profiles at once) -> honestly unclassified, never forced into
    either bucket."""
    got = A._classify(source="comedone", elevation_state="metric", elevation_mm=0.5,
                       elevation_relative=0.5, ring_span=None, centre_delta=-0.3)
    assert got == A.SUBTYPE_UNKNOWN


@pytest.mark.parametrize("source", ["erythema", "comedone"])
def test_classify_unavailable_elevation_is_always_unknown(source):
    """Spec step 10, extended to comedones too (module docstring): never
    fake a class from redness/brightness alone when elevation cannot be
    measured at all — for EVERY source, unconditionally."""
    got = A._classify(source=source, elevation_state="unavailable", elevation_mm=None,
                       elevation_relative=None, ring_span=None, centre_delta=0.9)
    assert got == A.SUBTYPE_UNKNOWN


def test_classify_relative_flat_is_macule_relative_raised_is_papule_or_pustule():
    ring_span = 0.17
    flat = A._classify(source="erythema", elevation_state="relative", elevation_mm=None,
                        elevation_relative=0.001, ring_span=ring_span, centre_delta=0.0)
    raised_neutral = A._classify(source="erythema", elevation_state="relative", elevation_mm=None,
                                  elevation_relative=1.4, ring_span=ring_span, centre_delta=0.0)
    raised_bright = A._classify(source="erythema", elevation_state="relative", elevation_mm=None,
                                 elevation_relative=1.4, ring_span=ring_span, centre_delta=0.3)
    assert flat == A.SUBTYPE_MACULE
    assert raised_neutral == A.SUBTYPE_PAPULE
    assert raised_bright == A.SUBTYPE_PUSTULE


def test_classify_relative_never_emits_nodule():
    """Nodule needs an mm threshold the relative path structurally cannot
    supply — even an enormous relative elevation must not be guessed as
    nodule."""
    got = A._classify(source="erythema", elevation_state="relative", elevation_mm=None,
                       elevation_relative=1000.0, ring_span=0.17, centre_delta=0.0)
    assert got in (A.SUBTYPE_PAPULE, A.SUBTYPE_PUSTULE)
    assert got != A.SUBTYPE_NODULE


def test_classify_relative_comedone_is_always_unknown():
    """Module docstring's deliberate conservative choice: the open(~0mm)
    vs. closed(0.2-0.8mm) gap is too fine to trust a unit-free proxy for."""
    for elevation_relative in (0.0, 0.02, 5.0):
        got = A._classify(source="comedone", elevation_state="relative", elevation_mm=None,
                           elevation_relative=elevation_relative, ring_span=0.17, centre_delta=-0.3)
        assert got == A.SUBTYPE_UNKNOWN


# =====================================================================
# porphyrin corroboration + confidence
# =====================================================================


def test_porphyrin_corroborated_true_when_same_zone_and_within_gate():
    porph = [_lesion("porphyrin", "nose", (0.501, 0.501))]
    assert A._porphyrin_corroborated((0.5, 0.5), "nose", porph, gate_uv=0.01) is True


def test_porphyrin_corroborated_false_when_too_far():
    porph = [_lesion("porphyrin", "nose", (0.9, 0.9))]
    assert A._porphyrin_corroborated((0.5, 0.5), "nose", porph, gate_uv=0.01) is False


def test_porphyrin_corroborated_false_across_zone_boundary_even_if_close():
    porph = [_lesion("porphyrin", "cheek_left", (0.501, 0.501))]
    assert A._porphyrin_corroborated((0.5, 0.5), "cheek_right", porph, gate_uv=0.01) is False


def test_porphyrin_corroborated_false_when_none_supplied():
    assert A._porphyrin_corroborated((0.5, 0.5), "nose", None, gate_uv=0.01) is False
    assert A._porphyrin_corroborated((0.5, 0.5), "nose", [], gate_uv=0.01) is False


def test_confidence_corroboration_boosts_without_a_ceiling_violation():
    cand = A._Candidate(zone="nose", source="erythema",
                         blob=L.Blob(area=4.0, diameter=2.0, circularity=0.8,
                                     centroid=(10.0, 10.0), mean_intensity=0.5,
                                     peak_intensity=0.6, boundary_gradient=0.1),
                         erythema=0.5, units="mm")
    base = A._confidence(cand, A.SUBTYPE_PAPULE, corroborated=False)
    boosted = A._confidence(cand, A.SUBTYPE_PAPULE, corroborated=True)
    assert boosted > base
    assert boosted == pytest.approx(min(1.0, base + A.PORPHYRIN_CONFIDENCE_BOOST), abs=1e-6)
    assert boosted <= 1.0


def test_confidence_unknown_subtype_is_penalized_not_zeroed():
    cand = A._Candidate(zone="nose", source="erythema",
                         blob=L.Blob(area=4.0, diameter=2.0, circularity=0.8,
                                     centroid=(10.0, 10.0), mean_intensity=0.5,
                                     peak_intensity=0.6, boundary_gradient=0.1),
                         erythema=0.5, units="mm")
    known = A._confidence(cand, A.SUBTYPE_PAPULE, corroborated=False)
    unknown = A._confidence(cand, A.SUBTYPE_UNKNOWN, corroborated=False)
    assert 0.0 < unknown < known


# =====================================================================
# severity: lesion-count banding, IGA-spirited
# =====================================================================


def test_acne_severity_raw_matches_hand_computed_weighted_sum():
    counts = {A.SUBTYPE_PAPULE: 2, A.SUBTYPE_NODULE: 1, A.SUBTYPE_COMEDONE_OPEN: 4}
    expected = 2 * A.LESION_WEIGHT[A.SUBTYPE_PAPULE] + 1 * A.LESION_WEIGHT[A.SUBTYPE_NODULE] \
        + 4 * A.LESION_WEIGHT[A.SUBTYPE_COMEDONE_OPEN]
    assert A.acne_severity_raw(counts) == pytest.approx(expected)


def test_acne_severity_raw_ignores_unknown():
    assert A.acne_severity_raw({A.SUBTYPE_UNKNOWN: 50}) == 0.0


def test_to_acne_severity_empty_is_mildest():
    assert A.to_acne_severity({}) == 1.0


def test_to_acne_severity_monotonic_in_lesion_burden():
    mild = A.to_acne_severity({A.SUBTYPE_COMEDONE_OPEN: 1})
    moderate = A.to_acne_severity({A.SUBTYPE_PAPULE: 3})
    severe = A.to_acne_severity({A.SUBTYPE_NODULE: 2, A.SUBTYPE_PUSTULE: 4})
    assert mild < moderate < severe
    assert 1.0 <= mild and severe <= 5.0


def test_to_acne_severity_single_nodule_lands_notable():
    """Calibration check (module docstring's severity section): a lone
    nodule is clinically significant on its own — must not read as merely
    'mild'."""
    sev = A.to_acne_severity({A.SUBTYPE_NODULE: 1})
    assert sev >= 3.0


def test_to_acne_severity_is_absent_when_every_detection_is_unknown():
    """The honesty half of `acne_severity_raw`'s "unknown contributes
    nothing": contributing nothing to the RAW must not become the MILDEST
    BAND. `{UNKNOWN: 50}` scores raw 0.0, which bands to 1.0 — "clear
    skin" — so "we found 50 inflammatory lesions and cannot classify them"
    would render identically to "you have no acne". Unmeasured is absent,
    never a default."""
    assert A.acne_severity_raw({A.SUBTYPE_UNKNOWN: 50}) == 0.0   # raw is still 0
    assert A.to_acne_severity({A.SUBTYPE_UNKNOWN: 50}) is None    # ... but the SCORE is absent
    assert A.to_acne_severity({A.SUBTYPE_UNKNOWN: 1}) is None


def test_to_acne_severity_zero_detections_is_a_measured_mild_score():
    """The guard against over-correcting the test above: a zone where the
    detector genuinely found NOTHING was measured and is honestly mild.
    Absence of a finding we looked for is a measurement; a finding we
    could not interpret is not."""
    assert A.to_acne_severity({}) == 1.0


def test_zone_entry_all_unknown_reports_no_severity_but_keeps_the_count():
    entry = A._zone_entry({A.SUBTYPE_UNKNOWN: 50})
    assert entry["severity"] is None
    assert entry["unknown_total"] == 50           # the finding is NOT hidden
    assert A.FLAG_UNKNOWN_DOMINANT in entry["flags"]


def test_zone_entry_flags_an_unknown_dominated_mix_that_still_scores():
    """A zone with 2 classified papules and 50 unclassifiable detections
    CAN be banded (2 papules is a real raw), but that number describes a
    small minority of what was actually found — so it ships with the
    flag."""
    entry = A._zone_entry({A.SUBTYPE_PAPULE: 2, A.SUBTYPE_UNKNOWN: 50})
    assert entry["severity"] is not None
    assert A.FLAG_UNKNOWN_DOMINANT in entry["flags"]
    # ... while a mostly-classified zone is not flagged.
    clean = A._zone_entry({A.SUBTYPE_PAPULE: 10, A.SUBTYPE_UNKNOWN: 1})
    assert clean["flags"] == []


def test_zone_entry_active_post_comedone_split():
    counts = {A.SUBTYPE_PAPULE: 2, A.SUBTYPE_PUSTULE: 1, A.SUBTYPE_NODULE: 1,
              A.SUBTYPE_MACULE: 3, A.SUBTYPE_COMEDONE_OPEN: 2, A.SUBTYPE_COMEDONE_CLOSED: 1,
              A.SUBTYPE_UNKNOWN: 5}
    entry = A._zone_entry(counts)
    assert entry["active_total"] == 4       # 2 papule + 1 pustule + 1 nodule
    assert entry["post_total"] == 3         # 3 macule
    assert entry["comedone_total"] == 3     # 2 open + 1 closed
    assert entry["unknown_total"] == 5
    assert entry["bands_provisional"] is True


# =====================================================================
# compute_acne — end to end
# =====================================================================


def test_compute_acne_absent_without_cpl():
    h, w = 100, 100
    result = A.compute_acne({}, {"z": _full_mask(h, w)}, _full_mask(h, w))
    assert result["available"] is False
    assert result["reason_absent"] is not None
    assert result["zones"] == {} and result["lesions"] == [] and result["global"] is None


def test_compute_acne_absent_when_face_mask_empty_after_exclusion():
    h, w = 60, 60
    face = _full_mask(h, w)
    result = A.compute_acne({A.MODE_CPL: _skin_bg(h, w).astype(np.uint8)},
                             {"z": face}, face, exclude_mask=face)
    assert result["available"] is False


def test_compute_acne_raises_on_shape_mismatch():
    h, w = 60, 60
    with pytest.raises(ValueError):
        A.compute_acne({A.MODE_CPL: _skin_bg(h, w).astype(np.uint8)},
                        {"z": _full_mask(h, w)}, _full_mask(h + 1, w))


def test_compute_acne_partial_mesh_args_raises():
    h, w = 60, 60
    verts, faces, vertex_uv = _grid_mesh()
    with pytest.raises(ValueError):
        A.compute_acne({A.MODE_CPL: _skin_bg(h, w).astype(np.uint8)},
                        {"z": _full_mask(h, w)}, _full_mask(h, w), verts=verts)


def test_compute_acne_mesh_without_radii_raises():
    h, w = 60, 60
    verts, faces, vertex_uv = _grid_mesh()
    with pytest.raises(ValueError):
        A.compute_acne({A.MODE_CPL: _skin_bg(h, w).astype(np.uint8)},
                        {"z": _full_mask(h, w)}, _full_mask(h, w),
                        verts=verts, faces=faces, vertex_uv=vertex_uv)


def test_compute_acne_finds_a_drawn_papule_with_roughly_correct_zone_and_subtype():
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("cheek_right", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv,
        factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
    )
    assert result["available"] is True
    found = [al for al in result["lesions"] if al.lesion.zone == "cheek_right"]
    assert len(found) >= 1
    assert found[0].lesion.subtype in (A.SUBTYPE_PAPULE, A.SUBTYPE_PUSTULE)
    assert result["zones"]["cheek_right"]["active_total"] >= 1


def test_compute_acne_flat_blob_is_macule_end_to_end():
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("forehead", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, bump_height=0.0)

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv,
        factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
    )
    found = [al for al in result["lesions"] if al.lesion.zone == "forehead"]
    assert len(found) >= 1
    for al in found:
        assert al.lesion.subtype == A.SUBTYPE_MACULE
        assert al.lesion.subtype != A.SUBTYPE_PAPULE
    assert result["zones"]["forehead"]["post_total"] >= 1
    assert result["zones"]["forehead"]["active_total"] == 0


def test_compute_acne_active_and_post_totals_match_hand_count():
    h, w = 500, 500
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)

    cx1, cy1 = _zone_center_px("cheek_right", h, w)
    cx2, cy2 = _zone_center_px("cheek_left", h, w)
    atlas = _skin_bg(h, w)
    atlas = _add_erythema_patch(atlas, cx1, cy1, radius_px=10)   # -> raised -> active
    atlas = _add_erythema_patch(atlas, cx2, cy2, radius_px=10)   # -> flat -> post
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    u1, v1 = A._rc_to_uv(cx1, cy1, (h, w))
    # ONE shared mesh (matches how a real capture supplies one mesh only),
    # bumped only at zone1's location — zone2's own patch sits on the
    # mesh's untouched flat region, so it reads elevation ~0 -> macule.
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u1, bump_v=v1, **PAPULE_BUMP)

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv,
        factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
    )
    right = result["zones"]["cheek_right"]
    left = result["zones"]["cheek_left"]
    assert right["active_total"] >= 1
    assert left["post_total"] >= 1
    assert result["global"]["active_total"] == sum(
        z["active_total"] for z in result["zones"].values())
    assert result["global"]["post_total"] == sum(
        z["post_total"] for z in result["zones"].values())


def test_compute_acne_no_mesh_at_all_is_unknown_never_guessed():
    """THE non-negotiable non-metric assertion: with no mesh
    geometry at all, every erythema-branch lesion is `unknown` — never
    guessed from redness alone."""
    h, w = 300, 300
    zones = {"z": _full_mask(h, w)}
    face = _full_mask(h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), 150, 150, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    result = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0)
    assert result["available"] is True
    assert "no_mesh_geometry" in result["flags"]
    assert len(result["lesions"]) >= 1
    for al in result["lesions"]:
        assert al.lesion.subtype == A.SUBTYPE_UNKNOWN


def test_compute_acne_no_mesh_end_to_end_reports_no_severity_anywhere():
    """The end-to-end form of the `to_acne_severity` honesty rule, on the
    exact configuration the wired pipeline produces today (no mesh ever
    reaches `compute_acne` from `concerns.compute_new_concern_payloads`):
    real lesions are DETECTED and COUNTED, every one is `unknown`, and no
    zone or face severity is emitted. Before this rule, this same scan
    scored 1.0 — the best possible number — in every zone and globally."""
    h, w = 500, 500
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    atlas = _skin_bg(h, w)
    for zid in ("cheek_left", "cheek_right", "forehead", "nose"):
        cx, cy = _zone_center_px(zid, h, w)
        atlas = _add_erythema_patch(atlas, cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    result = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0)

    scored = {zid: z for zid, z in result["zones"].items() if z["unknown_total"] > 0}
    assert scored, "fixture invariant: expected unclassifiable detections with no mesh"
    for zid, z in scored.items():
        assert z["severity"] is None, f"{zid} banded an all-unknown population"
        assert A.FLAG_UNKNOWN_DOMINANT in z["flags"]
    assert result["global"]["unknown_total"] == sum(
        z["unknown_total"] for z in result["zones"].values())
    assert result["global"]["unknown_total"] > 0
    # The face score is the number the person scanned reads. It must be absent —
    # not the weighted mean of the zones that merely found nothing, which
    # is how "1.0, clear skin" was reported for this exact scan before.
    assert result["global"]["severity"] is None
    assert A.FLAG_UNKNOWN_DOMINANT in result["flags"]


def test_compute_acne_face_score_survives_when_something_was_classifiable():
    """The guard against over-correcting the test above: refusing to score
    a genuinely severe, well-classified face would be its own dishonesty.
    With a real mesh (so subtypes resolve), the face still scores."""
    h, w = 500, 500
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("cheek_right", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv, factor_mm_per_unit=1.0,
        mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
    )
    assert result["global"]["active_total"] >= 1
    assert result["global"]["severity"] is not None


def test_compute_acne_refuses_mesh_elevation_on_photo_frame_coordinates():
    """Finding-driven: `concerns.compute_new_concern_payloads` calls this
    function with PHOTO-space arrays, while the mesh lookup
    (`_nearest_vertices_by_uv`) reads the same (u, v) as true ATLAS UV.
    Wiring a mesh into that call site is a one-line change that looks
    obviously correct and would classify against the WRONG vertex
    neighbourhood — silently, since wrong vertices still have neighbours,
    so `reliable` stays True and no nan ever appears. Declaring the input
    space must therefore force `unknown` + a flag, not a confident
    papule."""
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("cheek_right", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    mesh_kwargs = dict(px_per_mm=8.0, verts=verts, faces=faces, vertex_uv=vertex_uv,
                       factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R,
                       mesh_exclude_radius=EXCLUDE_R)

    # Baseline: the module's OWN declared contract (arrays ARE the atlas)
    # finds the papule — so the assertion below is about the coordinate
    # declaration, not about the fixture failing to produce a lesion.
    as_atlas = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, **mesh_kwargs)
    assert any(al.lesion.subtype == A.SUBTYPE_PAPULE for al in as_atlas["lesions"])
    assert A.FLAG_COORDINATE_SPACE_UNVERIFIED not in as_atlas["flags"]

    as_photo = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face,
                               input_uv_space=L.UV_SPACE_PHOTO_FRAME_APPROX, **mesh_kwargs)
    assert A.FLAG_COORDINATE_SPACE_UNVERIFIED in as_photo["flags"]
    assert as_photo["lesions"], "fixture invariant: detection must still happen"
    for al in as_photo["lesions"]:
        assert al.lesion.subtype == A.SUBTYPE_UNKNOWN
        assert al.lesion.elevation is None
        assert al.lesion.uv_space == L.UV_SPACE_PHOTO_FRAME_APPROX
    assert as_photo["elevation_units"] is None
    assert as_photo["uv_space"] == L.UV_SPACE_PHOTO_FRAME_APPROX


def test_compute_acne_injected_pixel_to_uv_restores_the_elevation_path():
    """The other half: a photo-space caller that DOES have a real
    photo->atlas mapping gets full classification back. (Here the mapping
    is `_rc_to_uv` itself, which is exactly what a caller whose photo
    frame happens to be the atlas would inject.)"""
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("cheek_right", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv, factor_mm_per_unit=1.0,
        mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
        input_uv_space=L.UV_SPACE_PHOTO_FRAME_APPROX,
        pixel_to_uv=lambda x, y: A._rc_to_uv(x, y, (h, w)),
    )
    assert A.FLAG_COORDINATE_SPACE_UNVERIFIED not in result["flags"]
    assert any(al.lesion.subtype == A.SUBTYPE_PAPULE for al in result["lesions"])
    assert result["uv_space"] == L.UV_SPACE_ATLAS
    assert all(al.lesion.uv_space == L.UV_SPACE_ATLAS for al in result["lesions"])


def test_compute_acne_rejects_an_unknown_input_uv_space():
    h, w = 60, 60
    face = _full_mask(h, w)
    with pytest.raises(ValueError):
        A.compute_acne({A.MODE_CPL: _skin_bg(h, w).astype(np.uint8)}, {"z": face}, face,
                        input_uv_space="photo")


def test_compute_acne_non_metric_mesh_with_reliable_residual_gets_flat_vs_raised():
    """Complements the 'unknown' test above: WITH mesh geometry but no
    `factor_mm_per_unit` (non-metric), a RELIABLE relative residual still
    yields the honest flat/raised distinction — macule stays reachable,
    never collapses to 'unknown' just because the scan isn't metric."""
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("cheek_right", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)

    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, bump_height=0.0)  # flat

    result = A.compute_acne(
        {A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0,
        verts=verts, faces=faces, vertex_uv=vertex_uv,
        factor_mm_per_unit=None,   # non-metric mesh
        mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R,
    )
    assert result["elevation_units"] == "relative"
    assert "elevation_relative_only" in result["flags"]
    found = [al for al in result["lesions"] if al.lesion.zone == "cheek_right"]
    assert len(found) >= 1
    assert all(al.lesion.subtype == A.SUBTYPE_MACULE for al in found)
    assert all(al.lesion.elevation is None for al in found)   # never mm on a non-metric scan


def test_compute_acne_porphyrin_corroboration_boosts_confidence_not_subtype():
    h, w = 400, 400
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("nose", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=10)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    kwargs = dict(px_per_mm=8.0, verts=verts, faces=faces, vertex_uv=vertex_uv,
                  factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R)

    plain = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, **kwargs)
    porph_lesion = [L.Lesion(id="p1", kind="porphyrin", subtype=None, zone="nose",
                              centroid_uv=(u0, v0), area=0.2, diameter=0.5, elevation=None,
                              intensity=0.7, confidence=0.9)]
    corroborated = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face,
                                   porphyrin_lesions=porph_lesion, **kwargs)

    p_lesion = next(al for al in plain["lesions"] if al.lesion.zone == "nose")
    c_lesion = next(al for al in corroborated["lesions"] if al.lesion.zone == "nose")

    assert p_lesion.porphyrin_corroborated is False
    assert c_lesion.porphyrin_corroborated is True
    assert c_lesion.lesion.subtype == p_lesion.lesion.subtype   # subtype UNCHANGED
    assert c_lesion.lesion.confidence > p_lesion.lesion.confidence   # confidence RAISED


def test_compute_acne_is_deterministic():
    h, w = 300, 300
    zones = _zone_masks(h, w)
    face = _full_mask(h, w)
    cx, cy = _zone_center_px("chin", h, w)
    atlas = _add_erythema_patch(_skin_bg(h, w), cx, cy, radius_px=8)
    atlas_u8 = np.clip(atlas, 0, 255).astype(np.uint8)
    u0, v0 = A._rc_to_uv(cx, cy, (h, w))
    verts, faces, vertex_uv = _grid_mesh(size=20, bump_u=u0, bump_v=v0, **PAPULE_BUMP)

    kwargs = dict(px_per_mm=8.0, verts=verts, faces=faces, vertex_uv=vertex_uv,
                  factor_mm_per_unit=1.0, mesh_smooth_radius=SMOOTH_R, mesh_exclude_radius=EXCLUDE_R)
    r1 = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, **kwargs)
    r2 = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, **kwargs)

    ids1 = sorted(al.lesion.id for al in r1["lesions"])
    ids2 = sorted(al.lesion.id for al in r2["lesions"])
    assert ids1 == ids2
    assert r1["global"] == r2["global"]


def test_compute_acne_global_severity_gated_at_min_ok_zones():
    h, w = 200, 200
    face = _full_mask(h, w)
    atlas_u8 = np.clip(_skin_bg(h, w), 0, 255).astype(np.uint8)
    one_zone = {"only_zone": face}
    result = A.compute_acne({A.MODE_CPL: atlas_u8}, one_zone, face, px_per_mm=8.0)
    assert len(result["zones"]) < A.MIN_OK_ZONES_FOR_GLOBAL
    assert result["global"]["severity"] is None   # totals still present, just not the score

    many_zones = _zone_masks(h, w)
    result2 = A.compute_acne({A.MODE_CPL: atlas_u8}, many_zones, face, px_per_mm=8.0)
    assert len(result2["zones"]) >= A.MIN_OK_ZONES_FOR_GLOBAL
    assert result2["global"]["severity"] is not None


def test_compute_acne_zones_only_include_measured_area():
    h, w = 100, 100
    face = _full_mask(h, w)
    atlas_u8 = np.clip(_skin_bg(h, w), 0, 255).astype(np.uint8)
    zones = {"covered": face, "empty": np.zeros((h, w), dtype=bool)}
    result = A.compute_acne({A.MODE_CPL: atlas_u8}, zones, face, px_per_mm=8.0)
    assert "covered" in result["zones"]
    assert "empty" not in result["zones"]


# =====================================================================
# match_acne — cross-scan identity
# =====================================================================


def test_match_acne_headline_counts_active_before_and_after():
    """The headline's example shape: '12 active -> 4 active'."""
    baseline = (
        [_lesion("acne", "nose", (0.10 * i, 0.5), subtype=A.SUBTYPE_PAPULE) for i in range(1, 9)]
        + [_lesion("acne", "nose", (0.10 * i, 0.6), subtype=A.SUBTYPE_PUSTULE) for i in range(1, 5)]
    )
    # only the first 4 papules persist in the target; everything else resolved
    target = [replace_uv(l) for l in baseline[:4]]

    result = A.match_acne(baseline, target, gate_mm=2.0, px_per_mm=None)
    assert result["active_before"] == 12
    assert result["active_after"] == 4
    assert len(result["matched"]) == 4
    assert len(result["resolved"]) == 8
    assert len(result["new"]) == 0
    # That headline rides on `matched`/`resolved`, so the
    # wrapper must carry `match_lesions`' provenance flag through — these
    # lesions are photo-frame stand-ins, and a differing crop produces
    # exactly this resolved-and-new pattern.
    assert result["uv_space_unverified"] is True


def replace_uv(lesion: L.Lesion) -> L.Lesion:
    """Tiny within-gate jitter so the matcher exercises real nearest-
    neighbour distance rather than exact-coordinate equality."""
    u, v = lesion.centroid_uv
    from dataclasses import replace as _dc_replace
    return _dc_replace(lesion, centroid_uv=(u + 0.001, v))


def test_match_acne_new_and_resolved_never_cross_zones():
    baseline = [_lesion("acne", "cheek_left", (0.5, 0.5), subtype=A.SUBTYPE_MACULE)]
    target = [_lesion("acne", "cheek_right", (0.5, 0.5), subtype=A.SUBTYPE_MACULE)]
    result = A.match_acne(baseline, target, gate_mm=100.0, px_per_mm=None)
    assert len(result["matched"]) == 0
    assert len(result["new"]) == 1
    assert len(result["resolved"]) == 1


def test_match_acne_post_before_after_counts():
    baseline = [_lesion("acne", "nose", (0.1, 0.5), subtype=A.SUBTYPE_MACULE),
                _lesion("acne", "nose", (0.2, 0.5), subtype=A.SUBTYPE_MACULE)]
    target = [replace_uv(baseline[0])]
    result = A.match_acne(baseline, target, gate_mm=2.0, px_per_mm=None)
    assert result["post_before"] == 2
    assert result["post_after"] == 1
