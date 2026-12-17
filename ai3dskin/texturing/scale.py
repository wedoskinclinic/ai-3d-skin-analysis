# SPDX-License-Identifier: Apache-2.0
"""Metric scale for the VGGTFace reconstruction from the analyser's own geometry.

The capture device's chin cup and forehead bracket hold every face at the SAME
position in front of a FIXED camera — the device is a calibration rig by
construction. Both fixtures are visible in every front capture, their true
vertical separation is a tape-measurable device constant, and a similarity
reconstruction has exactly ONE unknown left (global scale). Chain:

  1. Template-match the two fixtures in the front photo → their pixel rows →
     K = separation_mm / separation_px, the mm-per-pixel at the face plane.
  2. Facial landmark pairs in the same photo (facer's 5-point detector —
     eye centres and mouth corners, closed-eye safe) → pair lengths in mm.
  3. The same pixel points map onto the mesh through the pose's Pixel3DMM UV
     field (the identical correspondence the texture atlases ride on) →
     pair lengths in mesh units.
  4. scale = median(mm / mesh_units) over the pairs; MAD gates acceptance.

Accuracy class: the landmarks sit near, not exactly on, the fixture plane —
perspective bounds the systematic error at roughly ±5%. That is
screening-grade ("metric-approx"); a dedicated depth sensor remains the
metric gold standard and the empirical validation path. The disclosure
travels in the scale block; consumers must not present metric-approx numbers
as clinical measurements.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Fixture calibration: `fixture_scale.json` plus the two template crops it
#: names. The crops are NOT distributed with this release (they were cut from a
#: real capture); put your own device's crops and a matching JSON in a folder
#: and point AI3DSKIN_SCALE_DATA_DIR at it. Without them the chain falls back to
#: the nominal-IPD tier below and says so in the scale block.
DATA_DIR = Path(os.environ.get("AI3DSKIN_SCALE_DATA_DIR") or Path(__file__).parent / "data")
MAX_MAD_PCT = 8.0

#: Population-mean interpupillary distance, the fallback anchor when the
#: fixtures cannot be matched. 63 mm is the prior this device's own calibration
#: was arbitrated against — see `data/fixture_scale.json`'s comment, where a
#: candidate separation was rejected because it implied an implausibly small
#: IPD against this figure. Using the same anchor for the fallback keeps ONE
#: anthropometric assumption in the file rather than two that could drift
#: apart.
NOMINAL_IPD_MM = 63.0

#: Spread of that prior (±1 SD ≈ 4 mm on 63) plus the perspective term the
#: fixture path also carries. Quoted in the disclosure so the wider error bar
#: travels WITH the number, never as a footnote someone can drop.
NOMINAL_ACCURACY_PCT = 15.0


@dataclass(frozen=True)
class FixtureCalibration:
    k_mm_per_px: float
    bracket_row: float
    cup_row: float
    bracket_score: float
    cup_score: float


def detect_fixtures(front_bgr: np.ndarray, data_dir: Path = DATA_DIR,
                    ) -> FixtureCalibration:
    """Template-match both fixtures in the FULL-RES front photo. Raises with a
    named reason when either match is untrustworthy — an unscaled mesh beats a
    silently mis-scaled one."""
    import cv2

    cfg = json.loads((data_dir / "fixture_scale.json").read_text())
    rows, scores = {}, {}
    for name in ("bracket", "cup"):
        tpl = cv2.imread(str(data_dir / cfg[name]["template"]))
        if tpl is None:
            raise RuntimeError(f"fixture template missing: {cfg[name]['template']}")
        res = cv2.matchTemplate(front_bgr, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        rows[name] = loc[1] + cfg[name]["anchor_row_in_patch"]
        scores[name] = float(score)
        if score < cfg["min_match_score"]:
            raise RuntimeError(
                f"{name} fixture match too weak ({score:.2f} < "
                f"{cfg['min_match_score']}) — different device or occlusion; "
                "scale stays relative")
    sep_px = float(rows["cup"] - rows["bracket"])
    if sep_px < 500:
        raise RuntimeError(f"implausible fixture separation {sep_px:.0f}px")
    return FixtureCalibration(
        k_mm_per_px=float(cfg["separation_mm"]) / sep_px,
        bracket_row=float(rows["bracket"]), cup_row=float(rows["cup"]),
        bracket_score=scores["bracket"], cup_score=scores["cup"],
    )


def calibrate_from_landmarks(points: np.ndarray) -> FixtureCalibration:
    """Fallback K when the fixtures cannot be matched: assume a population-mean
    face rather than refusing to scale at all.

    The chin cup and forehead bracket are the good anchor because they are a
    DEVICE CONSTANT — every face sits between the same two objects, so the only
    thing being measured is the camera. This is strictly worse and is meant to
    be: it measures the PERSON against a population mean, so a narrow-set or
    wide-set subject is scaled wrong by however much they differ from 63 mm.

    It is still worth having, because the alternative is no millimetres at all,
    and a doctor reading "a 2 mm lesion, ±15%" is better served than one reading
    "0.013 relative units". The confidence difference is carried in
    `scale_source`/`accuracy_class` so no consumer can mistake one for the
    other.

    Interpupillary distance is the anchor rather than face width because the
    5-point detector gives eye centres directly and reliably (it is closed-eye
    safe, which matters on this device), while a bizygomatic width would have
    to be inferred from a face contour this chain never extracts.
    """
    eye_l, eye_r = np.asarray(points, dtype=np.float64)[:2]
    ipd_px = float(np.linalg.norm(eye_r - eye_l))
    if not np.isfinite(ipd_px) or ipd_px < 1.0:
        raise RuntimeError("landmark fallback: degenerate interpupillary distance")
    return FixtureCalibration(
        k_mm_per_px=NOMINAL_IPD_MM / ipd_px,
        # No fixture rows were found; NaN rather than 0 so a consumer plotting
        # them cannot mistake a sentinel for a measured row near the top edge.
        bracket_row=float("nan"), cup_row=float("nan"),
        bracket_score=0.0, cup_score=0.0,
    )


def landmark_pairs_px(points: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """facer 5-point order: [eye_L, eye_R, nose, mouth_L, mouth_R] (full-res
    photo px). Pairs chosen to span the face without relying on open eyes."""
    eye_l, eye_r, nose, mouth_l, mouth_r = points
    return [
        ("eye_eye", eye_l, eye_r),
        ("mouth_mouth", mouth_l, mouth_r),
        ("mideye_nose", (eye_l + eye_r) / 2, nose),
        ("nose_midmouth", nose, (mouth_l + mouth_r) / 2),
    ]


def mesh_points_for_pixels(
    pixels: np.ndarray,          # (N, 2) full-res photo (x, y)
    uv_field_512: np.ndarray,    # (512, 512, 2) the pose's UV map
    crop_origin: tuple[int, int, int],   # (y0, x0, side) from center_crop_square
    V: np.ndarray, vertex_uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Photo pixels → UV (bilinear in the pose's field) → nearest mesh vertex
    by UV → 3D points. Returns (points (N,3), ok mask). Same correspondence
    the texture atlases use — scale and texture cannot disagree."""
    import cv2
    from scipy.spatial import cKDTree

    y0, x0, s = crop_origin
    uv = cv2.resize(uv_field_512.astype(np.float32), (s, s),
                    interpolation=cv2.INTER_LINEAR)
    cx = np.clip(pixels[:, 0] - x0, 0, s - 1)
    cy = np.clip(pixels[:, 1] - y0, 0, s - 1)
    ui = uv[cy.round().astype(int), cx.round().astype(int)]   # (N, 2)
    ok = (ui > 0.001).all(axis=1) & (ui < 0.999).all(axis=1)

    tree = cKDTree(vertex_uvs)
    d, idx = tree.query(ui)
    ok &= d < 0.02          # a pixel whose UV lands far from every vertex is off-face
    return V[idx], ok


def estimate_scale(
    *,
    front_bgr: np.ndarray,
    landmarks_px: np.ndarray,           # facer 5-point, full-res photo coords
    uv_field_512: np.ndarray,
    crop_origin: tuple[int, int, int],
    V: np.ndarray,
    vertex_uvs: np.ndarray,
    data_dir: Path = DATA_DIR,
) -> dict:
    """Full chain → the scale disclosure block.

    Two tiers, and the block always says which:

      * `fixture` — the device's own chin cup and forehead bracket, matched in
        this photo. A device constant, so it measures the CAMERA. ±5-7%.
      * `nominal_ipd` — the fixtures could not be matched (occluded, cropped,
        an unexpected device revision), so the subject's interpupillary
        distance is assumed to be the population mean. Measures the PERSON
        against an average, so it is wrong by however much this face departs
        from it. ±15%.

    The landmark-agreement gate (`MAX_MAD_PCT`) applies to BOTH: it tests
    whether the pairs agree with each other, which is independent of where K
    came from, and it is the check that catches a broken UV correspondence.

    Raises only when neither tier can produce a number.
    """
    try:
        cal = detect_fixtures(front_bgr, data_dir)
        scale_source = "fixture"
    except Exception as e:  # noqa: BLE001 — the fallback is the point
        logger.info("fixture match failed (%s) — falling back to nominal IPD", e)
        cal = calibrate_from_landmarks(landmarks_px)
        scale_source = "nominal_ipd"

    pairs = landmark_pairs_px(landmarks_px.astype(np.float64))
    px_pts = np.array([p for _, a, b in pairs for p in (a, b)])
    mesh_pts, ok = mesh_points_for_pixels(px_pts, uv_field_512, crop_origin,
                                          V, vertex_uvs)
    per_pair = []
    for i, (name, a, b) in enumerate(pairs):
        if not (ok[2 * i] and ok[2 * i + 1]):
            continue
        mm = float(np.linalg.norm(b - a)) * cal.k_mm_per_px
        mu = float(np.linalg.norm(mesh_pts[2 * i + 1] - mesh_pts[2 * i]))
        if mu < 1e-9 or mm < 5.0:
            continue
        per_pair.append((name, mm, mm / mu))
    if len(per_pair) < 2:
        raise RuntimeError(f"only {len(per_pair)} usable landmark pair(s) — "
                           "scale stays relative")

    factors = np.array([f for _, _, f in per_pair])
    scale = float(np.median(factors))
    mad_pct = float(np.median(np.abs(factors - scale)) / scale * 100)
    if mad_pct > MAX_MAD_PCT:
        raise RuntimeError(
            f"landmark pairs disagree (MAD {mad_pct:.1f}% > {MAX_MAD_PCT}%) — "
            "scale stays relative")

    nominal = scale_source == "nominal_ipd"
    return {
        # `kind` stays metric-approx on BOTH tiers on purpose: it is the gate
        # every consumer already uses to decide whether millimetres may be
        # shown at all, and a nominal number is still a millimetre a doctor can
        # act on. WHICH tier produced it is `scale_source`, and the error bar
        # travels in `accuracy_class` — so nothing is hidden, and nothing is
        # withheld either.
        "kind": "metric-approx",
        "method": "nominal-ipd" if nominal else "fixture-calibrated",
        "scale_source": scale_source,
        "factor_mm_per_unit": round(scale, 6),
        "k_mm_per_px": round(cal.k_mm_per_px, 6),
        # NaN on the fallback (no rows were matched) — JSON-safe as None.
        "fixture_rows_px": None if nominal else [round(cal.bracket_row),
                                                 round(cal.cup_row)],
        "fixture_match_scores": None if nominal else [round(cal.bracket_score, 3),
                                                      round(cal.cup_score, 3)],
        "pairs": {n: {"mm": round(mm, 1), "factor": round(f, 4)}
                  for n, mm, f in per_pair},
        "mad_pct": round(mad_pct, 2),
        "accuracy_class": (
            f"±{NOMINAL_ACCURACY_PCT:.0f}% (fixtures not detected; assumes a "
            f"population-mean {NOMINAL_IPD_MM:.0f} mm interpupillary distance, "
            "so an individual face departs by however much it differs); "
            "indicative only — not for clinical measurement"
            if nominal else
            "±5-7% (landmarks near, not on, the fixture plane); "
            "not for clinical measurement — a calibrated depth "
            "sensor is the metric reference"),
    }
