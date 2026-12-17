# SPDX-License-Identifier: Apache-2.0
"""Metric scale wiring: front-pose pick, facer 5-point landmarks, and
the texturing/scale.py chain → a scale block + result_metric.ply.

Front pose is chosen by eye-symmetry about the nose (the analyser's three
poses carry no labels beyond ordering, and trusting order would break the
first time a clinic exports a partial set). Fail-open at the call site: an
unscaled mesh with a named reason always beats a wrong number.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ai3dskin import outputs

logger = logging.getLogger(__name__)


def estimate(
    *,
    recon_dir: Path,
    photos_dir: Path,
    channels_dir: Path | None,
    result_ply: Path,
    assets_dir: Path,
    output_prefix: str,
    workdir: Path,
) -> dict:
    import cv2
    import open3d as o3d
    import torch

    from ai3dskin.texturing import channelmap
    from ai3dskin.texturing import scale as scale_lib
    from ai3dskin.texturing.flame_uv import result_vertex_uvs
    from ai3dskin.texturing.splat import center_crop_square

    source = channelmap.scan_export(channels_dir if channels_dir else photos_dir)
    mode1 = {pose: per[1] for pose, per in source.items() if 1 in per}
    if not mode1:
        raise RuntimeError("no RGB (channel `rgb`) images to scale from")

    import facer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    detector = facer.face_detector("retinaface/mobilenet", device=dev)

    best = None   # (asym, pose, landmarks_full_px, bgr, crop_origin)
    for pose, mi in sorted(mode1.items()):
        bgr = cv2.imread(str(mi.path))
        if bgr is None:
            continue
        crop, origin = center_crop_square(bgr)
        s = origin[2]
        t = cv2.resize(crop, (518, 518), interpolation=cv2.INTER_LINEAR)
        tt = (torch.from_numpy(t[:, :, ::-1].copy()).permute(2, 0, 1)
              .unsqueeze(0).to(torch.uint8).to(dev))
        with torch.inference_mode():
            faces = detector(tt)
        if "points" not in faces or faces["points"].shape[0] == 0:
            continue
        pts = faces["points"][0].detach().cpu().numpy() * (s / 518.0)  # crop px
        eye_l, eye_r, nose = pts[0], pts[1], pts[2]
        eye_span = max(abs(eye_r[0] - eye_l[0]), 1.0)
        asym = abs((eye_l[0] + eye_r[0]) / 2 - nose[0]) / eye_span
        y0, x0, _ = origin
        full = pts + np.array([x0, y0])
        if best is None or asym < best[0]:
            best = (asym, pose, full, bgr, origin, mi)
    if best is None:
        raise RuntimeError("face detector found no face in any RGB pose")
    asym, pose, landmarks_full, front_bgr, origin, mi = best
    logger.info("front pose picked", extra={"pose": pose, "asym": round(float(asym), 3)})

    uv_path = None
    stem = mi.path.stem
    cand = recon_dir / "uv" / f"{stem}_uv.npy"
    if cand.exists():
        uv_path = cand
    else:
        raise RuntimeError(f"no UV field for front pose stem {stem!r} — was this "
                           "image part of the reconstruction input?")

    res = o3d.io.read_triangle_mesh(str(result_ply))
    V = np.asarray(res.vertices)
    F = np.asarray(res.triangles).astype(np.int64)
    vertex_uvs = result_vertex_uvs(assets_dir, F)

    block = scale_lib.estimate_scale(
        front_bgr=front_bgr,
        landmarks_px=landmarks_full,
        uv_field_512=np.load(uv_path),
        crop_origin=origin,
        V=V, vertex_uvs=vertex_uvs,
    )
    block["front_pose"] = pose

    import trimesh

    factor = block["factor_mm_per_unit"]
    metric = workdir / "result_metric.ply"
    trimesh.Trimesh(vertices=V * factor, faces=F, process=False).export(metric)
    block["metric_ply"] = outputs.put_file(
        metric, output_prefix, "mesh/result_metric.ply",
        content_type="application/octet-stream")
    ext = (V * factor).max(0) - (V * factor).min(0)
    block["metric_extent_mm"] = [round(float(x), 1) for x in ext]
    return block
