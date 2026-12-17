# SPDX-License-Identifier: Apache-2.0
"""Texturing stage: after upstream VGGTFace produces result.ply, splat
every available channel through the per-pose UV fields into 4096² atlases,
derive the material + chromophore maps, and ship a texture_set.

Design rules:
  - one registration per pose (the pose's RGB UV field) serves ALL modes;
  - device-computed maps are first-class layers (splat as-is);
  - our own chromophore maps ship under *_ours slugs beside the device's,
    never replacing them;
  - filled (unobserved) texels are desaturated and the coverage map ships —
    honesty travels with the texture;
  - the whole stage is FAIL-OPEN at the call site: a texturing error must
    never sink a reconstruction that already succeeded.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor as _ThreadPool
from pathlib import Path
from typing import Any

import numpy as np

from ai3dskin import outputs
from ai3dskin.texturing.version import TEXTURE_PIPELINE_VERSION, texture_prefix

logger = logging.getLogger(__name__)

# Bake generation prefix — NEVER write a versioned prefix inline. The prefix
# and the `version` this stage reports must come from the same constant, or a
# bake ships new pixels under an old generation number and every consumer that
# asks "is this scan current?" gets the wrong answer. See texturing/version.py.
TEX = texture_prefix()

ATLAS_S = 4096


# Which modes get PER-POSE (view-dependent) atlases, not just the fused one.
# A fused, front-primary atlas cannot match a side photograph — measured at
# 0.58-0.60 SSIM on the sides vs 0.977 for that pose's OWN atlas — and that
# gap applies to EVERY mode, not only the natural photo: a device red/brown
# map projected front-primary is just as smeared on the cheek as the RGB is.
# Empty env value = every mode present in the export (the default: the whole
# point is that this is automatic for every capture and every layer).
# `SKIN_VIEW_ATLAS_MODES=rgb,ppl` trims it when storage or bake time matters.
def _view_atlas_plan(modes_present: "list[int]") -> "tuple[list[str], list[str]]":
    """``(kept, dropped)`` — which exported modes get per-pose atlases, and
    which the env var took away.

    ``dropped`` exists so a trimmed bake can never be silent. Once the bake is
    published a trimmed bake is indistinguishable from a broken one: the
    dropped layers simply smear at an angle, which reads as a rendering fault
    rather than as a setting somebody chose. The caller logs it and writes it
    into provenance.
    """
    import os

    from ai3dskin.texturing import channelmap

    available = [channelmap.CHANNELS[m][0] for m in modes_present if m in channelmap.CHANNELS]
    raw = (os.environ.get("SKIN_VIEW_ATLAS_MODES") or "").strip()
    if not raw:
        return available, []
    wanted = {t.strip() for t in raw.split(",") if t.strip()}
    kept = [s for s in available if s in wanted]
    return kept, [s for s in available if s not in wanted]


def _view_atlas_slugs(modes_present: "list[int]") -> list[str]:
    return _view_atlas_plan(modes_present)[0]


#: Edge of the 1024² tier every per-pose artifact now ships alongside its 4096²
#: self. Same pixels, same UVs, ~1/16 the bytes (~100 KB against 1–2.6 MB), so
#: the viewer can bind it, render a VIEW-CORRECT face, and upgrade the same
#: texture object in place — a sharpen rather than a change of picture.
#:
#: This exists because the fused atlas is front-primary: until the per-pose
#: atlases land the viewer has nothing to show off-axis but a front photograph
#: stretched over the side of the head. Measured in real use, that state
#: lasted ~7 s and was reported as "it renders wrong, then corrects itself". Load
#: ordering closed most of it; this closes the rest, because three 4096² JPEGs
#: are three 4096² JPEGs however well you schedule them.
# How many poses bake their view atlases at once. Three is the whole job (the
# device shoots three), and a typical host has 8 vCPU, so the default uses
# cores that would otherwise idle. Env-overridable because the ceiling that matters is
# MEMORY, not cores: each in-flight pose holds several 4096^2 float buffers, so
# a smaller box wants a smaller number rather than an OOM.
_VIEW_ATLAS_WORKERS = max(1, int(os.environ.get("SKIN_VIEW_ATLAS_WORKERS", "3")))

# Same idea for the fused front-primary pass, but a much heavier working set
# per unit (three full projections held at once before they are fused), so it
# gets its own knob rather than sharing the one above.
_FUSE_WORKERS = max(1, int(os.environ.get("SKIN_FUSE_WORKERS", "3")))

# The splat route's per-MODE body (read + splat + equalize + fuse) and the
# fill pass ran serially over all nine modes — measured 92 s and 34 s of a
# 312 s bake (`texture phases`) with five of the host's eight vCPUs idle. Each mode is independent by construction (its own
# photos, its own atlas); three in flight matches _FUSE_WORKERS' memory
# reasoning — a mode holds ~0.8 GB of float atlases while it fuses.
_SPLAT_WORKERS = max(1, int(os.environ.get("SKIN_SPLAT_WORKERS", "3")))

# One (pose, mode) photo-sampling unit is numpy-bound and GIL-releasing;
# 27 of them exist and each holds one decoded 36 MB photo while it runs.
_SAMPLE_WORKERS = max(1, int(os.environ.get("SKIN_SAMPLE_WORKERS", "6")))

VIEW_PREVIEW_SIZE = 1024
VIEW_PREVIEW_QUALITY = 85


def _put_atlas(u8: "np.ndarray", base: "Path", output_prefix: str, *,
               quality: int = 92, gray: bool = False) -> "tuple[str, str | None]":
    """Write `<base>.jpg` + `<base>_preview.jpg`, copy both into the output
    folder, return their relative paths.

    The preview is best-effort: a failure here returns ``None`` for it and the
    full-resolution artifact still ships, because a missing tier degrades to
    exactly the behaviour every bake had before it existed — the viewer pairs
    the two through `tieredUrl` and loads whichever it is given.
    """
    import cv2

    base = Path(base)
    full = base.with_suffix(".jpg")
    img = u8 if gray else u8[:, :, ::-1]
    cv2.imwrite(str(full), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    full_uri = outputs.put_file(full, output_prefix, f"{TEX}/{full.name}",
                                content_type="image/jpeg")
    try:
        prev = base.parent / f"{base.name}_preview.jpg"
        small = cv2.resize(img, (VIEW_PREVIEW_SIZE, VIEW_PREVIEW_SIZE),
                           interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(prev), small, [cv2.IMWRITE_JPEG_QUALITY, VIEW_PREVIEW_QUALITY])
        prev_uri = outputs.put_file(prev, output_prefix, f"{TEX}/{prev.name}",
                                    content_type="image/jpeg")
    except Exception as e:  # noqa: BLE001 — the full atlas already shipped
        logger.warning("view atlas preview skipped",
                       extra={"atlas": base.name, "error": repr(e)})
        prev_uri = None
    return full_uri, prev_uri


#: Layers DERIVED from photographed ones rather than captured by the
#: device. Named once because they must be emitted TWICE — into the fused atlas
#: set AND once per pose — and a layer that lands in only one of those is the
#: exact defect this pipeline keeps reproducing: it looks correct head-on and
#: smears the moment the camera turns, which reads as a rendering fault instead
#: of a missing artifact. `tests/test_view_atlases.py` pins the two emitters
#: against this table.
DERIVED_SLUGS: tuple[str, ...] = ("spec", "normal", "brown_ours", "red_ours")


def _derived_atlases(sources: "dict[str, np.ndarray]",
                     covered: "np.ndarray") -> "dict[str, np.ndarray]":
    """The derived layers computed from PPL/CPL, as uint8 atlases.

    ONE definition, called twice: on the fused atlases, and again per pose.
    These were two hand-maintained copies of the same four lines — the fused
    copy grew `spec`/`normal`/`brown_ours`/`red_ours` first and the per-pose
    copy caught up later, which is precisely how a layer ends up view-capable
    in one place and front-projected in the other.

    Every layer this returns is emitted by both callers, so adding a fifth is
    a one-line change here rather than two edits that can disagree.
    """
    from ai3dskin.texturing.chroma import apply_lut, chromophore_maps
    from ai3dskin.texturing.material import detail_normal_map, specular_map

    out: dict[str, np.ndarray] = {}
    if "ppl" in sources and "cpl" in sources:
        sp = specular_map(sources["ppl"], sources["cpl"], covered)
        out["spec"] = np.repeat((sp * 255).astype(np.uint8)[..., None], 3, axis=2)
        out["normal"] = detail_normal_map(sources["ppl"], covered)
    if "cpl" in sources:
        brown, red = chromophore_maps(sources["cpl"], covered)
        out["brown_ours"] = apply_lut(brown, covered, "brown")
        out["red_ours"] = apply_lut(red, covered, "red")
    return out


def _pose_contributes(wsm_arr: "np.ndarray | None") -> bool:
    """Whether a pose's smoothed weight field carries any weight at all.

    `project_pose` builds the field from visibility ∩ in-frame ∩ cosang, so a
    pose whose camera fit put every texel out of frame, behind the depth
    buffer or facing away comes back all zeros. That is not a weak pose, it
    is a pose that SAW NOTHING, and publishing it is worse than dropping it:
    the atlas files exist, so the viewer's `poseServes` — which can only
    check that a weight URL is there, never that it carries weight — counts
    the slot as contributing.

    A NaN max is treated as no contribution too: it cannot be thresholded
    against, and every downstream consumer of the field divides by it.
    """
    if wsm_arr is None:
        return False
    wmax = float(wsm_arr.max())
    return wmax > 0.0  # NaN > 0.0 is False, which is the intended answer


def _parity_metrics(r518: "np.ndarray", crop518: "np.ndarray",
                    m518: "np.ndarray | None") -> dict[str, float] | None:
    """SSIM + pixel agreement between a 518 render and its 518 photo crop,
    over the eroded render interior (∩ face mask when given). The acceptance
    number: same recipe as the offline scorer, so in-bake and offline agree."""
    import cv2

    inter = cv2.erode((r518.sum(-1) > 30).astype(np.uint8),
                      np.ones((15, 15), np.uint8)).astype(bool)
    if m518 is not None:
        inter = inter & m518
    if inter.sum() <= 5000:
        return None
    gr = cv2.cvtColor(r518.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
    gp = cv2.cvtColor(crop518, cv2.COLOR_RGB2GRAY).astype(np.float64)
    mu_a = cv2.GaussianBlur(gr, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gp, (11, 11), 1.5)
    sa = cv2.GaussianBlur(gr * gr, (11, 11), 1.5) - mu_a ** 2
    sb = cv2.GaussianBlur(gp * gp, (11, 11), 1.5) - mu_b ** 2
    sab = cv2.GaussianBlur(gr * gp, (11, 11), 1.5) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    smap = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    dif = np.linalg.norm(
        r518.astype(np.float64) - crop518.astype(np.float64), axis=-1) / np.sqrt(3)
    rmse = float(np.sqrt((dif[inter] ** 2).mean()))
    return {"ssim": round(float(smap[inter].mean()), 4),
            "agreement_pct": round(100 * (1 - rmse / 255), 1)}


def _render_518(table, V, F, uv, atlas, cam) -> "np.ndarray":
    """2× supersampled render downsampled to 518 (matches photo INTER_AREA)."""
    import cv2

    from ai3dskin.texturing import photoproject as pp

    cam_ss = dict(cam)
    K2 = cam["K"].copy()
    K2[0] *= 2.0
    K2[1] *= 2.0
    cam_ss["K"] = K2
    r_hi = pp.render_view(table, V, F, uv, atlas, cam_ss, size=1036)
    return cv2.resize(r_hi, (518, 518), interpolation=cv2.INTER_AREA)



def bake(
    *,
    recon_dir: Path,          # the engine's BASE_PATH: uv/*.npy, mask/*.npy
    photos_dir: Path,         # images the mesh was built from (channel `rgb`+3 subset)
    channels_dir: Path | None,  # full export if provided — all 9 modes
    result_ply: Path,
    assets_dir: Path,
    output_prefix: str,
    workdir: Path,
    eye_info: dict | None = None,
    front_pose: int | None = None,
) -> dict[str, Any]:
    import cv2
    import open3d as o3d

    from ai3dskin.texturing import channelmap, eyedecal, splat
    from ai3dskin.texturing.encode import render_posters, write_atlas
    from ai3dskin.texturing.fill import fill_uncovered
    from ai3dskin.texturing.flame_uv import result_vertex_uvs
    from ai3dskin.texturing.glbout import textured_glb

    t0 = time.monotonic()
    # Phase accounting: the stage once ran 753s warm and the splat-was-the-
    # hog attribution turned out to be UNMEASURED — these timers exist so
    # optimization happens against data. Rides out in qc.phase_s.
    phase: dict[str, float] = {}
    _phase_lock = threading.Lock()

    def _mark(name: str, since: float) -> float:
        # Accumulates across calls — and since the splat/fill loops went
        # parallel, across THREADS: a phase's number is summed work time,
        # which can exceed wall clock. That is the honest unit for "where
        # does the compute go"; `elapsed_s` still carries the wall.
        with _phase_lock:
            phase[name] = phase.get(name, 0.0) + (time.monotonic() - since)
        return time.monotonic()

    tex_dir = workdir / "texture"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # ── pose → (uv field, mask) from the RGB inputs the engine consumed ──────
    pose_uv: dict[int, np.ndarray] = {}
    pose_mask: dict[int, np.ndarray] = {}
    for p in (recon_dir / "uv").glob("*_uv.npy"):
        stem = p.name[: -len("_uv.npy")]
        mi = channelmap.parse_name(stem + ".png")
        if mi and mi.mode_id == 1:
            pose_uv[mi.pose] = np.load(p)
            pose_mask[mi.pose] = np.load((recon_dir / "mask") / f"{stem}.npy")
    if not pose_uv:
        raise RuntimeError("no RGB-pose UV fields found — cannot texture")

    # ── which images exist per pose/mode ─────────────────────────────────────
    source = channelmap.scan_export(channels_dir if channels_dir else photos_dir)
    modes_present = sorted({m for per in source.values() for m in per})
    logger.info("texture sources", extra={"poses": sorted(pose_uv),
                                          "modes": modes_present})

    # ── splat every mode through its pose's UV field ─────────────────────────
    # The front pose feeds the closed-eye decal below: ai3dskin.recon.scale's
    # pick when it ran, else the pose whose face mask covers the most.
    if front_pose not in pose_uv:
        front_pose = max(pose_uv, key=lambda p_: float(pose_mask[p_].sum()))
    atlases_u8: dict[str, np.ndarray] = {}
    atlases_raw: dict[str, np.ndarray] = {}
    covered_by_slug: dict[str, np.ndarray] = {}
    front_crops: dict[str, np.ndarray] = {}
    coverage: np.ndarray | None = None

    def _splat_mode(mode_id: int):
        """One mode's whole splat route: read + splat each pose, equalize,
        fuse. Modes are independent (own photos, own atlas), so these run
        `_SPLAT_WORKERS` at a time; the results are assembled below in
        `modes_present` order, exactly as the serial loop did — including
        which mode's `cov` becomes the scan's `coverage`."""
        slug, _ = channelmap.CHANNELS[mode_id]
        pairs = []
        pair_poses = []
        front_crop = None
        for pose, uvf in pose_uv.items():
            mi = source.get(pose, {}).get(mode_id)
            if mi is None:
                continue
            tp = time.monotonic()
            img = cv2.imread(str(mi.path))
            tp = _mark("read", tp)
            if img is None:
                continue
            rgb = img[:, :, ::-1]
            if pose == front_pose:
                front_crop, _ = splat.center_crop_square(rgb)
            pairs.append(splat.splat_image(rgb, uvf,
                                           pose_mask[pose], S=ATLAS_S))
            pair_poses.append(pose)
            _mark("splat", tp)
        if not pairs:
            return None
        tp = time.monotonic()
        front_idx = pair_poses.index(front_pose) if front_pose in pair_poses else None
        if front_idx is not None:
            pairs = splat.equalize_exposure(pairs, ref_index=front_idx)
            atlas, cov = splat.fuse_front_primary(pairs, front_idx)
        else:
            pairs = splat.equalize_exposure(pairs)
            atlas, cov = splat.fuse_median(pairs)
        _mark("equalize_fuse", tp)
        return slug, splat.to_u8(atlas), cov, front_crop

    with _ThreadPool(max_workers=max(1, min(len(modes_present), _SPLAT_WORKERS))) as _sx:
        for _res in _sx.map(_splat_mode, modes_present):
            if _res is None:
                continue
            _slug, _atlas_u8, _cov, _front_crop = _res
            if _front_crop is not None:
                front_crops[_slug] = _front_crop
            if coverage is None:
                coverage = _cov
            atlases_raw[_slug] = _atlas_u8
            covered_by_slug[_slug] = _cov > 0

    if coverage is None:
        raise RuntimeError("no mode produced an atlas")
    covered = coverage > 0

    # ── photo-projective override ────────────────────────────────────────────
    # Project the photos THEMSELVES through UV-PnP cameras: the front photo
    # becomes the front texture by construction (validated on a real export:
    # interior SSIM 0.94, 98.5% pixel agreement vs the front photo — the
    # splat+decal path smeared lashes/lips at ~28 px). Fail-open: any error
    # leaves the splat atlases untouched. Applies to EVERY mode — device
    # maps gain the same alignment.
    tp = time.monotonic()
    projective: dict[str, Any] = {"applied": False}
    view_atlases: dict[str, dict[str, Any]] = {}
    valid_texels: np.ndarray | None = None
    camera_failed: dict[str, str] = {}
    try:
        from ai3dskin.texturing import photoproject as pp

        res_pm = o3d.io.read_triangle_mesh(str(result_ply))
        V_pm = np.asarray(res_pm.vertices)
        F_pm = np.asarray(res_pm.triangles).astype(np.int64)
        uv_pm = result_vertex_uvs(assets_dir, F_pm)
        table = pp.texel_table(V_pm, F_pm, uv_pm, ATLAS_S)

        # One camera per pose, fitted independently — and KEPT independent.
        # This used to be a dict comprehension, so the first pose whose fit
        # raised took every other pose, and the whole photo-projective pass,
        # down with it: on one real capture a single unfittable side view
        # left the scan with no view atlas for ANY pose, every layer
        # front-projected and smeared over the side of the head. A pose that
        # cannot be fitted is now dropped and disclosed (`camera_failed`,
        # and `view_poses_dropped` below); every consumer in this pass
        # already skips a pose absent from `cams`. The front pose is the one
        # exception: the forehead extension and the front override are
        # built on its camera, so without it there is no pass to run.
        cams: dict[int, dict[str, Any]] = {}
        for p_, uvf_ in pose_uv.items():
            try:
                cams[p_] = pp.fit_pose_camera(uvf_, pose_mask[p_], uv_pm, V_pm)
            except Exception as e:  # noqa: BLE001 — per pose, disclosed
                camera_failed[str(p_)] = f"{type(e).__name__}: {e}"
                logger.warning("pose camera fit failed — pose dropped",
                               extra={"pose": p_, "error": repr(e)})
        if camera_failed:
            projective["camera_failed"] = camera_failed
        if front_pose not in cams:
            raise RuntimeError(
                f"front pose {front_pose} camera fit failed: "
                f"{camera_failed.get(str(front_pose))}")

        # Forehead extension (viewer mesh only):
        # the template ends mid-forehead; extrude to the hairline so the
        # projective pass textures the full clinical forehead. Fail-open.
        forehead_report: dict[str, Any] = {"applied": False}
        try:
            from ai3dskin.texturing import forehead as fh

            m518_ext = cv2.resize(pose_mask[front_pose].astype(np.float32),
                                  (518, 518))
            V_pm, F_pm, uv_pm, frep = fh.extend_forehead(
                V_pm, F_pm, uv_pm, assets_dir,
                cam=cams[front_pose], face_mask=m518_ext,
                covered=table["covered"])
            table = pp.texel_table(V_pm, F_pm, uv_pm, ATLAS_S)
            forehead_report = {"applied": True, **frep}
        except Exception as e:  # noqa: BLE001 — the base mesh still ships
            logger.warning("forehead extension skipped",
                           extra={"error": repr(e)})
            forehead_report = {"applied": False,
                               "error": f"{type(e).__name__}: {e}"}
        projective["forehead"] = forehead_report

        # The mesh's own texels — the ONLY honest denominator for coverage.
        # Captured here because `table` is final at this point (the forehead
        # extension rebuilds it) and it is local to this try: anything that
        # throws earlier leaves this None and the atlas-relative fallback.
        valid_texels = table["covered"]

        zbufs = {p_: pp.depth_buffer(V_pm, F_pm, cams[p_]) for p_ in cams}

        # NO flow refinement: the rigid projection already lands at ~0.5 px
        # and Farneback between the (blurrier) render and the sharp photo
        # injects texture noise — measured on a real export: no-flow SSIM 0.972
        # vs 0.850 with flow. registration_flow stays available for genuinely
        # misregistered captures.
        front_rgb_mi = source.get(front_pose, {}).get(1)
        flow = None
        crop518 = m518 = None
        if front_rgb_mi is not None and front_pose in cams:
            photo_f = cv2.imread(str(front_rgb_mi.path))[:, :, ::-1].copy()
            crop_f, _ = splat.center_crop_square(photo_f)
            crop518 = cv2.resize(crop_f, (518, 518),
                                 interpolation=cv2.INTER_AREA)
            m518 = cv2.resize(pose_mask[front_pose].astype(np.float32),
                              (518, 518)) > 0.5

        # The fused front-primary atlas, one mode at a time — and the modes do
        # not interact: each reads shared read-only geometry and writes exactly
        # its own `atlases_raw[slug]` / `covered_by_slug[slug]`.
        #
        # Bounded by MEMORY, not cores, and by a wide margin. Each in-flight
        # mode holds three (colour 4096^2x3 f32 + weight 4096^2 f32) pairs =
        # ~805 MB before fusing, so the pool size is what keeps peak RSS inside
        # a 32 GiB host. Three is ~2.4 GB and leaves the rest of the
        # bake room; raising it is a memory decision, not a speed one.
        # ── one projection, two consumers ────────────────────────────────
        # The per-pose GEOMETRY (camera projection, visibility, view angle)
        # is mode-independent, and the per-(pose, mode) photo SAMPLES are
        # needed twice — by the fused pass here and by the per-pose view
        # atlases below, which used to re-read and re-project every pair
        # from scratch. Both are computed once: 3 geometries, then all
        # (pose, mode) samples in one `_SAMPLE_WORKERS` pool. float32, so
        # both consumers see bit-identical colors to the old double
        # computation. Freed right after the view pass.
        # (If flow refinement ever returns, the two passes' flow policies
        # must be reconciled before sharing this cache — the fused pass
        # applies `flow` to the front pose, the view pass never did.)
        geoms = {p_: pp.pose_geometry(table, cams[p_], zbufs[p_]) for p_ in cams}

        sample_cache: dict[tuple[int, int], np.ndarray] = {}

        def _sample_pair(pair: tuple[int, int]):
            pose_, mode_ = pair
            mi_ = source.get(pose_, {}).get(mode_)
            if mi_ is None:
                return None
            img_ = cv2.imread(str(mi_.path))
            if img_ is None:
                return None
            fl_ = flow if pose_ == front_pose else None
            return pair, pp.sample_pose_colors(geoms[pose_], img_[:, :, ::-1].copy(), fl_)

        _pairs_all = [(p_, m_) for p_ in pose_uv if p_ in cams for m_ in modes_present]
        with _ThreadPool(max_workers=max(1, min(len(_pairs_all), _SAMPLE_WORKERS))) as _px:
            for _res in _px.map(_sample_pair, _pairs_all):
                if _res is not None:
                    sample_cache[_res[0]] = _res[1]

        # The natural photo, and ONLY it, is re-lit at the front/side switch
        # line (`photoproject.harmonize_side_to_front`). Every device mode
        # keeps the levels the device measured — the analysis bands some of
        # them at absolute values. What the gain field did is recorded.
        rgb_harmonize: dict[str, float] = {}

        def _fuse_mode(mode_id: int):
            slug, _ = channelmap.CHANNELS[mode_id]
            if slug not in atlases_raw:
                return None
            contribs = []
            order = []
            for pose in pose_uv:
                if pose not in cams:
                    continue
                colors = sample_cache.get((pose, mode_id))
                if colors is None:
                    continue
                cpow = 1.5 if pose == front_pose else 4.0
                contribs.append(pp.pose_contribution(
                    table, geoms[pose], colors, ATLAS_S, cos_power=cpow))
                order.append(pose)
            if not contribs:
                return None
            if front_pose in order:
                fi = order.index(front_pose)
                contribs = splat.equalize_exposure(contribs, ref_index=fi)
                front_pair = contribs[fi]
                side_pairs = [c for i, c in enumerate(contribs) if i != fi]
            else:
                contribs = splat.equalize_exposure(contribs)
                front_pair = contribs[0]
                side_pairs = contribs[1:]
            fused, observed = pp.fuse_projective(
                front_pair, side_pairs,
                fallback=atlases_raw[slug].astype(np.float32),
                harmonize=(slug == "rgb"),
                report=rgb_harmonize if slug == "rgb" else None)
            return slug, np.clip(fused, 0, 255).astype(np.uint8), observed

        def _fuse_mode_guarded(mode_id: int):
            # One unreadable mode must not cost the other thirteen; the fused
            # atlas for it simply stays the splat fallback it already held.
            try:
                return _fuse_mode(mode_id)
            except Exception as e:  # noqa: BLE001
                logger.warning("fused mode skipped",
                               extra={"mode_id": mode_id, "error": repr(e)})
                return None

        n_modes = 0
        with _ThreadPool(max_workers=max(1, min(len(modes_present), _FUSE_WORKERS))) as _ex:
            # The merge happens HERE, single-threaded, so `atlases_raw` is only
            # ever mutated by one thread — the workers return their arrays and
            # touch nothing shared.
            for _res in _ex.map(_fuse_mode_guarded, modes_present):
                if _res is None:
                    continue
                _slug, _fused_u8, _observed = _res
                atlases_raw[_slug] = _fused_u8
                covered_by_slug[_slug] = covered_by_slug[_slug] | _observed
                n_modes += 1

        if rgb_harmonize:
            projective["rgb_seam_harmonize"] = {
                k: round(float(v), 4) for k, v in rgb_harmonize.items()}

        # in-bake acceptance: front-view render vs the actual front photo
        # (interior mask, matched downsample) — the user-facing similarity
        # number, in the summary where it can be watched.
        if crop518 is not None and "rgb" in atlases_raw:
            r518 = _render_518(table, V_pm, F_pm, uv_pm,
                               atlases_raw["rgb"].astype(np.float32),
                               cams[front_pose])
            pm = _parity_metrics(r518, crop518, m518)
            if pm is not None:
                projective["front_ssim"] = pm["ssim"]
                projective["front_agreement_pct"] = pm["agreement_pct"]

        # View-dependent natural layer: per-pose RGB atlases + weights +
        # canonical view directions. A static atlas cannot match side-photo
        # shading (measured: sides 0.58-0.60 SSIM); each pose's OWN atlas
        # hits 0.977/99.2% at its angle — the viewer blends between them by
        # view direction, so every orbit angle approaches its photograph.
        try:
            # EVERY mode gets per-pose atlases, not just RGB. The weight map
            # and the view direction are pure geometry (project_pose derives
            # w_tex from cosang/visibility and never reads the photo), so they
            # are computed ONCE per pose and shared by all that pose's modes —
            # one weight artifact instead of one per mode.
            view_slugs, view_dropped = _view_atlas_plan(modes_present)
            if view_dropped:
                # No silent caps. A trimmed bake looks exactly like a broken
                # one from the viewer — the dropped layers fall back to the
                # fused front-primary atlas and smear at an angle — so the
                # trim has to be visible in the log AND in the artifact blob,
                # not only in whatever env the bake happened to run with.
                logger.warning(
                    "view atlases trimmed by SKIN_VIEW_ATLAS_MODES",
                    extra={"dropped": view_dropped, "kept": view_slugs})
                projective["view_atlas_modes_dropped"] = view_dropped
            slug_to_mode = {channelmap.CHANNELS[m][0]: m for m in modes_present
                            if m in channelmap.CHANNELS}
            # Each pose is a self-contained unit — it reads shared, read-only
            # geometry and writes only its own atlases under its own names — so
            # the three run concurrently instead of one after another. Serial,
            # this was 42 atlases at ~6.6s each: ~205s of wall clock on a box
            # with 8 vCPU, seven of them idle.
            #
            # THREADS, not processes, and that is what makes it cheap:
            # `project_pose` is vectorised NumPy + cv2 end to end, and both
            # release the GIL for work this size — as do the JPEG encode and
            # the file write. A process pool would have to ship the 4096^2 tables
            # and z-buffers to every worker (or fork a CUDA-initialised parent,
            # a hazard of its own) and would treble peak memory for arrays this
            # size. Threads share them for free.
            #
            # Determinism is unaffected: results are keyed by pose and both
            # published fields are `sorted()`, so the blob does not depend on
            # which pose finishes first.
            def _bake_pose(pose: int) -> "tuple[str, dict, dict] | None":
                metrics: dict[str, float] = {}
                per_mode: dict[str, str] = {}
                per_mode_preview: dict[str, str] = {}
                wsm_written: str | None = None
                wsm_preview: str | None = None
                dir_vec: list[float] | None = None
                pose_raw: dict[str, np.ndarray] = {}
                wsm_arr: np.ndarray | None = None
                for slug in view_slugs:
                    mode_id = slug_to_mode.get(slug)
                    colors = sample_cache.get((pose, mode_id)) if mode_id else None
                    if colors is None:
                        continue
                    accv, wv = pp.pose_contribution(
                        table, geoms[pose], colors, ATLAS_S, cos_power=1.0)
                    colv, wsm = pp._soft_color(accv, wv, 6.0)
                    col_u8 = np.clip(colv, 0, 255).astype(np.uint8)
                    # uint8, like the fused path's `atlases_raw` — the derived
                    # layers must come off the SAME bytes the viewer displays,
                    # not an unclipped float that only agrees to within rounding.
                    if slug in ("ppl", "cpl"):
                        pose_raw[slug] = col_u8
                    if wsm_arr is None:
                        wsm_arr = wsm
                    per_mode[slug], cprev = _put_atlas(
                        col_u8, tex_dir / f"atlas_view{pose}_{slug}",
                        output_prefix)
                    if cprev:
                        per_mode_preview[slug] = cprev

                    if wsm_written is None:
                        wmax = float(wsm.max()) or 1.0
                        # The mask is a sigma=6 smoothed coverage field, so its
                        # 1024 tier is visually the same field — and it is the
                        # artifact EVERYTHING waits on (`dir` arrives with it,
                        # and no pose can contribute to the blend without it).
                        wsm_written, wsm_preview = _put_atlas(
                            np.clip(wsm / wmax * 255, 0, 255).astype(np.uint8),
                            tex_dir / f"atlas_view{pose}_w",
                            output_prefix, quality=90, gray=True)
                        # canonical-frame view direction (matches the GLB)
                        Rp, _ = cv2.Rodrigues(cams[pose]["rvec"])
                        campos = -Rp.T @ cams[pose]["tvec"].reshape(3)
                        centroid = V_pm.mean(axis=0)
                        d = campos - centroid
                        d = d / max(np.linalg.norm(d), 1e-12)
                        dir_vec = [round(float(x), 5) for x in d]

                    # Acceptance stays measured against the natural photo —
                    # the device maps have no "photo" to be faithful to. The
                    # photo is re-read here: the sampling pool above decoded
                    # it once and kept only the sampled texels, and this one
                    # extra decode per pose is far cheaper than holding 27
                    # full photos alive for the whole pass.
                    if slug == "rgb":
                        mi_rgb = source.get(pose, {}).get(mode_id)
                        img = cv2.imread(str(mi_rgb.path)) if mi_rgb is not None else None
                    if slug == "rgb" and img is not None:
                        pcrop, _ = splat.center_crop_square(img[:, :, ::-1])
                        pc518 = cv2.resize(pcrop, (518, 518),
                                           interpolation=cv2.INTER_AREA)
                        pmask = cv2.resize(pose_mask[pose].astype(np.float32),
                                           (518, 518)) > 0.5
                        rv = _render_518(table, V_pm, F_pm, uv_pm, colv,
                                         cams[pose])
                        pm_v = _parity_metrics(rv, pc518, pmask)
                        if pm_v is not None:
                            metrics["pose_ssim"] = pm_v["ssim"]
                            metrics["pose_agreement_pct"] = pm_v["agreement_pct"]

                # A pose whose weight field is empty SAW NOTHING: its camera
                # fit put every texel out of frame, behind the depth buffer or
                # facing away, so `project_pose` returned all-zero weights.
                #
                # Emitting it anyway is what makes a failed pose invisible.
                # The atlas files exist, so the viewer counts the slot as a
                # contributing pose — `viewCoverageOf`'s `poseServes` can only
                # check that a weight URL is THERE, never that it carries
                # weight. Worse, the derived block below then throws on the
                # empty mask and is swallowed, so this pose alone loses spec /
                # normal / brown_ours / red_ours; because a slug counts only
                # when EVERY pose serves it, that demotes all four to
                # front-projected for the whole scan — correct head-on,
                # smeared at a profile. Measured on a real scan: pose 1
                # wrote a 4096² weight map that was 0.0% non-zero (healthy
                # poses run 22-28%) and its four derived layers were missing
                # while poses 0 and 2 carried all 13 modes.
                #
                # A pose that contributes nothing is not a pose. Returning
                # None here drops it from `view_atlases` through the path the
                # caller already has for a pose that failed outright.
                if not _pose_contributes(wsm_arr):
                    logger.warning(
                        "view atlas pose contributed no weight",
                        extra={"pose": pose,
                               "cam_rms_px": round(float(cams[pose]["rms"]), 2)})
                    return None

                # Derived layers are per-texel functions of PPL/CPL,
                # so they can be derived per POSE as well — otherwise the four
                # computed layers would keep the smeared front-primary look at
                # an angle while every photo layer got sharp. Coverage comes
                # from THIS pose's weight: normalizing chromophores over the
                # fused mask would take percentiles across texels this pose
                # never saw, which shifts the colour of the ones it did.
                if pose_raw:
                    try:
                        # `float(x) or 1.0` would read a genuine 0.0 max as
                        # 1.0 and threshold at 0.02 over an all-zero field.
                        # The guard above means max is > 0 by here, so the
                        # fallback is only reachable via a NaN max.
                        wmax_p = float(wsm_arr.max())
                        cov_p = wsm_arr > (0.02 * (wmax_p if wmax_p > 0 else 1.0))
                        # Same table, same code as the fused set below — see
                        # _derived_atlases for why this is not inlined twice.
                        for name, u8 in _derived_atlases(pose_raw, cov_p).items():
                            per_mode[name], dprev = _put_atlas(
                                u8, tex_dir / f"atlas_view{pose}_{name}",
                                output_prefix)
                            if dprev:
                                per_mode_preview[name] = dprev
                    except Exception as e:  # noqa: BLE001 — photo layers still ship
                        logger.warning("per-pose derived atlases skipped",
                                       extra={"pose": pose, "error": repr(e)})

                if not per_mode or wsm_written is None:
                    return None
                entry = {
                    # `full` stays the natural layer so a viewer built before
                    # per-mode atlases keeps working unchanged.
                    "full": per_mode.get("rgb") or next(iter(per_mode.values())),
                    "weight": wsm_written,
                    "dir": dir_vec or [0.0, 0.0, 1.0],
                    "modes": per_mode,
                    # 1024 tier of the two above. Additive and OPTIONAL at
                    # every consumer: omitted when the encode failed, and
                    # absent entirely on every bake older than this
                    # generation, so a viewer pairs whichever it is handed.
                    **({"modes_preview": per_mode_preview} if per_mode_preview else {}),
                    **({"weight_preview": wsm_preview} if wsm_preview else {}),
                }
                return str(pose), entry, metrics

            def _bake_pose_guarded(pose: int):
                # One bad pose must not cost the other two. The old loop sat
                # under a try that dropped EVERY view atlas on any error;
                # per-pose isolation is strictly better and matches how the
                # rest of this function fails.
                try:
                    return _bake_pose(pose)
                except Exception as e:  # noqa: BLE001
                    logger.warning("view atlas pose skipped",
                                   extra={"pose": pose, "error": repr(e)})
                    return None

            _poses = [p for p in pose_uv if p in cams]
            with _ThreadPool(max_workers=max(1, min(len(_poses), _VIEW_ATLAS_WORKERS))) as _ex:
                for _res in _ex.map(_bake_pose_guarded, _poses):
                    if _res is None:
                        continue
                    _key, _entry, _metrics = _res
                    view_atlases[_key] = _entry
                    if "pose_ssim" in _metrics:
                        projective.setdefault("pose_ssim", {})[_key] = _metrics["pose_ssim"]
                        projective.setdefault("pose_agreement_pct", {})[_key] = \
                            _metrics["pose_agreement_pct"]

            # ~50 MB per (pose, mode) pair; nothing reads them after this.
            sample_cache.clear()
            projective["view_atlases"] = sorted(view_atlases)
            projective["view_atlas_modes"] = sorted(
                {m for v in view_atlases.values() for m in v["modes"]})
            # Which poses did NOT make it, and with what camera fit. A dropped
            # pose is the difference between a scan textured from three angles
            # and one textured from two, so it must survive into the bake
            # record — the failure it replaces was silent, and `poses_used`
            # below counts SPLAT poses, which stays 3 either way.
            # Over every pose the export had, not just the ones that reached
            # the bake: a pose whose CAMERA failed never entered `_poses`, and
            # the reader of this record needs one list of what is missing.
            _dropped = sorted(str(p) for p in pose_uv if str(p) not in view_atlases)
            if _dropped:
                projective["view_poses_dropped"] = _dropped
                logger.warning("view atlas poses dropped",
                               extra={"poses": _dropped,
                                      "kept": sorted(view_atlases)})
        except Exception as e:  # noqa: BLE001 — static atlas still ships
            logger.warning("view atlases skipped", extra={"error": repr(e)})
            view_atlases = {}

        projective["applied"] = n_modes > 0
        projective["modes"] = n_modes
        projective["cam_rms_px"] = {str(p_): round(c["rms"], 2)
                                    for p_, c in cams.items()}
    except Exception as e:  # noqa: BLE001 — the splat atlases still ship
        logger.warning("photo-projective skipped", extra={"error": repr(e)})
        projective = {"applied": False, "error": f"{type(e).__name__}: {e}"}
        if camera_failed:
            projective["camera_failed"] = camera_failed
    tp = _mark("projective", tp)

    # ── closed-eye decal (protocol prior): real front-photo eye patches ──────
    # replace the splat's least-trustworthy region BEFORE derived maps and
    # fill consume it. Fail-open: a skipped decal is disclosed, never fatal.
    tp = time.monotonic()
    decal_mask = np.zeros((ATLAS_S, ATLAS_S), bool)
    decal_report: dict[str, Any] = {"applied": 0, "reason": "skipped"}
    if projective.get("applied"):
        # The projective pass IS the photo, everywhere the photo sees —
        # local decal fits (28 px-residual smears) are superseded.
        decal_report = {"applied": 0, "reason": "superseded by photo-projective"}
    else:
        try:
            from ai3dskin.recon import topology as er
            from ai3dskin.texturing.flame_uv import result_vertex_uvs as _rvu

            res_pre = o3d.io.read_triangle_mesh(str(result_ply))
            F_pre = np.asarray(res_pre.triangles).astype(np.int64)
            loops = er.closure_loops_in_result(assets_dir, F_pre)
            uv_pre = _rvu(assets_dir, F_pre)
            # The mouth gets the SAME photo decal as the eyes: the UV predictor is
            # equally unreliable at the lips (seen in review: smeared
            # inner-mouth pixels landed across the closed lips).
            ring_uvs = [uv_pre[loops["left_eye"]], uv_pre[loops["right_eye"]],
                        uv_pre[loops["mouth"]]]
            decal_mask, decal_report = eyedecal.apply_decals(
                atlases_raw, ring_uvs, pose_uv[front_pose], pose_mask[front_pose],
                front_crops, ATLAS_S)
        except Exception as e:  # noqa: BLE001 — smeared eyes beat a sunk texture
            logger.warning("eye decal skipped", extra={"error": repr(e)})
            decal_report = {"applied": 0, "reason": f"{type(e).__name__}: {e}"}
    tp = _mark("eye_decal", tp)

    # ── fill: decal texels count as observed — extrapolated photo beats
    # inpainted smear, and TELEA must not overwrite the paste ────────────────
    # Per-mode and independent, like the splat route above — and previously
    # the same serial shape (34 s of a 312 s bake for nine calls).
    def _fill_mode(item):
        slug, raw = item
        return slug, fill_uncovered(raw, covered_by_slug[slug] | decal_mask)
    with _ThreadPool(max_workers=max(1, min(len(atlases_raw), _SPLAT_WORKERS))) as _fx:
        for _slug, _filled in _fx.map(_fill_mode, list(atlases_raw.items())):
            atlases_u8[_slug] = _filled
    _mark("fill", tp)

    # ── derived maps: material + our chromophores ────────────────────────────
    # Reads atlases_raw (pre-fill), not atlases_u8 — the chromophore
    # normalisation must not see inpainted texels. Same call the per-pose block
    # above makes, so the two sets can never carry different layers.
    tp = time.monotonic()
    atlases_u8.update(_derived_atlases(atlases_raw, covered))

    tp = _mark("derived", tp)

    # ── encode + write atlases ───────────────────────────────────────────────
    atlas_uris: dict[str, dict[str, str]] = {}
    for slug, u8 in atlases_u8.items():
        paths = write_atlas(u8, tex_dir / f"atlas_{slug}")
        atlas_uris[slug] = {
            "full": outputs.put_file(Path(paths["full"]), output_prefix,
                                     f"{TEX}/atlas_{slug}.jpg",
                                     content_type="image/jpeg"),
            "preview": outputs.put_file(Path(paths["preview"]), output_prefix,
                                        f"{TEX}/atlas_{slug}_preview.jpg",
                                        content_type="image/jpeg"),
        }

    tp = _mark("encode_upload", tp)

    cov_png = tex_dir / "coverage.png"
    cv2.imwrite(str(cov_png), (np.clip(coverage, 0, 3) * 85).astype(np.uint8))
    cov_uri = outputs.put_file(cov_png, output_prefix, f"{TEX}/coverage.png",
                               content_type="image/png")

    # ── textured glb + posters (rgb layer as the carrier) ────────────────────
    res = o3d.io.read_triangle_mesh(str(result_ply))
    V = np.asarray(res.vertices)
    F = np.asarray(res.triangles).astype(np.int64)
    F_base = F   # canonical frame must come from the PINNED topology
    # Canonical orientation for everything VIEWER-facing: face toward +Z,
    # eyes-over-mouth up — the raw BA gauge made orbiting fight the user.
    # result.ply itself stays in the recon frame (science artifacts do not
    # move); fail-open like every cosmetic stage.
    oriented = False
    try:
        from ai3dskin.recon.topology import canonical_face_frame

        R_face, c_face = canonical_face_frame(V, F_base, assets_dir)
        # The viewer mesh may be the forehead-EXTENDED one; the frame from
        # the base topology applies unchanged (rotation only).
        if projective.get("applied") and projective.get("forehead", {}).get("applied"):
            V, F = V_pm, F_pm
        V = (V - c_face) @ R_face
        oriented = True
        # view-atlas directions follow the mesh into the canonical frame
        for _va in view_atlases.values():
            dv = np.asarray(_va["dir"]) @ R_face
            _va["dir"] = [round(float(x), 5) for x in dv]
    except Exception as e:  # noqa: BLE001
        logger.warning("canonical orientation skipped", extra={"error": repr(e)})
    if projective.get("applied") and projective.get("forehead", {}).get("applied"):
        uv_vertex = uv_pm
    else:
        uv_vertex = result_vertex_uvs(assets_dir, F)
    carrier = atlases_u8["rgb"] if "rgb" in atlases_u8 else next(iter(atlases_u8.values()))
    glb_local = textured_glb(V, F, uv_vertex, carrier, tex_dir / "mesh_premium.glb")
    glb_uri = outputs.put_file(glb_local, output_prefix, f"{TEX}/mesh_premium.glb",
                               content_type="model/gltf-binary")
    # render_posters' fixed cameras sit near matplotlib's x-y plane with +Z
    # as screen-up; the canonical face looks along +Z with +Y up, so cycle
    # the axes (face z,x,y → plot x,y,z) to put the face in front of them.
    # Cyclic permutation: det +1, no mirroring. The pre-canonical gauge only
    # ever framed the face by luck — one test run's posters showed the back
    # of the shell.
    V_poster = V[:, [2, 0, 1]] if oriented else V
    poster_uris = [
        outputs.put_file(p, output_prefix, f"{TEX}/{p.name}",
                         content_type="image/png")
        for p in render_posters(V_poster, F, uv_vertex, carrier, tex_dir / "posters")
    ]
    _mark("glb_posters", tp)
    logger.info("texture phases", extra={"phase_s": {k: round(v, 1) for k, v in phase.items()}})

    return {
        "version": TEXTURE_PIPELINE_VERSION,
        "engine": "vggt",
        "mesh": glb_uri,
        "atlases": atlas_uris,
        "view_atlases": view_atlases,
        "coverage": cov_uri,
        "posters": poster_uris,
        "qc": {
            "poses_used": sorted(pose_uv),
            "modes_present": modes_present,
            # Share of the MESH covered by photographs — what a consumer
            # reads a coverage percentage as (e.g. a low-coverage warning
            # gated at 60%).
            #
            # It used to be `covered.mean()`: the share of the whole 4096²
            # ATLAS IMAGE. The UV islands only occupy ~34% of that square, so
            # the number had a CEILING of ~34 and could never once reach the
            # 60% threshold. Every scan reported ~31% and every scan was
            # badged poorly-covered — measured across all baked scans: 31.3,
            # 31.0, 31.3. A warning that fires on 100% of scans carries no
            # signal, and this one sat next to a mesh whose surface was in
            # fact 92.1% covered.
            #
            # Falls back to the atlas-relative figure only when the projective
            # pass never built a texel table, which is the same condition that
            # already costs this bake its per-pose atlases.
            "coverage_pct": round(float(
                covered[valid_texels].mean() if valid_texels is not None
                and bool(valid_texels.any()) else covered.mean()) * 100, 1),
            "coverage_basis": ("mesh" if valid_texels is not None
                               and bool(valid_texels.any()) else "atlas"),
            "atlas_size": ATLAS_S,
            "phase_s": {k: round(v, 1) for k, v in phase.items()},
        },
        "provenance": {
            "source": "vggt",
            "scale": "relative",
            "maps": "relative",
            "eye_region": (eye_info or {}).get("policy", "raw"),
            "eye_texture": decal_report,
            "projective": projective,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
