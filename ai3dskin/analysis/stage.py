# SPDX-License-Identifier: Apache-2.0
"""Pipeline analysis stage — wires zonefit + concerns + severity into the
per-scan payload. Runs AFTER a texture bake succeeds, in the
SAME process, reading the same `recon_dir`/multi-channel inputs `recon.texture.bake`
already consumed (see module docstrings there for the on-disk layout this
reads: `recon_dir/mask/{stem}.npy`, `recon_dir/parts/{stem}.npz`, the staged
export scanned via `texturing.channelmap.scan_export`).

FAIL-OPEN CONTRACT: `run_analysis` never
raises. Any exception anywhere in the pipeline is caught and turned into
`{"analysis_version": ANALYSIS_VERSION, "status": "failed", "error": str(e)[:500]}` — a
texturing success must never be sunk by an analysis bug.

Two resolution spaces meet here and the whole module is organized around
keeping them straight:
  - zone-fitting (`texturing.zonefit`) runs on the 518x518 SQUARE-CROP grid
    the recon preprocessing already produced (mask + the 7 part-probability
    channels) — the same grid the upstream VGGTFace preprocessing writes
    (driven by `ai3dskin.upstream.preprocess`).
  - concern metrics (`analysis.concerns`) and overlays need PHOTO-space
    pixels — the original, full-resolution, non-square device exports (the
    committed fixtures are 3036x4024) — because that is what a photo-space
    overlay and a raw-value calibrated against real crops both mean.
`_project_to_photo` is the one place that bridges them: resize the 518-space
mask up to the photo's OWN center-crop square (byte-identical crop geometry
to `texturing.splat.center_crop_square`/the upstream VGGTFace preprocess,
reused directly — never reimplemented) and place it at that square's offset
in the full photo canvas. Everywhere outside that one function, "which space
is this array in" is decidable from its name (`*_518` vs `*_photo`).

Pose-role heuristic (subject-left/right for the SIDE captures — not to be
confused with zonefit's own OWN-photo left/right convention, which already
handles bilateral zones WITHIN one view): the 3-pose capture protocol's
Staged view ids (0 / "(1)" / "(2)") carry no fixed left/right meaning — scale
estimation already established (see `ai3dskin/recon/scale.py`) that pose
ORDER cannot be trusted and the front pose must be picked from image content
instead. The same is true of the two side poses. This module extends that
principle: it never reads pose IDs as "the second capture is the left one" —
it looks at what `fit_zones` already measured. A pose whose OWN cheek_left +
jaw_left coverage beats its cheek_right + jaw_right coverage is showing more
of the subject's left side, so it becomes the "left" role (whichever of the
two side poses does NOT win that comparison becomes "right", chosen jointly
to maximize the total left+right coverage across both — see
`_assign_side_roles`). This reuses a number `fit_zones` already computed
instead of inventing a new signal, and degrades exactly like every other
zone-fit rule: with only one side pose captured, that pose is assigned
whichever single role it fits better and the other role is simply absent
(its zones become insufficient_data through `zonefit.aggregate_coverage`'s
existing missing-pose branch — no special-casing needed here).

ALL NINE CONCERNS run here. The 5 legacy ones go through
`concerns.compute_zone_metrics` -> `severity.assemble_payload`'s banding as
they always have; the 4 newer ones (`pigment`, `uv_spots`, `porphyrin`,
`acne`) go through `concerns.compute_new_concern_payloads` on the same
per-pose inputs and are merged by `concerns.merge_new_concern_payloads`
(which owns the cross-pose rule — see its own section header). Both halves
also carry the concern definition's 7-field provenance envelope now, so a consumer can
tell "measured and good" from "never measured" for every one of the nine
without inferring it from whether a number happens to be present.

The four run with NO metric scale, NO real pixel->UV map and NO mesh:
`px_per_mm`/`uv_per_mm` are photo-raster and UV-atlas scales this stage has
neither of (`metric_scale` is the MESH's mm-per-unit factor, a different
quantity — feeding it in would silently pin every physical-size gate to a
wrong number). Each module's own documented degradation applies: units stay
`relative`, acne's elevation-dependent subtypes read `unknown` behind its
own `no_mesh_geometry` flag. Wiring real scales in later is additive to the
call in `_run`, not a redesign.

KNOWN v1 LIMITATION (documented, not silently dropped): `norm_scale_ipd_px`
is never computed here, so pores/wrinkles detection runs at native photo
pixel scale rather than IPD-normalized scale (`analysis.concerns`' own
docstring already documents this as the expected v1 state — "every
unit/fixture test today, since zone-fitting owns landmark extraction").
Computing it would mean duplicating `zonefit`'s internal channel-threshold
logic here; left for a follow-up that exposes eye centroids from `zonefit`
directly rather than recomputing them from a second, potentially-diverging
copy of the threshold rule.

`measurements` (`analysis.measure.compute_measurements`): the
recon mesh — `recon_dir/result.ply`, the same file `recon.texture.bake` reads
under the `result_ply` name (`recon_dir` IS `recon.texture.bake`'s `BASE_PATH`,
per this module's own docstring above) — is only ever locatable here by
that fixed relative path, since `run_analysis` isn't handed `result_ply`
directly. Oriented into the canonical frame with the same
`recon.topology.canonical_face_frame` transform `recon.texture.bake` applies to its
viewer GLB (never the raw recon-frame mesh — `measure`'s whole landmark
scheme assumes +Y up/+Z out), using `VGGTFACE_DIR/assets` the same way
`ai3dskin/upstream.py::vggtface_dir` resolves it (reimplemented as a
one-liner here rather than imported, to keep this module import-light and
avoid a dependency on the engine layer). Eye/mouth rings come from
`ai3dskin.recon.part_tables.build` when it succeeds (needs the same pinned
assets plus `open3d`); `_compute_measurements` degrades to `None` on ANY
failure along this chain (missing mesh, missing assets, degenerate
geometry) — the mesh being absent locally (no GPU/weights, per this repo's
own test convention) is the expected everyday case, not an error.
"""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor as _ThreadPool
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ai3dskin.analysis import concerns as concerns_lib
from ai3dskin.analysis import lesions
from ai3dskin.analysis import pores as pores_lib
from ai3dskin.analysis import severity
from ai3dskin.analysis import wrinkles as wrinkles_lib
from ai3dskin.texturing import channelmap
from ai3dskin.texturing import zonefit
from ai3dskin.texturing.splat import center_crop_square
from ai3dskin.texturing.zones import zone_manifest

# One worker per pose by default — the device shoots three and the service has
# 8 vCPU. Threads rather than processes: the concern detectors are OpenCV and
# NumPy over photo-sized arrays, both of which drop the GIL, and the per-pose
# inputs (mode images, masks) are far too big to want to pickle three ways.
_ANALYSIS_WORKERS = max(1, int(os.environ.get("SKIN_ANALYSIS_WORKERS", "3")))

logger = logging.getLogger(__name__)

# Modes concern metrics / overlays ever read (texturing.channelmap.CHANNELS ids):
# rgb, cpl, ppl, bw_texture, red, brown + uv (8, the ONLY source for
# `uv_spots` and `porphyrin` — a scan whose export has no channel `uv` reports
# those two honestly absent, which is the whole point of loading it here
# rather than leaving them permanently unmeasured). red_heat/pigment (6/9)
# stay unused: no concern module reads them.
NEEDED_MODES: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 8)
# "rb"/"lb" (brows) + "llip"/"ulip" (lips) were the original fix for the
# known brows/lashes latch bug, but "lashes" never actually got a part key
# of its own here — "re"/"le" (eyes, which is where lash pixels live in the
# 518 parser's own vocabulary, texturing/zonefit.py::PART_KEYS) were left
# out. Confirmed live on a real render: closed-eye lash pixels are exactly
# as dark as brow hair, so the brown-patch detector latched onto both
# eyelids the same way it used to latch onto the brows. "imouth" (the oral
# cavity, distinct from the lip vermillion border already excluded via
# llip/ulip) is the same failure mode when the mouth is even slightly
# open — a dark opening is not a pigment finding either.
EXCLUDE_PART_KEYS: tuple[str, ...] = ("rb", "lb", "re", "le", "llip", "ulip", "imouth")
PART_THRESHOLD = 0.5   # matches zonefit.fit_zones' own default channel threshold


def run_analysis(
    *,
    recon_dir: Path,
    photos_dir: Path,
    channels_dir: Path | None,
    output_prefix: str,
    work_dir: Path,
    storage_put: Callable[..., str],
    front_pose: int | None = None,
    texture_set: dict[str, Any] | None = None,
    engine: str = "vggt",
    scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zone-fit every captured pose, score concern metrics on each zone's
    primary pose, bake per-pose overlay masks, and assemble the full
    analysis payload (`analysis.severity.assemble_payload`'s contract).

    `recon_dir` is the engine's BASE_PATH (`mask/*.npy`, `parts/*.npz` —
    the same tree `recon.texture.bake` reads `uv/`/`mask/` from). `photos_dir`/
    `channels_dir` are the same pair `recon.texture.bake` takes: the mesh-input
    photo folder and, when available, the full 9-mode device export.
    `storage_put` mirrors `ai3dskin.outputs.put_file`'s signature — callers pass
    that function directly; tests pass a recording stub.  `front_pose`
    mirrors `recon.texture.bake`'s own parameter (typically
    `scale_block.get("front_pose")`) — when absent or not among the
    discovered poses, the SAME fallback `recon.texture.bake` uses applies here
    (the pose whose face mask covers the most), so "front" means the same
    photo on both paths. `scale` mirrors `recon.scale.estimate`'s return block
    (typically the caller's own `scale_block`) — gates `measurements.
    distances_mm` per module docstring's "measurements" section; absent by
    default so existing callers keep working unchanged until the
    orchestrator wires it through.

    Never raises — see module docstring's fail-open contract.
    """
    try:
        return json_safe(_run(
            recon_dir=recon_dir, photos_dir=photos_dir, channels_dir=channels_dir,
            output_prefix=output_prefix, work_dir=work_dir, storage_put=storage_put,
            front_pose=front_pose, texture_set=texture_set, engine=engine,
            metric_scale=scale))
    except Exception as e:  # noqa: BLE001 — fail-open by contract
        logger.warning("analysis stage failed", extra={"error": repr(e)})
        return {"analysis_version": severity.ANALYSIS_VERSION, "status": "failed",
                "error": f"{type(e).__name__}: {e}"[:500]}


def json_safe(obj: Any) -> Any:
    """Recursively coerce an analysis block into something `json.dumps` accepts.

    What this block IS, the moment it leaves here, is a wire payload: it rides
    the recon summary into the run report. Nothing enforced that, and the
    first real capture to actually produce lesions died on it —
    `concerns.merge` puts frozen `Lesion` dataclasses in `merged["lesions"]`,
    serializing the report raised `TypeError: Object of type Lesion is not
    JSON serializable`, and a reconstruction whose mesh and textures were
    already written was left stranded at `processing` forever.

    numpy scalars are handled for the same reason and are the likelier next
    offender: every one of `Lesion`'s float fields is computed by cv2/numpy,
    so `area`/`intensity`/`confidence` arrive as `np.float32` — which
    `dataclasses.asdict` faithfully preserves and `json` also refuses.
    """
    import dataclasses

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):      # np.float32, np.int64, np.bool_, …
        return obj.item()
    return obj


def unavailable(reason: str) -> dict[str, Any]:
    """The standard failed-shape block for a path that never attempts
    analysis at all (v1: a reconstruction path with no parser outputs,
    which this release does not ship)."""
    return {"analysis_version": severity.ANALYSIS_VERSION, "status": "failed", "error": reason}


# ── internals ────────────────────────────────────────────────────────────


def _run(*, recon_dir: Path, photos_dir: Path, channels_dir: Path | None,
          output_prefix: str, work_dir: Path, storage_put: Callable[..., str],
          front_pose: int | None, texture_set: dict[str, Any] | None,
          engine: str, metric_scale: dict[str, Any] | None) -> dict[str, Any]:
    recon_dir = Path(recon_dir)
    source = channelmap.scan_export(channels_dir if channels_dir else photos_dir)

    stems = _discover_stems(recon_dir)
    if not stems:
        raise RuntimeError(f"no zone-fittable poses under {recon_dir} "
                            "(missing mask/parts)")

    face_masks_518: dict[int, np.ndarray] = {}
    parts_518: dict[int, dict[str, np.ndarray]] = {}
    per_pose_fits: dict[int, dict[str, zonefit.ZoneFit]] = {}
    eye_sources: dict[int, str] = {}
    assets_dir = _default_assets_dir()
    for pose, stem in stems.items():
        mask = np.load(recon_dir / "mask" / f"{stem}.npy") >= PART_THRESHOLD
        parts = _load_parts(recon_dir / "parts" / f"{stem}.npz")
        uv_path = recon_dir / "uv" / f"{stem}_uv.npy"
        uv_field = np.load(uv_path) if uv_path.is_file() else None
        # Eyes from the template through this pose's UV field (see the
        # "protocol-robust eye geometry" section): the parser has none on a
        # closed eye, and the protocol closes them. Replaces the channels
        # for zonefit AND for `_exclude_mask_518`, so the zones and the
        # detectors' eyelid/lash exclusion agree on where the eyes are.
        parts, eye_sources[pose] = _resolve_eye_channels(
            parts, mask, uv_field, assets_dir, PART_THRESHOLD)
        face_masks_518[pose] = mask
        parts_518[pose] = parts
        per_pose_fits[pose] = zonefit.fit_zones(mask, parts, threshold=PART_THRESHOLD)
    logger.info("zone eye geometry", extra={"sources": {str(k): v for k, v in eye_sources.items()}})

    role_to_pose = _assign_roles(per_pose_fits, face_masks_518, front_pose)
    front_pose_resolved = role_to_pose["front"]

    # ── the photo-raster scale ───────────────────────────────────────────
    #
    # `metric_scale["k_mm_per_px"]` is mm per pixel of the FRONT photo at full
    # resolution, from `texturing/scale.py`'s chin-cup + forehead-bracket
    # chain. Until now it stopped at texturing, so every detector fell back to
    # `lesions._effective_px_per_mm`'s nominal 150 mm face and reported
    # `units: "relative"` — no pore diameters, no `density_per_cm2`, no size
    # classes, on every scan ever analysed.
    #
    # FRONT POSE ONLY, and that restriction is the whole correctness argument:
    # the camera is fixed, so the two side captures put the cheek at a
    # different distance and the same constant would over-report their sizes.
    # A pose we cannot scale keeps `None` and degrades exactly as it does
    # today — never a fabricated millimetre.
    #
    # NOT `factor_mm_per_unit`. That is the MESH's mm-per-unit, a different
    # quantity in a different domain; feeding it here would silently pin every
    # physical-size gate to a wrong number, which is the trap this module's own
    # docstring already warns about.
    def _px_per_mm_for_pose(pose: int) -> float | None:
        if metric_scale is None or pose != front_pose_resolved:
            return None
        k = metric_scale.get("k_mm_per_px")
        try:
            k = float(k)
        except (TypeError, ValueError):
            return None
        if not (k > 0) or not math.isfinite(k):
            return None
        return 1.0 / k

    def _scale_source_for_pose(pose: int) -> str:
        """Per-zone provenance (which scale tier applied). `fixture` and
        `nominal_ipd` are the two tiers `texturing/scale.py` can produce;
        `nominal` is the 150 mm-face fallback a side pose still uses."""
        if _px_per_mm_for_pose(pose) is None:
            return "nominal"
        return str((metric_scale or {}).get("scale_source") or "fixture")

    zone_fits_by_role = {role: per_pose_fits[pose] for role, pose in role_to_pose.items()}
    aggregated = zonefit.aggregate_coverage(zone_fits_by_role)
    pose_map = zonefit.primary_pose_map()

    # Computed ONCE, atlas-space, ahead of the per-pose loop below (which is
    # where it is actually spent) — not beside the OTHER `_load_result_mesh`
    # call further down this file, which is metric-gated for a different
    # purpose (wrinkle length) and runs AFTER every pose has already been
    # analysed. None whenever the recon has no `result_raw.ply` — always the
    # case here, since no mesh post-process that moves vertices is shipped in
    # this release — and every consumer below already treats a missing
    # exclusion source as "nothing extra to exclude", never an error.
    synthetic_geometry_atlas = _synthetic_geometry_atlas_mask(recon_dir, WRINKLE_ATLAS_SIZE)

    # ── per-pose photo geometry + concern metrics + overlays ──────────────
    pose_geom: dict[int, dict[str, Any]] = {}
    metrics: dict[str, dict[str, float]] = {c: {} for c in concerns_lib.CONCERNS}
    overlays_uris: dict[str, dict[str, Any]] = {}
    # One entry per pose that actually scored zones — merged after the loop
    # by `analysis.concerns` (which owns the merge rule; see its own
    # "cross-pose merge" section for why zones union but face aggregates
    # are recomputed).
    legacy_prov_per_pose: list[dict[str, Any]] = []
    new_concerns_per_pose: list[dict[str, Any]] = []
    pore_metrics_per_pose: list[dict[str, Any]] = []
    wrinkle_lines_2d_per_pose: dict[int, list[Any]] = {}

    # Per-pose concern work — the heaviest block in the whole job (measured on
    # a deployed run at 126s + 142s + 304s, strictly serial, on an 8-vCPU
    # machine). The
    # poses share only read-only inputs, so they run concurrently.
    #
    # Results are collected and merged BELOW, in `stems` order, rather than
    # written into the shared accumulators from inside the threads. That is
    # what makes the output independent of which pose finishes first: the merge
    # rules downstream (`merge_new_concern_payloads`, the legacy provenance
    # merge) take lists, and a list built in completion order is a different
    # input from one built in pose order. Deterministic by construction beats
    # auditing every downstream merge for order-sensitivity.
    def _analyse_pose(pose: int) -> dict:
        out: dict = {"overlays": {}, "metrics": {}, "geom": None,
                     "legacy_prov": None, "new_concerns": None, "pore_metrics": None,
                     "wrinkle_lines_2d": None,
                     # Which scale tier scaled THIS pose. Recorded per
                     # pose because a scan is mixed by construction: zones are
                     # assigned to a primary pose permanently, so a face with
                     # side captures always has metric and nominal zones side
                     # by side.
                     "scale_source": "nominal"}
        mode_images = _load_mode_images(source.get(pose, {}))
        if not mode_images:
            return out
        any_img = next(iter(mode_images.values()))
        photo_shape = any_img.shape[:2]
        _, origin = center_crop_square(any_img)
        scale = origin[2] / face_masks_518[pose].shape[0]
        out["geom"] = {"shape": photo_shape, "origin": origin, "scale": scale}

        face_mask_photo = _project_to_photo(face_masks_518[pose], photo_shape, origin)

        overlay_masks = concerns_lib.detect_overlays(mode_images, face_mask_photo)
        for concern, m in overlay_masks.items():
            out["overlays"][concern] = _upload_overlay(
                m, pose, concern, work_dir, output_prefix, storage_put)

        zids_here = [zid for zid, role in pose_map.items()
                     if zid != "neck" and role_to_pose.get(role) == pose]
        if not zids_here:
            return out
        zone_masks_photo = {
            zid: _project_to_photo(aggregated[zid].mask, photo_shape, origin)
            for zid in zids_here
        }
        # This pose's OWN fit of the zones the other poses score. The finding
        # layers (red areas, brown spots, UV spots) read it: each detects over
        # the whole face in one pass and attributes each finding to its
        # majority zone, so it needs to know which findings belong to a zone
        # another pose reports (and leave them to that pose, whole) — see
        # `lesions.attribute_to_zones`.
        foreign_zone_masks_photo = {
            zid: _project_to_photo(fit.mask, photo_shape, origin)
            for zid, fit in (per_pose_fits.get(pose) or {}).items()
            if zid not in zone_masks_photo and zid != "neck"
            and fit.mask is not None and np.asarray(fit.mask).any()
        }
        exclude_518 = _exclude_mask_518(parts_518[pose], face_masks_518[pose].shape)
        # Fabricated geometry (closed-eye/mouth completion) unions in here
        # too — a DIFFERENT reason from the part-label exclusion just above
        # (that one is "hair/vermilion, not skin"; this one is "never
        # observed at all"), so both apply together rather than either
        # replacing the other. None on any pose with no `uv/{stem}_uv.npy`
        # (the same recon-time field `_pixel_to_uv_for_pose` reads below) or
        # no `synthetic_geometry_atlas` at all — both already fold in as a
        # no-op via `|` on a same-shaped zeros array.
        stem_here = stems.get(pose)
        uv_path_here = Path(recon_dir) / "uv" / f"{stem_here}_uv.npy" if stem_here else None
        synthetic_518 = None
        if uv_path_here is not None and uv_path_here.is_file():
            uv_field_here = np.load(uv_path_here)
            # Same defensive resize `_scatter_518_to_atlas` already applies to
            # this exact field elsewhere in this module — its native
            # resolution is not guaranteed to match `face_masks_518`'s.
            if uv_field_here.shape[:2] != exclude_518.shape:
                import cv2
                uv_field_here = cv2.resize(
                    uv_field_here.astype(np.float32),
                    (exclude_518.shape[1], exclude_518.shape[0]),
                    interpolation=cv2.INTER_LINEAR)
            synthetic_518 = _synthetic_geometry_518(synthetic_geometry_atlas, uv_field_here)
        # The wrinkle pass gets the PART exclusion only. The fabricated-
        # geometry mask is a 3D-provenance concern; the periorbital zones are
        # `texture_only` precisely because their texture is trustworthy —
        # the scan-level atlas path below makes the same call, and unioning
        # it there once deleted 99% of the crow's-feet region.
        wrinkle_exclude_photo = _project_to_photo(exclude_518, photo_shape, origin)
        if synthetic_518 is not None:
            exclude_518 = exclude_518 | synthetic_518
        exclude_photo = _project_to_photo(exclude_518, photo_shape, origin)
        # Real atlas UV per lesion centroid when this pose has a recon-time
        # UV field on disk; None (the honest photo-frame approximation)
        # otherwise. Computed once per pose and threaded to every detector
        # below that accepts it — see `_pixel_to_uv_for_pose`'s docstring.
        pixel_to_uv = _pixel_to_uv_for_pose(recon_dir, stems.get(pose), origin)
        pose_metrics = concerns_lib.compute_zone_metrics(
            mode_images, zone_masks_photo, face_mask_photo, exclude_mask=exclude_photo)
        out["metrics"] = pose_metrics
        out["legacy_prov"] = concerns_lib.legacy_provenance_blocks(mode_images)

        # The 4 newer concerns, on the SAME per-pose inputs. Guarded on its
        # own rather than riding `run_analysis`'s module-level fail-open:
        # that one turns ANY exception into `status: "failed"` for the whole
        # analysis, so a bug in a new detector would take the 5 legacy
        # concerns — which have been shipping for a release — down with it.
        # Here a failure costs exactly the four concerns it belongs to, and
        # they degrade to their own honest absent blocks below.
        # The pore LESION path. Guarded on its own, separately from
        # the new-concern block below, for the same reason that one is: a
        # detector that has never run on real captures must cost its own layer
        # and nothing else. `pore_mask` from this very detection pass is already
        # in daily service for porphyrin; it is the MEASUREMENTS built from it —
        # count, density, size classes, per-pore records — that were discarded.
        try:
            out["pore_metrics"] = pores_lib.compute_pore_metrics(
                mode_images, zone_masks_photo, face_mask_photo,
                exclude_mask=exclude_photo,
                pixel_to_uv=pixel_to_uv,
                # Hand the footprints to porphyrin below rather than let it
                # re-run the whole pore detector to rebuild them.
                emit_mask=True,
                # Without this `is_metric` is False and the branch that
                # produces density_per_cm2 / size_classes / enlarged is skipped
                # entirely. Size classes are defined in millimetres; there is
                # nothing honest to report without a scale.
                px_per_mm=_px_per_mm_for_pose(pose),
            )
        except Exception as e:  # noqa: BLE001 — one layer, never the five legacy concerns
            logger.warning("pore lesion pass failed for one pose",
                           extra={"pose": pose, "error": repr(e)})

        # Wrinkles, IN PHOTO SPACE. The atlas path further down is a
        # fallback for poses with no recon-time UV field; whenever this runs
        # it supersedes that path entirely (see the scan-level block).
        #
        # Why here: the source photo carries ~2x the ridge signal the fused
        # atlas does (JPEG, mesh-projected, front-primary — measured on a real
        # capture, response p90 43 vs 24 with the identical filter), and the
        # photo is where profile-visible skin is actually observed rather
        # than stretched through a grazing front projection. The 3D bake is
        # the right place to DRAW a wrinkle and the wrong place to LOOK for
        # one. Guarded on its own: one failed pose costs its own lines.
        if pixel_to_uv is not None:
            try:
                ppl_img = mode_images.get(concerns_lib.MODE_PPL)
                if ppl_img is None:
                    ppl_img = mode_images.get(concerns_lib.MODE_CPL)
                # px/mm sizes the sigmas and the length floor — it needs to
                # be SENSIBLE, not calibrated. `_px_per_mm_for_pose` is the
                # calibrated tier and is None on every non-metric scan and
                # every side pose; gating on it here would silently skip the
                # 2D pass for exactly the poses that see the lateral cheek.
                # Fall back to the same nominal 150mm face `lesions.
                # detect_blobs` uses, measured off THIS pose's own face mask.
                # A nominal scale is fine for the detector (sigmas and floors
                # are stated in mm) but must not relabel lengths as mm —
                # `metric` carries which one this is; see `path_length_uv`.
                ppm_here = _px_per_mm_for_pose(pose)
                metric_here = ppm_here is not None
                if not ppm_here:
                    cols = np.where(np.asarray(face_mask_photo).any(axis=0))[0]
                    face_w = float(cols[-1] - cols[0] + 1) if cols.size else 0.0
                    ppm_here = (face_w / lesions.NOMINAL_FACE_WIDTH_MM) if face_w > 0 else None
                if ppl_img is not None and ppm_here:
                    exclude_here = wrinkle_exclude_photo | _wrinkle_part_exclusion_photo(
                        parts_518[pose], face_masks_518[pose].shape, photo_shape, origin,
                        px_per_mm=ppm_here)
                    coarse = wrinkles_lib.detect_lines_photo(
                        ppl_img, face_mask_photo, zone_masks_photo,
                        px_per_mm=ppm_here, pixel_to_uv=pixel_to_uv,
                        exclude_mask=exclude_here,
                        min_length_mm=WRINKLE_MIN_LENGTH_MM,
                        metric=metric_here,
                    )
                    # The FINE tier — the same detector at the scale a zoomed
                    # photo shows (see `wrinkles.FINE_LINE_*`), behind the
                    # grown eye/brow exclusion. A fine candidate lying along a
                    # coarse line is the same groove seen twice: it goes.
                    exclude_fine = wrinkle_exclude_photo | _wrinkle_part_exclusion_photo(
                        parts_518[pose], face_masks_518[pose].shape, photo_shape, origin,
                        px_per_mm=ppm_here, grow=FINE_LINE_EXCLUDE_PARTS_MM)
                    # The fine threshold is a MAP: lower around the eyes, the
                    # base beyond (`wrinkles.periorbital_threshold_map`). The
                    # eye masks are the exclusion's own projection, ungrown.
                    # None (no eye parts on an older bundle) keeps the single
                    # threshold.
                    eyes_photo = _wrinkle_part_exclusion_photo(
                        parts_518[pose], face_masks_518[pose].shape, photo_shape, origin,
                        px_per_mm=ppm_here, grow={"re": 0.0, "le": 0.0})
                    fine_threshold_map = wrinkles_lib.periorbital_threshold_map(
                        eyes_photo, px_per_mm=ppm_here,
                        base=wrinkles_lib.FINE_LINE_RIDGE_THRESHOLD,
                        near=wrinkles_lib.FINE_LINE_PERIORBITAL_THRESHOLD,
                        radius_mm=wrinkles_lib.FINE_LINE_PERIORBITAL_RADIUS_MM)
                    fine = wrinkles_lib.detect_lines_photo(
                        ppl_img, face_mask_photo, zone_masks_photo,
                        px_per_mm=ppm_here, pixel_to_uv=pixel_to_uv,
                        exclude_mask=exclude_fine,
                        min_length_mm=wrinkles_lib.FINE_LINE_MIN_LENGTH_MM,
                        absolute_threshold=wrinkles_lib.FINE_LINE_RIDGE_THRESHOLD,
                        min_core_width_mm=wrinkles_lib.FINE_LINE_MIN_CORE_WIDTH_MM,
                        widths_mm=wrinkles_lib.FINE_LINE_WIDTH_RANGE_MM,
                        control_spacing_mm=wrinkles_lib.FINE_LINE_CONTROL_SPACING_MM,
                        min_control_points=wrinkles_lib.FINE_LINE_MIN_CONTROL_POINTS,
                        groove_flank_mm=wrinkles_lib.FINE_LINE_GROOVE_FLANKS_MM,
                        groove_centre_search_mm=wrinkles_lib.FINE_LINE_GROOVE_CENTRE_SEARCH_MM,
                        groove_width_flank_mm=wrinkles_lib.FINE_LINE_GROOVE_WIDTH_FLANK_MM,
                        groove_half_mm=wrinkles_lib.FINE_LINE_GROOVE_HALF_MM,
                        threshold_map=fine_threshold_map,
                        metric=metric_here, tier="fine",
                    )
                    out["wrinkle_lines_2d"] = coarse + _drop_fine_along_coarse(fine, coarse)
            except Exception as e:  # noqa: BLE001 — one layer, never the five legacy concerns
                logger.warning("2D wrinkle pass failed for one pose",
                               extra={"pose": pose, "error": repr(e)})

        # POP it: the block goes on to JSON, and a numpy array does not
        # survive that round trip. Popped here rather than in the merge so the
        # array never travels further than the one call that needs it.
        pore_mask_shared = None
        if isinstance(out.get("pore_metrics"), dict):
            pore_mask_shared = out["pore_metrics"].pop("footprint_mask", None)

        try:
            out["new_concerns"] = concerns_lib.compute_new_concern_payloads(  # noqa: E501
                mode_images, zone_masks_photo, face_mask_photo,
                exclude_mask=exclude_photo,
                px_per_mm=_px_per_mm_for_pose(pose),
                pore_mask=pore_mask_shared,
                # `uv_per_mm` is NOT derived from the raster scale: the UV
                # atlas is a different parameterisation, not a rescaled photo.
                # A face-width-relative scale is precisely what a lesion's
                # `centroid_uv` is commensurate with even now that it is a
                # real atlas coordinate (below) — a deliberate choice. Passing
                # the raster number here would inflate a 2 mm gate to ~1200x the
                # whole atlas and pin uv_spots' `hidden_pct` at 0%.
                uv_per_mm=lesions.RELATIVE_UV_PER_MM,
                # Real atlas UV per lesion when this pose has a recon-time UV
                # field on disk (the common case); None — the honest
                # photo-frame approximation, `uv_space: photo_frame_approx`
                # — falls back automatically otherwise. See
                # `_pixel_to_uv_for_pose`'s docstring for why this is not
                # just a scale nicety: it is also what places a mark on the
                # 3D mesh.
                pixel_to_uv=pixel_to_uv,
                # The true spot shapes, for the atlas overlay.
                emit_footprints=True,
                foreign_zone_masks=foreign_zone_masks_photo,
            )
            # POP before the block travels: an int32 the size of the photo
            # does not survive JSON, same reason `footprint_mask` is popped
            # above. Kept beside this pose's own lesion list, because the
            # labels index THAT list and not the merged one.
            out["brown_footprints"] = out["new_concerns"].pop(
                "brown_spot_footprints", None)
            out["uv_footprints"] = out["new_concerns"].pop(
                "uv_spot_footprints", None)
            out["red_footprints"] = out["new_concerns"].pop(
                "red_area_footprints", None)
            out["scale_source"] = _scale_source_for_pose(pose)
        except Exception as e:  # noqa: BLE001 — see comment above
            logger.warning("new-concern pass failed for one pose",
                           extra={"pose": pose, "error": repr(e)})

        return out

    def _analyse_pose_guarded(pose: int) -> dict:
        # The whole analysis stage is already fail-open at its caller; this
        # keeps one bad pose from costing the other two, which the serial loop
        # did not do either.
        try:
            return _analyse_pose(pose)
        except Exception as e:  # noqa: BLE001
            logger.warning("analysis pose failed",
                           extra={"pose": pose, "error": repr(e)})
            return {"overlays": {}, "metrics": {}, "geom": None,
                    "legacy_prov": None, "new_concerns": None,
                    "brown_footprints": None, "uv_footprints": None}

    _poses = list(stems)
    with _ThreadPool(max_workers=max(1, min(len(_poses), _ANALYSIS_WORKERS))) as _ex:
        _results = list(_ex.map(_analyse_pose_guarded, _poses))

    brown_fp_per_pose: dict[int, dict[str, Any]] = {}
    uv_fp_per_pose: dict[int, dict[str, Any]] = {}
    red_fp_per_pose: dict[int, dict[str, Any]] = {}
    for pose, res in zip(_poses, _results):        # `stems` order, always
        if res["geom"] is not None:
            pose_geom[pose] = res["geom"]
        if res.get("brown_footprints") is not None:
            brown_fp_per_pose[pose] = res["brown_footprints"]
        if res.get("uv_footprints") is not None:
            uv_fp_per_pose[pose] = res["uv_footprints"]
        if res.get("red_footprints") is not None:
            red_fp_per_pose[pose] = res["red_footprints"]
        for concern, uri in res["overlays"].items():
            entry = overlays_uris.setdefault(concern, {"space": "photo", "poses": {}})
            entry["poses"][str(pose)] = uri
        for concern, per_zone in res["metrics"].items():
            metrics[concern].update(per_zone)
        if res["legacy_prov"] is not None:
            legacy_prov_per_pose.append(res["legacy_prov"])
        if res["new_concerns"] is not None:
            # Stamp every zone this pose scored with the tier that scaled it,
            # BEFORE the cross-pose merge flattens them together. Afterwards
            # there is no way to tell which pose a zone came from, and a
            # block-level `units` key would be a lie for whichever half it does
            # not describe.
            for block in res["new_concerns"].values():
                for zone in (block.get("zones") or {}).values():
                    if isinstance(zone, dict):
                        zone.setdefault("scale_source", res["scale_source"])
            new_concerns_per_pose.append(res["new_concerns"])
        if res["pore_metrics"] is not None:
            for zone in (res["pore_metrics"].get("zones") or {}).values():
                if isinstance(zone, dict):
                    zone.setdefault("scale_source", res["scale_source"])
            pore_metrics_per_pose.append(res["pore_metrics"])
        if res.get("wrinkle_lines_2d") is not None:
            wrinkle_lines_2d_per_pose[pose] = res["wrinkle_lines_2d"]

    # ── wrinkle vectors + the layer the viewer actually binds ─────────────
    #
    # Once per scan, not per pose: the atlas is already pose-merged, so a line
    # traced on it is one line, not three that need reconciling.
    #
    # Guarded like the new-concern block above and for the same reason — a bug
    # in a detector that has never run on real captures must cost its own layer, not
    # the five legacy concerns that have been shipping for a release.
    wrinkle_vectors: dict[str, Any] | None = None
    wrinkle_burden_by_zone: dict[str, float] = {}
    try:
        # DETECT resolution, not the output raster size — see
        # `WRINKLE_DETECT_ATLAS_SIZE`'s own docstring for why conflating the
        # two silently defeats the ridge filter's multiscale design.
        atlas = _load_wrinkle_atlas(work_dir, WRINKLE_DETECT_ATLAS_SIZE)
        if atlas is None:
            logger.info("wrinkle vectors skipped: no source atlas at work_dir/texture")
        else:
            # face/exclude built at WRINKLE_ATLAS_SIZE — NOT detect
            # resolution. `_scatter_518_to_atlas`'s pinhole-closing dilation
            # is a fixed 1 texel, calibrated for a ~2x 518->1024 upscale;
            # scattering the SAME 518-space points straight into a 4096
            # canvas (~8x) leaves gaps that 1px cannot close, and the
            # boundary erosion below then wipes out what survives as
            # scattered, disconnected specks. Build at the resolution the
            # scatter is actually proven solid at, THEN upsample the
            # already-solid result — a dense resize, which cannot introduce
            # a pinhole, unlike a second scatter would.
            face_atlas, zone_atlas = _atlas_space_masks(
                recon_dir, stems, face_masks_518, per_pose_fits, WRINKLE_ATLAS_SIZE)

            # Teeth/eyebrows/eyelashes/fabricated-eye-socket geometry score
            # exactly like skin to a ridge filter — `detect_lines` has no
            # exclusion parameter of its own (see its docstring), so this has
            # to happen here, mirroring the same two reasons Fix 2 already
            # excludes for brown/UV: real-but-not-skin part labels, and
            # geometry that was never observed at all.
            import cv2
            wrinkle_exclude = _wrinkle_exclude_atlas(
                recon_dir, stems, parts_518, face_masks_518, WRINKLE_ATLAS_SIZE)
            # NOT the synthetic-geometry mask, unlike brown/UV. That mask
            # marks geometry the recon FABRICATED (closed-eye completion), a
            # 3D-provenance concern — but this detector reads TEXTURE, and
            # `texturing/zones.py` marks the periorbital zones `texture_only`
            # precisely because their texture is trustworthy while their
            # height is not. Unioning it here removed 25% of the face and 99%
            # of the crow's-feet region — deleting the single most clinically
            # important wrinkle group (crow's feet) on every scan.
            face_atlas = face_atlas & ~wrinkle_exclude

            face_atlas = cv2.resize(
                face_atlas.astype(np.uint8),
                (WRINKLE_DETECT_ATLAS_SIZE, WRINKLE_DETECT_ATLAS_SIZE),
                interpolation=cv2.INTER_NEAREST).astype(bool)
            zone_atlas = {
                zid: cv2.resize(z.astype(np.uint8),
                                (WRINKLE_DETECT_ATLAS_SIZE, WRINKLE_DETECT_ATLAS_SIZE),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                for zid, z in zone_atlas.items()
            }
            # And the boundary itself: a hard skin/background edge is the
            # strongest "ridge" in the image to a filter that has no idea it
            # isn't skin — erode a small margin so detection never runs right
            # up against its own mask edge (see WRINKLE_BOUNDARY_MARGIN_FRAC).
            # At detect resolution, natively, for a smooth (not blocky) edge.
            _margin_px = max(1, round(WRINKLE_DETECT_ATLAS_SIZE * WRINKLE_BOUNDARY_MARGIN_FRAC))
            face_atlas = cv2.erode(
                face_atlas.astype(np.uint8),
                np.ones((2 * _margin_px + 1, 2 * _margin_px + 1), np.uint8),
            ).astype(bool)

            # ── the brown-spot layer ────────────────────────────────────
            #
            # Composited from per-pose RENDERS rather than from one merged
            # label map. The labels are pose-local (each indexes its own
            # pose's lesion list), so merging the maps would need a global
            # re-basing that mirrors `merge_new_concern_payloads`' own
            # ordering — a second copy of that rule, silently wrong the day
            # either copy changes. Colouring each pose against its own list
            # and compositing the PICTURES needs no such agreement.
            try:
                spots_rgba = _compose_brown_spot_overlay(
                    brown_fp_per_pose, pose_geom, recon_dir, stems,
                    WRINKLE_ATLAS_SIZE, front_pose_resolved)
                if spots_rgba is not None:
                    uri = _upload_atlas_overlay(spots_rgba, "brown_spots",
                                                work_dir, output_prefix, storage_put)
                    overlays_uris["brown_spots"] = {"space": "atlas", "uri": uri}
            except Exception as e:      # a picture must never fail the run
                logger.warning("brown-spot overlay skipped", extra={"error": repr(e)})

            # ── the UV-spot layer, identical treatment ──────────────────
            try:
                uv_rgba = _compose_spot_overlay(
                    uv_fp_per_pose, pose_geom, recon_dir, stems,
                    WRINKLE_ATLAS_SIZE, front_pose_resolved, UV_SPOT_SUBTYPE_INDEX)
                if uv_rgba is not None:
                    uri = _upload_atlas_overlay(uv_rgba, "uv_spots",
                                                work_dir, output_prefix, storage_put)
                    overlays_uris["uv_spots"] = {"space": "atlas", "uri": uri}
            except Exception as e:
                logger.warning("uv-spot overlay skipped", extra={"error": repr(e)})

            # ── red_areas: identical treatment again ────────────────────
            #
            # Bands rather than objects, but the RENDERING question is the
            # same one — colour each region by its own record's class, keep
            # adjacent regions separable — so it goes through the same
            # generic renderer with its own index table. Filled, never
            # outline-only: an erythema band IS the area it covers, and an
            # outline would say "this boundary" about something that has no
            # meaningful boundary, only a level.
            try:
                red_rgba = _compose_spot_overlay(
                    red_fp_per_pose, pose_geom, recon_dir, stems,
                    WRINKLE_ATLAS_SIZE, front_pose_resolved, RED_AREA_SUBTYPE_INDEX)
                if red_rgba is not None:
                    uri = _upload_atlas_overlay(red_rgba, "red_areas",
                                                work_dir, output_prefix, storage_put)
                    overlays_uris["red_areas"] = {"space": "atlas", "uri": uri}
            except Exception as e:
                logger.warning("red-area overlay skipped", extra={"error": repr(e)})
            # Mesh geometry unlocks BOTH halves of the wrinkle layer's clinical claim: a
            # measured `uv_per_mm` (real mm lengths) and `valley_depth_at_
            # points` (real µm depth, from geometry rather than shading).
            # Both are gated on the mesh being METRIC — `detect_lines` refuses
            # to guess a unit conversion for a possibly-relative mesh, and so
            # does `_uv_per_mm_from_mesh`.
            mesh_bits = _load_result_mesh(recon_dir)
            factor = (metric_scale or {}).get("factor_mm_per_unit")
            uv_per_mm_measured = None
            mesh_kwargs: dict[str, Any] = {}
            if mesh_bits is not None:
                V_m, F_m, uv_m = mesh_bits
                uv_per_mm_measured = _uv_per_mm_from_mesh(V_m, uv_m, factor)
                try:
                    fv = float(factor) if factor else 0.0
                except (TypeError, ValueError):
                    fv = 0.0
                if fv > 0:
                    # Radii are REQUIRED alongside mesh geometry and are in the
                    # mesh's own native units — `detect_lines` raises rather
                    # than inventing a default, so they are converted from mm
                    # here where the factor is known.
                    mesh_kwargs = {
                        "verts": V_m, "faces": F_m, "vertex_uv": uv_m,
                        "factor_mm_per_unit": fv,
                        "mesh_smooth_radius": WRINKLE_MESH_SMOOTH_MM / fv,
                        "mesh_exclude_radius": WRINKLE_MESH_EXCLUDE_MM / fv,
                    }
            if not face_atlas.any() or not zone_atlas:
                logger.info("wrinkle vectors skipped: no atlas-space zones")
            else:
                # `detect_lines` wants `px_per_mm` here so lengths report mm.
                # It is passed BELOW, and only when it was MEASURED — see
                # `_uv_per_mm_from_mesh`. Passing the nominal constant would be
                # worse than passing nothing: `path_length_uv` decides units on
                # `px_per_mm is not None`, so the nominal value yields the same
                # number relabelled from "relative" to "mm", claiming a
                # measurement nobody made. The relative-UV decision covers
                # photo-frame LESION centroids, where a face-relative scale is
                # what the coordinates are commensurate with; `path_uv` is a
                # genuine atlas coordinate and that reasoning does not carry.
                # Sigmas from real groove WIDTHS in mm, not from image size.
                # `px_per_mm` here is atlas px per mm: `uv_per_mm_measured` is
                # UV-per-mm, so scale it by the detect grid; when the scan is
                # not metric, fall back to the same nominal face the rest of
                # the module uses rather than inventing a measurement.
                _uv_per_mm = uv_per_mm_measured or lesions.RELATIVE_UV_PER_MM
                _atlas_px_per_mm = float(_uv_per_mm) * WRINKLE_DETECT_ATLAS_SIZE
                # 2D first. The per-pose photo pass ran earlier, on the source
                # PPL photos, wherever a pose had a recon-time UV field; its
                # lines already carry atlas UV. When it produced anything, it
                # supersedes the atlas detector below entirely — the two must
                # never be merged, because they disagree about the same skin
                # and the atlas one is the less sensitive of the two (see
                # `detect_lines_photo`). The atlas path survives only as the
                # fallback for a scan whose photo pass produced nothing on
                # any pose (it failed, or no pose had a PPL/CPL photo). With
                # no UV field at all NEITHER path can place a line on the
                # mesh — the atlas masks are scattered through that same
                # field — and the block honestly carries no vectors.
                lines_source = "photo"
                lines = _merge_wrinkle_lines_2d(
                    wrinkle_lines_2d_per_pose, front_pose=front_pose_resolved)
                if not lines and not wrinkle_lines_2d_per_pose:
                    lines_source = "atlas"
                    lines = wrinkles_lib.detect_lines(
                        atlas, face_atlas, zone_atlas,
                        px_per_mm=uv_per_mm_measured,
                        sigmas_px=wrinkles_lib.sigmas_for_widths_mm(_atlas_px_per_mm),
                        absolute_threshold=wrinkles_lib.ABSOLUTE_RIDGE_THRESHOLD,
                        min_skin_ratio=wrinkles_lib.MIN_LINE_SKIN_RATIO,
                        min_length_mm=WRINKLE_MIN_LENGTH_MM,
                        **mesh_kwargs)
                # The layer. Rasterised at the atlas grid so it travels the
                # ── shallow furrows: the early lines the ridge pass cannot
                # see at all (see `detect_shallow_furrows`). Additive: a
                # separate detector for a different physical shape, merged
                # into the same line list so everything downstream — tubes,
                # hover, raster, naming — treats them identically.
                try:
                    for zid, want_deg in SHALLOW_FURROW_ZONES.items():
                        zmask = zone_atlas.get(zid)
                        if zmask is None:
                            continue
                        region = face_atlas & zmask
                        if not region.any():
                            continue
                        found = wrinkles_lib.detect_shallow_furrows(
                            atlas, region, {zid: zmask},
                            px_per_mm=_atlas_px_per_mm,
                            orientation_deg=want_deg,
                            uv_per_mm=uv_per_mm_measured)
                        # Never report a furrow the ridge pass already drew:
                        # same wrinkle, two detectors, one line.
                        for cand in found:
                            cm = np.asarray(cand.path_uv, dtype=np.float64).mean(0)
                            dup = any(
                                np.linalg.norm(
                                    np.asarray(ln.path_uv, dtype=np.float64).mean(0) - cm)
                                < SHALLOW_FURROW_DEDUPE_UV
                                for ln in lines if ln.zone == cand.zone)
                            if not dup:
                                lines.append(cand)
                except Exception as e:   # a second detector must never cost the first
                    logger.warning("shallow furrow pass skipped", extra={"error": repr(e)})

                # Drop zones we cannot report honestly (see
                # WRINKLE_EXCLUDED_ZONES). Filtered here, after detection, so
                # the exclusion is one visible list rather than a silent hole
                # in the middle of the detector.
                # ...and only for the ATLAS path. The cheeks were excluded
                # because the front-primary atlas stretches lateral skin
                # through a grazing projection and the detector drew garbage
                # there. The photo path observes the cheek directly — on a real
                # capture it is where the densest real wrinkling is.
                _excluded_zones = (WRINKLE_EXCLUDED_ZONES if lines_source == "atlas"
                                   else WRINKLE_PHOTO_EXCLUDED_ZONES)
                if _excluded_zones:
                    lines = [ln for ln in lines if ln.zone not in _excluded_zones]

                # ── the nasolabial fold: DISABLED ─────────────────────
                #
                # `wrinkles_lib.detect_nasolabial_folds` is implemented and
                # tested, and its anchors were measured rather than guessed —
                # but from ONE face. A clinician rejected an earlier, eyeballed
                # placement outright, and this is the single wrinkle a person
                # can check against their own mirror, so a template validated
                # on one subject is not enough to ship.
                #
                # Re-enable by restoring the `lines.extend(...)` call below
                # once the template is re-derived across several scans (see
                # `wrinkles_lib.detect_nasolabial_folds`' own notes for how the
                # anchors were measured).
                #
                # lines.extend(wrinkles_lib.detect_nasolabial_folds(
                #     atlas, face_atlas, zone_atlas,
                #     px_per_mm=_atlas_px_per_mm,
                #     uv_per_mm=uv_per_mm_measured))

                # A wrinkle does not turn a corner — but the corner has to
                # be measured where the line was traced. Atlas lines live in
                # UV, so UV angles are their own; photo lines were already
                # split at photo-space corners (`detect_lines_photo`), and
                # re-measuring them in UV, where a side pose's cheek is
                # stretched, dropped 24 genuine lines at 46-50 deg on a real
                # capture. Crossing is a different matter: it survives any
                # continuous mapping, and two lines from two poses that
                # cross in UV describe two different things at one place.
                # Applied last so it sees every detector's output at once.
                if lines_source == "atlas":
                    lines = wrinkles_lib.drop_kinked_lines(lines)
                # Crossing is a COARSE-tier rule ("two wrinkles in one zone
                # never cross"). Fine lines hatch — crepe crosses itself and
                # crosses the furrow it sits on — and there are thousands of
                # them, so they keep every crossing and skip the O(n^2) pass.
                _fine = [ln for ln in lines if getattr(ln, "tier", "wrinkle") == "fine"]
                _coarse = [ln for ln in lines if getattr(ln, "tier", "wrinkle") != "fine"]
                lines = wrinkles_lib.drop_crossing_lines(_coarse) + _fine

                # existing `analysis_overlays` channel and binds as an ordinary
                # analysis texture — which is why it ships before a
                # Three.js tube layer rather than after it.
                scored_lines = [ln for ln in lines if getattr(ln, "tier", "wrinkle") != "fine"]
                fine_lines = [ln for ln in lines if getattr(ln, "tier", "wrinkle") == "fine"]
                if lines:
                    # Union raster: the coarse tier at the usual width, the fine
                    # tier at half — the no-vectors fallback layer cannot be
                    # toggled per tier, so it shows both, at their weights.
                    coverage = wrinkles_lib.rasterise_lines(scored_lines, WRINKLE_ATLAS_SIZE)
                    if fine_lines:
                        _w = max(1.0, WRINKLE_ATLAS_SIZE * 0.002) * 0.5
                        coverage = np.maximum(coverage, wrinkles_lib.rasterise_lines(
                            fine_lines, WRINKLE_ATLAS_SIZE, width_px=_w))
                    uri = _upload_atlas_overlay(coverage, "wrinkle_lines",
                                                work_dir, output_prefix, storage_put)
                    # `space: "atlas"` is load-bearing: the manifest route drops
                    # photo-space overlays on purpose, so this key is the entire
                    # difference between a layer the viewer can bind and one it
                    # never sees.
                    overlays_uris["wrinkle_lines"] = {"space": "atlas", "uri": uri}
                # Zone areas in the lines' own length units squared
                # (`_atlas_px_per_mm` is measured-or-nominal, exactly as the
                # lengths are), so `zone_burden`'s extent is dimensionless.
                zone_line_areas = {zid: float(m.sum()) / (_atlas_px_per_mm ** 2)
                                   for zid, m in zone_atlas.items()}
                # SCORES read the coarse tier only — the fine tier is counted
                # beside them (`fine_count`/`fine_total_length`/
                # `fine_density_per_cm2` per zone), never inside them.
                aggregates = wrinkles_lib.zone_aggregates(
                    scored_lines, sorted(zone_atlas), zone_areas=zone_line_areas,
                    fine_lines=fine_lines)
                wrinkle_vectors = {
                    "kind": "wrinkle_lines",
                    "uv_space": "atlas",
                    # "photo" = detected on the source PPL photos per pose and
                    # mapped to atlas UV; "atlas" = the older fused-atlas path.
                    "detected_on": lines_source,
                    "line_count": len(lines),
                    "tier_counts": {"wrinkle": len(scored_lines), "fine": len(fine_lines)},
                    "lines": [asdict(ln) for ln in lines],
                    "zone_aggregates": aggregates,
                    "severity_source_counts": wrinkles_lib.severity_source_counts(lines),
                }
                # The wrinkles CONCERN is banded from the line layer's burden,
                # not from the per-pose top-decile ridge statistic (retired:
                # `wrinkles.zone_burden` carries the measurement). Only zones
                # the atlas actually covered get a raw; `_zone_entry`'s
                # coverage gate still applies on top.
                wrinkle_burden_by_zone = {
                    zid: agg["burden"] for zid, agg in aggregates.items()
                    if agg.get("burden") is not None}
    except Exception as e:  # noqa: BLE001 — one layer, never the whole analysis
        logger.warning("wrinkle vector pass failed", extra={"error": repr(e)})
    # No line layer -> no wrinkle score. The legacy statistic is not a
    # fallback: it is 4.4-5.0 on every real face (see `wrinkles.zone_burden`),
    # and "unscored" is the honest reading of a detector that did not run.
    metrics["wrinkles"] = wrinkle_burden_by_zone if wrinkle_vectors is not None else {}

    # ── zone_fits (severity.assemble_payload's plain-dict contract) ───────
    zone_fits: dict[str, dict[str, Any]] = {}
    for zid, fit in aggregated.items():
        entry: dict[str, Any] = {"status": fit.status, "coverage": fit.coverage}
        if fit.status != "not_scored":
            pose = role_to_pose.get(pose_map[zid])
            scale = pose_geom.get(pose, {}).get("scale", 1.0) if pose is not None else 1.0
            entry["area"] = float(fit.mask.sum()) * (scale ** 2)
        zone_fits[zid] = entry

    source_block = {
        "engine": engine,
        "texture_version": (texture_set or {}).get("version"),
        "poses_used": sorted(role_to_pose.values()),
        # Where each pose's eye geometry came from (template UV / parser /
        # brow-anchored / none) — zones scored on estimated geometry say so.
        "zone_geometry": {"eyes": {str(p): src for p, src in sorted(eye_sources.items())},
                          "mouth": "lips"},
    }
    zone_areas = {zid: entry["area"] for zid, entry in zone_fits.items() if "area" in entry}
    payload = severity.assemble_payload(
        zone_fits, metrics, overlays_uris, zone_manifest(), source_block,
        extra_concerns=concerns_lib.merge_new_concern_payloads(
            new_concerns_per_pose, zone_areas=zone_areas),
        legacy_provenance=concerns_lib.merge_provenance_blocks(legacy_prov_per_pose),
    )
    payload["measurements"] = _compute_measurements(recon_dir, metric_scale)
    # ADDITIVE, and nested inside the concern rather than a top-level key: a
    # consumer that ignores `vectors` sees byte-identical output, and no
    # consumer needs a separate storage column for it.
    # ── nest the lesion metrics inside `concerns.pores` ───────────────────
    #
    # Not a tenth concern, and not a replacement. Both paths read the SAME mode
    # (legacy `_pore_source_gray` takes PPL, so does `compute_pore_metrics`),
    # so the block's `source_modes` envelope describes the nested lesions
    # truthfully — while a tenth concern would put two gauges for one clinical
    # question on the same radar.
    #
    # `severity` stays on the LEGACY value this release. Moving it is an
    # ANALYSIS_VERSION bump, because cross-version scores are explicitly not
    # comparable and a consumer may keep one record per run so a number the
    # person scanned was shown never silently changes.
    lesion_metrics = _merge_pore_metrics(pore_metrics_per_pose)
    if lesion_metrics is not None:
        pores_block = payload.get("concerns", {}).get("pores")
        if isinstance(pores_block, dict):
            pores_block["lesion_metrics"] = lesion_metrics

    if wrinkle_vectors is not None:
        wr = payload.get("concerns", {}).get("wrinkles")
        if isinstance(wr, dict):
            wr["vectors"] = wrinkle_vectors
    return payload


def _compute_measurements(recon_dir: Path, metric_scale: dict[str, Any] | None
                          ) -> dict[str, Any] | None:
    """Measurements hookup — see module docstring's "measurements" section.
    `None` on anything short of full success (mesh absent, assets absent,
    degenerate geometry): a measurements bug or a routinely-missing local
    asset must never sink the concerns/indices this function's caller
    already computed."""
    result_ply = recon_dir / "result.ply"
    if not result_ply.exists():
        return None
    try:
        import open3d as o3d

        from ai3dskin.analysis import measure
        from ai3dskin.recon import part_tables
        from ai3dskin.recon.topology import canonical_face_frame

        mesh = o3d.io.read_triangle_mesh(str(result_ply))
        V = np.asarray(mesh.vertices)
        F = np.asarray(mesh.triangles).astype(np.int64)

        assets_dir = _upstream_assets_dir()
        R_face, c_face = canonical_face_frame(V, F, assets_dir)
        V_canon = (V - c_face) @ R_face

        tables: dict[str, np.ndarray] | None
        try:
            tables = part_tables.build(assets_dir, F)
        except Exception as e:  # noqa: BLE001 — eye/mouth rings are optional
            logger.info("part tables unavailable for measurements",
                       extra={"error": repr(e)})
            tables = None

        return measure.compute_measurements(V_canon, F, metric_scale, tables)
    except Exception as e:  # noqa: BLE001 — fail-open, see docstring
        logger.info("measurements unavailable", extra={"error": repr(e)})
        return None


# ── protocol-robust eye geometry ───────────────────────────────────────────
#
# The parser's eye classes (`re`/`le`) are EMPTY on a closed eye, and the
# capture protocol closes the eyes. Measured across 6 scans / 18 poses:
# the front pose had ZERO eye pixels at `PART_THRESHOLD` on
# every face; the side poses had a handful on one. `zonefit.fit_zones` builds
# periorbital, nose and both cheeks off those channels, so on every scan ever
# analysed those six zones were "insufficient_data" at 90-100% coverage, the
# concerns fell under `MIN_OK_ZONES_FOR_GLOBAL`, and the viewer printed "—"
# for wrinkles/texture/pores/red/brown. The same empty channels feed
# `_exclude_mask_518`, which is why eyelids and lashes were never excluded
# from the spot detectors (the magenta "patches" over both eyes).
#
# The eyes ARE known. The FLAME template ships its eyelid rings
# (`assets/boundary_indices.pkl`, `left_eye_indices`/`right_eye_indices`)
# with per-vertex UVs, and every pose carries a UV field saying where each
# photo pixel lives on that template. A pixel whose predicted UV falls
# inside an eyelid ring IS the eye — open, closed, any skin tone, any pose.
# Verified on all five faces' front views: the rings land on the eyes.
#
# Order of preference per pose: template UV (exact anatomy) → the parser's
# own channel when it is substantial (legacy behaviour) → a brow-anchored
# ellipse (the eye sits a fixed fraction of the face height below the brow)
# → nothing, in which case zonefit degrades exactly as before. The choice
# is recorded per pose in the payload (`source.zone_geometry`), because a
# zone scored on estimated geometry must say so.

#: Grow each eyelid ring's UV hull about its centroid: the ring traces the
#: lid margin, the periorbital carve wants lashes and the lid skin too.
EYE_RING_GROW = 0.35
#: Parser eye channel counted as "substantial" — below this a stray
#: few-pixel detection (2 px on one scan) would place a periorbital zone.
MIN_PARSER_EYE_PX = 60
#: Plausibility gates for a synthesised eye mask: at least this many pixels
#: (a far eye in a profile capture is ~100 px and still places its zone), at
#: most this share of the face mask (a UV field that maps half the face into
#: a ring is not describing an eye), centred within this band of the face
#: box's height (below the hairline, above the mouth), and the two eyes at
#: least this share of the face width apart (two eyes, not one blob twice).
#: NOT "above the mask centroid" / "either side of the mask centroid": the
#: parser's face mask reaches the hairline, so real eyes sit AT its centroid
#: height, and on a turned face both eyes sit on one side of its centre x.
EYE_MIN_PX = 40
EYE_MAX_AREA_FRAC = 0.05
EYE_Y_BAND_FRAC = (0.15, 0.70)
EYE_MIN_SEPARATION_FRAC = 0.10
#: Brow-anchored fallback: eye centre this fraction of face height below
#: the brow centroid (the module's own 0.30 brow / 0.40 eye proportions),
#: half-width this fraction of the brow's width, and a 0.35 aspect.
EYE_BELOW_BROW_FRAC = 0.10
EYE_HALF_WIDTH_OF_BROW = 0.45
EYE_ASPECT = 0.35
_UV_RASTER = 512

_EYE_POLYS_CACHE: dict[str, dict[str, np.ndarray] | None] = {}


def _template_eye_polys(assets_dir: Path | None) -> dict[str, np.ndarray] | None:
    """{'re': poly, 'le': poly} in template UV, or None when the pinned
    template assets are not available (tests, a machine without the upstream
    checkout). `re` is the subject's right eye (`right_eye_indices`) — zonefit
    assigns sides by image position, so the label only has to be consistent."""
    if assets_dir is None:
        return None
    key = str(assets_dir)
    if key in _EYE_POLYS_CACHE:
        return _EYE_POLYS_CACHE[key]
    polys: dict[str, np.ndarray] | None = None
    try:
        import pickle

        import cv2

        with open(Path(assets_dir) / "boundary_indices.pkl", "rb") as fh:
            rings = pickle.load(fh)
        uv = np.load(Path(assets_dir) / "flame_template_uvs.npy")
        polys = {}
        for chan, ring_key in (("re", "right_eye_indices"), ("le", "left_eye_indices")):
            pts = np.asarray(uv[np.asarray(rings[ring_key])], dtype=np.float64)
            hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
            c = hull.mean(axis=0)
            polys[chan] = c + (hull - c) * (1.0 + EYE_RING_GROW)
    except Exception as e:  # noqa: BLE001 — degrade to the parser/brow routes
        logger.warning("template eye rings unavailable", extra={"error": repr(e)})
        polys = None
    _EYE_POLYS_CACHE[key] = polys
    return polys


def _upstream_assets_dir() -> Path:
    """VGGTFace's template assets dir (read at runtime from the upstream
    checkout; see `ai3dskin.upstream.assets_dir`)."""
    from ai3dskin.upstream import assets_dir

    return assets_dir()


def _default_assets_dir() -> Path | None:
    try:
        from ai3dskin.upstream import vggtface_dir

        d = vggtface_dir() / "assets"
        return d if (d / "boundary_indices.pkl").exists() else None
    except Exception:  # noqa: BLE001
        return None


def _eye_channels_from_uv(uv_field: np.ndarray, face_mask: np.ndarray,
                          polys: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Eye channels (float32 0/1 arrays, `face_mask.shape`) from a pose's UV
    field: rasterise each ring polygon on a UV grid, look every face pixel's
    predicted UV up in it."""
    import cv2

    h, w = face_mask.shape
    uvf = np.asarray(uv_field, dtype=np.float32)
    if uvf.shape[:2] != (h, w):
        uvf = cv2.resize(uvf, (w, h), interpolation=cv2.INTER_LINEAR)
    u = np.clip((uvf[..., 0] * (_UV_RASTER - 1)).round().astype(np.int32), 0, _UV_RASTER - 1)
    v = np.clip((uvf[..., 1] * (_UV_RASTER - 1)).round().astype(np.int32), 0, _UV_RASTER - 1)
    out: dict[str, np.ndarray] = {}
    for chan, poly in polys.items():
        grid = np.zeros((_UV_RASTER, _UV_RASTER), dtype=np.uint8)
        cv2.fillPoly(grid, [np.round(poly * (_UV_RASTER - 1)).astype(np.int32)], 1)
        inside = (grid[v, u] > 0) & face_mask
        out[chan] = inside.astype(np.float32)
    return out


def _eye_channels_from_brows(parts: dict[str, np.ndarray], face_mask: np.ndarray,
                             threshold: float) -> dict[str, np.ndarray] | None:
    """Brow-anchored ellipses — the eye sits a fixed fraction of the face
    height below its brow. Needs both brows; returns None otherwise."""
    import cv2

    ys = np.nonzero(face_mask)[0]
    if ys.size == 0:
        return None
    face_h = float(ys.max() - ys.min() + 1)
    out: dict[str, np.ndarray] = {}
    for chan, brow in (("re", "rb"), ("le", "lb")):
        arr = parts.get(brow)
        if arr is None or arr.shape != face_mask.shape:
            return None
        m = arr >= threshold
        if not m.any():
            return None
        by, bx = np.nonzero(m)
        cx, cy = float(bx.mean()), float(by.mean()) + EYE_BELOW_BROW_FRAC * face_h
        half_w = max(3.0, EYE_HALF_WIDTH_OF_BROW * float(bx.max() - bx.min() + 1))
        half_h = max(2.0, EYE_ASPECT * half_w)
        canvas = np.zeros(face_mask.shape, dtype=np.uint8)
        cv2.ellipse(canvas, (round(cx), round(cy)), (round(half_w), round(half_h)),
                    0, 0, 360, 1, -1)
        out[chan] = ((canvas > 0) & face_mask).astype(np.float32)
    return out


def _eyes_plausible(chans: dict[str, np.ndarray], face_mask: np.ndarray) -> bool:
    """Both eyes present, each an eye-sized blob in the eye band of the face
    box, and the two horizontally distinct (see the gate constants above)."""
    ys, xs = np.nonzero(face_mask)
    if ys.size == 0:
        return False
    area = float(ys.size)
    y0, face_h = float(ys.min()), float(ys.max() - ys.min() + 1)
    face_w = float(xs.max() - xs.min() + 1)
    band_lo, band_hi = EYE_Y_BAND_FRAC
    centres = []
    for chan in ("re", "le"):
        m = chans.get(chan)
        if m is None:
            return False
        mb = m >= 0.5
        n = float(mb.sum())
        if n < EYE_MIN_PX or n > EYE_MAX_AREA_FRAC * area:
            return False
        my, mx = np.nonzero(mb)
        rel_y = (float(my.mean()) - y0) / face_h
        if not (band_lo <= rel_y <= band_hi):
            return False
        centres.append(float(mx.mean()))
    return abs(centres[0] - centres[1]) >= EYE_MIN_SEPARATION_FRAC * face_w


def _resolve_eye_channels(parts: dict[str, np.ndarray], face_mask: np.ndarray,
                          uv_field: np.ndarray | None, assets_dir: Path | None,
                          threshold: float) -> tuple[dict[str, np.ndarray], str]:
    """The `re`/`le` channels zonefit and the exclusion mask should use for
    this pose, and where they came from: 'template_uv' | 'parser' |
    'brow_anchored' | 'none'. Never mutates `parts`."""
    polys = _template_eye_polys(assets_dir)
    if polys is not None and uv_field is not None:
        synth = _eye_channels_from_uv(uv_field, face_mask, polys)
        if _eyes_plausible(synth, face_mask):
            return {**parts, **synth}, "template_uv"
    parser_ok = all(
        parts.get(k) is not None and parts[k].shape == face_mask.shape
        and int((parts[k] >= threshold).sum()) >= MIN_PARSER_EYE_PX
        for k in ("re", "le"))
    if parser_ok:
        return parts, "parser"
    brows = _eye_channels_from_brows(parts, face_mask, threshold)
    if brows is not None and _eyes_plausible(brows, face_mask):
        return {**parts, **brows}, "brow_anchored"
    return parts, "none"


def _discover_stems(recon_dir: Path) -> dict[int, str]:
    """{pose: stem} for every view that has BOTH a face mask and a parts
    file — a view missing either is simply absent from zone-fitting
    (degrades exactly its zones via `zonefit.aggregate_coverage`)."""
    out: dict[int, str] = {}
    mask_dir = recon_dir / "mask"
    if not mask_dir.is_dir():
        return out
    for p in sorted(mask_dir.glob("*.npy")):
        stem = p.stem
        if not (recon_dir / "parts" / f"{stem}.npz").exists():
            continue
        mi = channelmap.parse_name(stem + ".png")
        if mi is not None:
            out[mi.pose] = stem
    return out


def _load_parts(npz_path: Path) -> dict[str, np.ndarray]:
    data = np.load(npz_path)
    probs = np.asarray(data["probs"], dtype=np.float32)
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in data["names"]]
    return {name: probs[i] for i, name in enumerate(names)}


def _load_mode_images(per_pose_source: dict[int, Any]) -> dict[int, np.ndarray]:
    """{mode_id: HxWx3 uint8 RGB} for whichever of NEEDED_MODES exist."""
    import cv2

    out: dict[int, np.ndarray] = {}
    for mode_id in NEEDED_MODES:
        mi = per_pose_source.get(mode_id)
        if mi is None:
            continue
        img = cv2.imread(str(mi.path))
        if img is None:
            continue
        out[mode_id] = img[:, :, ::-1].copy()
    return out



# ── wrinkle vectors: photo-space masks -> the UV atlas grid ────────────────
#
# `wrinkles.detect_lines` wants its atlas, face mask and zone masks on ONE UV
# raster. The original design assumed `texturing.zones.bake_template_
# masks` would supply the zone side, but that function needs `vertex_zone_ids`
# and nothing in this repo produces them — it has no caller at all. The recon
# already carries the cheaper bridge: a per-pose UV FIELD (`recon_dir/uv/
# <stem>_uv.npy`, 518x518x2), which is exactly "where does this photo pixel
# live in the atlas". Scattering the 518-space masks this stage has already
# built through that field lands them in atlas space with no new asset, no new
# dependency, and the same zone vocabulary the scores use.
#
# Scatter, not sample: the mapping is photo->atlas, so the atlas is the
# DESTINATION. Inverting it to sample per atlas texel would need a search.

#: Output/raster resolution ONLY — the grid `rasterise_lines` paints the
#: final line-coverage overlay texture onto. NOT the resolution ridge
#: detection itself runs at; see `WRINKLE_DETECT_ATLAS_SIZE` for why those
#: two are deliberately different numbers.
WRINKLE_ATLAS_SIZE = 1024

#: Resolution `detect_lines` actually runs ridge detection at — matches
#: `recon.texture.ATLAS_S` (the CPL atlas's real native bake resolution) and
#: `wrinkles.WRINKLE_REF_FACE_WIDTH_PX` (the concern definition's stated sigma
#: reference frame: "sigma in {1,2,3}px at 4096^2"). Restated here rather
#: than imported — same posture this module already takes toward every
#: other cross-module constant it must not silently drift from.
#:
#: MUST NOT be `WRINKLE_ATLAS_SIZE` (1024): `multiscale_ridge_response`
#: auto-scales its 3 reference sigmas by the face's OWN measured pixel
#: width against that 4096 reference. Measured directly on a real scan: at
#: 1024 the face measures ~566px wide, scaling all three reference sigmas
#: (1,2,3px) down to (0.14, 0.28, 0.41)px — every one floored to the same
#: `MIN_SIGMA_PX=0.6`. Three identical scales is not multiscale detection;
#: it is one extremely fine scale, tuned to per-pixel texture/pore noise
#: rather than millimetre-scale wrinkles — confirmed as the dominant
#: failure mode in a real detection run (530 sub-2-relative-unit lines).
#: Running detection at the atlas's real resolution restores genuine scale
#: separation (0.6, 1.1, 1.66px on the same face) with no change to
#: `wrinkles.py` itself, which was never the buggy half.
WRINKLE_DETECT_ATLAS_SIZE = 4096

#: Inward erosion applied to the wrinkle face mask before ridge detection,
#: as a fraction of `WRINKLE_DETECT_ATLAS_SIZE` (the grid detection actually
#: runs on). A Frangi ridge filter responds to ANY sharp intensity step, and
#: the face-mask boundary IS one (real skin texture next to a flat/
#: background fill) — without a margin, that boundary itself gets traced as
#: if it were a wrinkle. Confirmed empirically: on a real scan it produced
#: the single longest, cleanest false line in the whole detected set —
#: raising `min_length_mm` made the output WORSE
#: (selected for it) rather than better, because it is the strongest edge in
#: the image, not weak noise. 1.5% comfortably clears the auto-scaled Frangi
#: sigmas (`wrinkles.WRINKLE_REF_SIGMAS_PX`, which floor near `MIN_SIGMA_PX`
#: on a sub-4096px atlas, so the blur kernel reaches only a few px) while
#: staying well clear of the perimeter zones (forehead/nasolabial/
#: marionette) that matter clinically — none of which sit at the outer
#: silhouette.
WRINKLE_BOUNDARY_MARGIN_FRAC = 0.015

#: Local PCA reference-plane radius and the transverse offset at which the
#: valley profile is sampled, in MILLIMETRES (R = 3.5 mm, w = 1.8 mm).
#: Converted to the mesh's own units at the call site, because a mesh may be
#: unitless and `detect_lines` refuses to guess that conversion itself.
WRINKLE_MESH_SMOOTH_MM = 3.5
WRINKLE_MESH_EXCLUDE_MM = 1.8


def _scatter_518_to_atlas(mask_518: np.ndarray, uv_field: np.ndarray,
                          size: int) -> np.ndarray:
    """One pose's 518-space bool mask -> a bool mask on the `size`^2 UV atlas.

    UV convention is `analysis.wrinkles.rc_to_uv`'s, which is
    `bake_template_masks`' and `lesions.assign_zone`': u = col/(W-1),
    v = 1 - row/(H-1). Dilated by one texel because a scatter leaves pinholes
    wherever the photo grid is coarser than the atlas grid, and a pinholed
    FACE mask would punch holes through the ridge response.
    """
    import cv2

    out = np.zeros((size, size), dtype=bool)
    if mask_518 is None or uv_field is None or not mask_518.any():
        return out
    uv = np.asarray(uv_field, dtype=np.float32)
    if uv.shape[:2] != mask_518.shape:
        uv = cv2.resize(uv, (mask_518.shape[1], mask_518.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    rows, cols = np.where(mask_518)
    u = uv[rows, cols, 0]
    v = uv[rows, cols, 1]
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    if not ok.any():
        return out
    ac = np.clip(np.rint(u[ok] * (size - 1)), 0, size - 1).astype(np.int32)
    ar = np.clip(np.rint((1.0 - v[ok]) * (size - 1)), 0, size - 1).astype(np.int32)
    out[ar, ac] = True
    return cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(bool)


def _pixel_to_uv_for_pose(recon_dir: Path, stem: str | None, origin: tuple[int, int, int],
                          ) -> Callable[[float, float], tuple[float, float] | None] | None:
    """Real photo-pixel -> atlas-UV mapping for one pose, or None when this
    pose has no recon-time UV field on disk (older bake; synthetic/atlas-only
    test fixture with no per-pose reconstruction) — callers fall back to
    `_default_px_to_uv`'s honest photo-frame approximation exactly as before.

    Built from the SAME per-pose `uv/{stem}_uv.npy` field `_scatter_518_to_atlas`
    / `_scatter_labels_to_atlas` already trust to place face/zone masks and the
    lesion overlay onto the atlas correctly — this is that field, indexed at a
    single point instead of scattered across a whole mask.

    Closing this gap is worth more than the scale note at its call site
    admits (the relative-UV decision there was about `uv_per_mm`, a different
    question). `centroid_uv` is ALSO what a 3D viewer's lesion-sprite layer
    uses to place a mark on the mesh (a barycentric lookup against the
    mesh's real UV attribute) — and a photo-frame fraction is not a mesh UV
    coordinate. Confirmed live: with only the fallback, 85 of 113 brown-spot
    marks on one real render had no surface point at all, and the rest
    landed correctly only where the two frames happen to coincide near the
    face centre.
    """
    if not stem:
        return None
    uv_path = Path(recon_dir) / "uv" / f"{stem}_uv.npy"
    if not uv_path.is_file():
        return None
    try:
        uv_field = np.load(uv_path)
    except (OSError, ValueError):
        return None
    if uv_field.ndim != 3 or uv_field.shape[2] < 2:
        return None
    fh, fw = uv_field.shape[:2]
    y0, x0, side = origin
    if side <= 0:
        return None

    def _fn(x: float, y: float) -> tuple[float, float] | None:
        # Inverse of `_photo_labels_to_518`'s crop+resize below: a photo
        # pixel to 518-crop-space, then the SAME field lookup
        # `_scatter_518_to_atlas` uses.
        col = int(round((x - x0) * (fw / side)))
        row = int(round((y - y0) * (fh / side)))
        if row < 0 or row >= fh or col < 0 or col >= fw:
            return None
        u, v = float(uv_field[row, col, 0]), float(uv_field[row, col, 1])
        # Same validity predicate `_scatter_518_to_atlas` applies to this
        # field — one definition of "this texel has no atlas UV".
        if not (np.isfinite(u) and np.isfinite(v) and 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return u, v

    return _fn


def _photo_labels_to_518(labels_photo: np.ndarray, origin: tuple[int, int, int],
                          size: int = 518) -> np.ndarray:
    """Inverse of `_project_to_photo`, for a LABEL map.

    NEAREST throughout — a label is an identity, not a quantity, and any
    interpolation invents spot ids that belong to no lesion (a 3 between a 2
    and a 4 would render as a spot that does not exist, in a colour taken
    from a record it has nothing to do with)."""
    import cv2

    y0, x0, side = origin
    crop = labels_photo[y0:y0 + side, x0:x0 + side]
    if crop.size == 0:
        return np.zeros((size, size), dtype=np.int32)
    return cv2.resize(crop.astype(np.int32), (size, size),
                      interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _scatter_labels_to_atlas(labels_518: np.ndarray, uv_field: np.ndarray,
                              size: int) -> np.ndarray:
    """`_scatter_518_to_atlas` for a LABEL map rather than a bool mask.

    Two deliberate differences from the bool version:

    * NO dilation. That version dilates by a texel to close scatter pinholes
      in a mask whose only job is to gate. Dilating labels would grow every
      spot into its neighbours and inflate the very areas this layer is drawn
      to show — the pinholes are closed below instead, by a per-label
      morphological close that cannot bleed across labels.
    * Ties go to the LOWER label, so the result is a function of the label
      ordering rather than of raster-scan luck. Overlap is rare (two spots
      sharing an atlas texel) but must be deterministic when it happens.
    """
    import cv2

    out = np.zeros((size, size), dtype=np.int32)
    if labels_518 is None or uv_field is None or not labels_518.any():
        return out
    uv = np.asarray(uv_field, dtype=np.float32)
    if uv.shape[:2] != labels_518.shape:
        uv = cv2.resize(uv, (labels_518.shape[1], labels_518.shape[0]),
                        interpolation=cv2.INTER_LINEAR)
    rows, cols = np.where(labels_518 > 0)
    lab = labels_518[rows, cols]
    u = uv[rows, cols, 0]
    v = uv[rows, cols, 1]
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    if not ok.any():
        return out
    ac = np.clip(np.rint(u[ok] * (size - 1)), 0, size - 1).astype(np.int32)
    ar = np.clip(np.rint((1.0 - v[ok]) * (size - 1)), 0, size - 1).astype(np.int32)
    lab = lab[ok]
    # Lower label wins: sort descending so the smallest lands last.
    order = np.argsort(-lab, kind="stable")
    out[ar[order], ac[order]] = lab[order]
    return out


#: Subtype -> index written into the overlay's RED channel. 0 means "no spot".
#:
#: The layer used to bake finished COLOURS. It now bakes an INDEX, and the
#: client resolves index -> colour from its own palette, because:
#:
#:   * the colours have to be filterable. Baked pixels cannot be turned off,
#:     so "show only lentigines" was impossible without re-baking server-side.
#:   * it removes a duplicated palette. Two tables in two languages meant a
#:     lentigo could be drawn one colour on the face and another in the
#:     legend, invisibly. Now there is exactly one palette, in the client,
#:     which is also where every other clinical colour already lives.
#:
#: ORDER IS THE CONTRACT and must match the client's own brown-subtype order
#: exactly — an index shifted by one repaints every lentigo as a melasma,
#: with nothing to notice.
BROWN_SUBTYPE_INDEX = {
    # The INTENSITY GRADE (`pigment.BROWN_SPOT_SUBTYPES`), faintest first.
    # This layer used to index a morphological vocabulary
    # (lentigo/melasma/freckle/pih); see `pigment.classify_brown_spots`
    # for why that was retired.
    "mild": 1,
    "moderate": 2,
    "severe": 3,
    # Ungraded. Cannot occur for a brown spot any more — every detected
    # spot clears `BROWN_SPOT_CONTRAST_MIN` and therefore lands in a tier
    # — but the slot is KEPT because `_spot_overlay` falls back to
    # `index_table[None]` for any subtype it does not recognise. Dropping
    # it would turn an unexpected value into a KeyError mid-render instead
    # of a visibly neutral mark.
    None: 4,
    # Macro patches (`detect_dark_patches`): the 10-45mm elongated
    # structures a clinician circles, which the point detector cannot
    # represent as one clean blob. Same class UV spots already ship.
    "patch": 5,
}

#: The equivalent for UV spots. The split is HIDDEN vs VISIBLE — a UV spot
#: with no brown counterpart is sub-surface damage the eye cannot see, which
#: is the entire reason a UV capture exists. `None` means the comparison could
#: not be made at all (no CPL capture, so no brown spots to register against),
#: which is a different statement from "not hidden" and must not collapse into
#: one of the two answers.
#:
#: Same contract as above: ORDER MUST MATCH the client's own UV-subtype
#: list.
UV_SPOT_SUBTYPE_INDEX = {
    "hidden": 1,
    "visible": 2,
    None: 3,          # not compared
    # Macro patches (`detect_dark_patches`): the 10-45mm structures a
    # clinician circles, which the point detector cannot represent.
    "patch": 4,
}


#: Subtypes drawn as an outline only, no fill — the macro-patch shape, which
#: is the finding itself (a clinician-circled boundary), not a colour wash.
#: Shared by brown and UV spots: both index tables spell it "patch".
#: Band -> index for the red-areas overlay. Same three grades as brown, and
#: deliberately the same INDEX ORDER, so one client palette
#: (`SPOT_GRADE_COLOR`) serves both layers and a reader learns one ramp.
#: `None` cannot occur — `detect_banded_regions` assigns every region a band
#: — but the slot is kept for `_spot_overlay`'s unknown-subtype fallback, for
#: the same reason `BROWN_SUBTYPE_INDEX` keeps its own.
RED_AREA_SUBTYPE_INDEX = {
    "mild": 1,
    "moderate": 2,
    "severe": 3,
    None: 4,
}

OUTLINE_ONLY_SUBTYPES: frozenset[Any] = frozenset({"patch"})


def _brown_spot_overlay(labels_atlas: np.ndarray, lesions_out: list[Any],
                         size: int) -> np.ndarray | None:
    """`_spot_overlay` bound to the brown-spot index table."""
    return _spot_overlay(labels_atlas, lesions_out, size, BROWN_SUBTYPE_INDEX,
                          OUTLINE_ONLY_SUBTYPES)


def _spot_overlay(labels_atlas: np.ndarray, lesions_out: list[Any], size: int,
                   index_table: dict[Any, int],
                   outline_only_subtypes: frozenset[Any] = frozenset()) -> np.ndarray | None:
    """The atlas-space picture: every spot filled with its own true shape,
    labelled by SUBTYPE INDEX (see `BROWN_SUBTYPE_INDEX` for why an index
    rather than a colour) and outlined so adjacent spots stay separable.

    `outline_only_subtypes`: subtypes drawn as a contour ONLY — no fill —
    for the finding's true irregular shape rather than a colour wash over
    it. The user's own ask, for "patch": a mark that says "the detector
    found THIS boundary", not a blob that hides the skin under it. Defaults
    to empty (every caller/subtype byte-identical to before this existed).
    Uses the SAME contour this function already traces for every spot's rim
    — no new shape-finding, just skipping the fill write for these subtypes
    and drawing that contour a little bolder so it still reads clearly with
    nothing behind it.

    Returns BGRA — alpha is what makes this compositable over the face; a
    black background would darken the skin everywhere the layer is off.
    """
    import cv2

    if labels_atlas is None or not labels_atlas.any() or not lesions_out:
        return None
    rgba = np.zeros((size, size, 4), np.uint8)
    n = min(int(labels_atlas.max()), len(lesions_out))

    # Per-label BOUNDING BOXES, found in one pass, so the loop below touches
    # each spot's own neighbourhood instead of the whole atlas.
    #
    # This used to run `labels_atlas == i` plus a morphological close, a
    # `findContours` and a full-size scratch buffer PER LESION, all on the
    # 4096^2 grid. That was tolerable at ~140 findings and is not at ~900
    # (the graded segmentation finds roughly six times as many spots as the
    # blob pass it replaced): the work is O(lesions x atlas area), so it grew
    # from seconds to minutes on the same image with nothing about the OUTPUT
    # changing. Cropping makes it O(total spot area) instead.
    #
    # PAD is 2 because the 3x3 close below can grow a region by 1px and the
    # contour trace needs a clear margin around it — with less, a spot whose
    # own bbox is tight would close/contour differently inside the crop than
    # it did on the full grid. At the atlas edge the window simply clamps,
    # which is exactly what the full-grid version did there too.
    from scipy import ndimage
    PAD = 2
    boxes = ndimage.find_objects(labels_atlas, max_label=n)

    for i in range(1, n + 1):
        box = boxes[i - 1]
        if box is None:                     # label absent from the atlas
            continue
        ys, xs = box
        y0, y1 = max(ys.start - PAD, 0), min(ys.stop + PAD, labels_atlas.shape[0])
        x0, x1 = max(xs.start - PAD, 0), min(xs.stop + PAD, labels_atlas.shape[1])
        region = labels_atlas[y0:y1, x0:x1] == i
        if not region.any():
            continue
        sub_rgba = rgba[y0:y1, x0:x1]
        subtype = getattr(lesions_out[i - 1], "subtype", None)
        idx = index_table.get(subtype, index_table[None])
        outline_only = subtype in outline_only_subtypes
        u8 = region.astype(np.uint8)
        # Close the scatter pinholes PER LABEL, so the repair can never merge
        # two spots into one blob the way a global dilation would.
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # R = which subtype, G = rim flag, B unused, A = "a spot is here".
        # NOTHING here may be interpolated: the client samples this texture
        # with NEAREST filtering, because a blend between index 1 and index 3
        # is index 2 — a melasma invented on the boundary between a lentigo
        # and a freckle.
        #
        # CHANNEL 2, not 0. This array goes to `cv2.imwrite`, whose channel
        # order is BGR(A) — so the browser's R is OUR index [2]. The first
        # build wrote the index into [0] (disk blue), the decoded R channel
        # was all zeros, the shader's `step(0.5, idx)` zeroed every texel, and
        # the whole layer shipped INVISIBLE — while the panel, fed by the
        # payload, kept counting happily beside it.
        if not outline_only:
            filled = u8.astype(bool)
            sub_rgba[filled, 2] = idx
            sub_rgba[filled, 1] = 0
            sub_rgba[filled, 3] = 255
        # A rim, so two touching spots still read as two when filled, and the
        # WHOLE mark when outline-only. Flagged rather than coloured; the
        # client darkens its own palette entry for a rim ON a fill — bolder
        # (thickness 3, not 1) when there is no fill to read it against.
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rim = np.zeros_like(u8)
        cv2.drawContours(rim, contours, -1, 1, 3 if outline_only else 1)
        rimmed = rim.astype(bool)
        sub_rgba[rimmed, 2] = idx
        sub_rgba[rimmed, 1] = 255
        sub_rgba[rimmed, 3] = 255
    return rgba


def _compose_brown_spot_overlay(fp_per_pose: dict[int, dict[str, Any]],
                                 pose_geom: dict[int, dict[str, Any]],
                                 recon_dir: Path, stems: dict[int, str],
                                 size: int, front_pose: int | None) -> np.ndarray | None:
    """`_compose_spot_overlay` bound to the brown-spot index table."""
    return _compose_spot_overlay(fp_per_pose, pose_geom, recon_dir, stems, size,
                                  front_pose, BROWN_SUBTYPE_INDEX)


def _compose_spot_overlay(fp_per_pose: dict[int, dict[str, Any]],
                           pose_geom: dict[int, dict[str, Any]],
                           recon_dir: Path, stems: dict[int, str],
                           size: int, front_pose: int | None,
                           index_table: dict[Any, int]) -> np.ndarray | None:
    """Every pose's spots, projected into the atlas and composited.

    FRONT POSE FIRST, then the rest in pose order, and a texel already
    claimed is never overwritten. The front capture is the one the fixture
    scale was measured on and the one that sees each spot most squarely, so
    where two poses disagree about a texel its version is the one to keep —
    and fixing the order makes the output a function of the data rather than
    of dict iteration.
    """
    if not fp_per_pose:
        return None
    order = ([front_pose] if front_pose in fp_per_pose else []) + \
            [p for p in sorted(fp_per_pose) if p != front_pose]

    out = np.zeros((size, size, 4), np.uint8)
    any_drawn = False
    for pose in order:
        entry = fp_per_pose.get(pose) or {}
        labels_photo, lesions_out = entry.get("labels"), entry.get("lesions")
        geom = pose_geom.get(pose) or {}
        origin = geom.get("origin")
        stem = stems.get(pose)
        if labels_photo is None or not lesions_out or origin is None or stem is None:
            continue
        uv_path = Path(recon_dir) / "uv" / f"{stem}_uv.npy"
        if not uv_path.is_file():
            continue
        labels_518 = _photo_labels_to_518(labels_photo, tuple(origin))
        labels_atlas = _scatter_labels_to_atlas(labels_518, np.load(uv_path), size)
        rgba = _spot_overlay(labels_atlas, list(lesions_out), size, index_table,
                              OUTLINE_ONLY_SUBTYPES)
        if rgba is None:
            continue
        free = (out[:, :, 3] == 0) & (rgba[:, :, 3] > 0)
        out[free] = rgba[free]
        any_drawn = True
    return out if any_drawn else None


def _atlas_space_masks(recon_dir: Path, stems: dict[int, str],
                       face_masks_518: dict[int, np.ndarray],
                       per_pose_fits: dict[int, dict[str, Any]],
                       size: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Union every pose's face and zone masks into one atlas-space set.

    Union across poses on purpose: the atlas is pose-merged, so a cheek that
    only the left capture saw still has to be part of the cheek zone there.
    """
    face = np.zeros((size, size), dtype=bool)
    zones: dict[str, np.ndarray] = {}
    for pose, stem in stems.items():
        uv_path = recon_dir / "uv" / f"{stem}_uv.npy"
        if not uv_path.is_file():
            continue
        uv_field = np.load(uv_path)
        face |= _scatter_518_to_atlas(face_masks_518.get(pose), uv_field, size)
        for zid, fit in (per_pose_fits.get(pose) or {}).items():
            m = getattr(fit, "mask", None)
            if m is None:
                continue
            z = _scatter_518_to_atlas(m, uv_field, size)
            zones[zid] = z if zid not in zones else (zones[zid] | z)
    return face, zones


def _wrinkle_exclude_atlas(recon_dir: Path, stems: dict[int, str],
                           parts_518: dict[int, dict[str, np.ndarray]],
                           face_masks_518: dict[int, np.ndarray],
                           size: int) -> np.ndarray:
    """Union every pose's brow/lip/eye/mouth exclusion into atlas space —
    the wrinkle layer's own version of `_atlas_space_masks`' face union,
    using the SAME per-pose scatter so a brow at any pose angle lands on
    the same atlas texels the brown/UV pipeline already excludes there
    (`_exclude_mask_518`).

    `wrinkles.detect_lines` has no exclusion parameter of its own —
    `face_mask` is the only spatial gate on ridge detection, and a ridge
    filter responds to hard intensity edges, not "is this hair or a lip":
    without this, teeth, eyebrows and eyelashes score exactly like skin and
    get traced before any genuine, fainter wrinkle is.
    """
    out = np.zeros((size, size), dtype=bool)
    for pose, stem in stems.items():
        parts = parts_518.get(pose)
        mask = face_masks_518.get(pose)
        if not parts or mask is None:
            continue
        uv_path = recon_dir / "uv" / f"{stem}_uv.npy"
        if not uv_path.is_file():
            continue
        uv_field = np.load(uv_path)
        excl_518 = _exclude_mask_518(parts, mask.shape)
        out |= _scatter_518_to_atlas(excl_518, uv_field, size)
    return out


#: Atlas slug the wrinkle detector reads.
#:
#: PPL, not CPL. `texturing/channelmap.py` defines channel `cpl` `cpl` as cross-polarised
#: ("specular-free") and channel `ppl` `ppl` as parallel-polarised
#: ("specular-enhanced"). A wrinkle IS surface relief, and cross-polarisation
#: exists precisely to REMOVE the surface reflection that makes relief
#: visible — so the detector was reading the one mode engineered to hide what
#: it was looking for. Measured on a real scan's forehead: ridge response p95
#: cpl 0.021 vs ppl 0.056 (2.7x), and PPL halved skeleton fragmentation
#: (864 components vs 2016). The legacy scalar wrinkle path already used
#: `(MODE_TEXTURE, MODE_PPL)` (`analysis/concerns.py`) — the vector detector
#: was the odd one out.
WRINKLE_SOURCE_SLUG = "ppl"

#: Shortest line worth reporting, in mm. The old effective floor was
#: `SPUR_PRUNE_MM` = 1.5 mm — which is not a wrinkle, it is a speck, and it
#: is why the layer reported hundreds of stubs. Real clinically meaningful
#: lines run well past 8 mm (a forehead line can cross the whole forehead),
#: so a genuine minimum is the main precision filter available.
WRINKLE_MIN_LENGTH_MM = 4.0

#: Zones that carry BROAD SHALLOW furrows, and the direction those furrows
#: run in this module's angle convention (0 = horizontal, 90 = vertical).
#: Deliberately not the whole face: the band-pass detector trades curvature
#: selectivity for contrast sensitivity, so it is only trustworthy where the
#: anatomy fixes the expected direction. Forehead lines run across the brow
#: (frontalis), glabellar "11" lines run vertically (corrugator), neck bands
#: run horizontally.
SHALLOW_FURROW_ZONES: dict[str, float] = {
    "forehead": 0.0,
    "glabella": 90.0,
    "neck": 0.0,
}

#: Zones whose lines are NOT reported in the wrinkle layer.
#:
#: `cheek_*` is where `_NAMED_PATTERNS` would call a diagonal line a
#: nasolabial fold. The real fold runs from the nose ala to
#: the mouth corner, but the zone covers the whole cheek, so what the
#: detector actually finds there is a mid-cheek line several centimetres
#: lateral of the fold — reviewed on a real scan and rejected by the
#: clinician. Naming that a nasolabial fold is worse than staying silent: it
#: is the one wrinkle a person can check against their own mirror, so a
#: mark in the wrong place discredits the whole report.
#:
#: Detecting the fold properly needs the nose-ala and mouth-corner anchors to
#: bound a real search corridor, which this pipeline does not yet produce
#: (`analysis/measure.py` documents the same missing-landmark gap). Until
#: then the honest output is nothing.
WRINKLE_EXCLUDED_ZONES: frozenset[str] = frozenset({"cheek_left", "cheek_right"})

#: The photo path's own list — EMPTY. The cheeks come back: the photo path
#: observes them directly, and on a real capture they hold the densest real
#: wrinkling. The nose was tried here and reverted the same
#: day: zonefit's "nose" is a whole mid-face CORRIDOR — eye line down to the
#: mouth box, between the eye centroids — and excluding it deleted 27 of the
#: front pose's 60 lines on that scan: under-eye lines, both nasolabial
#: folds and every upper-lip line. The alar crease is excluded by the
#: parser's nose LABEL instead (`WRINKLE_EXCLUDE_PARTS_MM`).
WRINKLE_PHOTO_EXCLUDED_ZONES: frozenset[str] = frozenset()

#: Part channels excluded from the WRINKLE pass only, and how far each is
#: grown, in millimetres. The nose: reviewed on every real face with
#: photos, the ridge pass finds the alar-facial crease and the
#: nostril rim on every single one, wrinkled or not — permanent anatomy that
#: passes every physical groove test because it IS a groove, and that a
#: person can check against a mirror. The crease sits just OUTSIDE the
#: parser's nose label (it is where the ala meets the cheek), hence the
#: growth. Wrinkle pass only: pores and pigment on the nose are real
#: findings. Silently a no-op on a bundle whose preprocess predates the
#: channel (`ai3dskin/recon/parts.py::PART_CHANNELS`).
WRINKLE_EXCLUDE_PARTS_MM: dict[str, float] = {"nose": 3.0}

#: The FINE tier's part exclusion. Same nose margin, plus the eyes and brows
#: GROWN: at 0.1–0.35 mm a lash or a stray brow hair is indistinguishable
#: from a fine line by every physical gate the coarse tier relies on (the
#: width floor is what rejected them there), so the only honest answer is
#: not to look within 2 mm of the lash line and the brow.
FINE_LINE_EXCLUDE_PARTS_MM: dict[str, float] = {
    "nose": 3.0, "re": 2.0, "le": 2.0, "rb": 2.0, "lb": 2.0,
}

#: Two detectors can describe the SAME wrinkle — a furrow deep enough to
#: register as a ridge is also broad enough to band-pass. Merge by midpoint
#: distance in UV; ~0.03 UV is a couple of centimetres of face.
SHALLOW_FURROW_DEDUPE_UV = 0.03


def _load_wrinkle_atlas(work_dir: Path, size: int,
                         slug: str = WRINKLE_SOURCE_SLUG) -> np.ndarray | None:
    """The baked atlas the wrinkle detector reads, as greyscale."""
    import cv2

    path = Path(work_dir) / "texture" / f"atlas_{slug}.jpg"
    if not path.is_file():
        return _load_cpl_atlas(work_dir, size) if slug != "cpl" else None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def _load_cpl_atlas(work_dir: Path, size: int) -> np.ndarray | None:
    """The fused CPL atlas the texture bake just wrote, as greyscale.

    `recon.texture.bake` writes it to `<workdir>/texture/atlas_cpl.jpg`
    and `ai3dskin/pipeline.py` hands BOTH stages the
    same `workdir` — so it is already on disk here and needs no new parameter.
    Absent when texturing failed or was
    skipped, in which case the vector layer is simply absent too: falling back
    to photo space would forfeit mesh depth silently, which is the photo route
    wearing the atlas route's label.
    """
    import cv2

    path = Path(work_dir) / "texture" / "atlas_cpl.jpg"
    if not path.is_file():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def _exclude_mask_518(parts: dict[str, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Brow/lip pixels to drop from the brown zone aggregate (the known
    brows/lashes latch bug) — same threshold `fit_zones` uses."""
    out = np.zeros(shape, dtype=bool)
    for key in EXCLUDE_PART_KEYS:
        arr = parts.get(key)
        if arr is not None and arr.shape == shape:
            out |= arr >= PART_THRESHOLD
    return out


def _wrinkle_part_exclusion_photo(parts: dict[str, np.ndarray], shape_518: tuple[int, int],
                                  photo_shape: tuple[int, int], origin: tuple[int, int, int],
                                  *, px_per_mm: float,
                                  grow: dict[str, float] = WRINKLE_EXCLUDE_PARTS_MM,
                                  ) -> np.ndarray:
    """Photo-space union of `grow`'s part labels (`WRINKLE_EXCLUDE_PARTS_MM`
    by default), each grown by its millimetre margin. Empty (all False) when
    none of the channels was persisted — an older bundle simply keeps what
    it found."""
    import cv2

    out = np.zeros(photo_shape[:2], dtype=bool)
    for key, grow_mm in grow.items():
        arr = parts.get(key)
        if arr is None or arr.shape != tuple(shape_518):
            continue
        part = _project_to_photo(arr >= PART_THRESHOLD, photo_shape, origin)
        if not part.any():
            continue
        r = int(round(float(grow_mm) * float(px_per_mm)))
        if r > 0:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            part = cv2.dilate(part.astype(np.uint8), se).astype(bool)
        out |= part
    return out


def _project_to_photo(mask_518: np.ndarray, photo_shape: tuple[int, int],
                       origin: tuple[int, int, int]) -> np.ndarray:
    """518-space bool mask -> full photo-space bool mask, via the SAME
    center-crop geometry `texturing.splat.center_crop_square` used to build
    the 518 grid in the first place (byte-identical to
    the upstream VGGTFace preprocess crop, per `splat.py`'s docstring).
    Pixels outside the crop square are False — that region was never seen
    by zone-fitting, so it cannot contribute either mask or metric."""
    import cv2

    y0, x0, side = origin
    up = cv2.resize(mask_518.astype(np.uint8), (side, side),
                     interpolation=cv2.INTER_NEAREST).astype(bool)
    out = np.zeros(photo_shape, dtype=bool)
    out[y0:y0 + side, x0:x0 + side] = up
    return out


def _upload_overlay(mask: np.ndarray, pose: int, concern: str, work_dir: Path,
                     output_prefix: str, storage_put: Callable[..., str]) -> str:
    import cv2

    local_dir = Path(work_dir) / "analysis"
    local_dir.mkdir(parents=True, exist_ok=True)
    local = local_dir / f"pose{pose}_{concern}.png"
    cv2.imwrite(str(local), (mask.astype(np.uint8) * 255))
    return storage_put(local, output_prefix, f"analysis/v1/pose{pose}_{concern}.png",
                        content_type="image/png")



def _load_result_mesh(recon_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """`(verts, faces, vertex_uv)` for the result mesh, or None.

    The same `result.ply` + FLAME-UV pairing `_compute_measurements` and
    `recon.texture` already use, so the wrinkle depth chain reads the identical
    geometry the atlases were baked against — scale, texture and depth cannot
    disagree about what the face is.
    """
    result_ply = recon_dir / "result.ply"
    if not result_ply.exists():
        return None
    try:
        import open3d as o3d

        from ai3dskin.texturing.flame_uv import result_vertex_uvs

        mesh = o3d.io.read_triangle_mesh(str(result_ply))
        V = np.asarray(mesh.vertices)
        F = np.asarray(mesh.triangles).astype(np.int64)
        if V.size == 0 or F.size == 0:
            return None
        assets_dir = _upstream_assets_dir()
        uv = np.asarray(result_vertex_uvs(assets_dir, F))
        if uv.shape[0] != V.shape[0]:
            return None
        return V, F, uv
    except Exception as e:  # noqa: BLE001 — depth is optional, never fatal
        logger.info("result mesh unavailable for wrinkle depth", extra={"error": repr(e)})
        return None


#: How far a vertex has to move before it counts as "synthetic geometry",
#: as a FRACTION of the mesh's own bounding-sphere radius — same relative
#: basis other geometric tolerances in this tree use, because a vggt mesh may
#: be unitless. Small enough to catch a real eye/mouth-closing completion (its
#: mean displacement was measured on the order of several percent of face
#: size, not a fraction of a percent) while rejecting pure float round-trip
#: noise from writing/reading the PLY twice.
SYNTHETIC_GEOMETRY_MOVE_FRAC = 5e-4


def _synthetic_geometry_atlas_mask(recon_dir: Path, size: int) -> np.ndarray | None:
    """Atlas-space bool mask of vertices a mesh post-process fabricated (e.g.
    closed-eye/mouth geometry with no real capture behind it) — or None when
    the ingredients aren't on disk. No mesh post-process that moves vertices
    is shipped in this release, so there is never a `result_raw.ply` to diff
    against and this returns None; the hook stays so a pipeline that does
    write one (keeping the untouched mesh beside the post-processed one) gets
    the exclusion for free.

    Diffs `result.ply` (post-processed, what `_load_result_mesh` already
    reads) against `result_raw.ply` (the untouched mesh) rather than
    re-deriving the changed vertex set from the post-process's own internals:
    same vertex count and indexing by construction (such a completion only
    MOVES vertices — same F, same V.shape), so this is exactly the region
    that changed, with no second copy of the post-process logic to keep in
    sync.

    This is a DIFFERENT, complementary reason to exclude from
    `EXCLUDE_PART_KEYS`'s brow/lip/eye/mouth part-label exclusion: that one
    is "this is hair or vermilion, not skin pigment"; this one is "this
    geometry was never observed at all". Both apply together.
    """
    result_ply = recon_dir / "result.ply"
    raw_ply = recon_dir / "result_raw.ply"
    if not result_ply.exists() or not raw_ply.exists():
        return None
    try:
        import open3d as o3d

        from ai3dskin.texturing.flame_uv import result_vertex_uvs

        mesh = o3d.io.read_triangle_mesh(str(result_ply))
        V = np.asarray(mesh.vertices)
        F = np.asarray(mesh.triangles).astype(np.int64)
        V_raw = np.asarray(o3d.io.read_triangle_mesh(str(raw_ply)).vertices)
        if V.size == 0 or F.size == 0 or V_raw.shape != V.shape:
            return None
        assets_dir = _upstream_assets_dir()
        uv = np.asarray(result_vertex_uvs(assets_dir, F))
        if uv.shape[0] != V.shape[0]:
            return None
        return _rasterize_synthetic_mask(V, V_raw, F, uv, size)
    except Exception as e:  # noqa: BLE001 — an extra exclusion is optional, never fatal
        logger.info("synthetic-geometry exclusion unavailable", extra={"error": repr(e)})
        return None


def _synthetic_geometry_518(atlas_mask: np.ndarray | None,
                             uv_field: np.ndarray) -> np.ndarray | None:
    """One pose's own `uv_field` (photo -> atlas UV, the same field
    `_pixel_to_uv_for_pose` reads) resolved against `atlas_mask` — same
    validity predicate and row/col convention `_scatter_518_to_atlas`
    already uses on this field elsewhere in this module. `atlas_mask` is
    `_synthetic_geometry_atlas_mask`'s return value, threaded in explicitly
    (a plain function, not a closure over it) so this is testable on its
    own — the same shape `_pixel_to_uv_for_pose` already takes."""
    if atlas_mask is None:
        return None
    uv = np.asarray(uv_field, dtype=np.float32)
    u, v = uv[..., 0], uv[..., 1]
    valid = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    out = np.zeros(uv.shape[:2], dtype=bool)
    if not valid.any():
        return out
    # Filtered to `valid` BEFORE the cast (same order `_scatter_518_to_atlas`
    # uses on this field) — casting a NaN straight to int32 is defined
    # behaviour, but numpy warns on it, and there is nothing to learn from
    # a warning this function's own validity gate already accounts for.
    size = atlas_mask.shape[0]
    col = np.clip(np.rint(u[valid] * (size - 1)), 0, size - 1).astype(np.int32)
    row = np.clip(np.rint((1.0 - v[valid]) * (size - 1)), 0, size - 1).astype(np.int32)
    out[valid] = atlas_mask[row, col]
    return out


def _rasterize_synthetic_mask(V: np.ndarray, V_raw: np.ndarray, F: np.ndarray,
                               uv: np.ndarray, size: int) -> np.ndarray | None:
    """The pure math half of `_synthetic_geometry_atlas_mask` — no file I/O,
    no open3d, so it is directly testable with a synthetic mesh. Which
    vertices moved beyond `SYNTHETIC_GEOMETRY_MOVE_FRAC` of the mesh's own
    bounding radius, rasterized into an atlas-space bool mask.

    Uses `texturing.photoproject._raster_triangles` directly rather than
    `texel_table` (which calls the same primitive but is hardcoded to
    interpolate position/normal) — this interpolates a per-vertex BOOL
    instead. Same atlas row convention as `_scatter_518_to_atlas`/
    `texel_table`: row = (1 - v)*(S-1), v=0 is the atlas bottom.
    """
    from ai3dskin.texturing.photoproject import _raster_triangles

    radius = float(np.linalg.norm(V - V.mean(axis=0), axis=1).max())
    if not (radius > 0):
        return None
    moved = np.linalg.norm(V - V_raw, axis=1)
    synthetic_vertex = moved > SYNTHETIC_GEOMETRY_MOVE_FRAC * radius
    if not synthetic_vertex.any():
        return None

    pts2 = np.stack([uv[:, 0] * (size - 1), (1.0 - uv[:, 1]) * (size - 1)], axis=1)
    face_id, bary, _ = _raster_triangles(pts2, F, size)
    covered = face_id >= 0
    fid = face_id[covered]
    b = bary[covered]
    tri = F[fid]
    # Any corner synthetic taints the texel — a half-real, half-fabricated
    # triangle is still drawing part of its shape from nothing.
    vert_synth = synthetic_vertex[tri].astype(np.float32)
    texel_synth = (b * vert_synth).sum(axis=1) > 1e-6

    out = np.zeros((size, size), dtype=bool)
    out[covered] = texel_synth
    return out


def _uv_per_mm_from_mesh(V: np.ndarray, vertex_uv: np.ndarray,
                         factor_mm_per_unit: float | None,
                         *, samples: int = 4000) -> float | None:
    """UV-distance per millimetre, MEASURED.

    The alternative — assume a 150 mm face — is the right answer for photo-frame
    lesion centroids, because those coordinates ARE face-relative fractions.
    It is the wrong answer here: `path_uv` is a real atlas coordinate, and the
    atlas is a different parameterisation of a different surface, not a
    rescaled photo. Only a measurement respects UV distortion.

    Method: take random vertex PAIRS, and for each take the ratio of their UV
    distance to their real distance in mm (via the mesh's own
    `factor_mm_per_unit`). The MEDIAN of those ratios is the scale. Median and
    not mean because UV distortion makes the ratio vary across the face — the
    tail is real, not noise, and a mean would be dragged by the seams.

    Returns None when the mesh is not metric. That is the whole point: a
    `uv_per_mm` derived from a unitless mesh would relabel relative numbers as
    millimetres, which is the exact dishonesty `path_length_uv`'s
    "mm if px_per_mm is not None" contract makes so easy to commit.
    """
    if not factor_mm_per_unit or not math.isfinite(float(factor_mm_per_unit)):
        return None
    f = float(factor_mm_per_unit)
    if f <= 0:
        return None
    n = int(V.shape[0])
    if n < 4:
        return None
    # Deterministic pairing — ground rule 5. A seeded generator, not `random`.
    rng = np.random.default_rng(0)
    k = min(samples, n * 2)
    a = rng.integers(0, n, k)
    b = rng.integers(0, n, k)
    ok = a != b
    a, b = a[ok], b[ok]
    if a.size == 0:
        return None
    uv_d = np.linalg.norm(vertex_uv[a] - vertex_uv[b], axis=1)
    mm_d = np.linalg.norm(V[a] - V[b], axis=1) * f
    good = (mm_d > 1.0) & (uv_d > 1e-6)          # ignore near-coincident pairs
    if good.sum() < 20:
        return None
    ratio = float(np.median(uv_d[good] / mm_d[good]))
    return ratio if math.isfinite(ratio) and ratio > 0 else None



#: Two 2D-detected lines are the SAME wrinkle seen from two poses when most
#: of the shorter one lies within this UV distance of the longer one's path.
#: ~0.7mm on a ~150mm face. A midpoint-only test was tried first and
#: measured too crude: on a real capture, 20% of the lines from ONE pose had a
#: same-zone neighbour within 0.012 UV of their midpoint — parallel crow's
#: feet fan out ~1mm apart — so that gate would have welded distinct
#: wrinkles together. Identity is the PATH, not the centre.
WRINKLE_2D_DEDUPE_UV = 0.005
#: Fraction of the shorter line's points that must lie within the gate.
WRINKLE_2D_DEDUPE_OVERLAP = 0.6


def _same_wrinkle(a: Any, b: Any) -> bool:
    """Does the shorter of two same-zone lines lie along the longer one?
    Point-to-polyline distance over the shorter line's samples; true when
    `WRINKLE_2D_DEDUPE_OVERLAP` of them are within `WRINKLE_2D_DEDUPE_UV`."""
    if a.zone != b.zone:
        return False
    short, long_ = (a, b) if a.length <= b.length else (b, a)
    sp = np.asarray(short.path_uv, dtype=np.float64)
    lp = np.asarray(long_.path_uv, dtype=np.float64)
    if len(sp) == 0 or len(lp) == 0:
        return False
    d = _point_to_polyline(sp, lp)
    return float((d < WRINKLE_2D_DEDUPE_UV).mean()) >= WRINKLE_2D_DEDUPE_OVERLAP


def _point_to_polyline(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each of `pts` to the polyline `poly` — to its SEGMENTS,
    not merely its vertices. The two tiers sample a groove at different
    spacings (0.75 mm fine, 1.5 mm coarse) and two poses sample it at
    unrelated phases, so a vertex-to-vertex distance calls the same groove
    "different" whenever the samples happen to interleave; the segments do
    not care where the samples fell."""
    if len(poly) == 1:
        return np.linalg.norm(pts - poly[0], axis=1)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    ab2 = (ab * ab).sum(axis=-1)
    ap = pts[:, None, :] - a[None, :, :]
    t = (ap * ab[None, :, :]).sum(axis=-1) / np.where(ab2 > 0, ab2, 1.0)
    proj = a[None, :, :] + np.clip(t, 0.0, 1.0)[..., None] * ab[None, :, :]
    return np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(axis=1)


#: Grid cell for the merge's candidate lookup, in UV. Two lines can only be
#: the same wrinkle if their (gate-expanded) bounding boxes overlap, so each
#: line is registered in every cell its box touches and compared against
#: the lines already in those cells — never against the whole list. Cells
#: a little wider than a fine line (0.02 UV ~ 3 mm) keep the lists short.
WRINKLE_MERGE_CELL_UV = 0.02


def _line_cells(ln: Any) -> list[tuple[int, int]]:
    p = np.asarray(ln.path_uv, dtype=np.float64)
    g = WRINKLE_2D_DEDUPE_UV
    lo = np.floor((p.min(axis=0) - g) / WRINKLE_MERGE_CELL_UV).astype(int)
    hi = np.floor((p.max(axis=0) + g) / WRINKLE_MERGE_CELL_UV).astype(int)
    return [(i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1)]


def _drop_fine_along_coarse(fine: list[Any], coarse: list[Any]) -> list[Any]:
    """Fine-tier candidates that lie along a coarse line, removed: the fine
    pass responds to every coarse groove as well (a 1 mm furrow is also a
    ridge at 0.3 mm), and one wrinkle must be drawn once, at its own tier.
    Same overlap test as the cross-pose merge (`_same_wrinkle`)."""
    if not fine or not coarse:
        return list(fine)
    cells: dict[tuple[int, int], list[Any]] = {}
    for c in coarse:
        for cell in _line_cells(c):
            cells.setdefault(cell, []).append(c)
    kept = []
    for f in fine:
        seen: set[int] = set()
        dup = False
        for cell in _line_cells(f):
            for c in cells.get(cell, ()):
                if id(c) in seen:
                    continue
                seen.add(id(c))
                if _same_wrinkle(f, c):
                    dup = True
                    break
            if dup:
                break
        if not dup:
            kept.append(f)
    return kept


def _merge_wrinkle_lines_2d(per_pose: dict[int, list[Any]], *, front_pose: int,
                            ) -> list[Any]:
    """Merge per-pose 2D wrinkle lines into one scan-level list.

    The front pose owns everything it saw. Side poses contribute only lines
    the front did not already trace — the lateral cheek, the jaw, the side
    of the nose — judged by PATH overlap (`_same_wrinkle`), with the LONGER
    of a matched pair kept: a side pose sees a lateral crow's foot along its
    full length where the front sees a foreshortened stub.

    Order is front first, then the remaining poses in ascending index, and
    within a pose the detector's own order — so the same inputs always give
    the same list (ground rule 7).
    """
    if not per_pose:
        return []
    order = [front_pose] + sorted(p for p in per_pose if p != front_pose)
    # Per TIER: a fine line and a coarse line are never the same wrinkle
    # here (the per-pose pass already removed fine-along-coarse), and the
    # fine tier is thousands of lines — the candidate lookup goes through
    # `_line_cells` rather than the whole kept list, and the result is
    # identical to the pairwise scan: same order, same overlap test, same
    # longer-line-wins rule (pinned by `test_grid_merge_matches_pairwise`).
    kept: list[Any] = []
    cells: dict[tuple[str, int, int], list[int]] = {}
    for pose in order:
        for ln in per_pose.get(pose) or []:
            tier = getattr(ln, "tier", "wrinkle")
            dup_at = None
            seen: set[int] = set()
            for cell in _line_cells(ln):
                for i in cells.get((tier, *cell), ()):
                    if i in seen:
                        continue
                    seen.add(i)
                    if _same_wrinkle(ln, kept[i]):
                        dup_at = i if dup_at is None else min(dup_at, i)
            if dup_at is None:
                kept.append(ln)
                idx = len(kept) - 1
                for cell in _line_cells(ln):
                    cells.setdefault((tier, *cell), []).append(idx)
            elif ln.length > kept[dup_at].length:
                # Replace in place: the slot keeps its cells (the new line
                # overlaps the old one by construction) and re-registers any
                # cells the longer line reaches into.
                kept[dup_at] = ln
                for cell in _line_cells(ln):
                    lst = cells.setdefault((tier, *cell), [])
                    if dup_at not in lst:
                        lst.append(dup_at)
    return kept


def _merge_pore_metrics(per_pose: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge the per-pose pore blocks with the established rule.

    Each zone is scored by exactly ONE primary pose (`zonefit.primary_pose_map`),
    so zones simply update and lesions concatenate — the same merge
    `merge_new_concern_payloads` already owns for the 4 newer concerns.
    Nothing here computes anything pose-spanning.

    Returns None when no pose produced a block, so the caller nests nothing and
    a scan with RGB-but-no-PPL keeps its legacy `severity` with no
    `lesion_metrics` key. That is a legitimate state — "scored, but no
    individual pores" — and it must not read as an error.

    `units` is `mixed` when zones disagree: a scan with side
    captures is mixed by construction, and one block-level unit would be a lie
    for whichever half it does not describe. A mixed block deliberately carries
    NO face-level metric aggregate — you cannot average a zone measured in mm
    with one measured against a nominal face and call it a face number.
    """
    blocks = [b for b in per_pose if isinstance(b, dict)]
    if not blocks:
        return None

    zones: dict[str, Any] = {}
    lesions_out: list[Any] = []
    for b in blocks:
        zones.update(b.get("zones") or {})
        lesions_out.extend(b.get("lesions") or [])

    sources = {z.get("scale_source") for z in zones.values() if isinstance(z, dict)}
    sources.discard(None)
    metric_sources = sources - {"nominal"}
    if not zones:
        units = "relative"
    elif not metric_sources:
        units = "relative"
    elif "nominal" in sources:
        units = "mixed"
    else:
        units = "mm"

    # The face-level value the block reports. Suppressed on a mixed block for
    # the reason above; a per-zone number remains available either way, and a
    # clinician treats a zone rather than a face average.
    globals_ = [b.get("global") for b in blocks
                if isinstance(b.get("global"), (int, float))]
    global_val = (float(np.median(globals_)) if globals_ and units != "mixed" else None)

    merged: dict[str, Any] = {
        "available": bool(zones),
        "units": units,
        "reason_absent": None if zones else "no_pore_zones",
        "zones": zones,
        "global": global_val,
        "lesions": lesions_out,
        "bands_provisional": True,
        # Face-level small/medium/large, rolled up over the UNION of zones and
        # AFTER `units` is resolved above — a pose-0 total silently describing
        # one pose of a multi-pose scan is the same failure the finding
        # layers' own re-totalling exists to prevent. `pore_size_totals`
        # returns None on anything but `mm`, so an uncalibrated or mixed scan
        # carries a plain count and no invented classes.
        "totals": pores_lib.pore_size_totals(zones, units),
    }
    return merged


def _upload_atlas_overlay(coverage: np.ndarray, name: str, work_dir: Path,
                           output_prefix: str, storage_put: Callable[..., str]) -> str:
    """An ATLAS-space overlay — one per scan, not one per pose.

    Separate from `_upload_overlay` rather than a flag on it because the two
    differ in the only way that matters downstream: the per-pose one is photo
    space and the manifest route deliberately drops it, this one is UV atlas
    space and the viewer binds it as a texture. Same directory, different
    contract, so they get different functions.
    """
    import cv2

    local_dir = Path(work_dir) / "analysis"
    local_dir.mkdir(parents=True, exist_ok=True)
    local = local_dir / f"{name}.png"
    cv2.imwrite(str(local), coverage)
    return storage_put(local, output_prefix, f"analysis/v1/{name}.png",
                       content_type="image/png")


# ── pose-role assignment ────────────────────────────────────────────────


def _side_scores(fits: dict[str, zonefit.ZoneFit]) -> tuple[float, float]:
    left = fits["cheek_left"].coverage + fits["jaw_left"].coverage
    right = fits["cheek_right"].coverage + fits["jaw_right"].coverage
    return left, right


def _assign_side_roles(per_pose_fits: dict[int, dict[str, zonefit.ZoneFit]],
                        candidates: list[int]) -> dict[str, int]:
    """Which of the (up to 2) non-front poses is "left"/"right" — see the
    module docstring's "Pose-role heuristic" section. `candidates` is
    sorted for a deterministic tie-break."""
    if not candidates:
        return {}
    if len(candidates) == 1:
        p = candidates[0]
        left, right = _side_scores(per_pose_fits[p])
        return {"left" if left >= right else "right": p}

    p1, p2 = candidates[0], candidates[1]
    l1, r1 = _side_scores(per_pose_fits[p1])
    l2, r2 = _side_scores(per_pose_fits[p2])
    # p1->left,p2->right  vs  p1->right,p2->left — maximize total matched
    # coverage; ties favor the first option (stable on pose id order).
    if (l1 + r2) >= (r1 + l2):
        return {"left": p1, "right": p2}
    return {"right": p1, "left": p2}


def _assign_roles(per_pose_fits: dict[int, dict[str, zonefit.ZoneFit]],
                   face_masks_518: dict[int, np.ndarray],
                   front_pose: int | None) -> dict[str, int]:
    available = sorted(per_pose_fits)
    if front_pose not in available:
        # Same fallback recon.texture.bake uses when its own front_pose input
        # is absent/stale — "front" means the same photo on both paths.
        front_pose = max(available, key=lambda p: int(face_masks_518[p].sum()))
    roles: dict[str, int] = {"front": front_pose}
    remaining = [p for p in available if p != front_pose]
    roles.update(_assign_side_roles(per_pose_fits, remaining))
    return roles
