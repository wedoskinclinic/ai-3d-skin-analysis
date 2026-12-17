# SPDX-License-Identifier: Apache-2.0
"""The end-to-end run, stage by stage, on local folders.

    ingest → reconstruct (upstream VGGTFace, GPU) → part channels
           → metric scale → texture (photo projection) → analysis → eval
           → outputs (mesh, atlases, analysis JSON, quality report,
             viewer manifest)

Failure policy, the one rule every stage after reconstruction follows: a
stage that fails is REPORTED in the summary and the run carries on. A mesh
that reconstructed is never thrown away because texturing, scale, analysis
or evaluation broke — an unscaled mesh with a named reason beats a wrong
number, and a textured mesh without analysis beats nothing. Only ingest and
reconstruction are fatal, because nothing downstream means anything without
them.

Output folder (every path recorded anywhere is relative to it)::

    summary.json            everything below, plus timings and errors
    quality_report.json     the short answer: is this run usable, and where not
    viewer_manifest.json    what viewer/ loads
    mesh/result.ply         VGGTFace's mesh, reconstruction frame, unitless
    mesh/result_metric.ply  the same mesh in mm (only when scale succeeded)
    tex/v<N>/…              atlases per modality, coverage, textured GLB, posters
    analysis/…              per-concern overlays (PNG)
    eval/…                  clay renders
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from ai3dskin import __version__, outputs

logger = logging.getLogger(__name__)

MANIFEST_FORMAT = "ai3dskin-viewer-manifest"
MANIFEST_VERSION = 1


def run(capture: Path, out: Path, *, layout: str = "auto",
        recon_dir: Path | None = None, texture: bool = True,
        analysis: bool = True, evaluate: bool = True,
        keep_work: bool = False) -> dict[str, Any]:
    """Run everything for one capture. `recon_dir` reuses an existing
    upstream output folder (mv_image/, uv/, mask/, result.ply) instead of
    reconstructing — the GPU-free way to iterate on texturing and analysis."""
    from ai3dskin import ingest, upstream

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    t_start = time.monotonic()
    timings: dict[str, int] = {}
    summary: dict[str, Any] = {
        "tool_version": __version__,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "capture": str(capture),
        "engine": {"name": "vggtface", "vggtface_sha": upstream.VGGTFACE_SHA,
                   "pixel3dmm_sha": upstream.PIXEL3DMM_SHA, "mode": "upstream"},
    }

    def _timed(name: str, t0: float) -> None:
        timings[f"{name}_ms"] = int((time.monotonic() - t0) * 1000)

    try:
        t0 = time.monotonic()
        staged = ingest.stage(Path(capture), work, layout=layout)
        summary["input"] = staged.as_dict()
        _timed("ingest", t0)

        t0 = time.monotonic()
        if recon_dir is not None:
            base = work / "recon"
            shutil.copytree(recon_dir, base)
            if not (base / "result.ply").exists():
                raise RuntimeError(f"--recon-dir {recon_dir} has no result.ply")
            summary["reconstruction"] = {"reused": str(recon_dir)}
        else:
            base = work / "recon"
            summary["reconstruction"] = upstream.reconstruct(staged.images_dir, base)
        _timed("reconstruct", t0)
        result_ply = base / "result.ply"
        summary["mesh"] = outputs.put_file(result_ply, out, "mesh/result.ply")
    except Exception as e:  # noqa: BLE001 — reported, then the run ends
        logger.exception("run failed before a mesh existed")
        summary.update(ok=False, error=f"{type(e).__name__}: {e}",
                       timings_ms=timings)
        return _finish(summary, out, work, keep_work, t_start)

    assets = upstream.assets_dir()
    channels_dir = staged.export_dir

    # Part channels (our pass over upstream's mv_image frames). Needed by
    # part-IoU, zone fitting and the wrinkle exclusions; fail-open.
    t0 = time.monotonic()
    if not (base / "parts").is_dir() or not any((base / "parts").glob("*.npz")):
        try:
            from ai3dskin.recon import parts

            summary["parts"] = parts.write_part_channels(base)
        except Exception as e:  # noqa: BLE001
            logger.warning("part channels skipped: %r", e)
            summary["parts"] = {"error": f"{type(e).__name__}: {e}"}
    _timed("parts", t0)

    # Metric scale: only with fixture templates (see texturing/scale.py).
    t0 = time.monotonic()
    try:
        from ai3dskin.recon import scale as scale_stage

        scale_block = scale_stage.estimate(
            recon_dir=base, photos_dir=staged.images_dir, channels_dir=channels_dir,
            result_ply=result_ply, assets_dir=assets, output_prefix=str(out),
            workdir=work)
    except Exception as e:  # noqa: BLE001
        logger.warning("scale skipped — mesh stays relative: %r", e)
        scale_block = {"kind": "relative", "reason": f"{type(e).__name__}: {e}"}
    summary["scale"] = scale_block
    _timed("scale", t0)

    texture_set: dict[str, Any] | None = None
    summary["texture_status"] = "skipped"
    if texture:
        t0 = time.monotonic()
        try:
            from ai3dskin.recon import texture as texture_stage

            texture_set = texture_stage.bake(
                recon_dir=base, photos_dir=staged.images_dir, channels_dir=channels_dir,
                result_ply=result_ply, assets_dir=assets, output_prefix=str(out),
                workdir=work, front_pose=scale_block.get("front_pose"))
            summary["texture_status"] = "completed"
        except Exception as e:  # noqa: BLE001
            logger.exception("texturing failed — the mesh still ships")
            texture_set = {"error": f"{type(e).__name__}: {e}"}
            summary["texture_status"] = "failed"
        summary["texture_set"] = texture_set
        _timed("texture", t0)

    summary["analysis"] = None
    if analysis and summary["texture_status"] == "completed":
        t0 = time.monotonic()
        try:
            from ai3dskin.analysis import stage

            block = stage.run_analysis(
                recon_dir=base, photos_dir=staged.images_dir, channels_dir=channels_dir,
                output_prefix=str(out), work_dir=work, storage_put=outputs.put_file,
                front_pose=scale_block.get("front_pose"), texture_set=texture_set,
                engine="vggt", scale=scale_block)
        except Exception as e:  # noqa: BLE001 — import-time failure, say so
            block = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:500]}
        outputs.put_json(block, out, "analysis/analysis.json")
        summary["analysis"] = {"status": block.get("status"),
                               "file": "analysis/analysis.json",
                               **({"error": block["error"]} if "error" in block else {})}
        _timed("analysis", t0)

    if evaluate:
        t0 = time.monotonic()
        summary["eval"] = _evaluate(base, result_ply, assets, out, work)
        _timed("eval", t0)

    summary["ok"] = True
    summary["timings_ms"] = timings
    analysis_rel = "analysis/analysis.json" if summary.get("analysis") else None
    summary["viewer_manifest"] = write_viewer_manifest(
        out, texture_set if summary["texture_status"] == "completed" else None,
        analysis_rel)
    summary["quality_report"] = outputs.put_json(quality_report(summary), out,
                                                 "quality_report.json")
    return _finish(summary, out, work, keep_work, t_start)


def _evaluate(base: Path, result_ply: Path, assets: Path, out: Path,
              work: Path) -> dict[str, Any]:
    block: dict[str, Any] = {}
    try:
        from ai3dskin.eval import partiou

        block["part_iou"] = partiou.evaluate(base, result_ply, assets)
    except Exception as e:  # noqa: BLE001
        block["part_iou"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        from ai3dskin.eval import claygrid

        grid = claygrid.clay_grid(result_ply, assets, work / "eval")
        block["clay_grid"] = [outputs.put_file(p, out, f"eval/{p.name}") for p in grid]
    except Exception as e:  # noqa: BLE001
        block["clay_grid"] = {"error": f"{type(e).__name__}: {e}"}
    return block


def write_viewer_manifest(out: Path, texture_set: dict[str, Any] | None,
                          analysis_rel: str | None) -> str | None:
    """`viewer_manifest.json` — the contract `viewer/` loads. Every path is
    relative to the manifest itself, which sits at the root of `out`."""
    if not texture_set or not texture_set.get("mesh"):
        return None
    from ai3dskin.texturing import channelmap

    groups = {slug: group for slug, group in channelmap.CHANNELS.values()}
    atlases = texture_set.get("atlases") or {}
    overlays: dict[str, str] = {}
    if analysis_rel and (out / analysis_rel).exists():
        try:
            payload = json.loads((out / analysis_rel).read_text())
            for name, ov in (payload.get("overlays") or {}).items():
                if isinstance(ov, dict) and ov.get("space") == "atlas" and ov.get("uri"):
                    overlays[name] = ov["uri"]
        except (OSError, ValueError):
            pass
    manifest = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "mesh": texture_set["mesh"],
        "atlases": atlases,
        "view_atlases": texture_set.get("view_atlases") or None,
        "coverage": texture_set.get("coverage"),
        "analysis": analysis_rel,
        "analysis_overlays": overlays or None,
        "layers": [{"slug": s, **({"group": groups[s]} if s in groups else {})}
                   for s in atlases],
    }
    return outputs.put_json(manifest, out, "viewer_manifest.json")


def quality_report(summary: dict[str, Any]) -> dict[str, Any]:
    """The short, honest answer to "can I use this run, and for what?".

    Built only from what the run measured. Warnings name a place NOT to
    trust; they never upgrade a number."""
    warnings: list[str] = []
    rec = summary.get("reconstruction") or {}
    dropped = rec.get("views_dropped_empty_mask") or []
    if dropped:
        warnings.append(f"{len(dropped)} view(s) dropped: no face mask ({dropped})")
    scale = summary.get("scale") or {}
    if scale.get("kind") != "metric-approx":
        warnings.append("mesh is unitless (no metric scale): distances and areas "
                        "are relative only")
    else:
        warnings.append(f"metric scale is approximate ({scale.get('method')}, "
                        f"{scale.get('accuracy_class', '').split(' ')[0]}); compare "
                        "same-device sessions, do not read absolute anatomy")
    warnings.append("eye and mouth openings are reconstructed as the upstream "
                    "engine leaves them; never measure in the eye region")
    tex = summary.get("texture_set") or {}
    qc = tex.get("qc") or {}
    if summary.get("texture_status") != "completed":
        warnings.append(f"texturing {summary.get('texture_status')}: "
                        f"{tex.get('error', '')}".strip())
    an = summary.get("analysis") or {}
    if an and an.get("status") != "completed":
        warnings.append(f"analysis {an.get('status')}: {an.get('error', '')}".strip())
    piou = ((summary.get("eval") or {}).get("part_iou") or {})
    return {
        "ok": bool(summary.get("ok")),
        "views_used": rec.get("views_used"),
        "views_dropped": dropped,
        "scale": {k: scale.get(k) for k in ("kind", "method", "accuracy_class",
                                            "reason", "factor_mm_per_unit")
                  if k in scale},
        "texture_coverage_pct": qc.get("coverage_pct"),
        "texture_coverage_basis": qc.get("coverage_basis"),
        "part_iou": {k: v for k, v in piou.items() if k != "views"} or None,
        "analysis_status": an.get("status") if an else None,
        "warnings": warnings,
    }


def _finish(summary: dict[str, Any], out: Path, work: Path, keep_work: bool,
            t_start: float) -> dict[str, Any]:
    summary["elapsed_s"] = round(time.monotonic() - t_start, 1)
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    else:
        summary["work_dir"] = str(work)
    from ai3dskin.analysis.stage import json_safe

    outputs.put_json(json_safe(summary), out, "summary.json")
    return summary


def dry_run(capture: Path, out: Path, *, layout: str = "auto") -> dict[str, Any]:
    """Stage the input and check the upstream install without running any
    model. Runs anywhere — no GPU, no weights."""
    from ai3dskin import ingest, upstream
    from ai3dskin.texturing import channelmap

    out = Path(out)
    work = out / "_work"
    if work.exists():
        shutil.rmtree(work)
    staged = ingest.stage(Path(capture), work, layout=layout)
    problems = upstream.check_installed()
    # Every channel file the texture stage will read, as the texture stage
    # reads it (scan_export): a numbered export is used in place, and its
    # angle-per-directory form keeps the files one level down.
    export_dir = Path(staged.export_dir)
    export = channelmap.scan_export(export_dir)
    plan = {
        "input": staged.as_dict(),
        "staged_views": sorted(p.name for p in staged.images_dir.glob("*.png")),
        "staged_export": sorted(mi.path.relative_to(export_dir).as_posix()
                                for per_pose in export.values()
                                for mi in per_pose.values()),
        "upstream_ready": not problems,
        "upstream_problems": problems,
        "stages": ["reconstruct (VGGTFace, GPU)", "parts", "scale", "texture",
                   "analysis", "eval"],
        "enough_views": staged.views >= upstream.MIN_VIEWS,
    }
    outputs.put_json(plan, out, "dry_run.json")
    return plan
