# SPDX-License-Identifier: Apache-2.0
"""Delivery encoding: the baseline JPEG/glb path plus an optional
GPU-compressed-texture upgrade.

Atlases ship as quality-92 JPEG (4096² ≈ 1.5–3 MB — within spitting distance
of KTX2/UASTC sizes) plus a 1024² preview JPEG per atlas; geometry ships as
plain glb (the FLAME mesh is ~1 MB). This module is that baseline path,
UNCHANGED, plus two OPTIONAL additions gated by env knobs that default
OFF — flip neither and this file's behaviour and output bytes are identical
to the baseline:

- `write_atlas(..., ktx2=True)` / `SKIN_TEXTURE_KTX2_ENABLED=1` additionally
  writes a `<base>.ktx2` (UASTC, mip-mapped) via whichever GPU-texture CLI is
  actually installed (`toktx` preferred, `basisu` fallback) and returns its
  path under the `"ktx2"` key — the jpg/preview keys and files are unaffected,
  so `atlas_uris[slug]` in ai3dskin/recon/texture.py only grows a key, it never
  loses one.
- `compress_glb_draco(..., draco=True)` / `SKIN_TEXTURE_DRACO_ENABLED=1`
  re-exports an already-built glb with `KHR_draco_mesh_compression`.

Neither encoder binary/codec is present in this dev environment (checked:
no `toktx`/`basisu` on PATH, no `dracox` package for trimesh's Draco
exporter) — enabling either flag here raises a clear `EncoderUnavailable`
naming exactly what to install, rather than silently shipping the
uncompressed asset under a compressed-sounding flag. See each function's
docstring for the honesty check behind that (trimesh in particular emits a
spec-invalid "required but absent" Draco primitive when no codec is
registered — we verify the compressed payload actually landed, not just
that the export call didn't throw).

Posters (3 lit-ish renders for reports and previews) use matplotlib:
always works headless, no GL required.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np


def _flag(name: str, explicit: bool | None) -> bool:
    """Truthy-env convention shared by the SKIN_* knobs;
    `explicit` (a direct kwarg) wins so tests never need to touch os.environ."""
    if explicit is not None:
        return explicit
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


class EncoderUnavailable(RuntimeError):
    """A compression flag was explicitly enabled but the tool/codec it
    needs isn't installed. Never caught internally and silently downgraded —
    the caller opted in, so a stale flag on a machine missing the tool must
    fail loudly rather than ship an asset that quietly isn't compressed."""


class Ktx2EncoderUnavailable(EncoderUnavailable):
    pass


class DracoCompressionUnavailable(EncoderUnavailable):
    pass


def write_atlas(atlas_u8_rgb: np.ndarray, out_base: Path,
                quality: int = 92, preview_size: int = 1024,
                ktx2: bool | None = None) -> dict[str, str]:
    """Write `<base>.jpg` + `<base>_preview.jpg`; returns their paths.

    When KTX2 encoding is enabled (`ktx2=True` or
    `SKIN_TEXTURE_KTX2_ENABLED`), also writes `<base>.ktx2` and returns it
    under the `"ktx2"` key. Off by default: the jpg/preview write path above
    is untouched by this parameter, so flag-off output is byte-identical to
    the baseline."""
    import cv2

    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    full = out_base.with_suffix(".jpg")
    prev = out_base.parent / f"{out_base.name}_preview.jpg"
    bgr = atlas_u8_rgb[:, :, ::-1]
    cv2.imwrite(str(full), bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    small = cv2.resize(bgr, (preview_size, preview_size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(prev), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    paths = {"full": str(full), "preview": str(prev)}
    if _flag("SKIN_TEXTURE_KTX2_ENABLED", ktx2):
        paths["ktx2"] = str(encode_ktx2(atlas_u8_rgb, out_base))
    return paths


def _find_ktx2_encoder() -> tuple[str, str] | None:
    """First KTX2 CLI found on PATH as (name, absolute_path), preferring
    `toktx` (KTX-Software, actively maintained, the Khronos reference tool)
    over the standalone `basisu` CLI. None if neither is installed."""
    for name in ("toktx", "basisu"):
        found = shutil.which(name)
        if found:
            return name, found
    return None


def encode_ktx2(atlas_u8_rgb: np.ndarray, out_base: Path) -> Path:
    """UASTC-encode `atlas_u8_rgb` to `<out_base>.ktx2` via whichever CLI
    `_find_ktx2_encoder` finds. Raises `Ktx2EncoderUnavailable` — plainly,
    with an install pointer — when neither is on PATH; this function is only
    reached when the caller explicitly asked for ktx2, so a silent jpg-only
    fallback here would hide a misconfigured environment, not help it."""
    found = _find_ktx2_encoder()
    if found is None:
        raise Ktx2EncoderUnavailable(
            "KTX2 encoding was requested (ktx2=True / "
            "SKIN_TEXTURE_KTX2_ENABLED=1) but neither `toktx` "
            "(KTX-Software: https://github.com/KhronosGroup/KTX-Software) "
            "nor `basisu` (Basis Universal) was found on PATH. Install one "
            "of them, or leave the flag off to keep shipping jpg-only "
            "atlases (the default)."
        )
    tool, tool_path = found
    out_path = Path(out_base).with_suffix(".ktx2")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import cv2

    tmp_png = out_path.with_suffix(".ktx2src.png")
    cv2.imwrite(str(tmp_png), atlas_u8_rgb[:, :, ::-1])
    try:
        if tool == "toktx":
            cmd = [tool_path, "--t2", "--uastc", "--genmipmap",
                  str(out_path), str(tmp_png)]
        else:  # basisu
            cmd = [tool_path, "-ktx2", "-uastc", "-mipmap",
                  "-output_file", str(out_path), str(tmp_png)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not out_path.exists():
            raise Ktx2EncoderUnavailable(
                f"`{tool}` ran but did not produce {out_path.name} "
                f"(exit {proc.returncode}): {proc.stderr.strip()[:500]}"
            )
    finally:
        tmp_png.unlink(missing_ok=True)
    return out_path


def _glb_has_draco_primitive(blob: bytes) -> bool:
    """True iff at least one mesh primitive in the glb `blob` carries a real
    `KHR_draco_mesh_compression` payload — not merely the top-level
    `extensionsRequired` flag. trimesh (5.0.0, no `dracox` codec installed)
    sets that flag and skips the actual compression with no exception, which
    would otherwise ship a spec-invalid, unloadable glb under a flag that
    looks like success."""
    json_len = struct.unpack_from("<I", blob, 12)[0]
    tree = json.loads(blob[20:20 + json_len])
    return any(
        "KHR_draco_mesh_compression" in prim.get("extensions", {})
        for mesh in tree.get("meshes", [])
        for prim in mesh.get("primitives", [])
    )


def compress_glb_draco(glb_path: Path, out_path: Path | None = None,
                       draco: bool | None = None) -> Path:
    """No-op (returns `glb_path` unchanged) unless Draco compression is
    enabled via `draco=True` or `SKIN_TEXTURE_DRACO_ENABLED` — so a caller
    can unconditionally route every glb through this function and the baseline
    pipeline stays byte-identical until the flag flips.

    When enabled, re-exports `glb_path` with `KHR_draco_mesh_compression`
    via trimesh. trimesh only emits a real compressed payload when a codec
    plugin (the `dracox` package) has registered a "primitive_export"
    handler for that extension (see `trimesh.exchange.gltf.extensions`); with
    no plugin installed it silently writes a primitive that DECLARES the
    extension required but carries no compressed data instead of raising.
    We check the payload actually landed and raise
    `DracoCompressionUnavailable` ourselves when it didn't, naming the
    missing package, rather than trust the flag."""
    if not _flag("SKIN_TEXTURE_DRACO_ENABLED", draco):
        return Path(glb_path)

    import trimesh

    glb_path = Path(glb_path)
    out_path = Path(out_path) if out_path is not None else glb_path
    scene = trimesh.load(glb_path, file_type="glb", process=False)
    unavailable = (
        "Draco glb compression was requested (draco=True / "
        "SKIN_TEXTURE_DRACO_ENABLED=1) but no Draco codec is available to "
        "trimesh — install the codec your trimesh version uses (`DracoPy` "
        "for trimesh >= 5.1, the `dracox` package before that) to get real "
        "KHR_draco_mesh_compression output, or leave the flag off to keep "
        "shipping the uncompressed glb (the default)."
    )
    try:
        blob = scene.export(file_type="glb", extension_draco=True)
    except ImportError as e:
        # Newer trimesh imports its codec up front and raises instead of
        # writing the "required but absent" primitive older versions emit.
        raise DracoCompressionUnavailable(unavailable) from e
    if not _glb_has_draco_primitive(blob):
        raise DracoCompressionUnavailable(unavailable)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return out_path


def render_posters(V: np.ndarray, F: np.ndarray, uv: np.ndarray,
                   atlas_u8_rgb: np.ndarray, out_dir: Path,
                   views: tuple = ((10, 5), (10, -40), (10, 50)),
                   max_faces: int = 30000) -> list[Path]:
    """Three poster renders of the textured mesh (per-face colors sampled at
    face-centroid UV — poster-grade, not viewer-grade). Never raises for a
    cosmetic: returns whatever it managed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = atlas_u8_rgb.shape[0]
    fc = uv[F].mean(axis=1)
    rows = np.clip(((1 - fc[:, 1]) * (S - 1)).astype(int), 0, S - 1)
    cols = np.clip((fc[:, 0] * (S - 1)).astype(int), 0, S - 1)
    colors = atlas_u8_rgb[rows, cols] / 255.0

    keep = np.arange(len(F))
    if len(F) > max_faces:
        keep = np.linspace(0, len(F) - 1, max_faces).astype(int)

    c = V.mean(0)
    r = float(np.abs(V - c).max()) * 1.02
    out: list[Path] = []
    for i, (elev, azim) in enumerate(views):
        try:
            fig = plt.figure(figsize=(5, 6), dpi=110)
            ax = fig.add_subplot(111, projection="3d")
            coll = Poly3DCollection(V[F[keep]], linewidths=0)
            coll.set_facecolor(colors[keep])
            coll.set_edgecolor("none")
            ax.add_collection3d(coll)
            for setter, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
                setter(c[k] - r, c[k] + r)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            try:
                ax.set_box_aspect((1, 1, 1))
            except AttributeError:
                pass
            p = out_dir / f"poster-{i}.png"
            fig.savefig(p, bbox_inches="tight", transparent=True)
            plt.close(fig)
            out.append(p)
        except Exception:  # noqa: BLE001 — posters must never fail a run
            continue
    return out
