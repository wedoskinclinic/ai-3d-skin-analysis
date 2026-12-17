# SPDX-License-Identifier: Apache-2.0
"""Turn a capture folder into the two things the pipeline consumes:

  images_dir   the mesh-input views — RGB only, PNG, one file per view
  export_dir   every channel of every view, named in the canonical
               `NN_<channel>[ (view)].png` scheme (`texturing.channelmap`)

A capture is a set of face images in several imaging channels (white light,
cross-/parallel-polarised, UV, optional device-computed maps) from several
view angles, from any skin-imaging device or camera rig. Every downstream
stage (texturing, scale, analysis) identifies a file's channel and view by
its canonical name, so ingest is the ONLY place that knows about input
layouts. Three are accepted (docs/USAGE.md has the full input spec):

MANIFEST (`capture.json` in the capture folder — any device)::

    {"format": "ai3dskin-capture", "version": 1,
     "views": [{"name": "front", "channels": {"rgb": "a.jpg", "cpl": "b.jpg"}},
               ...]}

  or, for a device whose files follow a naming pattern,

    {"format": "ai3dskin-capture", "version": 1,
     "pattern": "{view}/{token}.jpg", "views": ["front", "left", "right"],
     "channels": {"rgb": "white", "cpl": "cross", "uv": "uv"}}

  The first listed view is view 0. Channel names are the names in
  `texturing.channelmap.CHANNELS`.

GENERIC (folder per channel)::

    capture/
      rgb/            required — one photo per view, >= 3 views
        view_a.jpg
        view_b.jpg
      cpl/            optional extra channels, one folder per channel,
        view_a.jpg    SAME file stems as rgb/ — i.e. taken from the same
      uv/             camera position as that RGB view
        ...

  A bare folder of photos is treated as `rgb/`.

NUMBERED (exports that already number files by channel id)::

    flat:       01_<label>.png, 01_<label> (1).png, 01_<label> (2).png, ...
    per-angle:  {left,center,right}/NN_<label>.png

  `NN` is the channel id of `texturing.channelmap.CHANNELS`.

Extra channels are TEXTURE: they are projected onto the mesh and analysed,
never used to build it. Every channel of one view must share that view's
camera frame, because one registration per view serves all its channels.

Why PNG: upstream VGGTFace reads `mv_image/{stem}.png` back after writing
`mv_image/{original name}`, so a `.jpg` input is preprocessed and then not
found at reconstruction time. Converting at ingest keeps upstream untouched.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ai3dskin.texturing import channelmap

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
# The canonical name carries the view in a single-digit ` (N)` suffix.
MAX_VIEWS = 10
SLUG_TO_MODE = {slug: mode_id for mode_id, (slug, _group) in channelmap.CHANNELS.items()}
MANIFEST_NAME = "capture.json"
MANIFEST_FORMAT = "ai3dskin-capture"


@dataclass
class Staged:
    images_dir: Path
    export_dir: Path
    layout: str                       # "manifest" | "generic" | "numbered"
    views: int
    modalities: list[str]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"layout": self.layout, "views": self.views,
                "modalities": self.modalities, "notes": self.notes}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                  and not p.name.startswith("."))


def _write_png(src: Path, dest: Path) -> None:
    """Copy PNGs byte-for-byte; decode anything else and re-encode losslessly
    (cv2 applies EXIF orientation on read, which is what a viewer shows)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".png":
        shutil.copyfile(src, dest)
        return
    import cv2

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot decode image: {src}")
    cv2.imwrite(str(dest), img)


def canonical_name(mode_id: int, slug: str, pose: int) -> str:
    """`01_rgb.png`, `01_rgb (1).png`, … — pose 0 keeps the plain name, as a
    flat device export does."""
    base = f"{mode_id:02d}_{slug}"
    return f"{base}.png" if pose == 0 else f"{base} ({pose}).png"


def detect_layout(capture: Path) -> str:
    if (capture / MANIFEST_NAME).is_file():
        return "manifest"
    return "numbered" if any(1 in per for per in channelmap.scan_export(capture).values()) \
        else "generic"


def _subsample(paths: list[Path], n: int) -> list[Path]:
    if len(paths) <= n:
        return paths
    step = (len(paths) - 1) / (n - 1)
    return [paths[round(i * step)] for i in range(n)]


def stage_generic(capture: Path, work: Path) -> Staged:
    rgb_dir = capture / "rgb" if (capture / "rgb").is_dir() else capture
    views = _images(rgb_dir)
    notes: list[str] = []
    if len(views) > MAX_VIEWS:
        notes.append(f"{len(views)} RGB views given; evenly subsampled to {MAX_VIEWS}")
        views = _subsample(views, MAX_VIEWS)
    if not views:
        raise RuntimeError(f"no RGB photos found in {rgb_dir}")

    images_dir, export_dir = work / "views", work / "export"
    modalities = ["rgb"]
    for pose, src in enumerate(views):
        name = canonical_name(1, "rgb", pose)
        _write_png(src, export_dir / name)
        _write_png(src, images_dir / name)

    if rgb_dir != capture:
        for sub in sorted(p for p in capture.iterdir() if p.is_dir() and p.name != "rgb"):
            mode_id = SLUG_TO_MODE.get(sub.name.lower())
            if mode_id is None:
                notes.append(f"ignored folder {sub.name!r} (not a known channel)")
                continue
            by_stem = {p.stem: p for p in _images(sub)}
            matched = 0
            for pose, rgb in enumerate(views):
                other = by_stem.get(rgb.stem)
                if other is None:
                    continue
                _write_png(other, export_dir / canonical_name(mode_id, sub.name.lower(), pose))
                matched += 1
            if matched:
                modalities.append(sub.name.lower())
            missing = len(views) - matched
            if missing:
                notes.append(f"{sub.name}: {missing} view(s) without a same-stem file")
    return Staged(images_dir, export_dir, "generic", len(views), modalities, notes)


def stage_numbered(capture: Path, work: Path) -> Staged:
    """The numbered export is used in place as `export_dir`; only the mesh-input
    channel (RGB) is copied out, named so its pose round-trips through
    `channelmap.parse_name` (the angle-per-directory layout gives every pose the
    same basename, so a copy by basename would overwrite)."""
    images_dir = work / "views"
    images_dir.mkdir(parents=True, exist_ok=True)
    poses = channelmap.scan_export(capture)
    n = 0
    for pose, per_pose in sorted(poses.items()):
        for mode_id in channelmap.MESH_INPUT_MODES:
            mi = per_pose.get(mode_id)
            if mi is None:
                continue
            name = mi.path.stem
            parsed = channelmap.parse_name(mi.path)
            if pose and (parsed is None or parsed.pose != pose):
                name = f"{name} ({pose})"
            _write_png(mi.path, images_dir / f"{name}.png")
            n += 1
    if n == 0:
        raise RuntimeError(f"no mesh-input channel (rgb, id 01) found in {capture}")
    slugs = sorted({mi.slug for per in poses.values() for mi in per.values()})
    return Staged(images_dir, capture, "numbered", n, slugs)


def read_manifest(capture: Path) -> list[tuple[str, dict[str, Path]]]:
    """`capture.json` -> [(view name, {channel: file})], view 0 first.

    Raises on anything malformed — a wrong manifest must stop the run
    before GPU time is spent, never be half-applied."""
    import json

    path = capture / MANIFEST_NAME
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read {path}: {e}") from e
    if doc.get("format") != MANIFEST_FORMAT or doc.get("version") != 1:
        raise RuntimeError(f"{path}: expected format {MANIFEST_FORMAT!r}, version 1")
    views_doc = doc.get("views")
    if not isinstance(views_doc, list) or not views_doc:
        raise RuntimeError(f"{path}: 'views' must be a non-empty list")

    def _check(channel: str) -> None:
        if channel not in SLUG_TO_MODE:
            raise RuntimeError(f"{path}: unknown channel {channel!r} "
                               f"(known: {', '.join(SLUG_TO_MODE)})")

    out: list[tuple[str, dict[str, Path]]] = []
    if "pattern" in doc:
        pattern, tokens = doc["pattern"], doc.get("channels")
        if not isinstance(tokens, dict) or not tokens:
            raise RuntimeError(f"{path}: 'pattern' needs a 'channels' map")
        for view in views_doc:
            files = {}
            for channel, token in tokens.items():
                _check(channel)
                files[channel] = capture / pattern.format(view=view, token=token,
                                                          channel=channel)
            out.append((str(view), files))
    else:
        for i, entry in enumerate(views_doc):
            if not isinstance(entry, dict) or not isinstance(entry.get("channels"), dict):
                raise RuntimeError(f"{path}: views[{i}] needs a 'channels' map")
            files = {}
            for channel, rel in entry["channels"].items():
                _check(channel)
                files[channel] = capture / rel
            out.append((str(entry.get("name", i)), files))
    return out


def stage_manifest(capture: Path, work: Path) -> Staged:
    """Stage a capture described by `capture.json` (see module docstring)."""
    notes: list[str] = []
    views = []
    for name, files in read_manifest(capture):
        rgb = files.get("rgb")
        if rgb is None or not rgb.is_file():
            notes.append(f"view {name!r} skipped: no rgb file")
            continue
        views.append((name, files))
    if len(views) > MAX_VIEWS:
        notes.append(f"{len(views)} views given; evenly subsampled to {MAX_VIEWS}")
        views = _subsample(views, MAX_VIEWS)
    if not views:
        raise RuntimeError(f"no view with an rgb file in {capture / MANIFEST_NAME}")

    images_dir, export_dir = work / "views", work / "export"
    present: set[str] = set()
    for pose, (name, files) in enumerate(views):
        for channel, src in files.items():
            if not src.is_file():
                notes.append(f"view {name!r}: {channel} file missing ({src.name})")
                continue
            dest = canonical_name(SLUG_TO_MODE[channel], channel, pose)
            _write_png(src, export_dir / dest)
            if channel == "rgb":
                _write_png(src, images_dir / dest)
            present.add(channel)
    modalities = ["rgb"] + sorted(present - {"rgb"})
    return Staged(images_dir, export_dir, "manifest", len(views), modalities, notes)


def stage(capture: Path, work: Path, layout: str = "auto") -> Staged:
    capture = Path(capture)
    if not capture.is_dir():
        raise RuntimeError(f"capture folder not found: {capture}")
    if layout == "auto":
        layout = detect_layout(capture)
    stagers = {"manifest": stage_manifest, "numbered": stage_numbered,
               "generic": stage_generic}
    if layout not in stagers:
        raise RuntimeError(f"unknown layout {layout!r}")
    staged = stagers[layout](capture, work)
    logger.info("capture staged: %s", staged.as_dict())
    return staged
