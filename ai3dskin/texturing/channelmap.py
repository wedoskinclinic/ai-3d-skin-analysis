# SPDX-License-Identifier: Apache-2.0
"""The channel schema: which imaging channels the pipeline knows, and the
canonical file names every stage after ingest reads.

A capture is a set of face images in several imaging CHANNELS (white light,
cross-polarised, parallel-polarised, UV, optionally maps a device computed
from them) taken from several VIEW angles, by any skin-imaging device or
camera rig. `ai3dskin.ingest` turns whatever layout the user has into ONE
internal naming scheme in the work directory:

    NN_<channel>[ (V)].png

`NN` is the channel id in `CHANNELS` below, `<channel>` its name, and the
optional ` (V)` suffix the view index (no suffix = view 0). Every downstream
stage (texture bake, scale, analysis) recovers "which channel, which view"
from that name alone.

All channels of one view must share the camera frame (same position, same
framing — e.g. a device that fires several light sources while the face
rests on a chin rest), because ONE UV registration per view serves every
channel of that view.

`scan_export` also reads exports that already use numbered names
(`NN_<anything>[ (V)].png`, or one folder per angle holding un-suffixed
`NN_<anything>.png`), where `NN` follows the ids below.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

# channel id -> (name, group). "photo" channels render lit in the viewer
# (portrait regime); "analysis" channels are maps a device computed and render
# shading-neutral (clinical regime). The ids are this project's schema; they
# are also the `NN` of the internal file names.
CHANNELS: dict[int, tuple[str, str]] = {
    1: ("rgb", "photo"),             # white / natural light — REQUIRED, builds the mesh
    2: ("cpl", "photo"),             # cross-polarised light — specular-free
    3: ("ppl", "photo"),             # parallel-polarised light — specular-enhanced
    4: ("bw_texture", "analysis"),   # device-computed black-and-white texture chart
    5: ("red", "analysis"),          # device-computed red-area map (red on white)
    6: ("pigment", "analysis"),      # device-computed pigment map
    7: ("brown", "analysis"),        # device-computed brown-area map (brown on white)
    8: ("uv", "photo"),              # UV fluorescence photograph
    9: ("red_heat", "analysis"),     # device-computed red-area heat map
}
#: Backwards-compatible alias used throughout the analysis code.
MODES = CHANNELS

# The mesh is built from RGB ONLY. Polarised channels are texture, not shape:
# PPL's specular-enhanced appearance corrupts Pixel3DMM's UV predictions
# exactly at the closed features — measured on a real capture: the same
# scan reconstructs mouth gap 208→0.0 and both eye gaps →0.0 when
# PPL leaves the mesh input, with naturally closed lips/lids in the clay.
MESH_INPUT_MODES = (1,)

_NAME_RE = re.compile(r"^(\d{2})_.*?(?:\((\d)\))?\.(?:png|jpe?g)$", re.IGNORECASE)

# `{base}_thumb.jpg` is a derived-thumbnail convention export tools may
# follow. An angle folder then holds twice as many files: every
# full-resolution capture has a thumbnail beside it.
#
# Both match _NAME_RE — same `NN_` ordinal, and `.jpg` is an accepted
# extension — so both parsed to the same (pose, mode). `scan_export` keeps the
# LAST write, and `sorted()` puts `…_RGB_.png` before `…_RGB__thumb.jpg`
# because '.' (0x2E) sorts under '_' (0x5F). So the thumbnail won, every mode
# silently became its own thumbnail, and the reconstruction ran on postage
# stamps — VGGTFace produced no result.ply and swallowed the reason.
#
# The optional ` (N)` covers a thumb that has already been through
# `ai3dskin.ingest.stage_numbered`'s pose-suffix rename.
_THUMB_RE = re.compile(r"_thumb\s*(?:\(\d\))?\.(?:png|jpe?g)$", re.IGNORECASE)


@dataclass(frozen=True)
class ChannelImage:
    path: Path
    mode_id: int
    slug: str
    group: str
    pose: int          # 0 = base name, 1/2 = " (1)" / " (2)"


def parse_name(path: str | Path) -> ChannelImage | None:
    p = Path(path)
    # Rejected BEFORE the ordinal match: a thumbnail is a valid channel name in
    # every other respect, which is exactly why it displaced the real capture.
    if _THUMB_RE.search(p.name):
        return None
    m = _NAME_RE.match(p.name)
    if not m:
        return None
    mode_id = int(m.group(1))
    if mode_id not in MODES:
        return None
    slug, group = MODES[mode_id]
    return ChannelImage(path=p, mode_id=mode_id, slug=slug, group=group,
                       pose=int(m.group(2)) if m.group(2) else 0)


# Some export tools store one directory per angle instead of the flat
# flat ` (1)` / ` (2)` suffixes:
#
#     <capture>/{left,center,right}/NN_<label>.png
#
# Same channels, same views, different filing. Without this map every
# file under `left/` parses as pose 0 and the per-pose dict keeps only the last
# one — which is how a 27-image capture reached the reconstruction as a single
# RGB frame and died on "need >=3 views".
#
# The numbers are grouping keys, not geometry: `ai3dskin.recon.scale` elects
# the front pose by landmark asymmetry across whatever poses exist, so nothing
# downstream reads 0 as "frontal". `center -> 0` only because a flat export
# gives its primary shot the un-suffixed name.
ANGLE_POSES: dict[str, int] = {
    "center": 0, "front": 0, "middle": 0,
    "left": 1,
    "right": 2,
}


def scan_export(folder: str | Path) -> dict[int, dict[int, ChannelImage]]:
    """{pose: {mode_id: image}} for an export directory.

    Handles both layouts: the flat export (pose from the ` (N)`
    filename suffix) and the angle-per-directory export (pose from the
    directory name, see ANGLE_POSES). Unparseable files and unrecognised
    directories are skipped — the caller decides whether that is an error.
    """
    out: dict[int, dict[int, ChannelImage]] = {}

    def _take(p: Path, pose: int | None = None) -> None:
        mi = parse_name(p)
        if mi is None:
            return
        if pose is not None and pose != mi.pose:
            mi = replace(mi, pose=pose)
        out.setdefault(mi.pose, {})[mi.mode_id] = mi

    for p in sorted(Path(folder).iterdir()):
        if p.is_dir():
            angle_pose = ANGLE_POSES.get(p.name.lower())
            if angle_pose is None:
                continue
            for q in sorted(p.iterdir()):
                _take(q, angle_pose)
        else:
            _take(p)
    return out
