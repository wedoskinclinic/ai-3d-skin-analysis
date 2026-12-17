# SPDX-License-Identifier: Apache-2.0
"""The reconstruction engine, run EXACTLY as its authors ship it.

This release does not contain, vendor, patch or re-implement any part of
VGGTFace or Pixel3DMM. `scripts/setup_upstream.sh` clones both at the pinned
commits below into `$AI3DSKIN_UPSTREAM_DIR` (default `./third_party`) and this
module invokes their own documented entry points as subprocesses:

    python preprocess.py --image_folder <views> --output_folder <base>
    python vggtface_infer.py --BASE_PATHS <base>

Everything this project adds (part channels, texturing, analysis, eval)
reads the files those two scripts write and never reaches into their code.

Two upstream behaviours the caller has to absorb, because we do not edit
their code to fix them:

  * Success is judged ONLY by `result.ply` existing. vggtface_infer.py wraps
    the reconstruction in a broad `except` that prints and exits 0, so its
    exit code is not a signal; the printed tail rides the exception instead.
  * An all-zero face mask (cross-polarised frames, a wrong pyfacer build)
    poisons the whole reconstruction (`mask / mask.max()` goes NaN). Views
    whose mask is empty are dropped BEFORE inference and the drop is
    reported. Deleting input files is not a code change to upstream.

Both scripts resolve `./assets`, `./third_party` and `./pretrained_weights`
relative to the working directory, and both hard-code CUDA — the GPU path
needs an NVIDIA GPU (see docs/USAGE.md).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# The ONLY reconstruction engine versions this release is tested against.
# Changing either is a deliberate act: bump here, in scripts/setup_upstream.sh
# and in THIRD_PARTY_LICENSES.md together.
VGGTFACE_REPO = "https://github.com/grignarder/vggtface"
VGGTFACE_SHA = "ef3c7119bbf22acfed7ea9407107d09ea94668fa"
PIXEL3DMM_REPO = "https://github.com/SimonGiebenhain/pixel3dmm"
PIXEL3DMM_SHA = "fcd1fa973c7715b02a8948dfc679dff53cf85924"
# Pixel3DMM's own installer clones facer's default branch and overlays two
# files from `src/pixel3dmm/preprocessing/replacement_code/`; VGGTFace's
# preprocess.py is written against that overlaid facer. We pin the commit
# the installer would have fetched on the day this release was cut.
FACER_REPO = "https://github.com/FacePerceiver/facer"
FACER_SHA = "ddd35c76ff840174b8a5403ad1c1255e37b8782b"

# vggtface_infer.py reads at most this many views (its own slice).
UPSTREAM_MAX_VIEWS = 16
MIN_VIEWS = 3


def upstream_dir() -> Path:
    return Path(os.environ.get("AI3DSKIN_UPSTREAM_DIR", "third_party")).resolve()


def vggtface_dir() -> Path:
    """Where the pristine VGGTFace checkout lives. `VGGTFACE_DIR` overrides,
    for a checkout made by hand."""
    env = os.environ.get("VGGTFACE_DIR")
    return Path(env).resolve() if env else upstream_dir() / "vggtface"


def assets_dir() -> Path:
    """VGGTFace's template assets (flame_template.ply, flame_template_uvs.npy,
    boundary_indices.pkl). Read at runtime, never copied into this repo: they
    are derived from FLAME topology (see THIRD_PARTY_LICENSES.md)."""
    return vggtface_dir() / "assets"


def check_installed() -> list[str]:
    """Human-readable problems with the upstream install; empty = ready."""
    problems = []
    vd = vggtface_dir()
    for rel in ("preprocess.py", "vggtface_infer.py",
                "assets/flame_template.ply", "assets/boundary_indices.pkl",
                "assets/flame_template_uvs.npy",
                "pretrained_weights/vggt_weights.pt"):
        if not (vd / rel).exists():
            problems.append(f"missing {vd / rel}")
    code_base = os.environ.get("PIXEL3DMM_CODE_BASE")
    if not code_base:
        problems.append("PIXEL3DMM_CODE_BASE is unset (Pixel3DMM's env_paths needs it)")
    elif not (Path(code_base) / "pretrained_weights" / "uv.ckpt").exists():
        problems.append(f"missing {Path(code_base) / 'pretrained_weights' / 'uv.ckpt'}")
    if problems:
        problems.append("run scripts/setup_upstream.sh (see docs/USAGE.md)")
    return problems


def _run(name: str, cmd: list[str]) -> str:
    """Run one upstream CLI from its own directory, streaming every line so
    the whole transcript is visible. Returns the last 40 lines for error
    messages — the only evidence when vggtface_infer swallows an exception."""
    logger.info("%s: %s", name, " ".join(cmd))
    for var in ("PIXEL3DMM_PREPROCESSED_DATA", "PIXEL3DMM_TRACKING_OUTPUT"):
        # Pixel3DMM's env_paths raises at import unless these exist.
        if os.environ.get(var):
            Path(os.environ[var]).mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, cwd=vggtface_dir(), text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{name}] {line.rstrip()}", flush=True)
        lines.append(line.rstrip())
    proc.wait()
    tail = "\n".join(lines[-40:])
    if proc.returncode != 0:
        raise RuntimeError(f"{name} exited {proc.returncode}; last lines:\n{tail}")
    return tail


def preprocess(images_dir: Path, base: Path) -> dict[str, int]:
    """Upstream preprocess.py: mv_image/ (518²), uv/ (Pixel3DMM UV field),
    mask/ (facer face mask) under `base`. Counts are read back from disk —
    the contract the rest of the pipeline trusts is what landed."""
    base.mkdir(parents=True, exist_ok=True)
    _run("preprocess", [sys.executable, "preprocess.py",
                        "--image_folder", str(images_dir),
                        "--output_folder", str(base)])
    return {
        "mv_image": len(list((base / "mv_image").glob("*"))),
        "uv": len(list((base / "uv").glob("*.npy"))),
        "mask": len(list((base / "mask").glob("*.npy"))),
    }


def drop_empty_mask_views(base: Path) -> tuple[int, list[str]]:
    """Remove every view whose face mask has no nonzero pixel (see module
    docstring). Returns (views kept, stems dropped)."""
    import numpy as np

    dropped: list[str] = []
    for mp in sorted((base / "mask").glob("*.npy")):
        if np.any(np.load(mp)):
            continue
        stem = mp.stem
        dropped.append(stem)
        mp.unlink()
        (base / "uv" / f"{stem}_uv.npy").unlink(missing_ok=True)
        (base / "mv_image" / f"{stem}.png").unlink(missing_ok=True)
    return len(list((base / "mask").glob("*.npy"))), dropped


def infer(base: Path) -> str:
    """Upstream vggtface_infer.py on one preprocessed folder → base/result.ply."""
    return _run("vggtface_infer", [sys.executable, "vggtface_infer.py",
                                   "--BASE_PATHS", str(base)])


def reconstruct(images_dir: Path, base: Path) -> dict:
    """preprocess → drop poisoned views → infer. Raises with an actionable
    message on the known dead ends; returns the run record on success."""
    problems = check_installed()
    if problems:
        raise RuntimeError("upstream engine not installed:\n  " + "\n  ".join(problems))

    counts = preprocess(images_dir, base)
    if min(counts.values()) == 0:
        raise RuntimeError(
            f"preprocess produced mv_image={counts['mv_image']} uv={counts['uv']} "
            f"mask={counts['mask']} — no usable faces detected (check lighting "
            "and pose of the input photos)")
    kept, dropped = drop_empty_mask_views(base)
    if dropped:
        logger.warning("views dropped (empty face mask): %s", dropped)
    if kept < MIN_VIEWS:
        raise RuntimeError(
            f"only {kept} view(s) have a usable face mask (dropped: {dropped}) — "
            f"need >= {MIN_VIEWS}. Check that faces are centred, well lit and "
            "fill the frame. An all-zero mask on EVERY view usually means the "
            "facer build is not the one Pixel3DMM's installer produces.")

    tail = infer(base)
    if not (base / "result.ply").exists():
        raise RuntimeError(
            "vggtface_infer finished without result.ply (it catches its own "
            f"exceptions and exits 0); output tail:\n{tail}")
    return {"engine": "vggtface", "vggtface_sha": VGGTFACE_SHA,
            "pixel3dmm_sha": PIXEL3DMM_SHA, "preprocessed": counts,
            "views_used": kept, "views_dropped_empty_mask": dropped}
