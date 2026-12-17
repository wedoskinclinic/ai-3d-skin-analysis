# SPDX-License-Identifier: Apache-2.0
"""Every third-party model weight the pipeline uses, in ONE registry.

None of them is redistributed by this repository. `python -m ai3dskin.weights
fetch` downloads the ones that must be placed by hand from their ORIGIN, and
prints each license before it downloads; the rest are fetched by the library
that uses them on first run. THIRD_PARTY_LICENSES.md carries the verified
terms and sources — keep the two in step.

Origins use two schemes: plain https, and "drive:<id>" for Google Drive via
gdown (the scheme Pixel3DMM's own installer uses). A quota denial from Drive
yields a tiny HTML file, which the size floor catches.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ai3dskin.upstream import upstream_dir

#: dest is relative to $AI3DSKIN_UPSTREAM_DIR; None = fetched by a library.
REGISTRY: dict[str, dict] = {
    "VGGT-1B": {
        "origin": "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
        "dest": "vggtface/pretrained_weights/vggt_weights.pt",
        "license": "CC-BY-NC-4.0 (non-commercial)",
        "source": "https://huggingface.co/facebook/VGGT-1B",
        "min_mb": 4000,
    },
    "Pixel3DMM UV predictor (uv.ckpt)": {
        "origin": "drive:1SDV_8_qWTe__rX_8e4Fi-BE3aES0YzJY",
        "dest": "pixel3dmm/pretrained_weights/uv.ckpt",
        "license": "CC-BY-NC-4.0 (non-commercial)",
        "source": "https://github.com/SimonGiebenhain/pixel3dmm",
        "min_mb": 2000,
    },
    "facer face parser farl/celebm/448": {
        "origin": "https://github.com/FacePerceiver/facer/releases/download/models-v1/"
                  "face_parsing.farl.celebm.main_ema_181500_jit.pt",
        "dest": None,
        "license": "no license stated; trained on CelebAMask-HQ (non-commercial "
                   "research only) — treat as non-commercial",
        "source": "https://github.com/FacePerceiver/facer",
    },
    "RetinaFace mobilenet0.25 (face detector)": {
        "origin": "https://github.com/elliottzheng/face-detection/releases/download/"
                  "0.0.1/mobilenet0.25_Final.pth",
        "dest": None,
        "license": "code MIT; weights unlicensed, trained on WIDER FACE "
                   "(CC BY-NC-ND) — treat as non-commercial",
        "source": "https://github.com/elliottzheng/face-detection",
    },
    "timm vit_base_patch16_224.dino (Pixel3DMM encoder backbone)": {
        "origin": "https://huggingface.co/timm/vit_base_patch16_224.dino",
        "dest": None,
        "license": "Apache-2.0",
        "source": "https://huggingface.co/timm/vit_base_patch16_224.dino",
    },
}


def print_licenses() -> None:
    print("Third-party model weights used by this pipeline (none are "
          "redistributed here):\n")
    for name, spec in REGISTRY.items():
        how = (f"placed at $AI3DSKIN_UPSTREAM_DIR/{spec['dest']}" if spec["dest"]
               else "downloaded by its library on first use")
        print(f"- {name}\n    license: {spec['license']}\n"
              f"    source:  {spec['source']}\n    {how}")
    print("\nThe template assets VGGTFace ships are derived from FLAME topology; "
          "FLAME is licensed for non-commercial scientific research only "
          "(https://flame.is.tue.mpg.de/modellicense.html).")


def _download(origin: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if origin.startswith("drive:"):
        import gdown

        gdown.download(id=origin[len("drive:"):], output=str(dest), quiet=False)
        return
    import urllib.request

    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(origin, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.rename(dest)


def fetch(root: Path | None = None) -> dict[str, str]:
    """Download every hand-placed weight that is missing or truncated."""
    root = root or upstream_dir()
    report: dict[str, str] = {}
    for name, spec in REGISTRY.items():
        if not spec["dest"]:
            continue
        dest = root / spec["dest"]
        if dest.exists() and dest.stat().st_size // 1_000_000 >= spec["min_mb"]:
            report[name] = "present"
            continue
        print(f"\n{name}\n  license: {spec['license']}\n  source:  {spec['source']}",
              flush=True)
        try:
            _download(spec["origin"], dest)
            mb = dest.stat().st_size // 1_000_000
            if mb < spec["min_mb"]:
                raise RuntimeError(f"{mb} MB < expected {spec['min_mb']} MB — "
                                   "rate-limited or truncated; re-run")
            report[name] = f"fetched ({mb} MB)"
        except Exception as e:  # noqa: BLE001 — one dead origin must not hide the rest
            report[name] = f"FAILED: {e}"
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ai3dskin.weights")
    ap.add_argument("command", choices=["fetch", "licenses"])
    a = ap.parse_args(argv)
    if a.command == "licenses":
        print_licenses()
        return 0
    report = fetch()
    for k, v in report.items():
        print(f"{k}: {v}")
    return 1 if any(v.startswith("FAILED") for v in report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
