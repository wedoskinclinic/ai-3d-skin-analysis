# SPDX-License-Identifier: Apache-2.0
"""Per-view facial PART channels, written beside the upstream preprocess
output as `parts/{stem}.npz`.

Upstream preprocessing keeps only one summed face mask per view and throws
the individual parser classes away. Several things downstream need them back:
part-IoU (does the mesh's mouth land where the photo's mouth is?), zone
fitting (brows, eyes and lips anchor the zone layout), and the wrinkle pass
(the alar crease and nostril rim are grooves on every face, and only the
parser's `nose` class says where the nose ends).

So this pass re-runs facer's own public detector + parser on the 518×518
`mv_image/` frames upstream already produced — the same frames, the same
parser checkpoint, so the channels line up pixel for pixel with `mask/` and
`uv/` — and persists the eight channels below as float16.

Fail-open per view: a view without part channels is treated as "no targets"
by every consumer, never as an error.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# farl/celebm/448 class index → short name, in the parser's own channel order:
# brows, eyes, nose, inner mouth, lips. Consumers read channels BY NAME.
PART_CHANNELS: dict[int, str] = {
    6: "rb", 7: "lb", 8: "re", 9: "le", 10: "nose", 11: "imouth", 12: "llip", 13: "ulip",
}
# The celebm label order the indices above assume. Checked against the parser's
# own `label_names` when the facer build exposes them; a mismatch is logged
# loudly because every channel would then be silently mislabelled.
EXPECTED_CELEBM = ["background", "neck", "face", "cloth", "rr", "lr", "rb",
                   "lb", "re", "le", "nose", "imouth", "llip", "ulip", "hair",
                   "eyeg", "hat", "earr", "neckl"]


def write_part_channels(base: Path, device: str | None = None) -> dict[str, int]:
    """Parse every `base/mv_image/*.png` and write `base/parts/{stem}.npz`
    (`probs` float16 (8, 518, 518), `names`). Returns counts."""
    import cv2
    import facer
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = facer.face_detector("retinaface/mobilenet", device=dev)
    parser = facer.face_parser("farl/celebm/448", device=dev)

    out_dir = base / "parts"
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = sorted(PART_CHANNELS)
    names = np.array([PART_CHANNELS[i] for i in idx])
    written, failed, labels_checked = 0, 0, False

    for img_path in sorted((base / "mv_image").glob("*.png")):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            failed += 1
            continue
        # facer's documented input: uint8 RGB, NCHW.
        t = (torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1)
             .unsqueeze(0).to(torch.uint8).to(dev))
        try:
            with torch.inference_mode():
                faces = detector(t)
                faces = parser(t, faces)
            probs = faces["seg"]["logits"].softmax(dim=1)
            if not labels_checked:
                ln = faces.get("seg", {}).get("label_names")
                if ln is not None and list(ln) != EXPECTED_CELEBM:
                    logger.warning("celebm label order differs from the expected "
                                   "convention: %s", list(ln))
                labels_checked = True
            if probs.size(1) <= max(idx):
                raise ValueError(f"parser returned {probs.size(1)} classes")
            np.savez_compressed(
                out_dir / f"{img_path.stem}.npz",
                probs=probs[0, idx].detach().cpu().numpy().astype(np.float16),
                names=names)
            written += 1
        except Exception as e:  # noqa: BLE001 — per view, fail-open
            logger.warning("part channels skipped for %s: %r", img_path.name, e)
            failed += 1
    return {"written": written, "failed": failed}
