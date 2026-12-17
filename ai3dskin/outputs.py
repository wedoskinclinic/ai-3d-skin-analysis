# SPDX-License-Identifier: Apache-2.0
"""Where run artifacts go. One seam so the stages never build output paths
themselves: every stage hands a local file plus a path RELATIVE to the run's
output directory, and gets back that relative path — which is exactly what the
summary, the viewer manifest and the analysis JSON record. Relative paths keep
an output folder self-contained: move it, zip it, serve it, and every
reference inside still resolves."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def put_file(local: Path, output_prefix: str | Path, rel_name: str, *,
             content_type: str = "application/octet-stream", scan_id: str = "-") -> str:
    """Copy `local` to `<output_prefix>/<rel_name>` and return `rel_name`.

    `content_type` and `scan_id` are accepted and ignored: callers written
    against an object-store backend pass them, and a local copy has no use for
    either."""
    del content_type, scan_id
    dest = Path(output_prefix) / rel_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(local).resolve() != dest.resolve():
        shutil.copyfile(local, dest)
    return rel_name


def put_json(payload: dict[str, Any], output_prefix: str | Path, rel_name: str,
             *, scan_id: str = "-") -> str:
    del scan_id
    dest = Path(output_prefix) / rel_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, default=str))
    return rel_name
