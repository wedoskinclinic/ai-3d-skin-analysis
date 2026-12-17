# SPDX-License-Identifier: Apache-2.0
"""Command line: `ai3dskin <command>` (or `python -m ai3dskin <command>`).

    run       capture folder → mesh, textured layers, analysis, quality report
    dry-run   stage the input and check the install; runs no model
    compare   two meshes of the same person → registered difference
    distance  a result mesh vs a reference surface of the same session
    doctor    what is installed, what is missing
    licenses  the third-party models this pipeline downloads, and their terms

Exit codes: 0 success, 1 failed run, 2 usage error or a rejected comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ai3dskin import PROJECT_NAME, __version__

RESEARCH_NOTICE = (
    "Research software — not a medical device, not for diagnosis. The full "
    "pipeline depends on VGGT-1B weights and Pixel3DMM code and weights "
    "(CC-BY-NC-4.0): running it is limited to non-commercial research. "
    "See THIRD_PARTY_LICENSES.md."
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai3dskin", description=f"{PROJECT_NAME} {__version__}")
    p.add_argument("--version", action="version", version=f"{PROJECT_NAME} {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="full pipeline on one capture folder")
    r.add_argument("capture", type=Path, help="capture folder (see docs/USAGE.md)")
    r.add_argument("--out", type=Path, required=True, help="output folder")
    r.add_argument("--layout", choices=["auto", "generic", "numbered", "manifest"], default="auto")
    r.add_argument("--recon-dir", type=Path, default=None,
                   help="reuse an existing upstream output folder instead of "
                        "reconstructing (no GPU needed for the rest)")
    r.add_argument("--no-texture", action="store_true")
    r.add_argument("--no-analysis", action="store_true")
    r.add_argument("--no-eval", action="store_true")
    r.add_argument("--keep-work", action="store_true",
                   help="keep intermediate files under <out>/_work")

    d = sub.add_parser("dry-run", help="stage input + check install, no models")
    d.add_argument("capture", type=Path)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--layout", choices=["auto", "generic", "numbered", "manifest"], default="auto")

    c = sub.add_parser("compare", help="registered difference of two meshes")
    c.add_argument("base", type=Path, help="earlier scan (PLY/GLB/OBJ)")
    c.add_argument("target", type=Path, help="later scan, same person and device")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--metric", action="store_true",
                   help="both meshes are in millimetres (enables volume in ml)")

    g = sub.add_parser("distance", help="result mesh vs reference surface")
    g.add_argument("--mesh", required=True)
    g.add_argument("--reference", required=True)
    g.add_argument("--mm-per-unit", type=float, default=None)
    g.add_argument("--out", default=None)

    sub.add_parser("doctor", help="check the upstream install")
    sub.add_parser("licenses", help="print third-party model licenses")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.command == "run":
        print(RESEARCH_NOTICE, file=sys.stderr)
        from ai3dskin import pipeline

        summary = pipeline.run(args.capture, args.out, layout=args.layout,
                               recon_dir=args.recon_dir,
                               texture=not args.no_texture,
                               analysis=not args.no_analysis,
                               evaluate=not args.no_eval, keep_work=args.keep_work)
        print(f"ok={summary.get('ok')} elapsed={summary.get('elapsed_s')}s "
              f"out={args.out}")
        if not summary.get("ok"):
            print(f"error: {summary.get('error')}", file=sys.stderr)
            return 1
        return 0

    if args.command == "dry-run":
        from ai3dskin import pipeline

        plan = pipeline.dry_run(args.capture, args.out, layout=args.layout)
        print(json.dumps(plan, indent=2))
        return 0 if plan["enough_views"] else 1

    if args.command == "compare":
        from ai3dskin.compare_cli import run_compare

        res = run_compare(args.base, args.target, args.out, metric=args.metric)
        print(json.dumps({k: res.get(k) for k in ("ok", "error", "volume", "sdf_stats")
                          if k in res}, indent=2, default=str))
        return 0 if res.get("ok") else 2

    if args.command == "distance":
        from ai3dskin.eval import gtdist

        return gtdist.main(["--mesh", args.mesh, "--reference", args.reference,
                            *(["--mm-per-unit", str(args.mm_per_unit)]
                              if args.mm_per_unit else []),
                            *(["--out", args.out] if args.out else [])])

    if args.command == "doctor":
        from ai3dskin import upstream

        problems = upstream.check_installed()
        print(f"upstream dir: {upstream.vggtface_dir()}")
        print("\n".join(problems) if problems else "upstream engine: ready")
        return 1 if problems else 0

    if args.command == "licenses":
        from ai3dskin.weights import print_licenses

        print_licenses()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
