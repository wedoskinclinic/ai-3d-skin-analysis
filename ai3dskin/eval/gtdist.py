# SPDX-License-Identifier: Apache-2.0
"""Regional distance to a reference surface: the VGGTFace mesh scored in mm
against an independent scan of the same capture session (a depth-sensor or
structured-light mesh), region by region. A Realy-style benchmark you can run
on your own data — public benchmarks only hold their own subjects.

    python -m ai3dskin.eval.gtdist --mesh out/mesh/result.ply --reference ref.ply

Method: harmonize units to mm (extent heuristic) → FPFH RANSAC global
registration → scaled ICP refine (a fixture-derived scale carries a few
percent of error; the recovered scale is reported, never hidden) → unsigned
point-to-surface distance of the mesh vertices against the reference surface,
reported per part-table region (lips, eyes, rest of face).

The same-subject question IS the metric: a pair that will not register above
the fitness gate is reported invalid — never silently scored."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

VOXEL_MM = 2.5
FITNESS_GATE = 0.35
COVER_MM = 10.0          # distances beyond this = "no GT surface here"


def to_mm(V: np.ndarray) -> tuple[np.ndarray, float]:
    """Heuristic unit harmonization: a head is ~0.1–0.3 m / 100–300 mm."""
    ext = float(max(V.max(0) - V.min(0)))
    if ext < 1.0:
        return V * 1000.0, 1000.0
    if ext < 30.0:                     # decimeters/odd units — refuse to guess
        raise ValueError(f"ambiguous mesh units (extent {ext:.2f})")
    return V, 1.0


def register(src: np.ndarray, src_f: np.ndarray, tgt: np.ndarray,
             tgt_f: np.ndarray) -> dict[str, Any]:
    """FPFH RANSAC + scaled ICP. Returns transform, fitness, rmse, scale."""
    import open3d as o3d

    def pcd(V, F):
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                      o3d.utility.Vector3iVector(F))
        p = m.sample_points_uniformly(20000)
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=VOXEL_MM * 4, max_nn=30))
        return p

    ps, pt = pcd(src, src_f), pcd(tgt, tgt_f)
    ds, dt = ps.voxel_down_sample(VOXEL_MM), pt.voxel_down_sample(VOXEL_MM)
    reg = o3d.pipelines.registration
    fs = reg.compute_fpfh_feature(ds, o3d.geometry.KDTreeSearchParamHybrid(
        radius=VOXEL_MM * 5, max_nn=100))
    ft = reg.compute_fpfh_feature(dt, o3d.geometry.KDTreeSearchParamHybrid(
        radius=VOXEL_MM * 5, max_nn=100))
    coarse = reg.registration_ransac_based_on_feature_matching(
        ds, dt, fs, ft, True, VOXEL_MM * 3,
        reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
         reg.CorrespondenceCheckerBasedOnDistance(VOXEL_MM * 3)],
        reg.RANSACConvergenceCriteria(200000, 0.9999))
    fine = reg.registration_icp(
        ps, pt, VOXEL_MM * 2, coarse.transformation,
        reg.TransformationEstimationPointToPoint(True))   # with_scaling
    T = np.asarray(fine.transformation)
    scale = float(np.linalg.norm(T[:3, 0]))
    return {"T": T, "fitness": float(fine.fitness),
            "rmse_mm": float(fine.inlier_rmse), "icp_scale": round(scale, 4)}


def region_distances(V_mm: np.ndarray, T: np.ndarray, tgt: np.ndarray,
                     tgt_f: np.ndarray, regions: dict[str, np.ndarray]
                     ) -> dict[str, Any]:
    import open3d as o3d

    Vh = np.c_[V_mm, np.ones(len(V_mm))] @ T.T
    Vt = Vh[:, :3]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tgt),
                                  o3d.utility.Vector3iVector(tgt_f))))
    d = scene.compute_distance(
        o3d.core.Tensor(Vt.astype(np.float32))).numpy()

    def stats(ids: np.ndarray) -> dict[str, Any]:
        dd = d[ids]
        cov = dd < COVER_MM
        if cov.sum() == 0:
            return {"mean_mm": None, "p95_mm": None, "coverage": 0.0}
        return {"mean_mm": round(float(dd[cov].mean()), 3),
                "p95_mm": round(float(np.percentile(dd[cov], 95)), 3),
                "coverage": round(float(cov.mean()), 3)}

    out = {name: stats(ids) for name, ids in regions.items()}
    all_ids = np.arange(len(V_mm))
    rest = np.setdiff1d(all_ids, np.concatenate(list(regions.values())))
    out["rest_of_face"] = stats(rest)
    out["whole"] = stats(all_ids)
    return out


def evaluate_files(mesh_ply: Path, reference_mesh: Path, assets_dir: Path, *,
                   mm_per_unit: float | None = None) -> dict[str, Any]:
    """Score a VGGTFace result mesh against an independent reference surface
    of the SAME capture session (a structured-light or depth-sensor scan).

    `mm_per_unit` is the reconstruction's metric factor when one is known
    (the scale block of a run); without it the source is pre-scaled by the
    bounding-box ratio only to reach ICP's convergence basin, refined by the
    scaled ICP, and the recovered scale is reported — never hidden."""
    import open3d as o3d
    import trimesh

    from ai3dskin.recon import part_tables

    sm = o3d.io.read_triangle_mesh(str(mesh_ply))
    V = np.asarray(sm.vertices)
    F = np.asarray(sm.triangles).astype(np.int64)
    scale_source = "fixture" if mm_per_unit else "registration"
    if mm_per_unit:
        V, src_unit = to_mm(V * float(mm_per_unit))
    else:
        src_unit = None

    tm = trimesh.load(str(reference_mesh), force="mesh")
    Vt = np.asarray(tm.vertices, float)
    Ft = np.asarray(tm.faces, np.int64)
    Vt, tgt_unit = to_mm(Vt)

    if src_unit is None:
        diag = lambda X: float(np.linalg.norm(X.max(0) - X.min(0)))  # noqa: E731
        src_unit = diag(Vt) / max(diag(V), 1e-9)
        V = V * src_unit

    regs = register(V, F, Vt, Ft)
    row: dict[str, Any] = {
        "mesh": str(mesh_ply), "reference": str(reference_mesh),
        "fitness": round(regs["fitness"], 3),
        "rmse_mm": round(regs["rmse_mm"], 3),
        "icp_scale": regs["icp_scale"],
        "scale_source": scale_source,
        "units": {"mesh_to_mm": round(float(src_unit) * float(mm_per_unit or 1.0), 6),
                  "reference_to_mm": tgt_unit},
        "valid": regs["fitness"] >= FITNESS_GATE,
    }
    if not row["valid"]:
        row["note"] = ("registration failed the fitness gate — different "
                       "subject, wrong pair, or units; distances not scored")
        return row

    regions = part_tables.build(assets_dir, F)
    row["regions"] = region_distances(V, regs["T"], Vt, Ft, regions)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ai3dskin.eval.gtdist")
    ap.add_argument("--mesh", required=True, help="VGGTFace result.ply")
    ap.add_argument("--reference", required=True,
                    help="reference surface of the same session (PLY/GLB/OBJ)")
    ap.add_argument("--mm-per-unit", type=float, default=None,
                    help="metric factor of --mesh, if known")
    ap.add_argument("--assets", default=None,
                    help="VGGTFace assets dir (default: the upstream checkout)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ai3dskin.upstream import assets_dir

    assets = Path(args.assets) if args.assets else assets_dir()
    row = evaluate_files(Path(args.mesh), Path(args.reference), assets,
                         mm_per_unit=args.mm_per_unit)
    print(json.dumps(row, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(row, indent=1))
    return 0 if row.get("valid") else 2


if __name__ == "__main__":
    sys.exit(main())
