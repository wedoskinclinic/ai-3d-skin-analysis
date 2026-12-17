# SPDX-License-Identifier: Apache-2.0
"""The pytorch3d `knn_points` stand-in against a brute-force reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_OPS = Path(__file__).resolve().parents[1] / "shims" / "pytorch3d" / "ops.py"


def _ops():
    spec = importlib.util.spec_from_file_location("_shim_ops", _OPS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_knn_matches_brute_force():
    rng = np.random.default_rng(0)
    p1 = torch.from_numpy(rng.normal(size=(2, 50, 3)).astype(np.float32))
    p2 = torch.from_numpy(rng.normal(size=(2, 80, 3)).astype(np.float32))
    out = _ops().knn_points(p1, p2, K=4, return_nn=True)
    d = ((p1[:, :, None, :] - p2[:, None, :, :]) ** 2).sum(-1)
    ref_d, ref_i = d.sort(dim=-1)
    assert torch.equal(out.idx, ref_i[..., :4])
    assert torch.allclose(out.dists, ref_d[..., :4], atol=1e-4)
    gathered = torch.stack([p2[b, out.idx[b]] for b in range(2)])
    assert torch.allclose(out.knn, gathered)


def test_k_larger_than_reference_set_is_clamped():
    p1 = torch.zeros(1, 3, 3)
    p2 = torch.ones(1, 2, 3)
    out = _ops().knn_points(p1, p2, K=5)
    assert out.idx.shape == (1, 3, 2)
