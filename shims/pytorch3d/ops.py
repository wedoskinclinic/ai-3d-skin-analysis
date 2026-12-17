# SPDX-License-Identifier: Apache-2.0
"""knn_points stand-in. VGGTFace imports exactly ONE symbol from pytorch3d
(`from pytorch3d.ops import knn_points`), and pytorch3d has no prebuilt wheels
for every torch/CUDA pair — building it from source adds a compiler toolchain
and ~20 minutes to the image for one function.

This is an independent implementation of that function's contract, not a copy
of pytorch3d: squared L2 distances, ascending, `idx` into p2, optional
gathered neighbours. torch.cdist + topk. Installing the real pytorch3d instead
works just as well — scripts/setup_upstream.sh only installs this shim when
`import pytorch3d` fails. tests/test_pytorch3d_shim.py checks it against a
brute-force reference.
"""

from __future__ import annotations

from collections import namedtuple

import torch

_KNN = namedtuple("_KNN", ["dists", "idx", "knn"])


def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, version=-1,
               return_nn=False, return_sorted=True, norm=2):
    d = torch.cdist(p1, p2, p=2) ** 2
    k = min(K, p2.shape[1])
    dists, idx = d.topk(k, dim=-1, largest=False)
    knn = None
    if return_nn:
        knn = torch.gather(
            p2.unsqueeze(1).expand(-1, p1.shape[1], -1, -1), 2,
            idx.unsqueeze(-1).expand(-1, -1, -1, p2.shape[-1]),
        )
    return _KNN(dists=dists, idx=idx, knn=knn)
