# SPDX-License-Identifier: Apache-2.0
"""Textured glb assembly (trimesh). One geometry, one UV set, one atlas per
layer — the viewer swaps textures on a shared mesh, so every layer's glb (or
the single glb whose texture the client swaps) must agree on conventions:

splat.py bakes atlas row = (1-v)·(S-1), i.e. v=1 at the top image row. That IS
the OpenGL convention trimesh expects for `TextureVisuals.uv`, and trimesh
performs the glTF v-flip itself on export — so UVs pass through untouched.
The round-trip test in test_texturing.py pins this (an asymmetric pattern must
land on the correct half of the face after export+reload).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def textured_glb(V: np.ndarray, F: np.ndarray, uv: np.ndarray,
                 atlas_u8_rgb: np.ndarray, out_path: Path) -> Path:
    """Write a glb with baseColor texture. `atlas_u8_rgb` is (S,S,3) uint8 RGB
    (row 0 = top). Returns out_path."""
    import trimesh
    from PIL import Image
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    img = Image.fromarray(atlas_u8_rgb, mode="RGB")
    mat = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.85)
    mesh = trimesh.Trimesh(vertices=np.asarray(V, np.float64),
                           faces=np.asarray(F, np.int64),
                           visual=TextureVisuals(uv=np.asarray(uv, np.float64), material=mat),
                           process=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
    return out_path
