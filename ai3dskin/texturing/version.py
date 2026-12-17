# SPDX-License-Identifier: Apache-2.0
"""The texture bake generation — one number that every producer and every
consumer reads.

---- why this module exists --------------------------------------------------

Without a generation number, a fix to the texture stage only ever reaches
scans baked after it. Older scans keep serving their old artifacts, silently,
and the defect reappears the moment anyone opens one. Nothing can answer
"was this scan baked before or after that fix?", so nothing can be targeted
for a re-bake. Improving the bake without versioning it only moves the
defect into the past, where it waits.

---- the rule this module enforces -------------------------------------------

**Any change to how pixels are baked MUST bump `TEXTURE_PIPELINE_VERSION`.**

`tests/test_texture_pipeline_version.py` makes that mechanical rather than
remembered: it hashes every source file that contributes to a bake and
compares the digest against `TEXTURE_SOURCE_DIGEST` below. Edit any of them
without bumping and the suite fails with instructions. Bumping marks every
older bake stale (`texture_version < TEXTURE_PIPELINE_VERSION`), which is
what makes re-baking everything affected possible at all.

The version is also the output prefix (`texture/v1/…`), so a re-bake never
overwrites the generation currently being served.

---- when the digest may change without a bump --------------------------------

Two cases, and only these two:

* The current generation has **never produced an artifact** — nothing anywhere
  reports it, so no bake would be marked stale by a bump. Amending is then
  free; bumping instead invents an empty generation and marks every existing
  bake stale for a change it cannot observe, which trains people to ignore
  the staleness marker. The precondition is a fact, not a judgement call:
  look for `texture/v{TEXTURE_PIPELINE_VERSION}` in every output folder that
  has been kept or published. If it appears anywhere, bump.
* The change **provably moves no pixel** — e.g. scheduling work on a thread
  pool, or computing the same float ops once instead of twice — and that is
  verified by byte-comparing every artifact of a bake before and after (see
  `tests/test_view_atlas_parallel.py` for the serial-vs-parallel form).

Record the change in the changelog entry either way, so the entry describes
the code that is actually in the tree.
"""

from __future__ import annotations

# Bump this — and add a changelog line — for ANY change that alters baked
# pixels, the atlas set, or the manifest shape.
TEXTURE_PIPELINE_VERSION = 1

TEXTURE_PIPELINE_CHANGELOG: dict[int, str] = {
    1: "First public release: photo-projective texturing. Every channel "
       "present (`_thumb` files ignored) is projected onto the mesh through "
       "per-pose pinhole cameras fitted from the UV predictor's own "
       "correspondences (RANSAC seed, seeded focal+pose refinement, iterated "
       "trim, and a refusal of any non-physical camera), with UV-splat "
       "fusion and a closed-eye/mouth decal as the fail-open fallback. The "
       "viewer mesh gets a forehead extension. Output is a front-primary "
       "fused atlas plus per-pose view atlases (4096², with a 1024² preview "
       "tier) for EVERY mode present and for the four derived layers (spec, "
       "normal, brown_ours, red_ours), which come from one definition feeding "
       "both emitters. Uncovered texels get a clean coverage boundary: "
       "coverage-weighted atlas downsample, area-averaged mask downsample and "
       "a distance-ramped, deliberately desaturated no-data tone. A pose whose "
       "camera cannot be fitted, or that contributes no weight, is dropped "
       "and disclosed (`projective.camera_failed`, "
       "`projective.view_poses_dropped`) while the other poses keep their "
       "view atlases; only a failed FRONT pose ends the projective pass. "
       "`qc.coverage_pct` is the share of the MESH covered by photographs, "
       "with `qc.coverage_basis` naming the denominator. The rgb channel "
       "alone is re-lit at the front/side switch line by a low-frequency gain "
       "field (`photoproject.harmonize_side_to_front`, reported as "
       "`projective.rgb_seam_harmonize`); every other channel keeps the "
       "levels it was captured with.",
}

#: Every source file whose content can change baked pixels. The version test
#: hashes exactly this list (paths relative to the repository root) — add a
#: file here when it starts contributing to a bake, or the tripwire has a
#: blind spot.
TEXTURE_SOURCE_FILES: tuple[str, ...] = (
    "ai3dskin/texturing/chroma.py",
    "ai3dskin/texturing/encode.py",
    "ai3dskin/texturing/eyedecal.py",
    "ai3dskin/texturing/fill.py",
    "ai3dskin/texturing/flame_uv.py",
    "ai3dskin/texturing/forehead.py",
    "ai3dskin/texturing/glbout.py",
    "ai3dskin/texturing/material.py",
    "ai3dskin/texturing/channelmap.py",
    "ai3dskin/texturing/photoproject.py",
    "ai3dskin/texturing/scale.py",
    "ai3dskin/texturing/splat.py",
    "ai3dskin/texturing/zonefit.py",
    "ai3dskin/texturing/zones.py",
    "ai3dskin/recon/texture.py",
    "ai3dskin/recon/topology.py",
    "ai3dskin/eval/partiou.py",
)

#: SHA-256 over `TEXTURE_SOURCE_FILES` (paths + contents) as of the generation
#: above. `tests/test_texture_pipeline_version.py` recomputes this and fails
#: with the new value when it drifts — that failure IS the reminder to bump the
#: version and schedule a re-bake. Never "fix" the test by pasting the new
#: digest without bumping `TEXTURE_PIPELINE_VERSION` — unless the change falls
#: under one of the two documented exceptions above, which are facts to check,
#: not preferences.
TEXTURE_SOURCE_DIGEST = "51a7ef94f5e282b0cc988b8b797134e1c12e768a239644885e5b25846da584d7"


def texture_prefix(version: int | None = None) -> str:
    """Output prefix for a bake generation, e.g. ``texture/v1``.

    Always call this instead of writing ``texture/v1`` inline — a hardcoded
    prefix lets the artifacts and the number that describes them drift apart.
    """
    return f"texture/v{TEXTURE_PIPELINE_VERSION if version is None else version}"


def is_stale(scan_texture_version: int | None) -> bool:
    """True when a scan's artifacts predate the current bake generation.

    ``None`` (never textured, or textured before the field existed) counts as
    stale: the honest answer to "is this current?" is no.
    """
    return scan_texture_version is None or scan_texture_version < TEXTURE_PIPELINE_VERSION
