# SPDX-License-Identifier: Apache-2.0
"""The bake-generation tripwire.

Without a generation number, improvements to the texture stage apply
silently to new scans only: `texture_set["version"]` stays the same, no
consumer can tell an old bake from a new one, no re-bake can be targeted,
and opening any older scan brings a long-fixed defect straight back.

The rule these tests enforce: **you cannot change how pixels are baked
without bumping the generation number.** Bumping is what marks older scans
stale and makes "fix it for every scan" a mechanical re-bake instead of a
memory exercise.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from ai3dskin.texturing.version import (
    TEXTURE_PIPELINE_CHANGELOG,
    TEXTURE_PIPELINE_VERSION,
    TEXTURE_SOURCE_DIGEST,
    TEXTURE_SOURCE_FILES,
    is_stale,
    texture_prefix,
)

ROOT = Path(__file__).resolve().parents[1]


def _digest() -> str:
    h = hashlib.sha256()
    for rel in TEXTURE_SOURCE_FILES:
        p = ROOT / rel
        # Path AND content: moving a bake step to a new file changes the bake.
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def test_every_declared_source_file_exists():
    """A renamed/deleted source silently shrinks the tripwire's coverage."""
    missing = [rel for rel in TEXTURE_SOURCE_FILES if not (ROOT / rel).is_file()]
    assert not missing, (
        f"TEXTURE_SOURCE_FILES lists files that no longer exist: {missing}. "
        "Update the list in texturing/version.py — a stale entry means the "
        "tripwire is no longer hashing the code that bakes pixels."
    )


def test_bake_sources_unchanged_since_the_recorded_generation():
    """THE tripwire. Change a bake source → bump the generation.

    If this fails you have edited code that changes baked output. That is
    fine and expected; what is not fine is shipping it under the previous
    generation number, because every already-baked scan would keep serving
    the old pixels with nothing marking them stale.
    """
    actual = _digest()
    assert actual == TEXTURE_SOURCE_DIGEST, (
        "\n\nThe texture bake sources changed but the generation number did not.\n\n"
        f"  recorded digest (v{TEXTURE_PIPELINE_VERSION}): {TEXTURE_SOURCE_DIGEST}\n"
        f"  actual digest:                    {actual}\n\n"
        "First answer one question — has generation "
        f"v{TEXTURE_PIPELINE_VERSION} ever written an artifact?\n\n"
        f"  Look for `texture/v{TEXTURE_PIPELINE_VERSION}` in every output folder\n"
        "  you (or anyone using this release) keeps or has published.\n\n"
        f"IF `texture/v{TEXTURE_PIPELINE_VERSION}` APPEARS (the generation shipped) — "
        "in texturing/version.py:\n"
        f"  1. TEXTURE_PIPELINE_VERSION = {TEXTURE_PIPELINE_VERSION + 1}\n"
        "  2. add a TEXTURE_PIPELINE_CHANGELOG entry saying what changed visually\n"
        f"  3. TEXTURE_SOURCE_DIGEST = \"{actual}\"\n"
        "  Then re-bake: every scan with texture_version < the new number is\n"
        "  serving the old pixels until it is re-textured.\n\n"
        "IF IT DOES NOT (the generation has baked nothing yet) — amend in place:\n"
        f"  1. keep TEXTURE_PIPELINE_VERSION = {TEXTURE_PIPELINE_VERSION}\n"
        f"  2. extend the v{TEXTURE_PIPELINE_VERSION} changelog entry with this change\n"
        f"  3. TEXTURE_SOURCE_DIGEST = \"{actual}\"\n"
        "  Bumping here would invent an empty generation and mark every scan\n"
        "  stale for a change none of them can observe.\n"
    )


def test_changelog_documents_every_generation():
    for v in range(1, TEXTURE_PIPELINE_VERSION + 1):
        assert v in TEXTURE_PIPELINE_CHANGELOG, (
            f"generation {v} has no changelog entry — a version number nobody "
            "can interpret is no better than no version number"
        )
    assert not [v for v in TEXTURE_PIPELINE_CHANGELOG if v > TEXTURE_PIPELINE_VERSION], (
        "changelog documents a generation ahead of TEXTURE_PIPELINE_VERSION"
    )


def test_prefix_tracks_the_version():
    assert texture_prefix() == f"texture/v{TEXTURE_PIPELINE_VERSION}"
    assert texture_prefix(1) == "texture/v1"


def test_no_producer_hardcodes_a_bake_prefix():
    """A literal `texture/v1` is exactly how a v2-shaped bake shipped as v1.

    The prefix and the reported version must come from one constant, or the
    artifacts and the number that describes them drift apart.
    """
    offenders = []
    for rel in ("ai3dskin/recon/texture.py",):
        text = (ROOT / rel).read_text()
        for m in re.finditer(r"texture/v\d+", text):
            line = text[: m.start()].count("\n") + 1
            offenders.append(f"{rel}:{line} → {m.group(0)}")
    assert not offenders, (
        "hardcoded bake prefix in a producer; use texture_prefix() instead:\n  "
        + "\n  ".join(offenders)
    )


def test_producers_report_the_shared_version_constant():
    """The producer must stamp the generation, not a literal."""
    for rel in ("ai3dskin/recon/texture.py",):
        text = (ROOT / rel).read_text()
        assert "TEXTURE_PIPELINE_VERSION" in text, (
            f"{rel} does not import/stamp TEXTURE_PIPELINE_VERSION"
        )
        assert not re.search(r'"version":\s*\d+', text), (
            f"{rel} stamps a literal texture_set version — use "
            "TEXTURE_PIPELINE_VERSION so the number cannot drift from the code"
        )


@pytest.mark.parametrize(
    "scan_version,expected",
    [
        (None, True),                              # never textured
        (0, True),                                 # before any released generation
        (TEXTURE_PIPELINE_VERSION - 1, True),
        (TEXTURE_PIPELINE_VERSION, False),
        (TEXTURE_PIPELINE_VERSION + 1, False),     # newer than us: not stale
    ],
)
def test_is_stale(scan_version, expected):
    assert is_stale(scan_version) is expected


def test_view_atlases_default_to_every_mode_present():
    """The cover-up must extend to every layer automatically.

    View-dependent texturing is what paints real photo over an uncovered
    region. When it covered RGB only, the natural layer looked clean while
    the surface / subsurface / UV layers showed the no-data patch at the same angle — read
    as a rendering fault. The default must stay "every mode in the export",
    so a newly added layer is covered without anyone remembering to wire it.
    """
    from ai3dskin.recon.texture import _view_atlas_slugs

    modes_present = [1, 2, 3, 8]  # rgb, cpl, ppl, uv
    slugs = _view_atlas_slugs(modes_present)
    assert set(slugs) == {"rgb", "cpl", "ppl", "uv"}, (
        f"view atlases default to {slugs} — every mode present must get one, "
        "or that layer falls back to the fused front-primary atlas and its "
        "uncovered region shows through on profile views"
    )


def test_view_atlas_mode_trim_is_opt_in_only(monkeypatch):
    """`SKIN_VIEW_ATLAS_MODES` may narrow the set, never silently."""
    from ai3dskin.recon import texture as texture_a

    monkeypatch.setenv("SKIN_VIEW_ATLAS_MODES", "rgb,ppl")
    assert set(texture_a._view_atlas_slugs([1, 2, 3, 8])) == {"rgb", "ppl"}

    monkeypatch.setenv("SKIN_VIEW_ATLAS_MODES", "")
    assert set(texture_a._view_atlas_slugs([1, 2, 3, 8])) == {"rgb", "cpl", "ppl", "uv"}
