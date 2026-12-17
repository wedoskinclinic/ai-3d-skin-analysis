# SPDX-License-Identifier: Apache-2.0
"""Per-pose ("view-dependent") atlases are baked for EVERY mode.

Why this file exists: a fused, front-primary atlas cannot match a side
photograph — measured at 0.58-0.60 SSIM on the sides against 0.977 for that
pose's OWN atlas. That gap is geometric, so it applies to every layer, not
just the natural photo: a device red/brown map projected front-primary is
exactly as smeared on the cheek as the RGB was. The bake used to emit
per-pose atlases for channel `rgb` only, so every other layer kept the smeared
look at an angle.

The contract pinned here:
  * one COLOUR atlas per (mode, pose);
  * one WEIGHT map and one view DIRECTION per POSE, shared by that pose's
    modes — `project_pose` derives its weight from cosang/visibility and
    never reads the photo, so per-mode weights would be identical bytes;
  * `full` still points at the natural layer, so a viewer built before
    per-mode atlases keeps working against a new scan unchanged.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai3dskin.recon.texture import (  # noqa: E402
    DERIVED_SLUGS,
    _derived_atlases,
    _pose_contributes,
    _view_atlas_plan,
    _view_atlas_slugs,
)
from ai3dskin.texturing import channelmap  # noqa: E402

ALL_MODES = sorted(channelmap.CHANNELS)


@pytest.fixture(autouse=True)
def _clear_env():
    prev = os.environ.pop("SKIN_VIEW_ATLAS_MODES", None)
    yield
    if prev is not None:
        os.environ["SKIN_VIEW_ATLAS_MODES"] = prev
    else:
        os.environ.pop("SKIN_VIEW_ATLAS_MODES", None)


def test_default_is_every_mode_present_not_just_rgb():
    """The default has to be "all of them" — the whole point is that this is
    automatic for every capture and every layer, with no per-scan setup."""
    slugs = _view_atlas_slugs(ALL_MODES)
    assert set(slugs) == {channelmap.CHANNELS[m][0] for m in ALL_MODES}
    # the layers a clinician actually switches between at an angle
    for expected in ("rgb", "cpl", "ppl", "uv", "red", "brown", "pigment"):
        assert expected in slugs


def test_only_modes_actually_exported_are_baked():
    """A partial multi-channel export must not ask for atlases it has no photo for."""
    slugs = _view_atlas_slugs([1, 5])
    assert slugs == [channelmap.CHANNELS[1][0], channelmap.CHANNELS[5][0]]


def test_env_can_trim_the_set_for_storage_or_bake_time():
    os.environ["SKIN_VIEW_ATLAS_MODES"] = "rgb,ppl"
    assert _view_atlas_slugs(ALL_MODES) == ["rgb", "ppl"]


def test_env_ignores_modes_that_were_not_exported():
    os.environ["SKIN_VIEW_ATLAS_MODES"] = "rgb,uv"
    assert _view_atlas_slugs([1]) == ["rgb"]


def test_blank_env_means_default_not_empty():
    """An empty env var is "unset", not "bake nothing" — a deploy that
    exports the variable blank must not silently disable the feature."""
    os.environ["SKIN_VIEW_ATLAS_MODES"] = "   "
    assert set(_view_atlas_slugs(ALL_MODES)) == {
        channelmap.CHANNELS[m][0] for m in ALL_MODES
    }


def test_unknown_mode_ids_are_ignored():
    assert _view_atlas_slugs([1, 999]) == ["rgb"]


# ---- no silent caps ---------------------------------------------------------


def test_trimming_reports_what_it_dropped():
    """A trimmed bake must be distinguishable from a broken one.

    Once the bake is published the two look identical from the viewer:
    the dropped layers fall back to the fused front-primary atlas and smear at
    an angle. `_view_atlas_plan` therefore returns what it took away, and the
    caller logs it and writes it into `projective.view_atlas_modes_dropped`.
    """
    os.environ["SKIN_VIEW_ATLAS_MODES"] = "rgb,ppl"
    kept, dropped = _view_atlas_plan([1, 2, 3, 8])   # rgb, cpl, ppl, uv
    assert set(kept) == {"rgb", "ppl"}
    assert set(dropped) == {"cpl", "uv"}, (
        "the layers the env var removed have to be nameable, or a deploy that "
        "sets SKIN_VIEW_ATLAS_MODES silently reintroduces the profile smear "
        "on exactly the layers it dropped"
    )


def test_the_default_drops_nothing():
    kept, dropped = _view_atlas_plan(ALL_MODES)
    assert dropped == []
    assert set(kept) == {channelmap.CHANNELS[m][0] for m in ALL_MODES}


# ---- derived layers: emitted fused AND per pose, from ONE definition --------


def _flat(value: int, size: int = 8) -> "object":
    import numpy as np

    return np.full((size, size, 3), value, dtype=np.uint8)


def test_derived_atlases_is_the_single_source_of_the_derived_set():
    """Every derived layer this returns is emitted twice — into the fused
    atlas set and once per pose. They used to be two hand-maintained copies of
    the same four lines, which is how a layer ends up view-capable in one place
    and front-projected in the other: correct head-on, smeared at an angle,
    indistinguishable from a rendering fault."""
    import numpy as np

    covered = np.ones((8, 8), dtype=bool)
    out = _derived_atlases({"ppl": _flat(140), "cpl": _flat(120)}, covered)
    assert set(out) == set(DERIVED_SLUGS)
    for slug, arr in out.items():
        assert arr.dtype == np.uint8, f"{slug} must be uint8 like every other atlas"
        assert arr.shape == (8, 8, 3), f"{slug} must be a 3-channel atlas"


def test_derived_atlases_degrade_by_missing_input_not_by_caller():
    """A partial export (no PPL) drops exactly the layers that need it."""
    import numpy as np

    covered = np.ones((8, 8), dtype=bool)
    assert set(_derived_atlases({"cpl": _flat(120)}, covered)) == {
        "brown_ours", "red_ours",
    }
    assert _derived_atlases({"ppl": _flat(140)}, covered) == {}


def test_both_emitters_go_through_the_one_definition():
    """Structural guard against re-inlining.

    The four primitives may be called from `_derived_atlases` and nowhere
    else. Re-inlining either copy is what the bug was; a passing bake would
    not catch it, because the fused copy alone still produces every layer —
    the loss only shows up as a smear at an angle, on a scan that has already
    been baked.
    """
    import re

    src = (Path(__file__).resolve().parents[1]
           / "ai3dskin" / "recon" / "texture.py").read_text()
    body_start = src.index("def _derived_atlases(")
    body_end = src.index("\ndef ", body_start + 1)
    body = src[body_start:body_end]
    for fn in ("specular_map", "detail_normal_map", "chromophore_maps", "apply_lut"):
        calls = len(re.findall(rf"\b{fn}\(", src))
        inside = len(re.findall(rf"\b{fn}\(", body))
        assert calls == inside, (
            f"{fn}() is called {calls - inside} time(s) outside _derived_atlases — "
            "route it through that function so the fused and per-pose atlas sets "
            "cannot carry different layers"
        )
    assert src.count("_derived_atlases(") == 3, (
        "expected exactly one definition and two call sites (fused + per-pose)"
    )


def test_every_baked_layer_has_a_per_pose_counterpart():
    """THE invariant, stated once: the fused atlas set and the per-pose atlas
    set carry the SAME layers.

    A layer in the fused set with no per-pose atlas is the recurrence: the
    viewer falls back to the front-primary atlas for it and only for it, so
    the complaint arrives naming one layer ("surface", then "subsurface", then
    "UV", then "texture") and looks like four separate rendering bugs.
    """
    fused = {channelmap.CHANNELS[m][0] for m in ALL_MODES} | set(DERIVED_SLUGS)
    per_pose = set(_view_atlas_slugs(ALL_MODES)) | set(DERIVED_SLUGS)
    assert fused == per_pose, (
        f"layers baked fused but not per pose: {sorted(fused - per_pose)}; "
        f"per pose but not fused: {sorted(per_pose - fused)}"
    )
    assert len(fused) == 13, (
        "9 device modes + 4 derived. Cross-checked against a real bake, "
        "whose view_atlases carry exactly 13 modes per pose — if "
        "this count moved, a layer was added and this file has NOT been asked "
        "whether it gets per-pose atlases too"
    )


# ---------------------------------------------------------------------------
# The 1024² preview tier
# ---------------------------------------------------------------------------
#
# The fused atlas is FRONT-PRIMARY, so until a pose's own atlas lands the
# viewer has nothing to show off-axis but a front photograph stretched over the
# side of the head. Measured in real use that state lasted ~7 s and was
# reported as "it renders wrong, then corrects itself". Load ordering in the viewer closed
# most of it; the rest is simply that three 4096² JPEGs are 1–2.6 MB each. The
# preview tier is the same pixels through the same UVs at ~1/16 the bytes, so
# the viewer binds it, renders a VIEW-CORRECT face, and upgrades the same
# texture object in place.
#
# Two properties have to hold, and neither is visible in a passing bake:
#   * the FULL artifact is unchanged — the tier adds bytes, it does not
#     re-encode anything (a quality/colour-order drift here silently re-bakes
#     every layer while claiming "no pixel change");
#   * the tier is OPTIONAL everywhere — an encode failure, or any scan baked
#     without the tier, must still ship and still load.


def _texture_a_src() -> str:
    return (Path(__file__).resolve().parents[1]
            / "ai3dskin" / "recon" / "texture.py").read_text()


def test_preview_tier_is_written_through_one_definition():
    """`_put_atlas` is the only writer of a per-pose artifact.

    Same reasoning as `_derived_atlases` above: two hand-kept copies of "write
    the jpg, copy it out, write the preview" is how one pose's atlases end up
    with a tier and another's without, which the viewer reads as "this layer
    just loads slower" rather than as a missing artifact.
    """
    import re

    src = _texture_a_src()
    body_start = src.index("def _put_atlas(")
    body_end = src.index("\n\n\n#: Layers DERIVED", body_start)
    body = src[body_start:body_end]
    # No artifact write inside the per-pose emission block may bypass it. Scoped
    # to that block on purpose: the fused set has its own writer
    # (`encode.write_atlas`, which already emits a preview) and `coverage.png`
    # is a disclosure, not a texture the viewer samples.
    section = src[src.index("            for pose in pose_uv:")
                  :src.index('            projective["view_atlases"] = sorted')]
    stray = re.findall(r"cv2\.imwrite\(", section)
    assert not stray, (
        f"{len(stray)} cv2.imwrite call(s) in the per-pose block bypass _put_atlas "
        "— route them through it so every per-pose artifact gets a preview tier"
    )
    assert body.count("outputs.put_file(") == 2, (
        "_put_atlas writes out exactly the full artifact and its preview"
    )


def test_full_artifact_encoding_is_unchanged_by_the_tier():
    """The preview tier claims "no pixel change". Pin the encode that backs it."""
    src = _texture_a_src()
    # Colour: BGR flip + quality 92, exactly as the pre-tier writes did.
    assert "img = u8 if gray else u8[:, :, ::-1]" in src
    assert "cv2.imwrite(str(full), img, [cv2.IMWRITE_JPEG_QUALITY, quality])" in src
    assert "quality: int = 92" in src
    # The weight map keeps its own quality-90, single-channel encode.
    assert "output_prefix, quality=90, gray=True)" in src


def test_preview_failure_still_ships_the_full_artifact():
    """The tier is a courtesy. A failed preview encode must return `None` for
    it and leave the caller with a usable full-resolution URI — never raise
    into a bake that has already produced every pixel it needs."""
    src = _texture_a_src()
    body = src[src.index("def _put_atlas("):src.index("\n\n\n#: Layers DERIVED")]
    assert "full_uri = outputs.put_file(" in body
    assert body.index("full_uri = outputs.put_file(") < body.index("try:"), (
        "the full artifact must be written out BEFORE the preview is attempted, or "
        "a preview failure takes the artifact with it"
    )
    assert "prev_uri = None" in body
    assert "return full_uri, prev_uri" in body


def test_preview_keys_are_omitted_rather_than_null():
    """A pose whose previews all failed must carry NO `modes_preview` key.

    `tieredUrl` on the viewer treats a missing small tier as "load the full
    artifact directly", which is exactly right; a present-but-empty map would
    read as a tier that exists and serves nothing.
    """
    src = _texture_a_src()
    for key in ("modes_preview", "weight_preview"):
        assert f'**({{"{key}": ' in src, f"{key} must be conditionally spread"
    assert '"modes": per_mode,' in src, "the full-resolution keys stay unconditional"
    assert '"weight": wsm_written,' in src


# ── a pose that saw nothing must not be published ───────────────────────────
#
# A real scan shipped a manifest whose pose 1 carried a 4096² weight map
# that was 0.0% non-zero (both healthy poses: 22-28%; every pose of a healthy
# reference scan: 22-28%). Nothing rejected it. The pose was published with a
# real weight URL, so the viewer counted it as a contributing slot, and the
# per-pose derived block threw on the empty mask into a bare `except` — so
# that pose alone carried 9 of 13 modes. Because `viewCoverageOf` marks a slug
# view-capable only when EVERY pose serves it, the four derived layers were
# demoted to front-projected for the whole scan: correct head-on, smeared at a
# profile. That is the recurring "side view is broken" report.

def test_a_pose_with_an_empty_weight_field_does_not_contribute():
    """The predicate that drops a dead pose. All-zero is the measured shape of
    the failure — a camera fit that put every texel out of frame."""
    import numpy as np

    assert _pose_contributes(np.zeros((8, 8), np.float32)) is False
    assert _pose_contributes(None) is False


def test_a_pose_with_any_weight_still_contributes():
    """The guard must not swallow a WEAK pose. A grazing angle legitimately
    yields a small weight over few texels, and that pose still carries the
    only photograph of the surface it did see."""
    import numpy as np

    w = np.zeros((8, 8), np.float32)
    w[0, 0] = 1e-6
    assert _pose_contributes(w) is True
    assert _pose_contributes(np.full((8, 8), 0.5, np.float32)) is True


def test_a_nan_weight_field_does_not_contribute():
    """NaN cannot be thresholded and every consumer divides by the max."""
    import numpy as np

    assert _pose_contributes(np.full((8, 8), np.nan, np.float32)) is False
