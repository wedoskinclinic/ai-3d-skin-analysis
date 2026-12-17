# Changelog

Two version numbers travel inside every output, so results made by different
code are never compared as if they were the same measurement:
`TEXTURE_PIPELINE_VERSION` (`ai3dskin/texturing/version.py`, anything that
changes baked pixels) and `ANALYSIS_VERSION` (`ai3dskin/analysis/severity.py`,
anything that changes analysis numbers). The package version is in
`ai3dskin/__init__.py`.

## Unreleased

- `CITATION.cff`: ORCID iD of Phong Nguyễn Trần, so archived releases are linked
  to his ORCID record.
- README: the DOI badge shows the concept DOI (all versions), the one to cite.

## 0.1.1 — 2026-12-17

Package 0.1.1; texture pipeline and analysis versions unchanged (1, 1).

- `dry-run`: `staged_export` now lists every channel file the texture stage
  will read. For a numbered export with one folder per angle it used to be
  empty, because only top-level files were listed.
- README: a screen recording of the analysis layers; the CPU `dry-run` command
  runs as the calling user so its output is not owned by root; notes on what
  `dry_run.json` reports in the CPU image.
- Viewer demo page: no favicon request, so a first run shows a clean console.
- Source archives (GitHub downloads, Zenodo) leave out the face photographs
  and the recording in `docs/images/` (`.gitattributes`); the diagrams stay.
- `CITATION.cff`: abstract, the Zenodo concept DOI, and BS CKI Trần Quỳnh Trang
  (Dr. Tracy Tran) as an author. README: DOI badge and how to cite.

The first GitHub release and Zenodo record, tagged `v0.1.0`
(10.5281/zenodo.25332466), were made from this version's code (commit
`9b50d47`), before the DOI and the added author.

## 0.1.0 — 2026-12-17, first release

- Package 0.1.0, texture pipeline 1, analysis 1.
- Reconstruction by the published VGGTFace / Pixel3DMM at pinned commits,
  run unmodified.
- Device-agnostic input: channel schema, `capture.json` manifest,
  folder-per-channel and numbered layouts.
- Photo-projective texturing with per-view atlases; the rgb channel is
  re-lit at the front/side switch line so the blend leaves no visible seam;
  other channels keep their captured levels.
- Red areas are detected once over the whole covered face and attributed to
  zones by majority area; zone borders never cut a region.
- Nine skin concerns with provisional severity bands, measurements, scan
  comparison, part-IoU and clay-render QC, standalone three.js viewer.
