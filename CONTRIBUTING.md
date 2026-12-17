# Contributing

Thank you for helping. Issues and pull requests are welcome for bugs,
documentation, tests, new input-device adapters and analysis methods.

## Ground rules

- **No real people's data — ever.** Do not attach photographs, meshes,
  textures, analysis outputs or screenshots of a real person to an issue, a
  pull request, a test or a commit, even your own face, even cropped. Tests
  use synthetic data only (`tests/fixtures/synthetic_mesh.py`, generated
  images). If a bug only shows on a real capture, describe it in words and
  numbers (`quality_report.json` fields, stage errors).
- **No third-party weights or assets in the repository.** The upstream
  engine, its weights and its template assets are fetched from their origins
  by `scripts/setup_upstream.sh`; several are non-commercial or
  non-redistributable. Do not vendor or patch upstream code here.
- **Do not overstate.** Wording in code comments, payload text and docs must
  not claim clinical validity. New numbers in docs need a source (a module
  comment that says how it was measured, or a citation).
- Missing input is reported as missing, never as zero or as a good score.

## Development

```bash
docker build -f Dockerfile.cpu -t ai-3d-skin-analysis:cpu .
docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 ai-3d-skin-analysis:cpu
```

or locally (no GPU needed):

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -c constraints.txt -e ".[dev]"
pytest tests -n auto
```

Viewer:

```bash
cd viewer && npm ci && npm run typecheck && npm test && npm run build
```

## Pull requests

- One topic per pull request; include tests for behaviour changes.
- If you change a file listed in `ai3dskin/texturing/version.py`
  (`TEXTURE_SOURCE_FILES`), bump `TEXTURE_PIPELINE_VERSION`, add a changelog
  line and update `TEXTURE_SOURCE_DIGEST`; `tests/test_texture_pipeline_version.py`
  tells you the new digest.
- New files carry `# SPDX-License-Identifier: Apache-2.0`.
- By submitting a contribution you agree that it is licensed under the
  Apache License 2.0 (section 5 of the license).
