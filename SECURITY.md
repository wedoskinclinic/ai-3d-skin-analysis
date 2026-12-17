# Security and privacy

## Reporting a vulnerability

Please report security problems privately, not in a public issue:
e-mail **research@wedoclinic.com** (Wedo Research & Discovery Center).
Include the affected version or commit, the steps to reproduce and the impact.

Never include real photographs, meshes or analysis results of a person in a
report.

## Scope

This is a local, offline research tool: it opens no network port, except the
viewer's development server (`npm run demo`, bound to localhost), and it
makes network requests only when you download the upstream engine and weights
(`scripts/setup_upstream.sh`, `python -m ai3dskin.weights fetch`), from the
origins listed in `THIRD_PARTY_LICENSES.md`.

Things worth knowing:

- **Model checkpoints are pickles.** PyTorch `.pt`/`.ckpt` files can execute
  code when loaded. Fetch weights only from the listed origins; the fetcher
  checks a minimum file size, not a signature.
- **Inputs are untrusted files.** Images are decoded with OpenCV and Pillow,
  meshes with Open3D and trimesh; keep those libraries up to date.
- **Face data is sensitive personal data.** Outputs contain the photographs
  projected into textures. Store and delete them according to the consent you
  obtained and the law that applies to you.
