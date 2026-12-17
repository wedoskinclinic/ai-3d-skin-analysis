#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================
# Fetch the reconstruction engine EXACTLY as its authors publish it.
# ==============================================================================
#
# This repository contains no VGGTFace or Pixel3DMM code and no model weights.
# This script clones both at the commits pinned in ai3dskin/upstream.py, installs
# them following their own READMEs, and downloads the weights from their
# origins, printing each license first. Nothing it fetches is modified.
#
#   VGGTFace   https://github.com/grignarder/vggtface        MIT
#   Pixel3DMM  https://github.com/SimonGiebenhain/pixel3dmm  CC-BY-NC-4.0 (code AND weights)
#   VGGT-1B    https://huggingface.co/facebook/VGGT-1B       CC-BY-NC-4.0 (weights)
#   facer      https://github.com/FacePerceiver/facer        MIT (code; see THIRD_PARTY_LICENSES.md for its checkpoints)
#
# Usage (inside the GPU image this runs at build time; by hand it needs git,
# pip, ~10 GB of disk and network access):
#   AI3DSKIN_UPSTREAM_DIR=./third_party scripts/setup_upstream.sh
#   AI3DSKIN_SKIP_WEIGHTS=1 scripts/setup_upstream.sh    # code only
#
# By running it you accept the upstream licenses it prints. The non-commercial
# terms of VGGT-1B and Pixel3DMM limit the whole pipeline to non-commercial
# research.
# ==============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${AI3DSKIN_UPSTREAM_DIR:-$HERE/third_party}"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

# One source of truth for the pins: read them from ai3dskin/upstream.py.
pin() { sed -n "s/^$1 = \"\(.*\)\"$/\1/p" "$HERE/ai3dskin/upstream.py"; }
VGGTFACE_REPO="$(pin VGGTFACE_REPO)";   VGGTFACE_SHA="$(pin VGGTFACE_SHA)"
PIXEL3DMM_REPO="$(pin PIXEL3DMM_REPO)"; PIXEL3DMM_SHA="$(pin PIXEL3DMM_SHA)"
FACER_REPO="$(pin FACER_REPO)";         FACER_SHA="$(pin FACER_SHA)"
for v in VGGTFACE_SHA PIXEL3DMM_SHA FACER_SHA; do
  [[ -n "${!v}" ]] || { echo "could not read $v from ai3dskin/upstream.py" >&2; exit 1; }
done

# Clone at an exact commit and refuse anything else: a force-push upstream
# must fail here, not silently change the geometry.
fetch_pinned() {
  local repo="$1" sha="$2" dir="$3"
  if [[ -d "$dir/.git" ]]; then
    git -C "$dir" fetch -q origin "$sha" 2>/dev/null || true
  else
    git init -q "$dir"
    git -C "$dir" remote add origin "$repo"
    git -C "$dir" fetch -q --depth 1 origin "$sha"
  fi
  git -C "$dir" -c advice.detachedHead=false checkout -q "$sha"
  local got; got="$(git -C "$dir" rev-parse HEAD)"
  [[ "$got" == "$sha" ]] || { echo "$dir is at $got, expected $sha" >&2; exit 1; }
  if [[ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
    echo "$dir has local modifications — this release runs upstream unmodified" >&2
    exit 1
  fi
  echo "  $(basename "$dir") @ $sha"
}

echo "== upstream code (pinned) -> $DEST"
fetch_pinned "$VGGTFACE_REPO.git"  "$VGGTFACE_SHA"  "$DEST/vggtface"
fetch_pinned "$PIXEL3DMM_REPO.git" "$PIXEL3DMM_SHA" "$DEST/pixel3dmm"
fetch_pinned "$FACER_REPO.git"     "$FACER_SHA"     "$DEST/facer"

echo "== installing Pixel3DMM (its own package, no dependency resolution)"
pip install --no-cache-dir --no-deps -e "$DEST/pixel3dmm"

# Pixel3DMM's install_preprocessing_pipeline.sh installs facer by copying two
# files from its own replacement_code/ over facer's (farl.py, transform.py);
# VGGTFace's preprocess.py calls the parser with the keyword those files add.
# We do what that installer does, with Pixel3DMM's own files, in a COPY of the
# facer checkout so the pinned clone above stays pristine and verifiable.
echo "== installing facer the way Pixel3DMM's installer does"
RC="$DEST/pixel3dmm/src/pixel3dmm/preprocessing/replacement_code"
rm -rf "$DEST/facer-pixel3dmm"
cp -r "$DEST/facer" "$DEST/facer-pixel3dmm"
rm -rf "$DEST/facer-pixel3dmm/.git"
cp "$RC/farl.py"             "$DEST/facer-pixel3dmm/facer/face_parsing/farl.py"
cp "$RC/facer_transform.py"  "$DEST/facer-pixel3dmm/facer/transform.py"
pip install --no-cache-dir --no-deps -e "$DEST/facer-pixel3dmm"

# VGGTFace imports one function from pytorch3d. Use the real package when it
# is installed; otherwise install the small stand-in in shims/pytorch3d.
if ! python -c "import pytorch3d.ops" 2>/dev/null; then
  SITE="$(python -c 'import site; print(site.getsitepackages()[0])')"
  echo "== pytorch3d not installed — installing the knn_points stand-in to $SITE"
  cp -r "$HERE/shims/pytorch3d" "$SITE/pytorch3d"
fi

if [[ "${AI3DSKIN_SKIP_WEIGHTS:-0}" != "1" ]]; then
  echo "== weights (downloaded from their origins; licenses printed first)"
  AI3DSKIN_UPSTREAM_DIR="$DEST" python -m ai3dskin.weights fetch
fi

cat <<EOF

Done. Point the pipeline at this install:
  export AI3DSKIN_UPSTREAM_DIR=$DEST
  export PIXEL3DMM_CODE_BASE=$DEST/pixel3dmm
  export PIXEL3DMM_PREPROCESSED_DATA=/tmp/p3d PIXEL3DMM_TRACKING_OUTPUT=/tmp/p3d-track
  ai3dskin doctor
EOF
