# SPDX-License-Identifier: Apache-2.0
# ==============================================================================
# GPU image: the full pipeline, upstream reconstruction engine included.
# ==============================================================================
# Needs an NVIDIA GPU and the NVIDIA Container Toolkit on the host; upstream
# VGGTFace and Pixel3DMM hard-code CUDA. The torch wheels bundle the CUDA 12.4
# runtime, so the host only supplies the driver. Tested target: 24 GB-class
# GPU (the clinic ran an L4); smaller cards are untested.
#
#   docker build -t ai-3d-skin-analysis:gpu .
#   docker run --rm --gpus all -v ai3dskin-weights:/weights ai-3d-skin-analysis:gpu \
#       python -m ai3dskin.weights fetch          # once; prints each license
#   docker run --rm --gpus all -v ai3dskin-weights:/weights \
#       -v "$PWD/captures:/data:ro" -v "$PWD/runs:/runs" ai-3d-skin-analysis:gpu \
#       run /data/session-1 --out /runs/session-1
#
# Weights are NOT baked into the image: they are non-commercial or
# unlicensed third-party files, so they are downloaded from their origins into
# a volume by the user who accepts their terms.
# ==============================================================================
FROM python:3.11-slim

# Open3D + OpenCV link these at import time; git fetches the pinned upstream.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      libgomp1 libgl1 libglib2.0-0 git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch FIRST, as a pinned matched pair from the cu124 index, in its own layer.
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
      --index-url https://download.pytorch.org/whl/cu124

# Everything else resolves UNDER constraints pinning that pair + numpy<2, so a
# dependency that wants another torch fails the build instead of replacing it.
COPY constraints.txt pyproject.toml README.md LICENSE NOTICE THIRD_PARTY_LICENSES.md ./
COPY ai3dskin/ ./ai3dskin/
RUN pip install --no-cache-dir -c constraints.txt ".[gpu]"

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    AI3DSKIN_UPSTREAM_DIR=/opt/third_party \
    PIXEL3DMM_CODE_BASE=/opt/third_party/pixel3dmm \
    PIXEL3DMM_PREPROCESSED_DATA=/tmp/p3d \
    PIXEL3DMM_TRACKING_OUTPUT=/tmp/p3d-track

# Upstream code at the pinned commits, unmodified (weights skipped here).
COPY scripts/ ./scripts/
COPY shims/ ./shims/
RUN AI3DSKIN_SKIP_WEIGHTS=1 bash scripts/setup_upstream.sh

# Both upstream repos expect their weights under ./pretrained_weights; point
# those at the /weights volume so one `weights fetch` persists across runs.
RUN mkdir -p /weights/vggtface/pretrained_weights /weights/pixel3dmm/pretrained_weights \
    && ln -s /weights/vggtface/pretrained_weights /opt/third_party/vggtface/pretrained_weights \
    && ln -s /weights/pixel3dmm/pretrained_weights /opt/third_party/pixel3dmm/pretrained_weights
VOLUME /weights

ENTRYPOINT ["ai3dskin"]
CMD ["--help"]
