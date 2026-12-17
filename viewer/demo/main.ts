// SPDX-License-Identifier: Apache-2.0
/**
 * Minimal host for SkinViewer: every control here is plain DOM wired to one
 * viewer method, so this file doubles as the usage example.
 *
 *   ?manifest=/sample/viewer_manifest.json   a run output (see README)
 *   ?glb=/sample/mesh.glb                    a bare textured mesh
 */
import {
  CAMERA_POSES, SkinViewer, shaderPatchOptions, type Disclosure,
} from '../src';

// Loud in dev: a three.js upgrade that moves a shader anchor should fail the
// demo, not silently fall back to stock shading.
shaderPatchOptions.strict = import.meta.env.DEV;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stage = $('stage');
const statusEl = $('status');
const layerSel = $<HTMLSelectElement>('layer');
const splitSel = $<HTMLSelectElement>('splitB');
const opacity = $<HTMLInputElement>('opacity');
const splitToggle = $<HTMLButtonElement>('splitToggle');
const splitX = $<HTMLInputElement>('splitX');
const raking = $<HTMLButtonElement>('raking');
const rakingAngle = $<HTMLInputElement>('rakingAngle');
const disclosureEl = $('disclosure');

const params = new URLSearchParams(location.search);
const manifestUrl = params.get('manifest');
const glbUrl = params.get('glb');

const viewer = new SkinViewer(stage, {
  onStatus: (s, err) => { statusEl.textContent = err ? `${s}: ${err}` : s; },
  onLayerChange: (slug) => { layerSel.value = slug; },
  onCameraChange: (c) => {
    $('camera').textContent = `yaw ${c.yaw.toFixed(1)}°  pitch ${c.pitch.toFixed(1)}°  zoom ${c.zoom.toFixed(2)}`;
  },
  onDisclosureChange: (d: Disclosure) => {
    // The honesty rule: when the picture is a front photograph wrapped onto
    // side geometry, say so on screen.
    disclosureEl.style.display = d.frontProjected ? 'block' : 'none';
    if (!d.frontProjected) return;
    disclosureEl.textContent = d.coverage.poses.length === 0
      ? 'Front-projected: this output has no per-pose atlases, so off-axis views stretch the front photograph.'
      : `Front-projected off-axis: no per-pose atlas for ${d.coverage.missing.join(', ')}.`;
  },
});

function fillLayerSelects(): void {
  for (const sel of [layerSel, splitSel]) {
    sel.replaceChildren(...viewer.layers.map((l) => {
      const o = document.createElement('option');
      o.value = l.slug;
      o.textContent = `${l.label}${l.group === 'analysis' ? ' · analysis' : ''}`;
      return o;
    }));
  }
  layerSel.value = viewer.layer;
  const other = viewer.layers.find((l) => l.slug !== viewer.layer);
  if (other) splitSel.value = other.slug;
}

for (const pose of CAMERA_POSES) {
  const b = document.createElement('button');
  b.textContent = viewer.poseLabel(pose);
  b.onclick = () => viewer.setPose(pose);
  $('poses').appendChild(b);
}

layerSel.onchange = () => {
  viewer.setLayer(layerSel.value);
  splitToggle.setAttribute('aria-pressed', 'false');
};
opacity.oninput = () => {
  viewer.setOpacity(Number(opacity.value));
  $('opacityValue').textContent = `${Math.round(Number(opacity.value) * 100)}%`;
};
splitToggle.onclick = () => {
  const on = splitToggle.getAttribute('aria-pressed') !== 'true';
  splitToggle.setAttribute('aria-pressed', String(on));
  viewer.setSplit(on ? viewer.layer : null, splitSel.value, Number(splitX.value));
};
splitSel.onchange = () => {
  if (viewer.split) viewer.setSplit(viewer.layer, splitSel.value, Number(splitX.value));
};
splitX.oninput = () => viewer.setSplitPosition(Number(splitX.value));
raking.onclick = () => {
  const on = !viewer.rakingLight.on;
  raking.setAttribute('aria-pressed', String(on));
  viewer.setRakingLight(on, Number(rakingAngle.value));
};
rakingAngle.oninput = () => viewer.setRakingLight(viewer.rakingLight.on, Number(rakingAngle.value));

const src = manifestUrl ?? glbUrl;
if (!src) {
  $('note').innerHTML = 'No input. Open <code>?manifest=/sample/viewer_manifest.json</code> '
    + 'or <code>?glb=/sample/mesh.glb</code> — see viewer/README.md for where to put a run output.';
} else {
  viewer.load(manifestUrl ? { manifestUrl } : { glbUrl: glbUrl! })
    .then(fillLayerSelects)
    .catch((e) => { statusEl.textContent = `error: ${e}`; });
}

// Exposed for console poking and for headless smoke tests.
(window as unknown as { viewer: SkinViewer }).viewer = viewer;
