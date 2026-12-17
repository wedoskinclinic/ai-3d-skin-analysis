// SPDX-License-Identifier: Apache-2.0
// Pins the pure decisions the viewer makes. Runs on Node's own type stripping
// (no build step): `npm test`.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  atlasLoadPlan, canRevealFace, computeOpacityMix, fadeEndPlan, fusedTrustAtYaw, fusedTrustNow,
  fusedTrustPlan, orbitAnglesOf, orbitPositionFor, tieredUrl, viewBlendSlots, viewCoverageOf,
} from '../src/viewer-logic.ts';
import { parseManifest, resolveManifest } from '../src/manifest.ts';

const isPhoto = (s) => ['rgb', 'cpl', 'ppl', 'uv'].includes(s);
const pose = (modes) => ({ weight: 'w.png', dir: [0, 0, 1], modes });
const threePoses = (modes) => ({ 0: pose(modes), 1: pose(modes), 2: pose(modes) });

test('opacity plan never nulls the clinical sample, even at 1.0', () => {
  assert.deepEqual(computeOpacityMix(1), { map: 'rgb', uMapB: 'own', uMixT: 1 });
});

test('a photo layer is its own base; an analysis layer overlays rgb', () => {
  assert.deepEqual(viewBlendSlots('ppl', isPhoto), { base: 'ppl', overlay: null });
  assert.deepEqual(viewBlendSlots('red', isPhoto), { base: 'rgb', overlay: 'red' });
});

test('coverage needs colour AND geometry at every pose', () => {
  const va = threePoses({ rgb: 'a.jpg', red: 'b.jpg' });
  assert.equal(viewCoverageOf(va, 'red', isPhoto).viewDependent, true);
  const noWeight = { ...va, 1: { dir: [0, 0, 1], modes: { rgb: 'a.jpg', red: 'b.jpg' } } };
  assert.deepEqual(viewCoverageOf(noWeight, 'red', isPhoto).missing, ['rgb', 'red']);
  assert.deepEqual(viewCoverageOf(null, 'rgb', isPhoto).missing, ['rgb']);
});

test('fused-trust gate arms only for an uncovered layer over a covered base', () => {
  const va = threePoses({ rgb: 'a.jpg' });
  assert.equal(fusedTrustPlan(va, 'red', isPhoto).eligible, true);
  assert.equal(fusedTrustPlan(va, 'rgb', isPhoto).eligible, false);
  assert.equal(fusedTrustPlan(null, 'red', isPhoto).eligible, false);
});

test('fused trust: identity until every pose has landed, then fades on yaw', () => {
  assert.equal(fusedTrustNow(true, 3, 2, 80), 1);
  assert.equal(fusedTrustNow(true, 3, 3, 0), 1);
  assert.equal(fusedTrustNow(true, 3, 3, 35), 1);   // ¾ preset stays intact
  assert.equal(fusedTrustNow(true, 3, 3, 80), 0);   // profile preset fully gone
  const mid = fusedTrustAtYaw(60);
  assert.ok(mid > 0 && mid < 1);
});

test('wave plan: rgb first, selected layer second, the rest deferred', () => {
  const p = atlasLoadPlan(['red', 'rgb', 'cpl'], ['overlay_pores'], 'red');
  assert.deepEqual(p.critical, ['rgb', 'red']);
  assert.deepEqual(p.deferred, ['cpl']);
  assert.deepEqual(p.deferredOverlays, ['overlay_pores']);
});

test('tiers: preview first then upgrade; single fetch without a preview', () => {
  assert.deepEqual(tieredUrl('p.jpg', 'f.jpg'), { first: 'p.jpg', upgrade: 'f.jpg' });
  assert.deepEqual(tieredUrl(null, 'f.jpg'), { first: 'f.jpg', upgrade: null });
});

test('first paint: held only off-axis, before arming, before the deadline', () => {
  const base = { hold: true, armed: false, deadlinePassed: false };
  assert.equal(canRevealFace({ ...base, yawDeg: 0 }), true);
  assert.equal(canRevealFace({ ...base, yawDeg: 60 }), false);
  assert.equal(canRevealFace({ ...base, yawDeg: 60, deadlinePassed: true }), true);
});

test('analysis crossfade hands back to the opacity plan', () => {
  assert.equal(fadeEndPlan(false).kind, 'restoreOpacityPlan');
  assert.equal(fadeEndPlan(true).kind, 'setMapDirectly');
});

test('orbit math round-trips', () => {
  const c = { x: 1, y: 2, z: 3 };
  const a = orbitAnglesOf(orbitPositionFor(c, 5, -35, 12), c);
  assert.ok(Math.abs(a.yaw + 35) < 1e-9 && Math.abs(a.pitch - 12) < 1e-9 && Math.abs(a.dist - 5) < 1e-9);
});

test('manifest: relative paths resolve against the manifest URL', () => {
  const m = resolveManifest(parseManifest({
    format: 'ai3dskin-viewer-manifest', version: 1, mesh: 'textures/mesh.glb',
    atlases: { rgb: { full: 'textures/a.jpg', preview: null } },
    view_atlases: { 0: { weight: 'w.png', dir: [0, 0, 1], modes: { rgb: 'v.jpg' } } },
  }), 'http://x/run/viewer_manifest.json');
  assert.equal(m.mesh, 'http://x/run/textures/mesh.glb');
  assert.equal(m.atlases.rgb.full, 'http://x/run/textures/a.jpg');
  assert.equal(m.view_atlases[0].modes.rgb, 'http://x/run/v.jpg');
  assert.throws(() => parseManifest({ version: 99, mesh: 'm.glb' }));
  assert.throws(() => parseManifest({ format: 'other', mesh: 'm.glb' }));
  assert.throws(() => parseManifest({}));
});
