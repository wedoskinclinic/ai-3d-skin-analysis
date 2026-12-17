// SPDX-License-Identifier: Apache-2.0
/**
 * Shading pieces for the 3D skin viewer.
 *
 * Three building blocks, each fail-open (a patch that cannot apply leaves the
 * stock material working):
 *
 * 1. `makeSkinLUT` + `patchSkinShading` — pre-integrated skin shading
 *    (Penner, GPU Gems 3 style): the diffuse terminator is looked up in a
 *    (N·L, curvature) LUT whose red channel wraps further than green/blue,
 *    which is what reads as "skin" instead of "plastic scan". Curvature is
 *    computed per-vertex at load (`computeCurvature`) — no baked atlas
 *    needed at our 5k-vertex budget.
 *
 * 2. `patchTwoTexture` — one uniform block giving BOTH materials:
 *    crossfade (`uMixT`), clinical-overlay opacity (same mix, reused) and
 *    the A/B split-slider (`uSplitX`, a screen-space swipe compare).
 *    All layer transitions are uniform swaps —
 *    never a pipeline recompile.
 *
 * 3. CLINICAL INVARIANT (documented contract, enforced in the viewer's
 *    material factory): analysis layers use an UNLIT material with
 *    `toneMapped = false` — no light, no tone curve, no exposure may alter a
 *    clinical texel. Empirical check: toggling the key light or orbiting
 *    must leave an analysis layer's pixels bit-identical.
 */

import * as THREE from 'three';

/** Process-wide switches for the shader patches below.
 *
 * `strict`: throw instead of warning when a three.js chunk this file anchors
 * on has drifted. Off by default because a missing anchor must degrade to
 * stock shading in production, never break rendering; the demo turns it on in
 * dev so a three.js upgrade that reshuffles chunks is caught at the next
 * `npm run demo`, not discovered later as "the skin shading is inert". */
export const shaderPatchOptions = { strict: false };

// ---- 1. pre-integrated skin LUT -------------------------------------------

/** Penner-style pre-integrated diffuse LUT. x: N·L mapped [-1,1]→[0,1];
 * y: curvature (0 flat … 1 tight). Red scatters widest. */
export function makeSkinLUT(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  const falloff = (ndl: number, width: number) => {
    // smooth terminator wrap: shifts the zero crossing by `width`
    const x = (ndl + width) / (1 + width);
    return Math.min(1, Math.max(0, x));
  };
  for (let y = 0; y < size; y++) {
    const curv = y / (size - 1);
    // tighter curvature → wider scatter wrap, red most of all
    const wR = 0.45 * curv + 0.08;
    const wG = 0.18 * curv + 0.03;
    const wB = 0.10 * curv + 0.015;
    for (let x = 0; x < size; x++) {
      const ndl = (x / (size - 1)) * 2 - 1;
      const i = (y * size + x) * 4;
      const r = falloff(ndl, wR);
      const g = falloff(ndl, wG);
      const b = falloff(ndl, wB);
      // gentle red tint inside the soft band only (|ndl| small)
      const band = Math.max(0, 1 - Math.abs(ndl) * 3) * curv;
      data[i] = Math.min(255, Math.round((r + 0.18 * band) * 255));
      data[i + 1] = Math.round(g * 255);
      data[i + 2] = Math.round(b * 255);
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size);
  tex.needsUpdate = true;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  return tex;
}

/** Per-vertex curvature attribute: normalized umbrella-Laplacian magnitude
 * projected on the normal. Cheap and stable at viewer mesh sizes. */
export function computeCurvature(geometry: THREE.BufferGeometry): void {
  const pos = geometry.getAttribute('position');
  const idx = geometry.getIndex();
  const nrm = geometry.getAttribute('normal');
  if (!pos || !idx || !nrm) return;
  const n = pos.count;
  const neighbors: Set<number>[] = Array.from({ length: n }, () => new Set());
  for (let f = 0; f < idx.count; f += 3) {
    const a = idx.getX(f), b = idx.getX(f + 1), c = idx.getX(f + 2);
    neighbors[a].add(b).add(c);
    neighbors[b].add(a).add(c);
    neighbors[c].add(a).add(b);
  }
  const curv = new Float32Array(n);
  const p = new THREE.Vector3(), q = new THREE.Vector3(), m = new THREE.Vector3();
  const nv = new THREE.Vector3();
  let scaleAcc = 0, scaleCount = 0;
  for (let i = 0; i < n; i++) {
    const nb = neighbors[i];
    if (!nb.size) continue;
    p.fromBufferAttribute(pos, i);
    m.set(0, 0, 0);
    let avgEdge = 0;
    nb.forEach((j) => {
      q.fromBufferAttribute(pos, j);
      m.add(q);
      avgEdge += q.distanceTo(p);
    });
    m.multiplyScalar(1 / nb.size);
    avgEdge /= nb.size;
    nv.fromBufferAttribute(nrm, i);
    // signed distance of the neighbor centroid along the normal ≈ mean curvature * h²
    const lap = m.sub(p).dot(nv);
    const c = avgEdge > 0 ? Math.abs(lap) / avgEdge : 0;
    curv[i] = c;
    scaleAcc += c;
    scaleCount++;
  }
  // normalize so the face's median curvature sits mid-LUT
  const mean = scaleCount ? scaleAcc / scaleCount : 1;
  const k = mean > 0 ? 0.5 / mean : 1;
  for (let i = 0; i < n; i++) curv[i] = Math.min(1, curv[i] * k);
  geometry.setAttribute('aCurv', new THREE.BufferAttribute(curv, 1));
}

/** Patch a lit material's diffuse terminator with the LUT. Fail-open: if the
 * three.js chunk we anchor on has drifted, the material stays stock. */
export function patchSkinShading(
  mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial,
  lut: THREE.DataTexture,
): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    shader.uniforms.uSkinLUT = { value: lut };

    const vAnchor = '#include <uv_vertex>';
    if (shader.vertexShader.includes(vAnchor)) {
      shader.vertexShader = shader.vertexShader
        .replace(
          'void main() {',
          'attribute float aCurv;\nvarying float vCurv;\nvoid main() {\n\tvCurv = aCurv;',
        );
    }

    // Replace the Lambert irradiance with the LUT lookup. The anchor line
    // actually LIVES in `lights_physical_pars_fragment` (it's the body of
    // `RE_Direct_Physical`) — VERIFIED against the installed three 185
    // build: node_modules/three/src/renderers/shaders/ShaderChunk/
    // lights_physical_pars_fragment.glsl.js:531, vs. lights_fragment_begin
    // .glsl.js which only ever assigns `irradiance` from the AMBIENT/probe
    // path (`getAmbientLightIrradiance`), never this line. Expanding ONLY
    // lights_fragment_begin (pre-fix) meant the anchor was never present at
    // match time — the LUT patch silently no-opped on every mount. Expand
    // BOTH known homes before matching so a future three chunk reshuffle
    // degrades to the fail-open branch below instead of a name collision.
    const fAnchor = 'vec3 irradiance = dotNL * directLight.color;';
    let expanded = shader.fragmentShader;
    for (const chunkName of ['lights_physical_pars_fragment', 'lights_fragment_begin'] as const) {
      const include = `#include <${chunkName}>`;
      const chunkSrc = THREE.ShaderChunk[chunkName];
      if (chunkSrc && expanded.includes(include)) {
        expanded = expanded.replace(include, chunkSrc);
      }
    }
    if (expanded.includes(fAnchor)) {
      shader.fragmentShader =
        'uniform sampler2D uSkinLUT;\nvarying float vCurv;\n' +
        expanded.replaceAll(
          fAnchor,
          [
            'float sdotNL = dot( geometryNormal, directLight.direction );',
            '\t\tvec3 lutDiffuse = texture2D( uSkinLUT, vec2( sdotNL * 0.5 + 0.5, vCurv ) ).rgb;',
            '\t\tvec3 irradiance = lutDiffuse * directLight.color;',
          ].join('\n'),
        );
    } else {
      const msg = '[ai3dskin] LUT patch anchor missing — stock shading kept';
      // Fail-open by default (see `shaderPatchOptions`), loud when strict.
      if (shaderPatchOptions.strict) {
        throw new Error(`${msg} — update viewer-shading.ts's patchSkinShading anchor for this three version`);
      }
      // eslint-disable-next-line no-console
      console.warn(msg);
    }
  };
  mat.customProgramCacheKey = () => 'skinlut-v1';
  mat.needsUpdate = true;
}

// ---- 2. two-texture mix (crossfade / opacity / split) ----------------------

export interface TwoTexUniforms {
  uMapB: { value: THREE.Texture | null };
  uMixT: { value: number };
  /** 0 = crossfade (full-coverage clinical maps), 1 = alpha-over (line
   * layers). See the shader comment in `patchTwoTexture`. */
  uLineOn: { value: number };
  /** Tint for the alpha-over path. Set from the client's severity ramp — the
   * texture carries coverage only, never colour. */
  uLineColor: { value: THREE.Color };
  uSplitX: { value: number };  // -1 disables; else 0..1 of viewport width
  uViewportW: { value: number };
  /** Palette for the INDEXED path (uLineOn = 2), as 8 flat rgb triples.
   * The layer stores a subtype index, not a colour, so the client owns every
   * clinical colour — the same rule the tinted path already follows. */
  uPalette: { value: Float32Array };
  /** Per-index visibility, 1 = drawn. This is what makes "show only
   * lentigines" possible: baked colours cannot be turned off. */
  uEnabled: { value: Float32Array };
}

/** Palette/visibility array length. 8 rather than 5 so a new subtype does not
 * need a shader edit; unused slots stay black and disabled. */
export const LAYER_PALETTE_SLOTS = 8;

export function makeTwoTexUniforms(): TwoTexUniforms {
  return {
    uMapB: { value: null },
    uMixT: { value: 0 },
    uLineOn: { value: 0 },
    uLineColor: { value: new THREE.Color(0x39ff14) },
    uSplitX: { value: -1 },
    uViewportW: { value: 1 },
    uPalette: { value: new Float32Array(LAYER_PALETTE_SLOTS * 3) },
    // Default ON. A layer that arrived before its palette was set would
    // otherwise render as nothing, which reads as "no findings".
    uEnabled: { value: new Float32Array(LAYER_PALETTE_SLOTS).fill(1) },
  };
}

/** Patch `map_fragment` so the sampled base color can crossfade to / split
 * against a second atlas. Works on Basic and Physical alike. */
export function patchTwoTexture(
  mat: THREE.Material,
  uniforms: TwoTexUniforms,
): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    const anchor = '#include <map_fragment>';
    if (!shader.fragmentShader.includes(anchor)) {
      // eslint-disable-next-line no-console
      console.warn('[ai3dskin] two-texture patch anchor missing');
      return;
    }
    shader.fragmentShader =
      'uniform sampler2D uMapB;\nuniform float uMixT;\nuniform float uSplitX;\nuniform float uViewportW;\n'
      + 'uniform float uLineOn;\nuniform vec3 uLineColor;\n'
      + `uniform vec3 uPalette[${LAYER_PALETTE_SLOTS}];\nuniform float uEnabled[${LAYER_PALETTE_SLOTS}];\n` +
      shader.fragmentShader.replace(
        anchor,
        [
          '#ifdef USE_MAP',
          '\tvec4 texA_ = texture2D( map, vMapUv );',
          '\tvec4 texB_ = texture2D( uMapB, vMapUv );',
          // Two compositing models, because a clinical MAP and a clinical LINE
          // want opposite things from the same slider.
          //
          //   uLineOn = 0 — CROSSFADE. Right for a full-coverage layer (red,
          //     brown, pigment): at 50% you want half photo, half map.
          //   uLineOn = 1 — ALPHA-OVER. Right for a sparse overlay: the atlas
          //     is mostly black with thin bright strokes, and crossfading that
          //     at 50% DARKENS THE WHOLE FACE by half while dimming the very
          //     lines it is meant to reveal. Here the layer's own intensity is
          //     its coverage, `uMixT` is transparency, and the photo shows
          //     through untouched everywhere there is no line.
          //
          //   uLineOn = 2 — ALPHA-OVER, KEEPING THE LAYER'S OWN COLOUR. Same
          //     compositing, but the tint comes from the texture instead of
          //     the uniform, and the ALPHA channel is the coverage.
          //
          // Modes 1 and 2 differ in who owns the colour, and that is a real
          // distinction rather than a flag for its own sake:
          //
          //   * Wrinkle lines are a greyscale mask ON PURPOSE — one
          //     finding, one meaning, so the client owns the tint and the
          //     severity ramp stays its single authority.
          //   * Brown spots carry a per-spot SUBTYPE that the engine
          //     classified. Collapsing that to a uniform would repaint a
          //     mild, a severe and an ungraded spot in one colour and
          //     silently discard the classification.
          '\tvec4 blended_ = mix( texA_, texB_, uMixT );',
          '\tif ( uLineOn > 1.5 ) {',
          // R holds a 1-based subtype index (0 = no spot); G flags the rim.
          // Sampled NEAREST — see `_brown_spot_overlay`: an interpolated index
          // is a subtype nobody detected.
          '\t\tfloat idx_ = floor( texB_.r * 255.0 + 0.5 );',
          '\t\tvec3 pcol_ = vec3( 0.0 );',
          '\t\tfloat on_ = 0.0;',
          `\t\tfor ( int i_ = 0; i_ < ${LAYER_PALETTE_SLOTS}; i_ ++ ) {`,
          '\t\t\tif ( abs( float( i_ + 1 ) - idx_ ) < 0.5 ) { pcol_ = uPalette[ i_ ]; on_ = uEnabled[ i_ ]; }',
          '\t\t}',
          // The rim is the same hue darkened, so a disabled subtype loses its
          // outline with its fill rather than leaving a ghost behind.
          '\t\tpcol_ *= ( texB_.g > 0.5 ) ? 0.45 : 1.0;',
          '\t\tfloat a_ = step( 0.5, idx_ ) * on_ * texB_.a * uMixT;',
          '\t\tblended_ = vec4( mix( texA_.rgb, pcol_, a_ ), texA_.a );',
          '\t} else if ( uLineOn > 0.5 ) {',
          '\t\tfloat cov_ = max( max( texB_.r, texB_.g ), texB_.b ) * uMixT;',
          '\t\tblended_ = vec4( mix( texA_.rgb, uLineColor, cov_ ), texA_.a );',
          '\t}',
          '\tif ( uSplitX >= 0.0 ) {',
          '\t\tblended_ = gl_FragCoord.x < uSplitX * uViewportW ? texA_ : texB_;',
          '\t}',
          '\tdiffuseColor *= blended_;',
          '#endif',
        ].join('\n'),
      );
  };
  mat.customProgramCacheKey = () =>
    `twotex-v2-${(mat as THREE.MeshBasicMaterial).isMeshBasicMaterial ? 'b' : 'p'}`;
  mat.needsUpdate = true;
}

// ---- 3. view-dependent atlas blend (unstructured-lumigraph style) ----------
//
// A single fused atlas cannot carry three photographs' shading at once —
// measured ceiling at side angles is ~0.60 SSIM vs the side photos, while
// each pose's OWN projective atlas reaches ~0.977 at its angle. So the
// natural layer blends the per-pose atlases by viewing direction: per-frame
// weights (softmax over view·poseDir, computed in JS) × per-texel coverage
// masks, normalized in the shader. Where no pose observes a texel the
// static fused atlas shows through — strictly better, never worse.

export interface ViewBlendUniforms {
  uViewBlendOn: { value: number };
  uViewW: { value: THREE.Vector3 };
  uViewTexA: { value: THREE.Texture };
  uViewTexB: { value: THREE.Texture };
  uViewTexC: { value: THREE.Texture };
  uViewMaskA: { value: THREE.Texture };
  uViewMaskB: { value: THREE.Texture };
  uViewMaskC: { value: THREE.Texture };
  /** How far the fused atlas can be trusted from where the camera is now —
   * 1 = as good as a photograph, 0 = gone. Written EVERY FRAME by
   * `fusedTrustNow`, never cached: two of its three inputs (pose-load
   * progress, camera yaw) change after the layer switch that would have
   * cached it. See §3a. */
  uFusedTrust: { value: number };
}

// ---- 3a. how far the fused atlas can be trusted from here -----------------
//
// A layer with no per-pose atlas on this bake is served from the FUSED atlas,
// and the fusion is front-PRIMARY: measured texel-by-texel on a test
// reconstruction (poses at −41.5° / 0° / +58.4°), the fused atlas is the front
// photograph bit-for-bit wherever the front camera saw anything at all —
// mean |fused − front| = 0.0005 in linear luma, p90 exactly 0.0000. Only
// where the front pose has no weight does another pose's photograph survive
// into it. Turn the head and you are reading a front photograph stretched over
// side geometry; on a contrast-stretched clinical layer that is the vertical
// tear down the cheek reported once per layer.
//
// The gate is one number, `uFusedTrust`, computed in JS from the camera's yaw
// (`fusedTrustAtYaw`) and multiplied through the layer as a whole. Read
// viewer-logic's FusedTrustPlan block for WHY it is whole-layer: three earlier
// builds measured this per texel, the last of them correctly, and per-texel is
// unshippable — the honest boundary is a z-buffer silhouette and it renders as
// a jigsaw. What follows is what those builds established, kept because it is
// the evidence the current shape rests on and it is expensive to re-derive.
//
//   · Error MAGNITUDE is not measurable. `|view-correct blend − fused|` gets
//     the answer backwards: two poses of the same skin differ by ~50/255 mean,
//     ~104/255 p90 from illumination alone, so the term is dominated by which
//     lamp fired. It dissolved the front of the face (correct data, different
//     exposure) and kept the rear (wrong data, same exposure).
//   · Source pose IS identifiable photometrically — fusion copies rather than
//     averages, so a texel matches its source ~10:1 over the runner-up — and
//     geometrically, which is exact: `fuse_projective` is nine lines over the
//     same weight maps the viewer already loads,
//         t = clip(fw / FRONT_FEATHER, 0, 1)        FRONT_FEATHER = 0.05
//     on the σ=6 smoothed weight that `atlas_viewN_w.jpg` publishes. The
//     geometric replay agreed with the photometric ground truth on 99.5% of
//     contested texels (mean |err| 0.005).
//   · The resulting per-texel field is CORRECT and unshippable. Head-on it is
//     a no-op (mean 0.9996); at +64° it removes the 85% of the surface the
//     front camera owns and keeps the 14% the side camera owns at 0.98 — a
//     ragged strip by the ear, torn along the front camera's polygonal
//     visibility silhouette. p99.9 |∇trust| 0.275, the smoothest of the three
//     builds, and still a hard edge: a few texels out of 4096.
//   · Blur does not rescue it. σ8/16/32 on the masks buys head-on smoothness
//     (side-only 0.917 → 0.975 / 0.996 / 0.997) by eroding the one strip on
//     screen that IS a photograph of what you are looking at (0.980 → 0.957 /
//     0.923 / 0.872), and the atlas is UV ISLANDS — a kernel wide enough to
//     soften a silhouette reaches across an island edge and drags in an
//     unrelated part of the face. That is how the photometric build died too.
//
// What the yaw ramp gives up against that field: the ear strip, and the fact
// that the clinical modes are per-pose DEVICE captures
// (`ai3dskin/texturing/channelmap.py`), so on an output without per-pose atlases
// that strip is genuine side measurement. It is a sliver at the hairline, unreadable in isolation, and
// the price of it is a picture a clinician can read at all.
//
// Costs nothing where there is nothing to fix. `fusedTrustPlan` arms this only
// for a layer this bake has no per-pose atlas for, and the uniform's resting
// value is 1.0, which makes every `mix` below the identity — so a fully baked
// output, and every output head-on, renders bit-identically to no gate.
//
// Fail-open has a cost: when the gate silently does nothing, the render is
// exactly the smear it was meant to remove, and there is no error anywhere to
// notice. Caching the decision at layer-switch time, before the pose atlases
// have landed, does exactly that — so the value is computed per frame from
// live inputs (`fusedTrustNow`), and the plan itself cannot see load progress.

/** 1×1 placeholder for a slot no atlas has landed in yet.
 *
 * A slot holding this must never reach `vb_`/`ov_`, or it averages black into
 * the face. Two independent guards keep that true, and BOTH matter:
 *
 *   · MASK slots gate themselves — a black mask makes that pose's weight 0, so
 *     it drops out of the normalised sum. This is why per-slot (rather than
 *     all-or-nothing) arming is safe at all.
 *   · COLOUR slots do not, because the mask that gates them is shared per POSE
 *     across every layer. So `loadViewLayer` seeds the colour slots with the
 *     layer's own FUSED atlas instead of leaving this in them: an unarrived
 *     pose then contributes exactly what the shader would have fallen back to
 *     anyway, and the blend degrades toward the fused picture rather than
 *     toward black. That is what lets the first pose to land arm the render
 *     instead of waiting for all three.
 */
function blackTex(): THREE.DataTexture {
  const t = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}

export function makeViewBlendUniforms(): ViewBlendUniforms {
  return {
    uViewBlendOn: { value: 0 },
    uViewW: { value: new THREE.Vector3(1, 0, 0) },
    uViewTexA: { value: blackTex() },
    uViewTexB: { value: blackTex() },
    uViewTexC: { value: blackTex() },
    uViewMaskA: { value: blackTex() },
    uViewMaskB: { value: blackTex() },
    uViewMaskC: { value: blackTex() },
    // 1.0 = "the fused atlas is as good as a photograph from here". Resting
    // value, so every path that never arms the gate — and every frame before
    // the manifest lands — is the identity. Fail-open, like every other patch
    // in this file.
    uFusedTrust: { value: 1 },
  };
}

/** Apply AFTER `patchTwoTexture` — this rewrites the `texA_` sample that
 * patchTwoTexture introduced, so the crossfade/split machinery keeps working
 * on the blended color. Fail-open if the anchor is missing. */
export function patchViewBlend(mat: THREE.Material, uniforms: ViewBlendUniforms): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    const anchor = '\tvec4 texA_ = texture2D( map, vMapUv );';
    if (!shader.fragmentShader.includes(anchor)) {
      // eslint-disable-next-line no-console
      console.warn('[ai3dskin] view-blend patch anchor missing');
      return;
    }
    shader.fragmentShader =
      'uniform float uViewBlendOn;\nuniform vec3 uViewW;\n' +
      'uniform sampler2D uViewTexA;\nuniform sampler2D uViewTexB;\nuniform sampler2D uViewTexC;\n' +
      'uniform sampler2D uViewMaskA;\nuniform sampler2D uViewMaskB;\nuniform sampler2D uViewMaskC;\n' +
      shader.fragmentShader.replace(
        anchor,
        [
          '\tvec4 texA_ = texture2D( map, vMapUv );',
          // CONTINUOUS, not a switch. `uViewBlendOn` used to be a 0/1 flag
          // flipped the frame the last per-pose atlas landed, which is one
          // frame in which the whole face changes photograph — the visible
          // half of the reported two-step. It is now a 0..1 ramp the loader
          // walks over CROSSFADE_MS, so the arm-up settles. `> 0.0` keeps the
          // texture reads skipped entirely while it rests at 0, so a scan with
          // no per-pose atlases costs exactly what it did before.
          '\tif ( uViewBlendOn > 0.0 ) {',
          '\t\tfloat wA_ = uViewW.x * texture2D( uViewMaskA, vMapUv ).r;',
          '\t\tfloat wB_ = uViewW.y * texture2D( uViewMaskB, vMapUv ).r;',
          '\t\tfloat wC_ = uViewW.z * texture2D( uViewMaskC, vMapUv ).r;',
          '\t\tfloat ws_ = wA_ + wB_ + wC_;',
          // 2e-2 floor: above the weight-map JPEG noise (~0.012), far below
          // any legit single-observer texel — validated at 0.974-0.977 SSIM.
          //
          // RAMPED, not switched. This used to be `if (ws_ > 2e-2)`: fully
          // view-blended one texel, fully fused atlas the next. Wherever the
          // weight maps cross that line — which is a contour running down the
          // cheek at profile angles, right where the fused atlas is at its
          // worst — the render tore along it. Same defect class as the bake's
          // own coverage boundary (ai3dskin/texturing/fill.py), and it needed
          // the same answer: cross-fade over a band. Above 8e-2 the result is
          // bit-identical to the old path, so the SSIM parity above still
          // holds; only the thin transition band changes.
          '\t\tfloat k_ = smoothstep( 2e-2, 8e-2, ws_ ) * uViewBlendOn;',
          '\t\tif ( k_ > 0.0 ) {',
          '\t\t\tvec3 tA_ = texture2D( uViewTexA, vMapUv ).rgb;',
          '\t\t\tvec3 tB_ = texture2D( uViewTexB, vMapUv ).rgb;',
          '\t\t\tvec3 tC_ = texture2D( uViewTexC, vMapUv ).rgb;',
          '\t\t\tvec3 vb_ = ( wA_ * tA_ + wB_ * tB_ + wC_ * tC_ ) / max( ws_, 1e-6 );',
          '\t\t\ttexA_ = vec4( mix( texA_.rgb, vb_, k_ ), texA_.a );',
          '\t\t}',
          '\t}',
        ].join('\n'),
      );
  };
  // Chain, never overwrite. patchTwoTexture's key encodes whether this is the
  // basic (analysis) or physical (photo) variant; a flat key here threw that
  // away. Nothing collided in practice — the patches applied after this one
  // re-differentiated the analysis material — so this is closing a latent
  // hazard, not a live bug.
  const prevKey = mat.customProgramCacheKey;
  mat.customProgramCacheKey = () => `${prevKey ? prevKey() : ''}-viewblend-v5`;
  mat.needsUpdate = true;
}

// ---- 3a (consumer). Spend the trust term ----------------------------------
//
// §3a decides HOW FAR the fused atlas can be trusted; this decides what to do
// about it, and the honest answer differs by material:
//
//   - analysis (`overlay`): the clinical layer dissolves into the natural
//     sample, which is view-correct at any angle. A severity map that stops
//     where the measurement stops is honest; one that keeps going is a
//     finding the clinician never photographed. Same fallback the severity
//     threshold already uses, for the same reason.
//   - photo (`base`): the layer IS the base sample, and there is no other
//     honest pixel for it — showing natural skin under a UV label would just
//     move the lie. It fades to a flat neutral albedo, which the shading and
//     normal map still light, so the stage keeps a recognisable head with no
//     photograph on it rather than going black.
//
// Unconditional, no `if`: `uFusedTrust` rests at 1.0 and `mix(_, x, 1.0)` is
// `x`, so an unarmed gate is the identity by construction rather than by a
// branch someone can get the polarity of wrong.
//
// Anchors on the line `patchTwoTexture` writes, so it lands after BOTH view
// blends and before the crossfade/split consume the samples. Must be applied
// before `patchThreshold`, which reads the faded `texB_` — deliberately: a
// suppressed texel must not pass a severity threshold either.

export type FusedTrustTarget = 'base' | 'overlay';

/** Neutral shown where a photo layer's fused atlas cannot be trusted. Mid-dark
 * so it reads as "not photographed" against the stage, never as skin. */
export const FUSED_TRUST_NO_DATA = 0.16;

export function patchFusedTrust(
  mat: THREE.Material,
  uniforms: ViewBlendUniforms,
  target: FusedTrustTarget,
): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    const anchor = '\tvec4 blended_ = mix( texA_, texB_, uMixT );';
    if (!shader.fragmentShader.includes(anchor)) {
      // eslint-disable-next-line no-console
      console.warn('[ai3dskin] fused-trust patch anchor missing');
      return;
    }
    const body = target === 'overlay'
      ? '\ttexB_ = vec4( mix( texA_.rgb, texB_.rgb, uFusedTrust ), texB_.a );'
      : `\ttexA_ = vec4( mix( vec3( ${FUSED_TRUST_NO_DATA.toFixed(3)} ), texA_.rgb, uFusedTrust ), texA_.a );`;
    shader.fragmentShader = `uniform float uFusedTrust;\n${
      shader.fragmentShader.replace(anchor, [body, anchor].join('\n'))}`;
  };
  const prevKey = mat.customProgramCacheKey;
  mat.customProgramCacheKey = () => `${prevKey ? prevKey() : ''}-fusedtrust-${target}-v2`;
  mat.needsUpdate = true;
}

// ---- 3b. view-dependent blend for the OVERLAY sample ----------------------
//
// On the analysis material `map` is ALWAYS the natural rgb base and the
// clinical layer is ALWAYS `uMapB` (see computeOpacityMix — that holds at
// every opacity, including 1.0). So patching only `texA_` would sharpen the
// base at an angle and leave the clinical overlay on its fused, front-primary
// atlas — the exact smear we set out to remove, still there on every layer a
// clinician actually reads. This rewrites `texB_` from that layer's OWN
// per-pose atlases.
//
// Weights and coverage masks are geometry, not photometry, so this patch
// deliberately reuses `uViewW` / `uViewMask*` from the base patch rather than
// declaring its own — the bake emits one weight per POSE for the same reason.
// It therefore must be applied to a material that already has patchViewBlend.

export interface ViewBlendOverlayUniforms {
  uViewBlendOverlayOn: { value: number };
  uViewTexA2: { value: THREE.Texture };
  uViewTexB2: { value: THREE.Texture };
  uViewTexC2: { value: THREE.Texture };
}

export function makeViewBlendOverlayUniforms(): ViewBlendOverlayUniforms {
  return {
    uViewBlendOverlayOn: { value: 0 },
    uViewTexA2: { value: blackTex() },
    uViewTexB2: { value: blackTex() },
    uViewTexC2: { value: blackTex() },
  };
}

/** Apply AFTER `patchTwoTexture` and `patchViewBlend`, BEFORE `patchThreshold`
 * (which must stay last). Fail-open if the anchor is missing. */
export function patchViewBlendOverlay(
  mat: THREE.Material,
  uniforms: ViewBlendOverlayUniforms,
): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    const anchor = '\tvec4 texB_ = texture2D( uMapB, vMapUv );';
    if (!shader.fragmentShader.includes(anchor)) {
      // eslint-disable-next-line no-console
      console.warn('[ai3dskin] view-blend overlay anchor missing');
      return;
    }
    shader.fragmentShader =
      'uniform float uViewBlendOverlayOn;\n' +
      'uniform sampler2D uViewTexA2;\nuniform sampler2D uViewTexB2;\nuniform sampler2D uViewTexC2;\n' +
      shader.fragmentShader.replace(
        anchor,
        [
          anchor,
          // Continuous for the same reason as the base blend above, and it
          // matters more here: this is the clinical layer, so a one-frame flip
          // of the whole severity map is the change a clinician actually sees.
          '\tif ( uViewBlendOverlayOn > 0.0 ) {',
          '\t\tfloat oA_ = uViewW.x * texture2D( uViewMaskA, vMapUv ).r;',
          '\t\tfloat oB_ = uViewW.y * texture2D( uViewMaskB, vMapUv ).r;',
          '\t\tfloat oC_ = uViewW.z * texture2D( uViewMaskC, vMapUv ).r;',
          '\t\tfloat os_ = oA_ + oB_ + oC_;',
          // Same 2e-2 floor and the same RAMP as the base blend — and this
          // one matters more, because texB_ is the clinical layer a clinician
          // actually reads. A hard switch here drew a false boundary across
          // a severity map, which is worse than ugly: it looks like a finding.
          '\t\tfloat ok_ = smoothstep( 2e-2, 8e-2, os_ ) * uViewBlendOverlayOn;',
          '\t\tif ( ok_ > 0.0 ) {',
          '\t\t\tvec3 ov_ = ( oA_ * texture2D( uViewTexA2, vMapUv ).rgb',
          '\t\t\t           + oB_ * texture2D( uViewTexB2, vMapUv ).rgb',
          '\t\t\t           + oC_ * texture2D( uViewTexC2, vMapUv ).rgb ) / max( os_, 1e-6 );',
          '\t\t\ttexB_ = vec4( mix( texB_.rgb, ov_, ok_ ), texB_.a );',
          '\t\t}',
          '\t}',
        ].join('\n'),
      );
  };
  const prevKey = mat.customProgramCacheKey;
  mat.customProgramCacheKey = () => `${prevKey ? prevKey() : ''}-viewblendov-v2`;
  mat.needsUpdate = true;
}

// ---- 4. severity-threshold gate ---------------------------------------------
//
// "Show severity ≥ N" on the analysis material only: below-threshold texels
// fall back to the natural (base) sample instead of the clinical overlay, so
// a clinician can isolate the zones that matter without the base photo
// disappearing underneath. Applied strictly AFTER `patchTwoTexture` — it
// rewrites the mix result the two-texture patch already produced, the same
// way `patchViewBlend` rewrites `texA_` — never a standalone insertion.
//
// Threshold test reads texel intensity as max(r,g,b) of the OVERLAY sample
// (`texB_`), which is what the opacity-mix convention (`applyOpacity`) uses
// as "the clinical layer": base=rgb goes in `map`/texA_, overlay goes in
// `uMapB`/texB_. If a given overlay atlas turns out to encode severity as a
// binary mask (0 or 1, no gradient) rather than a continuous intensity, the
// threshold degrades gracefully to a plain on/off cutoff at whatever uThresh
// sits between 0 and 1 — still correct, just not continuously graded.

export interface ThresholdUniforms {
  uThresh: { value: number };   // 0..1, texels below this show the base instead
  uThreshOn: { value: number }; // 0/1 — off leaves blended_ untouched
}

export function makeThresholdUniforms(): ThresholdUniforms {
  return { uThresh: { value: 0 }, uThreshOn: { value: 0 } };
}

/** Apply AFTER `patchTwoTexture` (and, if present, after `patchViewBlend`) —
 * anchors on the `diffuseColor *= blended_;` line those patches introduce.
 * Fail-open if that anchor is missing. Chains `customProgramCacheKey` rather
 * than overwriting it, so this composes with whatever key the prior patches
 * set instead of colliding their program cache. */
export function patchThreshold(mat: THREE.Material, uniforms: ThresholdUniforms): void {
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    prev?.call(mat, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    const anchor = 'diffuseColor *= blended_;';
    if (!shader.fragmentShader.includes(anchor)) {
      // eslint-disable-next-line no-console
      console.warn('[ai3dskin] threshold patch anchor missing — overlay renders unthresholded');
      return;
    }
    shader.fragmentShader =
      'uniform float uThresh;\nuniform float uThreshOn;\n' +
      shader.fragmentShader.replace(
        anchor,
        [
          'if ( uThreshOn > 0.5 ) {',
          '\t\tfloat threshI_ = max( max( texB_.r, texB_.g ), texB_.b );',
          '\t\tif ( threshI_ < uThresh ) blended_ = texA_;',
          '\t}',
          'diffuseColor *= blended_;',
        ].join('\n'),
      );
  };
  const prevKey = mat.customProgramCacheKey;
  mat.customProgramCacheKey = () => `${prevKey ? prevKey() : ''}-thresh-v1`;
  mat.needsUpdate = true;
}

/** Per-frame weights: softmax-ish power falloff over view·poseDir. k=10
 * gives own-pose dominance at capture angles and a clean adjacent-pair mix
 * between them. `dirs` and `viewDir` must share a frame (mesh local). */
export function viewBlendWeights(
  viewDir: THREE.Vector3,
  dirs: (THREE.Vector3 | null)[],
  out: THREE.Vector3,
  k = 10,
): void {
  const w = [0, 0, 0];
  let sum = 0;
  for (let i = 0; i < 3; i++) {
    const d = dirs[i];
    if (!d) continue;
    w[i] = Math.pow(Math.max(viewDir.dot(d), 0), k);
    sum += w[i];
  }
  if (sum <= 1e-9) { out.set(0, 0, 0); return; }
  out.set(w[0] / sum, w[1] / sum, w[2] / sum);
}
