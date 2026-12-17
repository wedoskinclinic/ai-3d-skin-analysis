// SPDX-License-Identifier: Apache-2.0
/**
 * SkinViewer — one face mesh, N texture layers, two lighting regimes.
 *
 * Regimes:
 *  - PHOTO layers (rgb, cpl, ppl, uv): MeshPhysicalMaterial with a
 *    pre-integrated skin LUT on the diffuse terminator, the optional detail
 *    normal map, and a camera-locked key light with a world-locked raking
 *    (grazing) option.
 *  - ANALYSIS layers: the CLINICAL INVARIANT — an unlit material with
 *    `toneMapped = false`. No light, no tone curve, no exposure may alter a
 *    clinical texel: toggling the lights or orbiting must leave these pixels
 *    bit-identical.
 *
 * All transitions are uniform swaps on two long-lived materials, so a layer
 * switch never recompiles a shader: a 200 ms crossfade on switch, the opacity
 * slider is the same mix against the natural layer, and the A/B split is a
 * screen-space swipe between two atlases.
 *
 * When the output carries per-pose atlases (`view_atlases`), every layer
 * that has them blends by viewing direction, so each capture angle shows its
 * own photograph instead of a front photograph stretched round the head; a
 * layer that lacks them fades out off-axis and the viewer DISCLOSES that it
 * is front-projected (see `viewer-logic.ts` for both rules).
 *
 * Framework-free: construct it on a container element, call `load()`, drive
 * it with the setters, `dispose()` when done. No UI is rendered — the host
 * owns every control and every word on screen.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';

import {
  ANALYSIS_LAYERS, COLOURED_LAYER_SLUGS, DEFAULT_LAYER_LABELS, DEFAULT_LINE_COLOR,
  DEFAULT_POSE_LABELS, DEFAULT_SEVERITY_PALETTE, LINE_LAYER_SLUGS, OVERLAY_NAME_TO_SLUG,
  PHOTO_LAYERS, hexToRgb01, type LayerGroup, type LayerInfo,
} from './layers';
import { fetchManifest, resolveManifest, type AtlasUrls, type ViewerManifest } from './manifest';
import {
  computeCurvature, LAYER_PALETTE_SLOTS, makeSkinLUT, makeThresholdUniforms, makeTwoTexUniforms,
  makeViewBlendOverlayUniforms, makeViewBlendUniforms, patchFusedTrust, patchSkinShading,
  patchThreshold, patchTwoTexture, patchViewBlend, patchViewBlendOverlay, viewBlendWeights,
  type ThresholdUniforms, type TwoTexUniforms, type ViewBlendOverlayUniforms,
  type ViewBlendUniforms,
} from './viewer-shading';
import {
  atlasLoadPlan, canRevealFace, computeOpacityMix, fadeEndPlan, FIRST_PAINT_HOLD_MS,
  FRAME_DIST_FACTOR, fusedTrustNow, fusedTrustPlan, isFrontProjectionVisible, orbitAnglesOf,
  orbitDistFor, orbitPositionFor, orbitStatesDiffer, orbitZoomOf, POSE_AZIMUTH_DEG,
  roundOrbit, shouldHoldFirstPaint, tieredUrl, viewBlendPoses, viewBlendSlots, viewCoverageOf,
  yawFromFrontDeg, type CameraPose, type OrbitState, type TieredUrl, type ViewCoverage,
} from './viewer-logic';

export type ViewerStatus = 'idle' | 'loading' | 'ready' | 'error';

/** What the host should tell the reader about the picture on screen right
 * now. Never a gate — always a disclosure. */
export interface Disclosure {
  /** The camera is off-axis AND the layer on screen has no per-pose atlases,
   * so what is shown is a front photograph projected onto side geometry. */
  frontProjected: boolean;
  /** Coverage of the selected layer by per-pose atlases. */
  coverage: ViewCoverage;
}

export interface SkinViewerLabels {
  layers?: Record<string, string>;
  poses?: Partial<Record<CameraPose, string>>;
}

export interface SkinViewerOptions {
  /** Scene background colour. */
  background?: THREE.ColorRepresentation;
  /** Override any default English label. */
  labels?: SkinViewerLabels;
  /** Where the Draco decoder files are served (e.g. '/draco/'). Unset: Draco
   * is not wired, which is fine for the plain GLB the pipeline writes. */
  dracoDecoderPath?: string;
  /** How long the first paint may be held for the per-pose atlases. */
  firstPaintHoldMs?: number;
  /** Layer shown first (default 'rgb'). */
  initialLayer?: string;
  /** Status changes, with the error when `status === 'error'`. */
  onStatus?: (status: ViewerStatus, error?: string) => void;
  /** The layer on screen changed (including a pending layer that applied
   * once its atlas arrived). */
  onLayerChange?: (slug: string) => void;
  /** The camera moved past the report threshold (not fired mid-tween). */
  onCameraChange?: (state: OrbitState) => void;
  /** The disclosure for the picture on screen changed. */
  onDisclosureChange?: (d: Disclosure) => void;
}

export type LoadSource =
  | string
  | { manifestUrl: string }
  | { glbUrl: string }
  | { manifest: ViewerManifest; baseUrl: string };

const CROSSFADE_MS = 200;
const POSE_TWEEN_MS = 400;
/** Photo-material normal-map intensity. The capture already carries the
 * analyser's studio light, so the lit contribution stays gentle. */
const PHOTO_NORMAL_SCALE = 0.55;
/** Default raking azimuth (mesh-local degrees, same sign convention as the
 * pose presets): a grazing light from screen-left, slightly above. */
const DEFAULT_RAKING_DEG = -76;

interface ViewBlendState {
  uniforms: ViewBlendUniforms;
  overlay: ViewBlendOverlayUniforms;
  dirs: (THREE.Vector3 | null)[];
  poses: string[];
  loaded: number;
  meshQuatInv: THREE.Quaternion;
  viewBlendTarget: number;
  overlayBlendTarget: number;
}

interface LoadState {
  gen: number;
  manifest: ViewerManifest;
  textures: Map<string, THREE.Texture>;
  inflight: Set<string>;
  overlayUrlBySlug: Map<string, string>;
  groups: Map<string, LayerGroup>;
  mesh?: THREE.Mesh;
  root?: THREE.Object3D;
  photoMat?: THREE.MeshPhysicalMaterial;
  analysisMat?: THREE.MeshBasicMaterial;
  photoUniforms?: TwoTexUniforms;
  analysisUniforms?: TwoTexUniforms;
  thresholdUniforms?: ThresholdUniforms;
  viewBlend?: ViewBlendState;
  viewBlendDefaults: THREE.Texture[];
  skinLUT?: THREE.DataTexture;
  normalMapClone?: THREE.Texture;
  frame?: { center: THREE.Vector3; radius: number };
  viewWantSlug?: string;
  viewArmed: boolean;
  trustEligible: boolean;
  holdFirstPaint: boolean;
  revealAt: number;
  prewarmed: boolean;
  deferredFired: boolean;
  timers: number[];
}

export class SkinViewer {
  readonly container: HTMLElement;
  private readonly options: SkinViewerOptions;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(38, 1, 0.01, 1e5);
  private readonly controls: OrbitControls;
  private readonly key: THREE.DirectionalLight;
  private readonly hemi: THREE.HemisphereLight;
  private readonly textureLoader = new THREE.TextureLoader();
  private readonly imageLoader = new THREE.ImageLoader();
  private readonly gltfLoader = new GLTFLoader();
  private readonly draco?: DRACOLoader;
  private readonly ro: ResizeObserver;

  private status: ViewerStatus = 'idle';
  private load_?: LoadState;
  private genCounter = 0;
  private layer_: string;
  private appliedLayer?: string;
  private opacity_ = 1;
  private split_: { a: string; b: string; x: number } | null = null;
  private raking_ = { on: false, angleDeg: DEFAULT_RAKING_DEG };
  private palette: readonly string[] = DEFAULT_SEVERITY_PALETTE;
  private paletteEnabled?: readonly boolean[];
  private renderRaf?: number;
  private fadeRaf?: number;
  private poseRaf?: number;
  private lastFrameMs?: number;
  private lastReported?: OrbitState;
  private lastDisclosure?: string;
  private disposed = false;
  private readonly viewDirTmp = new THREE.Vector3();

  constructor(container: HTMLElement, options: SkinViewerOptions = {}) {
    this.container = container;
    this.options = options;
    this.layer_ = options.initialLayer ?? 'rgb';

    this.scene.background = new THREE.Color(options.background ?? 0x101014);
    // Throws when the browser cannot give us a GPU context (acceleration off,
    // a blocklisted driver, too many live contexts). Let it propagate: the
    // host decides what to show instead, and a half-built viewer is worse.
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    container.appendChild(this.renderer.domElement);
    // A context can also be lost AFTER a good start (GPU process crash, driver
    // reset). The canvas then freezes on its last frame, which reads as a hung
    // page rather than a failure — so say what happened.
    this.renderer.domElement.addEventListener('webglcontextlost', this.onContextLost);

    this.hemi = new THREE.HemisphereLight(0xffffff, 0x404050, 0.85);
    this.scene.add(this.hemi);
    this.key = new THREE.DirectionalLight(0xffffff, 2.2);
    this.camera.add(this.key);            // camera-locked by default: always well-lit
    this.key.position.set(0.35, 0.4, 1);
    this.scene.add(this.key.target);      // aimed at the framed centre once a mesh loads
    const rim = new THREE.DirectionalLight(0x8899bb, 0.5);
    rim.position.set(-1.5, 0.6, -1.2);
    this.scene.add(rim);
    this.scene.add(this.camera);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    if (options.dracoDecoderPath) {
      this.draco = new DRACOLoader().setDecoderPath(options.dracoDecoderPath);
      this.gltfLoader.setDRACOLoader(this.draco);
    }

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(container);
    this.renderer.domElement.addEventListener('dblclick', this.frameView);
    this.resize();
  }

  // ---- public read-only state ----------------------------------------------

  get currentStatus(): ViewerStatus { return this.status; }
  get layer(): string { return this.layer_; }
  get opacity(): number { return this.opacity_; }
  get manifest(): ViewerManifest | undefined { return this.load_?.manifest; }

  /** Every layer this output can show, in a stable order: photo layers first,
   * then analysis maps, then overlays. */
  get layers(): LayerInfo[] {
    const s = this.load_;
    if (!s) return [];
    const slugs = new Set<string>([
      ...Object.keys(s.manifest.atlases ?? {}),
      ...s.overlayUrlBySlug.keys(),
    ]);
    if (s.textures.has('rgb')) slugs.add('rgb');
    const order = [...PHOTO_LAYERS, ...ANALYSIS_LAYERS, ...Object.values(OVERLAY_NAME_TO_SLUG)];
    const rank = (x: string) => { const i = order.indexOf(x); return i < 0 ? order.length : i; };
    return [...slugs]
      .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))
      .map((slug) => ({ slug, group: this.groupOf(slug), label: this.layerLabel(slug) }));
  }

  layerLabel(slug: string): string {
    return this.options.labels?.layers?.[slug]
      ?? this.load_?.manifest.layers?.find((l) => l.slug === slug)?.label
      ?? DEFAULT_LAYER_LABELS[slug] ?? slug;
  }

  poseLabel(pose: CameraPose): string {
    return this.options.labels?.poses?.[pose] ?? DEFAULT_POSE_LABELS[pose] ?? pose;
  }

  /** Per-pose coverage of `slug` (default: the layer on screen). */
  getViewCoverage(slug = this.layer_): ViewCoverage {
    return viewCoverageOf(this.load_?.manifest.view_atlases, slug, this.isPhoto);
  }

  /** The camera as the one set of numbers presets and readouts share. */
  getCamera(): OrbitState | null {
    const fr = this.load_?.frame;
    if (!fr) return null;
    const a = orbitAnglesOf(this.camera.position, this.controls.target);
    return roundOrbit({ yaw: a.yaw, pitch: a.pitch, zoom: orbitZoomOf(fr.radius, a.dist) });
  }

  /** Fetch the analysis JSON the manifest points at, or null if it has none. */
  async fetchAnalysis(): Promise<unknown | null> {
    const url = this.load_?.manifest.analysis;
    if (!url) return null;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`analysis fetch failed (${res.status})`);
    return res.json();
  }

  // ---- loading ---------------------------------------------------------------

  /** Load an output. A string ending in `.glb` is a bare mesh; any other
   * string is a manifest URL. Resolves when the mesh is on stage (textures
   * keep streaming in afterwards); rejects on a load error. */
  async load(src: LoadSource): Promise<void> {
    if (this.disposed) throw new Error('SkinViewer is disposed');
    this.unload();
    const gen = ++this.genCounter;
    this.setStatus('loading');
    let manifest: ViewerManifest;
    try {
      if (typeof src === 'string') {
        manifest = /\.glb(\?|#|$)/i.test(src)
          ? { mesh: new URL(src, globalThis.location?.href).toString() }
          : await fetchManifest(src);
      } else if ('manifestUrl' in src) {
        manifest = await fetchManifest(src.manifestUrl);
      } else if ('glbUrl' in src) {
        manifest = { mesh: new URL(src.glbUrl, globalThis.location?.href).toString() };
      } else {
        manifest = resolveManifest(src.manifest, src.baseUrl);
      }
    } catch (e) {
      this.setStatus('error', String(e));
      throw e;
    }
    if (gen !== this.genCounter) return;   // superseded while fetching
    return this.start(gen, manifest);
  }

  private start(gen: number, manifest: ViewerManifest): Promise<void> {
    const overlayUrlBySlug = new Map<string, string>();
    for (const [name, url] of Object.entries(manifest.analysis_overlays ?? {})) {
      const slug = OVERLAY_NAME_TO_SLUG[name];
      if (slug && url) overlayUrlBySlug.set(slug, url);
    }
    // The coverage map is an atlas like any other (poses observing each
    // texel), and showing it is part of being honest about the texture.
    if (manifest.coverage) overlayUrlBySlug.set('coverage', manifest.coverage);
    const groups = new Map<string, LayerGroup>();
    for (const l of manifest.layers ?? []) if (l.group) groups.set(l.slug, l.group);

    const s: LoadState = {
      gen, manifest, textures: new Map(), inflight: new Set(), overlayUrlBySlug, groups,
      viewBlendDefaults: [], viewArmed: false, trustEligible: false, holdFirstPaint: false,
      revealAt: 0, prewarmed: false, deferredFired: false, timers: [],
    };
    this.load_ = s;

    // ---- wave 1: what this view cannot render without ---------------------
    // Coverage masks first: they are geometry, shared by every layer, tiny
    // next to a colour atlas, and the gate for ANY blending at all.
    const poses = viewBlendPoses(manifest.view_atlases);
    for (const pose of poses) {
      const entry = manifest.view_atlases?.[pose];
      if (!entry?.weight || (entry.dir?.length ?? 0) !== 3) continue;
      this.loadTexture(`view:${pose}:w`, tieredUrl(entry.weight_preview, entry.weight),
        { linear: true }, () => { this.bindPoseGeometry(); this.armViewSlots(); });
    }
    const wave = atlasLoadPlan(
      Object.keys(manifest.atlases ?? {}), [...overlayUrlBySlug.keys()], this.layer_,
    );
    for (const slug of wave.critical) this.loadFusedAtlas(slug);
    wave.criticalOverlays.forEach((slug) => this.loadOverlay(slug));
    this.loadViewLayer(this.layer_);

    // ---- wave 3: every layer this view is not showing ---------------------
    // Deferred until wave 1 has nothing in flight, with a ceiling so a single
    // stalled atlas cannot strand every other layer.
    const fireDeferred = () => {
      if (s.deferredFired || this.load_ !== s) return;
      s.deferredFired = true;
      wave.deferred.forEach((slug) => this.loadFusedAtlas(slug));
      wave.deferredOverlays.forEach((slug) => this.loadOverlay(slug));
    };
    const watch = window.setInterval(() => {
      if (s.inflight.size === 0) { window.clearInterval(watch); fireDeferred(); }
    }, 120);
    const ceiling = window.setTimeout(() => { window.clearInterval(watch); fireDeferred(); }, 8000);
    s.timers.push(watch, ceiling);

    return new Promise<void>((resolve, reject) => {
      this.gltfLoader.load(
        manifest.mesh,
        (gltf) => {
          if (this.load_ !== s) { resolve(); return; }
          try {
            this.onMesh(s, gltf.scene);
            resolve();
          } catch (e) {
            this.setStatus('error', String(e));
            reject(e);
          }
        },
        undefined,
        (e) => {
          if (this.load_ !== s) { resolve(); return; }
          this.setStatus('error', String(e));
          reject(e instanceof Error ? e : new Error(String(e)));
        },
      );
    });
  }

  private onMesh(s: LoadState, root: THREE.Object3D): void {
    let mesh: THREE.Mesh | undefined;
    root.traverse((o) => {
      if (!mesh && (o as THREE.Mesh).isMesh) mesh = o as THREE.Mesh;
    });
    if (!mesh) throw new Error('no mesh in the GLB');

    // A bare GLB carries its RGB atlas as the base-colour texture. Adopt it as
    // the 'rgb' layer unless the manifest already supplies one, so the
    // single-file case is a complete (one-layer) input.
    const gltfMat = mesh.material as THREE.MeshStandardMaterial;
    if (!s.manifest.atlases?.rgb && gltfMat?.map) {
      gltfMat.map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      s.textures.set('rgb', gltfMat.map);
    }
    const ownMaps = new Set(s.textures.values());
    (Array.isArray(mesh.material) ? mesh.material : [mesh.material]).forEach((m) => {
      // Release the GLB's own material; its map may now be our 'rgb' layer.
      const mm = m as THREE.MeshStandardMaterial;
      if (mm.map && !ownMaps.has(mm.map)) mm.map.dispose();
      m.dispose();
    });

    if (!mesh.geometry.getAttribute('normal')) mesh.geometry.computeVertexNormals();
    computeCurvature(mesh.geometry);
    mesh.frustumCulled = false;

    // PHOTO: physical material + skin LUT. High-ish roughness, modest normal
    // detail: the photograph already carries the capture lighting.
    const photoMat = new THREE.MeshPhysicalMaterial({
      side: THREE.DoubleSide,
      roughness: 0.62,
      metalness: 0,
      normalScale: new THREE.Vector2(PHOTO_NORMAL_SCALE, PHOTO_NORMAL_SCALE),
    });
    const skinLUT = makeSkinLUT();
    patchSkinShading(photoMat, skinLUT);
    const photoUniforms = makeTwoTexUniforms();
    patchTwoTexture(photoMat, photoUniforms);
    const viewBlend: ViewBlendState = {
      uniforms: makeViewBlendUniforms(),
      overlay: makeViewBlendOverlayUniforms(),
      dirs: [null, null, null],
      poses: viewBlendPoses(s.manifest.view_atlases),
      loaded: 0,
      meshQuatInv: new THREE.Quaternion(),
      viewBlendTarget: 0,
      overlayBlendTarget: 0,
    };
    // The 1×1 placeholders live outside the texture map; tracked so dispose
    // releases them even if a pose never finishes loading.
    s.viewBlendDefaults = [
      viewBlend.uniforms.uViewTexA.value, viewBlend.uniforms.uViewTexB.value,
      viewBlend.uniforms.uViewTexC.value, viewBlend.uniforms.uViewMaskA.value,
      viewBlend.uniforms.uViewMaskB.value, viewBlend.uniforms.uViewMaskC.value,
      viewBlend.overlay.uViewTexA2.value, viewBlend.overlay.uViewTexB2.value,
      viewBlend.overlay.uViewTexC2.value,
    ];
    patchViewBlend(photoMat, viewBlend.uniforms);
    // A photo layer with no per-pose atlas has no second sample to fall back
    // to, so its untrustworthy texels go neutral (viewer-shading §3a).
    patchFusedTrust(photoMat, viewBlend.uniforms, 'base');

    // ANALYSIS: the clinical invariant — unlit, no tone mapping. Patch order
    // matters: two-texture, view blend, overlay blend, fused trust, threshold
    // LAST (it reads the final `texB_`).
    const analysisMat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    analysisMat.toneMapped = false;
    const analysisUniforms = makeTwoTexUniforms();
    analysisUniforms.uLineColor.value.set(DEFAULT_LINE_COLOR);
    patchTwoTexture(analysisMat, analysisUniforms);
    // View-dependent on the analysis material too. This stays inside the
    // clinical invariant: a per-texel convex combination of photographs OF
    // THAT TEXEL is a resampling, not a shading term.
    patchViewBlend(analysisMat, viewBlend.uniforms);
    patchViewBlendOverlay(analysisMat, viewBlend.overlay);
    patchFusedTrust(analysisMat, viewBlend.uniforms, 'overlay');
    const thresholdUniforms = makeThresholdUniforms();
    patchThreshold(analysisMat, thresholdUniforms);

    Object.assign(s, {
      mesh, root, photoMat, analysisMat, photoUniforms, analysisUniforms,
      thresholdUniforms, viewBlend, skinLUT,
    });
    mesh.material = photoMat;
    this.writePalette();
    this.scene.add(root);
    mesh.getWorldQuaternion(viewBlend.meshQuatInv).invert();

    const box = new THREE.Box3().setFromObject(root);
    const center = box.getCenter(new THREE.Vector3());
    const radius = box.getSize(new THREE.Vector3()).length() * 0.62;
    s.frame = { center, radius };
    this.key.target.position.copy(center);
    this.camera.near = radius / 100;
    this.camera.far = radius * 40;
    this.frameView();
    this.applyRakingNow();
    this.resize();

    // Hand the loaded scene to the texture loader: geometry first so a colour
    // atlas that landed during the GLB parse has masks to blend against, then
    // the slot sets, then the layer bind.
    this.bindPoseGeometry();
    this.attachNormalMap();
    this.loadViewLayer(this.layer_);
    this.applyIfWanted(this.layer_);
    this.maybePrewarm();

    // First-paint hold (see `canRevealFace`): the render loop opens it the
    // moment the per-pose atlases arm, the camera is head-on, or the deadline
    // passes.
    s.revealAt = performance.now() + (this.options.firstPaintHoldMs ?? FIRST_PAINT_HOLD_MS);
    mesh.visible = !s.holdFirstPaint;

    this.setStatus('ready');
    this.startLoop();
  }

  // ---- texture loading -------------------------------------------------------

  private configureAtlas(tex: THREE.Texture, linear = false): void {
    tex.flipY = false;
    tex.colorSpace = linear ? THREE.NoColorSpace : THREE.SRGBColorSpace;
    tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
  }

  /** Fetch `urls` into `key` (once), then upgrade in place.
   *
   * The upgrade mutates `.image` on the texture ALREADY bound to whatever
   * slot took it, rather than swapping the object: a slot set, a `mat.map`
   * and a `uMapB` can all point at one texture, and re-pointing every one of
   * them on upgrade is how a rebind gets missed.
   *
   * The GPU copy MUST be released before the swap: three (WebGL2) allocates
   * immutable storage at the size of the first image and services later
   * updates with `texSubImage2D` into it, so a larger image overflows and the
   * upload is silently dropped — leaving the atlas at its preview size
   * forever. `dispose()` deletes only the GL object; the next bind
   * re-allocates at the new size. */
  private loadTexture(
    key: string, urls: TieredUrl, opts: { linear?: boolean } = {},
    onReady?: (tex: THREE.Texture) => void,
  ): void {
    const s = this.load_;
    if (!s) return;
    const cached = s.textures.get(key);
    if (cached) { onReady?.(cached); return; }
    if (!urls.first || s.inflight.has(key)) return;
    s.inflight.add(key);
    this.textureLoader.load(urls.first, (tex) => {
      s.inflight.delete(key);
      if (this.load_ !== s) { tex.dispose(); return; }
      this.configureAtlas(tex, opts.linear);
      s.textures.set(key, tex);
      onReady?.(tex);
      if (!urls.upgrade) return;
      this.imageLoader.load(urls.upgrade, (img) => {
        if (this.load_ !== s || s.textures.get(key) !== tex) return;
        tex.dispose();
        tex.image = img;
        tex.needsUpdate = true;
      });
    }, undefined, () => {
      // A missing layer is absent, not fatal: the rest of the output renders.
      s.inflight.delete(key);
      console.warn(`[ai3dskin] could not load ${key}`);
    });
  }

  /** The photo material's detail normal map is a LINEAR-space clone of the
   * `normal` atlas, so it cannot share that texture object. Idempotent; called
   * from both the atlas landing and the mesh hand-off, whichever is later. */
  private attachNormalMap(): void {
    const s = this.load_;
    const src = s?.textures.get('normal');
    if (!s || !src || !s.photoMat || s.normalMapClone) return;
    const nm = src.clone();
    nm.colorSpace = THREE.NoColorSpace;
    s.normalMapClone = nm;
    s.photoMat.normalMap = nm;
    s.photoMat.needsUpdate = true;
  }

  private loadFusedAtlas(slug: string): void {
    const urls = this.load_?.manifest.atlases?.[slug] as AtlasUrls | undefined;
    if (!urls) return;
    // `normal` must NOT be tiered: it is cloned into `photoMat.normalMap`, and
    // `Texture.clone()` copies `.image` by reference — an in-place upgrade
    // would sharpen the atlas and leave the clone on the preview forever.
    const t = slug === 'normal'
      ? tieredUrl(undefined, urls.full ?? urls.preview)
      : tieredUrl(urls.preview, urls.full);
    this.loadTexture(slug, t, {}, () => {
      if (slug === 'normal') this.attachNormalMap();
      this.applyIfWanted(slug);
      this.armViewSlots();
      this.maybePrewarm();
    });
  }

  private loadOverlay(slug: string): void {
    const url = this.load_?.overlayUrlBySlug.get(slug);
    // Analysis artifacts, not encoded atlases: no preview tier exists.
    if (url) {
      this.loadTexture(slug, { first: url, upgrade: null }, {}, () => {
        this.applyIfWanted(slug);
        this.maybePrewarm();
      });
    }
  }

  /** Pull `slug`'s atlas forward out of the deferred wave. */
  private ensureAtlas(slug: string): void {
    const s = this.load_;
    if (!s || s.textures.has(slug)) return;
    if (s.manifest.atlases?.[slug]) this.loadFusedAtlas(slug);
    else this.loadOverlay(slug);
  }

  /** Apply an atlas's layer once it lands — no-op until the materials exist
   * (an atlas can land before the mesh does; the mesh hand-off re-drives
   * this for the wanted slug). */
  private applyIfWanted(slug: string): void {
    const s = this.load_;
    if (!s?.mesh || !s.photoMat || !s.analysisMat) return;
    if (this.split_ && (slug === this.split_.a || slug === this.split_.b)) {
      this.applySplitNow();
      return;
    }
    if (slug === this.layer_ && this.appliedLayer !== slug) {
      this.applyLayer(slug, this.appliedLayer !== undefined);
    } else if (slug === 'rgb' && !this.isPhoto(this.layer_)) {
      // The analysis material's base is rgb at every opacity; re-run the plan
      // once it exists.
      this.applyOpacity(this.opacity_, this.layer_);
    }
  }

  /** Shader-compile prewarm. Three ties the compiled program to whether `.map`
   * is set and compiles that variant lazily, so the first switch to the
   * analysis material would stall on a compile. Render each material once,
   * with a real texture bound, into a throwaway 1×1 target the moment one
   * texture of each regime has loaded. */
  private maybePrewarm(): void {
    const s = this.load_;
    if (!s || s.prewarmed || !s.mesh || !s.photoMat || !s.analysisMat) return;
    const entries = [...s.textures.entries()].filter(([k]) => !k.startsWith('view:'));
    const photoTex = entries.find(([slug]) => this.isPhoto(slug))?.[1];
    const analysisTex = entries.find(([slug]) => !this.isPhoto(slug))?.[1];
    if (!photoTex || !analysisTex) return;
    s.prewarmed = true;

    const rt = new THREE.WebGLRenderTarget(1, 1);
    const prevTarget = this.renderer.getRenderTarget();
    const prevMaterial = s.mesh.material;
    const prevPhotoMap = s.photoMat.map;
    const prevAnalysisMap = s.analysisMat.map;
    // A hidden mesh is skipped by the renderer, so the program would never be
    // compiled — the prewarm has to see the mesh, held or not.
    const prevVisible = s.mesh.visible;
    s.mesh.visible = true;
    s.photoMat.map = photoTex;
    s.photoMat.needsUpdate = true;
    s.analysisMat.map = analysisTex;
    s.analysisMat.needsUpdate = true;
    this.renderer.setRenderTarget(rt);
    for (const mat of [s.photoMat, s.analysisMat]) {
      s.mesh.material = mat;
      this.renderer.render(this.scene, this.camera);
    }
    this.renderer.setRenderTarget(prevTarget);
    s.mesh.material = prevMaterial;
    s.mesh.visible = prevVisible;
    s.photoMat.map = prevPhotoMap;
    s.photoMat.needsUpdate = true;
    s.analysisMat.map = prevAnalysisMap;
    s.analysisMat.needsUpdate = true;
    rt.dispose();
  }

  // ---- view-dependent blending ----------------------------------------------

  private static readonly TEX_SLOTS = ['uViewTexA', 'uViewTexB', 'uViewTexC'] as const;
  private static readonly MASK_SLOTS = ['uViewMaskA', 'uViewMaskB', 'uViewMaskC'] as const;
  private static readonly OV_SLOTS = ['uViewTexA2', 'uViewTexB2', 'uViewTexC2'] as const;

  /** Fetch `slug`'s per-pose colour atlases, small tier first. `rgb` also
   * resolves through the legacy `full` field — one fetch either way. */
  private wantPoseColour(slug: string | null): void {
    const s = this.load_;
    if (!s || !slug) return;
    for (const pose of viewBlendPoses(s.manifest.view_atlases)) {
      const entry = s.manifest.view_atlases?.[pose];
      const urls = tieredUrl(
        entry?.modes_preview?.[slug],
        entry?.modes?.[slug] ?? (slug === 'rgb' ? entry?.full : undefined),
      );
      this.loadTexture(`view:${pose}:${slug}`, urls, {}, () => this.armViewSlots());
    }
  }

  /** Bind the per-pose coverage masks + directions once the view-blend uniform
   * block exists. Idempotent — a filled `dirs[i]` is the marker. */
  private bindPoseGeometry(): void {
    const s = this.load_;
    const vb = s?.viewBlend;
    if (!s || !vb) return;
    vb.poses.forEach((pose, i) => {
      if (vb.dirs[i]) return;
      const d = s.manifest.view_atlases?.[pose]?.dir;
      const wtex = s.textures.get(`view:${pose}:w`);
      if (!wtex || !d || d.length !== 3) return;
      vb.uniforms[SkinViewer.MASK_SLOTS[i]].value = wtex;
      vb.dirs[i] = new THREE.Vector3(d[0], d[1], d[2]).normalize();
      vb.loaded += 1;
    });
  }

  /** Point both slot sets at `slug`'s per-pose atlases from cache.
   *
   * PER SLOT, not all-or-nothing: a pose that has not arrived is seeded with
   * the layer's own FUSED atlas — exactly what the shader falls back to
   * anyway — so an unarrived slot is the identity and the first pose to land
   * can arm the render on its own. */
  private fillViewSlots(slug: string): { baseArmed: boolean; overlayArmed: boolean } {
    const s = this.load_;
    const vb = s?.viewBlend;
    if (!s || !vb || vb.poses.length === 0) return { baseArmed: false, overlayArmed: false };
    const plan = viewBlendSlots(slug, this.isPhoto);
    const fill = (
      want: string, slots: readonly string[], target: Record<string, { value: THREE.Texture }>,
    ): boolean => {
      const standIn = s.textures.get(want);
      let real = 0;
      for (let i = 0; i < vb.poses.length; i++) {
        const tex = s.textures.get(`view:${vb.poses[i]}:${want}`);
        if (tex) { target[slots[i]].value = tex; real += 1; }
        else if (standIn) target[slots[i]].value = standIn;
      }
      return real > 0;
    };
    return {
      baseArmed: fill(plan.base, SkinViewer.TEX_SLOTS,
        vb.uniforms as unknown as Record<string, { value: THREE.Texture }>),
      overlayArmed: plan.overlay === null
        ? true
        : fill(plan.overlay, SkinViewer.OV_SLOTS,
          vb.overlay as unknown as Record<string, { value: THREE.Texture }>),
    };
  }

  /** Re-point both slot sets at the wanted layer and decide what to arm.
   * Ramping UP is a crossfade (in the render loop); ramping DOWN is instant —
   * the reason to turn a slot set off is that it holds the wrong layer. */
  private armViewSlots(): void {
    const s = this.load_;
    const vb = s?.viewBlend;
    const slug = s?.viewWantSlug;
    if (!s || !vb || !slug || vb.poses.length === 0) return;
    if (this.split_) {
      // The split compares two FUSED atlases side by side; per-pose blending
      // would replace one half with the wanted layer's photographs.
      vb.uniforms.uViewBlendOn.value = 0;
      vb.overlay.uViewBlendOverlayOn.value = 0;
      vb.viewBlendTarget = 0;
      vb.overlayBlendTarget = 0;
      s.viewArmed = false;
      return;
    }
    const plan = viewBlendSlots(slug, this.isPhoto);
    const { baseArmed, overlayArmed } = this.fillViewSlots(slug);
    const on = baseArmed && vb.loaded > 0 ? 1 : 0;
    if (on === 0) vb.uniforms.uViewBlendOn.value = 0;
    vb.viewBlendTarget = on;
    const ovOn = plan.overlay !== null && overlayArmed && vb.loaded > 0 ? 1 : 0;
    if (ovOn === 0) vb.overlay.uViewBlendOverlayOn.value = 0;
    vb.overlayBlendTarget = ovOn;
    s.viewArmed = baseArmed && overlayArmed && vb.loaded > 0;
  }

  /** Repoint the view-blend slot sets at `slug`, fetching what is missing. */
  private loadViewLayer(slug: string): void {
    const s = this.load_;
    if (!s) return;
    const plan = viewBlendSlots(slug, this.isPhoto);
    s.viewWantSlug = slug;
    s.trustEligible = fusedTrustPlan(s.manifest.view_atlases, slug, this.isPhoto).eligible;
    s.holdFirstPaint = shouldHoldFirstPaint(s.manifest.view_atlases, slug, this.isPhoto);
    this.armViewSlots();
    this.wantPoseColour(plan.base);
    this.wantPoseColour(plan.overlay);
  }

  // ---- layers, opacity, split ------------------------------------------------

  private readonly isPhoto = (slug: string): boolean => {
    const g = this.load_?.groups.get(slug);
    return g ? g === 'photo' : PHOTO_LAYERS.includes(slug);
  };

  private groupOf(slug: string): LayerGroup {
    return this.isPhoto(slug) ? 'photo' : 'analysis';
  }

  /** Show `slug`. If its atlas has not landed yet the request is remembered
   * and applies the moment it does (and is superseded by any later request).
   * Turns the A/B split off. */
  setLayer(slug: string, opts: { fade?: boolean } = {}): void {
    this.layer_ = slug;
    if (this.split_) { this.split_ = null; this.setSplitUniform(-1); }
    this.ensureAtlas(slug);
    this.applyLayer(slug, opts.fade ?? true);
  }

  private applyLayer(slug: string, fade: boolean): void {
    const s = this.load_;
    const tex = s?.textures.get(slug);
    if (!s?.mesh || !tex || !s.photoMat || !s.analysisMat || !s.photoUniforms
        || !s.analysisUniforms) return;
    const toPhoto = this.isPhoto(slug);
    const mat = toPhoto ? s.photoMat : s.analysisMat;
    const uniforms = toPhoto ? s.photoUniforms : s.analysisUniforms;
    const sameMat = s.mesh.material === mat;
    const prevTex = (mat.map as THREE.Texture | null) ?? null;

    uniforms.uSplitX.value = -1;
    if (fade && sameMat && prevTex && prevTex !== tex) {
      uniforms.uMapB.value = tex;
      if (this.fadeRaf) cancelAnimationFrame(this.fadeRaf);
      const t0 = performance.now();
      const step = (now: number) => {
        if (this.load_ !== s) return;
        const f = Math.min(1, (now - t0) / CROSSFADE_MS);
        uniforms.uMixT.value = f;
        if (f < 1) {
          this.fadeRaf = requestAnimationFrame(step);
          return;
        }
        this.fadeRaf = undefined;
        if (fadeEndPlan(toPhoto).kind === 'setMapDirectly') {
          mat.map = tex;
          mat.needsUpdate = true;
          uniforms.uMixT.value = 0;
          uniforms.uMapB.value = null;
        } else {
          // ANALYSIS: hand back to the steady-state plan — see fadeEndPlan.
          this.applyOpacity(this.opacity_, slug);
        }
      };
      this.fadeRaf = requestAnimationFrame(step);
    } else {
      mat.map = tex;
      mat.needsUpdate = true;
      uniforms.uMixT.value = 0;
    }
    s.mesh.material = mat;
    this.appliedLayer = slug;
    this.loadViewLayer(slug);
    if (!toPhoto) this.applyOpacity(this.opacity_, slug);
    this.options.onLayerChange?.(slug);
  }

  /** Opacity of an analysis layer over the natural photo, 0..1. Photo layers
   * ignore it (they ARE the photo). */
  setOpacity(value: number): void {
    this.opacity_ = Math.min(1, Math.max(0, value));
    this.applyOpacity(this.opacity_, this.layer_);
  }

  /** ALWAYS routes through the two-texture mix, including at value===1 — the
   * threshold patch reads `texB_` as "the clinical sample" unconditionally,
   * and `mix(texA_, texB_, 1.0)` is exactly `texB_`. */
  private applyOpacity(value: number, slug: string): void {
    const s = this.load_;
    if (!s?.analysisUniforms || !s.analysisMat || this.isPhoto(slug) || this.split_) return;
    const rgb = s.textures.get('rgb');
    const own = s.textures.get(slug);
    if (!rgb || !own) return;
    const plan = computeOpacityMix(value);
    s.analysisMat.map = plan.map === 'rgb' ? rgb : own;
    s.analysisUniforms.uMapB.value = plan.uMapB === 'own' ? own : null;
    s.analysisUniforms.uMixT.value = plan.uMixT;
    // Compositing follows the LAYER: 0 crossfade · 1 alpha-over tinted by the
    // client · 2 alpha-over with the palette (an index map whose colours
    // encode the detector's subtype).
    const indexed = COLOURED_LAYER_SLUGS.has(slug);
    s.analysisUniforms.uLineOn.value = indexed ? 2 : LINE_LAYER_SLUGS.has(slug) ? 1 : 0;
    if (indexed && own.colorSpace !== THREE.NoColorSpace) {
      // NEAREST: bilinear between index 1 and index 3 invents index 2 — a
      // subtype nobody detected, along every boundary. LINEAR colour space:
      // the sRGB decode maps 4/255 to ~0.001, so `floor(r*255+0.5)` would read
      // every index as 0 and the layer would render empty with no error.
      own.magFilter = THREE.NearestFilter;
      own.minFilter = THREE.NearestFilter;
      own.generateMipmaps = false;
      own.anisotropy = 1;
      own.colorSpace = THREE.NoColorSpace;
      own.needsUpdate = true;
    }
    s.analysisMat.needsUpdate = true;
  }

  /** "Show severity ≥ t" on analysis layers: below-threshold texels fall back
   * to the natural photo. `null` turns the gate off. */
  setThreshold(t: number | null): void {
    const u = this.load_?.thresholdUniforms;
    if (!u) return;
    u.uThreshOn.value = t === null ? 0 : 1;
    u.uThresh.value = t ?? 0;
  }

  /** Colours (hex) for the indexed overlays, index 1..N, and which indices
   * are drawn. Absent `enabled` means all on — a filter nobody set must never
   * hide findings. */
  setLayerPalette(colours: readonly string[], enabled?: readonly boolean[]): void {
    this.palette = colours;
    this.paletteEnabled = enabled;
    this.writePalette();
  }

  private writePalette(): void {
    const u = this.load_?.analysisUniforms;
    if (!u) return;
    const pal = u.uPalette.value;
    const en = u.uEnabled.value;
    pal.fill(0);
    en.fill(0);
    for (let i = 0; i < Math.min(this.palette.length, LAYER_PALETTE_SLOTS); i++) {
      const [r, g, b] = hexToRgb01(this.palette[i]);
      pal[i * 3] = r; pal[i * 3 + 1] = g; pal[i * 3 + 2] = b;
      en[i] = this.paletteEnabled ? (this.paletteEnabled[i] ? 1 : 0) : 1;
    }
  }

  /** A/B split: `a` left of the divide, `b` right, `x` = 0..1 of the viewport
   * width. `a === null` turns it off. If EITHER side is an analysis layer,
   * both halves render through the unlit material (the clinical invariant
   * holds in split too). Per-pose view blending is suspended while the split
   * is on: it compares the two fused atlases. */
  setSplit(a: string | null, b?: string, x = 0.5): void {
    if (a === null || !b) {
      if (!this.split_) return;
      this.split_ = null;
      this.setSplitUniform(-1);
      this.appliedLayer = undefined;
      this.applyLayer(this.layer_, false);
      return;
    }
    this.split_ = { a, b, x: Math.min(1, Math.max(0, x)) };
    this.ensureAtlas(a);
    this.ensureAtlas(b);
    this.applySplitNow();
  }

  /** Move the divide without changing the layers. */
  setSplitPosition(x: number): void {
    if (!this.split_) return;
    this.split_.x = Math.min(1, Math.max(0, x));
    this.setSplitUniform(this.split_.x);
  }

  get split(): { a: string; b: string; x: number } | null {
    return this.split_ ? { ...this.split_ } : null;
  }

  private setSplitUniform(x: number): void {
    const s = this.load_;
    if (s?.photoUniforms) s.photoUniforms.uSplitX.value = x;
    if (s?.analysisUniforms) s.analysisUniforms.uSplitX.value = x;
  }

  private applySplitNow(): void {
    const s = this.load_;
    const sp = this.split_;
    if (!s?.mesh || !sp || !s.photoMat || !s.analysisMat || !s.photoUniforms
        || !s.analysisUniforms) return;
    const texA = s.textures.get(sp.a);
    const texB = s.textures.get(sp.b);
    if (!texA || !texB) return;          // applies when the second one lands
    const bothPhoto = this.isPhoto(sp.a) && this.isPhoto(sp.b);
    const mat = bothPhoto ? s.photoMat : s.analysisMat;
    const uniforms = bothPhoto ? s.photoUniforms : s.analysisUniforms;
    if (this.fadeRaf) { cancelAnimationFrame(this.fadeRaf); this.fadeRaf = undefined; }
    this.armViewSlots();                  // suspends view blending (split_ is set)
    if (s.viewBlend) s.viewBlend.uniforms.uFusedTrust.value = 1;
    mat.map = texA;
    uniforms.uMapB.value = texB;
    uniforms.uMixT.value = 0;
    uniforms.uLineOn.value = 0;
    uniforms.uSplitX.value = sp.x;
    mat.needsUpdate = true;
    s.mesh.material = mat;
  }

  // ---- lighting --------------------------------------------------------------

  /** Raking light: a world-locked grazing key light that brings out relief
   * (texture, wrinkles, scars) on the PHOTO layers. `angleDeg` is the
   * light's azimuth around the face in the pose presets' convention
   * (0 = front, negative = screen-left). Analysis layers are unlit and do not
   * change — by design. */
  setRakingLight(on: boolean, angleDeg = this.raking_.angleDeg): void {
    this.raking_ = { on, angleDeg };
    this.applyRakingNow();
  }

  get rakingLight(): { on: boolean; angleDeg: number } { return { ...this.raking_ }; }

  private applyRakingNow(): void {
    const fr = this.load_?.frame;
    if (this.raking_.on) {
      this.camera.remove(this.key);
      this.scene.add(this.key);
      const c = fr?.center ?? new THREE.Vector3();
      const r = fr?.radius ?? 1;
      // Grazing: well to the side, a little above, about 2.3 radii out.
      const p = orbitPositionFor(c, r * 2.3, this.raking_.angleDeg, 9);
      this.key.position.set(p.x, p.y, p.z);
      this.key.intensity = 3.2;
      this.hemi.intensity = 0.25;
    } else {
      this.scene.remove(this.key);
      this.camera.add(this.key);
      this.key.position.set(0.35, 0.4, 1);
      this.key.intensity = 2.2;
      this.hemi.intensity = 0.85;
    }
  }

  // ---- camera ------------------------------------------------------------------

  /** Reset to the default front framing (also bound to double-click). */
  readonly frameView = (): void => {
    const fr = this.load_?.frame;
    if (!fr) return;
    this.controls.target.copy(fr.center);
    this.camera.position.set(fr.center.x, fr.center.y, fr.center.z + fr.radius * FRAME_DIST_FACTOR);
    this.camera.up.set(0, 1, 0);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  };

  /** Fly to a pose preset. */
  setPose(pose: CameraPose, opts: { animate?: boolean } = {}): void {
    this.setCamera({ yaw: POSE_AZIMUTH_DEG[pose], pitch: 0, zoom: 1 }, opts);
  }

  /** Fly to an azimuth/elevation/zoom around the framed subject (the same
   * numbers `getCamera` and `onCameraChange` report). */
  setCamera(state: Partial<OrbitState>, opts: { animate?: boolean } = {}): void {
    const fr = this.load_?.frame;
    if (!fr) return;
    const cur = this.getCamera() ?? { yaw: 0, pitch: 0, zoom: 1 };
    const yaw = state.yaw ?? cur.yaw;
    const pitch = Math.max(-85, Math.min(85, state.pitch ?? cur.pitch));
    const zoom = state.zoom ?? cur.zoom;
    const p = orbitPositionFor(fr.center, orbitDistFor(fr.radius, zoom), yaw, pitch);
    this.tweenCameraTo(new THREE.Vector3(p.x, p.y, p.z), fr.center, opts.animate ?? true);
  }

  private tweenCameraTo(pos: THREE.Vector3, target: THREE.Vector3, animate: boolean): void {
    if (this.poseRaf) { cancelAnimationFrame(this.poseRaf); this.poseRaf = undefined; }
    const reduced = typeof matchMedia === 'function'
      && matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!animate || reduced) {
      this.camera.position.copy(pos);
      this.controls.target.copy(target);
      this.controls.update();
      return;
    }
    const startPos = this.camera.position.clone();
    const startTarget = this.controls.target.clone();
    const t0 = performance.now();
    const step = (now: number) => {
      const f = Math.min(1, (now - t0) / POSE_TWEEN_MS);
      const e = f < 0.5 ? 4 * f * f * f : 1 - (-2 * f + 2) ** 3 / 2; // easeInOutCubic
      this.camera.position.lerpVectors(startPos, pos, e);
      this.controls.target.lerpVectors(startTarget, target, e);
      this.controls.update();
      // Cleared on the last frame: `poseRaf` is what says the camera is STILL
      // MOVING, and the camera report is muted while it is.
      this.poseRaf = f < 1 ? requestAnimationFrame(step) : undefined;
    };
    this.poseRaf = requestAnimationFrame(step);
  }

  // ---- render loop -------------------------------------------------------------

  private startLoop(): void {
    if (this.renderRaf !== undefined || this.disposed) return;
    this.animate();
  }

  private stopLoop(): void {
    if (this.renderRaf === undefined) return;
    cancelAnimationFrame(this.renderRaf);
    this.renderRaf = undefined;
  }

  private readonly animate = (): void => {
    this.renderRaf = requestAnimationFrame(this.animate);
    this.controls.update();
    const s = this.load_;
    const fr = s?.frame;

    // Report the camera the USER left behind: past the threshold only, never
    // mid-tween (a programmatic fly-to is the host's instruction).
    if (fr && this.options.onCameraChange && this.poseRaf === undefined) {
      const now = this.getCamera();
      if (now && (!this.lastReported || orbitStatesDiffer(now, this.lastReported))) {
        this.lastReported = now;
        this.options.onCameraChange(now);
      }
    }

    const vb = s?.viewBlend;
    if (s && vb) {
      const dir = this.viewDirTmp.copy(this.camera.position).sub(this.controls.target)
        .applyQuaternion(vb.meshQuatInv).normalize();
      if (vb.loaded > 0) viewBlendWeights(dir, vb.dirs, vb.uniforms.uViewW.value);
      const yawDeg = yawFromFrontDeg(dir.x, dir.z);
      // The fused-trust gate is evaluated EVERY frame from live inputs — see
      // `fusedTrustNow` for why caching it is wrong.
      vb.uniforms.uFusedTrust.value = this.split_
        ? 1 : fusedTrustNow(s.trustEligible, vb.poses.length, vb.loaded, yawDeg);
      this.emitDisclosure(isFrontProjectionVisible(yawDeg));

      // Arm-up crossfade, wall-clock so it lasts CROSSFADE_MS at any refresh
      // rate. Only ever ramps UP here — see armViewSlots.
      const nowMs = performance.now();
      const dt = Math.min(64, nowMs - (this.lastFrameMs ?? nowMs));
      this.lastFrameMs = nowMs;
      const rise = dt / CROSSFADE_MS;
      const up = (u: { value: number }, target: number) => {
        if (u.value < target) u.value = Math.min(target, u.value + rise);
      };
      up(vb.uniforms.uViewBlendOn, vb.viewBlendTarget);
      up(vb.overlay.uViewBlendOverlayOn, vb.overlayBlendTarget);

      const mesh = s.mesh;
      if (mesh && !mesh.visible && canRevealFace({
        hold: s.holdFirstPaint,
        armed: s.viewArmed,
        yawDeg,
        deadlinePassed: nowMs >= s.revealAt,
      })) {
        mesh.visible = true;
      }
    }
    this.renderer.render(this.scene, this.camera);
  };

  private emitDisclosure(offAxis: boolean): void {
    const cb = this.options.onDisclosureChange;
    if (!cb) return;
    const coverage = this.getViewCoverage(this.split_ ? this.split_.b : this.layer_);
    const frontProjected = offAxis && (!coverage.viewDependent || this.split_ !== null);
    const key = `${frontProjected}|${coverage.missing.join(',')}|${coverage.poses.length}`;
    if (key === this.lastDisclosure) return;
    this.lastDisclosure = key;
    cb({ frontProjected, coverage });
  }

  // ---- lifecycle -----------------------------------------------------------------

  private resize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight || 480;
    // A zero-width container is a real state during first layout; sizing the
    // renderer to 0 makes the aspect 0 and renders nothing. Skip it and let
    // the observer call again with the settled size.
    if (w <= 0) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    const vw = w * this.renderer.getPixelRatio();
    const s = this.load_;
    if (s?.photoUniforms) s.photoUniforms.uViewportW.value = vw;
    if (s?.analysisUniforms) s.analysisUniforms.uViewportW.value = vw;
  }

  private setStatus(status: ViewerStatus, error?: string): void {
    this.status = status;
    this.options.onStatus?.(status, error);
  }

  private readonly onContextLost = (e: Event): void => {
    e.preventDefault();   // required, or the context can never be restored
    this.stopLoop();
    this.setStatus('error', 'WebGL context lost');
  };

  /** Release everything the current output allocated (mesh, materials,
   * every texture), keeping the renderer for the next `load()`. */
  private unload(): void {
    const s = this.load_;
    this.load_ = undefined;
    this.appliedLayer = undefined;
    this.lastDisclosure = undefined;
    this.lastReported = undefined;
    if (this.fadeRaf) { cancelAnimationFrame(this.fadeRaf); this.fadeRaf = undefined; }
    if (this.poseRaf) { cancelAnimationFrame(this.poseRaf); this.poseRaf = undefined; }
    if (!s) return;
    s.timers.forEach((t) => { window.clearInterval(t); window.clearTimeout(t); });
    if (s.root) this.scene.remove(s.root);
    s.textures.forEach((tex) => tex.dispose());
    s.textures.clear();
    s.skinLUT?.dispose();
    s.normalMapClone?.dispose();
    s.viewBlendDefaults.forEach((tex) => tex.dispose());
    s.mesh?.geometry.dispose();
    s.photoMat?.dispose();
    s.analysisMat?.dispose();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stopLoop();
    this.unload();
    this.ro.disconnect();
    this.controls.dispose();
    this.renderer.domElement.removeEventListener('dblclick', this.frameView);
    // BEFORE forceContextLoss, which fires `webglcontextlost` itself — left
    // attached, every normal teardown would report a GPU failure.
    this.renderer.domElement.removeEventListener('webglcontextlost', this.onContextLost);
    this.draco?.dispose();
    this.renderer.dispose();
    // Free the GPU context now rather than waiting on GC of the canvas —
    // matters most on Safari, where context reclaim otherwise lags.
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
    this.status = 'idle';
  }
}
