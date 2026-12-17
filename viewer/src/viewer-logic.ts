// SPDX-License-Identifier: Apache-2.0
/**
 * Pure, DOM/three-free decision logic for the viewer.
 *
 * Every decision that is easy to get subtly wrong — which layer goes in which
 * shader slot, whether a layer can be shown off-axis at all, what to fetch
 * first, where the camera is — lives here as plain functions over plain data.
 * `SkinViewer` calls these; it does not reimplement the decisions inline, so a
 * test against this file is a test of the viewer's real behaviour, not of a
 * parallel copy that can drift.
 */

// ---- opacity: what goes in which texture slot ------------------------------

export interface OpacityMixPlan {
  /** Which loaded texture becomes the material's base `.map` (texA_ in the
   * shader). ALWAYS 'rgb' — never the clinical texture directly, so the
   * threshold patch's `texB_` read stays meaningful at every opacity,
   * including 1.0. */
  map: 'rgb';
  /** Which loaded texture becomes `uMapB` (texB_ in the shader). ALWAYS the
   * layer's own atlas — NEVER null. A null `uMapB` samples as black, which
   * would let the severity-threshold gate pass every texel at 100% opacity. */
  uMapB: 'own';
  uMixT: number;
}

/** `mix(texA_, texB_, 1.0) === texB_` exactly, so routing opacity===1
 * through the same plan as every other value is visually identical to a
 * same-texture fast path — it just keeps the threshold gate honest. */
export function computeOpacityMix(value: number): OpacityMixPlan {
  return { map: 'rgb', uMapB: 'own', uMixT: value };
}

// ---- view-dependent blending: which layer goes in which slot set ----------

export interface ViewBlendSlotPlan {
  /** Layer whose per-pose atlases belong in the BASE slots (`texA_`). */
  base: string;
  /** Layer whose per-pose atlases belong in the OVERLAY slots (`texB_`), or
   * null when nothing should blend there. */
  overlay: string | null;
}

/** The base sample must mirror whatever the ACTIVE material keeps in `map`,
 * and the two materials differ:
 *
 *   - photo material (rgb/ppl/cpl/uv) — `map` IS the selected layer;
 *   - analysis material — `map` is always 'rgb' and the clinical layer sits
 *     in `uMapB` at every opacity (see computeOpacityMix).
 *
 * Getting this wrong is not subtle: feeding rgb photographs to the base slots
 * while PPL is selected renders the natural photo under a PPL label. Blending
 * only when slug === 'rgb' sidesteps that, but leaves every other layer
 * smeared at an angle. */
export function viewBlendSlots(
  slug: string,
  isPhotoLayer: (s: string) => boolean,
  baseOverride?: string | null,
): ViewBlendSlotPlan {
  return isPhotoLayer(slug)
    // A photo layer IS its own base; there is nothing to composite it over,
    // so an override here would replace the very thing being shown.
    ? { base: slug, overlay: null }
    : { base: baseOverride || 'rgb', overlay: slug };
}

// ---- view-dependent blending: does THIS layer actually have the pixels? ----
//
// When a layer has no per-pose atlas, the fused, FRONT-PRIMARY atlas is all
// there is to show. At the front that is exactly right. At a profile it is a
// front photograph stretched across the side of the head — a hard vertical
// tear on the rear cheek, on whichever layer happens to lack per-pose atlases
// in this output. The viewer must say so rather than present a front
// projection as if it were a side view: never a gate (the layer is still
// readable, and head-on it is fully correct), always a disclosure.

/** One pose slot's entry in `manifest.view_atlases`. */
export interface ViewAtlasPoseEntry {
  full?: string | null;
  weight?: string | null;
  /** 1024² tier of `weight`, absent when the bake did not write one. */
  weight_preview?: string | null;
  dir?: number[];
  modes?: Record<string, string> | null;
  /** 1024² tier of `modes`. Coverage is judged on the FULL artifacts only
   * (`viewCoverageOf`): a preview alone is a tier, not a layer this bake can
   * serve. */
  modes_preview?: Record<string, string> | null;
}

export type ViewAtlasMap = Record<string, ViewAtlasPoseEntry | null | undefined>;

/** The pose slots the shader actually has, in the order the viewer fills
 * them — sorted keys, capped at the three `uViewTex{A,B,C}` uniforms. Both the
 * loader and the coverage predicate read this, so the disclosure can never
 * describe a different render than the one on screen. */
export function viewBlendPoses(viewAtlases: ViewAtlasMap | null | undefined): string[] {
  return Object.keys(viewAtlases ?? {}).sort().slice(0, 3);
}

export interface ViewCoverage {
  /** Pose slots in slot order. Empty means the output has no per-pose atlases
   * at all, so EVERY layer renders front-projected — a property of the
   * output, not of the selection. */
  readonly poses: readonly string[];
  /** The slugs whose per-pose atlases must all resolve for THIS selection to
   * render view-dependently: the base layer, plus the clinical overlay when
   * there is one (see {@link viewBlendSlots}). */
  readonly required: readonly string[];
  /** The subset of `required` this bake cannot serve at every pose. Non-empty
   * ⇒ what is on screen is a front-projected texture. */
  readonly missing: readonly string[];
  /** Every required slug resolves at every pose slot. */
  readonly viewDependent: boolean;
}

/**
 * Analysis overlays that are view-correct WITHOUT a per-pose atlas, and so
 * must never be gated. Each of these is painted per pose by the analysis
 * stage: every pose's detections are looked up through that pose's OWN UV
 * field, so what sits on the side of the atlas came from the side photograph,
 * not from a front projection. Gating them would do the opposite of the
 * gate's purpose — every spot would vanish at the profile presets, exactly
 * where the cheek detections live.
 *
 * `overlay_wrinkle_lines` is NOT here: the lines are traced on the fused
 * atlas itself, which IS front-primary.
 */
export const VIEW_CORRECT_OVERLAY_SLUGS: ReadonlySet<string> = new Set([
  'overlay_brown_spots', 'overlay_uv_spots', 'overlay_red_areas',
]);

/**
 * Whether the selected layer will actually blend by viewing angle on this
 * output, and which slugs are missing if not.
 *
 * A pose slot counts for a slug only when it can contribute BOTH the colour
 * and the geometry: `modes[slug]` (or, for `rgb`, the legacy `full`) AND the
 * shared `weight` + 3-component `dir`. The weight map and direction are what
 * `viewBlendWeights` needs to mix the slots at all — a pose carrying colour
 * with no geometry contributes nothing, so counting it as covered would
 * report a view-dependent render that never happens.
 */
export function viewCoverageOf(
  viewAtlases: ViewAtlasMap | null | undefined,
  slug: string,
  isPhotoLayer: (s: string) => boolean,
): ViewCoverage {
  const poses = viewBlendPoses(viewAtlases);
  const plan = viewBlendSlots(slug, isPhotoLayer);
  const required = plan.overlay === null ? [plan.base] : [plan.base, plan.overlay];

  const poseServes = (pose: string, want: string): boolean => {
    const entry = viewAtlases?.[pose];
    if (!entry?.weight || (entry.dir?.length ?? 0) !== 3) return false;
    // Scattered per pose through this pose's own UV field — served by
    // construction, with no atlas of its own to look for.
    if (VIEW_CORRECT_OVERLAY_SLUGS.has(want)) return true;
    if (entry.modes?.[want]) return true;
    // `full` is the natural layer under an older name, so it resolves `rgb`
    // and nothing else.
    return want === 'rgb' && !!entry.full;
  };

  const missing = poses.length === 0
    ? required
    : required.filter((want) => !poses.every((pose) => poseServes(pose, want)));

  return { poses, required, missing, viewDependent: missing.length === 0 };
}

// ---- the other half: what the viewer DOES about a front-projected layer ---
//
// Disclosing a smear does not stop a reader reading it. A layer with no
// per-pose atlas is served from the FUSED atlas, and the fusion is
// front-primary (`ai3dskin/texturing/photoproject.py`), so past some angle the
// picture is a front photograph wrapped round the side of the head. Turn away
// far enough and it stops being a picture of what you are looking at, and the
// honest render is no layer at all.
//
// WHOLE-LAYER, NOT PER TEXEL. It is possible to work out per texel which pose
// the fused atlas holds — the bake's rule is a few lines of arithmetic over
// the same weight maps the viewer already loads. It renders as a jigsaw: the
// front camera's coverage boundary is a z-buffer silhouette, polygonal and a
// few texels wide, so "trusted" and "not trusted" meet along a hard ragged
// tear down the cheek. Blurring the boundary is worse again — the atlas is UV
// islands, and any kernel wide enough to soften a silhouette reaches across an
// island edge and drags in an unrelated part of the face. viewer-shading §3a
// keeps the details.
//
// So the layer fades as ONE THING, on yaw, which is smooth by construction and
// costs one uniform. A coherent absence the reader can act on beats a
// measured mosaic they cannot read.

export interface FusedTrustPlan {
  /** This output has no per-pose atlas for the layer on screen, so all there
   * is to show off-axis is the front-primary fused atlas — fade it out as the
   * camera turns away.
   *
   * MANIFEST-ONLY, ON PURPOSE. It is a property of the bake and the slug and
   * nothing else, so it cannot be invalidated by anything that happens after
   * it is computed. Everything that CAN change while the face is on screen —
   * how many pose atlases have landed, where the camera is — is a parameter of
   * `fusedTrustNow` instead, evaluated in the frame that spends it. */
  readonly eligible: boolean;
  /** The layer actually on screen — the clinical overlay when there is one. */
  readonly displayed: string;
}

/**
 * Whether the selected layer is one this output can only show front-projected.
 *
 * Two conditions, both read straight off the manifest:
 *   1. the layer on screen is one this bake has NO per-pose atlas for — a
 *      properly baked layer is view-correct at every angle and must not be
 *      touched (and `viewCoverageOf` counts the per-pose-scattered overlays,
 *      `VIEW_CORRECT_OVERLAY_SLUGS`, as served);
 *   2. the natural layer itself blends, so there is a view-correct picture
 *      left underneath once the layer goes.
 */
export function fusedTrustPlan(
  viewAtlases: ViewAtlasMap | null | undefined,
  slug: string,
  isPhotoLayer: (s: string) => boolean,
): FusedTrustPlan {
  const slots = viewBlendSlots(slug, isPhotoLayer);
  const displayed = slots.overlay ?? slots.base;
  const coverage = viewCoverageOf(viewAtlases, slug, isPhotoLayer);
  const natural = viewCoverageOf(viewAtlases, 'rgb', isPhotoLayer);
  return {
    eligible: natural.viewDependent && coverage.missing.includes(displayed),
    displayed,
  };
}

/**
 * How much of a front-projected layer to show, right now. The whole gate.
 *
 * EVALUATE THIS EVERY FRAME. Every argument but `eligible` is live state.
 * Caching the answer at layer-switch time is the obvious mistake: the pose
 * atlases have not landed yet, so the gate resolves to "off", nothing
 * recomputes it when they do, and a clinical layer stays painted across the
 * whole side of the head for the rest of the session. Recomputing it is three
 * comparisons.
 *
 * Fails open — 1 is "show the layer exactly as before", so an output with no
 * view atlases, a still-loading one, and a properly baked one all render bit
 * for bit as they would with no gate at all.
 */
export function fusedTrustNow(
  eligible: boolean,
  posesTotal: number,
  posesLoaded: number,
  yawDeg: number,
): number {
  // Poses still arriving: `viewAtlases` describes a bake the viewer cannot see
  // yet, and fading toward a base sample that has not loaded would replace one
  // wrong picture with a worse one.
  if (!eligible || posesTotal === 0 || posesLoaded !== posesTotal) return 1;
  return fusedTrustAtYaw(yawDeg);
}

/** Degrees off the mesh's own front axis for a camera direction ALREADY in
 * mesh-local space (`camera.position - controls.target`, rotated by the
 * inverse mesh quaternion — the exact vector the render loop already computes
 * for `viewBlendWeights`). 0 at the front, ±90 at a profile; the sign
 * convention matches `POSE_AZIMUTH_DEG`. */
export function yawFromFrontDeg(x: number, z: number): number {
  return (Math.atan2(x, z) * 180) / Math.PI;
}

/** Past this many degrees off front, a front-projected texture is visibly
 * stretched. Deliberately inside the three-quarter presets (±35°) so the ¾
 * presets trip it — the smear is already obvious there, and a threshold set
 * at the profile angle would stay silent through the angle most reviews use. */
export const FRONT_PROJECTION_YAW_DEG = 30;

/** Whether the camera is far enough off-axis for a front-projected texture to
 * misrepresent what it is showing. Head-on there is nothing to disclose: the
 * fused atlas IS the front photograph, so warning there would be noise. */
export function isFrontProjectionVisible(yawDeg: number): boolean {
  return Math.abs(yawDeg) >= FRONT_PROJECTION_YAW_DEG;
}

/** Yaw band over which a front-projected layer fades from fully shown to gone.
 *
 * It starts where the disclosure ends, not where it begins. The disclosure
 * fires from FRONT_PROJECTION_YAW_DEG because that is where a smear becomes
 * VISIBLE, and a disclosure is free; taking the layer away is not. So the
 * layer survives the whole disclosed band intact and only starts going once
 * the front camera's own incidence passes 45°, where its texel density on the
 * visible cheek has dropped by half and keeps halving. By 75° the surface you
 * are looking at is near-tangent to the front camera and the stretch is
 * unbounded.
 *
 * These are MESH-LOCAL degrees (the argument is `yawFromFrontDeg` of the
 * camera direction rotated into the mesh's own frame), which is the same space
 * as `POSE_AZIMUTH_DEG`: the ¾ preset (35°) sits below the ramp, fully intact,
 * and the profile preset (80°) above it, fully gone.
 *
 * Between the two the render is fading and the disclosure is up, which is the
 * intended reading order: told first, then shown. */
export const FUSED_TRUST_YAW_RAMP: readonly [number, number] = [45, 75];

/** How much of a front-projected layer to show at this yaw — 1 head-on,
 * 0 at a profile. Smooth (smoothstep) on purpose: this multiplies the layer as
 * a whole, so any kink here is a kink the eye sees while orbiting. */
export function fusedTrustAtYaw(yawDeg: number): number {
  const [lo, hi] = FUSED_TRUST_YAW_RAMP;
  const t = Math.min(Math.max((Math.abs(yawDeg) - lo) / (hi - lo), 0), 1);
  return 1 - t * t * (3 - 2 * t);
}

// ---- load order: what the view on screen actually needs -------------------
//
// A full output carries a dozen or more 4096² atlases (~67 MB of VRAM each
// once decoded) plus three per-pose sets. Fetched all at once, the layers
// nobody has opened share the pipe with — and can finish ahead of — the few
// images the current view cannot render without, and the face on screen sits
// front-projected for seconds while it waits. So the first thing the loader
// has to know is which slugs the CURRENT view needs. Everything else waits.

export interface AtlasLoadPlan {
  /** Fused atlases the view on screen cannot render without. */
  readonly critical: readonly string[];
  /** Every other fused atlas — fetched once `critical` has settled. */
  readonly deferred: readonly string[];
  /** `analysis_overlays` slugs in each wave, same rule. */
  readonly criticalOverlays: readonly string[];
  readonly deferredOverlays: readonly string[];
}

/**
 * Which fused atlases wave 1 fetches, and which wait.
 *
 * `rgb` is always critical and is always FIRST: it is the analysis material's
 * `map` at every opacity (see {@link computeOpacityMix}), the photo material's
 * default layer, and the base sample every view blend mixes against. A wave
 * plan that dropped it would leave the analysis regime with nothing to paint.
 *
 * The selected layer is the only other one the current frame reads. Deferring
 * the rest is safe by construction: a layer selected during wave 1 is
 * remembered as pending and applies the moment its atlas arrives.
 */
export function atlasLoadPlan(
  atlasSlugs: readonly string[],
  overlaySlugs: readonly string[],
  layer: string,
): AtlasLoadPlan {
  const has = (s: string) => atlasSlugs.includes(s);
  const critical = ['rgb', layer].filter((s, i, a) => has(s) && a.indexOf(s) === i);
  const criticalOverlays = overlaySlugs.includes(layer) ? [layer] : [];
  return {
    critical,
    deferred: atlasSlugs.filter((s) => !critical.includes(s)),
    criticalOverlays,
    deferredOverlays: overlaySlugs.filter((s) => !criticalOverlays.includes(s)),
  };
}

export interface TieredUrl {
  /** Fetch this first — the smallest tier the manifest offers. */
  readonly first: string | null;
  /** Then upgrade the SAME texture object to this, in place. `null` when the
   * first fetch was already the full-resolution artifact. */
  readonly upgrade: string | null;
}

/**
 * Two-tier fetch for one atlas slot.
 *
 * A 4096² atlas is megabytes; its 1024² preview is ~100 KB. The preview is
 * the SAME pixels through the SAME UVs, so binding it first and swapping the
 * image in place later is a sharpen, never a change of picture — unlike the
 * fused→view-dependent step, which genuinely is a different photograph.
 *
 * Degrades to a single full-resolution fetch when the output offers no small
 * tier, so the tiering is purely additive.
 */
export function tieredUrl(
  small: string | null | undefined,
  full: string | null | undefined,
): TieredUrl {
  if (small && full && small !== full) return { first: small, upgrade: full };
  return { first: small || full || null, upgrade: null };
}

// ---- first paint: do not show a picture we know is about to be replaced ----
//
// The fused atlas is front-primary, so head-on it IS the photograph and there
// is nothing to wait for. Off-axis it is not, and painting it for the second
// or two before the per-pose atlases land produces a visible two-step
// ("it renders wrong, then corrects itself"). Holding the mesh for that window
// costs a fraction of a second at the end of a multi-second load and buys a
// single, correct first render.
//
// Bounded three ways, so this can never be the reason a face fails to appear:
// it only arms when a better picture is genuinely coming (`shouldHoldFirstPaint`
// reads the manifest, not load progress), it opens the moment the camera is
// head-on, and it opens on a deadline regardless.

/** Whether THIS output has a view-dependent render coming for `slug` at all.
 * If not, the fused atlas is the final picture and must be shown immediately —
 * holding would be waiting for something that never arrives. */
export function shouldHoldFirstPaint(
  viewAtlases: ViewAtlasMap | null | undefined,
  slug: string,
  isPhotoLayer: (s: string) => boolean,
): boolean {
  return viewCoverageOf(viewAtlases, slug, isPhotoLayer).viewDependent;
}

/** Whether the mesh may be shown right now. */
export function canRevealFace(params: {
  /** {@link shouldHoldFirstPaint} for the layer being shown. */
  hold: boolean;
  /** At least one pose slot now carries a real per-pose atlas for every slot
   * set this layer reads (base, plus the clinical overlay when there is one). */
  armed: boolean;
  /** Mesh-local yaw off the front axis — the same value the render loop feeds
   * the fused-trust gate. */
  yawDeg: number;
  deadlinePassed: boolean;
}): boolean {
  if (!params.hold || params.armed || params.deadlinePassed) return true;
  return !isFrontProjectionVisible(params.yawDeg);
}

/** How long the first paint may be held. Long enough to cover the per-pose
 * fetch on an ordinary connection once the wave plan above is in force, short
 * enough that a stalled atlas costs a beat rather than the render. */
export const FIRST_PAINT_HOLD_MS = 1200;

// ---- crossfade terminal state ---------------------------------------------

export interface FadeEndPlan {
  /** Set `mat.map` to the newly selected atlas and clear the mix. Correct ONLY
   * where the base sample is the selected layer — i.e. the photo material. */
  kind: 'setMapDirectly' | 'restoreOpacityPlan';
}

/** What the crossfade's final frame must leave behind.
 *
 * The fade is a transient. Ending it by setting `map=<layer>, uMapB=null,
 * uMixT=0` looks right for the analysis material only while `texA_` is that
 * layer's own atlas. Once the base sample is a view-dependent blend of the RGB
 * atlases, that terminal state renders the NATURAL PHOTO under the clinical
 * layer's label — on any analysis→analysis switch, the only path that
 * crossfades (switching materials skips the fade).
 *
 * So the analysis material must hand back to `computeOpacityMix` instead. */
export function fadeEndPlan(isPhotoLayer: boolean): FadeEndPlan {
  return { kind: isPhotoLayer ? 'setMapDirectly' : 'restoreOpacityPlan' };
}

// ---- the camera as ONE set of numbers ---------------------------------------
//
// Pose presets, a readout and a programmatic "look from here" must all speak
// the same angle space, or a saved angle reopens somewhere else. Everything
// below defines that one space — the camera's real azimuth, elevation and zoom
// around the framed subject — as pure math, so the viewer can REPORT it and a
// host can DRIVE it through the same functions.

export type CameraPose =
  | 'front' | 'threequarter_left' | 'threequarter_right'
  | 'profile_left' | 'profile_right';

export const CAMERA_POSES: readonly CameraPose[] = [
  'front', 'threequarter_left', 'threequarter_right', 'profile_left', 'profile_right',
];

/** Azimuth around the framed subject, degrees from front (0). Sign is our
 * own screen-left/screen-right convention. These are the camera's numbers and
 * the same mesh-local degrees the off-axis gate above uses. */
export const POSE_AZIMUTH_DEG: Record<CameraPose, number> = {
  front: 0,
  threequarter_left: -35,
  threequarter_right: 35,
  profile_left: -80,
  profile_right: 80,
};

/** Camera distance from the framed centre, as a multiple of the frame
 * radius, at zoom 1 — the distance the default framing places the camera at. */
export const FRAME_DIST_FACTOR = 1.9;

export interface Vec3Like { x: number; y: number; z: number }

export interface OrbitState {
  /** Azimuth, degrees from front; positive = camera toward screen-right. */
  yaw: number;
  /** Elevation, degrees above the subject's horizon; positive = camera above. */
  pitch: number;
  /** `frame distance / actual distance` — 1 at the default framing, >1 closer. */
  zoom: number;
}

/** Where the camera is, relative to what it orbits. `dist` comes back too so
 * a caller with no frame radius can still reason about zoom. */
export function orbitAnglesOf(
  position: Vec3Like, target: Vec3Like,
): { yaw: number; pitch: number; dist: number } {
  const dx = position.x - target.x;
  const dy = position.y - target.y;
  const dz = position.z - target.z;
  const dist = Math.hypot(dx, dy, dz);
  if (dist === 0) return { yaw: 0, pitch: 0, dist: 0 };
  const horiz = Math.hypot(dx, dz);
  return {
    yaw: yawFromFrontDeg(dx, dz),
    pitch: (Math.atan2(dy, horiz) * 180) / Math.PI,
    dist,
  };
}

/** Inverse of `orbitAnglesOf`: the position `dist` away from `center` at the
 * given azimuth/elevation. `orbitAnglesOf(orbitPositionFor(c, d, y, p), c)`
 * is `{y, p, d}` to floating-point precision for |p| < 90. */
export function orbitPositionFor(
  center: Vec3Like, dist: number, yaw: number, pitch: number,
): Vec3Like {
  const ya = (yaw * Math.PI) / 180;
  const pa = (pitch * Math.PI) / 180;
  const horiz = dist * Math.cos(pa);
  return {
    x: center.x + Math.sin(ya) * horiz,
    y: center.y + Math.sin(pa) * dist,
    z: center.z + Math.cos(ya) * horiz,
  };
}

/** Zoom for a camera `dist` away from a subject of `frameRadius`. */
export function orbitZoomOf(frameRadius: number, dist: number): number {
  if (!(frameRadius > 0) || !(dist > 0)) return 1;
  return (frameRadius * FRAME_DIST_FACTOR) / dist;
}

/** Distance for a zoom — the other direction of `orbitZoomOf`. */
export function orbitDistFor(frameRadius: number, zoom: number): number {
  return (frameRadius * FRAME_DIST_FACTOR) / Math.max(zoom, 1e-6);
}

/** Report threshold. The viewer reports a camera change only past these —
 * the quarter-degree is well under anything a readout prints and well over
 * float noise, so orbiting does not emit a fresh event per frame of damping. */
export const ORBIT_EPS_DEG = 0.25;
export const ORBIT_EPS_ZOOM = 0.005;

export function orbitStatesDiffer(a: OrbitState, b: OrbitState): boolean {
  return Math.abs(a.yaw - b.yaw) >= ORBIT_EPS_DEG
    || Math.abs(a.pitch - b.pitch) >= ORBIT_EPS_DEG
    || Math.abs(a.zoom - b.zoom) >= ORBIT_EPS_ZOOM;
}

/** Round for a readout or URL: a tenth of a degree and a thousandth of zoom,
 * so state advances on a fixed grid rather than a fresh float per frame. */
export function roundOrbit(s: OrbitState): OrbitState {
  return {
    yaw: Math.round(s.yaw * 10) / 10,
    pitch: Math.round(s.pitch * 10) / 10,
    zoom: Math.round(s.zoom * 1000) / 1000,
  };
}
