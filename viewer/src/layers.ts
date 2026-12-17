// SPDX-License-Identifier: Apache-2.0
/**
 * Layer vocabulary: which slugs exist, which lighting regime renders them, and
 * the default English labels.
 *
 * Slugs are the pipeline's own (`ai3dskin/texturing/channelmap.py` MODES for the
 * device captures, the texture stage's derived maps, and the analysis stage's
 * overlays). The manifest's `layers[].group` wins when present; these tables
 * are the fallback for a manifest that does not say.
 */

/** Lit regime: the layer is a PHOTOGRAPH, so skin shading and the raking
 * light apply to it. */
export const PHOTO_LAYERS: readonly string[] = ['rgb', 'cpl', 'ppl', 'uv'];

/** Unlit regime — the CLINICAL INVARIANT: no light, no tone curve, no
 * exposure may alter one of these texels. Device-computed maps, our own
 * chromophore/material maps, and the analysis overlays. */
export const ANALYSIS_LAYERS: readonly string[] = [
  'red', 'brown', 'pigment', 'bw_texture', 'red_heat',
  'red_ours', 'brown_ours', 'spec', 'normal',
];

/** `manifest.analysis_overlays` is keyed by concern name (pipeline
 * vocabulary); each known one becomes an ADDITIONAL analysis-regime layer
 * under a stable `overlay_*` slug, selectable like any other layer. Unknown
 * names are simply absent — fail-open, never an error. */
export const OVERLAY_NAME_TO_SLUG: Readonly<Record<string, string>> = {
  wrinkles: 'overlay_wrinkles',
  pores: 'overlay_pores',
  // The traced wrinkle LINES rasterised into the UV atlas — sparse vector
  // geometry in atlas space, distinct from the dense ridge-response mask.
  wrinkle_lines: 'overlay_wrinkle_lines',
  // Every detected brown spot in its own shape, filled by subtype. Distinct
  // from the `brown` atlas (a continuous melanin map): this shows which
  // discrete spots the detector accepted.
  brown_spots: 'overlay_brown_spots',
  // Every detected UV spot in its own shape.
  uv_spots: 'overlay_uv_spots',
  // Erythema severity BANDS — distinct from the continuous `red` index.
  red_areas: 'overlay_red_areas',
};

/** Layers whose atlas is sparse COVERAGE rather than a full-coverage map, and
 * which therefore composite alpha-over instead of crossfading (see
 * `viewer-shading.ts`'s `uLineOn`). Crossfading a mostly-black line atlas dims
 * the whole face as the opacity slider rises, which is the opposite of what
 * "show me the wrinkles more strongly" means. */
export const LINE_LAYER_SLUGS: ReadonlySet<string> = new Set([
  'overlay_wrinkle_lines',
  'overlay_brown_spots',
  'overlay_uv_spots',
  // Sparse in the same sense even though erythema is a field: only texels
  // that cleared the mild floor are painted.
  'overlay_red_areas',
]);

/** Sparse layers that carry a subtype INDEX rather than a coverage mask the
 * client tints. They still composite alpha-over; their colour comes from the
 * palette (`SkinViewer.setLayerPalette`), so the classification the engine
 * made is never flattened into one tint. */
export const COLOURED_LAYER_SLUGS: ReadonlySet<string> = new Set([
  'overlay_brown_spots', 'overlay_uv_spots', 'overlay_red_areas',
]);

/** Default palette for the indexed overlays, index 1..5 = mild → severe.
 * A green → amber → orange → red → purple ramp, so the most severe band keeps
 * escalating past red instead of reading as just another warm hue. Hosts with
 * their own design system should pass their ramp to `setLayerPalette`. */
export const DEFAULT_SEVERITY_PALETTE: readonly string[] = [
  '#2e9e5b', '#d9a400', '#e8700f', '#d33a2c', '#7b3fa0',
];

/** Tint for the line layers (alpha-over, client-owned colour). */
export const DEFAULT_LINE_COLOR = '#39ff14';

export type LayerGroup = 'photo' | 'analysis';

export interface LayerInfo {
  slug: string;
  group: LayerGroup;
  label: string;
}

/** Plain-English labels. Override any of them through
 * `SkinViewerOptions.labels.layers`. */
export const DEFAULT_LAYER_LABELS: Readonly<Record<string, string>> = {
  rgb: 'Natural light',
  cpl: 'Cross-polarised',
  ppl: 'Parallel-polarised',
  uv: 'UV fluorescence',
  bw_texture: 'Texture (device map)',
  red: 'Red areas (device map)',
  pigment: 'Pigment (device map)',
  brown: 'Brown areas (device map)',
  red_heat: 'Redness heat map (device map)',
  // Relative, per-face-normalised maps — never absolute concentrations.
  red_ours: 'Haemoglobin (relative, ours)',
  brown_ours: 'Melanin (relative, ours)',
  spec: 'Specular (PPL − CPL)',
  normal: 'Surface detail (normal map)',
  overlay_wrinkles: 'Wrinkle response',
  overlay_pores: 'Pores',
  overlay_wrinkle_lines: 'Wrinkle lines',
  overlay_brown_spots: 'Brown spots',
  overlay_uv_spots: 'UV spots',
  overlay_red_areas: 'Red areas (bands)',
  // How many capture poses observed each texel (0–3). Unobserved texels are
  // inpainted and desaturated in every other layer; this shows where.
  coverage: 'Photo coverage',
};

export const DEFAULT_POSE_LABELS: Readonly<Record<string, string>> = {
  front: 'Front',
  threequarter_left: '¾ left',
  threequarter_right: '¾ right',
  profile_left: 'Profile left',
  profile_right: 'Profile right',
};

/** Parse `#rgb` / `#rrggbb` into 0..1 linear-agnostic components. Anything
 * else (named colours, CSS variables) falls back to mid grey: a canvas or a
 * shader cannot resolve a CSS variable, and a host passing one should resolve
 * it first. */
export function hexToRgb01(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return [0.5, 0.5, 0.5];
  let h = m[1];
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  const n = parseInt(h, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
