// SPDX-License-Identifier: Apache-2.0
/**
 * The viewer's input contract: `viewer_manifest.json`, written by the Python
 * CLI next to a run's outputs. Every path in it is RELATIVE TO THE MANIFEST
 * FILE'S OWN URL, so an output folder can be moved, zipped or served from
 * anywhere without rewriting it.
 *
 *   {
 *     "format": "ai3dskin-viewer-manifest", "version": 1,
 *     "mesh": "textures/mesh.glb",
 *     "atlases": {"rgb": {"full": "...jpg", "preview": "..._preview.jpg"}, ...},
 *     "view_atlases": {"0": {"full", "weight", "dir": [x,y,z], "modes", ...}},
 *     "coverage": "textures/coverage.png",
 *     "analysis": "analysis/analysis.json",
 *     "layers": [{"slug": "rgb", "group": "photo"}, ...]
 *   }
 *
 * Only `mesh` is required: a bare GLB whose base-colour texture is the RGB
 * atlas is a complete (single-layer) input.
 */

import type { ViewAtlasMap } from './viewer-logic';
import type { LayerGroup } from './layers';

export const MANIFEST_FORMAT = 'ai3dskin-viewer-manifest';
export const MANIFEST_VERSION = 1;

export interface AtlasUrls {
  full?: string | null;
  preview?: string | null;
}

export interface ManifestLayer {
  slug: string;
  group?: LayerGroup;
  label?: string;
}

export interface ViewerManifest {
  format?: string;
  version?: number;
  mesh: string;
  atlases?: Record<string, AtlasUrls | null> | null;
  view_atlases?: ViewAtlasMap | null;
  coverage?: string | null;
  analysis?: string | null;
  /** Optional atlas-space analysis overlays, `{concern name: url}` — see
   * `OVERLAY_NAME_TO_SLUG` for the names the viewer knows how to show. */
  analysis_overlays?: Record<string, string | null> | null;
  layers?: ManifestLayer[] | null;
}

export class ManifestError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ManifestError';
  }
}

/** Validate the shape we depend on. Strict about the one required field and
 * the format/version stamp, lenient about everything optional — an output
 * that lacks per-pose atlases or analysis is still a face worth showing. */
export function parseManifest(raw: unknown): ViewerManifest {
  if (!raw || typeof raw !== 'object') throw new ManifestError('manifest is not a JSON object');
  const m = raw as Record<string, unknown>;
  if (m.format !== undefined && m.format !== MANIFEST_FORMAT) {
    throw new ManifestError(`unexpected manifest format ${JSON.stringify(m.format)}`);
  }
  if (typeof m.version === 'number' && m.version > MANIFEST_VERSION) {
    // A newer writer may have changed meanings, not just added fields; refuse
    // rather than render something subtly wrong.
    throw new ManifestError(
      `manifest version ${m.version} is newer than this viewer supports (${MANIFEST_VERSION})`,
    );
  }
  if (typeof m.mesh !== 'string' || !m.mesh) throw new ManifestError('manifest has no "mesh"');
  return m as unknown as ViewerManifest;
}

/** Rewrite every relative path in the manifest to an absolute URL against
 * `baseUrl` (the manifest's own URL). Absolute URLs and `data:`/`blob:` URLs
 * pass through unchanged. */
export function resolveManifest(m: ViewerManifest, baseUrl: string): ViewerManifest {
  const r = (p: string | null | undefined): string | null =>
    (p ? new URL(p, baseUrl).toString() : null);
  const rMap = (o: Record<string, string | null | undefined> | null | undefined) =>
    (o ? Object.fromEntries(Object.entries(o).map(([k, v]) => [k, r(v) ?? ''])
      .filter(([, v]) => v)) as Record<string, string> : null);

  const atlases: Record<string, AtlasUrls> = {};
  for (const [slug, urls] of Object.entries(m.atlases ?? {})) {
    if (!urls) continue;
    atlases[slug] = { full: r(urls.full), preview: r(urls.preview) };
  }
  const view: ViewAtlasMap = {};
  for (const [pose, e] of Object.entries(m.view_atlases ?? {})) {
    if (!e) continue;
    view[pose] = {
      full: r(e.full),
      weight: r(e.weight),
      weight_preview: r(e.weight_preview),
      dir: e.dir,
      modes: rMap(e.modes),
      modes_preview: rMap(e.modes_preview),
    };
  }
  return {
    ...m,
    mesh: r(m.mesh)!,
    atlases,
    view_atlases: view,
    coverage: r(m.coverage),
    analysis: r(m.analysis),
    analysis_overlays: rMap(m.analysis_overlays),
  };
}

/** Fetch, validate and resolve a manifest. `url` may be relative to the page. */
export async function fetchManifest(url: string): Promise<ViewerManifest> {
  const abs = new URL(url, globalThis.location?.href).toString();
  const res = await fetch(abs);
  if (!res.ok) throw new ManifestError(`could not fetch manifest (${res.status}) at ${abs}`);
  return resolveManifest(parseManifest(await res.json()), abs);
}
