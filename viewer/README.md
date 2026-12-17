# @wedoskinclinic/ai-3d-skin-analysis-viewer

A standalone three.js viewer for the pipeline's output: one face mesh, many
texture layers (the device's photo modes, its computed maps, our own derived
maps, and the analysis overlays), two lighting regimes, per-pose
view-dependent blending, and honest disclosure when what is on screen is a
front photograph stretched over side geometry.

Framework-free TypeScript. No UI is rendered — the host owns every control and
every word on screen; `demo/` is a minimal plain-DOM host.

> Research software, not a medical device. Nothing this viewer shows is a
> diagnosis. See the repository's `docs/LIMITATIONS.md`.

## Quick start

```bash
npm install
npm run typecheck     # tsc, library + demo + configs
npm test              # pure-logic tests (node:test, Node >= 22.18)
npm run build         # dist/ai3dskin-viewer.js (ESM) + dist/types/*.d.ts
npm run demo          # Vite dev server for demo/
npm run demo:build    # static demo build in dist-demo/
```

### Running the demo on a run output

The demo serves a run's output folder at `/sample/`. Either point it at the
folder the CLI wrote:

```bash
VIEWER_SAMPLE_DIR=/path/to/run-output npm run demo
# open http://localhost:5173/?manifest=/sample/viewer_manifest.json
```

or copy the folder to `viewer/public/sample/` (git-ignored). A bare textured
mesh also works: `?glb=/sample/textures/mesh.glb`.

**No sample data ships with this package.** A run output is a picture of a
real person's face; never commit one. `public/sample/` is in `.gitignore` for
that reason, and `VIEWER_SAMPLE_DIR` exists so an output never has to be
copied into the repository at all.

## Use

```ts
import { SkinViewer } from '@wedoskinclinic/ai-3d-skin-analysis-viewer';

const viewer = new SkinViewer(document.getElementById('stage')!, {
  onDisclosureChange: (d) => banner.hidden = !d.frontProjected,
});
await viewer.load('/runs/r1/viewer_manifest.json');   // or { glbUrl: '…/mesh.glb' }

viewer.layers;                       // [{ slug, group: 'photo'|'analysis', label }]
viewer.setLayer('red');              // 200 ms crossfade; pending until its atlas lands
viewer.setOpacity(0.6);              // analysis layer over the natural photo
viewer.setPose('threequarter_left'); // front | threequarter_left/right | profile_left/right
viewer.setSplit('rgb', 'cpl', 0.5);  // A/B swipe; setSplit(null) turns it off
viewer.setSplitPosition(0.3);
viewer.setRakingLight(true, -76);    // grazing key light, azimuth in degrees
viewer.setThreshold(0.4);            // analysis texels below 0.4 show the photo
viewer.setLayerPalette(['#2e9e5b', '#d9a400', '#e8700f', '#d33a2c', '#7b3fa0']);
viewer.getViewCoverage('red');       // which layers have per-pose atlases
viewer.getCamera();                  // { yaw, pitch, zoom } — the same numbers setCamera takes
viewer.dispose();
```

`three` is a **peer dependency pinned to 0.185.x**: the skin-shading and
layer-blending patches anchor on three's shader chunk text, which moves between
releases. A mismatch degrades to stock shading with a console warning (or
throws, with `shaderPatchOptions.strict = true`, which the demo sets in dev).

### Options

| option | meaning |
|---|---|
| `background` | scene colour |
| `labels.layers`, `labels.poses` | override any default English label |
| `initialLayer` | first layer (default `rgb`) |
| `dracoDecoderPath` | serve three's Draco decoder from here to load Draco GLBs (the pipeline writes plain GLB, so this is off by default) |
| `firstPaintHoldMs` | how long the first paint may wait for the per-pose atlases (default 1200) |
| `onStatus`, `onLayerChange`, `onCameraChange`, `onDisclosureChange` | callbacks |

## Input contract: `viewer_manifest.json`

Written by the Python CLI next to a run's outputs. **Every path is relative to
the manifest file's own URL.**

```json
{
  "format": "ai3dskin-viewer-manifest", "version": 1,
  "mesh": "textures/mesh.glb",
  "atlases": {"rgb": {"full": "textures/atlas_rgb.jpg", "preview": "textures/atlas_rgb_preview.jpg"}},
  "view_atlases": {"0": {"full": "…jpg", "weight": "…jpg", "dir": [0, 0, 1],
                         "modes": {"rgb": "…jpg"}, "modes_preview": {"rgb": "…jpg"},
                         "weight_preview": "…jpg"}},
  "coverage": "textures/coverage.png",
  "analysis": "analysis/analysis.json",
  "analysis_overlays": {"brown_spots": "analysis/overlay_brown_spots.png"},
  "layers": [{"slug": "rgb", "group": "photo"}, {"slug": "red", "group": "analysis"}]
}
```

- Only `mesh` is required. A GLB whose base-colour texture is the RGB atlas is
  a complete one-layer input; every atlas shares the mesh's UVs.
- `view_atlases` (≤ 3 poses used): per-pose atlases, a per-texel weight map
  and the pose's viewing direction in the mesh's frame. With them, each layer
  that has per-pose atlases blends by viewing direction.
- `analysis_overlays` (optional): atlas-space overlays keyed by concern name
  (`wrinkles`, `pores`, `wrinkle_lines`, `brown_spots`, `uv_spots`,
  `red_areas`), shown as `overlay_*` layers. `brown_spots`, `uv_spots` and
  `red_areas` are index maps (R = 1-based subtype, G = rim, A = coverage)
  coloured by the palette.
- `coverage` becomes a `coverage` layer (poses observing each texel).
- `layers[].group` decides the regime; unknown slugs default to `analysis`
  unless they are one of `rgb`, `cpl`, `ppl`, `uv`.
- A newer `version` than the viewer knows is refused, not guessed at.

## What the viewer does (and why)

- **Two regimes.** Photo layers render lit (physical material, pre-integrated
  skin LUT, detail normal map from the `normal` atlas when present). Analysis
  layers render **unlit with tone mapping off**: no light, tone curve or
  exposure may alter a clinical texel, so the raking light and orbiting leave
  them bit-identical.
- **Layer switches are uniform swaps** on two long-lived materials: no shader
  recompile, a 200 ms crossfade, and a one-off prewarm so the first switch to
  the analysis material does not stall.
- **Load order follows the view.** `rgb` and the selected layer load first
  (1024² preview, then the full atlas in place); every other layer waits until
  those settle.
- **View-dependent blending.** With per-pose atlases, every layer blends the
  capture photographs by viewing direction, so the side of the face shows the
  side photograph.
- **Front-projection gate + disclosure.** A layer without per-pose atlases is
  front-primary: past ±45° it fades out as one piece (gone by ±75°), and
  `onDisclosureChange` reports `frontProjected` from ±30°. Told first, then
  shown.
- **First-paint hold.** When a better (view-correct) picture is coming, an
  off-axis first paint waits up to 1.2 s for it rather than showing a picture
  that is about to be replaced.

## Kept vs dropped from the original in-house viewer

Kept (ported): both regimes and the skin LUT; crossfade/opacity/split/threshold
uniforms; per-pose view blending for base and overlay; the fused-trust gate and
the front-projection disclosure; wave-ordered, tiered atlas loading; the
first-paint hold; pose presets and the one-angle-space camera math; raking
light; indexed overlay palette; shader prewarm; context-loss handling.

Dropped:

| dropped | why |
|---|---|
| React component wrapper, controlled props | replaced by a framework-free class with setters/callbacks |
| In-house data hooks, API types, auth, signed-URL refresh | replaced by the static manifest contract |
| i18n, toasts, tooltips, icon set, built-in control chrome | the host owns all UI; labels are plain English and overridable |
| Annotation layer, treatment-map editor, measurement panel UI | clinic workflow features coupled to the in-house data model |
| 3D wrinkle tubes and lesion sprites (click-to-inspect) | depend on the in-house analysis API shapes and inspector UI; the rasterised overlays still render |
| Zone spotlight (fly-to-zone + dimming) | needs the zone-anchor table tied to the in-house mini-face asset |
| Watermark pass, presentation/guest/compare modes, still capture | product surfaces, not viewer core |
| Per-scan "base layer" override for analysis overlays | always the natural `rgb` photo here |
| KTX2 atlas loading | the pipeline writes JPEG/PNG; Draco stays available via `dracoDecoderPath` |
| Perf logging, disclosure chip for scale/eye-region policy | host concerns; the scale and quality facts are in the run's JSON outputs |

## Layout

```
src/
  SkinViewer.ts       the viewer class
  viewer-logic.ts     pure decisions (slots, coverage, gates, load order, camera math)
  viewer-shading.ts   shader patches (skin LUT, two-texture mix, view blend, trust gate, threshold)
  layers.ts           slug vocabulary, regimes, default labels and palette
  manifest.ts         manifest types, validation, URL resolution
  index.ts            public exports
demo/                 plain-DOM host (index.html, main.ts)
test/                 node:test suite for the pure logic
```

License: Apache-2.0 (see the repository's `LICENSE`). three.js is MIT.
