# Samples

There is no sample capture in this repository yet.

A sample will be added only when it is a capture of a person who has given
written, informed consent to its public release for this purpose (including
3D reconstruction and skin analysis), under a license stated next to it.
Until then:

- the test suite runs on synthetic data only (`tests/fixtures/`);
- to try the pipeline, use photos of yourself or of a person who has agreed,
  laid out as described in [`docs/USAGE.md`](../docs/USAGE.md#input-specification);
- to try the viewer without a GPU run, any GLB with UVs works:
  `VIEWER_SAMPLE_DIR=/path/to/folder npm run demo` in `viewer/` and open
  `/?glb=/sample/<file>.glb`.

Do not add photographs, meshes or textures of real people here through a pull
request.
