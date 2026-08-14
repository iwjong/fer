## Why

The current repository retains another author's Git history, naming, structure, and files without an explicit license. A public iwjong release needs an independently implemented native application with explicit runtime and asset-provenance contracts.

## What Changes

- Replace the imported source layout with a small installable Python package.
- Keep camera capture, rendering, and inference entirely local in a native OpenCV window.
- Require CUDA inference and reject silent CPU fallback.
- Load OpenCV's packaged face cascade instead of copying its XML into the repository.
- Keep model binaries out of public Git until ownership and redistribution rights are documented.
- Add one runnable harness covering preprocessing, labels, inference, and CUDA selection.

## Capabilities

### New Capabilities

- `native-fer-runtime`: Local camera capture, face detection, CUDA emotion inference, and native rendering.
- `release-provenance`: Public-release rules for source history, models, datasets, dependencies, and contributor identity.

### Modified Capabilities

None.

## Impact

The old `main`, `src`, and `ui` entry points, copied cascade files, training notebook, and model repair scripts leave the public source tree. The new package requires Python 3.11, OpenCV, NumPy, and ONNX Runtime GPU.
