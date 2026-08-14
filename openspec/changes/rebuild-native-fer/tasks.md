## 1. Provenance and contract

- [x] 1.1 Audit Git history, author configuration, license files, model shape, and requested tool availability.
- [x] 1.2 Define native runtime and public-release requirements.
- [x] 1.3 Validate all OpenSpec artifacts strictly.

## 2. Independent implementation

- [x] 2.1 Replace imported runtime files with the `fer_native` package and standard packaging metadata.
- [x] 2.2 Load OpenCV's installed cascade and validate CUDA, tensor shape, labels, camera arguments, and cleanup.
- [x] 2.3 Exclude model binaries and local tool metadata from public Git.

## 3. Harness and evidence

- [x] 3.1 Add one deterministic inference harness using the local ONNX model and a fake detector.
- [x] 3.2 Run compilation, unit, dependency, OpenSpec, and diff checks.
- [x] 3.3 Run the native app on the actual CUDA GPU and camera and record provider, backend, and observed FPS.

## 4. Release handoff

- [x] 4.1 Document install, run, model contract, limitations, licenses, and first-release checklist.
- [x] 4.2 Receive explicit approval for the clean iwjong repository, initial commit, and push.
