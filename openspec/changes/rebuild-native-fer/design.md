## Context

The working application already proves that ONNX Runtime CUDA and the MSMF camera backend can meet real-time needs on this machine, but its files and Git history descend from an unlicensed repository. The local 224x224 RGB model also does not match that repository's documented 48x48 grayscale training architecture, so its redistribution provenance is unresolved.

## Goals / Non-Goals

**Goals:**

- Independent, small Python package with native OpenCV capture and rendering.
- One inference owner that validates the model, labels, CUDA provider, and face batches.
- Reproducible tests plus target-machine GPU and camera evidence.
- Public source that excludes unverified models, datasets, copied cascades, and imported history.

**Non-Goals:**

- Browser, Streamlit, WebRTC, API server, or remote video processing.
- Model training, dataset redistribution, face identity recognition, or emotion-based decisions.
- Abstract detector/provider plugin systems before a second implementation exists.

## Decisions

- Use one `fer_native` package with an inference module and an application module; this is the smallest separation that keeps camera lifecycle out of model logic.
- Use `cv2.data.haarcascades` so OpenCV owns cascade installation and licensing.
- Require a model path and labels at startup; do not guess metadata that ONNX does not carry.
- Create the CUDA session before opening the camera so unsupported systems fail without acquiring video.
- Use standard `unittest` with a fake detector and the local ONNX model; no test framework dependency.
- Keep the current repository as a private migration workspace. Creating a clean iwjong remote or rewriting Git history requires explicit publication approval.

## Risks / Trade-offs

- Haar detection is lightweight but less robust than modern detectors; replace it only after measured failures justify another model.
- Mandatory CUDA excludes CPU-only systems by design.
- Labels remain a user-supplied contract until the model's training provenance is proven.
- Emotion output is probabilistic and unsuitable for medical, employment, safety, or identity conclusions.
