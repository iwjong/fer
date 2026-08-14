# iwjong FER Native

Windows-native real-time facial emotion inference with OpenCV and ONNX Runtime CUDA. Camera frames stay in the desktop process: there is no browser, web server, upload, or network stream.

## Status

The runtime source is an independent implementation built from the behavioral contract in `openspec/changes/rebuild-native-fer/` and released under the MIT License.

Model binaries are intentionally ignored. Do not publish a model until its owner, training data, label order, preprocessing, checksum, and redistribution permission are documented.

## Install

Requirements:

- Windows 10 or 11
- Python 3.11
- NVIDIA GPU, driver, CUDA, and cuDNN compatible with ONNX Runtime GPU
- Webcam
- Compatible ONNX model with NHWC input and normalized class-probability output

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

## Run

The ordered labels must exactly match the model's training/export order.

```powershell
.\.venv\Scripts\python.exe -m fer_native `
  --model .\saved_model\best_emotion_model.onnx `
  --labels Angry,Disgust,Fear,Happy,Neutral,Sad,Surprise
```

Press `Q` or `Esc` to close the native window. Useful options:

```text
--camera 0 --width 640 --height 480 --fps 30 --detect-every 2
```

Startup fails if CUDA is unavailable or the model/label contract is invalid. CPU fallback is deliberately disabled.

## Validation

The local model is ignored by Git but the harness uses it when present:

```powershell
$env:FER_MODEL = '.\saved_model\best_emotion_model.onnx'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
openspec validate rebuild-native-fer --strict
```

Synthetic inference does not prove camera behavior. A release candidate also requires a native camera run on the target Windows/NVIDIA machine.

## Distribution

Source code is provided under the MIT License. Models and datasets are not included. Their owners, training data, preprocessing, label order, checksums, and redistribution terms must be documented separately before distribution. Runtime dependencies retain the licenses listed in `THIRD_PARTY_NOTICES.md`.

Emotion estimates are probabilistic. Do not use them for identity, medical, employment, safety, or other high-impact decisions.
