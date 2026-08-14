# FER Native

FER Native is a Windows application that shows real-time emotion estimates for faces in the webcam image. All processing occurs on the local computer. The application does not use a browser, a web server, or a network connection.

The application reads frames from the webcam with OpenCV. It finds faces with the OpenCV frontal-face cascade. It classifies each face with an ONNX model on the NVIDIA GPU through ONNX Runtime CUDA. It draws a box and an emotion label on each face.

## Requirements

- Windows 10 or Windows 11
- Python 3.11 or 3.12
- An NVIDIA GPU with a driver, CUDA, and cuDNN that ONNX Runtime GPU supports
- A webcam
- An ONNX emotion model (see "Model contract")

The repository does not include a model. The `.gitignore` file excludes model binaries by design.

## Install

1. Open PowerShell in the repository folder.
2. Create a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   ```

3. Install the application:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -e .
   ```

## Run

Give the model path and the labels, in order:

```powershell
.\.venv\Scripts\python.exe -m fer_native `
  --model .\saved_model\best_emotion_model.onnx `
  --labels Angry,Disgust,Fear,Happy,Neutral,Sad,Surprise
```

CAUTION: The label order must be the same as the label order used to train and export the model. If the order is different, the application shows incorrect emotions and gives no error.

To stop the application, press `Q` or `Esc`.

Optional settings:

| Option | Default | Function |
|---|---|---|
| `--camera` | `0` | Index of the webcam |
| `--width` | `640` | Frame width in pixels |
| `--height` | `480` | Frame height in pixels |
| `--fps` | `30` | Requested frame rate |
| `--detect-every` | `2` | Number of frames between face detections |

## Startup checks

When one of these conditions is true, the application stops at startup:

- The ONNX Runtime `CUDAExecutionProvider` is not available. CPU fallback is disabled by design.
- The model file does not exist.
- The model does not obey the model contract.
- The application cannot open the webcam.

## Model contract

The application accepts a model with these properties:

- One input with a static NHWC shape. The channel count is 1 (grayscale) or 3 (RGB).
- One output. The last dimension is the class count.
- A class count that is equal to the label count.

The application resizes each face to the model input size. It divides the pixel values by 255. It applies no other preprocessing. Make sure that the model expects this preprocessing.

## Tests

When the `FER_MODEL` environment variable points to a local model, the tests use that model:

```powershell
$env:FER_MODEL = '.\saved_model\best_emotion_model.onnx'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To validate the behavior specification in `openspec/changes/rebuild-native-fer/`:

```powershell
openspec validate rebuild-native-fer --strict
```

Synthetic tests do not prove webcam behavior. Before a release, also do a live webcam run on the target Windows computer with an NVIDIA GPU.

## License and limits

The source code is released under the MIT License. Third-party license notices are in `THIRD_PARTY_NOTICES.md`. Models and datasets are not included. Before you distribute a model, document its owner, training data, preprocessing, label order, checksum, and redistribution permission.

The emotion estimates are probabilistic. Do not use them for identity, medical, employment, safety, or other high-impact decisions.
