from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]


class EmotionEngine:
    def __init__(self, model_path: str | Path, labels: Sequence[str], detector=None):
        model_path = Path(model_path).expanduser().resolve()
        self.labels = tuple(label.strip() for label in labels)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if not self.labels or any(not label for label in self.labels):
            raise ValueError("Labels must be a non-empty ordered list")

        ort.preload_dlls(directory="")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable")
        try:
            self.session = ort.InferenceSession(
                str(model_path), providers=["CUDAExecutionProvider"]
            )
        except Exception as error:
            raise RuntimeError(f"Unable to create a CUDA inference session: {error}") from error
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA must be the primary inference provider")

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("The model must have exactly one input and one output")

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        input_shape = inputs[0].shape
        output_shape = outputs[0].shape
        if (
            len(input_shape) != 4
            or input_shape[3] not in (1, 3)
            or any(not isinstance(size, int) or size < 1 for size in input_shape[1:])
        ):
            raise ValueError(f"Expected a static NHWC image input, found {input_shape}")
        if not output_shape or not isinstance(output_shape[-1], int):
            raise ValueError(f"Expected a static class output, found {output_shape}")
        if output_shape[-1] != len(self.labels):
            raise ValueError(
                f"Model outputs {output_shape[-1]} classes but {len(self.labels)} labels were provided"
            )

        self.input_height, self.input_width, self.input_channels = input_shape[1:]
        self.detector = detector or cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
        if hasattr(self.detector, "empty") and self.detector.empty():
            raise RuntimeError("OpenCV's installed frontal-face cascade could not be loaded")

        warmup = np.zeros(
            (1, self.input_height, self.input_width, self.input_channels),
            dtype=np.float32,
        )
        self.session.run([self.output_name], {self.input_name: warmup})

    @property
    def provider(self) -> str:
        return self.session.get_providers()[0]

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a BGR frame with three channels")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raw_boxes = self.detector.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(40, 40)
        )
        boxes: list[tuple[int, int, int, int]] = []
        images: list[np.ndarray] = []
        for raw_box in raw_boxes:
            x, y, width, height = map(int, raw_box)
            face = frame[y : y + height, x : x + width]
            if face.size == 0:
                continue
            if self.input_channels == 3:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(face, (self.input_width, self.input_height))
            else:
                resized = cv2.resize(
                    gray[y : y + height, x : x + width],
                    (self.input_width, self.input_height),
                )[:, :, None]
            images.append(resized.astype(np.float32) / 255.0)
            boxes.append((x, y, width, height))

        if not images:
            return []

        scores = self.session.run(
            [self.output_name], {self.input_name: np.stack(images)}
        )[0]
        if scores.shape != (len(boxes), len(self.labels)):
            raise RuntimeError(
                f"Unexpected model output shape {scores.shape}; expected {(len(boxes), len(self.labels))}"
            )

        detections = []
        for box, probabilities in zip(boxes, scores):
            class_index = int(np.argmax(probabilities))
            detections.append(
                Detection(self.labels[class_index], float(probabilities[class_index]), box)
            )
        return detections
