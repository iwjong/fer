import argparse
import time
from collections.abc import Sequence

import cv2

from .engine import EmotionEngine


WINDOW_TITLE = "iwjong FER Native"


def ordered_labels(value: str) -> tuple[str, ...]:
    labels = tuple(label.strip() for label in value.split(","))
    if not labels or any(not label for label in labels):
        raise argparse.ArgumentTypeError("provide non-empty comma-separated labels")
    return labels


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Native CUDA facial emotion inference")
    parser.add_argument("--model", required=True, help="ONNX model path")
    parser.add_argument("--labels", required=True, type=ordered_labels)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--detect-every", type=int, default=2)
    parsed = parser.parse_args(arguments)
    if parsed.camera < 0:
        parser.error("--camera must be zero or greater")
    for option in ("width", "height", "fps", "detect_every"):
        if getattr(parsed, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be at least 1")
    return parsed


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            break
        camera.release()
    else:
        raise RuntimeError(f"Camera {index} is unavailable")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, fps)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def main(arguments: Sequence[str] | None = None) -> None:
    options = parse_arguments(arguments)
    engine = EmotionEngine(options.model, options.labels)
    camera = open_camera(options.camera, options.width, options.height, options.fps)

    print(f"Camera backend: {camera.getBackendName()}")
    print(f"Inference provider: {engine.provider}")
    print("Press Q or Esc to quit")

    detections = []
    frame_index = 0
    shown_fps = 0.0
    previous_time = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Failed to read a camera frame")

            if frame_index % options.detect_every == 0:
                detections = engine.detect(frame)
            frame_index += 1

            for detection in detections:
                x, y, width, height = detection.box
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 210, 110), 2)
                caption = f"{detection.label} {detection.score:.0%}"
                cv2.putText(
                    frame,
                    caption,
                    (x, max(y - 10, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            now = time.perf_counter()
            current_fps = 1.0 / max(now - previous_time, 1e-6)
            shown_fps = current_fps if shown_fps == 0 else shown_fps * 0.9 + current_fps * 0.1
            previous_time = now
            cv2.putText(
                frame,
                f"FPS {shown_fps:.1f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 210, 110),
                2,
            )
            cv2.imshow(WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
