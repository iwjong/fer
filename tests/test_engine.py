import os
import unittest
from pathlib import Path

import numpy as np

from fer_native import EmotionEngine
from fer_native.app import ordered_labels, parse_arguments


LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")


class WholeFrameDetector:
    def detectMultiScale(self, image, **_options):
        height, width = image.shape
        return np.array([[0, 0, width, height]])


class RuntimeHarness(unittest.TestCase):
    def test_arguments_reject_invalid_cadence(self):
        with self.assertRaises(SystemExit):
            parse_arguments(
                ["--model", "model.onnx", "--labels", "a,b", "--detect-every", "0"]
            )

    def test_cuda_model_contract_and_inference(self):
        model_path = Path(os.environ.get("FER_MODEL", "saved_model/best_emotion_model.onnx"))
        if not model_path.is_file():
            self.skipTest("set FER_MODEL to run the CUDA model harness")

        engine = EmotionEngine(model_path, LABELS, detector=WholeFrameDetector())
        result = engine.detect(np.zeros((480, 640, 3), dtype=np.uint8))

        self.assertEqual(engine.provider, "CUDAExecutionProvider")
        self.assertEqual(len(result), 1)
        self.assertIn(result[0].label, LABELS)
        self.assertEqual(result[0].box, (0, 0, 640, 480))

    def test_labels_preserve_training_order(self):
        self.assertEqual(ordered_labels("Angry, Happy,Neutral"), ("Angry", "Happy", "Neutral"))


if __name__ == "__main__":
    unittest.main()
