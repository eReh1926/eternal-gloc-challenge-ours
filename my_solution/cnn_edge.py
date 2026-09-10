"""CNN-based edge detector using ONNX Runtime (already in Docker image).
Falls back to adaptive Canny if the ONNX model is not available."""

import cv2
import numpy as np
import os


class CNNEdgeDetector:
    def __init__(self, onnx_path: str):
        self.session = None
        if os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                self.session = ort.InferenceSession(
                    onnx_path, providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
            except Exception as e:
                print(f"WARNING: ONNX load failed ({e}), falling back to Canny.")
        else:
            print(f"INFO: No CNN model at {onnx_path}, using adaptive Canny.")

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if self.session is not None:
            return self._run_cnn(image)
        return self._adaptive_canny(image)

    def _run_cnn(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        blob = gray.astype(np.float32)[np.newaxis, np.newaxis] / 255.0
        out = self.session.run(None, {self.input_name: blob})[0]
        edges = out[0, 0]
        edges = cv2.normalize(edges, None, 0.0, 1.0, cv2.NORM_MINMAX)
        return (edges > 0.5).astype(np.float32)

    @staticmethod
    def _adaptive_canny(image: np.ndarray, sigma: float = 0.33) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        median = float(np.median(gray))
        lo = int(max(0, (1.0 - sigma) * median))
        hi = int(min(255, (1.0 + sigma) * median))
        return cv2.Canny(gray, lo, hi).astype(np.float32) / 255.0
