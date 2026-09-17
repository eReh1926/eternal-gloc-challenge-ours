"""Monocular-depth cross-modal matching (M2).

The camera sees the same geometry the LiDAR map holds, but the map is a sparse point cloud
and the image is dense. The standard trick (FreeReg, I2D-Loc, CMRNet) is to lift the image
into geometry with a pretrained depth estimator, then match depth-to-depth. This module is
the training-free core of that idea: a small pretrained depth model (DepthAnything-V2-small)
predicts a relative depth map from the image, and `depth_match_score` compares it to the
map's rendered depth at a candidate pose. The predicted depth is only defined up to scale +
shift, so the comparison uses Pearson correlation of predicted inverse depth against the
map's inverse depth -- invariant to both scale and shift.
"""

import numpy as np
import cv2
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_SIZE = 518  # DepthAnything-V2 native input


def load_session(model_path: str):
    """ONNX Runtime session for the depth model (CPU only, offline once the file is present)."""
    import onnxruntime as ort
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def predict_depth(session, image, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Relative inverse-depth map (higher = closer) at `size` x `size` for an RGB image.

    The image is squashed to a square, which is how DepthAnything is trained; the caller
    resizes the returned map back to the camera's aspect ratio when comparing."""
    inp_name = session.get_inputs()[0].name
    im = Image.fromarray(image).resize((size, size), Image.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    return session.run(None, {inp_name: x})[0][0]


def depth_match_score(pred_inv: np.ndarray, map_depth: np.ndarray, valid: np.ndarray,
                      highpass_px: float = 0.0, min_pixels: int = 100) -> float:
    """Pearson correlation between predicted inverse depth and the map's inverse depth.

    Both are "closer = larger"; the correlation is invariant to the scale and shift that make
    monocular depth only relative, so it is a fair comparison against metric map depth.

    `highpass_px > 0` subtracts a Gaussian low-pass before correlating, removing the shared
    near->far trend so the score reflects structure rather than the global depth profile."""
    if valid.sum() < min_pixels:
        return 0.0
    x = (1.0 / np.maximum(map_depth, 1e-3)).astype(np.float64)
    y = pred_inv.astype(np.float64)

    if highpass_px > 0:
        m = valid.astype(np.float32)
        xf = cv2.GaussianBlur(np.where(valid, x, 0.0).astype(np.float32), (0, 0), highpass_px)
        xw = cv2.GaussianBlur(m, (0, 0), highpass_px)
        x_lp = xf / np.maximum(xw, 1e-6)
        y_lp = cv2.GaussianBlur(y.astype(np.float32), (0, 0), highpass_px)
        x = x - x_lp
        y = y - y_lp

    xv = x[valid]
    yv = y[valid]
    if xv.std() < 1e-9 or yv.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(xv, yv)[0, 1])
