import os, json, numpy as np, onnxruntime as ort, cv2

class DeepLSD:
    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]

    def _preprocess(self, img_path: str) -> np.ndarray:
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
        return img

    def _infer(self, img: np.ndarray) -> list:
        outputs = self.session.run(self.output_names, {self.input_name: img})
        heatmap = outputs[0][0, 0]
        mask = (heatmap > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        lines = []
        for cnt in contours:
            if len(cnt) < 5:
                continue
            pts = cnt.squeeze()
            if pts.ndim != 2:
                continue
            mean = pts.mean(axis=0)
            cov = np.cov(pts.T)
            eigvals, eigvecs = np.linalg.eig(cov)
            direction = eigvecs[:, np.argmax(eigvals)]
            lines.append((mean, direction))
        return lines

    def dominant_yaw(self, img_path: str) -> float:
        img = self._preprocess(img_path)
        lines = self._infer(img)
        if not lines:
            return 0.0
        angles = [np.arctan2(d[1], d[0]) for _, d in lines]
        hist, bin_edges = np.histogram(angles, bins=36, range=(-np.pi, np.pi))
        idx = np.argmax(hist)
        return (bin_edges[idx] + bin_edges[idx+1]) / 2.0
