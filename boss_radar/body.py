"""Local pedestrian detection and appearance matching with Open Model Zoo models."""
import threading

import cv2
import numpy as np

from .core import MODELS


class BodyEngine:
    def __init__(self):
        self.detector = None
        self.recognizer = None
        self.lock = threading.Lock()
        self.error = ""
        self.paths = [MODELS / (name + ".xml") for name in
                      ("person-detection-0202", "person-reidentification-retail-0286")]
        self.ready = all(path.exists() and path.with_suffix(".bin").exists() for path in self.paths)

    def _load(self):
        if self.detector is None:
            import openvino as ov
            core = ov.Core()
            config = {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": 1}
            self.detector, self.recognizer = [
                core.compile_model(str(path), "CPU", config) for path in self.paths
            ]

    @staticmethod
    def _input(image, size):
        return cv2.resize(image, size).transpose(2, 0, 1)[None].astype(np.float32)

    def detect(self, frame):
        if not self.ready:
            return []
        try:
            with self.lock:
                self._load()
                output = self.detector(self._input(frame, (512, 512)))[0]
        except Exception as exc:
            self.error = str(exc)
            self.ready = False
            return []
        height, width = frame.shape[:2]
        boxes = []
        for _, _, confidence, *coords in output.reshape(-1, 7):
            if confidence < 0.45:
                continue
            x1, y1, x2, y2 = [round(float(np.clip(v, 0, 1)) * scale)
                              for v, scale in zip(coords, (width, height, width, height))]
            if x2 - x1 >= 12 and y2 - y1 >= 32:
                boxes.append([x1, y1, x2, y2])
        return boxes

    def embedding(self, crop):
        with self.lock:
            self._load()
            vector = self.recognizer(self._input(crop, (128, 256)))[0].ravel().astype(np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-8)

    @staticmethod
    def match(vector, samples):
        scores = {}
        for known, person in samples:
            key = person["id"]
            scores[key] = max(scores.get(key, -1), float(np.dot(known, vector)))
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked or scores[ranked[0]] < 0.78:
            return None
        if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < 0.08:
            return None
        return ranked[0]
