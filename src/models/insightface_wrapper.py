from __future__ import annotations
import numpy as np
import cv2
from typing import List, Tuple
from pathlib import Path
from ..config import ONNXRUNTIME_PROVIDERS

import insightface
from insightface.app import FaceAnalysis


class FaceModels:
    def __init__(self) -> None:
        self.analyzer: FaceAnalysis | None = None
        self.rec_model = None

    def load(self) -> None:
        # Use FaceAnalysis for detection + landmarks + recognition backend
        self.analyzer = FaceAnalysis(name="buffalo_l", providers=ONNXRUNTIME_PROVIDERS)
        self.analyzer.prepare(ctx_id=0, det_size=(640, 640))
        self.rec_model = self.analyzer.models.get('recognition', None)

    def detect(self, image_bgr: np.ndarray):
        assert self.analyzer is not None, "Analyzer not loaded"
        faces = self.analyzer.get(image_bgr)
        if len(faces) == 0:
            return None, None
        bboxes = []
        landmarks = []
        for f in faces:
            x1, y1, x2, y2 = f.bbox.astype(int).tolist()
            score = float(getattr(f, 'det_score', 1.0))
            bboxes.append([x1, y1, x2, y2, score])
            landmarks.append(f.kps.astype(np.float32))
        return np.array(bboxes, dtype=np.float32), np.stack(landmarks, axis=0)

    def get_embedding(self, face_aligned_bgr: np.ndarray) -> np.ndarray:
        if self.rec_model is None:
            return None
        if face_aligned_bgr.shape[0:2] != (112, 112):
            face_aligned_bgr = cv2.resize(face_aligned_bgr, (112, 112))
        # Recognition model expects RGB
        face_rgb = cv2.cvtColor(face_aligned_bgr, cv2.COLOR_BGR2RGB)
        emb = self.rec_model.get_feat(face_rgb)
        if emb is None:
            return None
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        return emb.astype(np.float32)
