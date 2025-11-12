from __future__ import annotations
import argparse
import cv2
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple

from .config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    DISPLAY_WINDOW_NAME,
    SIMILARITY_THRESHOLD,
    MIN_FRAMES_CONFIRM,
    UNIQUE_PER_DAY,
    USE_FAISS,
)
from .models.insightface_wrapper import FaceModels
from .utils.alignment import align_face
from .db import Database
from .faiss_index import FaissHelper


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim == 1:
        a = a[None, :]
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.dot(a_norm, b_norm.T)


def run_attendance(sim_threshold: float, min_frames: int) -> None:
    db = Database()
    student_ids, vectors = db.get_all_embeddings()

    # Group embeddings by student_id to find best match per student
    student_embeddings: Dict[str, List[np.ndarray]] = defaultdict(list)
    for sid, vec in zip(student_ids, vectors):
        student_embeddings[sid].append(vec)
    
    # Convert to dict of arrays for efficient computation
    student_vectors: Dict[str, np.ndarray] = {}
    unique_student_ids = list(set(student_ids))
    for sid in unique_student_ids:
        student_vectors[sid] = np.stack(student_embeddings[sid], axis=0)

    faiss_helper = None
    if USE_FAISS:
        try:
            faiss_helper = FaissHelper()
            faiss_helper.build(vectors)
        except Exception:
            faiss_helper = None

    models = FaceModels()
    models.load()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    confirm_counters: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    window_name = DISPLAY_WINDOW_NAME
    print("[INFO] Attendance running. Press q or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        bboxes, landmarks = models.detect(frame)
        overlays: List[Tuple[Tuple[int,int,int,int], str, float]] = []

        if bboxes is not None and landmarks is not None and len(unique_student_ids) > 0:
            all_embeddings = []
            for i in range(len(bboxes)):
                lm = landmarks[i].astype(np.float32)
                aligned = align_face(frame, lm)
                if aligned is None:
                    all_embeddings.append(None)
                    continue
                emb = models.get_embedding(aligned)
                all_embeddings.append(emb)
            
            # Match with one-to-one constraint (each face gets unique student)
            # For each face, find MAX similarity per student (not per embedding)
            face_matches: List[Tuple[int, str, float]] = []  # (face_idx, student_id, max_similarity)
            
            for i, emb in enumerate(all_embeddings):
                if emb is None:
                    continue
                
                # Compute similarity with each student's embeddings and take MAX per student
                for sid in unique_student_ids:
                    student_vecs = student_vectors[sid]  # All embeddings for this student
                    if student_vecs.shape[0] == 0:
                        continue
                    
                    # Compute similarity with all embeddings of this student
                    sims = cosine_similarity(emb, student_vecs).flatten()
                    max_sim = float(np.max(sims))  # Best match among all embeddings of this student
                    
                    if max_sim >= sim_threshold:
                        face_matches.append((i, sid, max_sim))
            
            # Greedy matching: assign each face to best available student
            # Sort by similarity (descending) to prioritize best matches
            face_matches.sort(key=lambda x: x[2], reverse=True)
            matched_faces = set()  # Track which face indices are matched
            matched_students = set()  # Track which student IDs are matched
            
            for face_idx, sid, sim_score in face_matches:
                # Skip if this face or student is already matched
                if face_idx in matched_faces or sid in matched_students:
                    continue
                
                # Assign this face to this student
                matched_faces.add(face_idx)
                matched_students.add(sid)
                
                confirm_counters[face_idx][sid] += 1
                if confirm_counters[face_idx][sid] >= min_frames:
                    now = datetime.now()
                    date_str = now.strftime("%Y-%m-%d")
                    ts_str = now.isoformat(timespec="seconds")
                    _ = db.mark_attendance(sid, ts_str, date_str) if UNIQUE_PER_DAY else True
                    name = db.get_student_name(sid) or sid
                    overlays.append((tuple(bboxes[face_idx].astype(int)[:4]), f"{name}", sim_score))
            
            # Clear counters for faces that didn't get matched
            for i in range(len(all_embeddings)):
                if i not in matched_faces:
                    confirm_counters[i].clear()
        else:
            confirm_counters.clear()

        disp = frame.copy()
        for i in range(0 if bboxes is None else len(bboxes)):
            box = None if bboxes is None else bboxes[i].astype(int)
            if box is not None:
                x1, y1, x2, y2, _ = box
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for (x1, y1, x2, y2), label, score in overlays:
            cv2.putText(disp, f"{label} ({score:.2f})", (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow(window_name, disp)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q') or key == 27:
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    db.close()


def main():
    parser = argparse.ArgumentParser(description="Run real-time attendance")
    parser.add_argument("--similarity-threshold", type=float, default=SIMILARITY_THRESHOLD)
    parser.add_argument("--min-frames", type=int, default=MIN_FRAMES_CONFIRM)
    args = parser.parse_args()
    run_attendance(args.similarity_threshold, args.min_frames)


if __name__ == "__main__":
    main()
