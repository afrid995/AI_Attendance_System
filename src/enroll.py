from __future__ import annotations
import argparse
import cv2
import numpy as np
from datetime import datetime
from .config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
from .models.insightface_wrapper import FaceModels
from .utils.alignment import align_face
from .db import Database


def enroll_student(student_id: str, name: str, num_samples: int = 20) -> None:
    db = Database()
    db.add_student(student_id, name)

    models = FaceModels()
    models.load()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    collected = 0
    window_name = "Enroll"
    print(f"[INFO] Starting enrollment for {name} ({student_id}). Press q or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        bboxes, landmarks = models.detect(frame)
        if bboxes is not None and landmarks is not None:
            for i in range(min(len(bboxes), 3)):
                lmk = landmarks[i].astype(np.float32)
                face_aligned = align_face(frame, lmk)
                if face_aligned is None:
                    continue
                emb = models.get_embedding(face_aligned)
                if emb is None:
                    continue
                db.add_embedding(student_id, emb)
                collected += 1
                break  # take one per frame
        # UI
        disp = frame.copy()
        if bboxes is not None:
            for box in bboxes.astype(int):
                x1, y1, x2, y2, _ = box
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(disp, f"Collected: {collected}/{num_samples}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        cv2.imshow(window_name, disp)

        # Quit handling: q or ESC, or window closed
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q') or key == 27:
            print("[INFO] Enrollment interrupted by user.")
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("[INFO] Enrollment window closed by user.")
            break

        if collected >= num_samples:
            print("[INFO] Enrollment complete.")
            break

    cap.release()
    cv2.destroyAllWindows()
    db.close()


def main():
    parser = argparse.ArgumentParser(description="Enroll a student with face embeddings")
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--num-samples", type=int, default=20)
    args = parser.parse_args()
    enroll_student(args.student_id, args.name, args.num_samples)


if __name__ == "__main__":
    main()
