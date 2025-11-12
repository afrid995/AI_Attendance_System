import numpy as np
import cv2

# Reference 5-point landmark template (ArcFace)
REFERENCE_LANDMARKS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

REFERENCE_SIZE = (112, 112)


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    assert src.shape == (5, 2) and dst.shape == (5, 2)
    T, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return T


def align_face(image_bgr: np.ndarray, landmarks5: np.ndarray, output_size=REFERENCE_SIZE) -> np.ndarray:
    if landmarks5 is None or landmarks5.shape != (5, 2):
        return None
    transform = estimate_similarity_transform(landmarks5.astype(np.float32), REFERENCE_LANDMARKS)
    if transform is None:
        return None
    aligned = cv2.warpAffine(image_bgr, transform, output_size, flags=cv2.INTER_LINEAR)
    return aligned
