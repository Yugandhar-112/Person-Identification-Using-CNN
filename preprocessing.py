"""
Shared preprocessing utilities used by BOTH training and live inference,
so the model always sees data prepared the exact same way.

Addresses professor's feedback:
  1. Preprocessing filters         -> CLAHE lighting/contrast normalization
  3. Remove guessing, add matching -> real face detection instead of the
     old "top 35% of the person box" heuristic
"""

import cv2
import numpy as np
import mediapipe as mp

IMG_SIZE = 224

_mp_face_detector = mp.solutions.face_detection.FaceDetection(
    model_selection=1,          # 1 = full-range model, better for a webcam across a room
    min_detection_confidence=0.6
)


def detect_face(crop_bgr):
    """
    Runs an actual face detector on a person crop and returns a tight,
    correctly-located face bounding box (fx1, fy1, fx2, fy2) in the crop's
    own pixel coordinates, or None if no face was found.

    This replaces the old heuristic of blindly slicing the top 35% of the
    YOLO person box, which often grabbed hair, background, or shoulders
    instead of an actual face depending on pose/distance.
    """
    if crop_bgr.size == 0:
        return None

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = crop_bgr.shape[:2]
    results = _mp_face_detector.process(rgb)

    if not results.detections:
        return None

    # Take the highest-confidence detection in this crop
    best = max(results.detections, key=lambda d: d.score[0])
    box = best.location_data.relative_bounding_box

    fx1 = max(0, int(box.xmin * w))
    fy1 = max(0, int(box.ymin * h))
    fx2 = min(w, int((box.xmin + box.width) * w))
    fy2 = min(h, int((box.ymin + box.height) * h))

    if fx2 <= fx1 or fy2 <= fy1:
        return None

    return fx1, fy1, fx2, fy2


def preprocess_face(face_bgr):
    """
    Normalizes lighting/contrast before the face reaches the CNN, so the
    model compares faces on more equal footing instead of partly learning
    "lighting conditions" as a shortcut.

    - CLAHE (adaptive histogram equalization) on the L channel of LAB,
      to fix over/under-exposed frames
    - Resize to the model's expected input size
    - Scale to [0, 1]
    """
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    balanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    resized = cv2.resize(balanced, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    array = rgb.astype("float32") / 255.0
    return array