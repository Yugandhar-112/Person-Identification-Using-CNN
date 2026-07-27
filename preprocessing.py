"""
Shared preprocessing utilities used by BOTH training and live inference,
so the model always sees data prepared the exact same way.

Addresses professor's feedback:
  1. Preprocessing filters         -> CLAHE lighting/contrast normalization
  3. Remove guessing, add matching -> real face detection instead of the
     old "top 35% of the person box" heuristic

NOTE: originally used mediapipe's face detector, but mediapipe has
deprecated/broken its legacy "solutions" API across recent releases
(0.10.31+), causing AttributeError: module 'mediapipe' has no attribute
'solutions' on many systems. Switched to OpenCV's Haar Cascade face
detector instead.

NOTE 2: this particular opencv-contrib-python build (5.0.0.93) does NOT
ship the haarcascade XML files inside cv2/data (that folder only contains
__init__.py). So instead of relying on cv2.data.haarcascades, we load a
local copy of the cascade file that must sit in the project root. Get it
via PowerShell:

    Invoke-WebRequest -Uri "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml" -OutFile "haarcascade_frontalface_default.xml"
"""

import os
import cv2
import numpy as np

IMG_SIZE = 224

_cascade_path = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
_face_cascade = cv2.CascadeClassifier(_cascade_path)

if _face_cascade.empty():
    raise RuntimeError(
        f"Could not load Haar cascade from {_cascade_path}. "
        "Make sure haarcascade_frontalface_default.xml is in the project root "
        "(see the download command in this file's docstring)."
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

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # helps Haar cascade in uneven lighting

    faces = _face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    # Take the largest detected face (closest/most prominent one)
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return fx, fy, fx + fw, fy + fh


def clahe_preprocess(img):
    """Applied to every image by ImageDataGenerator during training, so
    training-time preprocessing matches what preprocess_face() does for
    live inference. Kept here (rather than duplicated in train_cnn_model.py)
    so other scripts can import it without re-running training code."""
    img_uint8 = img.astype("uint8")
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    balanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return balanced / 255.0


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