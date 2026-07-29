"""
Live person identification.

Changes vs. the original version (per professor's feedback + earlier notes):
  1. Preprocessing filters         -> preprocessing.preprocess_face() (CLAHE)
  2. (dataset increase happens at training time - see augment_dataset.py)
  3. Remove guessing, add matching -> preprocessing.detect_face() runs a
     real face detector inside the person box instead of slicing off the
     top 35% and hoping it lands on a face
  4. YOLOv8                        -> swapped YOLOv5 for Ultralytics YOLOv8
     for person detection

Also includes:
  - frame skipping + downscaling for better FPS
  - an optional, rough height gate (see calibration note below)
"""

import cv2
import time
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

from preprocessing import detect_face, preprocess_face

# ---------------- Config ----------------
CLASS_LABEL = "Yugandhar"
MATCH_THRESHOLD = 0.70
PROCESS_EVERY_N_FRAMES = 2      # skip frames to keep FPS up; raise this if still choppy
FRAME_WIDTH = 640               # downscale before feeding YOLO

# ---- Optional height gate ----
# Only meaningful if your camera is in a FIXED position/angle/distance
# range. To calibrate: stand at a few known distances from the camera,
# note the resulting person-box pixel height each time, then fit
# CAL_SLOPE / CAL_INTERCEPT so estimate_height_cm() roughly reproduces
# your real height at those distances. Treat this as a coarse filter,
# not a precise measurement - expect several cm of error.
USE_HEIGHT_GATE = False
KNOWN_HEIGHT_CM = 192
HEIGHT_TOLERANCE_CM = 12
CAL_SLOPE = 0.42        # placeholder - replace with your own calibration
CAL_INTERCEPT = 20.0    # placeholder - replace with your own calibration


def estimate_height_cm(box_height_px):
    return CAL_SLOPE * box_height_px + CAL_INTERCEPT


# ---------------- Load models ----------------
yolo_model = YOLO("yolov8n.pt")     # nano variant: fastest, plenty for person detection
cnn_model = load_model("models/mobilenet_face_classifier.keras")

print("Models loaded. Target Tracking Active For:", CLASS_LABEL)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

frame_count = 0
last_boxes = []  # cache of (bbox, label_text, color) so skipped frames still draw something

# --- FPS tracking (for testing only) ---
fps_window_start = time.time()
fps_window_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    h0, w0 = frame.shape[:2]
    scale = FRAME_WIDTH / w0
    small_frame = cv2.resize(frame, (FRAME_WIDTH, int(h0 * scale)))

    frame_count += 1
    run_inference = (frame_count % PROCESS_EVERY_N_FRAMES == 0)

    if run_inference:
        last_boxes = []
        results = yolo_model(small_frame, classes=[0], conf=0.5, verbose=False)  # class 0 = person

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # scale back up to full-res frame coordinates
                x1, y1, x2, y2 = [int(v / scale) for v in (x1, y1, x2, y2)]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w0, x2), min(h0, y2)

                person_crop = frame[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue

                # --- Optional height pre-filter ---
                if USE_HEIGHT_GATE:
                    est_height = estimate_height_cm(y2 - y1)
                    if abs(est_height - KNOWN_HEIGHT_CM) > HEIGHT_TOLERANCE_CM:
                        last_boxes.append(((x1, y1, x2, y2), "Height mismatch", (0, 0, 255)))
                        continue

                # --- Real face detection instead of guessing ---
                face_box = detect_face(person_crop)
                if face_box is None:
                    continue
                fx1, fy1, fx2, fy2 = face_box
                face_crop = person_crop[fy1:fy2, fx1:fx2]
                if face_crop.size == 0:
                    continue

                try:
                    face_array = preprocess_face(face_crop)
                    face_array = np.expand_dims(face_array, axis=0)
                    prediction = cnn_model.predict(face_array, verbose=0)
                    score = float(prediction[0][0])

                    if score >= MATCH_THRESHOLD:
                        label_text = f"{CLASS_LABEL} ({score * 100:.1f}%)"
                        color = (0, 255, 0)
                    else:
                        label_text = f"Unknown ({(1.0 - score) * 100:.1f}%)"
                        color = (0, 0, 255)

                    # TESTING ONLY: raw score so we can judge threshold calibration
                    # from real console output, not just the on-screen label.
                    print(f"[score] raw={score:.3f}  -> {label_text}")

                    last_boxes.append(((x1, y1, x2, y2), label_text, color))

                except Exception as e:
                    print("Error during classification:", e)

        # TESTING ONLY: rough FPS over the last 30 *processed* frames
        fps_window_frames += 1
        if fps_window_frames >= 30:
            elapsed = time.time() - fps_window_start
            fps = fps_window_frames / elapsed if elapsed > 0 else 0.0
            print(f"[fps] ~{fps:.1f} processed frames/sec (every {PROCESS_EVERY_N_FRAMES} frames)")
            fps_window_frames = 0
            fps_window_start = time.time()

    # Draw whatever the most recent inference produced (even on skipped frames)
    for (x1, y1, x2, y2), label_text, color in last_boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow('YOLOv8 + MobileNetV2 Tracker', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()