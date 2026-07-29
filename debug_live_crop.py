import cv2
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from preprocessing import detect_face, preprocess_face
import numpy as np

yolo_model = YOLO("yolov8n.pt")
cnn_model = load_model("models/mobilenet_face_classifier.keras")

cap = cv2.VideoCapture(0)

# Warm up: discard the first several frames. Right after opening, many
# webcams return a black/garbage frame or two while auto-exposure settles,
# which is likely why the previous run found no person at all.
frame = None
for _ in range(15):
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame during warmup")
        cap.release()
        exit()

cap.release()

if frame is None:
    print("No frame captured")
    exit()

h0, w0 = frame.shape[:2]
results = yolo_model(frame, classes=[0], conf=0.5, verbose=False)

found_person = False
for r in results:
    for box in r.boxes:
        found_person = True
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w0, x2)), int(min(h0, y2))
        person_crop = frame[y1:y2, x1:x2]

        cv2.imwrite("debug_person_crop.jpg", person_crop)

        face_box = detect_face(person_crop)
        if face_box is None:
            print("No face detected in this person crop!")
            continue

        fx1, fy1, fx2, fy2 = face_box
        face_crop = person_crop[fy1:fy2, fx1:fx2]
        cv2.imwrite("debug_face_crop.jpg", face_crop)

        array = preprocess_face(face_crop)
        array = np.expand_dims(array, axis=0)
        score = cnn_model.predict(array, verbose=0)[0][0]
        print(f"Score on this live face crop: {score:.3f}")
        print(f"Face crop dimensions: {face_crop.shape}")

if not found_person:
    print("YOLO found no person in this frame at all - make sure you're clearly in view and well-lit, then rerun.")